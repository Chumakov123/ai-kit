from __future__ import annotations

import ast
import difflib
import json
import os
import re
import sysconfig
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path, PurePosixPath

from ai_kit.core.contracts import normalize_newlines
from ai_kit.core.git_repo import norm_sha8, safe_resolve_repo_path

LAST_TEST_LOG_REL = ".ai/last-test.log"
UNDO_MANIFEST_NAME = "manifest.json"

_DEFAULT_MAX_LINES_PER_TEST = 15
_DEFAULT_MAX_TOTAL_LINES = 75
_DEFAULT_FALLBACK_TAIL = 45
_DEFAULT_WINDOW_RADIUS = 15
_DEFAULT_MAX_WINDOWS = 3
_DEFAULT_MIN_SEARCH_RATIO = 0.35
_DEFAULT_MAX_DIFF_LINES = 24

_MIN_LINES_PER_TEST = 6
_MIN_DETAILS_BUDGET = 20
_MAX_SUMMARY_LINES = 30
_SUMMARY_TAIL_LINES = _MAX_SUMMARY_LINES - 1
_CLIP_HEAD_LINES = 4
_CLIP_PRE_ERROR_CONTEXT = 2
_MIN_CLIP_KEPT_LINES = 2
_MAX_SEARCH_CANDIDATES = 12

_PYTEST_BANNER_MIN_BORDER = 4
_PYTEST_ITEM_MIN_BORDER = 2
_PYTEST_FINAL_LINE_RE = re.compile(
    r"^(?:\d+\s+(?:failed|passed|error|errors|skipped|xfailed|xpassed|deselected|warnings?)\b"
    r"|!+\s*Interrupted:)"
)
_PYTEST_FAILED_SUMMARY_RE = re.compile(r"^(?:.*\b\d+\s+(?:failed|errors?)\b|!+\s*Interrupted:)")
_PY_TB_FILE_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in .*)?$')
_PYTEST_FRAME_RE = re.compile(r"^([^\s].*?):(\d+):(?:\s+in\s+.*|(?:\d+:)?\s+.*)$")
_PYTEST_IN_FRAME_RE = re.compile(r"^[^\s].*?:\d+:\s+in\s+")
_GRADLE_TASK_RE = re.compile(r"^>\s+Task\s+")
_TB_EXCEPTION_LINE_RE = re.compile(
    r"^(?:\w*(?:Warning|Error|Exception)|SystemExit|KeyboardInterrupt)(?::|$|\s)"
)
_NOISE_STATUS_TOKEN_RE = re.compile(
    r"(?:^|[\s:|(\[])(?:PASSED|SKIPPED|XFAIL|UP-TO-DATE|FROM-CACHE|NO-SOURCE)"
    r"(?:$|[\s:|\])(\[\-,;])"
)
_WARNING_LINE_RE = re.compile(
    r"^(?:"
    r"--\s+Docs:\s+https?://\S*warning\S*"
    r"|WARNING(?:\s*[:\-\[]|\s+)"
    r"|(?:Warning|warning)\s*[:\-\[]"
    r"|\[(?:WARNING|Warning|warning)\]"
    r"|[^\s].*?:\d+(?::\d+)?:\s*(?:\w*Warning|WARNING|warning)\b[:\s]?"
    r")"
)
_CLONE_INFO_RE = re.compile(r"\bclone of\b", re.IGNORECASE)
_PRIORITY_ERROR_RE = re.compile(r"is too long|complexity|\bError\b", re.IGNORECASE)
_COMPLEXIPY_DONE_RE = re.compile(r"^[─━\-=\s]*Analysis completed![─━\-=\s]*$")
_COMPLEXIPY_BANNER_RE = re.compile(
    r"^[─━\-=]{2,}\s*complexipy(?:\s+[\w.\-]+)?\s*[─━\-=]{2,}$",
    re.IGNORECASE,
)
_COMPLEXIPY_FAILED_HEADER_RE = re.compile(r"^Failed functions:\s*$")
_COMPLEXIPY_FILE_HEADER_RE = re.compile(
    r"^(?:[A-Za-z]:[\\/])?[^\s:*?\"<>|]+\.py:?\s*$",
    re.IGNORECASE,
)
_COMPLEXIPY_FUNC_SPEC_PART = r"[^\s/\\:]+(?:::[^\s/\\:]+)*"
_COMPLEXIPY_FUNC_PREFIX = rf"^\s*{_COMPLEXIPY_FUNC_SPEC_PART}\s+\d+(?:\s+\([^)]*\))?\s+"
_COMPLEXIPY_FUNC_SPEC_RE = re.compile(rf"^{_COMPLEXIPY_FUNC_SPEC_PART}$")
_COMPLEXIPY_FUNC_LINE_RE = re.compile(
    _COMPLEXIPY_FUNC_PREFIX + r"(?:[❌✗✘✕✖✓✔✅]\ufe0f?\s*)?(?:FAILED|PASSED)\s*$"
)
_COMPLEXIPY_FAILED_FUNC_RE = re.compile(
    rf"^\s*({_COMPLEXIPY_FUNC_SPEC_PART})\s+\d+(?:\s+\([^)]*\))?\s+"
    r"(?:[❌✗✘✕✖]\ufe0f?\s*)?FAILED\s*$"
)
_COMPLEXIPY_PASSED_RE = re.compile(
    _COMPLEXIPY_FUNC_PREFIX + r"(?:[✓✔✅]\ufe0f?\s*)?PASSED\s*$"
)
_COMPLEXIPY_FAILED_ITEM_RE = re.compile(
    r"^\s*(?:[-*•]\s+)?(.+?\.py):\s*(.+?)\s*$",
    re.IGNORECASE,
)
_AST_FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
_AST_SCOPE_NODES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_STDLIB_PATH_RE = re.compile(
    r"(?:^|/)(?:usr/(?:local/)?lib/python\d+(?:\.\d+)?|"
    r"python\d+(?:\.\d+)?/lib|Python\d+/Lib)(?:/|$)",
    re.IGNORECASE,
)
_NOISE_PATH_PARTS = frozenset({".venv", "venv", "site-packages", "dist-packages"})
_VERIFY_SKIP_SUFFIXES = frozenset({".md", ".rst"})
_VERIFY_SKIP_EXACT_PATHS = frozenset({".ai/current-task.md", ".ai/current-map.md"})
_VERIFY_SKIP_DENY_NAMES = frozenset({"config.toml", "pyproject.toml"})


def _stdlib_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib"):
        raw = paths.get(key)
        if raw:
            with suppress(OSError):
                dirs.append(Path(raw).resolve())
    with suppress(OSError):
        dirs.append(Path(os.__file__).resolve().parent)
    return tuple(dict.fromkeys(dirs))


def _load_manifest_entries(
    undo_snapshot: Path | None,
    manifest_name: str,
) -> list[object]:
    if undo_snapshot is None:
        return []
    manifest_path = undo_snapshot / manifest_name
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    entries = data.get("entries")
    return entries if isinstance(entries, list) else []


def _resolve_snapshot_rel(
    repo_root: Path,
    entry: object,
    *,
    require_file: bool = True,
) -> str | None:
    if not isinstance(entry, dict):
        return None
    raw_rel = entry.get("rel_path")
    if not isinstance(raw_rel, str):
        return None
    resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    if require_file and not target.is_file():
        return None
    return posix_rel.as_posix()


def collect_snapshot_files(
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    manifest_name: str = UNDO_MANIFEST_NAME,
) -> list[str]:
    seen: set[str] = set()
    files: list[str] = []
    for entry in _load_manifest_entries(undo_snapshot, manifest_name):
        rel_str = _resolve_snapshot_rel(repo_root, entry)
        if rel_str is not None and rel_str not in seen:
            seen.add(rel_str)
            files.append(rel_str)
    return files


def collect_snapshot_removed_files(
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    manifest_name: str = UNDO_MANIFEST_NAME,
) -> list[str]:
    seen: set[str] = set()
    removed: list[str] = []
    for entry in _load_manifest_entries(undo_snapshot, manifest_name):
        if not isinstance(entry, dict) or entry.get("deleted") is not True:
            continue
        rel_str = _resolve_snapshot_rel(repo_root, entry, require_file=False)
        if rel_str is not None and rel_str not in seen:
            seen.add(rel_str)
            removed.append(rel_str)
    return removed


def collect_snapshot_py_files(
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    manifest_name: str = UNDO_MANIFEST_NAME,
) -> list[str]:
    return [
        rel
        for rel in collect_snapshot_files(repo_root, undo_snapshot, manifest_name=manifest_name)
        if PurePosixPath(rel).suffix.casefold() == ".py"
    ]


def _is_verify_skip_allowed(rel_posix: str) -> bool:
    posix = PurePosixPath(rel_posix.replace("\\", "/"))
    parts_lower = tuple(part.casefold() for part in posix.parts)
    if not parts_lower:
        return False
    name_lower = parts_lower[-1]
    if name_lower in _VERIFY_SKIP_DENY_NAMES:
        return False
    if name_lower.startswith("requirements") and name_lower.endswith(".txt"):
        return False
    if posix.suffix.casefold() in _VERIFY_SKIP_SUFFIXES:
        return True
    norm_lower = "/".join(parts_lower)
    if norm_lower in _VERIFY_SKIP_EXACT_PATHS:
        return True
    return len(parts_lower) >= 3 and parts_lower[0] == ".ai" and parts_lower[1] == "archive"


def should_skip_verify_for_snapshot(
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    manifest_name: str = UNDO_MANIFEST_NAME,
) -> bool:
    if undo_snapshot is None:
        return False
    files = collect_snapshot_files(repo_root, undo_snapshot, manifest_name=manifest_name)
    removed = collect_snapshot_removed_files(
        repo_root, undo_snapshot, manifest_name=manifest_name
    )
    all_files = [*files, *removed]
    if not all_files:
        return False
    return all(_is_verify_skip_allowed(rel) for rel in all_files)


def _format_syntax_error(rel_posix: str, exc: SyntaxError) -> str:
    lineno = exc.lineno or 1
    msg = exc.msg or str(exc)
    lines = [f"{rel_posix}:{lineno}: {msg}"]
    if exc.text:
        src_line = exc.text.rstrip("\r\n")
        lines.append(f"    {src_line}")
        if exc.offset and exc.offset >= 1:
            lines.append(f"    {' ' * (exc.offset - 1)}^")
    return "\n".join(lines)


def _check_single_py_file(repo_root: Path, raw_rel: str) -> str | None:
    resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    if not target.is_file() or target.suffix != ".py":
        return None
    try:
        source = target.read_bytes()
    except OSError:
        return None
    try:
        ast.parse(source, filename=posix_rel.as_posix())
    except SyntaxError as exc:
        return _format_syntax_error(posix_rel.as_posix(), exc)
    return None


def check_python_syntax(repo_root: Path, rel_paths: Sequence[str]) -> list[str]:
    errors: list[str] = []
    for raw_rel in rel_paths:
        err = _check_single_py_file(repo_root, raw_rel)
        if err is not None:
            errors.append(err)
    return errors


def _is_error_line(line: str) -> bool:
    return bool(re.match(r"^(?:E(?:\s|$)|>\s+)", line))


def _extract_wrapped_title(text: str, border_char: str, min_border: int) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    left = len(stripped) - len(stripped.lstrip(border_char))
    right = len(stripped) - len(stripped.rstrip(border_char))
    if left < min_border or right < min_border or left + right >= len(stripped):
        return None
    inner = stripped[left : len(stripped) - right]
    if not (inner[0].isspace() and inner[-1].isspace()):
        return None
    return inner.strip() or None


def _extract_frame_location(line: str) -> tuple[str, int] | None:
    m_py = _PY_TB_FILE_RE.match(line)
    if m_py:
        return m_py.group(1), int(m_py.group(2))
    if line.startswith(("E ", "E\t", "> ", "|", "FAILED ", "ERROR ", "==", "__")):
        return None
    m_pt = _PYTEST_FRAME_RE.match(line)
    if m_pt:
        return m_pt.group(1), int(m_pt.group(2))
    return None


def _resolve_repo_file(
    raw_path: str,
    repo_root: Path | None,
) -> tuple[Path, PurePosixPath] | None:
    if repo_root is None or not raw_path or raw_path.startswith("<"):
        return None
    repo_resolved = repo_root.resolve()
    cand_raw = raw_path.strip()
    is_abs = Path(cand_raw).is_absolute() or (
        len(cand_raw) >= 2 and cand_raw[1] == ":" and cand_raw[0].isalpha()
    )
    if is_abs:
        try:
            rel_norm = Path(cand_raw).resolve().relative_to(repo_resolved)
        except (OSError, ValueError):
            return None
        rel_str = rel_norm.as_posix()
    else:
        rel_str = cand_raw.replace("\\", "/")

    resolved = safe_resolve_repo_path(repo_resolved, rel_str, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    if any(part.lower() in _NOISE_PATH_PARTS for part in posix_rel.parts):
        return None
    if not target.is_file():
        return None
    return target, posix_rel


def _is_noise_frame_path(
    raw_path: str,
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
) -> bool:
    norm = raw_path.strip().replace("\\", "/")
    if norm.startswith("<frozen"):
        return True
    if _resolve_repo_file(raw_path, repo_root) is not None:
        return False

    parts_lower = [part.lower() for part in PurePosixPath(norm).parts]
    if any(part in _NOISE_PATH_PARTS for part in parts_lower):
        return True

    if _STDLIB_PATH_RE.search(norm):
        return True

    with suppress(OSError):
        resolved = Path(raw_path).resolve()
        for std_dir in stdlib_dirs:
            if resolved == std_dir or std_dir in resolved.parents:
                return True
    return False


def _filter_noisy_frames(
    lines: list[str],
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
) -> list[str]:
    out: list[str] = []
    skipping_frame = False
    for line in lines:
        stripped = line.strip()
        if (
            _is_error_line(line)
            or _extract_wrapped_title(stripped, "_", _PYTEST_ITEM_MIN_BORDER) is not None
            or _extract_wrapped_title(stripped, "=", _PYTEST_BANNER_MIN_BORDER) is not None
        ):
            skipping_frame = False
            out.append(line)
            continue

        loc = _extract_frame_location(line)
        if loc is not None:
            skipping_frame = _is_noise_frame_path(loc[0], repo_root, stdlib_dirs)
            if not skipping_frame:
                out.append(line)
            continue

        if skipping_frame and (not stripped or line.startswith((" ", "\t"))):
            continue
        skipping_frame = False
        out.append(line)
    return out


def _prioritize_clipped_indices(
    head_end: int,
    error_idxs: list[int],
    frame_idxs: list[int],
    max_kept: int,
) -> set[int]:
    priority: list[int] = [0]
    for idx in error_idxs:
        if idx not in priority:
            priority.append(idx)
    for idx in reversed(frame_idxs):
        if idx not in priority:
            priority.append(idx)
    for idx in range(1, head_end):
        if idx not in priority:
            priority.append(idx)
    return set(priority[:max_kept])


def _select_clipped_indices(trimmed: list[str], limit: int) -> set[int]:
    n = len(trimmed)
    head_end = min(n, _CLIP_HEAD_LINES)
    keep: set[int] = set(range(head_end))

    error_idxs = [idx for idx, ln in enumerate(trimmed) if _is_error_line(ln)]
    frame_idxs = [
        idx for idx, ln in enumerate(trimmed) if _extract_frame_location(ln) is not None
    ]
    keep.update(error_idxs)
    keep.update(frame_idxs)

    if error_idxs:
        first_err = error_idxs[0]
        keep.update(range(max(1, first_err - _CLIP_PRE_ERROR_CONTEXT), first_err))

    max_kept = max(_MIN_CLIP_KEPT_LINES, limit - 1)
    if len(keep) >= limit:
        return _prioritize_clipped_indices(head_end, error_idxs, frame_idxs, max_kept)

    for idx in range(n - 1, 0, -1):
        if len(keep) >= max_kept:
            break
        keep.add(idx)
    return keep


def _render_clipped_lines(trimmed: list[str], keep: set[int]) -> tuple[list[str], int]:
    ordered = sorted(keep)
    rendered: list[str] = []
    prev = -1
    for idx in ordered:
        if prev != -1 and idx > prev + 1:
            rendered.append(f"... (+{idx - prev - 1} строк)")
        elif prev == -1 and idx > 0:
            rendered.append(f"... (+{idx} строк)")
        rendered.append(trimmed[idx])
        prev = idx
    n = len(trimmed)
    if prev < n - 1:
        rendered.append(f"... (+{n - 1 - prev} строк)")
    return rendered, max(0, n - len(ordered))


def _clip_item_error_aware(item_lines: list[str], limit: int) -> tuple[list[str], int]:
    trimmed = list(item_lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    if len(trimmed) <= limit:
        return trimmed, 0
    keep = _select_clipped_indices(trimmed, limit)
    return _render_clipped_lines(trimmed, keep)


def _is_priority_error_line(line: str, line_no: int) -> bool:
    if _PY_TB_FILE_RE.match(line) or _PYTEST_IN_FRAME_RE.match(line):
        return False
    fm = _PYTEST_FRAME_RE.match(line)
    if fm is not None:
        msg = line[fm.end(2) :]
    else:
        marker = f":{line_no}"
        idx = line.rfind(marker)
        msg = line[idx + len(marker) :] if idx != -1 else line
    return bool(_PRIORITY_ERROR_RE.search(msg))


def _find_last_repo_frame(
    block: Sequence[str],
    repo_root: Path,
) -> tuple[Path, PurePosixPath, int] | None:
    last_priority: tuple[Path, PurePosixPath, int] | None = None
    last_local: tuple[Path, PurePosixPath, int] | None = None
    for line in block:
        if _is_clone_info_line(line):
            continue
        loc = _extract_frame_location(line)
        if loc is None:
            continue
        resolved = _resolve_repo_file(loc[0], repo_root)
        if resolved is None:
            continue
        candidate = (resolved[0], resolved[1], loc[1])
        last_local = candidate
        if _is_priority_error_line(line, loc[1]):
            last_priority = candidate
    return last_priority or last_local


def _format_source_window(
    target: Path,
    posix_rel: PurePosixPath,
    line_no: int,
    radius: int,
) -> str | None:
    try:
        raw_text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    sha8 = norm_sha8(raw_text)
    file_lines = normalize_newlines(raw_text).splitlines()
    if not file_lines:
        return None
    clamped = min(max(1, line_no), len(file_lines))
    start_1 = max(1, clamped - radius)
    end_1 = min(len(file_lines), clamped + radius)
    rel_str = posix_rel.as_posix()
    out_lines = [f"--- {rel_str}:{clamped} (строки {start_1}–{end_1}) [sha:{sha8}] ---"]
    for ln_no in range(start_1, end_1 + 1):
        marker = ">" if ln_no == clamped else " "
        out_lines.append(f"{marker}{ln_no:4d} | {file_lines[ln_no - 1]}")
    return "\n".join(out_lines)


def _strip_complexipy_file_header(line: str) -> str:
    return line.strip().rstrip(":").rstrip()


def _is_complexipy_section_end(stripped: str) -> bool:
    return bool(_COMPLEXIPY_DONE_RE.match(stripped) or _COMPLEXIPY_BANNER_RE.match(stripped))


def _parse_complexipy_func_specs(raw_funcs: str) -> list[str]:
    specs: list[str] = []
    for part in raw_funcs.split(","):
        token = part.strip()
        if not token:
            continue
        candidate = token.split()[0]
        if _COMPLEXIPY_FUNC_SPEC_RE.match(candidate):
            specs.append(candidate)
    return specs


def _parse_complexipy_failed_item(line: str) -> list[tuple[str, str]] | None:
    item_match = _COMPLEXIPY_FAILED_ITEM_RE.match(line)
    if item_match is None:
        return None
    raw_path = item_match.group(1).strip()
    return [(raw_path, spec) for spec in _parse_complexipy_func_specs(item_match.group(2))]


def _add_unique_failure(
    failures: list[tuple[str, str]],
    seen: set[tuple[str, str]],
    pair: tuple[str, str],
) -> None:
    if pair not in seen:
        seen.add(pair)
        failures.append(pair)


def _handle_failed_section_line(
    line: str,
    stripped: str,
    failures: list[tuple[str, str]],
    seen: set[tuple[str, str]],
) -> tuple[bool, str | None]:
    items = _parse_complexipy_failed_item(line)
    if items is not None:
        for pair in items:
            _add_unique_failure(failures, seen, pair)
        return True, None
    if _is_complexipy_file_header(line):
        return False, _strip_complexipy_file_header(stripped)
    keep_section = not stripped or line.startswith((" ", "\t", "-", "*", "•"))
    return keep_section, None


def _extract_complexipy_failures(lines: Sequence[str]) -> list[tuple[str, str]]:
    failures: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    current_file: str | None = None
    in_failed_section = False

    for line in lines:
        stripped = line.strip()
        if _COMPLEXIPY_FAILED_HEADER_RE.match(stripped):
            in_failed_section, current_file = True, None
        elif _is_complexipy_section_end(stripped):
            in_failed_section, current_file = False, None
        elif in_failed_section:
            in_failed_section, current_file = _handle_failed_section_line(
                line, stripped, failures, seen
            )
        elif _is_complexipy_file_header(line):
            current_file = _strip_complexipy_file_header(stripped)
        elif current_file is not None:
            func_match = _COMPLEXIPY_FAILED_FUNC_RE.match(line)
            if func_match is not None:
                _add_unique_failure(failures, seen, (current_file, func_match.group(1)))
    return failures


def _find_node_in_body(body: Sequence[ast.stmt], parts: Sequence[str]) -> int | None:
    head = parts[0]
    if len(parts) == 1:
        for node in body:
            if isinstance(node, _AST_FUNC_NODES) and node.name == head:
                return node.lineno
        return None
    for node in body:
        if isinstance(node, _AST_SCOPE_NODES) and node.name == head:
            found = _find_node_in_body(node.body, parts[1:])
            if found is not None:
                return found
    return None


def _find_any_func_in_body(body: Sequence[ast.stmt], name: str) -> int | None:
    for node in body:
        if isinstance(node, _AST_FUNC_NODES) and node.name == name:
            return node.lineno
        if isinstance(node, _AST_SCOPE_NODES):
            found = _find_any_func_in_body(node.body, name)
            if found is not None:
                return found
    return None


def _find_function_lineno_ast(target: Path, func_spec: str) -> int | None:
    parts = [part.strip() for part in func_spec.split("::")]
    if not parts or any(not part for part in parts):
        return None
    try:
        source = target.read_bytes()
    except OSError:
        return None
    try:
        tree = ast.parse(source, filename=str(target))
    except (SyntaxError, ValueError):
        return None

    direct = _find_node_in_body(tree.body, parts)
    if direct is not None:
        return direct
    if len(parts) == 1:
        return _find_any_func_in_body(tree.body, parts[0])
    return None


def _resolve_complexipy_candidates(
    block: Sequence[str],
    repo_root: Path,
) -> list[tuple[Path, PurePosixPath, int]]:
    candidates: list[tuple[Path, PurePosixPath, int]] = []
    for raw_path, func_spec in _extract_complexipy_failures(block):
        resolved = _resolve_repo_file(raw_path, repo_root)
        if resolved is None:
            continue
        target, posix_rel = resolved
        line_no = _find_function_lineno_ast(target, func_spec)
        if line_no is not None:
            candidates.append((target, posix_rel, line_no))
    return candidates


def _collect_block_candidates(
    block: Sequence[str],
    repo_root: Path,
) -> list[tuple[Path, PurePosixPath, int]]:
    if _is_complexipy_output(block):
        candidates = _resolve_complexipy_candidates(block, repo_root)
        if candidates:
            return candidates
    frame = _find_last_repo_frame(block, repo_root)
    return [frame] if frame is not None else []


def _collect_source_windows(
    blocks: Sequence[list[str]],
    repo_root: Path | None,
    *,
    radius: int = _DEFAULT_WINDOW_RADIUS,
    max_windows: int = _DEFAULT_MAX_WINDOWS,
) -> list[str]:
    if repo_root is None:
        return []
    seen: set[tuple[str, int]] = set()
    snippets: list[str] = []

    for block in blocks:
        for target, posix_rel, line_no in _collect_block_candidates(block, repo_root):
            key = (posix_rel.as_posix(), line_no)
            if key in seen:
                continue
            seen.add(key)
            window = _format_source_window(target, posix_rel, line_no, radius)
            if window is None:
                continue
            snippets.append(window)
            if len(snippets) >= max_windows:
                return snippets
    return snippets


def write_last_test_log(repo_root: Path | None, stdout: str) -> str | None:
    if repo_root is None:
        return None
    resolved = safe_resolve_repo_path(repo_root, LAST_TEST_LOG_REL, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(normalize_newlines(stdout), encoding="utf-8", errors="replace")
    except OSError:
        return None
    return posix_rel.as_posix()


def _parse_pytest_sections(lines: list[str]) -> list[tuple[str, str, list[str]]]:
    sections: list[tuple[str, str, list[str]]] = []
    cur_title = ""
    cur_banner = ""
    cur_body: list[str] = []

    for line in lines:
        banner_title = _extract_wrapped_title(line, "=", _PYTEST_BANNER_MIN_BORDER)
        if banner_title is not None:
            if cur_title:
                sections.append((cur_title, cur_banner, cur_body))
            cur_title = banner_title.lower()
            cur_banner = line
            cur_body = []
        elif cur_title:
            cur_body.append(line)

    if cur_title:
        sections.append((cur_title, cur_banner, cur_body))
    return sections


def _split_pytest_failure_items(
    banner: str,
    body: list[str],
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    cur_item: list[str] = []
    first_item = True
    for ln in body:
        if _extract_wrapped_title(ln, "_", _PYTEST_ITEM_MIN_BORDER) is not None:
            if cur_item:
                filtered = _filter_noisy_frames(cur_item, repo_root, stdlib_dirs)
                blocks.append((banner if first_item else "", filtered))
                first_item = False
            cur_item = [ln]
        else:
            cur_item.append(ln)
    if cur_item:
        filtered = _filter_noisy_frames(cur_item, repo_root, stdlib_dirs)
        blocks.append((banner if first_item else "", filtered))
    return blocks


def _is_preserved_failure_line(line: str, stripped: str) -> bool:
    if _is_error_line(line):
        return not (_GRADLE_TASK_RE.match(line) and _NOISE_STATUS_TOKEN_RE.search(stripped))
    if stripped.startswith(("FAILED ", "ERROR ", "FAIL:", "ERROR:")) or stripped in (
        "FAILED",
        "ERROR",
    ):
        return True
    return bool(_PYTEST_FAILED_SUMMARY_RE.match(stripped))


def _is_clone_info_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or _is_preserved_failure_line(line, stripped):
        return False
    return bool(_CLONE_INFO_RE.search(stripped))


def _collapse_clone_lines(lines: list[str]) -> tuple[list[str], int]:
    kept: list[str] = []
    clone_count = 0
    for line in lines:
        if _is_clone_info_line(line):
            clone_count += 1
        else:
            kept.append(line)
    if clone_count:
        kept.append(f"... ({clone_count} 'clone of ...' lines collapsed)")
    return kept, clone_count


def _is_noise_line(line: str, stripped: str) -> bool:
    if not stripped or _is_preserved_failure_line(line, stripped):
        return False
    if _PYTEST_FINAL_LINE_RE.match(stripped) or _WARNING_LINE_RE.match(stripped):
        return True
    if _PY_TB_FILE_RE.match(line) or _PYTEST_IN_FRAME_RE.match(line):
        return False
    return bool(_NOISE_STATUS_TOKEN_RE.search(stripped))


def _banner_action(stripped: str) -> tuple[bool, bool] | None:
    title = _extract_wrapped_title(stripped, "=", _PYTEST_BANNER_MIN_BORDER)
    if title is None:
        return None
    lowered = title.lower()
    if lowered in ("warnings summary", "passes"):
        return False, True
    if _PYTEST_FINAL_LINE_RE.match(lowered) and not _PYTEST_FAILED_SUMMARY_RE.match(lowered):
        return False, False
    return True, False


def _should_skip_indented_warning(
    line: str,
    stripped: str,
    *,
    skip_warning_indented: bool,
    after_tb_file: bool,
) -> bool:
    if after_tb_file or not skip_warning_indented:
        return False
    if not stripped:
        return True
    return line.startswith((" ", "\t")) and not _is_preserved_failure_line(line, stripped)


def _ends_skipped_section(stripped: str) -> bool:
    return bool(_PYTEST_FINAL_LINE_RE.match(stripped) or stripped.startswith("-- Docs:"))


def _is_traceback_exception_line(line: str, stripped: str, in_traceback: bool) -> bool:
    if not in_traceback or not stripped or line.startswith((" ", "\t")):
        return False
    return bool(_TB_EXCEPTION_LINE_RE.match(stripped))


def _step_noise_filter(
    line: str,
    *,
    skip_section: bool,
    skip_warning: bool,
    after_tb: bool,
    in_traceback: bool,
) -> tuple[bool, bool, bool, bool, bool]:
    stripped = line.strip()
    banner = _banner_action(stripped)
    if banner is not None:
        return banner[0], banner[1], False, False, False
    if skip_section:
        if _PYTEST_FAILED_SUMMARY_RE.match(stripped) and _PYTEST_FINAL_LINE_RE.match(stripped):
            return True, False, False, False, False
        return False, not _ends_skipped_section(stripped), False, False, False
    if _is_traceback_exception_line(line, stripped, in_traceback):
        return True, False, False, False, False
    next_tb = (in_traceback and (not stripped or line.startswith((" ", "\t")))) or line.startswith(
        "Traceback (most recent call last):"
    )
    if _is_preserved_failure_line(line, stripped):
        return True, False, False, False, next_tb
    if _should_skip_indented_warning(
        line, stripped, skip_warning_indented=skip_warning, after_tb_file=after_tb
    ):
        return False, False, True, False, next_tb
    if not after_tb and _is_noise_line(line, stripped):
        return False, False, bool(_WARNING_LINE_RE.match(stripped)), False, False
    return True, False, False, bool(_PY_TB_FILE_RE.match(line)), next_tb


def _filter_noise_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    skip_section = False
    skip_warning = False
    after_tb = False
    in_traceback = False
    for line in lines:
        keep, skip_section, skip_warning, after_tb, in_traceback = _step_noise_filter(
            line,
            skip_section=skip_section,
            skip_warning=skip_warning,
            after_tb=after_tb,
            in_traceback=in_traceback,
        )
        if keep:
            out.append(line)
    return out


def _extract_warnings_tail(body: list[str]) -> list[str]:
    trailing: list[str] = []
    for ln in reversed(body):
        stripped = ln.strip()
        if not stripped:
            if trailing:
                break
            continue
        if not _PYTEST_FAILED_SUMMARY_RE.match(stripped):
            break
        trailing.append(ln)
    trailing.reverse()
    return trailing


def _pull_trailing_summary(detail_blocks: list[tuple[str, list[str]]]) -> list[str]:
    if not detail_blocks:
        return []
    last_item = detail_blocks[-1][1]
    pulled: list[str] = []
    while last_item and (
        not last_item[-1].strip() or _PYTEST_FINAL_LINE_RE.match(last_item[-1].strip())
    ):
        popped = last_item.pop()
        if popped.strip():
            pulled.append(popped)
    pulled.reverse()
    return pulled


def _extract_pytest_blocks(
    sections: list[tuple[str, str, list[str]]],
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
) -> tuple[list[tuple[str, list[str]]], list[str]]:
    detail_blocks: list[tuple[str, list[str]]] = []
    summary_lines: list[str] = []
    trailing_lines: list[str] = []

    for idx, (title, banner, body) in enumerate(sections):
        is_last = idx == len(sections) - 1
        if title in ("failures", "errors"):
            detail_blocks.extend(
                _split_pytest_failure_items(banner, body, repo_root, stdlib_dirs)
            )
        elif title in ("warnings summary", "passes"):
            if is_last:
                trailing_lines = _extract_warnings_tail(body)
        elif title == "short test summary info" or is_last:
            filtered_body = [ln for ln in _filter_noise_lines(body) if ln.strip()]
            if filtered_body or (is_last and title != "short test summary info"):
                summary_lines.append(banner)
                summary_lines.extend(filtered_body)

    summary_lines.extend(trailing_lines)
    if not summary_lines:
        summary_lines.extend(_pull_trailing_summary(detail_blocks))
    return detail_blocks, summary_lines


def _cap_summary_lines(summary_lines: list[str]) -> tuple[list[str], bool]:
    if len(summary_lines) <= _MAX_SUMMARY_LINES:
        return summary_lines, False
    return [summary_lines[0], *summary_lines[-_SUMMARY_TAIL_LINES:]], True


def _render_detail_candidate(
    detail_blocks: list[tuple[str, list[str]]],
    per_test_limit: int,
    budget_for_details: int,
) -> tuple[list[str], int, bool]:
    candidate: list[str] = []
    omitted_tests = 0
    clipped_here = False
    for b_idx, (banner, item_lines) in enumerate(detail_blocks):
        clipped, omitted = _clip_item_error_aware(item_lines, per_test_limit)
        if omitted > 0:
            clipped_here = True
        block = ([banner] if banner else []) + clipped
        if candidate and len(candidate) + len(block) > budget_for_details:
            omitted_tests = len(detail_blocks) - b_idx
            break
        candidate.extend(block)
    return candidate, omitted_tests, clipped_here


def _fit_detail_blocks(
    detail_blocks: list[tuple[str, list[str]]],
    max_lines_per_test: int,
    budget_for_details: int,
) -> tuple[list[str], bool]:
    per_test_limit = max_lines_per_test
    while True:
        candidate, omitted_tests, clipped_here = _render_detail_candidate(
            detail_blocks, per_test_limit, budget_for_details
        )
        if omitted_tests == 0 or per_test_limit <= _MIN_LINES_PER_TEST:
            overflow = clipped_here
            if omitted_tests > 0:
                overflow = True
                candidate.append(
                    f"... (ещё {omitted_tests} тестов не поместились; см. summary ниже)"
                )
            return candidate, overflow
        per_test_limit = max(_MIN_LINES_PER_TEST, per_test_limit // 2)


def _append_snippets_and_log(
    lines: list[str],
    snippets: list[str],
    *,
    overflow: bool,
    log_rel: str | None,
) -> list[str]:
    out = [*lines, *snippets]
    if overflow and log_rel:
        out.append(f"📄 Полный лог сохранён: {log_rel}")
    return out


def _is_complexipy_file_header(line: str) -> bool:
    return not line.startswith((" ", "\t")) and bool(_COMPLEXIPY_FILE_HEADER_RE.match(line))


def _is_complexipy_output(lines: Sequence[str]) -> bool:
    return any(
        _COMPLEXIPY_DONE_RE.match(line.strip())
        or _COMPLEXIPY_BANNER_RE.match(line.strip())
        or _COMPLEXIPY_FAILED_HEADER_RE.match(line.strip())
        or _COMPLEXIPY_FUNC_LINE_RE.match(line)
        for line in lines
    )


def _is_complexipy_noise_line(line: str, stripped: str) -> bool:
    return bool(_COMPLEXIPY_DONE_RE.match(stripped) or _COMPLEXIPY_PASSED_RE.match(line))


def _step_complexipy_noise(
    line: str,
    pending_header: str | None,
    out: list[str],
) -> str | None:
    stripped = line.strip()
    if _is_complexipy_noise_line(line, stripped):
        return pending_header
    if _is_complexipy_file_header(line):
        return line
    if _COMPLEXIPY_FAILED_HEADER_RE.match(stripped):
        out.append(line)
        return None
    if not stripped:
        if pending_header is None:
            out.append(line)
        return pending_header
    if pending_header is not None:
        out.append(pending_header)
    out.append(line)
    return None


def _filter_complexipy_noise(lines: list[str]) -> list[str]:
    out: list[str] = []
    pending_header: str | None = None
    for line in lines:
        pending_header = _step_complexipy_noise(line, pending_header, out)
    while out and not out[-1].strip():
        out.pop()
    return out


def _compact_non_pytest_output(
    lines: list[str],
    *,
    max_total_lines: int,
    fallback_tail: int,
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
    log_rel: str | None,
) -> str:
    is_complexipy = _is_complexipy_output(lines)
    cleaned = _filter_noise_lines(lines)
    if any("Traceback (most recent call last):" in ln for ln in cleaned):
        filtered = _filter_noisy_frames(cleaned, repo_root, stdlib_dirs)
        clipped, omitted = _clip_item_error_aware(
            filtered, max(fallback_tail, max_total_lines)
        )
        snippets = _collect_source_windows([filtered], repo_root)
        out = _append_snippets_and_log(
            clipped,
            snippets,
            overflow=omitted > 0,
            log_rel=log_rel,
        )
        return "\n".join(out)

    effective = _filter_complexipy_noise(cleaned) if is_complexipy else (cleaned or lines)
    collapsed, clone_count = _collapse_clone_lines(effective)
    out = list(collapsed[-fallback_tail:])
    snippets = _collect_source_windows([effective], repo_root)
    out = _append_snippets_and_log(
        out,
        snippets,
        overflow=len(collapsed) > fallback_tail or clone_count > 0,
        log_rel=log_rel,
    )
    return "\n".join(out)


def compact_verify_error(
    stdout: str,
    *,
    max_lines_per_test: int = _DEFAULT_MAX_LINES_PER_TEST,
    max_total_lines: int = _DEFAULT_MAX_TOTAL_LINES,
    fallback_tail: int = _DEFAULT_FALLBACK_TAIL,
    repo_root: Path | None = None,
    write_log: bool = True,
) -> str:
    """Format verification errors preserving failures, local frames, source windows and full log."""
    normalized = normalize_newlines(stdout)
    lines = normalized.splitlines()
    if not lines:
        return ""

    log_rel = write_last_test_log(repo_root, normalized) if write_log else None

    stdlib_dirs = _stdlib_dirs()
    sections = _parse_pytest_sections(lines)
    if not any(title in ("failures", "errors") for title, _, _ in sections):
        return _compact_non_pytest_output(
            lines,
            max_total_lines=max_total_lines,
            fallback_tail=fallback_tail,
            repo_root=repo_root,
            stdlib_dirs=stdlib_dirs,
            log_rel=log_rel,
        )

    detail_blocks, raw_summary = _extract_pytest_blocks(sections, repo_root, stdlib_dirs)
    summary_lines, summary_overflow = _cap_summary_lines(raw_summary)
    budget_for_details = max(_MIN_DETAILS_BUDGET, max_total_lines - len(summary_lines))
    rendered_details, details_overflow = _fit_detail_blocks(
        detail_blocks, max_lines_per_test, budget_for_details
    )
    snippets = _collect_source_windows([blk for _, blk in detail_blocks], repo_root)
    result_lines = _append_snippets_and_log(
        [*rendered_details, *summary_lines],
        snippets,
        overflow=summary_overflow or details_overflow,
        log_rel=log_rel,
    )
    return "\n".join(result_lines) if result_lines else "\n".join(lines[-fallback_tail:])


def _rank_starts_by_quick_ratio(c_lines: list[str], s_lines: list[str]) -> list[int]:
    n = len(s_lines)
    s_text = "\n".join(s_lines)
    scored: list[tuple[float, int]] = []
    max_start = max(0, len(c_lines) - n)
    for start in range(max_start + 1):
        w_text = "\n".join(c_lines[start : start + n])
        quick = difflib.SequenceMatcher(None, s_text, w_text).quick_ratio()
        scored.append((quick, start))
    scored.sort(reverse=True)
    return [start for _, start in scored[:_MAX_SEARCH_CANDIDATES]]


def _find_candidate_starts(c_lines: list[str], s_lines: list[str]) -> list[int]:
    line_positions: dict[str, list[int]] = {}
    for pos, ln in enumerate(c_lines):
        key = ln.strip()
        if key:
            line_positions.setdefault(key, []).append(pos)

    votes: dict[int, int] = {}
    for offset, ln in enumerate(s_lines):
        key = ln.strip()
        if not key:
            continue
        for pos in line_positions.get(key, ()):
            start = max(0, min(len(c_lines) - 1, pos - offset))
            votes[start] = votes.get(start, 0) + 1

    if not votes:
        return _rank_starts_by_quick_ratio(c_lines, s_lines)
    ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)
    return [start for start, _ in ranked[:_MAX_SEARCH_CANDIDATES]]


def _find_best_window(
    c_lines: list[str],
    s_lines: list[str],
    candidate_starts: list[int],
) -> tuple[float, int, int]:
    n = len(s_lines)
    s_text = "\n".join(s_lines)
    win_sizes = sorted({max(1, n - 1), n, n + 1})

    best_ratio = -1.0
    best_start = 0
    best_end = min(len(c_lines), n)
    for start in candidate_starts:
        for w_size in win_sizes:
            end = min(len(c_lines), start + w_size)
            if end <= start:
                continue
            w_text = "\n".join(c_lines[start:end])
            ratio = difflib.SequenceMatcher(None, s_text, w_text).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_start = start
                best_end = end
    return best_ratio, best_start, best_end


def format_search_miss_hint(
    content: str,
    search_block: str,
    rel_path: str,
    *,
    min_ratio: float = _DEFAULT_MIN_SEARCH_RATIO,
    max_diff_lines: int = _DEFAULT_MAX_DIFF_LINES,
    source_label: str | None = None,
) -> str:
    c_lines = content.splitlines()
    s_lines = search_block.splitlines()
    if not c_lines or not s_lines:
        return ""

    candidate_starts = _find_candidate_starts(c_lines, s_lines)
    best_ratio, best_start, best_end = _find_best_window(c_lines, s_lines, candidate_starts)
    if best_ratio < min_ratio:
        return ""

    w_lines = c_lines[best_start:best_end]
    start_1 = best_start + 1
    end_1 = best_end
    display_lines = list(w_lines)
    if len(display_lines) > max_diff_lines:
        omitted = len(display_lines) - max_diff_lines
        display_lines = [*display_lines[:max_diff_lines], f"... (+{omitted} lines)"]

    label = source_label or f"Actual lines on disk in {rel_path}"
    header = (
        f"   {label} "
        f"(lines {start_1}-{end_1}, match {best_ratio:.0%}) — copy into SEARCH:"
    )
    body = "\n".join(f"   {ln}" for ln in display_lines)
    return f"{header}\n{body}"
