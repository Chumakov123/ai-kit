from __future__ import annotations

import ast
import difflib
import json
import os
import re
import sysconfig
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from ai_kit.core.contracts import normalize_newlines
from ai_kit.core.git_repo import norm_sha8, safe_resolve_repo_path

LAST_TEST_LOG_REL = ".ai/last-test.log"
UNDO_MANIFEST_NAME = "manifest.json"

_PYTEST_BANNER_RE = re.compile(r"^={4,}\s+(.+?)\s+={4,}$")
_PYTEST_ITEM_RE = re.compile(r"^_{2,}\s+.+?\s+_{2,}$")
_PYTEST_FINAL_LINE_RE = re.compile(
    r"^(?:\d+\s+(?:failed|passed|error|errors|skipped|xfailed|xpassed|deselected|warnings?)\b"
    r"|!+\s*Interrupted:)"
)
_PY_TB_FILE_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in .*)?$')
_PYTEST_FRAME_RE = re.compile(r"^([^\s].*?):(\d+):(?:\s+in\s+.*|(?:\d+:)?\s+.*)$")
_STDLIB_PATH_RE = re.compile(
    r"(?:^|/)(?:usr/(?:local/)?lib/python\d+(?:\.\d+)?|"
    r"python\d+(?:\.\d+)?/lib|Python\d+/Lib)(?:/|$)",
    re.IGNORECASE,
)
_NOISE_PATH_PARTS = frozenset({".venv", "venv", "site-packages", "dist-packages"})


def _stdlib_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib"):
        raw = paths.get(key)
        if raw:
            try:
                dirs.append(Path(raw).resolve())
            except OSError:
                pass
    try:
        dirs.append(Path(os.__file__).resolve().parent)
    except OSError:
        pass
    return tuple(dict.fromkeys(dirs))


def collect_snapshot_py_files(
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    manifest_name: str = UNDO_MANIFEST_NAME,
) -> list[str]:
    if undo_snapshot is None:
        return []
    manifest_path = undo_snapshot / manifest_name
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    entries = data.get("entries")
    if not isinstance(entries, list):
        return []

    seen: set[str] = set()
    py_files: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_rel = entry.get("rel_path")
        if not isinstance(raw_rel, str) or not raw_rel.endswith(".py"):
            continue
        resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        if not target.is_file():
            continue
        rel_str = posix_rel.as_posix()
        if rel_str not in seen:
            seen.add(rel_str)
            py_files.append(rel_str)
    return py_files


def check_python_syntax(repo_root: Path, rel_paths: Sequence[str]) -> list[str]:
    errors: list[str] = []
    for raw_rel in rel_paths:
        resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        if not target.is_file() or target.suffix != ".py":
            continue
        try:
            source = target.read_bytes()
        except OSError:
            continue
        try:
            ast.parse(source, filename=posix_rel.as_posix())
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            msg = exc.msg or str(exc)
            lines = [f"{posix_rel.as_posix()}:{lineno}: {msg}"]
            if exc.text:
                src_line = exc.text.rstrip("\r\n")
                lines.append(f"    {src_line}")
                if exc.offset and exc.offset >= 1:
                    lines.append(f"    {' ' * (exc.offset - 1)}^")
            errors.append("\n".join(lines))
    return errors


def _is_error_line(line: str) -> bool:
    return bool(re.match(r"^(?:E(?:\s|$)|>\s+)", line))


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

    try:
        resolved = Path(raw_path).resolve()
        for std_dir in stdlib_dirs:
            if resolved == std_dir or std_dir in resolved.parents:
                return True
    except OSError:
        pass
    return False


def _filter_noisy_frames(
    lines: list[str],
    repo_root: Path | None,
    stdlib_dirs: tuple[Path, ...],
) -> list[str]:
    out: list[str] = []
    skipping_frame = False
    for line in lines:
        if _is_error_line(line) or _PYTEST_ITEM_RE.match(line.strip()) or _PYTEST_BANNER_RE.match(
            line.strip()
        ):
            skipping_frame = False
            out.append(line)
            continue

        loc = _extract_frame_location(line)
        if loc is not None:
            raw_path, _ = loc
            if _is_noise_frame_path(raw_path, repo_root, stdlib_dirs):
                skipping_frame = True
                continue
            skipping_frame = False
            out.append(line)
            continue

        if skipping_frame:
            if not line.strip() or line.startswith((" ", "\t")):
                continue
            skipping_frame = False

        out.append(line)
    return out


def _clip_item_error_aware(item_lines: list[str], limit: int) -> tuple[list[str], int]:
    trimmed = list(item_lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    if len(trimmed) <= limit:
        return trimmed, 0

    n = len(trimmed)
    keep: set[int] = {0}
    head_end = min(n, 4)
    for idx in range(1, head_end):
        keep.add(idx)

    error_idxs = [idx for idx, ln in enumerate(trimmed) if _is_error_line(ln)]
    frame_idxs = [
        idx
        for idx, ln in enumerate(trimmed)
        if _extract_frame_location(ln) is not None
    ]

    keep.update(error_idxs)
    keep.update(frame_idxs)

    if error_idxs:
        first_err = error_idxs[0]
        for idx in range(max(1, first_err - 2), first_err):
            keep.add(idx)

    if len(keep) >= limit:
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
        max_kept = max(2, limit - 1)
        keep = set(priority[:max_kept])
    else:
        for idx in range(n - 1, 0, -1):
            if len(keep) >= max(2, limit - 1):
                break
            keep.add(idx)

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
    if prev < n - 1:
        rendered.append(f"... (+{n - 1 - prev} строк)")

    omitted = n - len(ordered)
    return rendered, max(0, omitted)


def _collect_source_windows(
    blocks: Sequence[list[str]],
    repo_root: Path | None,
    *,
    radius: int = 15,
    max_windows: int = 3,
) -> list[str]:
    if repo_root is None:
        return []
    seen: set[tuple[str, int]] = set()
    snippets: list[str] = []

    for block in blocks:
        candidates: list[tuple[Path, PurePosixPath, int]] = []
        last_local: tuple[Path, PurePosixPath, int] | None = None
        for line in block:
            loc = _extract_frame_location(line)
            if loc is None:
                continue
            raw_path, line_no = loc
            resolved = _resolve_repo_file(raw_path, repo_root)
            if resolved is not None:
                last_local = (resolved[0], resolved[1], line_no)
        if last_local is not None:
            candidates.append(last_local)

        for target, posix_rel, line_no in candidates:
            rel_str = posix_rel.as_posix()
            key = (rel_str, line_no)
            if key in seen:
                continue
            seen.add(key)
            try:
                raw_text = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            sha8 = norm_sha8(raw_text)
            file_lines = normalize_newlines(raw_text).splitlines()
            if not file_lines:
                continue
            clamped_line = min(max(1, line_no), len(file_lines))
            start_1 = max(1, clamped_line - radius)
            end_1 = min(len(file_lines), clamped_line + radius)
            out_lines = [
                f"--- {rel_str}:{clamped_line} (строки {start_1}–{end_1}) [sha:{sha8}] ---"
            ]
            for ln_no in range(start_1, end_1 + 1):
                marker = ">" if ln_no == clamped_line else " "
                out_lines.append(f"{marker}{ln_no:4d} | {file_lines[ln_no - 1]}")
            snippets.append("\n".join(out_lines))
            if len(snippets) >= max_windows:
                return snippets
    return snippets


def _write_last_test_log(repo_root: Path | None, stdout: str) -> str | None:
    if repo_root is None:
        return None
    resolved = safe_resolve_repo_path(repo_root, LAST_TEST_LOG_REL, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(normalize_newlines(stdout), encoding="utf-8")
    except OSError:
        return None
    return posix_rel.as_posix()


def compact_verify_error(
    stdout: str,
    *,
    max_lines_per_test: int = 15,
    max_total_lines: int = 75,
    fallback_tail: int = 45,
    repo_root: Path | None = None,
) -> str:
    """Format verification errors preserving failures, local frames, source windows and full log."""
    normalized = normalize_newlines(stdout)
    lines = normalized.splitlines()
    if not lines:
        return ""

    stdlib_dirs = _stdlib_dirs()
    sections: list[tuple[str, str, list[str]]] = []
    cur_title = ""
    cur_banner = ""
    cur_body: list[str] = []

    for line in lines:
        bm = _PYTEST_BANNER_RE.match(line.strip())
        if bm:
            if cur_title:
                sections.append((cur_title, cur_banner, cur_body))
            cur_title = bm.group(1).strip().lower()
            cur_banner = line
            cur_body = []
        elif cur_title:
            cur_body.append(line)

    if cur_title:
        sections.append((cur_title, cur_banner, cur_body))

    has_pytest_failures = any(title in ("failures", "errors") for title, _, _ in sections)
    if not has_pytest_failures:
        if any("Traceback (most recent call last):" in ln for ln in lines):
            filtered = _filter_noisy_frames(lines, repo_root, stdlib_dirs)
            clipped, omitted = _clip_item_error_aware(filtered, max(fallback_tail, max_total_lines))
            overflow = omitted > 0
            snippets = _collect_source_windows([filtered], repo_root)
            out = list(clipped)
            out.extend(snippets)
            if overflow:
                log_rel = _write_last_test_log(repo_root, normalized)
                if log_rel:
                    out.append(f"📄 Полный лог сохранён: {log_rel}")
            return "\n".join(out)

        overflow = len(lines) > fallback_tail
        out = list(lines[-fallback_tail:])
        snippets = _collect_source_windows([lines], repo_root)
        out.extend(snippets)
        if overflow:
            log_rel = _write_last_test_log(repo_root, normalized)
            if log_rel:
                out.append(f"📄 Полный лог сохранён: {log_rel}")
        return "\n".join(out)

    detail_blocks: list[tuple[str, list[str]]] = []
    summary_lines: list[str] = []
    trailing_lines: list[str] = []

    for idx, (title, banner, body) in enumerate(sections):
        is_last = idx == len(sections) - 1
        if title in ("failures", "errors"):
            cur_item: list[str] = []
            first_item = True
            for ln in body:
                if _PYTEST_ITEM_RE.match(ln.strip()):
                    if cur_item:
                        filtered_item = _filter_noisy_frames(cur_item, repo_root, stdlib_dirs)
                        detail_blocks.append((banner if first_item else "", filtered_item))
                        first_item = False
                    cur_item = [ln]
                else:
                    cur_item.append(ln)
            if cur_item:
                filtered_item = _filter_noisy_frames(cur_item, repo_root, stdlib_dirs)
                detail_blocks.append((banner if first_item else "", filtered_item))
        elif title == "short test summary info":
            summary_lines.append(banner)
            for ln in body:
                if ln.strip():
                    summary_lines.append(ln)
        elif title == "warnings summary":
            if is_last:
                for ln in reversed(body):
                    s = ln.strip()
                    if not s or s.startswith("-- Docs:"):
                        break
                    trailing_lines.append(ln)
                trailing_lines.reverse()
        elif is_last:
            summary_lines.append(banner)
            for ln in body:
                if ln.strip():
                    summary_lines.append(ln)

    summary_lines.extend(trailing_lines)
    if not summary_lines and detail_blocks:
        last_item = detail_blocks[-1][1]
        pulled: list[str] = []
        while last_item and (
            not last_item[-1].strip() or _PYTEST_FINAL_LINE_RE.match(last_item[-1].strip())
        ):
            popped = last_item.pop()
            if popped.strip():
                pulled.append(popped)
        pulled.reverse()
        summary_lines.extend(pulled)

    overflow = False
    if len(summary_lines) > 30:
        overflow = True
        summary_lines = [summary_lines[0], *summary_lines[-29:]]

    budget_for_details = max(20, max_total_lines - len(summary_lines))
    rendered_details: list[str] = []
    per_test_limit = max_lines_per_test
    any_clipped = False

    while True:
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
        if omitted_tests == 0 or per_test_limit <= 6:
            if omitted_tests > 0:
                overflow = True
                candidate.append(
                    f"... (ещё {omitted_tests} тестов не поместились; см. summary ниже)"
                )
            any_clipped = clipped_here
            rendered_details = candidate
            break
        per_test_limit = max(6, per_test_limit // 2)

    if any_clipped:
        overflow = True

    result_lines = [*rendered_details, *summary_lines]
    snippets = _collect_source_windows([blk for _, blk in detail_blocks], repo_root)
    result_lines.extend(snippets)

    if overflow:
        log_rel = _write_last_test_log(repo_root, normalized)
        if log_rel:
            result_lines.append(f"📄 Полный лог сохранён: {log_rel}")

    return "\n".join(result_lines) if result_lines else "\n".join(lines[-fallback_tail:])


def format_search_miss_hint(
    content: str,
    search_block: str,
    rel_path: str,
    *,
    min_ratio: float = 0.35,
    max_diff_lines: int = 24,
) -> str:
    c_lines = content.splitlines()
    s_lines = search_block.splitlines()
    if not c_lines or not s_lines:
        return ""

    n = len(s_lines)
    s_text = "\n".join(s_lines)
    s_stripped = [ln.strip() for ln in s_lines]

    line_positions: dict[str, list[int]] = {}
    for pos, ln in enumerate(c_lines):
        key = ln.strip()
        if key:
            line_positions.setdefault(key, []).append(pos)

    votes: dict[int, int] = {}
    for offset, key in enumerate(s_stripped):
        if not key:
            continue
        for pos in line_positions.get(key, ()):
            start = max(0, min(len(c_lines) - 1, pos - offset))
            votes[start] = votes.get(start, 0) + 1

    if votes:
        candidate_starts = [
            start for start, _ in sorted(votes.items(), key=lambda item: item[1], reverse=True)[:12]
        ]
    else:
        scored: list[tuple[float, int]] = []
        max_start = max(0, len(c_lines) - n)
        for start in range(max_start + 1):
            w_text = "\n".join(c_lines[start : start + n])
            quick = difflib.SequenceMatcher(None, s_text, w_text).quick_ratio()
            scored.append((quick, start))
        scored.sort(reverse=True)
        candidate_starts = [start for _, start in scored[:12]]

    best_ratio = -1.0
    best_start = 0
    best_end = min(len(c_lines), n)
    win_sizes = sorted({max(1, n - 1), n, n + 1})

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

    if best_ratio < min_ratio:
        return ""

    w_lines = c_lines[best_start:best_end]
    start_1 = best_start + 1
    end_1 = best_end
    diff_lines = list(
        difflib.unified_diff(
            s_lines,
            w_lines,
            fromfile="SEARCH",
            tofile=f"{rel_path}:{start_1}-{end_1}",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return ""

    if len(diff_lines) > max_diff_lines:
        omitted = len(diff_lines) - max_diff_lines
        diff_lines = [*diff_lines[:max_diff_lines], f"... (+{omitted} строк)"]

    header = (
        f"   💡 Ближайший фрагмент в {rel_path} "
        f"(строки {start_1}–{end_1}, совпадение {best_ratio:.0%}):"
    )
    body = "\n".join(f"   {ln}" for ln in diff_lines)
    return f"{header}\n{body}"
