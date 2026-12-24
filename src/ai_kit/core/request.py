from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ai_kit.core.android import get_repomix_ignores, is_ignored_repo_path, match_repo_glob
from ai_kit.core.cli_io import estimate_tokens
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    CONTENT_START_MARKER,
    REQUEST_END_MARKER,
    REQUEST_RESPONSE_MARKER,
    REQUEST_START_MARKER,
    SEARCH_START_MARKER,
    is_outgoing_prompt,
    normalize_newlines,
)
from ai_kit.core.git_repo import (
    git_ls_files,
    is_inside_undo_dir,
    norm_sha8,
    safe_resolve_repo_path,
    walk_repo_files,
)
from ai_kit.core.packer import code_fence as _code_fence
from ai_kit.core.packer import lang_for_path as _lang_for_path
from ai_kit.core.secrets import check_secrets
from ai_kit.core.signatures import extract_signatures
from ai_kit.core.stack import detect_stack
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin
from ai_kit.core.verify_output import compact_verify_error

REQUEST_LINE_RE = re.compile(r"^(READ|SIG|GLOB|GREP|TEST):\s*(.*?)[ \t]*$")
RANGE_RE = re.compile(r"^(.*?):(\d+)-(\d+)$")
SINGLE_LINE_RE = re.compile(r"^(.*?):(\d+)$")
SAFE_GRADLE_TEST_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.*]*$")
FENCE_OPEN_RE = re.compile(r"^(`{3,})([^`]*)$")

AUTO_WINDOW_THRESHOLD = 300
AUTO_WINDOW_LINES = 250
MAX_READ_CHARS = 18000
MAX_AUTO_SIG_LINES = 40
MAX_SIG_LINES = 60
SINGLE_LINE_BEFORE = 15
SINGLE_LINE_AFTER = 25
MAX_GLOB_RESULTS = 60
MAX_GREP_RESULTS = 40
MAX_GREP_LINE_LEN = 200
GREP_CONTEXT_MAX_MATCHES = 20
GREP_CONTEXT_MAX_FILES = 10
GREP_CONTEXT_RADIUS = 6
GREP_CONTEXT_RADII = (6, 5, 4, 2)
GREP_CONTEXT_MAX_LINES = 140
GREP_CONTEXT_MAX_CHARS = 9000
MIN_GREP_CONTEXT_CHARS = 600
MIN_GREP_CONTEXT_LINES = 20
GREP_AVG_LINE_CHARS = 45
MAX_GREP_IMPORT_LINES = 20
GREP_TIMEOUT_SECONDS = 10
TEST_TIMEOUT_SECONDS = 60
MAX_TEST_OUTPUT_LINES = 45
MIN_CLIP_CHARS = 200
CHARS_PER_TOKEN_ESTIMATE = 3

_TRIVIAL_IMPORT_RE = re.compile(r"^\s*(?:import\s+\S|from\s+\S+\s+import\b)")


@dataclass(slots=True)
class RequestOp:
    kind: str  # "READ" | "SIG" | "GLOB" | "GREP" | "TEST" | "ERROR"
    arg: str
    scope: str = ""
    start_line: int | None = None
    end_line: int | None = None
    error: str = ""


@dataclass(slots=True)
class _ImportQuotaState:
    shown: int = 0
    omitted: int = 0


@dataclass(slots=True)
class _GrepScanResult:
    filtered: list[str]
    matches_by_file: dict[str, list[int]]
    raw_by_file: dict[str, list[str]]
    import_lines_by_file: dict[str, set[int]]
    non_import_files: set[str]
    non_import_matches: int = 0
    parsed_matches: int = 0


def _parse_read_target(raw: str) -> tuple[str, int | None, int | None, str]:
    cleaned = raw.strip().strip("`").strip()
    if not cleaned:
        return "", None, None, "пустой путь для READ"
    rm = RANGE_RE.match(cleaned)
    if rm:
        path = rm.group(1).strip()
        start = int(rm.group(2))
        end = int(rm.group(3))
        if not path:
            return "", None, None, f"пустой путь в диапазоне '{cleaned}'"
        if start < 1 or end < start:
            return path, None, None, f"некорректный диапазон строк '{start}-{end}'"
        return path, start, end, ""
    sm = SINGLE_LINE_RE.match(cleaned)
    if sm:
        path = sm.group(1).strip()
        line_no = int(sm.group(2))
        if not path:
            return "", None, None, f"пустой путь в '{cleaned}'"
        if line_no < 1:
            return path, None, None, f"некорректный номер строки '{line_no}'"
        return path, max(1, line_no - SINGLE_LINE_BEFORE), line_no + SINGLE_LINE_AFTER, ""
    return cleaned, None, None, ""


def _parse_read_op(raw_arg: str) -> RequestOp:
    path, start, end, err = _parse_read_target(raw_arg)
    if err:
        return RequestOp("ERROR", raw_arg, error=err)
    return RequestOp("READ", path, start_line=start, end_line=end)


def _parse_grep_op(raw_arg: str) -> RequestOp:
    if " | " in raw_arg:
        pattern, raw_scope = raw_arg.rsplit(" | ", 1)
        pattern = pattern.strip()
        scope = raw_scope.strip().strip("`").strip()
    else:
        pattern, scope = raw_arg.strip(), ""
    if not pattern:
        return RequestOp("ERROR", raw_arg, error="пустой шаблон для GREP")
    return RequestOp("GREP", pattern, scope=scope)


def _parse_directive_line(body: str) -> RequestOp:
    match = REQUEST_LINE_RE.match(body)
    if not match:
        return RequestOp("ERROR", body, error=f"неизвестная директива: {body}")

    kind, raw_arg = match.group(1), match.group(2).strip()
    if kind == "READ":
        return _parse_read_op(raw_arg)
    if kind == "GREP":
        return _parse_grep_op(raw_arg)
    cleaned = raw_arg.strip("`").strip()
    if kind == "SIG":
        if not cleaned:
            return RequestOp("ERROR", raw_arg, error="пустой путь для SIG")
        return RequestOp("SIG", cleaned)
    if kind == "GLOB":
        if not cleaned:
            return RequestOp("ERROR", raw_arg, error="пустая маска для GLOB")
        return RequestOp("GLOB", cleaned)
    return RequestOp("TEST", cleaned)


def parse_request_ops(text: str) -> list[RequestOp]:
    normalized = normalize_newlines(text)
    if not normalized.strip():
        return []

    ops: list[RequestOp] = []
    in_request = False
    for raw_line in normalized.split("\n"):
        stripped = raw_line.rstrip(" \t")
        if not in_request:
            in_request = stripped == REQUEST_START_MARKER
            continue
        if stripped == REQUEST_END_MARKER:
            in_request = False
            continue
        if stripped in (SEARCH_START_MARKER, CONTENT_START_MARKER, REQUEST_START_MARKER):
            ops.append(RequestOp("ERROR", "", error="незакрытый блок REQUEST перед новым маркером"))
            in_request = stripped == REQUEST_START_MARKER
            continue
        body = raw_line.strip()
        if body and not body.startswith("#"):
            ops.append(_parse_directive_line(body))

    if in_request:
        ops.append(RequestOp("ERROR", "", error="незакрытый блок REQUEST (нет >>>>>>> END)"))
    return ops


def _list_repo_files(repo_root: Path, ignore_pattern: str) -> list[str]:
    files = git_ls_files(repo_root, ["--cached", "--others", "--exclude-standard"])
    if not files:
        files = walk_repo_files(repo_root)
    return [f for f in files if not is_ignored_repo_path(f, ignore_pattern)]


def _slice_numbered_lines(lines: list[str], start_idx: int, end_idx: int) -> tuple[str, int]:
    chunk_lines: list[str] = []
    chars = 0
    actual_end = start_idx - 1
    for idx in range(start_idx, end_idx + 1):
        entry = f"{idx}| {lines[idx - 1]}"
        if chunk_lines and chars + len(entry) + 1 > MAX_READ_CHARS:
            break
        if not chunk_lines and len(entry) > MAX_READ_CHARS:
            entry = entry[: MAX_READ_CHARS - 3] + "..."
        chunk_lines.append(entry)
        chars += len(entry) + 1
        actual_end = idx
    return "\n".join(chunk_lines), actual_end


def _format_read_range(
    rel: str,
    sha8: str,
    lines: list[str],
    lang: str,
    *,
    start_line: int,
    end_line: int,
) -> str:
    total = len(lines)
    if start_line > total:
        return (
            f"## File: {rel} [sha:{sha8}] "
            f"(строка {start_line} вне диапазона, всего {total} строк)"
        )
    req_end = min(end_line, total)
    numbered, end = _slice_numbered_lines(lines, start_line, req_end)
    header = f"## File: {rel} [sha:{sha8}] (строки {start_line}-{end} из {total})"
    return f"{header}\n{_code_fence(numbered, lang)}"


def _format_read_auto_window(
    target: Path,
    rel: str,
    sha8: str,
    lines: list[str],
    lang: str,
) -> str:
    total = len(lines)
    limit_end = min(total, AUTO_WINDOW_LINES)
    numbered, end = _slice_numbered_lines(lines, 1, limit_end)
    header = f"## File: {rel} [sha:{sha8}] (показаны строки 1-{end} из {total})"
    parts = [f"{header}\n{_code_fence(numbered, lang)}"]
    sig = extract_signatures(target, max_lines=MAX_AUTO_SIG_LINES)
    if sig:
        parts.append(f"### Сигнатуры `{rel}`\n{_code_fence(sig, lang)}")
    if end < total:
        next_end = min(total, end + AUTO_WINDOW_LINES)
        parts.append(f"> Файл большой — добери нужный участок: `READ: {rel}:{end + 1}-{next_end}`")
    return "\n\n".join(parts)


def _exec_read(repo_root: Path, op: RequestOp, ignore_pattern: str) -> str:
    resolved = safe_resolve_repo_path(repo_root, op.arg, reject_symlinks=True)
    if resolved is None:
        return f"## READ: {op.arg}\nОтклонено: небезопасный путь или симлинк вне репозитория."
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return f"## READ: {rel}\nОтклонено: файл исключён политикой безопасности/игнора."
    if not target.is_file():
        return f"## READ: {rel}\nФайл не найден. Попробуйте `GLOB: *{posix_rel.name}`."

    raw = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    sha8 = norm_sha8(raw)
    lines = raw.splitlines()
    total = len(lines)
    if total == 0:
        return f"## File: {rel} [sha:{sha8}] (пустой файл)"

    lang = _lang_for_path(target)
    if op.start_line is not None and op.end_line is not None:
        return _format_read_range(
            rel, sha8, lines, lang, start_line=op.start_line, end_line=op.end_line
        )
    if total > AUTO_WINDOW_THRESHOLD or len(raw) > MAX_READ_CHARS:
        return _format_read_auto_window(target, rel, sha8, lines, lang)

    numbered = "\n".join(f"{idx}| {lines[idx - 1]}" for idx in range(1, total + 1))
    return f"## File: {rel} [sha:{sha8}] ({total} строк)\n{_code_fence(numbered, lang)}"


def _exec_sig(repo_root: Path, op: RequestOp, ignore_pattern: str) -> str:
    resolved = safe_resolve_repo_path(repo_root, op.arg, reject_symlinks=True)
    if resolved is None:
        return f"## SIG: {op.arg}\nОтклонено: небезопасный путь или симлинк вне репозитория."
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return f"## SIG: {rel}\nОтклонено: файл исключён политикой безопасности/игнора."
    if not target.is_file():
        return f"## SIG: {rel}\nФайл не найден. Попробуйте `GLOB: *{posix_rel.name}`."

    sig = extract_signatures(target, max_lines=MAX_SIG_LINES)
    if not sig:
        return (
            f"## SIG: {rel}\n"
            f"AST-сигнатуры не поддерживаются или пусты для этого файла. Используйте `READ: {rel}`."
        )
    raw = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    sha8 = norm_sha8(raw)
    lang = _lang_for_path(target)
    return (
        f"## SIG: {rel} [sha:{sha8}]\n"
        f"{_code_fence(sig, lang)}\n"
        f"> Для полной реализации: `READ: {rel}`"
    )


def _is_unsafe_path_prefix(path_norm: str) -> bool:
    if path_norm.startswith("/") or ".." in path_norm.split("/"):
        return True
    return len(path_norm) >= 2 and path_norm[1] == ":" and path_norm[0].isalpha()


def _normalize_glob_pattern(repo_root: Path, raw_arg: str) -> str | None:
    raw_pat = raw_arg.replace("\\", "/").strip()
    if raw_pat == ".":
        return "**"
    if _is_unsafe_path_prefix(raw_pat):
        return None
    norm_pat = raw_pat
    while norm_pat.startswith("./"):
        norm_pat = norm_pat[2:]
    if not norm_pat:
        return "**"
    cand = repo_root / norm_pat.rstrip("/")
    if cand.is_dir() and "*" not in norm_pat and "?" not in norm_pat:
        return norm_pat.rstrip("/") + "/**"
    return norm_pat


def _exec_glob(repo_root: Path, op: RequestOp, ignore_pattern: str) -> str:
    norm_pat = _normalize_glob_pattern(repo_root, op.arg)
    if norm_pat is None:
        return f"## GLOB: {op.arg}\nОтклонено: путь вне репозитория."

    pool = _list_repo_files(repo_root, ignore_pattern)
    hits = [f for f in pool if match_repo_glob(f, norm_pat)]
    if not hits:
        return f"## GLOB: {op.arg}\nСовпадений не найдено."

    shown = hits[:MAX_GLOB_RESULTS]
    body = "\n".join(shown)
    note = ""
    if len(hits) > MAX_GLOB_RESULTS:
        note = (
            f"\n> Показано {MAX_GLOB_RESULTS} из {len(hits)}. "
            "Сузьте маску: `GLOB: подпапка/маска`."
        )
    return f"## GLOB: {op.arg} ({len(hits)} найдено)\n{_code_fence(body, 'text')}{note}"


def _is_trivial_import_line(line_text: str) -> bool:
    return bool(_TRIVIAL_IMPORT_RE.match(line_text))


def _coalesce_ranges(raw_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    raw_ranges.sort()
    ranges: list[tuple[int, int]] = []
    for start, end in raw_ranges:
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    return ranges


def _merge_line_ranges(
    line_nos: list[int],
    total: int,
    radius: int,
    *,
    import_line_nos: set[int] | None = None,
) -> list[tuple[int, int]]:
    imports = import_line_nos or set()
    raw_ranges: list[tuple[int, int]] = []
    for ln in sorted(set(line_nos)):
        if ln < 1 or ln > total:
            continue
        if ln in imports:
            raw_ranges.append((ln, ln))
            continue
        start = max(1, ln - radius)
        end = min(total, ln + radius)
        if start <= end:
            raw_ranges.append((start, end))
    return _coalesce_ranges(raw_ranges)


def _append_grep_block(out_lines: list[str], block_lines: list[str]) -> None:
    if not block_lines:
        return
    if out_lines:
        out_lines.append("--")
    out_lines.extend(block_lines)


def _read_grep_file_lines(target: Path) -> list[str] | None:
    if not target.is_file():
        return None
    try:
        raw = normalize_newlines(target.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    if "\x00" in raw:
        return None
    return raw.splitlines()


def _resolve_file_imports(
    line_nos: list[int],
    file_lines: list[str],
    precomputed: set[int] | None,
) -> set[int]:
    if precomputed is not None:
        return set(precomputed)
    return {
        ln
        for ln in line_nos
        if 1 <= ln <= len(file_lines) and _is_trivial_import_line(file_lines[ln - 1])
    }


def _apply_import_line_quota(
    line_nos: list[int],
    is_import_only: bool,
    max_import_only_lines: int | None,
    raw_count: int,
    quota: _ImportQuotaState,
) -> list[int] | None:
    if not is_import_only or max_import_only_lines is None:
        return line_nos
    unique_sorted = sorted(set(line_nos))
    remaining_imp = max_import_only_lines - quota.shown
    if remaining_imp <= 0:
        quota.omitted += raw_count
        return None
    if len(unique_sorted) > remaining_imp:
        quota.omitted += len(unique_sorted) - remaining_imp
        effective = unique_sorted[:remaining_imp]
    else:
        effective = unique_sorted
    quota.shown += len(effective)
    return effective


def _format_grep_ranges(
    rel: str,
    file_lines: list[str],
    ranges: list[tuple[int, int]],
    match_set: set[int],
) -> list[str]:
    block_lines: list[str] = []
    for r_idx, (start, end) in enumerate(ranges):
        if r_idx > 0:
            block_lines.append("--")
        for idx in range(start, end + 1):
            sep = ":" if idx in match_set else "-"
            entry = f"{rel}{sep}{idx}{sep}{file_lines[idx - 1]}"
            if len(entry) > MAX_GREP_LINE_LEN:
                entry = entry[: MAX_GREP_LINE_LEN - 3] + "..."
            block_lines.append(entry)
    return block_lines


def _build_single_file_grep_context(
    repo_root: Path,
    fpath: str,
    line_nos: list[int],
    raw_lines: list[str],
    ignore_pattern: str,
    *,
    radius: int,
    import_lines_by_file: dict[str, set[int]] | None,
    max_import_only_lines: int | None,
    quota: _ImportQuotaState,
) -> tuple[list[str], bool, int]:
    resolved = safe_resolve_repo_path(repo_root, fpath, reject_symlinks=True)
    if resolved is None:
        return [], False, 0
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return [], False, 0

    file_lines = _read_grep_file_lines(target)
    if file_lines is None:
        return list(raw_lines), False, len(raw_lines)

    precomputed: set[int] | None = None
    if import_lines_by_file is not None:
        precomputed = set(import_lines_by_file.get(fpath, ()))
    file_imports = _resolve_file_imports(line_nos, file_lines, precomputed)
    is_import_only = bool(line_nos) and all(ln in file_imports for ln in line_nos)
    effective_line_nos = _apply_import_line_quota(
        line_nos,
        is_import_only,
        max_import_only_lines,
        len(raw_lines),
        quota,
    )
    if effective_line_nos is None:
        return [], False, len(raw_lines)

    ranges = _merge_line_ranges(
        effective_line_nos,
        len(file_lines),
        radius,
        import_line_nos=file_imports,
    )
    if not ranges:
        return list(raw_lines), False, len(raw_lines)

    block_lines = _format_grep_ranges(rel, file_lines, ranges, set(effective_line_nos))
    file_used_ctx = bool(block_lines) and not is_import_only
    return block_lines, file_used_ctx, len(raw_lines)


def _build_grep_context_lines(
    repo_root: Path,
    matches_by_file: dict[str, list[int]],
    raw_by_file: dict[str, list[str]],
    ignore_pattern: str,
    *,
    radius: int = GREP_CONTEXT_RADIUS,
    import_lines_by_file: dict[str, set[int]] | None = None,
    max_import_only_lines: int | None = None,
) -> tuple[list[str], bool, int]:
    out_lines: list[str] = []
    used_context = False
    match_count = 0
    quota = _ImportQuotaState()

    for fpath, line_nos in matches_by_file.items():
        block_lines, file_used_ctx, file_count = _build_single_file_grep_context(
            repo_root,
            fpath,
            line_nos,
            raw_by_file.get(fpath, []),
            ignore_pattern,
            radius=radius,
            import_lines_by_file=import_lines_by_file,
            max_import_only_lines=max_import_only_lines,
            quota=quota,
        )
        _append_grep_block(out_lines, block_lines)
        used_context = used_context or file_used_ctx
        match_count += file_count

    if quota.omitted > 0:
        out_lines.append(f"... (+{quota.omitted} строк импорта скрыто)")

    return out_lines, used_context, match_count


def _resolve_grep_scope(repo_root: Path, raw_scope: str) -> tuple[str | None, str | None]:
    if not raw_scope:
        return None, None
    scope_norm = raw_scope.replace("\\", "/").strip()
    if scope_norm == ".":
        return None, None
    if _is_unsafe_path_prefix(scope_norm) or scope_norm.startswith(":"):
        return None, "Отклонено: путь вне репозитория."
    scope_posix = PurePosixPath(scope_norm)
    is_git_dir = bool(scope_posix.parts) and scope_posix.parts[0].casefold() == ".git"
    if is_git_dir or is_inside_undo_dir(scope_posix):
        return None, "Отклонено: небезопасный путь."
    if "*" not in scope_norm and "?" not in scope_norm:
        resolved = safe_resolve_repo_path(repo_root, scope_norm, reject_symlinks=True)
        if resolved is None:
            return None, "Отклонено: небезопасный путь."
        scope_norm = resolved[1].as_posix()
    return scope_norm, None


def _run_git_grep(
    repo_root: Path,
    pattern: str,
    scope_arg: str | None,
    label: str,
) -> tuple[list[str] | None, str | None]:
    cmd = ["git", "-C", str(repo_root), "grep", "--untracked", "-n", "-I", "-E", "-e", pattern]
    if scope_arg is not None:
        cmd.extend(["--", scope_arg])
    try:
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GREP_TIMEOUT_SECONDS,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return None, f"## GREP: {pattern}\nОшибка запуска git grep: {exc}"

    if res.returncode == 1:
        return None, f"## GREP: {label}\nСовпадений не найдено."
    if res.returncode != 0:
        err = res.stderr.strip() or f"exit {res.returncode}"
        return None, f"## GREP: {pattern}\nОшибка шаблона: {err}"
    return res.stdout.splitlines(), None


def _is_allowed_grep_file(
    repo_root: Path,
    fpath: str,
    ignore_pattern: str,
    resolved_cache: dict[str, bool],
) -> bool:
    if is_ignored_repo_path(fpath, ignore_pattern):
        return False
    if fpath not in resolved_cache:
        resolved = safe_resolve_repo_path(repo_root, fpath, reject_symlinks=True)
        resolved_cache[fpath] = resolved is not None and not is_ignored_repo_path(
            resolved[1].as_posix(), ignore_pattern
        )
    return resolved_cache[fpath]


def _record_grep_scan_line(
    repo_root: Path,
    raw_line: str,
    ignore_pattern: str,
    scan: _GrepScanResult,
    resolved_cache: dict[str, bool],
) -> None:
    if ":" not in raw_line:
        return
    parts = raw_line.split(":", 2)
    fpath = parts[0]
    if not _is_allowed_grep_file(repo_root, fpath, ignore_pattern, resolved_cache):
        return

    line_text = parts[2] if len(parts) == 3 else ""
    clipped = (
        raw_line[: MAX_GREP_LINE_LEN - 3] + "..."
        if len(raw_line) > MAX_GREP_LINE_LEN
        else raw_line
    )
    scan.filtered.append(clipped)
    if len(parts) != 3 or not parts[1].isdigit():
        return
    line_no = int(parts[1])
    if line_no < 1:
        return
    scan.matches_by_file.setdefault(fpath, []).append(line_no)
    scan.raw_by_file.setdefault(fpath, []).append(clipped)
    scan.parsed_matches += 1
    if _is_trivial_import_line(line_text):
        scan.import_lines_by_file.setdefault(fpath, set()).add(line_no)
        return
    scan.non_import_files.add(fpath)
    scan.non_import_matches += 1


def _scan_grep_output(
    repo_root: Path,
    raw_lines: list[str],
    ignore_pattern: str,
) -> _GrepScanResult:
    scan = _GrepScanResult(
        filtered=[],
        matches_by_file={},
        raw_by_file={},
        import_lines_by_file={},
        non_import_files=set(),
    )
    resolved_cache: dict[str, bool] = {}
    for raw_line in raw_lines:
        _record_grep_scan_line(repo_root, raw_line, ignore_pattern, scan, resolved_cache)
    return scan


def _calc_grep_context_limits(token_budget: int | None) -> tuple[int, int]:
    max_chars = GREP_CONTEXT_MAX_CHARS
    if token_budget is not None:
        max_chars = min(
            GREP_CONTEXT_MAX_CHARS,
            max(MIN_GREP_CONTEXT_CHARS, token_budget * CHARS_PER_TOKEN_ESTIMATE),
        )
    max_lines = min(
        GREP_CONTEXT_MAX_LINES,
        max(MIN_GREP_CONTEXT_LINES, max_chars // GREP_AVG_LINE_CHARS),
    )
    return max_chars, max_lines


def _format_grep_context_block(
    label: str,
    ctx_lines: list[str],
    match_count: int,
    radius: int,
    used_ctx: bool,
) -> str:
    ctx_note = f", контекст ±{radius}" if used_ctx else ""
    return (
        f"## GREP: {label} ({match_count} совпадений{ctx_note})\n"
        f"{_code_fence(chr(10).join(ctx_lines), 'text')}"
    )


def _try_format_grep_context(
    repo_root: Path,
    label: str,
    scan: _GrepScanResult,
    ignore_pattern: str,
    token_budget: int | None,
) -> str | None:
    if not (
        1 <= scan.non_import_matches <= GREP_CONTEXT_MAX_MATCHES
        and 1 <= len(scan.non_import_files) <= GREP_CONTEXT_MAX_FILES
        and scan.parsed_matches == len(scan.filtered)
    ):
        return None

    max_chars, max_lines = _calc_grep_context_limits(token_budget)
    for cand_radius in GREP_CONTEXT_RADII:
        ctx_lines, used_ctx, match_count = _build_grep_context_lines(
            repo_root,
            scan.matches_by_file,
            scan.raw_by_file,
            ignore_pattern,
            radius=cand_radius,
            import_lines_by_file=scan.import_lines_by_file,
            max_import_only_lines=MAX_GREP_IMPORT_LINES,
        )
        if not ctx_lines:
            return f"## GREP: {label}\nСовпадений не найдено."
        ctx_chars = sum(len(ln) + 1 for ln in ctx_lines)
        if len(ctx_lines) <= max_lines and ctx_chars <= max_chars:
            return _format_grep_context_block(label, ctx_lines, match_count, cand_radius, used_ctx)
    return None


def _exec_grep(
    repo_root: Path,
    op: RequestOp,
    ignore_pattern: str,
    *,
    token_budget: int | None = None,
) -> str:
    label = f"{op.arg} | {op.scope}" if op.scope else op.arg
    scope_arg, scope_err = _resolve_grep_scope(repo_root, op.scope)
    if scope_err is not None:
        return f"## GREP: {label}\n{scope_err}"

    raw_lines, run_err = _run_git_grep(repo_root, op.arg, scope_arg, label)
    if run_err is not None or raw_lines is None:
        return run_err or f"## GREP: {label}\nСовпадений не найдено."

    scan = _scan_grep_output(repo_root, raw_lines, ignore_pattern)
    if not scan.filtered:
        return f"## GREP: {label}\nСовпадений не найдено."

    ctx_block = _try_format_grep_context(repo_root, label, scan, ignore_pattern, token_budget)
    if ctx_block is not None:
        return ctx_block

    shown = scan.filtered[:MAX_GREP_RESULTS]
    note = ""
    if len(scan.filtered) > MAX_GREP_RESULTS:
        note = (
            f"\n> Показано {MAX_GREP_RESULTS} из {len(scan.filtered)} совпадений. "
            f"Сузьте: `GREP: {op.arg} | путь/к/папке`."
        )
    body = chr(10).join(shown)
    return (
        f"## GREP: {label} ({len(scan.filtered)} совпадений)\n"
        f"{_code_fence(body, 'text')}{note}"
    )


def _build_python_test_cmd(repo_root: Path, label: str) -> tuple[list[str] | None, str | None]:
    if label.lower() == "ruff":
        ruff_exe = resolve_venv_bin(repo_root, "ruff")
        if not ruff_exe:
            return None, "## TEST: ruff\n`ruff` не найден в окружении."
        return [ruff_exe, "check", "."], None

    pytest_exe = resolve_venv_bin(repo_root, "pytest")
    if not pytest_exe:
        return None, f"## TEST: {label}\n`pytest` не найден в окружении."
    if label.lower() in ("all", "."):
        return [pytest_exe, "-q"], None
    if label.startswith("-"):
        return None, f"## TEST: {label}\nОтклонено: флаги запрещены."
    resolved = safe_resolve_repo_path(repo_root, label, reject_symlinks=True)
    if resolved is None or not resolved[0].exists():
        return None, f"## TEST: {label}\nТестовый путь не найден в репозитории."
    return [pytest_exe, "-q", resolved[1].as_posix()], None


def _build_android_test_cmd(repo_root: Path, label: str) -> tuple[list[str] | None, str | None]:
    runner = find_gradle_runner(
        repo_root,
        ["testDebugUnitTest"],
        use_rtk=False,
        require_wrapper=False,
    )
    if runner is None:
        return None, f"## TEST: {label}\nНе найден ai-gradle / gradlew."
    _, base = runner
    if label.lower() in ("all", "."):
        return base, None
    if SAFE_GRADLE_TEST_RE.fullmatch(label):
        return [*base, "--tests", label], None
    return None, f"## TEST: {label}\nОтклонено: недопустимый фильтр теста."


def _build_test_cmd(
    repo_root: Path,
    label: str,
    stack: str,
) -> tuple[list[str] | None, str | None]:
    if stack == "python":
        return _build_python_test_cmd(repo_root, label)
    if stack == "android":
        return _build_android_test_cmd(repo_root, label)
    return None, f"## TEST: {label}\nАвтозапуск тестов для стека `{stack}` не настроен."


def _format_test_result(
    repo_root: Path,
    label: str,
    res: subprocess.CompletedProcess[str],
) -> str:
    if res.returncode == 0:
        body = "\n".join(res.stdout.splitlines()[-MAX_TEST_OUTPUT_LINES:]).strip()
        status = "OK"
    else:
        body = compact_verify_error(
            res.stdout,
            fallback_tail=MAX_TEST_OUTPUT_LINES,
            repo_root=repo_root,
        ).strip()
        status = f"FAILED (exit {res.returncode})"
    body = body or "(вывод пуст)"
    return f"## TEST: {label} — {status}\n{_code_fence(body, 'text')}"


def _exec_test(repo_root: Path, op: RequestOp, *, stack: str, allow_test: bool) -> str:
    label = op.arg or "all"
    if not allow_test:
        return (
            f"## TEST: {label}\n"
            "Отклонено: запуск тестов из `REQUEST` выключен "
            "(перезапустите с `ai-apply --watch --allow-test` или `--allow-test`)."
        )

    cmd, err = _build_test_cmd(repo_root, label, stack)
    if err is not None or cmd is None:
        return err or f"## TEST: {label}\nНе удалось сформировать команду запуска."

    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TEST_TIMEOUT_SECONDS,
        )
    except (subprocess.SubprocessError, OSError):
        return f"## TEST: {label}\nОшибка запуска: не удалось выполнить команду."

    return _format_test_result(repo_root, label, res)


def _execute_single_op(
    repo_root: Path,
    op: RequestOp,
    *,
    ignore_pattern: str,
    stack: str,
    allow_test: bool,
    remaining_tokens: int,
) -> str:
    if op.kind == "ERROR":
        return f"## ERROR\n{op.error}"
    if op.kind == "READ":
        return _exec_read(repo_root, op, ignore_pattern)
    if op.kind == "SIG":
        return _exec_sig(repo_root, op, ignore_pattern)
    if op.kind == "GLOB":
        return _exec_glob(repo_root, op, ignore_pattern)
    if op.kind == "GREP":
        return _exec_grep(repo_root, op, ignore_pattern, token_budget=remaining_tokens)
    if op.kind == "TEST":
        return _exec_test(repo_root, op, stack=stack, allow_test=allow_test)
    return f"## ERROR\nНеизвестная операция: {op.kind}"


def _close_unterminated_fence(text: str) -> str:
    open_fence = ""
    for ln in text.splitlines():
        stripped_ln = ln.strip()
        if not open_fence:
            m_fence = FENCE_OPEN_RE.match(stripped_ln)
            if m_fence:
                open_fence = m_fence.group(1)
        elif (
            stripped_ln.startswith(open_fence)
            and set(stripped_ln) == {"`"}
            and len(stripped_ln) >= len(open_fence)
        ):
            open_fence = ""
    if open_fence:
        return f"{text}\n{open_fence}"
    return text


def _clip_first_block_to_budget(block: str, max_tokens: int, used_tokens: int) -> str:
    char_budget = max(MIN_CLIP_CHARS, (max_tokens - used_tokens) * CHARS_PER_TOKEN_ESTIMATE)
    clipped = _close_unterminated_fence(block[:char_budget])
    return f"{clipped}\n\n> Обрезано по бюджету ~{max_tokens} токенов."


def execute_request_text(
    request_text: str,
    repo_root: Path,
    *,
    max_tokens: int = 16000,
    allow_test: bool = False,
    allow_secrets: bool = False,
) -> tuple[int, str]:
    """Execute read-only/allowlisted REQUEST blocks and return (exit_code, response_markdown)."""
    if is_outgoing_prompt(request_text):
        return 2, ""

    ops = parse_request_ops(request_text)
    if not ops:
        return 1, "Блоки REQUEST не найдены."

    cfg = load_config(repo_root)
    stack = detect_stack(repo_root)
    ignore_pattern = get_repomix_ignores(stack, cfg.extra_excludes)

    sections: list[str] = [REQUEST_RESPONSE_MARKER]
    used_tokens = estimate_tokens(REQUEST_RESPONSE_MARKER)
    truncated = False

    for op in ops:
        block = _execute_single_op(
            repo_root,
            op,
            ignore_pattern=ignore_pattern,
            stack=stack,
            allow_test=allow_test,
            remaining_tokens=max(0, max_tokens - used_tokens),
        )
        block_tokens = estimate_tokens(block)
        if used_tokens + block_tokens > max_tokens:
            if len(sections) == 1:
                sections.append(_clip_first_block_to_budget(block, max_tokens, used_tokens))
            else:
                sections.append(
                    f"> Обрезано по бюджету ~{max_tokens} токенов. "
                    f"Оставшиеся запросы (начиная с `{op.kind}: {op.arg}`) "
                    "отправь отдельным REQUEST."
                )
            truncated = True
            break

        sections.append(block)
        used_tokens += block_tokens

    if not truncated:
        sections.append(
            "> Для правок выдай FILE:/SEARCH/REPLACE (используя [sha:] из READ) "
            "или WRITE:/CONTENT."
        )

    response = "\n\n".join(sections)
    if not check_secrets(response, allow_secrets=allow_secrets):
        return 2, ""

    return 0, response
