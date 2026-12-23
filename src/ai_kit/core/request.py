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

AUTO_WINDOW_THRESHOLD = 300
AUTO_WINDOW_LINES = 250
MAX_READ_CHARS = 18000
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
MAX_GREP_IMPORT_LINES = 20
MAX_TEST_OUTPUT_LINES = 45

_TRIVIAL_IMPORT_RE = re.compile(r"^\s*(?:import\s+\S|from\s+\S+\s+import\b)")


@dataclass(slots=True)
class RequestOp:
    kind: str  # "READ" | "SIG" | "GLOB" | "GREP" | "TEST" | "ERROR"
    arg: str
    scope: str = ""
    start_line: int | None = None
    end_line: int | None = None
    error: str = ""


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


def parse_request_ops(text: str) -> list[RequestOp]:
    normalized = normalize_newlines(text)
    if not normalized.strip():
        return []

    ops: list[RequestOp] = []
    in_request = False
    for raw_line in normalized.split("\n"):
        stripped = raw_line.rstrip(" \t")
        if not in_request:
            if stripped == REQUEST_START_MARKER:
                in_request = True
            continue

        if stripped == REQUEST_END_MARKER:
            in_request = False
            continue
        if stripped in (SEARCH_START_MARKER, CONTENT_START_MARKER, REQUEST_START_MARKER):
            ops.append(RequestOp("ERROR", "", error="незакрытый блок REQUEST перед новым маркером"))
            in_request = stripped == REQUEST_START_MARKER
            continue

        body = raw_line.strip()
        if not body or body.startswith("#"):
            continue

        m = REQUEST_LINE_RE.match(body)
        if not m:
            ops.append(RequestOp("ERROR", body, error=f"неизвестная директива: {body}"))
            continue

        kind, raw_arg = m.group(1), m.group(2).strip()
        if kind == "READ":
            path, start, end, err = _parse_read_target(raw_arg)
            if err:
                ops.append(RequestOp("ERROR", raw_arg, error=err))
            else:
                ops.append(RequestOp("READ", path, start_line=start, end_line=end))
        elif kind == "SIG":
            path = raw_arg.strip("`").strip()
            if not path:
                ops.append(RequestOp("ERROR", raw_arg, error="пустой путь для SIG"))
            else:
                ops.append(RequestOp("SIG", path))
        elif kind == "GLOB":
            pat = raw_arg.strip("`").strip()
            if not pat:
                ops.append(RequestOp("ERROR", raw_arg, error="пустая маска для GLOB"))
            else:
                ops.append(RequestOp("GLOB", pat))
        elif kind == "GREP":
            if " | " in raw_arg:
                pattern, scope = raw_arg.rsplit(" | ", 1)
                pattern = pattern.strip()
                scope = scope.strip().strip("`").strip()
            else:
                pattern, scope = raw_arg.strip(), ""
            if not pattern:
                ops.append(RequestOp("ERROR", raw_arg, error="пустой шаблон для GREP"))
            else:
                ops.append(RequestOp("GREP", pattern, scope=scope))
        elif kind == "TEST":
            ops.append(RequestOp("TEST", raw_arg.strip("`").strip()))

    if in_request:
        ops.append(RequestOp("ERROR", "", error="незакрытый блок REQUEST (нет >>>>>>> END)"))
    return ops


def _list_repo_files(repo_root: Path, ignore_pattern: str) -> list[str]:
    files = git_ls_files(repo_root, ["--cached", "--others", "--exclude-standard"])
    if not files:
        files = walk_repo_files(repo_root)
    return [f for f in files if not is_ignored_repo_path(f, ignore_pattern)]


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

    def _slice_numbered(start_idx: int, end_idx: int) -> tuple[str, int]:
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

    lang = _lang_for_path(target)
    if op.start_line is not None and op.end_line is not None:
        if op.start_line > total:
            return (
                f"## File: {rel} [sha:{sha8}] "
                f"(строка {op.start_line} вне диапазона, всего {total} строк)"
            )
        start = op.start_line
        req_end = min(op.end_line, total)
        numbered, end = _slice_numbered(start, req_end)
        header = f"## File: {rel} [sha:{sha8}] (строки {start}-{end} из {total})"
        return f"{header}\n{_code_fence(numbered, lang)}"

    if total > AUTO_WINDOW_THRESHOLD or len(raw) > MAX_READ_CHARS:
        limit_end = min(total, AUTO_WINDOW_LINES)
        numbered, end = _slice_numbered(1, limit_end)
        header = f"## File: {rel} [sha:{sha8}] (показаны строки 1-{end} из {total})"
        sig = extract_signatures(target, max_lines=40)
        parts = [f"{header}\n{_code_fence(numbered, lang)}"]
        if sig:
            parts.append(f"### Сигнатуры `{rel}`\n{_code_fence(sig, lang)}")
        if end < total:
            next_end = min(total, end + AUTO_WINDOW_LINES)
            parts.append(f"> Файл большой — добери нужный участок: `READ: {rel}:{end + 1}-{next_end}`")
        return "\n\n".join(parts)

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

    sig = extract_signatures(target, max_lines=60)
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


def _exec_glob(repo_root: Path, op: RequestOp, ignore_pattern: str) -> str:
    raw_pat = op.arg.replace("\\", "/").strip()
    if raw_pat == ".":
        norm_pat = "**"
    else:
        if _is_unsafe_path_prefix(raw_pat):
            return f"## GLOB: {op.arg}\nОтклонено: путь вне репозитория."
        norm_pat = raw_pat
        while norm_pat.startswith("./"):
            norm_pat = norm_pat[2:]
        if not norm_pat:
            norm_pat = "**"
        cand = repo_root / norm_pat.rstrip("/")
        if cand.is_dir() and "*" not in norm_pat and "?" not in norm_pat:
            norm_pat = norm_pat.rstrip("/") + "/**"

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
        else:
            start = max(1, ln - radius)
            end = min(total, ln + radius)
            if start <= end:
                raw_ranges.append((start, end))

    raw_ranges.sort()
    ranges: list[tuple[int, int]] = []
    for start, end in raw_ranges:
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    return ranges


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
    import_only_shown = 0
    omitted_imports = 0

    for fpath, line_nos in matches_by_file.items():
        resolved = safe_resolve_repo_path(repo_root, fpath, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        rel = posix_rel.as_posix()
        if is_ignored_repo_path(rel, ignore_pattern):
            continue

        raw_lines = raw_by_file.get(fpath, [])
        if not target.is_file():
            if raw_lines:
                if out_lines:
                    out_lines.append("--")
                out_lines.extend(raw_lines)
                match_count += len(raw_lines)
            continue

        try:
            raw = normalize_newlines(target.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            if raw_lines:
                if out_lines:
                    out_lines.append("--")
                out_lines.extend(raw_lines)
                match_count += len(raw_lines)
            continue

        if "\x00" in raw:
            if raw_lines:
                if out_lines:
                    out_lines.append("--")
                out_lines.extend(raw_lines)
                match_count += len(raw_lines)
            continue

        file_lines = raw.splitlines()
        if import_lines_by_file is not None:
            file_imports = set(import_lines_by_file.get(fpath, ()))
        else:
            file_imports = {
                ln
                for ln in line_nos
                if 1 <= ln <= len(file_lines) and _is_trivial_import_line(file_lines[ln - 1])
            }

        is_import_only = bool(line_nos) and all(ln in file_imports for ln in line_nos)
        effective_line_nos = line_nos
        if is_import_only and max_import_only_lines is not None:
            unique_sorted = sorted(set(line_nos))
            remaining_imp = max_import_only_lines - import_only_shown
            if remaining_imp <= 0:
                omitted_imports += len(raw_lines)
                match_count += len(raw_lines)
                continue
            if len(unique_sorted) > remaining_imp:
                effective_line_nos = unique_sorted[:remaining_imp]
                omitted_imports += len(unique_sorted) - remaining_imp
            import_only_shown += len(effective_line_nos)

        ranges = _merge_line_ranges(
            effective_line_nos,
            len(file_lines),
            radius,
            import_line_nos=file_imports,
        )
        if not ranges:
            if raw_lines:
                if out_lines:
                    out_lines.append("--")
                out_lines.extend(raw_lines)
                match_count += len(raw_lines)
            continue

        match_set = set(effective_line_nos)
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

        if block_lines:
            if out_lines:
                out_lines.append("--")
            out_lines.extend(block_lines)
            if not is_import_only:
                used_context = True
            match_count += len(raw_lines)

    if omitted_imports > 0:
        out_lines.append(f"... (+{omitted_imports} строк импорта скрыто)")

    return out_lines, used_context, match_count


def _exec_grep(
    repo_root: Path,
    op: RequestOp,
    ignore_pattern: str,
    *,
    token_budget: int | None = None,
) -> str:
    cmd = ["git", "-C", str(repo_root), "grep", "--untracked", "-n", "-I", "-E", "-e", op.arg]
    if op.scope:
        scope_norm = op.scope.replace("\\", "/").strip()
        if scope_norm != ".":
            if _is_unsafe_path_prefix(scope_norm) or scope_norm.startswith(":"):
                return f"## GREP: {op.arg} | {op.scope}\nОтклонено: путь вне репозитория."
            scope_posix = PurePosixPath(scope_norm)
            if (
                scope_posix.parts
                and scope_posix.parts[0].casefold() == ".git"
            ) or is_inside_undo_dir(scope_posix):
                return f"## GREP: {op.arg} | {op.scope}\nОтклонено: небезопасный путь."
            if "*" not in scope_norm and "?" not in scope_norm:
                resolved = safe_resolve_repo_path(repo_root, scope_norm, reject_symlinks=True)
                if resolved is None:
                    return f"## GREP: {op.arg} | {op.scope}\nОтклонено: небезопасный путь."
                scope_norm = resolved[1].as_posix()
            cmd.extend(["--", scope_norm])

    try:
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"## GREP: {op.arg}\nОшибка запуска git grep: {exc}"

    if res.returncode == 1:
        label = f"{op.arg} | {op.scope}" if op.scope else op.arg
        return f"## GREP: {label}\nСовпадений не найдено."
    if res.returncode != 0:
        err = res.stderr.strip() or f"exit {res.returncode}"
        return f"## GREP: {op.arg}\nОшибка шаблона: {err}"

    filtered: list[str] = []
    matches_by_file: dict[str, list[int]] = {}
    raw_by_file: dict[str, list[str]] = {}
    import_lines_by_file: dict[str, set[int]] = {}
    non_import_files: set[str] = set()
    non_import_matches = 0
    parsed_matches = 0
    resolved_cache: dict[str, bool] = {}

    for raw_line in res.stdout.splitlines():
        if ":" not in raw_line:
            continue
        parts = raw_line.split(":", 2)
        fpath = parts[0]
        if is_ignored_repo_path(fpath, ignore_pattern):
            continue
        if fpath not in resolved_cache:
            resolved = safe_resolve_repo_path(repo_root, fpath, reject_symlinks=True)
            resolved_cache[fpath] = resolved is not None and not is_ignored_repo_path(
                resolved[1].as_posix(), ignore_pattern
            )
        if not resolved_cache[fpath]:
            continue

        line_text = parts[2] if len(parts) == 3 else ""
        if len(raw_line) > MAX_GREP_LINE_LEN:
            raw_line = raw_line[: MAX_GREP_LINE_LEN - 3] + "..."
        filtered.append(raw_line)
        if len(parts) == 3 and parts[1].isdigit():
            line_no = int(parts[1])
            if line_no >= 1:
                matches_by_file.setdefault(fpath, []).append(line_no)
                raw_by_file.setdefault(fpath, []).append(raw_line)
                parsed_matches += 1
                if _is_trivial_import_line(line_text):
                    import_lines_by_file.setdefault(fpath, set()).add(line_no)
                else:
                    non_import_files.add(fpath)
                    non_import_matches += 1

    label = f"{op.arg} | {op.scope}" if op.scope else op.arg
    if not filtered:
        return f"## GREP: {label}\nСовпадений не найдено."

    if (
        1 <= non_import_matches <= GREP_CONTEXT_MAX_MATCHES
        and 1 <= len(non_import_files) <= GREP_CONTEXT_MAX_FILES
        and parsed_matches == len(filtered)
    ):
        max_chars = GREP_CONTEXT_MAX_CHARS
        if token_budget is not None:
            max_chars = min(GREP_CONTEXT_MAX_CHARS, max(600, token_budget * 3))
        max_lines = min(GREP_CONTEXT_MAX_LINES, max(20, max_chars // 45))

        chosen_lines: list[str] | None = None
        chosen_used_ctx = False
        chosen_count = 0
        chosen_radius = GREP_CONTEXT_RADIUS

        for cand_radius in GREP_CONTEXT_RADII:
            ctx_lines, used_ctx, match_count = _build_grep_context_lines(
                repo_root,
                matches_by_file,
                raw_by_file,
                ignore_pattern,
                radius=cand_radius,
                import_lines_by_file=import_lines_by_file,
                max_import_only_lines=MAX_GREP_IMPORT_LINES,
            )
            if not ctx_lines:
                return f"## GREP: {label}\nСовпадений не найдено."
            ctx_chars = sum(len(ln) + 1 for ln in ctx_lines)
            if len(ctx_lines) <= max_lines and ctx_chars <= max_chars:
                chosen_lines = ctx_lines
                chosen_used_ctx = used_ctx
                chosen_count = match_count
                chosen_radius = cand_radius
                break

        if chosen_lines is not None:
            ctx_note = f", контекст ±{chosen_radius}" if chosen_used_ctx else ""
            return (
                f"## GREP: {label} ({chosen_count} совпадений{ctx_note})\n"
                f"{_code_fence(chr(10).join(chosen_lines), 'text')}"
            )

    shown = filtered[:MAX_GREP_RESULTS]
    note = ""
    if len(filtered) > MAX_GREP_RESULTS:
        note = (
            f"\n> Показано {MAX_GREP_RESULTS} из {len(filtered)} совпадений. "
            f"Сузьте: `GREP: {op.arg} | путь/к/папке`."
        )
    body = chr(10).join(shown)
    return f"## GREP: {label} ({len(filtered)} совпадений)\n{_code_fence(body, 'text')}{note}"


def _exec_test(repo_root: Path, op: RequestOp, *, stack: str, allow_test: bool) -> str:
    label = op.arg or "all"
    if not allow_test:
        return (
            f"## TEST: {label}\n"
            "Отклонено: запуск тестов из `REQUEST` выключен "
            "(перезапустите с `ai-apply --watch --allow-test` или `--allow-test`)."
        )

    cmd: list[str] | None = None
    if stack == "python":
        if label.lower() == "ruff":
            ruff_exe = resolve_venv_bin(repo_root, "ruff")
            if not ruff_exe:
                return "## TEST: ruff\n`ruff` не найден в окружении."
            cmd = [ruff_exe, "check", "."]
        else:
            pytest_exe = resolve_venv_bin(repo_root, "pytest")
            if not pytest_exe:
                return f"## TEST: {label}\n`pytest` не найден в окружении."
            if label.lower() in ("all", "."):
                cmd = [pytest_exe, "-q"]
            else:
                if label.startswith("-"):
                    return f"## TEST: {label}\nОтклонено: флаги запрещены."
                resolved = safe_resolve_repo_path(repo_root, label, reject_symlinks=True)
                if resolved is None or not resolved[0].exists():
                    return f"## TEST: {label}\nТестовый путь не найден в репозитории."
                cmd = [pytest_exe, "-q", resolved[1].as_posix()]
    elif stack == "android":
        runner = find_gradle_runner(
            repo_root,
            ["testDebugUnitTest"],
            use_rtk=False,
            require_wrapper=False,
        )
        if runner is None:
            return f"## TEST: {label}\nНе найден ai-gradle / gradlew."
        _, base = runner
        if label.lower() in ("all", "."):
            cmd = base
        elif SAFE_GRADLE_TEST_RE.fullmatch(label):
            cmd = [*base, "--tests", label]
        else:
            return f"## TEST: {label}\nОтклонено: недопустимый фильтр теста."
    else:
        return f"## TEST: {label}\nАвтозапуск тестов для стека `{stack}` не настроен."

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
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"## TEST: {label}\nОшибка запуска: {exc}"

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
        if op.kind == "ERROR":
            block = f"## ERROR\n{op.error}"
        elif op.kind == "READ":
            block = _exec_read(repo_root, op, ignore_pattern)
        elif op.kind == "SIG":
            block = _exec_sig(repo_root, op, ignore_pattern)
        elif op.kind == "GLOB":
            block = _exec_glob(repo_root, op, ignore_pattern)
        elif op.kind == "GREP":
            remaining_tokens = max(0, max_tokens - used_tokens)
            block = _exec_grep(
                repo_root,
                op,
                ignore_pattern,
                token_budget=remaining_tokens,
            )
        elif op.kind == "TEST":
            block = _exec_test(repo_root, op, stack=stack, allow_test=allow_test)
        else:
            block = f"## ERROR\nНеизвестная операция: {op.kind}"

        block_tokens = estimate_tokens(block)
        if used_tokens + block_tokens > max_tokens:
            if len(sections) == 1:
                char_budget = max(200, (max_tokens - used_tokens) * 3)
                clipped = block[:char_budget]
                open_fence = ""
                for ln in clipped.splitlines():
                    stripped_ln = ln.strip()
                    if not open_fence:
                        m_fence = re.match(r"^(`{3,})([^`]*)$", stripped_ln)
                        if m_fence:
                            open_fence = m_fence.group(1)
                    elif (
                        stripped_ln.startswith(open_fence)
                        and set(stripped_ln) == {"`"}
                        and len(stripped_ln) >= len(open_fence)
                    ):
                        open_fence = ""
                if open_fence:
                    clipped += f"\n{open_fence}"
                clipped += f"\n\n> Обрезано по бюджету ~{max_tokens} токенов."
                sections.append(clipped)
            else:
                sections.append(
                    f"> Обрезано по бюджету ~{max_tokens} токенов. "
                    f"Оставшиеся запросы (начиная с `{op.kind}: {op.arg}`) отправь отдельным REQUEST."
                )
            truncated = True
            break

        sections.append(block)
        used_tokens += block_tokens

    if not truncated:
        sections.append(
            "> Для правок выдай FILE:/SEARCH/REPLACE (используя [sha:] из READ) или WRITE:/CONTENT."
        )

    response = "\n\n".join(sections)
    if not check_secrets(response, allow_secrets=allow_secrets):
        return 2, ""

    return 0, response
