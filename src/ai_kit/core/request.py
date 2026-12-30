from __future__ import annotations

import difflib
import hashlib
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, replace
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
from ai_kit.core.signatures import extract_signatures, resolve_python_symbol_range
from ai_kit.core.stack import detect_stack
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin
from ai_kit.core.verify_output import compact_verify_error

REQUEST_LINE_RE = re.compile(r"^(READ|SIG|GLOB|GREP|TEST):\s*(.*?)[ \t]*$")
RANGE_RE = re.compile(r"^(.*?):(\d+)-(\d+)$")
SINGLE_LINE_RE = re.compile(r"^(.*?):(\d+)$")
SAFE_GRADLE_TEST_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.*]*$")
FENCE_OPEN_RE = re.compile(r"^(`{3,})([^`]*)$")
SHA_TAG_RE = re.compile(r"\[sha:([^\]]*)\]\s*$")
SHA_HEX_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")

MAX_READ_CHARS = 18000
MAX_AUTO_SIG_LINES = 40
MAX_SIG_LINES = 120
SINGLE_LINE_BEFORE = 15
SINGLE_LINE_AFTER = 25
READ_EOF_EXTEND_LINES = 25
MAX_GLOB_RESULTS = 80
GLOB_COLLAPSE_THRESHOLD = 70
MAX_PATH_SUGGESTIONS = 3
MAX_GREP_RESULTS = 40
MAX_GREP_PER_FILE = 8
TESTS_MAX_GREP_PER_FILE = 20
MAX_GREP_SUMMARY_FILES = 30
MAX_GREP_LINE_LEN = 200
GREP_CONTEXT_MAX_MATCHES = 15
TESTS_GREP_CONTEXT_MAX_MATCHES = 35
GREP_CONTEXT_MAX_FILES = 10
GREP_CONTEXT_RADIUS = 2
GREP_CONTEXT_RADII = (2,)
GREP_CONTEXT_MAX_LINES = 140
TESTS_GREP_CONTEXT_MAX_LINES = 200
GREP_CONTEXT_MAX_CHARS = 9000
MIN_GREP_CONTEXT_CHARS = 600
MIN_GREP_CONTEXT_LINES = 20
GREP_AVG_LINE_CHARS = 45
MAX_GREP_IMPORT_LINES = 20
GREP_TIMEOUT_SECONDS = 10
TEST_TIMEOUT_SECONDS = 60
MAX_TEST_OUTPUT_LINES = 45
COMPACT_TEST_OUTPUT_LINES = 15
MIN_CLIP_CHARS = 200
CHARS_PER_TOKEN_ESTIMATE = 3
MANIFEST_BASE_TOKENS = 40
MANIFEST_PER_OP_TOKENS = 20
MIN_READ_BUDGET_TOKENS = 60
EOF_MARKER = "<!-- EOF -->"

_TRIVIAL_IMPORT_RE = re.compile(r"^\s*(?:import\s+\S|from\s+\S+\s+import\b)")


@dataclass(slots=True)
class RequestOp:
    kind: str  # "READ" | "SIG" | "GLOB" | "GREP" | "TEST" | "ERROR"
    arg: str
    scope: str = ""
    start_line: int | None = None
    end_line: int | None = None
    expected_sha: str = ""
    error: str = ""
    symbol: str = ""

    def describe(self) -> str:
        """Return a canonical single-line directive description for manifests."""
        if self.kind == "READ":
            return _describe_target_with_sha(
                "READ",
                self.arg,
                self.start_line,
                self.end_line,
                self.expected_sha,
                self.symbol,
            )
        if self.kind == "SIG":
            return _describe_target_with_sha("SIG", self.arg, None, None, self.expected_sha)
        if self.kind == "GREP":
            target = f"{self.arg} | {self.scope}" if self.scope else self.arg
            return f"GREP: {target}"
        if self.kind == "ERROR":
            return f"ERROR: {self.error or self.arg}"
        return f"{self.kind}: {self.arg}" if self.arg else self.kind


def _format_selector(
    start_line: int | None,
    end_line: int | None,
    symbol: str = "",
) -> str:
    if symbol:
        return f"::{symbol}"
    if start_line is not None and end_line is not None:
        return f":{start_line}-{end_line}"
    return ""


def _describe_target_with_sha(
    kind: str,
    arg: str,
    start_line: int | None,
    end_line: int | None,
    expected_sha: str,
    symbol: str = "",
) -> str:
    target = f"{arg}{_format_selector(start_line, end_line, symbol)}"
    if expected_sha:
        target = f"{target} [sha:{expected_sha}]"
    return f"{kind}: {target}"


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


@dataclass(slots=True)
class _OpResult:
    text: str
    status: str  # "OK" | "UNCHANGED" | "TRUNCATED" | "OMITTED" | "DENIED" | "ERROR"
    detail: str = ""
    has_context: bool = False
    cache_key: tuple[str, str, str, str] | None = None


def _extract_expected_sha(raw: str) -> tuple[str, str, str]:
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == "`" and cleaned[-1] == "`":
        cleaned = cleaned[1:-1].strip()
    match = SHA_TAG_RE.search(cleaned)
    if match:
        raw_sha = match.group(1)
        if not SHA_HEX_RE.fullmatch(raw_sha):
            return "", "", f"invalid sha tag '[sha:{raw_sha}]' (expected 8-64 hex chars)"
        target = cleaned[: match.start()].strip().strip("`").strip()
        if "[sha:" in target:
            return "", "", "invalid sha tag: duplicate or misplaced [sha:...]"
        return target, raw_sha.lower(), ""
    if "[sha:" in cleaned:
        return "", "", "invalid sha tag: expected trailing [sha:<8-64 hex>]"
    return cleaned.strip("`").strip(), "", ""


def _parse_symbolic_read_target(
    cleaned: str,
    expected_sha: str,
) -> tuple[str, int | None, int | None, str, str, str]:
    path_part, sym_part = cleaned.split("::", 1)
    path = path_part.strip().strip("`").strip()
    symbol = sym_part.strip().strip("`").strip()
    if not path:
        return "", None, None, "", "", "empty path for READ"
    if not symbol:
        return path, None, None, "", "", "empty symbol for READ"
    if "::" in symbol:
        return path, None, None, "", "", f"invalid symbol '{symbol}'"
    return path, None, None, expected_sha, symbol, ""


def _parse_read_target(raw: str) -> tuple[str, int | None, int | None, str, str, str]:
    cleaned, expected_sha, sha_err = _extract_expected_sha(raw)
    if sha_err:
        return "", None, None, "", "", sha_err
    if not cleaned:
        return "", None, None, "", "", "empty path for READ"
    if "::" in cleaned:
        return _parse_symbolic_read_target(cleaned, expected_sha)
    rm = RANGE_RE.match(cleaned)
    if rm:
        path = rm.group(1).strip()
        start = int(rm.group(2))
        end = int(rm.group(3))
        if not path:
            return "", None, None, "", "", f"empty path in range '{cleaned}'"
        if start < 1 or end < start:
            return path, None, None, "", "", f"invalid line range '{start}-{end}'"
        return path, start, end, expected_sha, "", ""
    sm = SINGLE_LINE_RE.match(cleaned)
    if sm:
        path = sm.group(1).strip()
        line_no = int(sm.group(2))
        if not path:
            return "", None, None, "", "", f"empty path in '{cleaned}'"
        if line_no < 1:
            return path, None, None, "", "", f"invalid line number '{line_no}'"
        return (
            path,
            max(1, line_no - SINGLE_LINE_BEFORE),
            line_no + SINGLE_LINE_AFTER,
            expected_sha,
            "",
            "",
        )
    return cleaned, None, None, expected_sha, "", ""


def _parse_read_op(raw_arg: str) -> RequestOp:
    path, start, end, expected_sha, symbol, err = _parse_read_target(raw_arg)
    if err:
        return RequestOp("ERROR", raw_arg, error=err)
    return RequestOp(
        "READ",
        path,
        start_line=start,
        end_line=end,
        expected_sha=expected_sha,
        symbol=symbol,
    )


def _parse_grep_op(raw_arg: str) -> RequestOp:
    if " | " in raw_arg:
        pattern, raw_scope = raw_arg.rsplit(" | ", 1)
        pattern = pattern.strip()
        scope = raw_scope.strip().strip("`").strip()
    else:
        pattern, scope = raw_arg.strip(), ""
    if not pattern:
        return RequestOp("ERROR", raw_arg, error="empty pattern for GREP")
    return RequestOp("GREP", pattern, scope=scope)


def _parse_directive_line(body: str) -> RequestOp:
    match = REQUEST_LINE_RE.match(body)
    if not match:
        return RequestOp("ERROR", body, error=f"unknown directive: {body}")

    kind, raw_arg = match.group(1), match.group(2).strip()
    if kind == "READ":
        return _parse_read_op(raw_arg)
    if kind == "GREP":
        return _parse_grep_op(raw_arg)
    if kind == "SIG":
        target, expected_sha, sha_err = _extract_expected_sha(raw_arg)
        if sha_err:
            return RequestOp("ERROR", raw_arg, error=sha_err)
        if not target:
            return RequestOp("ERROR", raw_arg, error="empty path for SIG")
        return RequestOp("SIG", target, expected_sha=expected_sha)
    cleaned = raw_arg.strip("`").strip()
    if kind == "GLOB":
        if not cleaned:
            return RequestOp("ERROR", raw_arg, error="empty pattern for GLOB")
        return RequestOp("GLOB", cleaned)
    return RequestOp("TEST", cleaned)


def _parse_request_block_line(
    raw_line: str,
    stripped: str,
    ops: list[RequestOp],
    block_has_ops: bool,
) -> tuple[bool, bool]:
    if stripped == REQUEST_END_MARKER:
        if not block_has_ops:
            ops.append(RequestOp("ERROR", "", error="empty REQUEST block"))
        return False, False
    if stripped in (SEARCH_START_MARKER, CONTENT_START_MARKER, REQUEST_START_MARKER):
        ops.append(RequestOp("ERROR", "", error="unclosed REQUEST block before new marker"))
        return stripped == REQUEST_START_MARKER, False
    body = raw_line.strip()
    if body and not body.startswith("#"):
        ops.append(_parse_directive_line(body))
        return True, True
    return True, block_has_ops


def parse_request_ops(text: str) -> list[RequestOp]:
    normalized = normalize_newlines(text)
    if not normalized.strip():
        return []

    ops: list[RequestOp] = []
    in_request = False
    block_has_ops = False
    for raw_line in normalized.split("\n"):
        stripped = raw_line.rstrip(" \t")
        if in_request:
            in_request, block_has_ops = _parse_request_block_line(
                raw_line, stripped, ops, block_has_ops
            )
        elif stripped == REQUEST_START_MARKER:
            in_request = True
            block_has_ops = False

    if in_request:
        ops.append(RequestOp("ERROR", "", error="unclosed REQUEST block (missing >>>>>>> END)"))
    return ops


@dataclass(slots=True)
class _LoadedFile:
    norm_text: str
    sha8: str
    lines: list[str]
    meta_tags: tuple[str, ...]


def _list_repo_files(repo_root: Path, ignore_pattern: str) -> list[str]:
    files = git_ls_files(repo_root, ["--cached", "--others", "--exclude-standard"])
    if not files:
        files = walk_repo_files(repo_root)
    seen: set[str] = set()
    result: list[str] = []
    for raw_path in files:
        norm_path = raw_path.replace("\\", "/")
        while norm_path.startswith("./"):
            norm_path = norm_path[2:]
        if not norm_path or norm_path in seen:
            continue
        if is_ignored_repo_path(norm_path, ignore_pattern):
            continue
        resolved = safe_resolve_repo_path(repo_root, norm_path, reject_symlinks=True)
        if resolved is None or not resolved[0].is_file():
            continue
        seen.add(norm_path)
        result.append(norm_path)
    return result


def _detect_eol_tags(raw_text: str) -> list[str]:
    if not raw_text:
        return []
    has_crlf = "\r\n" in raw_text
    without_crlf = raw_text.replace("\r\n", "")
    has_cr = "\r" in without_crlf
    has_lf = "\n" in without_crlf
    tags: list[str] = []
    kinds = sum((has_crlf, has_cr, has_lf))
    if kinds > 1:
        tags.append("mixed")
    elif has_crlf:
        tags.append("crlf")
    elif has_cr:
        tags.append("cr")
    if not raw_text.endswith(("\n", "\r")):
        tags.append("no-trailing-newline")
    return tags


def _read_repo_text_file(target: Path) -> tuple[_LoadedFile | None, str | None]:
    try:
        raw_bytes = target.read_bytes()
    except OSError:
        return None, "Failed to read file."
    if b"\x00" in raw_bytes:
        return None, "Rejected: binary file detected (contains NUL bytes)."
    tags: list[str] = []
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        tags.append("invalid-utf8")
    tags.extend(_detect_eol_tags(raw_text))
    norm_text = normalize_newlines(raw_text).replace("\r", "\n")
    return (
        _LoadedFile(
            norm_text=norm_text,
            sha8=norm_sha8(norm_text),
            lines=norm_text.splitlines(),
            meta_tags=tuple(tags),
        ),
        None,
    )


def _sha_matches(expected_sha: str, norm_text: str, actual_sha8: str) -> bool:
    exp = expected_sha.lower()
    if len(exp) == len(actual_sha8):
        return exp == actual_sha8.lower()
    if len(exp) > len(actual_sha8):
        full_sha = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
        return full_sha.startswith(exp) and actual_sha8.lower() == full_sha[: len(actual_sha8)]
    return False


def _meta_tags_suffix(meta_tags: tuple[str, ...]) -> str:
    return f", {', '.join(meta_tags)}" if meta_tags else ""


def _common_suffix_len(a_parts: list[str], b_parts: list[str]) -> int:
    count = 0
    for pa, pb in zip(reversed(a_parts), reversed(b_parts), strict=False):
        if pa != pb:
            break
        count += 1
    return count


def _collect_close_matches(
    query: str,
    mapping: dict[str, list[str]],
    *,
    cutoff: float,
    limit: int,
    seen: set[str],
    out: list[str],
) -> None:
    if not query or len(out) >= limit:
        return
    for key in difflib.get_close_matches(query, list(mapping), n=limit, cutoff=cutoff):
        for cand in sorted(mapping[key], key=lambda p: (len(p), p)):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
                if len(out) >= limit:
                    return


def _casefold_parts(path: PurePosixPath) -> list[str]:
    return [part.casefold() for part in path.parts if part and part != "."]


def _score_suggestion_candidate(
    cand: str,
    req_posix: PurePosixPath,
    req_parts: list[str],
    req_name: str,
    req_stem: str,
) -> tuple[int, int, int, int, str] | None:
    cand_posix = PurePosixPath(cand)
    cand_parts = _casefold_parts(cand_posix)
    cand_name = cand_posix.name.casefold()
    cand_stem = cand_posix.stem.casefold()
    if req_name and cand_name == req_name:
        suf_len = _common_suffix_len(req_parts, cand_parts)
        return (0, -suf_len, int(cand_posix.name != req_posix.name), len(cand), cand)
    if req_stem and cand_stem == req_stem:
        dir_suf = _common_suffix_len(req_parts[:-1], cand_parts[:-1])
        return (1, -dir_suf, int(cand_posix.stem != req_posix.stem), len(cand), cand)
    name_suf = bool(req_name) and cand_name.endswith(req_name)
    stem_suf = bool(req_stem) and cand_stem.endswith(req_stem)
    if name_suf or stem_suf:
        dir_suf = _common_suffix_len(req_parts[:-1], cand_parts[:-1])
        return (2, -dir_suf, 0, len(cand), cand)
    return None


def _index_suggestion_candidates(
    pool: list[str],
    req_posix: PurePosixPath,
    req_parts: list[str],
    req_name: str,
    req_stem: str,
) -> tuple[
    list[tuple[tuple[int, int, int, int, str], str]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    ranked: list[tuple[tuple[int, int, int, int, str], str]] = []
    by_full_key: dict[str, list[str]] = {}
    by_name_key: dict[str, list[str]] = {}
    for cand in pool:
        by_full_key.setdefault(cand.casefold(), []).append(cand)
        by_name_key.setdefault(PurePosixPath(cand).name.casefold(), []).append(cand)
        score = _score_suggestion_candidate(cand, req_posix, req_parts, req_name, req_stem)
        if score is not None:
            ranked.append((score, cand))
    return ranked, by_full_key, by_name_key


def _suggest_similar_paths(
    repo_root: Path,
    requested: str,
    ignore_pattern: str,
    *,
    limit: int = MAX_PATH_SUGGESTIONS,
) -> list[str]:
    req_norm = requested.replace("\\", "/").strip()
    while req_norm.startswith("./"):
        req_norm = req_norm[2:]
    if not req_norm:
        return []

    pool = _list_repo_files(repo_root, ignore_pattern)
    if not pool:
        return []

    req_posix = PurePosixPath(req_norm)
    req_parts = _casefold_parts(req_posix)
    req_name = req_posix.name.casefold()
    req_stem = req_posix.stem.casefold()

    ranked, by_full_key, by_name_key = _index_suggestion_candidates(
        pool, req_posix, req_parts, req_name, req_stem
    )
    seen: set[str] = set()
    suggestions: list[str] = []
    for _, cand in sorted(ranked):
        if cand in seen:
            continue
        seen.add(cand)
        suggestions.append(cand)
        if len(suggestions) >= limit:
            return suggestions

    _collect_close_matches(
        req_norm.casefold(), by_full_key, cutoff=0.55, limit=limit, seen=seen, out=suggestions
    )
    _collect_close_matches(
        req_name, by_name_key, cutoff=0.6, limit=limit, seen=seen, out=suggestions
    )
    return suggestions


def _format_file_not_found(repo_root: Path, requested: str, ignore_pattern: str) -> str:
    req_norm = requested.replace("\\", "/").strip()
    suggestions = _suggest_similar_paths(repo_root, req_norm, ignore_pattern)
    if suggestions:
        lines = "\n".join(f"- `{path}`" for path in suggestions)
        return f"File not found. Did you mean:\n{lines}"
    name = PurePosixPath(req_norm).name or req_norm
    return f"File not found. Try `GLOB: *{name}`."


def _read_char_budget(remaining_tokens: int | None) -> int:
    if remaining_tokens is None:
        return MAX_READ_CHARS
    return max(MIN_CLIP_CHARS, min(MAX_READ_CHARS, remaining_tokens * CHARS_PER_TOKEN_ESTIMATE))


def _trim_signatures(sig: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for line in sig.splitlines():
        if kept and used + len(line) + 1 > max_chars:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


def _slice_numbered_lines(
    lines: list[str],
    start_idx: int,
    end_idx: int,
    *,
    max_chars: int = MAX_READ_CHARS,
) -> tuple[str, int, bool]:
    limit = max(16, max_chars)
    chunk_lines: list[str] = []
    chars = 0
    actual_end = start_idx - 1
    clipped = False
    for idx in range(start_idx, end_idx + 1):
        entry = f"{idx}| {lines[idx - 1]}"
        if chunk_lines and chars + len(entry) + 1 > limit:
            clipped = True
            break
        if not chunk_lines and len(entry) > limit:
            entry = entry[: max(4, limit - 3)] + "..."
            clipped = True
        chunk_lines.append(entry)
        chars += len(entry) + 1
        actual_end = idx
    return "\n".join(chunk_lines), actual_end, clipped


def _format_read_range(
    rel: str,
    sha8: str,
    lines: list[str],
    lang: str,
    *,
    start_line: int,
    end_line: int,
    meta_tags: tuple[str, ...] = (),
    max_chars: int = MAX_READ_CHARS,
    allow_eof_extend: bool = True,
) -> tuple[str, str]:
    total = len(lines)
    meta = _meta_tags_suffix(meta_tags)
    if start_line > total:
        msg = (
            f"## File: {rel} [sha:{sha8}] "
            f"(line {start_line} out of range, file has {total} lines{meta})"
        )
        return msg, "ERROR"
    req_end = min(end_line, total)
    extended_from: int | None = None
    if allow_eof_extend and 0 < total - req_end <= READ_EOF_EXTEND_LINES:
        ext_numbered, ext_end, ext_line_clipped = _slice_numbered_lines(
            lines, start_line, total, max_chars=max_chars
        )
        if not ext_line_clipped and ext_end == total:
            numbered, end, line_clipped = ext_numbered, ext_end, False
            extended_from = req_end
    if extended_from is None:
        numbered, end, line_clipped = _slice_numbered_lines(
            lines, start_line, req_end, max_chars=max_chars
        )
    ext_note = (
        f", auto-extended to EOF from line {extended_from}"
        if extended_from is not None
        else ""
    )
    truncated = line_clipped or end < req_end
    trunc_flag = " [TRUNCATED]" if truncated else ""
    header = (
        f"## File: {rel} [sha:{sha8}] "
        f"(lines {start_line}-{end} of {total}{meta}{ext_note}){trunc_flag}"
    )
    parts = [f"{header}\n{_code_fence(numbered, lang)}"]
    if end < req_end:
        parts.append(
            f"> [TRUNCATED] Range incomplete — fetch the next range: "
            f"`READ: {rel}:{end + 1}-{req_end}`"
        )
    return "\n\n".join(parts), "TRUNCATED" if truncated else "OK"


def _format_read_auto_window(
    target: Path,
    rel: str,
    sha8: str,
    lines: list[str],
    lang: str,
    *,
    meta_tags: tuple[str, ...] = (),
    max_chars: int = MAX_READ_CHARS,
    include_signatures: bool = True,
) -> tuple[str, bool]:
    total = len(lines)
    meta = _meta_tags_suffix(meta_tags)
    numbered, end, line_clipped = _slice_numbered_lines(lines, 1, total, max_chars=max_chars)
    truncated = line_clipped or end < total
    trunc_flag = " [TRUNCATED]" if truncated else ""
    header = f"## File: {rel} [sha:{sha8}] (showing lines 1-{end} of {total}{meta}){trunc_flag}"
    parts = [f"{header}\n{_code_fence(numbered, lang)}"]
    if include_signatures and truncated:
        sig = extract_signatures(target, max_lines=MAX_AUTO_SIG_LINES)
        if sig:
            sig_text = _trim_signatures(sig, max(MIN_CLIP_CHARS, max_chars // 2))
            if sig_text:
                parts.append(f"### Signatures `{rel}`\n{_code_fence(sig_text, lang)}")
    if end < total:
        next_end = min(total, end + max(1, end))
        parts.append(
            f"> [TRUNCATED] Budget limit — fetch the next range: "
            f"`READ: {rel}:{end + 1}-{next_end}`"
        )
    return "\n\n".join(parts), truncated


def _format_read_body(
    target: Path,
    rel: str,
    loaded: _LoadedFile,
    op: RequestOp,
    *,
    max_chars: int,
    include_signatures: bool,
) -> _OpResult:
    total = len(loaded.lines)
    if total == 0:
        return _OpResult(f"## File: {rel} [sha:{loaded.sha8}] (empty file)", "OK")

    lang = _lang_for_path(target)
    if op.start_line is not None and op.end_line is not None:
        text, status = _format_read_range(
            rel,
            loaded.sha8,
            loaded.lines,
            lang,
            start_line=op.start_line,
            end_line=op.end_line,
            meta_tags=loaded.meta_tags,
            max_chars=max_chars,
            allow_eof_extend=not bool(op.symbol),
        )
        return _OpResult(text, status)

    numbered_all = "\n".join(f"{idx}| {loaded.lines[idx - 1]}" for idx in range(1, total + 1))
    if len(numbered_all) <= max_chars:
        meta = _meta_tags_suffix(loaded.meta_tags)
        header = f"## File: {rel} [sha:{loaded.sha8}] ({total} lines{meta})"
        return _OpResult(f"{header}\n{_code_fence(numbered_all, lang)}", "OK")

    text, truncated = _format_read_auto_window(
        target,
        rel,
        loaded.sha8,
        loaded.lines,
        lang,
        meta_tags=loaded.meta_tags,
        max_chars=max_chars,
        include_signatures=include_signatures,
    )
    return _OpResult(text, "TRUNCATED" if truncated else "OK")


def _is_unchanged_request(
    seen_keys: set[tuple[str, str, str, str]] | None,
    cache_key: tuple[str, str, str, str],
    expected_sha: str,
    loaded: _LoadedFile,
) -> bool:
    if seen_keys is not None and cache_key in seen_keys:
        return True
    return bool(expected_sha) and _sha_matches(expected_sha, loaded.norm_text, loaded.sha8)


def _exec_read(
    repo_root: Path,
    op: RequestOp,
    ignore_pattern: str,
    *,
    max_chars: int = MAX_READ_CHARS,
    include_signatures: bool = True,
    seen_keys: set[tuple[str, str, str, str]] | None = None,
) -> _OpResult:
    resolved = safe_resolve_repo_path(repo_root, op.arg, reject_symlinks=True)
    if resolved is None:
        return _OpResult(
            f"## READ: {op.arg}\nRejected: unsafe path or symlink outside repository.",
            "DENIED",
            "path",
        )
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return _OpResult(
            f"## READ: {rel}\nRejected: file excluded by security/ignore policy.",
            "DENIED",
            "ignored",
        )
    if not target.is_file():
        hint = _format_file_not_found(repo_root, op.arg, ignore_pattern)
        return _OpResult(f"## READ: {rel}\n{hint}", "ERROR", "not found")

    loaded, read_err = _read_repo_text_file(target)
    if read_err is not None or loaded is None:
        status = "DENIED" if read_err and "binary" in read_err else "ERROR"
        return _OpResult(f"## READ: {rel}\n{read_err or 'Failed to read file.'}", status)

    read_op, sym_err_result = _resolve_symbol_read_op(target, rel, loaded, op)
    if sym_err_result is not None:
        return sym_err_result

    selector = _format_selector(read_op.start_line, read_op.end_line, read_op.symbol)
    cache_key = (op.kind, rel, selector, loaded.sha8)
    if _is_unchanged_request(seen_keys, cache_key, op.expected_sha, loaded):
        return _OpResult(
            f"## File: {rel}{selector} — UNCHANGED [sha:{loaded.sha8}]",
            "UNCHANGED",
        )

    result = _format_read_body(
        target,
        rel,
        loaded,
        read_op,
        max_chars=max_chars,
        include_signatures=include_signatures,
    )
    if result.status in ("OK", "TRUNCATED"):
        return replace(result, cache_key=cache_key)
    return result


def _resolve_symbol_read_op(
    target: Path,
    rel: str,
    loaded: _LoadedFile,
    op: RequestOp,
) -> tuple[RequestOp, _OpResult | None]:
    if not op.symbol or (op.start_line is not None and op.end_line is not None):
        return op, None
    if target.suffix.lower() != ".py":
        return op, _OpResult(
            f"## READ: {rel}::{op.symbol}\n"
            "Symbolic READ is only supported for Python (.py) files.",
            "ERROR",
            "unsupported",
        )
    span, sym_err = resolve_python_symbol_range(loaded.norm_text, op.symbol)
    if sym_err is not None or span is None:
        return op, _OpResult(
            f"## READ: {rel}::{op.symbol}\n{sym_err or 'Symbol not found.'}",
            "ERROR",
            "symbol",
        )
    return replace(op, start_line=span[0], end_line=span[1]), None


def _exec_sig(
    repo_root: Path,
    op: RequestOp,
    ignore_pattern: str,
    *,
    seen_keys: set[tuple[str, str, str, str]] | None = None,
) -> _OpResult:
    resolved = safe_resolve_repo_path(repo_root, op.arg, reject_symlinks=True)
    if resolved is None:
        return _OpResult(
            f"## SIG: {op.arg}\nRejected: unsafe path or symlink outside repository.",
            "DENIED",
            "path",
        )
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return _OpResult(
            f"## SIG: {rel}\nRejected: file excluded by security/ignore policy.",
            "DENIED",
            "ignored",
        )
    if not target.is_file():
        hint = _format_file_not_found(repo_root, op.arg, ignore_pattern)
        return _OpResult(f"## SIG: {rel}\n{hint}", "ERROR", "not found")

    loaded, read_err = _read_repo_text_file(target)
    if read_err is not None or loaded is None:
        status = "DENIED" if read_err and "binary" in read_err else "ERROR"
        return _OpResult(f"## SIG: {rel}\n{read_err or 'Failed to read file.'}", status)

    cache_key = (op.kind, rel, "", loaded.sha8)
    if _is_unchanged_request(seen_keys, cache_key, op.expected_sha, loaded):
        return _OpResult(f"## SIG: {rel} — UNCHANGED [sha:{loaded.sha8}]", "UNCHANGED")

    sig = extract_signatures(target, max_lines=MAX_SIG_LINES)
    if not sig:
        return _OpResult(
            f"## SIG: {rel}\n"
            "AST signatures are not supported or empty for this file. "
            f"Use `READ: {rel}`.",
            "OK",
            cache_key=cache_key,
        )
    lang = _lang_for_path(target)
    meta_paren = f" ({', '.join(loaded.meta_tags)})" if loaded.meta_tags else ""
    sig_lines = sig.splitlines()
    truncated = bool(sig_lines) and sig_lines[-1].strip() == "# ... [truncated]"
    if truncated:
        header = f"## SIG: {rel} [sha:{loaded.sha8}]{meta_paren} [TRUNCATED]"
        footer = (
            f"> [TRUNCATED] Signatures limited to {MAX_SIG_LINES} lines. "
            f"Use `READ: {rel}:start-end` for missing definitions."
        )
        status = "TRUNCATED"
        detail = "truncated"
    else:
        header = f"## SIG: {rel} [sha:{loaded.sha8}]{meta_paren}"
        footer = f"> For full implementation: `READ: {rel}`"
        status = "OK"
        detail = ""
    return _OpResult(
        f"{header}\n{_code_fence(sig, lang)}\n{footer}",
        status,
        detail,
        cache_key=cache_key,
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
    if cand.is_dir() and "*" not in norm_pat and "?" not in norm_pat and "[" not in norm_pat:
        return norm_pat.rstrip("/") + "/**"
    return norm_pat


_LINE_COUNT_CHUNK_SIZE = 65536


def _count_file_lines(target: Path) -> str:
    saw_any = False
    prev_cr = False
    ends_with_nl = False
    newlines = 0
    try:
        with target.open("rb") as fh:
            while chunk := fh.read(_LINE_COUNT_CHUNK_SIZE):
                if b"\x00" in chunk:
                    return "(binary)"
                saw_any = True
                if prev_cr:
                    if chunk.startswith(b"\n"):
                        chunk = chunk[1:]
                    prev_cr = False
                    if not chunk:
                        continue
                prev_cr = chunk.endswith(b"\r")
                ends_with_nl = chunk.endswith((b"\n", b"\r"))
                newlines += chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n").count(b"\n")
    except OSError:
        return "(unreadable)"
    if not saw_any:
        return "(0 lines)"
    line_count = newlines if ends_with_nl else newlines + 1
    return f"({line_count} lines)"


def _select_collapsed_glob_dirs(by_dir: dict[str, list[str]]) -> set[str]:
    collapsed = {d for d, files in by_dir.items() if len(files) > GLOB_COLLAPSE_THRESHOLD}
    est_lines = sum(1 if d in collapsed else len(files) for d, files in by_dir.items())
    if est_lines > MAX_GLOB_RESULTS:
        candidates = sorted(
            (d for d, files in by_dir.items() if d not in collapsed and len(files) > 1),
            key=lambda d: (-len(by_dir[d]), d),
        )
        for d in candidates:
            if est_lines <= MAX_GLOB_RESULTS:
                break
            collapsed.add(d)
            est_lines -= len(by_dir[d]) - 1
    return collapsed


def _safe_glob_prefix(names: list[str]) -> str:
    prefix = os.path.commonprefix(names)
    for idx, ch in enumerate(prefix):
        if ch in "*?[":
            return prefix[:idx]
    return prefix


def _is_safe_hint_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._-")


def _is_single_ascii_span(lo: str, hi: str) -> bool:
    return ("0" <= lo < hi <= "9") or ("A" <= lo < hi <= "Z") or ("a" <= lo < hi <= "z")


def _format_char_group(grp: list[str]) -> str:
    return grp[0] if len(grp) == 1 else f"{grp[0]}-{grp[-1]}"


def _order_other_chars(chars: list[str]) -> list[str]:
    others = [ch for ch in chars if not ch.isalnum()]
    if "-" in others:
        return [ch for ch in others if ch != "-"] + ["-"]
    return others


def _format_char_range(chars: list[str]) -> str | None:
    if not chars or not all(_is_safe_hint_char(ch) for ch in chars):
        return None
    if len(chars) == 1:
        return chars[0]
    lo, hi = chars[0], chars[-1]
    if _is_single_ascii_span(lo, hi):
        return f"[{lo}-{hi}]"
    parts: list[str] = []
    for pred in (str.isdigit, str.isupper, str.islower):
        grp = [ch for ch in chars if pred(ch)]
        if grp:
            parts.append(_format_char_group(grp))
    parts.extend(_order_other_chars(chars))
    return f"[{''.join(parts)}]" if parts else None


def _split_char_halves(pivot_chars: list[str]) -> tuple[list[str], list[str]] | None:
    unique_chars = sorted(set(pivot_chars))
    if len(unique_chars) < 2:
        return None
    mid_char = pivot_chars[(len(pivot_chars) - 1) // 2]
    left = [ch for ch in unique_chars if ch <= mid_char]
    right = [ch for ch in unique_chars if ch > mid_char]
    if not right:
        left = unique_chars[:-1]
        right = unique_chars[-1:]
    return left, right


def _suggest_ext_glob_hints(dir_prefix: str, names: list[str]) -> list[str]:
    ext_counts = Counter(
        ext
        for name in names
        if (ext := PurePosixPath(name).suffix) and not any(ch in ext for ch in "*?[")
    )
    if not ext_counts:
        return []
    ranked_exts = sorted(ext_counts.items(), key=lambda item: (-item[1], item[0]))
    _, top_count = ranked_exts[0]
    if not (0 < top_count < len(names) and top_count <= GLOB_COLLAPSE_THRESHOLD):
        return []
    return [
        f"`GLOB: {dir_prefix}*{ext}`"
        for ext, cnt in ranked_exts[:2]
        if cnt <= GLOB_COLLAPSE_THRESHOLD
    ]


def _suggest_prefix_glob_hints(dir_prefix: str, names: list[str]) -> list[str]:
    prefix = _safe_glob_prefix(names)
    pivot_chars = sorted(name[len(prefix)] for name in names if len(name) > len(prefix))
    halves = _split_char_halves(pivot_chars)
    if halves is not None:
        ranges = [rng for half in halves if (rng := _format_char_range(half)) is not None]
        if ranges:
            return [f"`GLOB: {dir_prefix}{prefix}{rng}*`" for rng in ranges]
    if prefix and len(set(pivot_chars)) == 1 and _is_safe_hint_char(pivot_chars[0]):
        return [f"`GLOB: {dir_prefix}{prefix}{pivot_chars[0]}*`"]
    return []


def _suggest_dir_glob_hints(dir_key: str, files: list[str]) -> list[str]:
    names = [PurePosixPath(rel).name for rel in files]
    dir_prefix = "" if dir_key == "." else f"{dir_key}/"
    return _suggest_ext_glob_hints(dir_prefix, names) or _suggest_prefix_glob_hints(
        dir_prefix, names
    )


def _build_glob_note(
    by_dir: dict[str, list[str]],
    collapsed: set[str],
    total_entries: int,
) -> str:
    notes: list[str] = []
    if total_entries > MAX_GLOB_RESULTS:
        hidden_entries = total_entries - MAX_GLOB_RESULTS
        entry_word = "entry" if hidden_entries == 1 else "entries"
        notes.append(
            f"> Showing {MAX_GLOB_RESULTS} of {total_entries} "
            f"({hidden_entries} {entry_word} hidden). "
            "Narrow the pattern: `GLOB: subdir/pattern`."
        )
    if collapsed:
        collapsed_sorted = sorted(collapsed)
        collapsed_files = sum(len(by_dir[d]) for d in collapsed_sorted)
        dir_word = "directory" if len(collapsed_sorted) == 1 else "directories"
        hint_parts: list[str] = []
        for d in collapsed_sorted[:3]:
            hint_parts.extend(_suggest_dir_glob_hints(d, by_dir[d]))
        if len(collapsed_sorted) > 3:
            hint_parts.append(f"... (+{len(collapsed_sorted) - 3} more)")
        if hint_parts:
            notes.append(
                f"> Collapsed {len(collapsed_sorted)} {dir_word} ({collapsed_files} files). "
                f"Narrow: {', '.join(hint_parts)}."
            )
        else:
            notes.append(
                f"> Collapsed {len(collapsed_sorted)} {dir_word} ({collapsed_files} files)."
            )
    return f"\n{chr(10).join(notes)}" if notes else ""


def _format_glob_dir_entries(
    repo_root: Path,
    dir_key: str,
    files: list[str],
    *,
    is_collapsed: bool,
    limit: int | None = None,
) -> list[str]:
    if limit is not None and limit <= 0:
        return []
    if is_collapsed:
        label = "./" if dir_key == "." else f"{dir_key}/"
        return [f"{label} ({len(files)} files)"]
    selected = sorted(files) if limit is None else sorted(files)[:limit]
    entries: list[str] = []
    for rel in selected:
        resolved = safe_resolve_repo_path(repo_root, rel, reject_symlinks=True)
        line_tag = (
            _count_file_lines(resolved[0])
            if resolved is not None and resolved[0].is_file()
            else "(unreadable)"
        )
        entries.append(f"{rel} {line_tag}")
    return entries


def _format_glob_entries(repo_root: Path, hits: list[str]) -> tuple[str, bool, str]:
    by_dir: dict[str, list[str]] = {}
    for rel in hits:
        dir_key = PurePosixPath(rel).parent.as_posix()
        by_dir.setdefault(dir_key, []).append(rel)

    collapsed = _select_collapsed_glob_dirs(by_dir)
    total_entries = sum(1 if d in collapsed else len(files) for d, files in by_dir.items())
    entries: list[str] = []
    for d in sorted(by_dir):
        remaining = MAX_GLOB_RESULTS - len(entries)
        if remaining <= 0:
            break
        entries.extend(
            _format_glob_dir_entries(
                repo_root,
                d,
                by_dir[d],
                is_collapsed=d in collapsed,
                limit=remaining,
            )
        )

    truncated = bool(collapsed) or total_entries > MAX_GLOB_RESULTS
    note = _build_glob_note(by_dir, collapsed, total_entries)
    return "\n".join(entries), truncated, note


def _exec_glob(repo_root: Path, op: RequestOp, ignore_pattern: str) -> _OpResult:
    norm_pat = _normalize_glob_pattern(repo_root, op.arg)
    if norm_pat is None:
        return _OpResult(f"## GLOB: {op.arg}\nRejected: path outside repository.", "DENIED", "path")

    pool = _list_repo_files(repo_root, ignore_pattern)
    hits = [f for f in pool if match_repo_glob(f, norm_pat)]
    if not hits:
        return _OpResult(f"## GLOB: {op.arg}\nNo matches found.", "OK")

    body, truncated, note = _format_glob_entries(repo_root, hits)
    return _OpResult(
        f"## GLOB: {op.arg} ({len(hits)} found)\n{_code_fence(body, 'text')}{note}",
        "TRUNCATED" if truncated else "OK",
    )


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


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def _clip_grep_line(entry: str) -> str:
    if len(entry) > MAX_GREP_LINE_LEN:
        return entry[: MAX_GREP_LINE_LEN - 3] + "..."
    return entry


def _format_grep_ranges(
    rel: str,
    file_lines: list[str],
    ranges: list[tuple[int, int]],
    match_set: set[int],
    *,
    total_matches: int | None = None,
    omitted_matches: int = 0,
) -> list[str]:
    count = total_matches if total_matches is not None else len(match_set)
    block_lines: list[str] = [f"{rel} ({_plural(count, 'match', 'matches')})"]
    for r_idx, (start, end) in enumerate(ranges):
        if r_idx > 0:
            block_lines.append("--")
        for idx in range(start, end + 1):
            sep = ":" if idx in match_set else "-"
            block_lines.append(_clip_grep_line(f"{idx}{sep} {file_lines[idx - 1]}"))
    if omitted_matches > 0:
        block_lines.append(
            f"... (+{_plural(omitted_matches, 'more match', 'more matches')} in {rel})"
        )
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
    max_per_file: int | None,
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
    unique_lines = sorted(set(line_nos))
    per_file_omitted = 0
    if max_per_file is not None and len(unique_lines) > max_per_file:
        per_file_omitted = len(unique_lines) - max_per_file
        unique_lines = unique_lines[:max_per_file]
    effective_line_nos = _apply_import_line_quota(
        unique_lines,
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

    block_lines = _format_grep_ranges(
        rel,
        file_lines,
        ranges,
        set(effective_line_nos),
        total_matches=len(raw_lines),
        omitted_matches=per_file_omitted,
    )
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
    max_per_file: int | None = MAX_GREP_PER_FILE,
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
            max_per_file=max_per_file,
            quota=quota,
        )
        _append_grep_block(out_lines, block_lines)
        used_context = used_context or file_used_ctx
        match_count += file_count

    if quota.omitted > 0:
        out_lines.append(f"... (+{_plural(quota.omitted, 'import line')} hidden)")

    return out_lines, used_context, match_count


def _is_tests_scope(scope_arg: str | None) -> bool:
    return scope_arg is not None and (scope_arg == "tests" or scope_arg.startswith("tests/"))


def _resolve_grep_scope(repo_root: Path, raw_scope: str) -> tuple[str | None, str | None]:
    if not raw_scope:
        return None, None
    scope_norm = raw_scope.replace("\\", "/").strip()
    if scope_norm == ".":
        return None, None
    if _is_unsafe_path_prefix(scope_norm) or scope_norm.startswith(":"):
        return None, "Rejected: path outside repository."
    scope_posix = PurePosixPath(scope_norm)
    is_git_dir = bool(scope_posix.parts) and scope_posix.parts[0].casefold() == ".git"
    if is_git_dir or is_inside_undo_dir(scope_posix):
        return None, "Rejected: unsafe path."
    if "*" not in scope_norm and "?" not in scope_norm:
        resolved = safe_resolve_repo_path(repo_root, scope_norm, reject_symlinks=True)
        if resolved is None:
            return None, "Rejected: unsafe path."
        scope_norm = resolved[1].as_posix()
    return scope_norm, None


def _exec_git_grep_cmd(
    repo_root: Path,
    pattern: str,
    scope_arg: str | None,
    *,
    fixed_strings: bool,
) -> subprocess.CompletedProcess[str]:
    mode_flag = "-F" if fixed_strings else "-E"
    cmd = [
        "git",
        "-C",
        str(repo_root),
        "grep",
        "--untracked",
        "-n",
        "-I",
        mode_flag,
        "-e",
        pattern,
    ]
    if scope_arg is not None:
        cmd.extend(["--", scope_arg])
    return subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=GREP_TIMEOUT_SECONDS,
    )


def _run_git_grep(
    repo_root: Path,
    pattern: str,
    scope_arg: str | None,
    label: str,
) -> tuple[list[str] | None, bool, _OpResult | None]:
    if not pattern.strip():
        return None, False, _OpResult(f"## GREP: {label}\nEmpty pattern.", "ERROR")

    literal_fallback = False
    try:
        res = _exec_git_grep_cmd(repo_root, pattern, scope_arg, fixed_strings=False)
        if res.returncode not in (0, 1):
            literal_fallback = True
            res = _exec_git_grep_cmd(repo_root, pattern, scope_arg, fixed_strings=True)
    except FileNotFoundError:
        return (
            None,
            False,
            _OpResult(f"## GREP: {label}\n`git` not found in environment.", "ERROR"),
        )
    except subprocess.TimeoutExpired:
        return (
            None,
            literal_fallback,
            _OpResult(
                f"## GREP: {label}\n`git grep` timed out after {GREP_TIMEOUT_SECONDS}s.",
                "ERROR",
                "timeout",
            ),
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return (
            None,
            literal_fallback,
            _OpResult(f"## GREP: {label}\nError running git grep: {exc}", "ERROR"),
        )

    header_label = f"{label} (literal fallback)" if literal_fallback else label
    if res.returncode == 1:
        return (
            None,
            literal_fallback,
            _OpResult(f"## GREP: {header_label}\nNo matches found.", "OK"),
        )
    if res.returncode != 0:
        err = res.stderr.strip() or f"exit {res.returncode}"
        return (
            None,
            literal_fallback,
            _OpResult(f"## GREP: {header_label}\nInvalid pattern: {err}", "ERROR"),
        )
    return res.stdout.splitlines(), literal_fallback, None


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


def _calc_grep_context_limits(
    token_budget: int | None,
    *,
    max_lines_limit: int = GREP_CONTEXT_MAX_LINES,
) -> tuple[int, int]:
    max_chars = GREP_CONTEXT_MAX_CHARS
    if token_budget is not None:
        max_chars = min(
            GREP_CONTEXT_MAX_CHARS,
            max(MIN_GREP_CONTEXT_CHARS, token_budget * CHARS_PER_TOKEN_ESTIMATE),
        )
    max_lines = min(
        max_lines_limit,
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
    ctx_note = f", context ±{radius}" if used_ctx else ""
    return (
        f"## GREP: {label} ({_plural(match_count, 'match', 'matches')}{ctx_note})\n"
        f"{_code_fence(chr(10).join(ctx_lines), 'text')}"
    )


def _try_format_grep_context(
    repo_root: Path,
    label: str,
    scan: _GrepScanResult,
    ignore_pattern: str,
    token_budget: int | None,
    *,
    max_per_file: int = MAX_GREP_PER_FILE,
    context_max_matches: int = GREP_CONTEXT_MAX_MATCHES,
    context_max_lines: int = GREP_CONTEXT_MAX_LINES,
) -> _OpResult | None:
    if not (
        1 <= scan.non_import_matches <= context_max_matches
        and 1 <= len(scan.non_import_files) <= GREP_CONTEXT_MAX_FILES
        and scan.parsed_matches == len(scan.filtered)
    ):
        return None

    max_chars, max_lines = _calc_grep_context_limits(
        token_budget,
        max_lines_limit=context_max_lines,
    )
    for cand_radius in GREP_CONTEXT_RADII:
        ctx_lines, used_ctx, match_count = _build_grep_context_lines(
            repo_root,
            scan.matches_by_file,
            scan.raw_by_file,
            ignore_pattern,
            radius=cand_radius,
            import_lines_by_file=scan.import_lines_by_file,
            max_import_only_lines=MAX_GREP_IMPORT_LINES,
            max_per_file=max_per_file,
        )
        if not ctx_lines:
            return _OpResult(f"## GREP: {label}\nNo matches found.", "OK")
        ctx_chars = sum(len(ln) + 1 for ln in ctx_lines)
        if len(ctx_lines) <= max_lines and ctx_chars <= max_chars:
            has_hidden = any(ln.startswith("... (+") for ln in ctx_lines)
            return _OpResult(
                _format_grep_context_block(label, ctx_lines, match_count, cand_radius, used_ctx),
                "TRUNCATED" if has_hidden else "OK",
                has_context=True,
            )
    return None


def _format_grep_summary(
    label: str,
    pattern: str,
    scan: _GrepScanResult,
) -> _OpResult:
    counts_by_file = {fpath: len(lines) for fpath, lines in scan.raw_by_file.items()}
    total_matches = len(scan.filtered)
    total_files = len(counts_by_file)
    ranked = sorted(counts_by_file.items(), key=lambda item: (-item[1], item[0]))
    shown = ranked[:MAX_GREP_SUMMARY_FILES]
    lines = [f"{fpath} ({_plural(count, 'match', 'matches')})" for fpath, count in shown]
    if total_files > MAX_GREP_SUMMARY_FILES:
        extra_files = total_files - MAX_GREP_SUMMARY_FILES
        lines.append(f"... (+{_plural(extra_files, 'more file')})")
    note = (
        "\n> Too many matches — counters-only summary. "
        f"Narrow scope: `GREP: {pattern} | path/to/dir`."
    )
    matches_str = _plural(total_matches, "match", "matches")
    files_str = _plural(total_files, "file")
    return _OpResult(
        f"## GREP: {label} ({matches_str} in {files_str}, summary)\n"
        f"{_code_fence(chr(10).join(lines), 'text')}{note}",
        "TRUNCATED",
        "summary",
    )


def _format_grouped_grep_matches(
    label: str,
    pattern: str,
    scan: _GrepScanResult,
    *,
    max_per_file: int = MAX_GREP_PER_FILE,
) -> _OpResult:
    out_lines: list[str] = []
    shown_matches = 0
    truncated = False
    for fpath, raw_lines in scan.raw_by_file.items():
        if shown_matches >= MAX_GREP_RESULTS:
            truncated = True
            break
        remaining = MAX_GREP_RESULTS - shown_matches
        file_limit = min(max_per_file, remaining)
        file_entries: list[str] = []
        for raw_line in raw_lines[:file_limit]:
            parts = raw_line.split(":", 2)
            if len(parts) == 3:
                file_entries.append(_clip_grep_line(f"{parts[1]}: {parts[2]}"))
            else:
                file_entries.append(_clip_grep_line(raw_line))
        shown_matches += len(file_entries)
        block = [f"{fpath} ({_plural(len(raw_lines), 'match', 'matches')})", *file_entries]
        omitted = len(raw_lines) - len(file_entries)
        if omitted > 0:
            truncated = True
            block.append(f"... (+{_plural(omitted, 'more match', 'more matches')} in {fpath})")
        _append_grep_block(out_lines, block)

    note = ""
    if truncated:
        note = (
            f"\n> Showing {shown_matches} of {_plural(len(scan.filtered), 'match', 'matches')}. "
            f"Narrow scope: `GREP: {pattern} | path/to/dir`."
        )
    return _OpResult(
        f"## GREP: {label} ({_plural(len(scan.filtered), 'match', 'matches')})\n"
        f"{_code_fence(chr(10).join(out_lines), 'text')}{note}",
        "TRUNCATED" if truncated else "OK",
    )


def _format_grep_fallback(
    header_label: str,
    pattern: str,
    scan: _GrepScanResult,
    *,
    max_per_file: int = MAX_GREP_PER_FILE,
) -> _OpResult:
    if scan.parsed_matches == len(scan.filtered):
        if len(scan.filtered) > MAX_GREP_RESULTS:
            return _format_grep_summary(header_label, pattern, scan)
        return _format_grouped_grep_matches(
            header_label, pattern, scan, max_per_file=max_per_file
        )

    shown = scan.filtered[:MAX_GREP_RESULTS]
    truncated = len(scan.filtered) > MAX_GREP_RESULTS
    note = ""
    if truncated:
        note = (
            f"\n> Showing {MAX_GREP_RESULTS} of "
            f"{_plural(len(scan.filtered), 'match', 'matches')}. "
            f"Narrow scope: `GREP: {pattern} | path/to/dir`."
        )
    body = chr(10).join(shown)
    return _OpResult(
        f"## GREP: {header_label} ({_plural(len(scan.filtered), 'match', 'matches')})\n"
        f"{_code_fence(body, 'text')}{note}",
        "TRUNCATED" if truncated else "OK",
    )


def _exec_grep(
    repo_root: Path,
    op: RequestOp,
    ignore_pattern: str,
    *,
    token_budget: int | None = None,
    allow_context: bool = True,
) -> _OpResult:
    label = f"{op.arg} | {op.scope}" if op.scope else op.arg
    scope_arg, scope_err = _resolve_grep_scope(repo_root, op.scope)
    if scope_err is not None:
        return _OpResult(f"## GREP: {label}\n{scope_err}", "DENIED", "path")

    raw_lines, literal_fallback, run_err = _run_git_grep(repo_root, op.arg, scope_arg, label)
    if run_err is not None or raw_lines is None:
        return run_err or _OpResult(f"## GREP: {label}\nNo matches found.", "OK")

    header_label = f"{label} (literal fallback)" if literal_fallback else label
    scan = _scan_grep_output(repo_root, raw_lines, ignore_pattern)
    if not scan.filtered:
        return _OpResult(f"## GREP: {header_label}\nNo matches found.", "OK")

    in_tests = _is_tests_scope(scope_arg)
    max_per_file = TESTS_MAX_GREP_PER_FILE if in_tests else MAX_GREP_PER_FILE
    context_max_matches = (
        TESTS_GREP_CONTEXT_MAX_MATCHES if in_tests else GREP_CONTEXT_MAX_MATCHES
    )
    context_max_lines = TESTS_GREP_CONTEXT_MAX_LINES if in_tests else GREP_CONTEXT_MAX_LINES

    if allow_context:
        ctx_result = _try_format_grep_context(
            repo_root,
            header_label,
            scan,
            ignore_pattern,
            token_budget,
            max_per_file=max_per_file,
            context_max_matches=context_max_matches,
            context_max_lines=context_max_lines,
        )
        if ctx_result is not None:
            return ctx_result

    return _format_grep_fallback(header_label, op.arg, scan, max_per_file=max_per_file)


def _build_python_test_cmd(
    repo_root: Path, label: str
) -> tuple[list[str] | None, _OpResult | None]:
    if label.lower() == "ruff":
        ruff_exe = resolve_venv_bin(repo_root, "ruff")
        if not ruff_exe:
            return None, _OpResult("## TEST: ruff\n`ruff` not found in environment.", "ERROR")
        return [ruff_exe, "check", "."], None

    pytest_exe = resolve_venv_bin(repo_root, "pytest")
    if not pytest_exe:
        return None, _OpResult(f"## TEST: {label}\n`pytest` not found in environment.", "ERROR")
    if label.lower() in ("all", "."):
        return [pytest_exe, "-q"], None
    if label.startswith("-"):
        return None, _OpResult(
            f"## TEST: {label}\nRejected: CLI flags are not allowed.",
            "DENIED",
            "flags",
        )
    resolved = safe_resolve_repo_path(repo_root, label, reject_symlinks=True)
    if resolved is None or not resolved[0].exists():
        return None, _OpResult(
            f"## TEST: {label}\nTest path not found in repository.",
            "ERROR",
            "not found",
        )
    return [pytest_exe, "-q", resolved[1].as_posix()], None


def _build_android_test_cmd(
    repo_root: Path, label: str
) -> tuple[list[str] | None, _OpResult | None]:
    runner = find_gradle_runner(
        repo_root,
        ["testDebugUnitTest"],
        use_rtk=False,
        require_wrapper=False,
    )
    if runner is None:
        return None, _OpResult(
            f"## TEST: {label}\n`ai-gradle` / `gradlew` not found in environment.",
            "ERROR",
        )
    _, base = runner
    if label.lower() in ("all", "."):
        return base, None
    if SAFE_GRADLE_TEST_RE.fullmatch(label):
        return [*base, "--tests", label], None
    return None, _OpResult(
        f"## TEST: {label}\nRejected: invalid test filter.",
        "DENIED",
        "filter",
    )


def _build_test_cmd(
    repo_root: Path,
    label: str,
    stack: str,
) -> tuple[list[str] | None, _OpResult | None]:
    if stack == "python":
        return _build_python_test_cmd(repo_root, label)
    if stack == "android":
        return _build_android_test_cmd(repo_root, label)
    return None, _OpResult(
        f"## TEST: {label}\nAutomated tests are not configured for stack `{stack}`.",
        "ERROR",
    )


def _format_test_result(
    repo_root: Path,
    label: str,
    res: subprocess.CompletedProcess[str],
) -> _OpResult:
    if res.returncode == 0:
        all_lines = res.stdout.splitlines()
        truncated = len(all_lines) > MAX_TEST_OUTPUT_LINES
        body = "\n".join(all_lines[-MAX_TEST_OUTPUT_LINES:]).strip()
        status = "OK"
        op_status = "TRUNCATED" if truncated else "OK"
    else:
        body = compact_verify_error(
            res.stdout,
            fallback_tail=MAX_TEST_OUTPUT_LINES,
            repo_root=repo_root,
        ).strip()
        status = f"FAILED (exit {res.returncode})"
        op_status = "OK"
    body = body or "(no output)"
    return _OpResult(f"## TEST: {label} — {status}\n{_code_fence(body, 'text')}", op_status)


def _exec_test(repo_root: Path, op: RequestOp, *, stack: str, allow_test: bool) -> _OpResult:
    label = op.arg or "all"
    if not allow_test:
        return _OpResult(
            f"## TEST: {label}\n"
            "Rejected: running tests from `REQUEST` is disabled "
            "(re-run with `ai-apply --watch --allow-test` or `--allow-test`).",
            "DENIED",
            "disabled",
        )

    cmd, err = _build_test_cmd(repo_root, label, stack)
    if err is not None or cmd is None:
        return err or _OpResult(f"## TEST: {label}\nFailed to build test command.", "ERROR")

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
    except subprocess.TimeoutExpired:
        return _OpResult(
            f"## TEST: {label}\nTimed out after {TEST_TIMEOUT_SECONDS}s.",
            "ERROR",
            "timeout",
        )
    except (subprocess.SubprocessError, OSError):
        return _OpResult(f"## TEST: {label}\nLaunch error: failed to run command.", "ERROR")

    return _format_test_result(repo_root, label, res)


def _execute_single_op(
    repo_root: Path,
    op: RequestOp,
    *,
    ignore_pattern: str,
    stack: str,
    allow_test: bool,
    remaining_tokens: int,
    seen_keys: set[tuple[str, str, str, str]] | None = None,
) -> _OpResult:
    if op.kind == "ERROR":
        return _OpResult(f"## ERROR\n{op.error}", "ERROR")
    if op.kind == "READ":
        return _exec_read(
            repo_root,
            op,
            ignore_pattern,
            max_chars=_read_char_budget(remaining_tokens),
            seen_keys=seen_keys,
        )
    if op.kind == "SIG":
        return _exec_sig(repo_root, op, ignore_pattern, seen_keys=seen_keys)
    if op.kind == "GLOB":
        return _exec_glob(repo_root, op, ignore_pattern)
    if op.kind == "GREP":
        return _exec_grep(repo_root, op, ignore_pattern, token_budget=remaining_tokens)
    if op.kind == "TEST":
        return _exec_test(repo_root, op, stack=stack, allow_test=allow_test)
    return _OpResult(f"## ERROR\nUnknown operation: {op.kind}", "ERROR")


def _trim_fenced_body(block: str, max_lines: int, *, footer: str = "") -> str | None:
    header, sep, rest = block.partition("\n")
    if not sep:
        return None
    lines = rest.splitlines()
    end_idx = len(lines) - 1
    while end_idx >= 0 and not lines[end_idx].startswith("```"):
        end_idx -= 1
    if end_idx < 2 or not lines[0].startswith("```"):
        return None
    fence_open, fence_close = lines[0], lines[end_idx]
    body_lines = lines[1:end_idx]
    if len(body_lines) <= max_lines:
        return None
    parts = [header, fence_open, *body_lines[:max_lines], fence_close]
    if footer:
        parts.append(footer)
    return "\n".join(parts)


def _compact_test_block(block: str, max_lines: int = COMPACT_TEST_OUTPUT_LINES) -> str:
    header, sep, rest = block.partition("\n")
    if not sep:
        return block
    lines = rest.splitlines()
    if len(lines) < 3 or not lines[0].startswith("```") or not lines[-1].startswith("```"):
        return block
    fence_open, fence_close = lines[0], lines[-1]
    body_lines = lines[1:-1]
    if len(body_lines) <= max_lines:
        return block
    omitted = len(body_lines) - max_lines
    tail = [f"... (+{omitted} lines omitted)", *body_lines[-max_lines:]]
    return f"{header}\n{fence_open}\n{chr(10).join(tail)}\n{fence_close}"


def _compact_read_result(
    repo_root: Path,
    op: RequestOp,
    result: _OpResult,
    ignore_pattern: str,
    avail_tokens: int,
) -> _OpResult:
    if result.status in ("ERROR", "DENIED", "UNCHANGED") or avail_tokens < MIN_READ_BUDGET_TOKENS:
        return result
    resolved = safe_resolve_repo_path(repo_root, op.arg, reject_symlinks=True)
    if resolved is None:
        return result
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern) or not target.is_file():
        return result
    loaded, read_err = _read_repo_text_file(target)
    if read_err is not None or loaded is None:
        return result

    read_op, sym_err_result = _resolve_symbol_read_op(target, rel, loaded, op)
    if sym_err_result is not None:
        return result
    compacted = _pick_compacted_read(target, rel, loaded, read_op, result, avail_tokens)
    if result.cache_key is not None and compacted.cache_key is None:
        return replace(compacted, cache_key=result.cache_key)
    return compacted


def _pick_compacted_read(
    target: Path,
    rel: str,
    loaded: _LoadedFile,
    read_op: RequestOp,
    fallback: _OpResult,
    avail_tokens: int,
) -> _OpResult:
    cur_tokens = max(1, estimate_tokens(fallback.text))
    base_chars = _read_char_budget(avail_tokens)
    scaled = max(MIN_CLIP_CHARS, int(base_chars * avail_tokens / cur_tokens * 0.85))
    caps = tuple(dict.fromkeys((scaled, max(MIN_CLIP_CHARS, scaled // 2), MIN_CLIP_CHARS)))
    sig_flags: tuple[bool, ...] = (
        (False,)
        if read_op.start_line is not None and read_op.end_line is not None
        else (True, False)
    )
    for sig_flag in sig_flags:
        for chars_cap in caps:
            cand = _format_read_body(
                target,
                rel,
                loaded,
                read_op,
                max_chars=chars_cap,
                include_signatures=sig_flag,
            )
            if estimate_tokens(cand.text) <= avail_tokens:
                return cand
    return fallback


def _compact_grep_result(
    repo_root: Path,
    op: RequestOp,
    result: _OpResult,
    ignore_pattern: str,
    avail_tokens: int,
) -> _OpResult:
    plain = (
        _exec_grep(
            repo_root,
            op,
            ignore_pattern,
            token_budget=avail_tokens,
            allow_context=False,
        )
        if result.has_context
        else result
    )
    if estimate_tokens(plain.text) <= avail_tokens:
        return plain
    for max_res in (20, 10, 5):
        footer = (
            f"> [TRUNCATED] Showing {_plural(max_res, 'match', 'matches')}. "
            f"Narrow scope: `GREP: {op.arg} | path/to/dir`."
        )
        trimmed = _trim_fenced_body(plain.text, max_res, footer=footer)
        if trimmed is not None and estimate_tokens(trimmed) <= avail_tokens:
            return _OpResult(trimmed, "TRUNCATED", "budget")
    return plain


def _compact_test_result(result: _OpResult, avail_tokens: int) -> _OpResult:
    for tail_lines in (COMPACT_TEST_OUTPUT_LINES, 8, 4):
        compacted_text = _compact_test_block(result.text, max_lines=tail_lines)
        if compacted_text != result.text and estimate_tokens(compacted_text) <= avail_tokens:
            return _OpResult(compacted_text, "TRUNCATED", "budget")
    return result


def _compact_op_result(
    repo_root: Path,
    op: RequestOp,
    result: _OpResult,
    *,
    ignore_pattern: str,
    avail_tokens: int,
) -> _OpResult:
    if op.kind == "READ":
        return _compact_read_result(repo_root, op, result, ignore_pattern, avail_tokens)
    if op.kind == "GREP":
        return _compact_grep_result(repo_root, op, result, ignore_pattern, avail_tokens)
    if op.kind == "TEST":
        return _compact_test_result(result, avail_tokens)
    return result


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
        return f"{text.rstrip(chr(10))}\n{open_fence}"
    return text


def _clip_first_block_to_budget(block: str, max_tokens: int, used_tokens: int) -> str:
    char_budget = max(MIN_CLIP_CHARS, (max_tokens - used_tokens) * CHARS_PER_TOKEN_ESTIMATE)
    clipped = _close_unterminated_fence(block[:char_budget])
    return f"{clipped}\n\n> Обрезано по бюджету ~{max_tokens} токенов."


def _format_manifest(entries: list[tuple[str, RequestOp, str]], *, truncated: bool) -> str:
    flag = "[TRUNCATED]" if truncated else "[COMPLETE]"
    lines = [f"### Manifest {flag}"]
    for status, op, detail in entries:
        label = f"{status} ({detail})" if detail else status
        lines.append(f"- `{label}` — `{op.describe()}`")
    return "\n".join(lines)


def _resolve_request_budget(repo_root: Path, max_tokens: int | None) -> tuple[int, str, str]:
    cfg = load_config(repo_root)
    fallback = cfg.max_req_tokens if cfg.max_req_tokens is not None else cfg.max_tokens_ctx
    budget = max_tokens if max_tokens is not None else fallback
    stack = detect_stack(repo_root)
    ignore_pattern = get_repomix_ignores(stack, cfg.extra_excludes)
    return budget, stack, ignore_pattern


def _append_budget_overflow(
    sections: list[str],
    manifest: list[tuple[str, RequestOp, str]],
    ops: list[RequestOp],
    idx: int,
    compacted_text: str,
    budget: int,
    used_tokens: int,
) -> None:
    op = ops[idx]
    if len(sections) == 1:
        sections.append(_clip_first_block_to_budget(compacted_text, budget, used_tokens))
        manifest.append(("TRUNCATED", op, "budget"))
        for rem_op in ops[idx + 1 :]:
            manifest.append(("OMITTED", rem_op, "budget"))
        return
    sections.append(
        f"> Обрезано по бюджету ~{budget} токенов. "
        f"Оставшиеся запросы (начиная с `{op.describe()}`) "
        "отправь отдельным REQUEST."
    )
    for rem_op in ops[idx:]:
        manifest.append(("OMITTED", rem_op, "budget"))


def _finalize_request_response(
    sections: list[str],
    manifest: list[tuple[str, RequestOp, str]],
    *,
    budget_truncated: bool,
    allow_secrets: bool,
) -> tuple[int, str]:
    has_incomplete = budget_truncated or any(
        status in ("TRUNCATED", "OMITTED") for status, _, _ in manifest
    )
    if not budget_truncated:
        sections.append(
            "> For edits, output FILE:/SEARCH/REPLACE (using [sha:] from READ), "
            "WRITE:/CONTENT, MOVE:, or DELETE:."
        )
    sections.append(_format_manifest(manifest, truncated=has_incomplete))
    sections.append(EOF_MARKER)
    response = "\n\n".join(sections)
    if not check_secrets(response, allow_secrets=allow_secrets):
        return 2, ""
    return 0, response


def execute_request_text(
    request_text: str,
    repo_root: Path,
    *,
    max_tokens: int | None = None,
    allow_test: bool = False,
    allow_secrets: bool = False,
) -> tuple[int, str]:
    """Execute read-only/allowlisted REQUEST blocks and return (exit_code, response_markdown)."""
    if is_outgoing_prompt(request_text):
        return 2, ""

    ops = parse_request_ops(request_text)
    if not ops:
        return 1, "Блоки REQUEST не найдены."

    budget, stack, ignore_pattern = _resolve_request_budget(repo_root, max_tokens)
    reserve_tokens = min(
        max(0, budget // 4),
        MANIFEST_BASE_TOKENS + MANIFEST_PER_OP_TOKENS * len(ops),
    )

    sections: list[str] = [REQUEST_RESPONSE_MARKER]
    manifest: list[tuple[str, RequestOp, str]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    used_tokens = estimate_tokens(REQUEST_RESPONSE_MARKER)
    budget_truncated = False
    content_budget = max(0, budget - reserve_tokens)

    for idx, op in enumerate(ops):
        avail_tokens = max(0, content_budget - used_tokens)
        result = _execute_single_op(
            repo_root,
            op,
            ignore_pattern=ignore_pattern,
            stack=stack,
            allow_test=allow_test,
            remaining_tokens=avail_tokens,
            seen_keys=seen_keys,
        )
        block_tokens = estimate_tokens(result.text)
        if used_tokens + block_tokens > content_budget:
            result = _compact_op_result(
                repo_root,
                op,
                result,
                ignore_pattern=ignore_pattern,
                avail_tokens=avail_tokens,
            )
            block_tokens = estimate_tokens(result.text)
            if used_tokens + block_tokens > content_budget:
                budget_truncated = True
                _append_budget_overflow(
                    sections, manifest, ops, idx, result.text, budget, used_tokens
                )
                break

        sections.append(result.text)
        manifest.append((result.status, op, result.detail))
        used_tokens += block_tokens
        if result.status in ("OK", "TRUNCATED") and result.cache_key is not None:
            seen_keys.add(result.cache_key)

    return _finalize_request_response(
        sections,
        manifest,
        budget_truncated=budget_truncated,
        allow_secrets=allow_secrets,
    )
