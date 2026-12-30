from __future__ import annotations

import difflib
import os
import re
import stat
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    DELETE_DIRECTIVE_RE,
    MOVE_DIRECTIVE_RE,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
    normalize_newlines,
)
from ai_kit.core.git_repo import (
    is_inside_undo_dir,
    norm_sha8,
    safe_resolve_repo_path,
)
from ai_kit.core.task_plan import TASK_FILE_REL, archive_plan, load_task_plan
from ai_kit.core.verify_output import format_search_miss_hint

DIRECTIVE_LINE_RE = re.compile(r"^(FILE|WRITE|NEW_FILE):\s*(.+?)[ \t]*$")
_SINGLE_LINE_DIRECTIVE_RE = re.compile(r"^(MOVE|DELETE):[ \t]*(.*?)[ \t]*$")
_UNQUOTED_ARROW_RE = re.compile(r"[ \t]+->[ \t]+")
HEADING_FILE_RE = re.compile(r"^#{1,4}\s*`?([^\s`]+\.[a-zA-Z0-9]+)`?[ \t]*$")
SHA_SUFFIX_RE = re.compile(r"\s+\[sha:([0-9a-fA-F]{7,64})\]\s*$")
_CLOSING_FENCE_RE = re.compile(r"^(?:`{3,}|~{3,})[ \t]*$")
_WILDCARD_CHARS_RE = re.compile(r"[*?\[\]]")
MAX_PATCH_FILE_BYTES = 10 * 1024 * 1024
_MAX_PARSE_SNIPPET_LINE_LEN = 120
_EOF_SNIPPET_NON_EMPTY_LINES = 3


@dataclass(slots=True)
class PatchOp:
    op_type: str       # "PATCH" | "WRITE" | "MOVE" | "DELETE" | "ERROR"
    directive: str     # "FILE" | "WRITE" | "NEW_FILE" | "MOVE" | "DELETE"
    rel_path: str | None
    expected_sha: str | None
    search_block: str
    replace_block: str
    error: str = ""
    line_no: int = 0
    hint: str = ""
    dst_path: str | None = None


@dataclass(slots=True)
class FileState:
    content: str
    orig: str | None
    eol: str
    existed: bool
    written: bool
    orig_bytes: bytes | None = None
    deleted: bool = False
    out_bytes: bytes | None = None


@dataclass(slots=True)
class AppliedOp:
    idx: int
    kind: str          # "PATCH" | "CREATE" | "OVERWRITE" | "DELETE" | "MOVE"
    target: Path
    rel: str
    line: int
    tier: str


@dataclass(frozen=True, slots=True)
class PatchFailure:
    idx: int
    rel_path: str
    reason: str
    is_security: bool = False
    hint: str = ""
    actual_sha: str | None = None


SnapshotWriter = Callable[[Path, list[tuple[Path, Path, FileState, bytes]]], Path]


def _truncate_snippet_line(line: str, max_len: int = _MAX_PARSE_SNIPPET_LINE_LEN) -> str:
    if len(line) <= max_len:
        return line
    return line[: max_len - 3] + "..."


def _last_non_empty_line_no(source_lines: list[str], start_line: int = 1) -> int:
    start_idx = max(0, start_line - 1)
    for idx in range(len(source_lines) - 1, start_idx - 1, -1):
        if source_lines[idx].strip():
            return idx + 1
    for idx in range(len(source_lines) - 1, -1, -1):
        if source_lines[idx].strip():
            return idx + 1
    return 0


def _format_parse_snippet(
    source_lines: list[str],
    line_no: int,
    *,
    eof: bool = False,
    block_start_line: int = 1,
) -> str:
    if not source_lines:
        return ""
    if eof:
        start_idx = max(0, block_start_line - 1)
        non_empty = [
            idx + 1
            for idx in range(start_idx, len(source_lines))
            if source_lines[idx].strip()
        ]
        if not non_empty:
            non_empty = [
                idx + 1 for idx, line in enumerate(source_lines) if line.strip()
            ]
        if not non_empty:
            return ""
        selected = non_empty[-_EOF_SNIPPET_NON_EMPTY_LINES:]
        width = len(str(selected[-1]))
        marker_line = selected[-1]
        return "\n".join(
            f"{'>' if n == marker_line else ' '} {n:>{width}} | "
            f"{_truncate_snippet_line(source_lines[n - 1])}"
            for n in selected
        )

    total = len(source_lines)
    if line_no < 1 or line_no > total:
        return ""
    if total > 1 and source_lines[-1] == "" and line_no < total:
        total -= 1
    start = max(1, line_no - 1)
    end = min(total, line_no + 1)
    width = len(str(end))
    return "\n".join(
        f"{'>' if n == line_no else ' '} {n:>{width}} | "
        f"{_truncate_snippet_line(source_lines[n - 1])}"
        for n in range(start, end + 1)
    )


@dataclass(slots=True)
class _ParseCtx:
    ops: list[PatchOp]
    state: str = "IDLE"  # "IDLE" | "IN_SEARCH" | "IN_REPLACE" | "IN_CONTENT"
    cur_kind: str | None = None
    cur_file: str | None = None
    cur_sha: str | None = None
    pending_directive: bool = False
    search_lines: list[str] | None = None
    replace_lines: list[str] | None = None
    content_lines: list[str] | None = None
    source_lines: list[str] | None = None
    cur_line_no: int = 0
    block_start_line: int = 0

    def __post_init__(self) -> None:
        if self.search_lines is None:
            self.search_lines = []
        if self.replace_lines is None:
            self.replace_lines = []
        if self.content_lines is None:
            self.content_lines = []
        if self.source_lines is None:
            self.source_lines = []

    def emit_error(self, reason: str = "", *, eof: bool = False) -> None:
        assert self.source_lines is not None
        if eof:
            line_no = _last_non_empty_line_no(self.source_lines, self.block_start_line)
            if line_no == 0:
                line_no = self.cur_line_no or len(self.source_lines)
        else:
            line_no = self.cur_line_no
        hint = _format_parse_snippet(
            self.source_lines,
            line_no,
            eof=eof,
            block_start_line=self.block_start_line,
        )
        self.ops.append(
            PatchOp(
                "ERROR",
                self.cur_kind or "FILE",
                self.cur_file,
                self.cur_sha,
                "",
                "",
                error=reason,
                line_no=line_no,
                hint=hint,
            )
        )


@dataclass(slots=True)
class _ApplyCtx:
    repo_root_resolved: Path
    file_states: dict[str, tuple[Path, FileState]]
    sha_checked: set[str]
    applied_ops: list[AppliedOp]
    errors: list[PatchFailure]
    force_write: bool
    ignore_sha: bool
    applied: int = 0
    failed: int = 0


def _target_rel_posix(repo_root: Path, root_resolved: Path, target: Path) -> str:
    try:
        return target.relative_to(root_resolved).as_posix()
    except ValueError:
        try:
            return target.relative_to(repo_root).as_posix()
        except ValueError as exc:
            raise OSError(f"путь вне репозитория: {target}") from exc


def read_safe_repo_bytes(
    repo_root: Path,
    target: Path,
    *,
    max_bytes: int | None = None,
) -> bytes:
    """Safely read a regular, non-symlink file inside repo_root up to max_bytes."""
    limit = MAX_PATCH_FILE_BYTES if max_bytes is None else max_bytes
    root_resolved = repo_root.resolve()
    rel_posix = _target_rel_posix(repo_root, root_resolved, target)
    safe = safe_resolve_repo_path(root_resolved, rel_posix, reject_symlinks=True)
    if safe is None:
        raise OSError(f"небезопасный путь: {rel_posix}")

    checked_path, posix_rel = safe
    if not stat.S_ISREG(checked_path.lstat().st_mode):
        raise OSError(f"не является обычным файлом: {posix_rel.as_posix()}")

    with checked_path.open("rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"не является обычным файлом: {posix_rel.as_posix()}")
        if st.st_size > limit:
            raise OSError(
                f"файл слишком большой ({st.st_size} байт > {limit}): {posix_rel.as_posix()}"
            )
        data = f.read(limit + 1)

    if len(data) > limit:
        raise OSError(f"файл слишком большой (> {limit} байт): {posix_rel.as_posix()}")
    return data


def _parse_directive_target(raw_path: str) -> tuple[str, str | None]:
    path = raw_path.strip()
    sha: str | None = None
    sm = SHA_SUFFIX_RE.search(path)
    if sm:
        sha = sm.group(1).lower()
        path = path[: sm.start()].strip()
    return path.strip("`").strip(), sha


def _switch_to_directive(ctx: _ParseCtx, dm: re.Match[str]) -> None:
    ctx.state = "IDLE"
    ctx.search_lines = []
    ctx.replace_lines = []
    ctx.content_lines = []
    ctx.cur_kind = dm.group(1)
    ctx.cur_file, ctx.cur_sha = _parse_directive_target(dm.group(2))
    ctx.pending_directive = True
    ctx.block_start_line = ctx.cur_line_no


def _strip_path_token(raw: str) -> str:
    return raw.strip().strip("`").strip()


def _reset_directive_target(ctx: _ParseCtx) -> None:
    ctx.cur_kind = None
    ctx.cur_file = None
    ctx.cur_sha = None


def _emit_directive_error(ctx: _ParseCtx, directive: str, reason: str) -> None:
    ctx.cur_kind = directive
    ctx.cur_file = None
    ctx.cur_sha = None
    ctx.block_start_line = ctx.cur_line_no
    ctx.emit_error(reason)
    _reset_directive_target(ctx)


def _handle_move_directive(ctx: _ParseCtx, line: str) -> None:
    m = MOVE_DIRECTIVE_RE.match(line)
    if not m:
        _emit_directive_error(
            ctx,
            "MOVE",
            "неверный формат директивы MOVE (ожидается 'MOVE: old -> new [sha:xxxxxxxx]')",
        )
        return

    raw_src = m.group("src")
    raw_dst = m.group("dst")
    src = _strip_path_token(raw_src)
    dst = _strip_path_token(raw_dst)
    if not src or not dst:
        _emit_directive_error(
            ctx,
            "MOVE",
            "пустой путь источника или назначения в директиве MOVE",
        )
        return
    if not raw_dst.startswith("`") and _UNQUOTED_ARROW_RE.search(raw_dst):
        _emit_directive_error(
            ctx,
            "MOVE",
            "неверный формат директивы MOVE: лишний разделитель '->'",
        )
        return

    sha = m.group("sha").lower() if m.group("sha") else None
    ctx.ops.append(
        PatchOp(
            "MOVE",
            "MOVE",
            src,
            sha,
            "",
            "",
            line_no=ctx.cur_line_no,
            dst_path=dst,
        )
    )
    _reset_directive_target(ctx)


def _handle_delete_directive(ctx: _ParseCtx, line: str) -> None:
    m = DELETE_DIRECTIVE_RE.match(line)
    if not m:
        _emit_directive_error(
            ctx,
            "DELETE",
            "неверный формат директивы DELETE (ожидается 'DELETE: path [sha:xxxxxxxx]')",
        )
        return

    path = _strip_path_token(m.group("path"))
    if not path:
        _emit_directive_error(
            ctx,
            "DELETE",
            "пустой путь в директиве DELETE",
        )
        return

    sha = m.group("sha").lower() if m.group("sha") else None
    ctx.ops.append(
        PatchOp(
            "DELETE",
            "DELETE",
            path,
            sha,
            "",
            "",
            line_no=ctx.cur_line_no,
        )
    )
    _reset_directive_target(ctx)


def _handle_idle_line(ctx: _ParseCtx, line: str, stripped: str) -> None:
    if stripped == SEARCH_START_MARKER:
        ctx.pending_directive = False
        ctx.search_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_SEARCH"
        return
    if stripped == CONTENT_START_MARKER:
        ctx.pending_directive = False
        ctx.content_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_CONTENT"
        return
    if stripped in (BLOCK_SEP_MARKER, SEARCH_END_MARKER, CONTENT_END_MARKER):
        ctx.pending_directive = False
        ctx.emit_error(f"лишний маркер '{stripped}' вне блока")
        return

    dm = DIRECTIVE_LINE_RE.match(line)
    if dm:
        if ctx.pending_directive:
            ctx.emit_error()
        _switch_to_directive(ctx, dm)
        return

    sm = _SINGLE_LINE_DIRECTIVE_RE.match(line)
    if sm:
        if ctx.pending_directive:
            ctx.emit_error()
        ctx.pending_directive = False
        ctx.search_lines = []
        ctx.replace_lines = []
        ctx.content_lines = []
        if sm.group(1) == "MOVE":
            _handle_move_directive(ctx, line)
        else:
            _handle_delete_directive(ctx, line)
        return

    hm = HEADING_FILE_RE.match(line)
    if hm:
        if ctx.pending_directive:
            ctx.emit_error()
        ctx.cur_kind = "FILE"
        ctx.cur_file = hm.group(1).strip("`").strip()
        ctx.cur_sha = None
        ctx.pending_directive = False
        ctx.block_start_line = ctx.cur_line_no


def _handle_search_line(ctx: _ParseCtx, line: str, stripped: str) -> None:
    assert ctx.search_lines is not None
    if stripped == BLOCK_SEP_MARKER:
        ctx.replace_lines = []
        ctx.state = "IN_REPLACE"
    elif stripped == SEARCH_START_MARKER:
        ctx.emit_error("незакрытый SEARCH-блок перед новым SEARCH")
        ctx.search_lines = []
        ctx.block_start_line = ctx.cur_line_no
    elif stripped == CONTENT_START_MARKER:
        ctx.emit_error("незакрытый SEARCH-блок перед CONTENT")
        ctx.content_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_CONTENT"
    elif stripped == SEARCH_END_MARKER:
        ctx.emit_error(
            f"закрывающий маркер '{SEARCH_END_MARKER}' без разделителя '{BLOCK_SEP_MARKER}'"
        )
        ctx.state = "IDLE"
    elif stripped == CONTENT_END_MARKER:
        ctx.emit_error(f"неожиданный маркер '{CONTENT_END_MARKER}' внутри SEARCH-блока")
        ctx.state = "IDLE"
    else:
        ctx.search_lines.append(line)


def _is_replace_end_boundary(ctx: _ParseCtx) -> bool:
    assert ctx.source_lines is not None
    for next_line in ctx.source_lines[ctx.cur_line_no :]:
        if not next_line.strip():
            continue
        return bool(
            DIRECTIVE_LINE_RE.match(next_line)
            or _SINGLE_LINE_DIRECTIVE_RE.match(next_line)
            or HEADING_FILE_RE.match(next_line)
            or _CLOSING_FENCE_RE.match(next_line)
        )
    return True


def _finalize_replace_op(ctx: _ParseCtx, *, fallback: bool = False) -> None:
    assert ctx.search_lines is not None and ctx.replace_lines is not None
    if fallback:
        target_label = (
            f"{ctx.cur_kind or 'FILE'}: {ctx.cur_file}"
            if ctx.cur_file
            else "без активного FILE:/WRITE:"
        )
        print(
            f"⚠️  {target_label} (line {ctx.cur_line_no}): "
            f"REPLACE-блок закрыт маркером '{CONTENT_END_MARKER}' "
            f"вместо '{SEARCH_END_MARKER}' — применён мягкий фолбэк.",
            file=sys.stderr,
        )
    ctx.ops.append(
        PatchOp(
            "PATCH",
            ctx.cur_kind or "FILE",
            ctx.cur_file,
            ctx.cur_sha,
            "\n".join(ctx.search_lines),
            "\n".join(ctx.replace_lines),
        )
    )
    ctx.search_lines = []
    ctx.replace_lines = []
    ctx.state = "IDLE"


def _handle_replace_line(ctx: _ParseCtx, line: str, stripped: str) -> None:
    assert ctx.search_lines is not None and ctx.replace_lines is not None
    if stripped == SEARCH_END_MARKER:
        _finalize_replace_op(ctx)
    elif stripped == BLOCK_SEP_MARKER:
        ctx.emit_error(
            f"лишний разделитель '{BLOCK_SEP_MARKER}' внутри REPLACE-блока "
            f"(ожидался '{SEARCH_END_MARKER}')"
        )
        ctx.search_lines = []
        ctx.replace_lines = []
        ctx.state = "IDLE"
    elif stripped == SEARCH_START_MARKER:
        ctx.emit_error(
            f"незакрытый REPLACE-блок перед новым SEARCH (ожидался '{SEARCH_END_MARKER}')"
        )
        ctx.search_lines = []
        ctx.replace_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_SEARCH"
    elif stripped == CONTENT_START_MARKER:
        ctx.emit_error(
            f"незакрытый REPLACE-блок перед CONTENT (ожидался '{SEARCH_END_MARKER}')"
        )
        ctx.search_lines = []
        ctx.replace_lines = []
        ctx.content_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_CONTENT"
    elif stripped == CONTENT_END_MARKER:
        if _is_replace_end_boundary(ctx):
            _finalize_replace_op(ctx, fallback=True)
            return
        ctx.emit_error(
            f"неожиданный маркер '{CONTENT_END_MARKER}' внутри REPLACE-блока "
            f"(ожидался '{SEARCH_END_MARKER}')"
        )
        ctx.search_lines = []
        ctx.replace_lines = []
        ctx.state = "IDLE"
    elif dm := DIRECTIVE_LINE_RE.match(line):
        ctx.emit_error(
            f"незакрытый REPLACE-блок перед {dm.group(1)}: "
            f"(ожидался '{SEARCH_END_MARKER}')"
        )
        _switch_to_directive(ctx, dm)
    else:
        ctx.replace_lines.append(line)


def _handle_content_line(ctx: _ParseCtx, line: str, stripped: str) -> None:
    assert ctx.content_lines is not None
    if stripped == CONTENT_END_MARKER:
        ctx.ops.append(
            PatchOp(
                "WRITE",
                ctx.cur_kind or "",
                ctx.cur_file,
                ctx.cur_sha,
                "",
                "\n".join(ctx.content_lines),
            )
        )
        ctx.content_lines = []
        ctx.state = "IDLE"
    elif stripped == CONTENT_START_MARKER:
        ctx.emit_error(
            f"незакрытый CONTENT-блок перед новым CONTENT (ожидался '{CONTENT_END_MARKER}')"
        )
        ctx.content_lines = []
        ctx.block_start_line = ctx.cur_line_no
    elif stripped == SEARCH_START_MARKER:
        ctx.emit_error(
            f"незакрытый CONTENT-блок перед SEARCH (ожидался '{CONTENT_END_MARKER}')"
        )
        ctx.content_lines = []
        ctx.search_lines = []
        ctx.block_start_line = ctx.cur_line_no
        ctx.state = "IN_SEARCH"
    elif stripped == BLOCK_SEP_MARKER:
        ctx.emit_error(
            f"лишний разделитель '{BLOCK_SEP_MARKER}' внутри CONTENT-блока "
            f"(ожидался '{CONTENT_END_MARKER}')"
        )
        ctx.content_lines = []
        ctx.state = "IDLE"
    elif stripped == SEARCH_END_MARKER:
        ctx.emit_error(
            f"неожиданный маркер '{SEARCH_END_MARKER}' внутри CONTENT-блока "
            f"(ожидался '{CONTENT_END_MARKER}')"
        )
        ctx.content_lines = []
        ctx.state = "IDLE"
    elif dm := DIRECTIVE_LINE_RE.match(line):
        ctx.emit_error(
            f"незакрытый CONTENT-блок перед {dm.group(1)}: "
            f"(ожидался '{CONTENT_END_MARKER}')"
        )
        _switch_to_directive(ctx, dm)
    else:
        ctx.content_lines.append(line)


_STATE_HANDLERS: dict[str, Callable[[_ParseCtx, str, str], None]] = {
    "IDLE": _handle_idle_line,
    "IN_SEARCH": _handle_search_line,
    "IN_REPLACE": _handle_replace_line,
    "IN_CONTENT": _handle_content_line,
}


def _finalize_parse_state(ctx: _ParseCtx) -> None:
    if ctx.state == "IN_SEARCH":
        ctx.emit_error("незакрытый SEARCH-блок", eof=True)
    elif ctx.state == "IN_REPLACE":
        ctx.emit_error("незакрытый REPLACE-блок", eof=True)
    elif ctx.state == "IN_CONTENT":
        ctx.emit_error("незакрытый CONTENT-блок", eof=True)
    elif ctx.pending_directive:
        ctx.emit_error(eof=True)


def parse_patch_ops(text: str) -> list[PatchOp]:
    normalized = normalize_newlines(text)
    if not normalized.strip():
        return []

    source_lines = normalized.split("\n")
    ctx = _ParseCtx(ops=[], source_lines=source_lines)
    for line_no, line in enumerate(source_lines, 1):
        ctx.cur_line_no = line_no
        _STATE_HANDLERS[ctx.state](ctx, line, line.rstrip(" \t"))
    _finalize_parse_state(ctx)
    return ctx.ops


def _first_diff_offset(search_s: str, replace_s: str) -> int:
    s_lines = search_s.splitlines()
    r_lines = replace_s.splitlines()
    for idx in range(min(len(s_lines), len(r_lines))):
        if s_lines[idx] != r_lines[idx]:
            return idx
    return min(len(s_lines), len(r_lines))


def _format_link(target: Path, line_no: int, *, is_jetbrains: bool) -> str:
    label = f"{target.name}:{line_no}"
    if is_jetbrains or not sys.stdout.isatty():
        return label
    return f"\033]8;;{target.as_uri()}\033\\{label}\033]8;;\033\\"


def _leading_ws(s: str) -> str:
    return s[: len(s) - len(s.lstrip(" \t"))]


def _window_matches_indent_norm(
    window: list[str],
    s_norm: list[str],
    expected_non_empty: int,
) -> str | None:
    w_non_empty = [line.rstrip("\r\n") for line in window if line.strip()]
    if len(w_non_empty) != expected_non_empty:
        return None
    w_base_ws = min((_leading_ws(line) for line in w_non_empty), key=len)
    w_base_len = len(w_base_ws)
    for wl, sn in zip(window, s_norm, strict=True):
        w_stripped = wl.rstrip("\r\n")
        actual = "" if not w_stripped.strip() else w_stripped[w_base_len:].rstrip()
        if actual != sn:
            return None
    return w_base_ws


def find_indent_agnostic_match(
    content: str, search_block: str
) -> tuple[tuple[int, int, str, str] | None, int]:
    c_lines = content.splitlines(keepends=True)
    s_lines = search_block.splitlines()
    s_non_empty = [line for line in s_lines if line.strip()]
    if not s_non_empty or len(s_lines) > len(c_lines):
        return None, 0

    s_base_ws = min((_leading_ws(line) for line in s_non_empty), key=len)
    s_base_len = len(s_base_ws)
    s_norm = [("" if not line.strip() else line[s_base_len:].rstrip()) for line in s_lines]

    matches: list[tuple[int, str]] = []
    n = len(s_lines)
    for start in range(len(c_lines) - n + 1):
        w_base_ws = _window_matches_indent_norm(
            c_lines[start : start + n], s_norm, len(s_non_empty)
        )
        if w_base_ws is None:
            continue
        matches.append((start, w_base_ws))
        if len(matches) > 1:
            break

    if len(matches) != 1:
        return None, len(matches)

    start, w_base_ws = matches[0]
    return (start, n, s_base_ws, w_base_ws), 1


def find_trimmed_eol_match(content: str, search_block: str) -> tuple[tuple[int, int] | None, int]:
    c_lines = [line.rstrip("\r\n").rstrip() for line in content.splitlines()]
    s_lines = [line.rstrip() for line in search_block.splitlines()]
    n = len(s_lines)
    if n == 0 or n > len(c_lines):
        return None, 0

    matches: list[int] = []
    for start in range(len(c_lines) - n + 1):
        if c_lines[start : start + n] == s_lines:
            matches.append(start)
            if len(matches) > 1:
                break

    if len(matches) != 1:
        return None, len(matches)
    return (matches[0], n), 1


def reindent_replace(replace_block: str, s_base_ws: str, w_base_ws: str) -> str:
    if replace_block == "":
        return ""
    s_len, w_len = len(s_base_ws), len(w_base_ws)
    out: list[str] = []
    for line in replace_block.splitlines():
        if not line.strip():
            out.append("")
        elif s_len == 0:
            out.append(w_base_ws + line)
        elif line.startswith(s_base_ws):
            out.append(w_base_ws + line[s_len:])
        elif w_len >= s_len:
            out.append(w_base_ws[: w_len - s_len] + line)
        else:
            drop = min(s_len - w_len, len(_leading_ws(line)))
            out.append(line[drop:])
    return "\n".join(out)


def _load_target(
    file_states: dict[Path, FileState],
    target: Path,
    *,
    repo_root: Path | None = None,
) -> FileState:
    if target not in file_states:
        if repo_root is not None:
            raw_bytes = read_safe_repo_bytes(repo_root, target)
        else:
            raw_bytes = read_safe_repo_bytes(target.parent, target)
        raw_str = raw_bytes.decode("utf-8")
        eol = "\r\n" if "\r\n" in raw_str else "\n"
        norm = raw_str.replace("\r\n", "\n")
        file_states[target] = FileState(
            content=norm,
            orig=norm,
            eol=eol,
            existed=True,
            written=False,
            orig_bytes=raw_bytes,
        )
    return file_states[target]


def _record_error(
    ctx: _ApplyCtx,
    idx: int,
    rel_path: str | None,
    reason: str,
    *,
    is_security: bool = False,
    hint: str = "",
    actual_sha: str | None = None,
) -> None:
    ctx.errors.append(
        PatchFailure(
            idx=idx,
            rel_path=rel_path or "",
            reason=reason,
            is_security=is_security,
            hint="" if is_security else hint,
            actual_sha=None if is_security else actual_sha,
        )
    )


def _record_early_error(
    msg: str,
    out_errors: list[PatchFailure] | None,
    *,
    is_security: bool = False,
) -> int:
    print(f"❌ {msg}", file=sys.stderr)
    if out_errors is not None:
        out_errors.append(PatchFailure(idx=0, rel_path="", reason=msg, is_security=is_security))
    return 1


def _print_op_parse_error(idx: int, op: PatchOp) -> str:
    detail = op.error or "не найден блок SEARCH/REPLACE или CONTENT"
    if op.rel_path:
        prefix = f"{op.directive}: {op.rel_path}"
    elif op.directive in ("MOVE", "DELETE"):
        prefix = f"{op.directive}:"
    else:
        prefix = "без активного FILE:/WRITE:"
    location = f" (line {op.line_no})" if op.line_no > 0 else ""
    reason = f"{prefix}{location}: {detail}"
    print(f"❌ [{idx}] {reason}", file=sys.stderr)
    if op.hint:
        print(op.hint, file=sys.stderr)
    return reason


def _resolve_op_target(ctx: _ApplyCtx, idx: int, op: PatchOp) -> tuple[Path, Path] | None:
    if not op.rel_path:
        msg = "Не указан FILE: / WRITE: перед блоком"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, "", msg, is_security=False)
        return None

    resolved_target = safe_resolve_repo_path(
        ctx.repo_root_resolved, op.rel_path, reject_symlinks=True
    )
    if resolved_target is None:
        norm_check = PurePosixPath(op.rel_path.strip().replace("\\", "/"))
        if is_inside_undo_dir(norm_check):
            msg = f"Запись в защищённую директорию снапшотов .ai/undo/ запрещена: {op.rel_path}"
        else:
            msg = f"Небезопасный путь или путь вне репозитория: {op.rel_path}"
        print(f"⚠️  [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None

    target, posix_rel = resolved_target
    return target, Path(*posix_rel.parts)


def _is_inside_ai_dir(rel_norm: Path | PurePosixPath) -> bool:
    parts = rel_norm.parts
    return bool(parts) and parts[0].casefold() == ".ai"


def _has_junction_component(repo_root_resolved: Path, posix_rel: PurePosixPath) -> bool:
    cur = repo_root_resolved
    for part in posix_rel.parts:
        cur = cur / part
        if getattr(cur, "is_junction", lambda: False)():
            return True
    return False


def _resolve_file_op_path(
    ctx: _ApplyCtx,
    idx: int,
    directive: str,
    raw_path: str | None,
) -> tuple[Path, Path] | None:
    if not raw_path or not raw_path.strip():
        msg = f"Не указан путь в директиве {directive}:"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, "", msg, is_security=False)
        return None

    if _WILDCARD_CHARS_RE.search(raw_path):
        msg = f"Wildcards (*, ?, [, ]) запрещены в директиве {directive}: {raw_path}"
        print(f"⚠️  [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, raw_path, msg, is_security=True)
        return None

    resolved_target = safe_resolve_repo_path(
        ctx.repo_root_resolved, raw_path, reject_symlinks=True
    )
    if resolved_target is None:
        norm_check = PurePosixPath(raw_path.strip().replace("\\", "/"))
        if is_inside_undo_dir(norm_check):
            msg = (
                f"Операция {directive}: в защищённой директории снапшотов "
                f".ai/undo/ запрещена: {raw_path}"
            )
        else:
            msg = f"Небезопасный путь или путь вне репозитория: {raw_path}"
        print(f"⚠️  [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, raw_path, msg, is_security=True)
        return None

    target, posix_rel = resolved_target
    if _has_junction_component(ctx.repo_root_resolved, posix_rel):
        msg = f"Небезопасный путь (junction) в директиве {directive}: {raw_path}"
        print(f"⚠️  [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, raw_path, msg, is_security=True)
        return None

    if _is_inside_ai_dir(posix_rel):
        msg = f"Директива {directive}: запрещена для директории .ai/: {raw_path}"
        print(f"⚠️  [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, raw_path, msg, is_security=True)
        return None

    return target, Path(*posix_rel.parts)


def _resolve_write_state(
    ctx: _ApplyCtx,
    target: Path,
    rel_posix: str,
) -> tuple[FileState | None, bool, bool]:
    existing_entry = ctx.file_states.get(rel_posix)
    if existing_entry is not None:
        st = existing_entry[1]
        return st, st.deleted, st.existed
    collided = _find_case_collision_state(ctx, target, rel_posix)
    if collided is None:
        return None, False, target.exists()
    if not collided.deleted:
        return collided, False, collided.existed
    return None, True, False


def _init_write_state(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    *,
    rel_posix: str,
    new_body: str,
    existed_on_disk: bool,
) -> bool:
    orig_norm: str | None = None
    orig_bytes: bytes | None = None
    eol = "\n"
    if existed_on_disk:
        try:
            orig_bytes = read_safe_repo_bytes(ctx.repo_root_resolved, target)
            raw_str = orig_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            msg = f"Не удалось прочитать {op.rel_path} как UTF-8: {exc}"
            print(f"❌ [{idx}] {msg}", file=sys.stderr)
            _record_error(ctx, idx, op.rel_path, msg, is_security=True)
            return False
        eol = "\r\n" if "\r\n" in raw_str else "\n"
        orig_norm = raw_str.replace("\r\n", "\n")

    ctx.file_states[rel_posix] = (
        target,
        FileState(
            content=new_body,
            orig=orig_norm,
            eol=eol,
            existed=existed_on_disk,
            written=True,
            orig_bytes=orig_bytes,
        ),
    )
    return True


def _apply_write_op(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    rel_norm: Path,
) -> bool:
    if op.directive not in ("WRITE", "NEW_FILE"):
        msg = (
            f"Для блока CONTENT требуется явная директива "
            f"WRITE: или NEW_FILE: ({op.rel_path})"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return False

    if target.exists() and target.is_dir():
        msg = f"Целевой путь является директорией: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return False

    rel_posix = rel_norm.as_posix()
    is_ai_doc = len(rel_norm.parts) >= 1 and rel_norm.parts[0] == ".ai"
    existing_state, deleted_in_patch, existed_on_disk = _resolve_write_state(
        ctx, target, rel_posix
    )

    if existed_on_disk and not deleted_in_patch and not is_ai_doc and not ctx.force_write:
        msg = (
            f"Файл уже существует: {op.rel_path} "
            "(для перезаписи вне .ai/ используйте --force-write или SEARCH/REPLACE)"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return False

    new_body = op.replace_block + ("\n" if op.replace_block else "")
    if existing_state is not None:
        existing_state.content = new_body
        existing_state.deleted = False
        existing_state.written = True
        existing_state.out_bytes = None
    elif not _init_write_state(
        ctx,
        idx,
        op,
        target,
        rel_posix=rel_posix,
        new_body=new_body,
        existed_on_disk=existed_on_disk,
    ):
        return False

    ctx.applied_ops.append(
        AppliedOp(
            idx=idx,
            kind="OVERWRITE" if existed_on_disk else "CREATE",
            target=target,
            rel=str(rel_norm),
            line=1,
            tier="WRITE",
        )
    )
    return True


def _replace_lines_window(content: str, line_start: int, line_count: int, replacement: str) -> str:
    lines = content.splitlines(keepends=True)
    sep = "\n" if lines and lines[line_start + line_count - 1].endswith("\n") else ""
    tail = "".join(lines[line_start + line_count :])
    if replacement == "":
        return "".join(lines[:line_start]) + tail
    return "".join(lines[:line_start]) + replacement + sep + tail


def _try_tier1_match(
    content: str,
    search_block: str,
    replace_block: str,
    rel_path: str,
    idx: int,
) -> tuple[str, tuple[str, int, str] | None, str]:
    count = content.count(search_block)
    if count == 0:
        return "MISS", None, ""
    if count > 1:
        msg = f"Найдено {count} совпадений в {rel_path} — нужен больший контекст"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        return "AMBIGUOUS", None, msg

    match_idx = content.index(search_block)
    start_line = content[:match_idx].count("\n") + 1
    if replace_block == "" and (search_block + "\n") in content:
        new_content = content.replace(search_block + "\n", "", 1)
    else:
        new_content = content.replace(search_block, replace_block, 1)
    return "OK", (new_content, start_line, "T1"), ""


def _try_tier2_match(
    content: str,
    search_block: str,
    replace_block: str,
    rel_path: str,
    idx: int,
) -> tuple[str, tuple[str, int, str] | None, str]:
    t2_match, t2_count = find_trimmed_eol_match(content, search_block)
    if t2_count == 1 and t2_match is not None:
        line_start, line_count = t2_match
        new_content = _replace_lines_window(content, line_start, line_count, replace_block)
        return "OK", (new_content, line_start + 1, "T2"), ""
    if t2_count > 1:
        msg = f"Найдено {t2_count} совпадений (без trailing whitespace) в {rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        return "AMBIGUOUS", None, msg
    return "MISS", None, ""


def _try_tier3_match(
    content: str,
    search_block: str,
    replace_block: str,
    rel_path: str,
    idx: int,
) -> tuple[str, tuple[str, int, str] | None, str]:
    match, t3_count = find_indent_agnostic_match(content, search_block)
    if t3_count == 1 and match is not None:
        line_start, line_count, s_base_ws, w_base_ws = match
        adj_replace = reindent_replace(replace_block, s_base_ws, w_base_ws)
        new_content = _replace_lines_window(content, line_start, line_count, adj_replace)
        return "OK", (new_content, line_start + 1, "T3-indent"), ""
    if t3_count > 1:
        msg = f"Найдено >1 совпадений (indent-agnostic) в {rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        return "AMBIGUOUS", None, msg
    return "MISS", None, ""


def _build_miss_hint(
    content: str,
    search_block: str,
    rel_path: str,
    *,
    orig_content: str | None = None,
) -> str:
    if orig_content is None:
        return format_search_miss_hint(content, search_block, rel_path)

    orig_hint = format_search_miss_hint(orig_content, search_block, rel_path)
    if orig_hint:
        note = (
            f"   (Примечание: {rel_path} изменён предыдущим блоком патча в памяти, "
            "но на диске остаётся исходное содержимое.)"
        )
        return f"{note}\n{orig_hint}"

    in_mem_label = (
        f"In-memory buffer in {rel_path} (modified by earlier patch block, NOT on disk)"
    )
    return format_search_miss_hint(
        content,
        search_block,
        rel_path,
        source_label=in_mem_label,
    )


def _match_and_replace(
    content: str,
    search_block: str,
    replace_block: str,
    rel_path: str,
    idx: int,
    *,
    orig_content: str | None = None,
) -> tuple[tuple[str, int, str] | None, str, str]:
    for matcher in (_try_tier1_match, _try_tier2_match, _try_tier3_match):
        status, result, reason = matcher(content, search_block, replace_block, rel_path, idx)
        if status == "OK":
            return result, "", ""
        if status == "AMBIGUOUS":
            return None, reason, ""

    reason = f"SEARCH-блок не найден в {rel_path}"
    print(f"❌ [{idx}] {reason}", file=sys.stderr)
    miss_hint = _build_miss_hint(
        content,
        search_block,
        rel_path,
        orig_content=orig_content,
    )
    if miss_hint:
        print(miss_hint, file=sys.stderr)
    return None, reason, miss_hint


def _decode_out_bytes_state(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    state: FileState,
) -> FileState | None:
    assert state.out_bytes is not None
    try:
        raw_str = state.out_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"Не удалось прочитать {op.rel_path} как UTF-8: {exc}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None
    state.eol = "\r\n" if "\r\n" in raw_str else "\n"
    state.content = raw_str.replace("\r\n", "\n")
    state.out_bytes = None
    return state


def _load_new_patch_target(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    rel_posix: str,
) -> FileState | None:
    if not target.exists():
        msg = f"Файл не найден: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return None
    if target.is_dir():
        msg = f"Целевой путь является директорией: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None
    try:
        temp_states: dict[Path, FileState] = {}
        loaded = _load_target(temp_states, target, repo_root=ctx.repo_root_resolved)
        ctx.file_states[rel_posix] = (target, loaded)
        return loaded
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Не удалось прочитать {op.rel_path} как UTF-8: {exc}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None


def _ensure_patch_target_loaded(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    rel_posix: str,
) -> FileState | None:
    existing_entry = ctx.file_states.get(rel_posix)
    existing_state = existing_entry[1] if existing_entry is not None else None
    if existing_state is None:
        existing_state = _find_case_collision_state(ctx, target, rel_posix)
    if existing_state is None:
        return _load_new_patch_target(ctx, idx, op, target, rel_posix)
    if existing_state.deleted:
        msg = f"Файл удалён предыдущей операцией патча: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return None
    if existing_state.out_bytes is not None:
        return _decode_out_bytes_state(ctx, idx, op, existing_state)
    return existing_state


def _check_expected_sha(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    rel_posix: str,
    *,
    orig: str | None,
    orig_bytes: bytes | None = None,
) -> bool:
    if not op.expected_sha or ctx.ignore_sha or rel_posix in ctx.sha_checked:
        return True

    if orig is not None:
        actual_sha = norm_sha8(orig)
    elif orig_bytes is not None:
        try:
            raw_str = orig_bytes.decode("utf-8")
        except UnicodeDecodeError:
            msg = (
                f"Не удалось проверить sha:{op.expected_sha} для бинарного файла "
                f"{op.rel_path} (обход: --ignore-sha)"
            )
            print(f"❌ [{idx}] {msg}", file=sys.stderr)
            _record_error(ctx, idx, op.rel_path, msg, is_security=False)
            return False
        actual_sha = norm_sha8(raw_str.replace("\r\n", "\n"))
    else:
        return True

    if not actual_sha.startswith(op.expected_sha):
        msg = (
            f"Дрейф файла {op.rel_path}: ожидался sha:{op.expected_sha}, "
            f"на диске sha:{actual_sha} (обход: --ignore-sha)"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(
            ctx, idx, op.rel_path, msg, is_security=False, actual_sha=actual_sha
        )
        return False
    ctx.sha_checked.add(rel_posix)
    return True


def _validate_sha_and_search(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    rel_posix: str,
    st: FileState,
) -> bool:
    if not _check_expected_sha(
        ctx, idx, op, rel_posix, orig=st.orig, orig_bytes=st.orig_bytes
    ):
        return False

    if not op.search_block:
        msg = f"Пустой SEARCH-блок для {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        disk_sha = norm_sha8(st.orig) if st.orig is not None else None
        _record_error(ctx, idx, op.rel_path, msg, is_security=False, actual_sha=disk_sha)
        return False
    return True


def _apply_patch_op(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    rel_norm: Path,
) -> bool:
    rel_posix = rel_norm.as_posix()
    st = _ensure_patch_target_loaded(ctx, idx, op, target, rel_posix)
    if st is None or not _validate_sha_and_search(ctx, idx, op, rel_posix, st):
        return False

    modified_in_memory = st.orig is not None and st.content != st.orig
    matched, reason, hint = _match_and_replace(
        st.content,
        op.search_block,
        op.replace_block,
        op.rel_path or "",
        idx,
        orig_content=st.orig if modified_in_memory else None,
    )
    if matched is None:
        actual_sha = norm_sha8(st.orig) if st.orig is not None else None
        _record_error(
            ctx,
            idx,
            op.rel_path,
            reason,
            is_security=False,
            hint=hint,
            actual_sha=actual_sha,
        )
        return False

    new_content, start_line, tier = matched
    target_line = start_line + _first_diff_offset(op.search_block, op.replace_block)
    line_delta = len(new_content.splitlines()) - len(st.content.splitlines())
    for prev in ctx.applied_ops:
        if (
            prev.kind != "MOVE"
            and PurePosixPath(prev.rel.replace("\\", "/")).as_posix() == rel_posix
            and prev.line > start_line
        ):
            prev.line += line_delta

    st.content = new_content
    ctx.applied_ops.append(
        AppliedOp(
            idx=idx,
            kind="PATCH",
            target=target,
            rel=str(rel_norm),
            line=target_line,
            tier=tier,
        )
    )
    return True


def _read_delete_source_bytes(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
) -> bytes | None:
    try:
        lst = target.lstat()
    except FileNotFoundError:
        msg = f"Файл не найден: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return None
    except OSError as exc:
        msg = f"Не удалось прочитать метаданные {op.rel_path}: {exc}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None

    if not stat.S_ISREG(lst.st_mode):
        msg = (
            f"Целевой путь является директорией: {op.rel_path}"
            if stat.S_ISDIR(lst.st_mode)
            else f"Не является обычным файлом: {op.rel_path}"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None

    try:
        return read_safe_repo_bytes(ctx.repo_root_resolved, target)
    except OSError as exc:
        msg = f"Не удалось прочитать {op.rel_path}: {exc}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=True)
        return None


def _apply_delete_op(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    target: Path,
    rel_norm: Path,
) -> bool:
    rel_posix = rel_norm.as_posix()
    entry = ctx.file_states.get(rel_posix)
    st = entry[1] if entry is not None else None
    if st is None:
        st = _find_case_collision_state(ctx, target, rel_posix)
    if st is not None and st.deleted:
        msg = f"Файл уже удалён предыдущей операцией патча: {op.rel_path}"
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return False

    is_new_state = st is None
    if is_new_state:
        orig_bytes = _read_delete_source_bytes(ctx, idx, op, target)
        if orig_bytes is None:
            return False
        st = FileState(
            content="",
            orig=None,
            eol="\r\n" if b"\r\n" in orig_bytes else "\n",
            existed=True,
            written=False,
            orig_bytes=orig_bytes,
        )

    assert st is not None
    if not _check_expected_sha(
        ctx, idx, op, rel_posix, orig=st.orig, orig_bytes=st.orig_bytes
    ):
        return False

    st.deleted = True
    st.content = ""
    st.out_bytes = None
    if is_new_state:
        ctx.file_states[rel_posix] = (target, st)

    ctx.applied_ops.append(
        AppliedOp(
            idx=idx,
            kind="DELETE",
            target=target,
            rel=str(rel_norm),
            line=1,
            tier="DELETE",
        )
    )
    return True


def _check_move_same_target(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    src_target: Path,
    src_posix: str,
    dst_target: Path,
    dst_posix: str,
) -> bool:
    if src_posix == dst_posix:
        msg = (
            f"Источник и назначение совпадают в директиве MOVE: "
            f"{op.rel_path} -> {op.dst_path}"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return False

    is_same_file = False
    with suppress(OSError):
        is_same_file = os.path.samefile(src_target, dst_target)

    if src_posix.lower() == dst_posix.lower() and (os.name == "nt" or is_same_file):
        msg = (
            f"Переименование с изменением только регистра ({src_posix} -> {dst_posix}) "
            "не поддерживается за один шаг: выполните MOVE в 2 шага через временное имя"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return False

    if is_same_file:
        msg = (
            f"Источник и назначение указывают на один и тот же файл "
            f"в директиве MOVE: {src_posix} -> {dst_posix}"
        )
        print(f"❌ [{idx}] {msg}", file=sys.stderr)
        _record_error(ctx, idx, op.rel_path, msg, is_security=False)
        return False

    return True


def _find_case_collision_state(
    ctx: _ApplyCtx,
    dst_target: Path,
    dst_posix: str,
    *,
    exclude_posix: str | None = None,
) -> FileState | None:
    dst_lower = dst_posix.lower()
    deleted_match: FileState | None = None
    for other_posix, (other_target, other_state) in ctx.file_states.items():
        if exclude_posix is not None and other_posix == exclude_posix:
            continue
        if other_posix.lower() != dst_lower:
            continue
        is_match = os.name == "nt"
        if not is_match:
            with suppress(OSError):
                is_match = os.path.samefile(other_target, dst_target)
        if not is_match:
            continue
        if not other_state.deleted:
            return other_state
        if deleted_match is None:
            deleted_match = other_state
    return deleted_match


def _has_deleted_ancestor_in_states(
    ctx: _ApplyCtx,
    dst_target: Path,
    dst_posix: str,
) -> bool:
    dst_parts = PurePosixPath(dst_posix).parts
    for end in range(1, len(dst_parts)):
        anc_posix = "/".join(dst_parts[:end])
        anc_target = ctx.repo_root_resolved.joinpath(*dst_parts[:end])
        entry = ctx.file_states.get(anc_posix)
        st = entry[1] if entry is not None else None
        if st is None:
            st = _find_case_collision_state(ctx, anc_target, anc_posix)
        if st is not None and st.deleted:
            return True
    return False


def _reject_move_dst(
    ctx: _ApplyCtx, idx: int, dst_path: str | None, msg: str
) -> tuple[bool, FileState | None]:
    print(f"❌ [{idx}] {msg}", file=sys.stderr)
    _record_error(ctx, idx, dst_path, msg, is_security=True)
    return False, None


def _validate_move_dst_disk(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    dst_target: Path,
    dst_posix: str,
) -> tuple[bool, FileState | None]:
    try:
        lst = dst_target.lstat()
    except FileNotFoundError:
        return True, None
    except NotADirectoryError as exc:
        if _has_deleted_ancestor_in_states(ctx, dst_target, dst_posix):
            return True, None
        return _reject_move_dst(
            ctx, idx, op.dst_path, f"Не удалось прочитать метаданные {op.dst_path}: {exc}"
        )
    except OSError as exc:
        return _reject_move_dst(
            ctx, idx, op.dst_path, f"Не удалось прочитать метаданные {op.dst_path}: {exc}"
        )

    msg = (
        f"Целевой путь является директорией: {op.dst_path}"
        if stat.S_ISDIR(lst.st_mode)
        else f"Целевой файл уже существует: {op.dst_path}"
    )
    return _reject_move_dst(ctx, idx, op.dst_path, msg)


def _validate_move_dst(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    dst_target: Path,
    dst_posix: str,
) -> tuple[bool, FileState | None]:
    existing_entry = ctx.file_states.get(dst_posix)
    existing = existing_entry[1] if existing_entry is not None else None
    if existing is not None:
        if not existing.deleted:
            return _reject_move_dst(
                ctx, idx, op.dst_path, f"Целевой файл уже существует: {op.dst_path}"
            )
        active_collision = _find_case_collision_state(
            ctx, dst_target, dst_posix, exclude_posix=dst_posix
        )
        if active_collision is not None and not active_collision.deleted:
            return _reject_move_dst(
                ctx, idx, op.dst_path, f"Целевой файл уже существует: {op.dst_path}"
            )
        return True, existing

    collided = _find_case_collision_state(ctx, dst_target, dst_posix)
    if collided is not None:
        if not collided.deleted:
            return _reject_move_dst(
                ctx, idx, op.dst_path, f"Целевой файл уже существует: {op.dst_path}"
            )
        return True, None

    return _validate_move_dst_disk(ctx, idx, op, dst_target, dst_posix)


def _extract_move_payload(src_state: FileState) -> tuple[str, bytes]:
    if src_state.out_bytes is not None:
        return src_state.eol, src_state.out_bytes
    if src_state.orig is None and not src_state.written and src_state.orig_bytes is not None:
        return src_state.eol, src_state.orig_bytes
    out_text = (
        src_state.content.replace("\n", src_state.eol)
        if src_state.eol == "\r\n"
        else src_state.content
    )
    return src_state.eol, out_text.encode("utf-8")


def _load_move_source_state(
    ctx: _ApplyCtx,
    idx: int,
    op: PatchOp,
    src_target: Path,
    src_posix: str,
) -> tuple[FileState | None, bool]:
    src_entry = ctx.file_states.get(src_posix)
    src_state = src_entry[1] if src_entry is not None else None
    if src_state is None:
        src_state = _find_case_collision_state(ctx, src_target, src_posix)
    if src_state is not None:
        if src_state.deleted:
            msg = f"Файл удалён предыдущей операцией патча: {op.rel_path}"
            print(f"❌ [{idx}] {msg}", file=sys.stderr)
            _record_error(ctx, idx, op.rel_path, msg, is_security=False)
            return None, False
        return src_state, False

    orig_bytes = _read_delete_source_bytes(ctx, idx, op, src_target)
    if orig_bytes is None:
        return None, False
    return (
        FileState(
            content="",
            orig=None,
            eol="\r\n" if b"\r\n" in orig_bytes else "\n",
            existed=True,
            written=False,
            orig_bytes=orig_bytes,
        ),
        True,
    )


def _apply_move_op(ctx: _ApplyCtx, idx: int, op: PatchOp) -> bool:
    src_resolved = _resolve_file_op_path(ctx, idx, "MOVE", op.rel_path)
    if src_resolved is None:
        return False
    dst_resolved = _resolve_file_op_path(ctx, idx, "MOVE", op.dst_path)
    if dst_resolved is None:
        return False
    src_target, src_rel = src_resolved
    dst_target, dst_rel = dst_resolved
    src_posix = src_rel.as_posix()
    dst_posix = dst_rel.as_posix()

    if not _check_move_same_target(
        ctx, idx, op, src_target, src_posix, dst_target, dst_posix
    ):
        return False

    src_state, is_new_src = _load_move_source_state(
        ctx, idx, op, src_target, src_posix
    )
    if src_state is None:
        return False

    assert src_state is not None
    if not _check_expected_sha(
        ctx, idx, op, src_posix, orig=src_state.orig, orig_bytes=src_state.orig_bytes
    ):
        return False

    dst_ok, dst_state = _validate_move_dst(ctx, idx, op, dst_target, dst_posix)
    if not dst_ok:
        return False

    moved_eol, moved_bytes = _extract_move_payload(src_state)

    src_state.deleted = True
    src_state.content = ""
    src_state.out_bytes = None
    if is_new_src:
        ctx.file_states[src_posix] = (src_target, src_state)

    if dst_state is not None:
        dst_state.content = ""
        dst_state.eol = moved_eol
        dst_state.deleted = False
        dst_state.written = True
        dst_state.out_bytes = moved_bytes
    else:
        ctx.file_states[dst_posix] = (
            dst_target,
            FileState(
                content="",
                orig=None,
                eol=moved_eol,
                existed=False,
                written=True,
                orig_bytes=None,
                deleted=False,
                out_bytes=moved_bytes,
            ),
        )

    ctx.sha_checked.add(dst_posix)
    ctx.applied_ops.append(
        AppliedOp(
            idx=idx,
            kind="MOVE",
            target=dst_target,
            rel=f"{src_rel} -> {dst_rel}",
            line=1,
            tier="MOVE",
        )
    )
    return True


def _record_op_outcome(ctx: _ApplyCtx, ok: bool) -> None:
    if ok:
        ctx.applied += 1
    else:
        ctx.failed += 1


def _process_op(ctx: _ApplyCtx, idx: int, op: PatchOp) -> None:
    if op.op_type == "ERROR":
        reason = _print_op_parse_error(idx, op)
        _record_error(ctx, idx, op.rel_path, reason, is_security=False, hint=op.hint)
        ctx.failed += 1
        return

    if op.op_type == "MOVE":
        _record_op_outcome(ctx, _apply_move_op(ctx, idx, op))
        return

    if op.op_type == "DELETE":
        resolved = _resolve_file_op_path(ctx, idx, "DELETE", op.rel_path)
        if resolved is None:
            ctx.failed += 1
            return
        target, rel_norm = resolved
        _record_op_outcome(ctx, _apply_delete_op(ctx, idx, op, target, rel_norm))
        return

    resolved = _resolve_op_target(ctx, idx, op)
    if resolved is None:
        ctx.failed += 1
        return
    target, rel_norm = resolved
    ok = (
        _apply_write_op(ctx, idx, op, target, rel_norm)
        if op.op_type == "WRITE"
        else _apply_patch_op(ctx, idx, op, target, rel_norm)
    )
    _record_op_outcome(ctx, ok)


def _print_dry_run(ctx: _ApplyCtx) -> int:
    for h in ctx.applied_ops:
        if h.kind in ("DELETE", "MOVE"):
            print(f"🔎 [{h.idx}] Dry-run OK [{h.kind}]: {h.rel}")
            continue
        tier_tag = f" ({h.tier})" if h.tier not in ("T1", "WRITE", "MOVE") else ""
        print(f"🔎 [{h.idx}] Dry-run OK [{h.kind}]: {h.rel}:{h.line}{tier_tag}")
    print(f"Итого (dry-run): валидно {ctx.applied}, ошибок {ctx.failed}.")
    return 0 if ctx.failed == 0 else 1


def _pending_write_payload(st: FileState) -> bytes | None:
    if st.deleted:
        return b"" if st.existed else None
    if st.out_bytes is not None:
        if st.existed and st.orig_bytes is not None and st.out_bytes == st.orig_bytes:
            return None
        return st.out_bytes
    if st.orig is not None and st.content == st.orig:
        return None
    out_text = st.content.replace("\n", st.eol) if st.eol == "\r\n" else st.content
    return out_text.encode("utf-8")


def _collect_pending_writes(ctx: _ApplyCtx) -> list[tuple[Path, Path, FileState, bytes]]:
    pending: list[tuple[Path, Path, FileState, bytes]] = []
    for rel_posix, (target, st) in ctx.file_states.items():
        payload = _pending_write_payload(st)
        if payload is not None:
            pending.append((target, Path(rel_posix), st, payload))
    return pending


def _matches_write_collision(
    del_target: Path,
    del_posix: str,
    del_lower: str,
    write_target: Path,
    write_rel: Path,
) -> bool:
    write_posix = write_rel.as_posix()
    write_lower = write_posix.lower()
    if write_posix.startswith(del_posix + "/"):
        return True
    if os.name == "nt" and (
        del_lower == write_lower or write_lower.startswith(del_lower + "/")
    ):
        return True
    with suppress(OSError):
        if os.path.samefile(del_target, write_target):
            return True
    with suppress(OSError):
        for parent in write_target.parents:
            if len(parent.parts) < len(del_target.parts):
                break
            if os.path.samefile(del_target, parent):
                return True
    return False


def _collides_with_any_write(
    del_target: Path,
    del_rel: Path,
    written: list[tuple[Path, Path, bytes]],
) -> bool:
    del_posix = del_rel.as_posix()
    del_lower = del_posix.lower()
    return any(
        _matches_write_collision(del_target, del_posix, del_lower, write_target, write_rel)
        for write_target, write_rel, _ in written
    )


def _apply_pending_fs_ops(
    repo_root: Path,
    pending_writes: list[tuple[Path, Path, FileState, bytes]],
) -> None:
    deleted = [(t, rel) for t, rel, st, _ in pending_writes if st.deleted]
    written = [(t, rel, data) for t, rel, st, data in pending_writes if not st.deleted]
    deferred_deletes: list[Path] = []
    for del_target, del_rel in deleted:
        if _collides_with_any_write(del_target, del_rel, written):
            del_target.unlink()
        else:
            deferred_deletes.append(del_target)
    for target, _, out_bytes in written:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(out_bytes)
    for target in deferred_deletes:
        target.unlink()
    for target, _ in deleted:
        _cleanup_empty_parent_dirs(target, repo_root)


def _cleanup_empty_parent_dirs(target: Path, repo_root: Path) -> None:
    root_resolved = repo_root.resolve()
    parent = target.parent
    while parent != root_resolved:
        try:
            parent.relative_to(root_resolved)
        except ValueError:
            break
        if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)():
            break
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _print_applied_ops(applied_ops: list[AppliedOp]) -> None:
    is_jetbrains = os.environ.get("TERMINAL_EMULATOR") == "JetBrains-JediTerm"
    grouped: OrderedDict[Path, list[AppliedOp]] = OrderedDict()
    for h in applied_ops:
        grouped.setdefault(h.target, []).append(h)

    for target, items in grouped.items():
        print(f"📄 {items[0].rel}")
        for h in items:
            link = _format_link(target, h.line, is_jetbrains=is_jetbrains)
            if h.kind == "CREATE":
                print(f"   🆕 [{h.idx}] создан {link}")
            elif h.kind == "OVERWRITE":
                print(f"   🔄 [{h.idx}] перезаписан {link}")
            elif h.kind == "DELETE":
                print(f"   🗑️  [{h.idx}] удалён {h.rel}")
            elif h.kind == "MOVE":
                print(f"   ➡️  [{h.idx}] перенесён {h.rel}")
            else:
                note = f"  ({h.tier})" if h.tier != "T1" else ""
                print(f"   ✅ [{h.idx}] {link}{note}")


def _commit_patch_writes(
    ctx: _ApplyCtx,
    *,
    dry_run: bool,
    partial: bool,
    out_snapshot: list[Path] | None,
    snapshot_writer: SnapshotWriter | None,
) -> int:
    if ctx.failed > 0 and not partial:
        print(
            f"🛑 Атомарный откат: ошибок {ctx.failed}, ни один файл не изменён "
            "(для частичного применения: --partial).",
            file=sys.stderr,
        )
        return 1

    if ctx.applied == 0:
        print(f"Итого: применено 0, ошибок {ctx.failed}.", file=sys.stderr)
        return 1

    if dry_run:
        return _print_dry_run(ctx)

    pending_writes = _collect_pending_writes(ctx)
    if pending_writes and snapshot_writer is not None:
        try:
            snap_dir = snapshot_writer(ctx.repo_root_resolved, pending_writes)
            if out_snapshot is not None:
                out_snapshot.append(snap_dir)
        except OSError as exc:
            msg = f"Не удалось создать снапшот отката в .ai/undo/: {exc}"
            print(f"❌ {msg}", file=sys.stderr)
            _record_error(ctx, 0, "", msg, is_security=True)
            return 1

    try:
        _apply_pending_fs_ops(ctx.repo_root_resolved, pending_writes)
    except OSError as exc:
        msg = f"Ошибка записи файлов: {exc}"
        print(f"❌ {msg}", file=sys.stderr)
        _record_error(ctx, 0, "", msg, is_security=False)
        return 1

    _print_applied_ops(ctx.applied_ops)
    print(f"Итого: применено {ctx.applied}, ошибок {ctx.failed}.")
    _print_diff_entries(ctx.repo_root_resolved, ctx.file_states.values())
    return 0 if ctx.failed == 0 else 1


def _find_pending_task_write_state(ctx: _ApplyCtx) -> FileState | None:
    is_nt = os.name == "nt"
    task_rel_norm = TASK_FILE_REL.casefold() if is_nt else TASK_FILE_REL
    for op in ctx.applied_ops:
        if op.kind not in ("CREATE", "OVERWRITE"):
            continue
        rel_posix = PurePosixPath(op.rel.replace("\\", "/")).as_posix()
        rel_cmp = rel_posix.casefold() if is_nt else rel_posix
        if rel_cmp != task_rel_norm:
            continue
        entry = ctx.file_states.get(rel_posix)
        st = entry[1] if entry is not None else None
        if st is not None and (st.orig is None or st.content != st.orig):
            return st
    return None


def _prepare_completed_task_archive_payload(
    ctx: _ApplyCtx,
    *,
    dry_run: bool,
    partial: bool,
) -> bytes | None:
    if dry_run or ctx.applied == 0 or (ctx.failed > 0 and not partial):
        return None
    st = _find_pending_task_write_state(ctx)
    if st is None or st.orig_bytes is None:
        return None
    plan = load_task_plan(ctx.repo_root_resolved)
    if plan is None or not plan.is_completed:
        return None
    return st.orig_bytes


def _archive_completed_task_after_write(
    ctx: _ApplyCtx,
    payload: bytes | None,
) -> None:
    if payload is None:
        return
    archived = archive_plan(
        ctx.repo_root_resolved,
        payload=payload,
        unlink_source=False,
    )
    if archived is None:
        return
    try:
        archived_label = archived.resolve().relative_to(ctx.repo_root_resolved).as_posix()
    except ValueError:
        archived_label = str(archived)
    print(f"📦 Завершённый план архивирован в {archived_label}.")


def apply_patch_text(
    patch_text: str,
    repo_root: Path,
    *,
    dry_run: bool = False,
    partial: bool = False,
    force_write: bool = False,
    ignore_sha: bool = False,
    mode: str = "once",
    out_snapshot: list[Path] | None = None,
    snapshot_writer: SnapshotWriter | None = None,
    out_errors: list[PatchFailure] | None = None,
) -> int:
    text = normalize_newlines(patch_text)

    if is_outgoing_prompt(text):
        if mode == "once":
            print("ℹ️  В буфере сейчас промпт от ai-*, а не патч от AI.", file=sys.stderr)
        return 2

    if is_request_payload(text) and is_patch_payload(text):
        return _record_early_error(
            "Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE:/MOVE:/DELETE: — "
            "правки отклонены, чтобы не менять код на неполном контексте.",
            out_errors,
        )

    if not text.strip():
        return _record_early_error(
            "Блоки FILE/SEARCH/REPLACE, WRITE/CONTENT или директивы MOVE/DELETE не найдены.",
            out_errors,
        )

    ops = parse_patch_ops(text)
    if not ops:
        return _record_early_error(
            "Блоки FILE/SEARCH/REPLACE, WRITE/CONTENT или директивы MOVE/DELETE не найдены.",
            out_errors,
        )

    ctx = _ApplyCtx(
        repo_root_resolved=repo_root.resolve(),
        file_states={},
        sha_checked=set(),
        applied_ops=[],
        errors=[],
        force_write=force_write,
        ignore_sha=ignore_sha,
    )
    for i, op in enumerate(ops, 1):
        _process_op(ctx, i, op)

    archive_payload = _prepare_completed_task_archive_payload(
        ctx, dry_run=dry_run, partial=partial
    )
    errors_before_commit = len(ctx.errors)
    rc = _commit_patch_writes(
        ctx,
        dry_run=dry_run,
        partial=partial,
        out_snapshot=out_snapshot,
        snapshot_writer=snapshot_writer,
    )
    if len(ctx.errors) == errors_before_commit:
        _archive_completed_task_after_write(ctx, archive_payload)
    if out_errors is not None and ctx.errors:
        out_errors.extend(ctx.errors)
    return rc


def _print_new_file_diff(rel: Path, content: str) -> None:
    lines = content.splitlines()
    print(f"\033[1m+++ new/{rel} ({len(lines)} строк)\033[0m")
    for ln in lines[:40]:
        sys.stdout.write(f"\033[32m+{ln}\033[0m\n")
    if len(lines) > 40:
        print(f"\033[36m... ещё {len(lines) - 40} строк\033[0m")


def _print_unified_diff(rel: Path, orig: str, content: str) -> None:
    diff_lines = list(
        difflib.unified_diff(
            orig.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=f"before/{rel}",
            tofile=f"after/{rel}",
            n=2,
        )
    )
    for line in diff_lines:
        if line.startswith(("+++", "---")):
            sys.stdout.write(f"\033[1m{line}\033[0m")
        elif line.startswith("@@"):
            sys.stdout.write(f"\033[36m{line}\033[0m")
        elif line.startswith("+"):
            sys.stdout.write(f"\033[32m{line}\033[0m")
        elif line.startswith("-"):
            sys.stdout.write(f"\033[31m{line}\033[0m")
        else:
            sys.stdout.write(line)
    if diff_lines and not diff_lines[-1].endswith("\n"):
        sys.stdout.write("\n")


def _print_deleted_file_diff(rel: Path, st: FileState) -> None:
    orig_text = st.orig
    if orig_text is None and st.orig_bytes is not None:
        try:
            orig_text = st.orig_bytes.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            print(f"\033[1m--- deleted/{rel} (бинарный файл, {len(st.orig_bytes)} байт)\033[0m")
            return
    if orig_text is None:
        print(f"\033[1m--- deleted/{rel}\033[0m")
        return
    lines = orig_text.splitlines()
    print(f"\033[1m--- deleted/{rel} ({len(lines)} строк)\033[0m")
    for ln in lines[:40]:
        sys.stdout.write(f"\033[31m-{ln}\033[0m\n")
    if len(lines) > 40:
        print(f"\033[36m... ещё {len(lines) - 40} строк\033[0m")


def _resolve_display_content(rel: Path, st: FileState) -> str | None:
    if st.out_bytes is None:
        return st.content
    try:
        return st.out_bytes.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        print(f"\033[1m+++ new/{rel} (бинарный файл, {len(st.out_bytes)} байт)\033[0m")
        return None


def _print_modified_state_diff(rel: Path, st: FileState, content: str | None) -> None:
    orig_text = st.orig
    if orig_text is None and st.orig_bytes is not None:
        try:
            orig_text = st.orig_bytes.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            print(f"\033[1m--- before/{rel} (бинарный файл, {len(st.orig_bytes)} байт)\033[0m")
            if content is not None:
                _print_new_file_diff(rel, content)
            return
    if content is not None and orig_text is not None and content != orig_text:
        _print_unified_diff(rel, orig_text, content)


def _print_state_diff(rel: Path, st: FileState) -> None:
    if st.deleted:
        if st.existed:
            _print_deleted_file_diff(rel, st)
        return
    content = _resolve_display_content(rel, st)
    if not st.existed:
        if content is not None:
            _print_new_file_diff(rel, content)
        return
    _print_modified_state_diff(rel, st, content)


def _print_diff_entries(
    repo_root: Path, entries: Iterable[tuple[Path, FileState]]
) -> None:
    print("\n--- Конкретные правки AI ---")
    for target, st in entries:
        _print_state_diff(target.relative_to(repo_root), st)


def _print_diff_summary(repo_root: Path, file_states: dict[Path, FileState]) -> None:
    _print_diff_entries(repo_root, file_states.items())
