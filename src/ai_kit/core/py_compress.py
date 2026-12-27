from __future__ import annotations

from pathlib import Path

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.git_repo import safe_resolve_repo_path
from ai_kit.core.kotlin_compress import (
    _FILE_HEADER_RE,
    _OPEN_FENCE_RE,
    _collect_fenced_block,
)
from ai_kit.core.signatures import _read_text_normalized, format_python_skeleton


def _process_python_section(
    body_lines: list[str],
    rel_path: str,
    resolved_root: Path,
    ignore_pattern: str,
) -> tuple[list[str], int, int]:
    """Replace a single .py section body with its AST skeleton from disk.

    Returns (result_lines, py_total_delta, py_compressed_delta).
    """
    resolved = safe_resolve_repo_path(resolved_root, rel_path, reject_symlinks=True)
    if resolved is None:
        return body_lines, 0, 0
    target, posix_rel = resolved
    if is_ignored_repo_path(posix_rel.as_posix(), ignore_pattern):
        return body_lines, 0, 0
    if not target.is_file():
        return body_lines, 0, 0
    raw = _read_text_normalized(target)
    if raw is None:
        return body_lines, 0, 0
    skeleton = format_python_skeleton(raw, max_lines=None)
    if not skeleton:
        return body_lines, 0, 0
    body = "\n".join(body_lines)
    if skeleton != body.strip("\n"):
        return skeleton.split("\n"), 1, 1
    return body_lines, 1, 0


def _handle_fenced_section(
    lines: list[str],
    open_idx: int,
    fence: str,
    pending_path: str | None,
    resolved_root: Path,
    ignore_pattern: str,
    out: list[str],
) -> tuple[int, int, int, int]:
    """Append one fenced block to out. Returns (next_idx, dt_py, dc_py, dt_other)."""
    body_lines, close_idx = _collect_fenced_block(lines, open_idx + 1, fence[0], len(fence))
    out.append(lines[open_idx])
    if close_idx is None:
        out.extend(body_lines)
        return len(lines), 0, 0, 0
    dt = dc = other = 0
    if pending_path is not None:
        if pending_path.lower().endswith(".py"):
            body_lines, dt, dc = _process_python_section(
                body_lines, pending_path, resolved_root, ignore_pattern
            )
        else:
            other = 1
    out.extend(body_lines)
    out.append(lines[close_idx])
    return close_idx + 1, dt, dc, other


def compress_python_markdown_sections(
    packed: str,
    repo_root: Path,
    ignore_pattern: str = "",
) -> tuple[str, int, int, int]:
    """Compress .py fenced markdown sections using AST skeleton from repo_root.

    Safely reads each original .py file from disk (rejecting symlinks, paths outside
    repo_root, and ignored paths) and replaces the fenced body, removing repomix
    ``⋮----`` fragments.

    Returns (updated_packed, py_total, py_compressed, other_total).
    Empty or comment-only Python files are skipped and not counted.
    """
    if not packed:
        return "", 0, 0, 0

    lines = packed.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    py_total = py_compressed = other_total = 0
    pending_path: str | None = None
    resolved_root = repo_root.resolve()
    i = 0

    while i < len(lines):
        line = lines[i]
        fence_m = _OPEN_FENCE_RE.match(line)
        if fence_m is not None:
            i, dt, dc, do = _handle_fenced_section(
                lines,
                i,
                fence_m.group(1),
                pending_path,
                resolved_root,
                ignore_pattern,
                out,
            )
            py_total += dt
            py_compressed += dc
            other_total += do
            pending_path = None
            continue
        header_m = _FILE_HEADER_RE.match(line)
        if header_m is not None:
            pending_path = header_m.group(1)
        elif line.strip():
            pending_path = None
        out.append(line)
        i += 1

    return "\n".join(out), py_total, py_compressed, other_total
