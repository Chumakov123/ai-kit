from __future__ import annotations

import re
from dataclasses import dataclass

# Маркеры исходящих промптов: по ним ai-apply --watch игнорирует собственный вывод скриптов ai-*
PROMPT_OUTPUT_MARKER = "Output rules:"
REQUEST_RESPONSE_MARKER = "### REQUEST Context (ai-kit)"
PATCH_REJECT_MARKER = "### PATCH Rejected (ai-kit)"
WATCH_IGNORE_MARKERS = (
    PROMPT_OUTPUT_MARKER,
    REQUEST_RESPONSE_MARKER,
    PATCH_REJECT_MARKER,
    "### Diff\n```",
    "This file is a merged representation",
    "# Files\n\n## File: ",
    "Write a concise commit message",
)

PATCH_BLOCK_INSTRUCTIONS = """\
FILE: path/from/repo/root [sha:xxxxxxxx]
<<<<<<< SEARCH
exact unique snippet of existing code
=======
new code
>>>>>>> REPLACE"""

WRITE_BLOCK_INSTRUCTIONS = """\
WRITE: path/from/repo/root
<<<<<<< CONTENT
full contents of the new file
>>>>>>> END"""


PROTOCOL_REQUEST_INSTRUCTIONS = """\
If context is missing, do not guess:
- Check for explicit scope contradictions first; clarify them with the user in Russian before
  issuing `REQUEST`.
- Batch independent `GLOB`/`GREP`/`SIG`/`READ`/`TEST` calls in one `REQUEST` block inside
  ```text (or ````text if the block contains ```).
- Inspect structure and symbols via `SIG`/`GREP` first, then fetch targeted `READ` ranges.
- Do not re-read files with an unchanged `[sha:]` (including newly written files).

Tool selection:
| Tool | Purpose | Syntax |
| --- | --- | --- |
| `GLOB` | List paths and line counts | `GLOB: pattern_or_dir` |
| `GREP` | Search regex/text, optional dir/file scope | `GREP: regex` (or scoped) |
| `SIG` | Inspect AST signatures and `[sha:]` | `SIG: path` |
| `READ` | Read file, range, `:line`, or `.py` `::Symbol` | `READ: path[:start-end]` |
| `TEST` | Run tests or `ruff` (`--allow-test`) | `TEST: target` (`all`, `ruff`, path) |

<<<<<<< REQUEST
GLOB: pattern_or_dir
GREP: regex [| path]
SIG: path/to/file
READ: path/to/file[:start-end|:line|::Symbol]
TEST: path_or_target
>>>>>>> END"""

SEARCH_START_MARKER = "<<<<<<< SEARCH"
BLOCK_SEP_MARKER = "======="
SEARCH_END_MARKER = ">>>>>>> REPLACE"
CONTENT_START_MARKER = "<<<<<<< CONTENT"
CONTENT_END_MARKER = ">>>>>>> END"
REQUEST_START_MARKER = "<<<<<<< REQUEST"
REQUEST_END_MARKER = CONTENT_END_MARKER


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def fence_for_text(text: str, *, min_len: int = 3) -> str:
    """Return a markdown backtick fence strictly longer than any backtick run in text."""
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    return "`" * max(min_len, max_ticks + 1)


_IDLE_STARTS: dict[str, str] = {
    SEARCH_START_MARKER: "IN_SEARCH",
    CONTENT_START_MARKER: "IN_CONTENT",
    REQUEST_START_MARKER: "IN_REQUEST",
}
_BLOCK_ENDS: dict[str, tuple[str, str]] = {
    "IN_REPLACE": (SEARCH_END_MARKER, "patch"),
    "IN_CONTENT": (CONTENT_END_MARKER, "patch"),
    "IN_REQUEST": (REQUEST_END_MARKER, "request"),
}


@dataclass(frozen=True, slots=True)
class _BlockScan:
    outside_text: str
    has_patch: bool
    has_request: bool


def _advance_block_state(state: str, stripped: str) -> tuple[str, str | None]:
    if state == "IDLE":
        return _IDLE_STARTS.get(stripped, "IDLE"), None
    if state == "IN_SEARCH":
        if stripped == BLOCK_SEP_MARKER:
            return "IN_REPLACE", None
        if stripped == SEARCH_END_MARKER:
            return "IDLE", None
        return "IN_SEARCH", None
    end_rule = _BLOCK_ENDS.get(state)
    if end_rule is not None and stripped == end_rule[0]:
        return "IDLE", end_rule[1]
    return state, None


def _scan_blocks(normalized: str) -> _BlockScan:
    outside: list[str] = []
    state = "IDLE"
    has_patch = False
    has_request = False
    for line in normalized.split("\n"):
        prev_state = state
        state, completed = _advance_block_state(state, line.rstrip(" \t"))
        if prev_state == "IDLE" and state == "IDLE":
            outside.append(line)
        elif completed == "patch":
            has_patch = True
        elif completed == "request":
            has_request = True
    return _BlockScan(
        outside_text="\n".join(outside),
        has_patch=has_patch,
        has_request=has_request,
    )


def _text_outside_blocks(normalized: str) -> str:
    return _scan_blocks(normalized).outside_text


def _is_outgoing_prompt_outside(outside: str) -> bool:
    prompt_line_re = rf"(?:^|\n){re.escape(PROMPT_OUTPUT_MARKER)}[ \t]*(?:\n|$)"
    if re.search(prompt_line_re, outside):
        return True
    if re.search(r"(?:^|\n)### Diff\n`{3,}diff(?:\n|$)", outside):
        return True
    return any(marker in outside for marker in WATCH_IGNORE_MARKERS[1:])


def is_outgoing_prompt(text: str) -> bool:
    return _is_outgoing_prompt_outside(_text_outside_blocks(normalize_newlines(text)))


def is_patch_payload(text: str) -> bool:
    scan = _scan_blocks(normalize_newlines(text))
    return not _is_outgoing_prompt_outside(scan.outside_text) and scan.has_patch


def is_request_payload(text: str) -> bool:
    scan = _scan_blocks(normalize_newlines(text))
    return not _is_outgoing_prompt_outside(scan.outside_text) and scan.has_request