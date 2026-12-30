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

PATCH_BLOCK_INSTRUCTIONS = (
    "FILE: path/from/repo/root [sha:xxxxxxxx]\n"
    "<<<<<<< SEARCH\n"
    "exact unique snippet\n"
    "=======\n"
    "new code\n"
    ">>>>>>> REPLACE"
)

WRITE_BLOCK_INSTRUCTIONS = (
    "WRITE: path/from/repo/root\n"
    "<<<<<<< CONTENT\n"
    "full contents of the new file\n"
    ">>>>>>> END"
)

FILE_OPS_INSTRUCTIONS = (
    "MOVE: old/path -> new/path [sha:xxxxxxxx]\n"
    "DELETE: path/from/repo/root [sha:xxxxxxxx]"
)


PROTOCOL_REQUEST_INSTRUCTIONS = (
    "If context is missing, do not guess:\n"
    "- Clarify explicit scope contradictions in Russian before issuing `REQUEST`.\n"
    "- Batch independent calls in one `REQUEST` block; inspect via `SIG`/`GREP` first, then\n"
    "  targeted `READ` ranges, and do not re-read unchanged files.\n"
    "\n"
    "<<<<<<< REQUEST\n"
    "GLOB: pattern_or_dir\n"
    "GREP: regex [| path]\n"
    "SIG: path/to/file\n"
    "READ: path/to/file[:start-end|:line|::Symbol]\n"
    "TEST: all|ruff|path\n"
    ">>>>>>> END"
)

SEARCH_START_MARKER = "<<<<<<< SEARCH"
BLOCK_SEP_MARKER = "======="
SEARCH_END_MARKER = ">>>>>>> REPLACE"
CONTENT_START_MARKER = "<<<<<<< CONTENT"
CONTENT_END_MARKER = ">>>>>>> END"
REQUEST_START_MARKER = "<<<<<<< REQUEST"
REQUEST_END_MARKER = CONTENT_END_MARKER

_SHA_SUFFIX_PATTERN = r"(?:[ \t]+\[sha:(?P<sha>[0-9a-fA-F]{7,64})\])?"
MOVE_DIRECTIVE_RE = re.compile(
    r"^MOVE:[ \t]*(?P<src>`[^`\r\n]+`|[^\r\n]+?)[ \t]+->[ \t]+"
    r"(?P<dst>`[^`\r\n]+`|[^\r\n]+?)"
    rf"{_SHA_SUFFIX_PATTERN}[ \t]*$"
)
DELETE_DIRECTIVE_RE = re.compile(
    r"^DELETE:[ \t]*(?P<path>`[^`\r\n]+`|[^\r\n]+?)"
    rf"{_SHA_SUFFIX_PATTERN}[ \t]*$"
)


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
        stripped = line.rstrip(" \t")
        state, completed = _advance_block_state(state, stripped)
        if prev_state == "IDLE" and state == "IDLE":
            outside.append(line)
            if MOVE_DIRECTIVE_RE.match(stripped) or DELETE_DIRECTIVE_RE.match(stripped):
                has_patch = True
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
