from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ai_kit.core.cli_io import estimate_tokens
from ai_kit.core.contracts import (
    PATCH_REJECT_MARKER,
    REQUEST_RESPONSE_MARKER,
    normalize_newlines,
)

DEFAULT_KEEP_RECENT_TURNS = 3
DEFAULT_GC_TRIGGER_ADD_TOKENS = 4000
DEFAULT_GC_TRIGGER_MULTIPLIER = 1.5
DEFAULT_GC_MIN_SAVED_TOKENS = 1000
_MAX_REASON_CHARS = 80
_MAX_REJECT_FILES = 3

_FENCE_OPEN_RE = re.compile(r"^(`{3,})(.*)$")
_GLOB_HEADER_RE = re.compile(r"^## GLOB:[ \t]+(.+?)(?:[ \t]+\(\d+[ \t]+found\))?[ \t]*$")
_GREP_HEADER_RE = re.compile(r"^## GREP:[ \t]+(.+?)(?:[ \t]+\(\d+[ \t]+match(?:es)?[^)]*\))?[ \t]*$")
_FILE_HEADER_RE = re.compile(
    r"^## File:[ \t]+(.+?)(?:[ \t]+\[sha:[0-9a-fA-F]+\]|[ \t]+—[ \t]+UNCHANGED\b|[ \t]*$)"
)
_FILE_SELECTOR_RE = re.compile(r"(?:::[^\s]+|:\d+(?:-\d+)?)$")
_UNCHANGED_TAG_RE = re.compile(r"[ \t]+—[ \t]+UNCHANGED\b")
_FILE_OUT_OF_RANGE_RE = re.compile(r"\[sha:[0-9a-fA-F]+\][ \t]+\(line \d+ out of range\b")

_VERIFY_FAIL_HEADER_RE = re.compile(
    r"^После применения патча проверка `([^`]+)` упала \(exit (-?\d+)\)\."
)
_VERIFY_SIGNAL_RE = re.compile(
    r"(?:FAILED |ERROR |^E[ \t]+|AssertionError|TypeError|ValueError|"
    r"SyntaxError|ImportError|ModuleNotFoundError|AttributeError|KeyError|"
    r"NameError|RuntimeError|FAIL:|error:|^\S+:\d+:\d+:)"
)

_REJECT_SHA_PATH_RE = re.compile(r"^-[ \t]+`([^`]+)`[ \t]+`\[sha:[^\]]+\]`", re.MULTILINE)
_REJECT_REASON_IDX_RE = re.compile(r"^\[\d+\][ \t]+")
_REJECT_REASON_FILE_RE = re.compile(r"^([A-Za-z0-9_./\\-]+\.[A-Za-z0-9_+-]+):[ \t]+(.+)$")

_GC_READ_MARKER_RE = re.compile(
    r"^\[GC: turn \d+ READ (.+?) superseded by turn \d+\]$",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class ContextGcConfig:
    keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS
    trigger_tokens: int | None = None
    min_saved_tokens: int = DEFAULT_GC_MIN_SAVED_TOKENS
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class TrackedMessage:
    role: str
    content: str
    turn: int = 0
    kind: str = ""


@dataclass(frozen=True, slots=True)
class GcStats:
    triggered: bool = False
    before_tokens: int = 0
    after_tokens: int = 0
    saved_tokens: int = 0
    masked_sections: int = 0
    masked_messages: int = 0
    omitted_glob: int = 0
    omitted_grep: int = 0
    superseded_reads: int = 0
    superseded_rejects: int = 0
    superseded_verify: int = 0


@dataclass(frozen=True, slots=True)
class _RequestSection:
    kind: str
    text: str
    path: str = ""
    pattern: str = ""
    unchanged: bool = False


def _normalize_posix_path(raw: str) -> str:
    path = raw.strip().strip("`").replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _clip_single_line(text: str, *, limit: int = _MAX_REASON_CHARS) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _update_fence_state(line: str, active_fence_len: int) -> int:
    if active_fence_len == 0:
        match = _FENCE_OPEN_RE.match(line)
        return len(match.group(1)) if match else 0
    stripped = line.rstrip(" \t")
    if len(stripped) >= active_fence_len and set(stripped) == {"`"}:
        return 0
    return active_fence_len


def _parse_file_header(line: str) -> tuple[str, bool] | None:
    if not line.startswith("## File:") or _FILE_OUT_OF_RANGE_RE.search(line):
        return None
    unchanged = bool(_UNCHANGED_TAG_RE.search(line))
    match = _FILE_HEADER_RE.match(line)
    if match is None:
        return None
    raw_path = match.group(1).strip()
    if unchanged:
        raw_path = _FILE_SELECTOR_RE.sub("", raw_path).strip()
    path = _normalize_posix_path(raw_path)
    if not path:
        return None
    return path, unchanged


def _is_section_boundary(line: str) -> bool:
    return line.startswith(("## ", "### Manifest", "> For edits,", "<!-- EOF -->"))


def _classify_request_line(line: str) -> tuple[str, str, str, bool]:
    glob_match = _GLOB_HEADER_RE.match(line)
    if glob_match is not None:
        return "glob", "", _clip_single_line(glob_match.group(1), limit=120), False
    grep_match = _GREP_HEADER_RE.match(line)
    if grep_match is not None:
        return "grep", "", _clip_single_line(grep_match.group(1), limit=120), False
    file_info = _parse_file_header(line)
    if file_info is not None:
        path, unchanged = file_info
        return "file", path, "", unchanged
    return "other", "", "", False


def _parse_request_sections(normalized: str) -> list[_RequestSection]:
    lines = normalized.split("\n")
    sections: list[_RequestSection] = []
    cur_kind = "preamble"
    cur_path = ""
    cur_pattern = ""
    cur_unchanged = False
    cur_lines: list[str] = []
    fence_len = 0

    def flush() -> None:
        text = "\n".join(cur_lines).strip("\n")
        if text:
            sections.append(
                _RequestSection(
                    kind=cur_kind,
                    text=text,
                    path=cur_path,
                    pattern=cur_pattern,
                    unchanged=cur_unchanged,
                )
            )

    for line in lines:
        if fence_len == 0 and _is_section_boundary(line):
            flush()
            cur_kind, cur_path, cur_pattern, cur_unchanged = _classify_request_line(line)
            cur_lines = [line]
        else:
            cur_lines.append(line)
        fence_len = _update_fence_state(line, fence_len)

    flush()
    return sections


def _extract_fenced_lines(normalized: str) -> list[str]:
    fence_len = 0
    collected: list[str] = []
    in_first_block = False
    for line in normalized.split("\n"):
        if fence_len == 0:
            next_len = _update_fence_state(line, 0)
            if next_len > 0:
                fence_len = next_len
                in_first_block = True
            continue
        next_len = _update_fence_state(line, fence_len)
        if next_len == 0:
            break
        if in_first_block:
            collected.append(line)
    return collected


def _first_non_empty_line(text: str) -> str:
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _is_request_message(msg: TrackedMessage, normalized: str) -> bool:
    if msg.kind == "request":
        return True
    first = _first_non_empty_line(normalized)
    return first.startswith(REQUEST_RESPONSE_MARKER)


def _classify_error_kind(msg: TrackedMessage, normalized: str) -> str | None:
    if not normalized.strip():
        return None
    first = _first_non_empty_line(normalized)
    if first.startswith("[GC:"):
        return None
    if msg.kind == "patch_reject" or first.startswith(PATCH_REJECT_MARKER):
        return "patch_reject"
    if msg.kind == "verify_fail" or _VERIFY_FAIL_HEADER_RE.match(first):
        return "verify_fail"
    return None


def _extract_reject_files(normalized: str) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    for match in _REJECT_SHA_PATH_RE.finditer(normalized):
        norm_path = _normalize_posix_path(match.group(1))
        if norm_path and norm_path not in seen:
            seen.add(norm_path)
            files.append(norm_path)
    return files


def _format_files_label(files: list[str]) -> str:
    if not files:
        return "patch"
    if len(files) <= _MAX_REJECT_FILES:
        return ", ".join(files)
    shown = ", ".join(files[:_MAX_REJECT_FILES])
    return f"{shown}, +{len(files) - _MAX_REJECT_FILES}"


def _format_patch_reject_marker(turn: int, normalized: str) -> str:
    files = _extract_reject_files(normalized)
    fenced = _extract_fenced_lines(normalized)
    raw_reason = _first_non_empty_line("\n".join(fenced))
    if raw_reason:
        raw_reason = _REJECT_REASON_IDX_RE.sub("", raw_reason).strip()
        file_reason = _REJECT_REASON_FILE_RE.match(raw_reason)
        if file_reason is not None:
            candidate_path = _normalize_posix_path(file_reason.group(1))
            if not files and candidate_path:
                files.append(candidate_path)
            raw_reason = file_reason.group(2).strip()
    else:
        raw_reason = "rejected"

    files_label = _format_files_label(files)
    short_reason = _clip_single_line(raw_reason) or "rejected"
    return f"[GC: turn {turn} PATCH Rejected ({files_label}: {short_reason}) superseded]"


def _format_verify_fail_marker(turn: int, normalized: str) -> str:
    first = _first_non_empty_line(normalized)
    match = _VERIFY_FAIL_HEADER_RE.match(first)
    cmd = _clip_single_line(match.group(1), limit=60) if match else "verify"
    rc = match.group(2) if match else "?"

    fenced = _extract_fenced_lines(normalized)
    sig = ""
    for line in fenced:
        stripped = line.strip()
        if stripped and _VERIFY_SIGNAL_RE.search(stripped):
            sig = stripped
            break
    if not sig:
        sig = _first_non_empty_line("\n".join(fenced))
    short_sig = _clip_single_line(sig) or "error"
    return f"[GC: turn {turn} verify FAIL ({cmd}, exit {rc}: {short_sig}) superseded]"


def _resolve_trigger_tokens(initial_tokens: int, config: ContextGcConfig) -> int:
    if config.trigger_tokens is not None:
        return max(0, config.trigger_tokens)
    return max(
        initial_tokens + DEFAULT_GC_TRIGGER_ADD_TOKENS,
        int(initial_tokens * DEFAULT_GC_TRIGGER_MULTIPLIER),
    )


def _total_tokens(messages: Sequence[TrackedMessage]) -> int:
    return sum(estimate_tokens(normalize_newlines(msg.content)) for msg in messages)


def _collect_last_read_turns(
    parsed_requests: dict[int, list[_RequestSection]],
    messages: Sequence[TrackedMessage],
) -> dict[str, tuple[int, int]]:
    """Return path -> (last_msg_idx, last_turn) for non-UNCHANGED `## File:` sections."""
    last_reads: dict[str, tuple[int, int]] = {}
    for idx, sections in parsed_requests.items():
        turn = messages[idx].turn
        for section in sections:
            if section.kind == "file" and section.path and not section.unchanged:
                last_reads[section.path] = (idx, turn)
    return last_reads


def _mask_request_message(
    msg_idx: int,
    msg: TrackedMessage,
    sections: list[_RequestSection],
    last_reads: dict[str, tuple[int, int]],
) -> tuple[str | None, int, int, int]:
    """Return (new_content_or_none, omitted_glob, omitted_grep, superseded_reads)."""
    new_sections: list[str] = []
    omitted_glob = 0
    omitted_grep = 0
    superseded_reads = 0
    changed = False

    for section in sections:
        if section.kind == "glob":
            new_sections.append(f"[GC: turn {msg.turn} GLOB {section.pattern} omitted]")
            omitted_glob += 1
            changed = True
            continue
        if section.kind == "grep":
            new_sections.append(f"[GC: turn {msg.turn} GREP {section.pattern} omitted]")
            omitted_grep += 1
            changed = True
            continue
        if section.kind == "file" and section.path and not section.unchanged:
            last_info = last_reads.get(section.path)
            if last_info is not None and last_info[0] > msg_idx:
                new_sections.append(
                    f"[GC: turn {msg.turn} READ {section.path} superseded by turn {last_info[1]}]"
                )
                superseded_reads += 1
                changed = True
                continue
        new_sections.append(section.text)

    if not changed:
        return None, 0, 0, 0
    return "\n\n".join(new_sections), omitted_glob, omitted_grep, superseded_reads


def _index_user_observations(
    messages: Sequence[TrackedMessage],
) -> tuple[dict[int, str], dict[int, list[_RequestSection]], dict[int, str], int | None]:
    normalized_by_idx: dict[int, str] = {}
    parsed_requests: dict[int, list[_RequestSection]] = {}
    error_kinds: dict[int, str] = {}
    last_error_idx: int | None = None

    for idx in range(1, len(messages)):
        msg = messages[idx]
        if msg.role != "user":
            continue
        norm = normalize_newlines(msg.content)
        if not norm.strip():
            continue
        normalized_by_idx[idx] = norm
        if _is_request_message(msg, norm):
            parsed_requests[idx] = _parse_request_sections(norm)
            continue
        err_kind = _classify_error_kind(msg, norm)
        if err_kind is not None:
            error_kinds[idx] = err_kind
            last_error_idx = idx
    return normalized_by_idx, parsed_requests, error_kinds, last_error_idx


def _mask_single_error_msg(
    msg: TrackedMessage,
    err_kind: str,
    normalized: str,
) -> tuple[TrackedMessage, int, int]:
    if err_kind == "patch_reject":
        marker = _format_patch_reject_marker(msg.turn, normalized)
        return TrackedMessage(role=msg.role, content=marker, turn=msg.turn, kind=msg.kind), 1, 0
    marker = _format_verify_fail_marker(msg.turn, normalized)
    return TrackedMessage(role=msg.role, content=marker, turn=msg.turn, kind=msg.kind), 0, 1


def _mask_stale_messages(
    original: list[TrackedMessage],
    *,
    cutoff_turn: int,
    normalized_by_idx: dict[int, str],
    parsed_requests: dict[int, list[_RequestSection]],
    error_kinds: dict[int, str],
    last_error_idx: int | None,
    last_reads: dict[str, tuple[int, int]],
) -> tuple[list[TrackedMessage], tuple[int, int, int, int, int, int]]:
    candidate = list(original)
    masked_messages = omitted_glob = omitted_grep = 0
    superseded_reads = superseded_rejects = superseded_verify = 0

    for idx in range(1, len(original)):
        msg = original[idx]
        if msg.role != "user" or msg.turn > cutoff_turn:
            continue
        if idx in parsed_requests:
            new_content, g_cnt, gr_cnt, r_cnt = _mask_request_message(
                idx, msg, parsed_requests[idx], last_reads
            )
            if new_content is not None:
                candidate[idx] = TrackedMessage(
                    role=msg.role, content=new_content, turn=msg.turn, kind=msg.kind
                )
                masked_messages += 1
                omitted_glob += g_cnt
                omitted_grep += gr_cnt
                superseded_reads += r_cnt
            continue
        err_kind = error_kinds.get(idx)
        if err_kind is not None and idx != last_error_idx:
            masked_msg, rej_inc, ver_inc = _mask_single_error_msg(
                msg, err_kind, normalized_by_idx[idx]
            )
            candidate[idx] = masked_msg
            masked_messages += 1
            superseded_rejects += rej_inc
            superseded_verify += ver_inc

    counts = (
        masked_messages,
        omitted_glob,
        omitted_grep,
        superseded_reads,
        superseded_rejects,
        superseded_verify,
    )
    return candidate, counts


def apply_context_gc(
    messages: Sequence[TrackedMessage],
    config: ContextGcConfig | None = None,
    *,
    current_turn: int | None = None,
) -> tuple[list[TrackedMessage], GcStats]:
    """Deterministically mask stale user observations when batch GC thresholds are met."""
    cfg = config if config is not None else ContextGcConfig()
    original = list(messages)
    if not original:
        return original, GcStats()

    before_tokens = _total_tokens(original)
    if not cfg.enabled or len(original) <= 1:
        return original, GcStats(before_tokens=before_tokens, after_tokens=before_tokens)

    initial_tokens = estimate_tokens(normalize_newlines(original[0].content))
    if before_tokens < _resolve_trigger_tokens(initial_tokens, cfg):
        return original, GcStats(before_tokens=before_tokens, after_tokens=before_tokens)

    max_turn = max((msg.turn for msg in original[1:]), default=0)
    eff_turn = current_turn if current_turn is not None else max_turn
    cutoff_turn = eff_turn - max(0, cfg.keep_recent_turns)

    normalized_by_idx, parsed_requests, error_kinds, last_error_idx = _index_user_observations(
        original
    )
    last_reads = _collect_last_read_turns(parsed_requests, original)
    candidate, counts = _mask_stale_messages(
        original,
        cutoff_turn=cutoff_turn,
        normalized_by_idx=normalized_by_idx,
        parsed_requests=parsed_requests,
        error_kinds=error_kinds,
        last_error_idx=last_error_idx,
        last_reads=last_reads,
    )
    (
        masked_messages,
        omitted_glob,
        omitted_grep,
        superseded_reads,
        superseded_rejects,
        superseded_verify,
    ) = counts

    masked_sections = (
        omitted_glob + omitted_grep + superseded_reads + superseded_rejects + superseded_verify
    )
    if masked_sections == 0:
        return original, GcStats(before_tokens=before_tokens, after_tokens=before_tokens)

    after_tokens = _total_tokens(candidate)
    saved_tokens = before_tokens - after_tokens
    if saved_tokens < max(0, cfg.min_saved_tokens):
        return original, GcStats(before_tokens=before_tokens, after_tokens=before_tokens)

    return candidate, GcStats(
        triggered=True,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        saved_tokens=saved_tokens,
        masked_sections=masked_sections,
        masked_messages=masked_messages,
        omitted_glob=omitted_glob,
        omitted_grep=omitted_grep,
        superseded_reads=superseded_reads,
        superseded_rejects=superseded_rejects,
        superseded_verify=superseded_verify,
    )


def extract_read_paths(text: str) -> set[str]:
    """Extract normalized POSIX paths from `## File:` headers outside code fences."""
    if not text:
        return set()
    paths: set[str] = set()
    fence_len = 0
    for line in normalize_newlines(text).split("\n"):
        if fence_len == 0:
            file_info = _parse_file_header(line)
            if file_info is not None:
                paths.add(file_info[0])
        fence_len = _update_fence_state(line, fence_len)
    return paths


def count_gc_refetches(messages: Sequence[TrackedMessage], new_response: str) -> int:
    """Count how many GC-masked READ paths appear again in `new_response`."""
    if not messages or not new_response:
        return 0
    new_paths = extract_read_paths(new_response)
    if not new_paths:
        return 0

    masked_paths: set[str] = set()
    for msg in messages[1:]:
        if msg.role != "user" or not msg.content:
            continue
        norm = normalize_newlines(msg.content)
        for match in _GC_READ_MARKER_RE.finditer(norm):
            masked_paths.add(_normalize_posix_path(match.group(1)))

    return len(masked_paths & new_paths)


def build_rebuild_messages(
    fresh_context: str,
    history: Sequence[TrackedMessage],
    *,
    keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
) -> list[TrackedMessage]:
    """Rebuild message list from fresh context while keeping recent alternating turns."""
    norm_fresh = normalize_newlines(fresh_context)
    if not norm_fresh.strip():
        return list(history)

    rebuilt = [TrackedMessage(role="user", content=norm_fresh, turn=0, kind="initial")]
    if len(history) <= 1 or keep_recent_turns <= 0:
        return rebuilt

    max_turn = max((msg.turn for msg in history[1:]), default=0)
    cutoff_turn = max_turn - keep_recent_turns
    tail = [msg for msg in history[1:] if msg.turn > cutoff_turn]

    while tail and tail[0].role != "assistant":
        tail.pop(0)

    rebuilt.extend(tail)
    return rebuilt
