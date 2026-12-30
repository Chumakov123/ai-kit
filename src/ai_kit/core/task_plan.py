from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path, PurePosixPath

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.git_repo import safe_resolve_repo_path

TASK_FILE_REL = ".ai/current-task.md"
MAP_FILE_REL = ".ai/current-map.md"
ARCHIVE_DIR_REL = ".ai/archive"

_LINE_SPLIT_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+")
_CHECKBOX_RE = re.compile(
    r"^([ \t]*[-*+][ \t]+\[)([ xX])(\](?:[ \t]+[^\r\n]*|[ \t]*))(\r\n|\n|\r)?$"
)
_FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^([ \t]{0,3})(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")

_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
_BACKTICK_RE = re.compile(r"`([^`\r\n]+)`")
_TOKEN_RE = re.compile(r"[^\s<>()\[\]{}\"'`,;]+")
_CONTEXT_TOKEN_SPLIT_RE = re.compile(r"[\s,]+")
_LIST_ITEM_RE = re.compile(r"^[ \t]*[-*+][ \t]+(.*)$")
_CONTEXT_FIELD_RE = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?"
    r"(?:"
    r"\*\*(?P<bold_label>Edit|Create|Read|Sig)(?::\*\*|\*\*:)"
    r"|(?P<plain_label>Edit|Create|Read|Sig):"
    r")"
    r"(?:[ \t]+(?P<rest>.*)|[ \t]*)$",
    re.IGNORECASE,
)
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_SCP_REMOTE_RE = re.compile(r"^[A-Za-z0-9._-]+@[^:/\\]+:")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_LINE_SUFFIX_RE = re.compile(r"^(.*?):(\d+(?:-\d+|:\d+)?)$")
_INVALID_PATH_CHARS = frozenset('<>*?|"$\x00{}')
_PATH_EXT_WITH_DIR_RE = re.compile(r"^\.[A-Za-z][A-Za-z0-9]{0,9}$")

_KNOWN_STANDALONE_EXTS = frozenset({
    ".bat",
    ".c",
    ".cfg",
    ".cpp",
    ".css",
    ".csv",
    ".go",
    ".gradle",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".kt",
    ".kts",
    ".md",
    ".mjs",
    ".properties",
    ".proto",
    ".ps1",
    ".py",
    ".pyi",
    ".rs",
    ".rst",
    ".scss",
    ".sh",
    ".sql",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
})

_GOAL_KEYWORDS = ("цель", "goal", "objective", "задача", "описание")
_CONSTRAINT_KEYWORDS = (
    "ограничени",
    "constraint",
    "edge-case",
    "edge case",
    "требовани",
    "requirement",
    "правил",
    "rules",
)

_UTF8_BOM = "\ufeff"
_TAB_WIDTH = 4
_H1_LEVEL = 1
_MIN_SUBPATH_PARTS = 2
_CLIP_NEWLINE_DIVISOR = 2
_ARCHIVE_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"


@dataclass(slots=True, frozen=True)
class ReadSpec:
    path: str
    symbol: str = ""


@dataclass(slots=True, frozen=True)
class TaskStep:
    index: int
    line_index: int
    checked: bool
    title: str
    body: str
    raw_text: str
    indent: int = 0
    edit_paths: tuple[str, ...] = ()
    create_paths: tuple[str, ...] = ()
    read_specs: tuple[ReadSpec, ...] = ()
    sig_paths: tuple[str, ...] = ()

    @property
    def has_explicit_context(self) -> bool:
        return bool(self.edit_paths or self.create_paths or self.read_specs or self.sig_paths)


@dataclass(slots=True, frozen=True)
class TaskPlan:
    raw_text: str
    steps: tuple[TaskStep, ...]
    title: str = ""
    goal: str = ""
    constraints: str = ""

    @property
    def has_checklist(self) -> bool:
        return bool(self.steps)

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def completed_steps(self) -> int:
        return sum(1 for step in self.steps if step.checked)

    @property
    def is_completed(self) -> bool:
        return bool(self.steps) and all(step.checked for step in self.steps)

    @property
    def active_step(self) -> TaskStep | None:
        for step in self.steps:
            if not step.checked:
                return step
        return None


@dataclass(slots=True, frozen=True)
class StepPaths:
    existing: tuple[str, ...]
    missing: tuple[str, ...]


def _split_lines_keepends(text: str) -> list[str]:
    if not text:
        return []
    return _LINE_SPLIT_RE.findall(text)


def _strip_eol(line: str) -> str:
    return line.rstrip("\r\n")


@dataclass(slots=True, frozen=True)
class _StepCandidate:
    line_index: int
    indent: int
    checked: bool
    title: str
    first_line: str


def _strip_bom_at(line: str, idx: int) -> str:
    if idx == 0 and line.startswith(_UTF8_BOM):
        return line[1:]
    return line


def _indent_width(raw_line: str) -> int:
    leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
    return len(leading.expandtabs(_TAB_WIDTH))


def _update_fence_state(
    line_no_eol: str,
    fence_char: str,
    fence_len: int,
) -> tuple[str, int, bool]:
    """Track fenced code blocks. Returns (new_char, new_len, is_fence_line)."""
    m = _FENCE_RE.match(line_no_eol)
    if not m:
        return fence_char, fence_len, False
    marker = m.group(2)
    rest = m.group(3)
    if not fence_char:
        if marker[0] == "`" and "`" in rest:
            return fence_char, fence_len, False
        return marker[0], len(marker), True
    if marker[0] == fence_char and len(marker) >= fence_len and not rest.strip():
        return "", 0, True
    return fence_char, fence_len, False


def _advance_fence(
    line_no_eol: str,
    fence_char: str,
    fence_len: int,
) -> tuple[str, int, bool]:
    was_fenced = bool(fence_char)
    new_char, new_len, is_fence = _update_fence_state(line_no_eol, fence_char, fence_len)
    return new_char, new_len, was_fenced or is_fence


def _match_heading(line: str, in_fence: bool) -> re.Match[str] | None:
    return None if in_fence else _HEADING_RE.match(line)


def _classify_section_kind(heading_text: str) -> str:
    heading_low = heading_text.casefold()
    if any(k in heading_low for k in _GOAL_KEYWORDS):
        return "goal"
    if any(k in heading_low for k in _CONSTRAINT_KEYWORDS):
        return "constraints"
    return ""


def _flush_section(
    kind: str,
    current_lines: list[str],
    sections: dict[str, list[str]],
) -> None:
    if not kind:
        return
    text = "\n".join(current_lines).strip()
    if text:
        sections[kind].append(text)


def _extract_sections(lines: list[str]) -> tuple[str, str, str]:
    title = ""
    sections: dict[str, list[str]] = {"goal": [], "constraints": []}
    current_kind = ""
    current_lines: list[str] = []
    fence_char = ""
    fence_len = 0

    for idx, raw_line in enumerate(lines):
        line = _strip_bom_at(_strip_eol(raw_line), idx)
        fence_char, fence_len, in_fence = _advance_fence(line, fence_char, fence_len)
        heading = _match_heading(line, in_fence)
        if heading is None:
            if current_kind:
                current_lines.append(line)
            continue

        _flush_section(current_kind, current_lines, sections)
        current_lines = []
        level = len(heading.group(2))
        heading_text = heading.group(3).strip()
        if level == _H1_LEVEL and not title:
            title = heading_text
            current_kind = ""
        else:
            current_kind = _classify_section_kind(heading_text)

    _flush_section(current_kind, current_lines, sections)
    return (
        title,
        "\n\n".join(sections["goal"]).strip(),
        "\n\n".join(sections["constraints"]).strip(),
    )


def _collect_checkbox_candidates(lines: list[str]) -> list[_StepCandidate]:
    candidates: list[_StepCandidate] = []
    fence_char = ""
    fence_len = 0

    for idx, raw_line in enumerate(lines):
        match_line = _strip_bom_at(raw_line, idx)
        line = _strip_eol(match_line)
        fence_char, fence_len, in_fence = _advance_fence(line, fence_char, fence_len)
        if in_fence:
            continue
        m = _CHECKBOX_RE.match(match_line)
        if not m:
            continue
        candidates.append(
            _StepCandidate(
                line_index=idx,
                indent=_indent_width(match_line),
                checked=m.group(2).lower() == "x",
                title=m.group(3)[1:].strip(),
                first_line=line,
            )
        )
    return candidates


def _extract_step_body(lines: list[str], start_idx: int, indent: int) -> str:
    body_lines: list[str] = []
    pending_blanks: list[str] = []
    fence_char = ""
    fence_len = 0

    for raw_next in lines[start_idx + 1 :]:
        line_next = _strip_eol(raw_next)
        if not line_next.strip():
            if fence_char:
                body_lines.append(line_next)
            else:
                pending_blanks.append("")
            continue
        if not fence_char and _indent_width(raw_next) <= indent:
            break
        body_lines.extend(pending_blanks)
        pending_blanks.clear()
        body_lines.append(line_next)
        fence_char, fence_len, _ = _update_fence_state(line_next, fence_char, fence_len)

    return "\n".join(body_lines).rstrip()


def _split_context_tokens(raw_value: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for match in _BACKTICK_RE.finditer(raw_value):
        before = raw_value[pos : match.start()].replace("`", " ")
        tokens.extend(tok for tok in _CONTEXT_TOKEN_SPLIT_RE.split(before) if tok)
        inside = match.group(1).strip()
        if inside:
            tokens.append(inside)
        pos = match.end()
    tail = raw_value[pos:].replace("`", " ")
    tokens.extend(tok for tok in _CONTEXT_TOKEN_SPLIT_RE.split(tail) if tok)
    return tokens


def _clean_context_path(raw: str) -> str | None:
    norm = _clean_path_candidate(raw)
    if not norm:
        return None
    posix_norm = PurePosixPath(norm).as_posix()
    if not posix_norm or posix_norm == "." or posix_norm.startswith("/"):
        return None
    if ".." in PurePosixPath(posix_norm).parts:
        return None
    return posix_norm


def _parse_read_spec(raw: str) -> ReadSpec | None:
    token = raw.strip().strip("\"'")
    if not token:
        return None
    if "::" not in token:
        path = _clean_context_path(token)
        return None if path is None else ReadSpec(path=path)
    raw_path, raw_symbol = token.split("::", 1)
    if "::" in raw_symbol:
        return None
    path = _clean_context_path(raw_path)
    symbol = raw_symbol.strip().rstrip(".,;:!?)")
    if path is None or not symbol:
        return None
    return ReadSpec(path=path, symbol=symbol)


def _record_context_value(
    field: str,
    raw_value: str,
    path_buckets: dict[str, dict[str, None]],
    read_specs: dict[ReadSpec, None],
) -> None:
    for token in _split_context_tokens(raw_value):
        if field == "read":
            spec = _parse_read_spec(token)
            if spec is not None:
                read_specs[spec] = None
            continue
        path = _clean_context_path(token)
        if path is not None:
            path_buckets[field][path] = None


def _match_context_field(line: str) -> tuple[str, str] | None:
    match = _CONTEXT_FIELD_RE.match(line)
    if not match:
        return None
    label = (match.group("bold_label") or match.group("plain_label")).casefold()
    rest = (match.group("rest") or "").strip()
    return label, rest


def _match_nested_item(line: str, active_field: str, active_indent: int) -> str | None:
    if not active_field or _indent_width(line) <= active_indent:
        return None
    match = _LIST_ITEM_RE.match(line)
    return None if match is None else match.group(1)


def _parse_explicit_context(
    body: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[ReadSpec, ...], tuple[str, ...]]:
    if not body:
        return (), (), (), ()
    path_buckets: dict[str, dict[str, None]] = {"edit": {}, "create": {}, "sig": {}}
    read_specs: dict[ReadSpec, None] = {}
    fence_char = ""
    fence_len = 0
    active_field = ""
    active_indent = 0

    for raw_line in _split_lines_keepends(body):
        line = _strip_eol(raw_line)
        fence_char, fence_len, in_fence = _advance_fence(line, fence_char, fence_len)
        if in_fence or not line.strip():
            continue
        nested = _match_nested_item(line, active_field, active_indent)
        if nested is not None:
            _record_context_value(active_field, nested, path_buckets, read_specs)
            continue
        active_field = ""
        parsed = _match_context_field(line)
        if parsed is None:
            continue
        label, rest = parsed
        if rest:
            _record_context_value(label, rest, path_buckets, read_specs)
        else:
            active_field = label
            active_indent = _indent_width(line)

    return (
        tuple(path_buckets["edit"]),
        tuple(path_buckets["create"]),
        tuple(read_specs),
        tuple(path_buckets["sig"]),
    )


def _parse_steps(lines: list[str]) -> tuple[TaskStep, ...]:
    candidates = _collect_checkbox_candidates(lines)
    if not candidates:
        return ()

    base_indent = min(item.indent for item in candidates)
    top_level = [item for item in candidates if item.indent == base_indent]

    steps: list[TaskStep] = []
    for pos, item in enumerate(top_level, start=1):
        body_text = _extract_step_body(lines, item.line_index, item.indent)
        edit_paths, create_paths, read_specs, sig_paths = _parse_explicit_context(body_text)
        raw_step = f"{item.first_line}\n{body_text}" if body_text else item.first_line
        steps.append(
            TaskStep(
                index=pos,
                line_index=item.line_index,
                checked=item.checked,
                title=item.title,
                body=body_text,
                raw_text=raw_step,
                indent=item.indent,
                edit_paths=edit_paths,
                create_paths=create_paths,
                read_specs=read_specs,
                sig_paths=sig_paths,
            )
        )
    return tuple(steps)


def _resolve_plan_path(
    repo_root: Path,
    override: Path | None,
    default_rel: str,
) -> Path | None:
    if override is not None:
        return None if override.is_symlink() else override
    resolved = safe_resolve_repo_path(repo_root, default_rel, reject_symlinks=True)
    return None if resolved is None else resolved[0]


def _read_utf8_if_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def _select_target_step(plan: TaskPlan, step_index: int | None) -> TaskStep | None:
    if step_index is None:
        return plan.active_step
    return next((step for step in plan.steps if step.index == step_index), None)


def parse_task_plan(text: str) -> TaskPlan:
    if not text or not text.lstrip(_UTF8_BOM).strip():
        return TaskPlan(raw_text=text or "", steps=())
    lines = _split_lines_keepends(text)
    steps = _parse_steps(lines)
    title, goal, constraints = _extract_sections(lines)
    return TaskPlan(
        raw_text=text,
        steps=steps,
        title=title,
        goal=goal,
        constraints=constraints,
    )


def load_task_plan(repo_root: Path, *, task_file: Path | None = None) -> TaskPlan | None:
    path = _resolve_plan_path(repo_root, task_file, TASK_FILE_REL)
    raw = _read_utf8_if_file(path)
    if raw is None or not raw.lstrip(_UTF8_BOM).strip():
        return None
    return parse_task_plan(raw)


def load_context_map(repo_root: Path, *, map_file: Path | None = None) -> str | None:
    path = _resolve_plan_path(repo_root, map_file, MAP_FILE_REL)
    raw = _read_utf8_if_file(path)
    if raw is None:
        return None
    cleaned = raw.lstrip(_UTF8_BOM)
    if not cleaned.strip():
        return None
    return cleaned


def clear_context_map(repo_root: Path, *, map_file: Path | None = None) -> bool:
    path = _resolve_plan_path(repo_root, map_file, MAP_FILE_REL)
    if path is None:
        return False
    try:
        if not path.is_file():
            return False
        path.unlink()
    except OSError:
        return False
    return True


def render_active_step(
    plan: TaskPlan,
    *,
    max_goal_chars: int | None = None,
    max_constraints_chars: int | None = None,
) -> str:
    if not plan.raw_text.lstrip(_UTF8_BOM).strip():
        return ""
    if not plan.has_checklist:
        return plan.raw_text.strip()
    active = plan.active_step
    if active is None:
        return ""

    parts: list[str] = []
    if plan.title:
        parts.append(f"# {plan.title}")

    goal = _clip_text(plan.goal, max_goal_chars)
    if goal:
        parts.append(f"## Goal\n{goal}")

    constraints = _clip_text(plan.constraints, max_constraints_chars)
    if constraints:
        parts.append(f"## Constraints\n{constraints}")

    progress = f"Step {active.index} of {plan.total_steps}"
    if plan.completed_steps > 0 and plan.completed_steps != active.index - 1:
        progress += f" (completed: {plan.completed_steps}/{plan.total_steps})"
    parts.append(f"## Progress\n{progress}")
    parts.append(f"## Active step\n{active.raw_text}")

    return "\n\n".join(parts)


def _clip_text(text: str, max_chars: int | None) -> str:
    cleaned = text.strip()
    if not cleaned or max_chars is None or max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rstrip()
    nl = clipped.rfind("\n")
    if nl > max_chars // _CLIP_NEWLINE_DIVISOR:
        clipped = clipped[:nl].rstrip()
    return f"{clipped}\n..."


def mark_step_done(text: str, step_index: int | None = None) -> str:
    """Toggle step checkbox `[ ]` -> `[x]` preserving original EOLs and all other text."""
    plan = parse_task_plan(text)
    if not plan.has_checklist:
        return text

    target = _select_target_step(plan, step_index)
    if target is None or target.checked:
        return text

    lines = _split_lines_keepends(text)
    if target.line_index >= len(lines):
        return text

    raw_line = lines[target.line_index]
    bom = _UTF8_BOM if target.line_index == 0 and raw_line.startswith(_UTF8_BOM) else ""
    match_line = raw_line[len(bom) :]
    m = _CHECKBOX_RE.match(match_line)
    if not m or m.group(2).lower() == "x":
        return text

    lines[target.line_index] = f"{bom}{m.group(1)}x{m.group(3)}{m.group(4) or ''}"
    return "".join(lines)


def mark_plan_step_done(
    repo_root: Path,
    step_index: int | None = None,
    *,
    task_file: Path | None = None,
) -> TaskStep | None:
    path = _resolve_plan_path(repo_root, task_file, TASK_FILE_REL)
    raw = _read_utf8_if_file(path)
    if path is None or raw is None:
        return None

    plan = parse_task_plan(raw)
    if not plan.has_checklist:
        return None

    target = _select_target_step(plan, step_index)
    if target is None or target.checked:
        return None

    updated = mark_step_done(raw, target.index)
    if updated == raw:
        return None

    try:
        path.write_bytes(updated.encode("utf-8"))
    except OSError:
        return None
    return target


def _write_unique_archive(dest_dir: Path, stamp: str, payload: bytes) -> Path | None:
    attempt = 1
    while True:
        name = f"{stamp}.md" if attempt == 1 else f"{stamp}-{attempt}.md"
        candidate = dest_dir / name
        created = False
        try:
            with candidate.open("xb") as fh:
                created = True
                fh.write(payload)
        except FileExistsError:
            attempt += 1
        except OSError:
            if created:
                with suppress(OSError):
                    candidate.unlink(missing_ok=True)
            return None
        else:
            return candidate


def archive_plan(
    repo_root: Path,
    *,
    now: datetime | None = None,
    task_file: Path | None = None,
    archive_dir: Path | None = None,
    map_file: Path | None = None,
    clear_map: bool = True,
    payload: bytes | None = None,
    unlink_source: bool = True,
) -> Path | None:
    src_path = _resolve_plan_path(repo_root, task_file, TASK_FILE_REL)
    if src_path is None or (payload is None and not src_path.is_file()):
        return None

    dest_dir = _resolve_plan_path(repo_root, archive_dir, ARCHIVE_DIR_REL)
    if dest_dir is None:
        return None

    try:
        data = src_path.read_bytes() if payload is None else payload
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    stamp = (now or datetime.now()).strftime(_ARCHIVE_TIMESTAMP_FORMAT)
    dest_path = _write_unique_archive(dest_dir, stamp, data)
    if dest_path is None:
        return None

    if unlink_source:
        with suppress(OSError):
            src_path.unlink()
    if clear_map and (task_file is None or map_file is not None):
        clear_context_map(repo_root, map_file=map_file)
    return dest_path


def _clean_path_candidate(raw: str) -> str | None:
    cand = raw.strip().strip("\"'")
    while cand and cand[0] in "([":
        cand = cand[1:]
    cand = cand.rstrip(".,;:!?)")
    if not cand:
        return None
    if _URL_SCHEME_RE.match(cand) or cand.lower().startswith("mailto:"):
        return None
    if _SCP_REMOTE_RE.match(cand) or _DRIVE_RE.match(cand):
        return None

    sm = _LINE_SUFFIX_RE.match(cand)
    if sm:
        cand = sm.group(1).strip()
        if not cand:
            return None

    if any(ch in _INVALID_PATH_CHARS for ch in cand):
        return None

    norm = cand.replace("\\", "/")
    if norm.startswith("/") or ".." in PurePosixPath(norm).parts:
        return None
    return norm


def _is_valid_missing_candidate(posix_rel: PurePosixPath) -> bool:
    suffix = posix_rel.suffix
    if not suffix:
        return False
    if len(posix_rel.parts) >= _MIN_SUBPATH_PARTS:
        return bool(_PATH_EXT_WITH_DIR_RE.match(suffix))
    return suffix.lower() in _KNOWN_STANDALONE_EXTS


def _classify_candidate(
    raw: str,
    repo_root: Path,
    ignore_pattern: str,
    existing: dict[str, None],
    missing: dict[str, None],
    *,
    allow_missing: bool = True,
) -> bool:
    norm = _clean_path_candidate(raw)
    if not norm:
        return False

    res = safe_resolve_repo_path(repo_root, norm, reject_symlinks=True)
    if res is None:
        return False
    resolved, posix_rel = res
    rel_str = posix_rel.as_posix()
    if is_ignored_repo_path(rel_str, ignore_pattern):
        return False

    try:
        is_file = resolved.is_file()
        exists = is_file or resolved.exists()
    except OSError:
        return False
    if is_file:
        existing[rel_str] = None
        return True
    if exists:
        return False
    if allow_missing and _is_valid_missing_candidate(posix_rel):
        missing[rel_str] = None
        return True
    return False


@dataclass(slots=True)
class _PathScanContext:
    repo_root: Path
    ignore_pattern: str
    existing: dict[str, None]
    missing: dict[str, None]


def _scan_prose_paths(chunk: str, ctx: _PathScanContext) -> None:
    for tm in _TOKEN_RE.finditer(chunk):
        _classify_candidate(
            tm.group(0),
            ctx.repo_root,
            ctx.ignore_pattern,
            ctx.existing,
            ctx.missing,
        )


def _scan_backtick_paths(content: str, ctx: _PathScanContext) -> None:
    stripped = content.strip()
    if not stripped:
        return
    # Allow existing files with spaces inside backticks without creating bogus missing names.
    if " " not in stripped and "\t" not in stripped:
        _classify_candidate(
            stripped,
            ctx.repo_root,
            ctx.ignore_pattern,
            ctx.existing,
            ctx.missing,
        )
        return
    if _classify_candidate(
        stripped,
        ctx.repo_root,
        ctx.ignore_pattern,
        ctx.existing,
        ctx.missing,
        allow_missing=False,
    ):
        return
    _scan_prose_paths(stripped, ctx)


def _replace_markdown_link(match: re.Match[str], ctx: _PathScanContext) -> str:
    target = match.group(2).strip()
    if target:
        raw_target = target.split()[0].strip("<>")
        if "#" in raw_target and not _URL_SCHEME_RE.match(raw_target):
            raw_target = raw_target.split("#", 1)[0]
        _classify_candidate(
            raw_target,
            ctx.repo_root,
            ctx.ignore_pattern,
            ctx.existing,
            ctx.missing,
        )
    return f" {match.group(1)} "


def _scan_markdown_segment(segment: str, ctx: _PathScanContext) -> None:
    if not segment:
        return
    cleaned = _MD_LINK_RE.sub(partial(_replace_markdown_link, ctx=ctx), segment)
    _scan_prose_paths(cleaned, ctx)


def _scan_line_paths(line: str, ctx: _PathScanContext) -> None:
    pos = 0
    for bm in _BACKTICK_RE.finditer(line):
        _scan_markdown_segment(line[pos : bm.start()], ctx)
        _scan_backtick_paths(bm.group(1), ctx)
        pos = bm.end()
    _scan_markdown_segment(line[pos:], ctx)


def extract_step_paths(
    text: str,
    repo_root: Path,
    *,
    ignore_pattern: str = "",
) -> StepPaths:
    cleaned = text.lstrip(_UTF8_BOM) if text else ""
    if not cleaned.strip():
        return StepPaths(existing=(), missing=())

    ctx = _PathScanContext(
        repo_root=repo_root,
        ignore_pattern=ignore_pattern,
        existing={},
        missing={},
    )
    for raw_line in _split_lines_keepends(cleaned):
        _scan_line_paths(_strip_eol(raw_line), ctx)

    existing_names = {PurePosixPath(p).name for p in ctx.existing}
    missing = tuple(p for p in ctx.missing if "/" in p or p not in existing_names)
    return StepPaths(existing=tuple(ctx.existing), missing=missing)


def read_current_task(
    repo_root: Path,
    *,
    max_lines: int | None = None,
    errors: str = "ignore",
    include_completed: bool = False,
) -> str:
    task_file = repo_root / ".ai" / "current-task.md"
    if not task_file.is_file():
        return ""
    try:
        text = task_file.read_text(encoding="utf-8", errors=errors)
    except OSError:
        return ""
    if not text.lstrip(_UTF8_BOM).strip():
        return ""
    if not include_completed and parse_task_plan(text).is_completed:
        return ""
    if max_lines is not None:
        text = "\n".join(text.splitlines()[:max_lines])
    return text.strip()
