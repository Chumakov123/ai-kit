from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.git_repo import safe_resolve_repo_path

TASK_FILE_REL = ".ai/current-task.md"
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
    "правил",
    "rules",
)


@dataclass(slots=True, frozen=True)
class TaskStep:
    index: int
    line_index: int
    checked: bool
    title: str
    body: str
    raw_text: str
    indent: int = 0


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


def _indent_width(raw_line: str) -> int:
    leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
    return len(leading.expandtabs(4))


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


def _extract_sections(lines: list[str]) -> tuple[str, str, str]:
    title = ""
    goal_parts: list[str] = []
    constraint_parts: list[str] = []

    current_kind = ""  # "" | "goal" | "constraints"
    current_lines: list[str] = []
    fence_char = ""
    fence_len = 0

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        if current_kind == "goal":
            goal_parts.append(text)
        elif current_kind == "constraints":
            constraint_parts.append(text)

    for idx, raw_line in enumerate(lines):
        line = _strip_eol(raw_line)
        if idx == 0 and line.startswith("\ufeff"):
            line = line[1:]
        new_char, new_len, is_fence = _update_fence_state(line, fence_char, fence_len)
        was_fenced = bool(fence_char)
        fence_char, fence_len = new_char, new_len

        if not was_fenced and not is_fence:
            hm = _HEADING_RE.match(line)
            if hm:
                flush()
                current_lines = []
                level = len(hm.group(2))
                heading_text = hm.group(3).strip()
                heading_low = heading_text.casefold()
                if level == 1 and not title:
                    title = heading_text
                    current_kind = ""
                elif any(k in heading_low for k in _GOAL_KEYWORDS):
                    current_kind = "goal"
                elif any(k in heading_low for k in _CONSTRAINT_KEYWORDS):
                    current_kind = "constraints"
                else:
                    current_kind = ""
                continue

        if current_kind:
            current_lines.append(line)

    flush()
    return title, "\n\n".join(goal_parts).strip(), "\n\n".join(constraint_parts).strip()


def _parse_steps(lines: list[str]) -> tuple[TaskStep, ...]:
    candidates: list[tuple[int, int, bool, str, str]] = []
    fence_char = ""
    fence_len = 0

    for idx, raw_line in enumerate(lines):
        match_line = raw_line[1:] if idx == 0 and raw_line.startswith("\ufeff") else raw_line
        line = _strip_eol(match_line)
        new_char, new_len, is_fence = _update_fence_state(line, fence_char, fence_len)
        was_fenced = bool(fence_char)
        fence_char, fence_len = new_char, new_len
        if was_fenced or is_fence:
            continue
        m = _CHECKBOX_RE.match(match_line)
        if not m:
            continue
        indent = _indent_width(match_line)
        checked = m.group(2).lower() == "x"
        step_title = m.group(3)[1:].strip()
        candidates.append((idx, indent, checked, step_title, line))

    if not candidates:
        return ()

    base_indent = min(item[1] for item in candidates)
    top_level = [item for item in candidates if item[1] == base_indent]

    steps: list[TaskStep] = []
    total_lines = len(lines)
    for pos, (start_idx, indent, checked, step_title, first_line) in enumerate(top_level, start=1):
        body_lines: list[str] = []
        pending_blanks: list[str] = []
        b_fence_char = ""
        b_fence_len = 0

        for j in range(start_idx + 1, total_lines):
            raw_next = lines[j]
            line_next = _strip_eol(raw_next)
            if not line_next.strip():
                if b_fence_char:
                    body_lines.append(line_next)
                else:
                    pending_blanks.append("")
                continue

            if b_fence_char:
                body_lines.extend(pending_blanks)
                pending_blanks.clear()
                body_lines.append(line_next)
                b_fence_char, b_fence_len, _ = _update_fence_state(
                    line_next, b_fence_char, b_fence_len
                )
                continue

            next_indent = _indent_width(raw_next)
            if next_indent <= indent:
                break

            body_lines.extend(pending_blanks)
            pending_blanks.clear()
            body_lines.append(line_next)
            b_fence_char, b_fence_len, _ = _update_fence_state(
                line_next, b_fence_char, b_fence_len
            )

        body_text = "\n".join(body_lines).rstrip()
        raw_step = "\n".join([first_line, body_text]) if body_text else first_line
        steps.append(
            TaskStep(
                index=pos,
                line_index=start_idx,
                checked=checked,
                title=step_title,
                body=body_text,
                raw_text=raw_step,
                indent=indent,
            )
        )

    return tuple(steps)


def parse_task_plan(text: str) -> TaskPlan:
    if not text or not text.lstrip("\ufeff").strip():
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
    if task_file is None:
        resolved = safe_resolve_repo_path(repo_root, TASK_FILE_REL, reject_symlinks=True)
        if resolved is None:
            return None
        path = resolved[0]
    else:
        path = task_file
        if path.is_symlink():
            return None

    if not path.is_file():
        return None
    try:
        raw = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None
    if not raw.lstrip("\ufeff").strip():
        return None
    return parse_task_plan(raw)


def render_active_step(
    plan: TaskPlan,
    *,
    max_goal_chars: int | None = None,
    max_constraints_chars: int | None = None,
) -> str:
    if not plan.raw_text.lstrip("\ufeff").strip():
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
        parts.append(f"## Цель\n{goal}")

    constraints = _clip_text(plan.constraints, max_constraints_chars)
    if constraints:
        parts.append(f"## Ограничения\n{constraints}")

    progress = f"Шаг {active.index} из {plan.total_steps}"
    if plan.completed_steps > 0 and plan.completed_steps != active.index - 1:
        progress += f" (выполнено: {plan.completed_steps}/{plan.total_steps})"
    parts.append(f"## Прогресс\n{progress}")
    parts.append(f"## Активный шаг\n{active.raw_text}")

    return "\n\n".join(parts)


def _clip_text(text: str, max_chars: int | None) -> str:
    cleaned = text.strip()
    if not cleaned or max_chars is None or max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rstrip()
    nl = clipped.rfind("\n")
    if nl > max_chars // 2:
        clipped = clipped[:nl].rstrip()
    return f"{clipped}\n..."


def mark_step_done(text: str, step_index: int | None = None) -> str:
    """Toggle step checkbox `[ ]` -> `[x]` preserving original EOLs and all other text."""
    plan = parse_task_plan(text)
    if not plan.has_checklist:
        return text

    target: TaskStep | None
    if step_index is None:
        target = plan.active_step
    else:
        target = next((s for s in plan.steps if s.index == step_index), None)

    if target is None or target.checked:
        return text

    lines = _split_lines_keepends(text)
    if target.line_index >= len(lines):
        return text

    raw_line = lines[target.line_index]
    bom = ""
    match_line = raw_line
    if target.line_index == 0 and raw_line.startswith("\ufeff"):
        bom = "\ufeff"
        match_line = raw_line[1:]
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
    if task_file is None:
        resolved = safe_resolve_repo_path(repo_root, TASK_FILE_REL, reject_symlinks=True)
        if resolved is None:
            return None
        path = resolved[0]
    else:
        path = task_file
        if path.is_symlink():
            return None

    if not path.is_file():
        return None
    try:
        raw = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None

    plan = parse_task_plan(raw)
    if not plan.has_checklist:
        return None

    target = (
        plan.active_step
        if step_index is None
        else next((s for s in plan.steps if s.index == step_index), None)
    )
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


def archive_plan(
    repo_root: Path,
    *,
    now: datetime | None = None,
    task_file: Path | None = None,
    archive_dir: Path | None = None,
) -> Path | None:
    if task_file is None:
        src_res = safe_resolve_repo_path(repo_root, TASK_FILE_REL, reject_symlinks=True)
        if src_res is None:
            return None
        src_path = src_res[0]
    else:
        src_path = task_file
        if src_path.is_symlink():
            return None

    if not src_path.is_file():
        return None

    if archive_dir is None:
        arch_res = safe_resolve_repo_path(repo_root, ARCHIVE_DIR_REL, reject_symlinks=True)
        if arch_res is None:
            return None
        dest_dir = arch_res[0]
    else:
        dest_dir = archive_dir
        if dest_dir.is_symlink():
            return None

    try:
        payload = src_path.read_bytes()
    except OSError:
        return None

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    dest_path: Path | None = None
    attempt = 1
    while True:
        name = f"{stamp}.md" if attempt == 1 else f"{stamp}-{attempt}.md"
        candidate = dest_dir / name
        created = False
        try:
            with candidate.open("xb") as fh:
                created = True
                fh.write(payload)
            dest_path = candidate
            break
        except FileExistsError:
            attempt += 1
        except OSError:
            if created:
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
            return None

    try:
        src_path.unlink()
    except OSError:
        return dest_path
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
    if len(posix_rel.parts) >= 2:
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


def extract_step_paths(
    text: str,
    repo_root: Path,
    *,
    ignore_pattern: str = "",
) -> StepPaths:
    if not text or not text.strip():
        return StepPaths(existing=(), missing=())

    existing: dict[str, None] = {}
    missing: dict[str, None] = {}

    def handle_prose(chunk: str) -> None:
        for tm in _TOKEN_RE.finditer(chunk):
            _classify_candidate(tm.group(0), repo_root, ignore_pattern, existing, missing)

    def handle_backticks(content: str) -> None:
        stripped = content.strip()
        if not stripped:
            return
        # Allow existing files with spaces inside backticks without creating bogus missing names.
        if " " in stripped or "\t" in stripped:
            if _classify_candidate(
                stripped,
                repo_root,
                ignore_pattern,
                existing,
                missing,
                allow_missing=False,
            ):
                return
            handle_prose(stripped)
            return
        _classify_candidate(stripped, repo_root, ignore_pattern, existing, missing)

    def handle_line(line: str) -> None:
        def replace_link(m: re.Match[str]) -> str:
            target = m.group(2).strip()
            if target:
                raw_target = target.split()[0].strip("<>")
                if "#" in raw_target and not _URL_SCHEME_RE.match(raw_target):
                    raw_target = raw_target.split("#", 1)[0]
                _classify_candidate(raw_target, repo_root, ignore_pattern, existing, missing)
            return f" {m.group(1)} "

        pos = 0
        for bm in _BACKTICK_RE.finditer(line):
            if bm.start() > pos:
                handle_prose(_MD_LINK_RE.sub(replace_link, line[pos : bm.start()]))
            handle_backticks(bm.group(1))
            pos = bm.end()
        if pos < len(line):
            handle_prose(_MD_LINK_RE.sub(replace_link, line[pos:]))

    for raw_line in _split_lines_keepends(text):
        handle_line(_strip_eol(raw_line))

    return StepPaths(existing=tuple(existing), missing=tuple(missing))
