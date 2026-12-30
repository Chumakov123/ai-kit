from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ai_kit.core.android import get_repomix_ignores, is_ignored_repo_path
from ai_kit.core.cli_io import (
    emit_output,
    estimate_tokens,
    pick_with_fzf,
    should_use_stdout,
)
from ai_kit.core.clipboard import write_clipboard
from ai_kit.core.config import load_config, read_current_task
from ai_kit.core.contracts import (
    FILE_OPS_INSTRUCTIONS,
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    REQUEST_END_MARKER,
    REQUEST_START_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
    normalize_newlines,
)
from ai_kit.core.ctx_builder import (
    build_project_meta,
    collect_last_commit_paths,
    collect_paired_tests,
    format_read_slices_block,
    infer_lazy_paths,
    resolve_explicit_step_context,
)
from ai_kit.core.ctx_deps import build_step_context_block, is_test_rel_path
from ai_kit.core.git_repo import (
    find_repo_root,
    format_sha_block,
    git_ls_files,
    run_git,
    walk_repo_files,
)
from ai_kit.core.kotlin_compress import (
    _FILE_HEADER_RE,
    _OPEN_FENCE_RE,
    _is_closing_fence,
    compress_kotlin_markdown_sections,
)
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.py_compress import compress_python_markdown_sections
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack
from ai_kit.core.task_plan import (
    TaskPlan,
    TaskStep,
    extract_step_paths,
    load_context_map,
    load_task_plan,
    render_active_step,
)
from ai_kit.core.telemetry import record_ctx_event

MODES = ("map", "plan", "code", "test", "audit")
CompressStatus = Literal["full", "partial", "compress"]
_COMPRESSED_MARKER = "⋮----"
_COMPRESSED_LEGEND = "> Compressed code (⋮---- = hidden body). For full file: READ: path"
_PY_COMPRESSED_LEGEND = (
    "> Compressed code (Python AST skeleton with [Lstart-Lend] and `...`). "
    "For full file: READ: path"
)
_MIXED_COMPRESSED_LEGEND = (
    "> Compressed code (⋮---- = hidden body; Python AST skeleton with [Lstart-Lend] and `...`). "
    "For full file: READ: path"
)
_COMPRESSED_LEGENDS = (
    _COMPRESSED_LEGEND,
    _PY_COMPRESSED_LEGEND,
    _MIXED_COMPRESSED_LEGEND,
)
_REPLY_IN_RUSSIAN_RULE = (
    "- Respond to the user in Russian (explanations, questions, summaries); "
    "keep code, paths, identifiers, and protocol blocks unchanged."
)
_PLAN_STEP_FIELDS_RULE = (
    "- In `Edit:`/`Create:`/`Read:`/`Sig:`, use verified paths/symbols only; "
    "no `:start-end` line ranges or invented private symbols."
)
FZF_PREVIEW = 'bat --style=numbers --color=always --line-range :120 {} 2>/dev/null || sed -n "1,120p" {}'

MAP_WRITE_EXAMPLE = "\n".join([
    "WRITE" + ": .ai/current-map.md",
    "<<<<<<< " + "CONTENT",
    "# Map: ...",
    "",
    "## Candidates",
    "- `path/to/file` — `symbol_a`, `symbol_b`: brief factual role",
    "",
    "## Invariants & constraints",
    "- ...",
    "",
    "## Open questions",
    "- ...",
    ">>>>>>> " + "END",
])

PLAN_WRITE_EXAMPLE = "\n".join([
    "WRITE" + ": .ai/current-task.md",
    "<<<<<<< " + "CONTENT",
    "# Task: ...",
    "",
    "## Goal",
    "...",
    "",
    "## Constraints and edge cases",
    "- ...",
    "",
    "## Steps (vertical slices)",
    "- [ ] Шаг 1: <атомарное изменение>",
    "  - Edit: `path/to/file`, `path/to/test`",
    "  - Create: `path/to/new_file`",
    "  - Read: `path/to/ref::Symbol`",
    "  - Sig: `path/to/neighbor`",
    "  - Проверка: <тест/критерий>.",
    ">>>>>>> " + "END",
])


def _stack_prompt_profile(
    stack: StackKind,
) -> tuple[str, str, str, str, str, str, list[str]]:
    if stack == "python":
        return (
            "You are a senior Python architect (Python 3.11+, CLI, stdlib, pytest, ruff).",
            "You are a senior Python developer (CLI, stdlib, pytest, ruff).",
            "empty input, encodings, Windows/CRLF, paths outside root, missing external CLI tools",
            "Preserve error handling, cross-platform paths/subprocesses, typing, and CLI flag compatibility.",
            "path/from/repo/root/tests/test_foo.py",
            "ruff/mypy",
            [
                "  1. Logic bugs, races, resource/file-descriptor leaks, subprocess hangs.",
                "  2. Edge cases: empty stdin, invalid UTF-8, paths with spaces, traversal outside root.",
                "  3. Security: shell=True / command injection, secret leaks, CLI contract mismatches.",
            ],
        )
    if stack == "generic":
        return (
            "You are a senior software architect.",
            "You are a senior software engineer.",
            "edge cases, compatibility, error handling, performance",
            "Preserve error handling, edge cases, readability, and backward compatibility.",
            "path/from/repo/root/tests/test_foo",
            "linter",
            [
                "  1. Logic bugs, races, resource leaks, and edge cases.",
                "  2. Security, error handling, and contract mismatches.",
                "  3. Architectural bottlenecks and regressions.",
            ],
        )
    return (
        "You are a senior Android architect (Kotlin, Jetpack Compose, Coroutines).",
        "You are a senior Android developer (Kotlin, Jetpack Compose, Coroutines).",
        "rotation / process death / offline / minSdk / network errors",
        "Account for Coroutines/Lifecycle (CancellationException, main-safety, lifecycle-aware Flow), Compose state stability, and minSdk.",
        "path/from/repo/root/src/test/.../FooTest.kt",
        "ktlint/detekt",
        [
            "  1. Memory leaks / CoroutineScope / CancellationException / race conditions / process death.",
            "  2. Jetpack Compose: unnecessary recompositions, unstable params/lambdas, side effects outside *Effect.",
            "  3. Security and config: exported components, secrets, unsafe WebView/Intent, Gradle / ProGuard / minSdk issues.",
        ],
    )


def _render_map_prompt(architect: str, *, fast: bool) -> str:
    if fast:
        return "\n".join([
            f"{architect} Analyze the code below.",
            "",
            PROMPT_OUTPUT_MARKER,
            _REPLY_IN_RUSSIAN_RULE,
            "- Do not write code or patches.",
            "- Cite exact file paths and class/function names.",
            "- Do not ask questions.",
            "- Immediately output only a concise factual map in one ```text block:",
            MAP_WRITE_EXAMPLE,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])
    return "\n".join([
        f"{architect} Analyze the code below.",
        "",
        PROMPT_OUTPUT_MARKER,
        _REPLY_IN_RUSSIAN_RULE,
        "- Do not write code or patches.",
        "- Summarize concisely from facts only:",
        "  1. Entry points and main components / layers.",
        "  2. Data flow and state management.",
        "  3. Key contracts, links, and dependencies.",
        "  4. Constraints, hidden risks, or non-obvious places (where to look to change X).",
        "- Cite exact file paths and class/function names.",
        '- When the user replies with "save", output only a concise factual map in one ```text block:',
        MAP_WRITE_EXAMPLE,
        "",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])


def _render_plan_prompt(architect: str, plan_edges: str, *, fast: bool) -> str:
    common = [
        f"{architect} Design the requested change or feature based on the code below.",
        "",
        PROMPT_OUTPUT_MARKER,
        _REPLY_IN_RUSSIAN_RULE,
        "- Do not write production code or patches.",
        "- Do not read full `tests/` files; use `SIG`/`GREP`.",
        _PLAN_STEP_FIELDS_RULE,
    ]
    if fast:
        return "\n".join([
            *common,
            "- Do not ask questions; assume sensible defaults.",
            (
                "- Immediately output only a concise spec and atomic checklist steps "
                "(1–3 files per step total, including affected tests, explicit file paths, "
                "and key symbols) in one ```text block:"
            ),
            PLAN_WRITE_EXAMPLE,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])
    return "\n".join([
        *common,
        "- List key visible facts concisely.",
        (
            f"- Propose reasonable defaults (considering: {plan_edges}). "
            "Ask up to 3 questions only for genuine ambiguity; "
            "if everything is clear, write 'Если дефолты ок — ответь save'."
        ),
        (
            '- When the user replies with "save", output only a concise spec and '
            "atomic checklist steps (1–3 files per step total, including affected tests, "
            "explicit file paths, and key symbols) in one ```text block:"
        ),
        PLAN_WRITE_EXAMPLE,
        "",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])


def builtin_prompt(mode: str, stack: StackKind = "android", *, fast: bool = False) -> str:
    architect, developer, plan_edges, code_checks, test_sample_path, lint_name, audit_focus = (
        _stack_prompt_profile(stack)
    )

    if mode == "map":
        return _render_map_prompt(architect, fast=fast)

    if mode == "plan":
        return _render_plan_prompt(architect, plan_edges, fast=fast)

    if mode == "code":
        return "\n".join([
            f"{developer} Implement only one active step from the task block (if attached) or the requested task strictly from context.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- Strict scope: do not read or edit unrelated files outside the current step; do not jump ahead to future steps.",
            "- Reuse existing helpers, contracts, and utilities from context instead of duplicating logic.",
            _REPLY_IN_RUSSIAN_RULE,
            "- Do not rewrite whole files unnecessarily; follow the repository's style and architecture.",
            f"- {code_checks}",
            "- Output only edits (no long preamble) in one ```text block:",
            "  - For editing existing files (copy [sha:...] only if shown in metadata):",
            PATCH_BLOCK_INSTRUCTIONS,
            "  - For creating new files:",
            WRITE_BLOCK_INSTRUCTIONS,
            "  - For moving/deleting files (copy [sha:...] only if shown):",
            FILE_OPS_INSTRUCTIONS,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])

    if mode == "test":
        write_test_ex = WRITE_BLOCK_INSTRUCTIONS.replace("path/from/repo/root", test_sample_path).replace(
            "full contents of the new file", "full contents of the test file"
        )
        patch_test_ex = PATCH_BLOCK_INSTRUCTIONS.replace("path/from/repo/root", test_sample_path)
        return "\n".join([
            f"{developer} Write reliable unit tests for the target code, strictly matching the style, frameworks, and conventions of neighboring tests in context.",
            "",
            PROMPT_OUTPUT_MARKER,
            _REPLY_IN_RUSSIAN_RULE,
            "- Verify real behavior: happy path, edge cases, errors, and state transitions. Do not write tautological tests just for coverage.",
            "- Do not modify production code unless explicitly asked.",
            "- Output only test files in one ```text block:",
            "  - For a new test file:",
            write_test_ex,
            "  - For updating an existing test:",
            patch_test_ex,
            "  - For moving/deleting test files (copy [sha:...] only if shown):",
            FILE_OPS_INSTRUCTIONS,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])

    # audit
    return "\n".join([
        f"{developer} Audit the code below for security, performance, and reliability issues.",
        "",
        PROMPT_OUTPUT_MARKER,
        _REPLY_IN_RUSSIAN_RULE,
        f"- Do not comment on formatting, indentation, import order, or style preferences ({lint_name} checks those).",
        "- Confidence gate: report an issue only when confidence is 80%+ and there is a concrete failure, leak, or regression scenario.",
        "- Focus:",
        *audit_focus,
        "- Format: #N [CRITICAL|HIGH|MEDIUM] path:symbol + failure scenario and brief fix.",
        '- Do not write patches until asked with "fix ..." (then output only FILE:/SEARCH/REPLACE, WRITE:/CONTENT, MOVE:, or DELETE: in one ```text block).',
        "",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])


class _InvalidLogsError(ValueError):
    def __init__(self, value: str) -> None:
        super().__init__(f"Некорректное значение --logs: {value}")


def _extract_logs_count(raw_args: list[str]) -> tuple[list[str], bool, int]:
    """Handle optional integer argument after --logs without swallowing directory paths."""
    cleaned: list[str] = []
    include_logs = False
    logs_count = 15
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--logs":
            include_logs = True
            if i + 1 < len(raw_args) and raw_args[i + 1].isdigit():
                logs_count = int(raw_args[i + 1])
                i += 1
        elif a.startswith("--logs="):
            include_logs = True
            val = a.split("=", 1)[1]
            if not val.isdigit():
                raise _InvalidLogsError(val)
            logs_count = int(val)
        else:
            cleaned.append(a)
        i += 1
    return cleaned, include_logs, logs_count


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-ctx",
        description="Pack repository context via repomix with mode prompts and secret checks",
    )
    p.add_argument("-t", "--task", default="", help="Task/question appended at the end")
    p.add_argument("--compress", action="store_true", help="Force Tree-sitter compression (repomix --compress)")
    p.add_argument(
        "--compress-all",
        action="store_true",
        help="Compress all packed files including active-step sources",
    )
    p.add_argument("--full", action="store_true", help="Disable compression (full file contents)")
    p.add_argument(
        "--tests",
        action="store_true",
        help="Include paired tests for the active step in compressed form",
    )
    p.add_argument(
        "--full-tests",
        action="store_true",
        help="Include paired tests for the active step in full (overrides --tests)",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="For map/plan modes: generate .ai/current-map.md or .ai/current-task.md immediately",
    )
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument("--no-map", action="store_true", help="Do not attach .ai/current-map.md")
    p.add_argument(
        "--last",
        action="store_true",
        help="Select files from the last commit (HEAD) plus paired tests",
    )
    p.add_argument("--diff", action="store_true", help="Include working tree git diff")
    p.add_argument("--line-numbers", action="store_true", help="Show line numbers in packed files")
    p.add_argument("--doc", action="append", default=[], dest="doc_libs", help="Fetch docs via ctx7 CLI (repeatable)")
    p.add_argument("--doc-query", default="", help="Custom query for --doc")
    p.add_argument("--tree", action="store_true", help="Show token count tree (threshold 100) and exit")
    p.add_argument("--init-prompts", action="store_true", help="Dump built-in prompts into ~/.ai/prompts/")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags packed code")
    p.add_argument("--no-prompt", action="store_true", help="Pack context without mode instructions")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument(
        "--clipboard",
        action="store_true",
        help="Force copying output to clipboard even when stdout is not a TTY",
    )
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument(
        "--overhead-report",
        action="store_true",
        help="Show prompt/protocol token overhead breakdown (standalone or with mode)",
    )
    p.add_argument("targets", nargs="*", help="[map|plan|code|test|audit] [paths...]")
    return p


def _strip_repomix_preamble(packed: str, *, compressed: bool = False) -> str:
    """Drop verbose repomix summary/notes boilerplate and single-file directory trees."""
    dir_m = re.search(r"(?m)^# Directory Structure[ \t]*$", packed)
    files_m = re.search(r"(?m)^# Files[ \t]*$", packed)

    cleaned = packed
    if dir_m and (not files_m or dir_m.start() < files_m.start()):
        cleaned = packed[dir_m.start():]
    elif files_m:
        cleaned = packed[files_m.start():]

    ds_re = re.compile(
        r"^# Directory Structure[ \t]*\n(`{3,})[^\n]*\n(.*?)\n\1[ \t]*\n+",
        re.DOTALL,
    )
    ds_m = ds_re.match(cleaned)
    if ds_m:
        entries = [ln for ln in ds_m.group(2).splitlines() if ln.strip()]
        if len(entries) <= 1:
            cleaned = cleaned[ds_m.end():]

    cleaned = cleaned.strip("\n")
    return _ensure_compressed_legend(cleaned) if compressed else cleaned


def _ensure_compressed_legend(cleaned: str, *, has_py_ast: bool = False) -> str:
    has_marker = _COMPRESSED_MARKER in cleaned
    if not has_marker and not has_py_ast:
        return cleaned
    if cleaned.startswith(_COMPRESSED_LEGENDS):
        return cleaned
    if has_marker and has_py_ast:
        legend = _MIXED_COMPRESSED_LEGEND
    elif has_py_ast:
        legend = _PY_COMPRESSED_LEGEND
    else:
        legend = _COMPRESSED_LEGEND
    return f"{legend}\n\n{cleaned}"


def _partition_file_kinds(files: list[str]) -> tuple[bool, bool, bool]:
    has_py = has_kt = has_other = False
    for path in files:
        lower = path.lower()
        if lower.endswith(".py"):
            has_py = True
        elif lower.endswith((".kt", ".kts")):
            has_kt = True
        else:
            has_other = True
    return has_py, has_kt, has_other


@dataclass(slots=True)
class _RunRequest:
    args: argparse.Namespace
    mode: str
    paths: list[str]
    repo_root: Path
    git_root: Path | None
    stack: StackKind
    include_logs: bool
    logs_count: int


@dataclass(slots=True)
class _TargetSelection:
    paths: list[str] = field(default_factory=list)
    stdin_files: list[str] = field(default_factory=list)
    use_stdin: bool = False
    auto_focused_step: bool = False
    auto_focused_map: bool = False
    explicit_context: bool = False
    step_existing: list[str] = field(default_factory=list)
    read_files: list[str] = field(default_factory=list)
    sig_files: list[str] = field(default_factory=list)
    read_slices_block: str = ""
    paired_tests: list[str] = field(default_factory=list)
    available_paired_tests: list[str] = field(default_factory=list)
    step_new_files: list[str] = field(default_factory=list)
    exit_code: int | None = None


@dataclass(slots=True)
class _ModeExtras:
    deps_block: str = ""
    read_slices_block: str = ""
    new_files_block: str = ""
    available_tests_block: str = ""
    sha_block: str = ""
    project_meta_block: str = ""


def _handle_init_prompts(stack: StackKind) -> int:
    pdir = Path.home() / ".ai" / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    for m in MODES:
        dest = pdir / f"{m}.md"
        if dest.exists():
            print(f"ℹ️  Пропускаю (уже существует): {dest}")
        else:
            dest.write_text(builtin_prompt(m, stack) + "\n", encoding="utf-8")
            print(f"✅ Создан: {dest}")
    return 0


def _extract_mode_and_paths(targets: list[str]) -> tuple[str, list[str]]:
    paths = list(targets)
    if paths and paths[0] in MODES:
        return paths.pop(0), paths
    return "", paths


def _parse_run_request(argv: list[str] | None) -> _RunRequest | int:
    raw_args = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not raw_args:
        parser.print_help()
        return 0

    try:
        cleaned_args, include_logs, logs_count = _extract_logs_count(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    args = parser.parse_intermixed_args(cleaned_args)
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    git_root = find_repo_root(require_git=True)
    repo_root = git_root or Path.cwd().resolve()
    stack = detect_stack(repo_root)
    if args.init_prompts:
        return _handle_init_prompts(stack)

    mode, paths = _extract_mode_and_paths(args.targets)
    if not args.tree and not mode and not (args.overhead_report and not paths):
        print(
            "❌ Укажите режим: map | plan | code | test | audit (или --tree / --init-prompts).",
            file=sys.stderr,
        )
        parser.print_usage(sys.stderr)
        return 1

    return _RunRequest(
        args=args,
        mode=mode,
        paths=paths,
        repo_root=repo_root,
        git_root=git_root,
        stack=stack,
        include_logs=include_logs,
        logs_count=logs_count,
    )


def _relativize_or_str(resolved_path: Path, resolved_root: Path) -> str:
    if resolved_path.is_relative_to(resolved_root):
        return resolved_path.relative_to(resolved_root).as_posix()
    return str(resolved_path)


def _normalize_stdin_path(raw_p: str, cwd: Path, resolved_root: Path, repo_root: Path) -> str:
    p = Path(raw_p)
    if p.is_absolute():
        try:
            return _relativize_or_str(p.resolve(), resolved_root)
        except OSError:
            return raw_p
    for cand in (cwd / p, repo_root / p):
        try:
            rc = cand.resolve()
            if rc.exists():
                return _relativize_or_str(rc, resolved_root)
        except OSError:
            continue
    return raw_p


def _read_stdin_paths(repo_root: Path, *, allow_empty: bool = False) -> _TargetSelection | None:
    cwd = Path.cwd()
    resolved_root = repo_root.resolve()
    raw_stdin = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    if not raw_stdin:
        if allow_empty:
            return None
        print("⚠️  Из stdin не передано ни одного пути.", file=sys.stderr)
        return _TargetSelection(exit_code=1)
    normalized = [_normalize_stdin_path(raw_p, cwd, resolved_root, repo_root) for raw_p in raw_stdin]
    return _TargetSelection(stdin_files=list(dict.fromkeys(normalized)), use_stdin=True)


def _select_last_commit_target(
    repo_root: Path,
    git_root: Path | None,
    paths: list[str],
    ignore_pattern: str,
) -> _TargetSelection:
    if not git_root:
        print("❌ Флаг --last требует git-репозиторий.", file=sys.stderr)
        return _TargetSelection(exit_code=1)
    if paths:
        print("❌ Нельзя использовать --last вместе с явными путями.", file=sys.stderr)
        return _TargetSelection(exit_code=2)
    last_files = collect_last_commit_paths(repo_root, ignore_pattern)
    if not last_files:
        print("❌ В последнем коммите (HEAD) не найдено подходящих файлов.", file=sys.stderr)
        return _TargetSelection(exit_code=1)
    print(f"ℹ️  Файлы последнего коммита (HEAD): {', '.join(last_files)}", file=sys.stderr)
    return _TargetSelection(stdin_files=last_files, use_stdin=True)


def _try_autofocus_explicit_step(
    repo_root: Path,
    task_plan: TaskPlan,
    step: TaskStep,
    ignore_pattern: str,
    *,
    include_tests: bool = False,
) -> _TargetSelection | None:
    resolved = resolve_explicit_step_context(repo_root, step, ignore_pattern)
    for warning in resolved.warnings:
        print(f"⚠️  {warning}", file=sys.stderr)

    edit_files = list(resolved.edit_files)
    read_files = list(resolved.read_full_files)
    sig_files = list(resolved.sig_files)
    step_new_files = list(resolved.create_files)
    read_slices_block = format_read_slices_block(resolved.read_slices)

    already_selected = set(edit_files) | set(read_files) | set(sig_files)
    discovered_paired = [p for p in resolved.paired_tests if p not in already_selected]
    if include_tests:
        paired_tests = discovered_paired
        available_paired_tests: list[str] = []
    else:
        paired_tests = []
        available_paired_tests = discovered_paired

    focused_files = list(dict.fromkeys([*edit_files, *read_files, *sig_files, *paired_tests]))
    if not focused_files and not step_new_files and not read_slices_block:
        print(
            f"❌ В шаге {step.index}/{task_plan.total_steps} (current-task.md) [explicit] "
            "не осталось валидных файлов или срезов контекста.",
            file=sys.stderr,
        )
        return _TargetSelection(exit_code=1)

    if focused_files:
        print(
            f"ℹ️  Автофокус шага {step.index}/{task_plan.total_steps} (current-task.md) [explicit]: "
            f"{', '.join(focused_files)}",
            file=sys.stderr,
        )
    if resolved.read_slices:
        slice_labels = ", ".join(f"{sl.path}::{sl.symbol}" for sl in resolved.read_slices)
        print(f"ℹ️  Срезы шага (Read): {slice_labels}", file=sys.stderr)
    if available_paired_tests:
        print(
            f"ℹ️  Доступные парные тесты (SIG/READ): {', '.join(available_paired_tests)}",
            file=sys.stderr,
        )
    if step_new_files:
        print(f"ℹ️  Новые файлы шага (WRITE): {', '.join(step_new_files)}", file=sys.stderr)

    return _TargetSelection(
        stdin_files=focused_files,
        use_stdin=True,
        auto_focused_step=True,
        explicit_context=True,
        step_existing=edit_files,
        read_files=read_files,
        sig_files=sig_files,
        read_slices_block=read_slices_block,
        paired_tests=paired_tests,
        available_paired_tests=available_paired_tests,
        step_new_files=step_new_files,
    )


def _try_autofocus_step(
    repo_root: Path,
    task_plan: TaskPlan,
    ignore_pattern: str,
    *,
    include_tests: bool = False,
) -> _TargetSelection | None:
    step = task_plan.active_step
    if step is None:
        return None
    if step.has_explicit_context:
        return _try_autofocus_explicit_step(
            repo_root,
            task_plan,
            step,
            ignore_pattern,
            include_tests=include_tests,
        )
    step_paths = extract_step_paths(step.raw_text, repo_root, ignore_pattern=ignore_pattern)
    step_existing = list(dict.fromkeys(step_paths.existing))
    discovered_paired = [
        p
        for p in collect_paired_tests(repo_root, step_existing, ignore_pattern)
        if p not in step_existing
    ]
    if include_tests:
        paired_tests = discovered_paired
        available_paired_tests: list[str] = []
        focused_files = list(dict.fromkeys([*step_existing, *paired_tests]))
    else:
        paired_tests = []
        available_paired_tests = discovered_paired
        focused_files = list(step_existing)
    step_new_files = [p for p in step_paths.missing if p not in focused_files]
    if not focused_files and not step_new_files:
        return None
    if focused_files:
        print(
            f"ℹ️  Автофокус шага {step.index}/{task_plan.total_steps} (current-task.md): "
            f"{', '.join(focused_files)}",
            file=sys.stderr,
        )
    if available_paired_tests:
        print(
            f"ℹ️  Доступные парные тесты (SIG/READ): {', '.join(available_paired_tests)}",
            file=sys.stderr,
        )
    if step_new_files:
        print(f"ℹ️  Новые файлы шага (WRITE): {', '.join(step_new_files)}", file=sys.stderr)
    return _TargetSelection(
        stdin_files=focused_files,
        use_stdin=True,
        auto_focused_step=True,
        step_existing=step_existing,
        paired_tests=paired_tests,
        available_paired_tests=available_paired_tests,
        step_new_files=step_new_files,
    )


def _try_autofocus_map(
    repo_root: Path,
    context_map: str,
    ignore_pattern: str,
) -> _TargetSelection | None:
    map_paths = extract_step_paths(context_map, repo_root, ignore_pattern=ignore_pattern)
    focused_files = list(dict.fromkeys(map_paths.existing))
    if not focused_files:
        return None
    print(
        f"ℹ️  Автофокус карты (current-map.md): {', '.join(focused_files)}",
        file=sys.stderr,
    )
    return _TargetSelection(
        stdin_files=focused_files,
        use_stdin=True,
        auto_focused_map=True,
    )


def _pick_files_via_fzf(repo_root: Path, git_root: Path | None, mode: str) -> list[str]:
    pool = git_ls_files(git_root) if git_root else walk_repo_files(repo_root)
    prev_cwd = Path.cwd()
    try:
        if prev_cwd != repo_root:
            os.chdir(repo_root)
        return pick_with_fzf(
            pool,
            prompt=f"ai-ctx ({mode})> ",
            multi=True,
            preview_cmd=FZF_PREVIEW,
            height="75%",
        )
    finally:
        if Path.cwd() != prev_cwd:
            os.chdir(prev_cwd)


def _select_default_paths(
    repo_root: Path,
    git_root: Path | None,
    mode: str,
    ignore_pattern: str,
    *,
    use_task: bool,
    task_plan: TaskPlan | None,
    context_map: str | None = None,
    include_tests: bool = False,
) -> _TargetSelection:
    if (
        mode == "code"
        and task_plan is not None
        and task_plan.has_checklist
        and not task_plan.is_completed
    ):
        focused = _try_autofocus_step(
            repo_root,
            task_plan,
            ignore_pattern,
            include_tests=include_tests,
        )
        if focused is not None:
            return focused
    elif mode == "plan" and context_map is not None:
        focused = _try_autofocus_map(repo_root, context_map, ignore_pattern)
        if focused is not None:
            return focused

    lazy_files, lazy_src = infer_lazy_paths(
        repo_root,
        ignore_pattern,
        use_git=bool(git_root),
        use_task=use_task,
        git_runner=run_git,
    )
    use_lazy = bool(lazy_files and lazy_src and lazy_src != "git log")
    if not use_lazy and shutil.which("fzf") and sys.stdin.isatty():
        picked = _pick_files_via_fzf(repo_root, git_root, mode)
        if not picked:
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return _TargetSelection(exit_code=0)
        return _TargetSelection(stdin_files=picked, use_stdin=True)
    if lazy_files:
        print(f"ℹ️  Автовыбор файлов ({lazy_src}): {', '.join(lazy_files)}", file=sys.stderr)
        return _TargetSelection(stdin_files=lazy_files, use_stdin=True)

    print(
        "❌ Не указаны пути (и fzf не установлен для интерактивного выбора).",
        file=sys.stderr,
    )
    print(f"   Пример: ai-ctx {mode} src/   или   rg -l Foo | ai-ctx {mode}", file=sys.stderr)
    return _TargetSelection(exit_code=1)


def _resolve_targets(
    args: argparse.Namespace,
    repo_root: Path,
    git_root: Path | None,
    mode: str,
    paths: list[str],
    ignore_pattern: str,
    task_plan: TaskPlan | None,
    context_map: str | None = None,
) -> _TargetSelection:
    if args.last:
        return _select_last_commit_target(repo_root, git_root, paths, ignore_pattern)
    if paths:
        return _TargetSelection(paths=paths)
    if not sys.stdin.isatty():
        allow_empty_stdin = bool(args.clipboard or os.environ.get("AI_AGENT") == "1")
        stdin_selection = _read_stdin_paths(repo_root, allow_empty=allow_empty_stdin)
        if stdin_selection is not None:
            return stdin_selection
    if args.tree:
        return _TargetSelection(paths=["."])
    return _select_default_paths(
        repo_root,
        git_root,
        mode,
        ignore_pattern,
        use_task=not args.no_task,
        task_plan=task_plan,
        context_map=context_map,
        include_tests=bool(args.tests or args.full_tests),
    )


def _expand_dir_path(
    rc: Path,
    repo_root: Path,
    resolved_root: Path,
    ignore_pattern: str,
) -> list[str]:
    if not rc.is_relative_to(resolved_root):
        return [
            str(rc / sub_rel)
            for sub_rel in walk_repo_files(rc)
            if not is_ignored_repo_path(sub_rel, ignore_pattern)
        ]
    rel_dir = rc.relative_to(resolved_root).as_posix()
    tracked = (
        git_ls_files(repo_root, ["--", rel_dir]) if rel_dir != "." else git_ls_files(repo_root)
    )
    if tracked:
        return [f for f in tracked if not is_ignored_repo_path(f, ignore_pattern)]
    out: list[str] = []
    for sub_rel in walk_repo_files(rc):
        full_rel = sub_rel if rel_dir == "." else f"{rel_dir}/{sub_rel}"
        if not is_ignored_repo_path(full_rel, ignore_pattern):
            out.append(full_rel)
    return out


def _expand_explicit_paths(
    paths: list[str],
    repo_root: Path,
    ignore_pattern: str,
) -> tuple[list[str], int | None]:
    # repomix принимает позиционно только директории.
    # Раскрываем смешанные пути (файлы + директории) в единый список файлов
    # и отдаём через --stdin.
    resolved_root = repo_root.resolve()
    expanded: list[str] = []
    for raw in paths:
        pp = Path(raw)
        if not pp.exists():
            print(f"❌ Путь не найден: {raw}", file=sys.stderr)
            return [], 1
        cand = pp if pp.is_absolute() else (Path.cwd() / pp)
        try:
            rc = cand.resolve()
        except OSError:
            print(f"❌ Не удалось разрешить путь: {raw}", file=sys.stderr)
            return [], 1
        if rc.is_file():
            expanded.append(_relativize_or_str(rc, resolved_root))
        elif rc.is_dir():
            expanded.extend(_expand_dir_path(rc, repo_root, resolved_root, ignore_pattern))
        else:
            print(f"❌ Путь не найден: {raw}", file=sys.stderr)
            return [], 1

    deduped = list(dict.fromkeys(expanded))
    if not deduped:
        print("⚠️  Не найдено ни одного файла для упаковки.", file=sys.stderr)
        return [], 1
    return deduped, None


def _build_repomix_args(
    args: argparse.Namespace,
    mode: str,
    ignore_pattern: str,
    *,
    include_logs: bool,
    logs_count: int,
) -> tuple[list[str], bool]:
    do_compress = mode in ("map", "plan")
    if args.compress or args.compress_all:
        do_compress = True
    if args.full:
        do_compress = False

    repomix_args = ["--style", "markdown", "--ignore", ignore_pattern]
    if do_compress:
        repomix_args.append("--compress")
    if args.diff:
        repomix_args.append("--include-diffs")
    if include_logs:
        repomix_args.extend(["--include-logs", "--include-logs-count", str(logs_count)])
    if args.line_numbers:
        repomix_args.append("--output-show-line-numbers")
    return repomix_args, do_compress


def _run_repomix_tree(
    repomix_bin: str,
    repomix_args: list[str],
    repo_root: Path,
    selection: _TargetSelection,
) -> int:
    try:
        if selection.use_stdin:
            return subprocess.run(
                [repomix_bin, "--stdin", *repomix_args, "--token-count-tree", "100"],
                check=False,
                cwd=str(repo_root),
                input="\n".join(selection.stdin_files) + "\n",
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            ).returncode
        return subprocess.run(
            [repomix_bin, *repomix_args, "--token-count-tree", "100", *selection.paths],
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=60,
        ).returncode
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"❌ Ошибка запуска repomix ({exc}).", file=sys.stderr)
        return 1


def _handle_tree_mode(req: _RunRequest, repomix_bin: str | None) -> int:
    if not repomix_bin:
        print(
            "❌ repomix не найден (требуется для --tree). Установите: npm install -g repomix",
            file=sys.stderr,
        )
        return 1
    cfg = load_config(req.repo_root)
    ignore_pattern = get_repomix_ignores(req.stack, cfg.extra_excludes)
    selection = _resolve_targets(
        req.args, req.repo_root, req.git_root, req.mode, req.paths, ignore_pattern, None
    )
    if selection.exit_code is not None:
        return selection.exit_code
    repomix_args, _ = _build_repomix_args(
        req.args,
        req.mode,
        ignore_pattern,
        include_logs=req.include_logs,
        logs_count=req.logs_count,
    )
    return _run_repomix_tree(repomix_bin, repomix_args, req.repo_root, selection)


def _warn_repomix_stderr(message: str, stderr_text: str) -> None:
    print(message, file=sys.stderr)
    err = stderr_text.strip()
    if err:
        print(err, file=sys.stderr)


def _finalize_repomix_compressed(
    cleaned: str,
    stderr_text: str,
    repo_root: Path,
    ignore_pattern: str,
    stdin_files: list[str],
    *,
    line_numbers: bool,
) -> tuple[str, CompressStatus]:
    cleaned, _py_total, py_compressed, _py_other = compress_python_markdown_sections(
        cleaned, repo_root, ignore_pattern
    )
    has_py_ast = py_compressed > 0
    _has_py, has_kt, has_other = _partition_file_kinds(stdin_files)
    repomix_has_marker = _COMPRESSED_MARKER in cleaned

    if line_numbers:
        if has_kt and not repomix_has_marker:
            _warn_repomix_stderr(
                "⚠️  --line-numbers несовместим со встроенным stdlib-сжатием .kt/.kts "
                "— оставлен вывод repomix.",
                stderr_text,
            )
            cleaned = _ensure_compressed_legend(cleaned, has_py_ast=has_py_ast)
            return cleaned, "partial" if has_py_ast else "full"
        cleaned = _ensure_compressed_legend(cleaned, has_py_ast=has_py_ast)
        if has_py_ast and has_other and not repomix_has_marker:
            return cleaned, "partial"
        return cleaned, "compress"

    cleaned, _kt_total, kt_fallback, _kt_other = compress_kotlin_markdown_sections(cleaned)
    if kt_fallback > 0:
        _warn_repomix_stderr(
            "⚠️  repomix не сжал .kt/.kts — применяю встроенное stdlib-сжатие.",
            stderr_text,
        )
    cleaned = _ensure_compressed_legend(cleaned, has_py_ast=has_py_ast)
    if (has_py_ast or kt_fallback > 0) and has_other and not repomix_has_marker:
        return cleaned, "partial"
    return cleaned, "compress"


def _pack_via_repomix(
    repomix_bin: str,
    repomix_args: list[str],
    repo_root: Path,
    stdin_files: list[str],
    *,
    ignore_pattern: str,
    do_compress: bool,
) -> tuple[str, CompressStatus, int | None]:
    try:
        rm_res = subprocess.run(
            [repomix_bin, "--stdin", "--stdout", *repomix_args],
            check=False,
            cwd=str(repo_root),
            input="\n".join(stdin_files) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"❌ Ошибка запуска repomix ({exc}).", file=sys.stderr)
        return "", "full", 1

    packed = rm_res.stdout.rstrip("\n")
    if rm_res.returncode != 0 or not packed:
        err = rm_res.stderr.strip()
        if err:
            print(err, file=sys.stderr)
        print(f"❌ repomix завершился с ошибкой (код {rm_res.returncode}).", file=sys.stderr)
        return "", "full", 1

    cleaned = _strip_repomix_preamble(packed)
    if not do_compress:
        return cleaned, "full", None
    cleaned, status = _finalize_repomix_compressed(
        cleaned,
        rm_res.stderr,
        repo_root,
        ignore_pattern,
        stdin_files,
        line_numbers="--output-show-line-numbers" in repomix_args,
    )
    return cleaned, status, None


def _format_builtin_fallback_result(
    packed: str,
    *,
    has_py_ast: bool,
    has_kt_compressed: bool,
    has_other: bool,
    uncompressed_kt: bool,
    missing_flags: str,
) -> tuple[str, CompressStatus]:
    kinds: list[str] = []
    if has_py_ast:
        kinds.append("AST-скелет .py")
    if has_kt_compressed:
        kinds.append("stdlib-сжатие .kt/.kts")

    if not kinds:
        if not uncompressed_kt:
            print(
                "⚠️  repomix не найден — использую встроенный форматер "
                "(без --compress/--diff/--logs).",
                file=sys.stderr,
            )
        return packed, "full"

    desc = " + ".join(kinds)
    is_partial = has_other or uncompressed_kt
    if not uncompressed_kt:
        detail = (
            f"частичное сжатие: {desc}{missing_flags}" if has_other else f"{desc}{missing_flags}"
        )
        print(
            f"⚠️  repomix не найден — использую встроенный форматер ({detail}).",
            file=sys.stderr,
        )
    status: CompressStatus = "partial" if is_partial else "compress"
    return _ensure_compressed_legend(packed, has_py_ast=has_py_ast), status


def _pack_builtin_fallback(
    repo_root: Path,
    stdin_files: list[str],
    args: argparse.Namespace,
    *,
    ignore_pattern: str,
    include_logs: bool,
    do_compress: bool,
) -> tuple[str, CompressStatus, int | None]:
    packed = pack_files_markdown(
        repo_root,
        stdin_files,
        line_numbers=args.line_numbers,
        ignore_pattern=ignore_pattern,
    )
    if not packed:
        print("❌ Не удалось упаковать файлы.", file=sys.stderr)
        return "", "full", 1

    if not do_compress:
        if args.diff or include_logs:
            print(
                "⚠️  repomix не найден — использую встроенный форматер (без --diff/--logs).",
                file=sys.stderr,
            )
        return packed, "full", None

    packed, _py_total, py_compressed, _py_other = compress_python_markdown_sections(
        packed, repo_root, ignore_pattern
    )
    _has_py, has_kt, has_other = _partition_file_kinds(stdin_files)
    missing_flags = ", без --diff/--logs" if (args.diff or include_logs) else ""

    if args.line_numbers:
        if has_kt:
            print(
                "⚠️  repomix не найден — --line-numbers несовместим со встроенным "
                "stdlib-сжатием .kt/.kts (без --compress/--diff/--logs).",
                file=sys.stderr,
            )
        has_kt_compressed = False
        uncompressed_kt = has_kt
    else:
        packed, kt_total, _kt_fallback, _kt_other = compress_kotlin_markdown_sections(packed)
        has_kt_compressed = kt_total > 0
        uncompressed_kt = False

    result, status = _format_builtin_fallback_result(
        packed,
        has_py_ast=py_compressed > 0,
        has_kt_compressed=has_kt_compressed,
        has_other=has_other,
        uncompressed_kt=uncompressed_kt,
        missing_flags=missing_flags,
    )
    return result, status, None


def _pack_target_files(
    repomix_bin: str | None,
    repomix_args: list[str],
    repo_root: Path,
    stdin_files: list[str],
    args: argparse.Namespace,
    *,
    ignore_pattern: str,
    include_logs: bool,
    do_compress: bool,
) -> tuple[str, CompressStatus, int | None]:
    if not stdin_files:
        return "", "full", None
    if repomix_bin:
        return _pack_via_repomix(
            repomix_bin,
            repomix_args,
            repo_root,
            stdin_files,
            ignore_pattern=ignore_pattern,
            do_compress=do_compress,
        )
    return _pack_builtin_fallback(
        repo_root,
        stdin_files,
        args,
        ignore_pattern=ignore_pattern,
        include_logs=include_logs,
        do_compress=do_compress,
    )


def _build_sha_block(
    repo_root: Path,
    stdin_files: list[str],
    *,
    compress_status: CompressStatus,
) -> str:
    if compress_status != "full" or not stdin_files:
        return ""
    return format_sha_block(repo_root, stdin_files, limit=30, skip_if_over_limit=True)


def _with_repomix_compress(repomix_args: list[str], *, enabled: bool) -> list[str]:
    base = [arg for arg in repomix_args if arg != "--compress"]
    if enabled:
        base.append("--compress")
    return base


def _strip_git_context_args(repomix_args: list[str]) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(repomix_args):
        arg = repomix_args[i]
        if arg in ("--include-diffs", "--include-logs"):
            i += 1
            continue
        if arg == "--include-logs-count":
            i += 2
            continue
        result.append(arg)
        i += 1
    return result


def _split_code_compress_groups(
    files: list[str],
    selection: _TargetSelection,
    *,
    full_tests: bool,
) -> tuple[list[str], list[str]]:
    if selection.auto_focused_step:
        keep_full = set(selection.step_existing)
        if full_tests:
            keep_full.update(selection.paired_tests)
        return (
            [p for p in files if p in keep_full],
            [p for p in files if p not in keep_full],
        )
    return (
        [p for p in files if not is_test_rel_path(p)],
        [p for p in files if is_test_rel_path(p)],
    )


def _split_explicit_pack_groups(
    selection: _TargetSelection,
    *,
    full_tests: bool,
) -> tuple[list[str], list[str]]:
    keep_full = set(selection.step_existing) | set(selection.read_files)
    if full_tests:
        keep_full.update(selection.paired_tests)
    return (
        [p for p in selection.stdin_files if p in keep_full],
        [p for p in selection.stdin_files if p not in keep_full],
    )


def _split_pack_groups(
    req: _RunRequest,
    selection: _TargetSelection,
    *,
    do_compress: bool,
) -> tuple[list[str], list[str]]:
    args = req.args
    files = selection.stdin_files
    if not files:
        return [], []
    if args.full:
        return list(files), []
    if req.mode != "code" or args.compress_all:
        return ([], list(files)) if do_compress else (list(files), [])
    if selection.explicit_context:
        return _split_explicit_pack_groups(selection, full_tests=bool(args.full_tests))
    if do_compress:
        return _split_code_compress_groups(files, selection, full_tests=bool(args.full_tests))
    if (
        selection.auto_focused_step
        and selection.paired_tests
        and args.tests
        and not args.full_tests
    ):
        paired_set = set(selection.paired_tests)
        return (
            [p for p in files if p not in paired_set],
            [p for p in files if p in paired_set],
        )
    return list(files), []


def _pack_split_targets(
    repomix_bin: str | None,
    repomix_args: list[str],
    req: _RunRequest,
    full_files: list[str],
    compressed_files: list[str],
    *,
    ignore_pattern: str,
) -> tuple[str, CompressStatus, list[str], CompressStatus, int | None]:
    parts: list[str] = []
    full_status: CompressStatus = "full"
    comp_status: CompressStatus = "compress"
    if full_files:
        full_packed, full_status, err_rc = _pack_target_files(
            repomix_bin,
            _with_repomix_compress(repomix_args, enabled=False),
            req.repo_root,
            full_files,
            req.args,
            ignore_pattern=ignore_pattern,
            include_logs=req.include_logs,
            do_compress=False,
        )
        if err_rc is not None:
            return "", "full", [], "full", err_rc
        if full_packed:
            parts.append(full_packed)
    if compressed_files:
        comp_args = _with_repomix_compress(repomix_args, enabled=True)
        comp_include_logs = req.include_logs
        if full_files:
            comp_args = _strip_git_context_args(comp_args)
            comp_include_logs = False
        comp_packed, comp_status, err_rc = _pack_target_files(
            repomix_bin,
            comp_args,
            req.repo_root,
            compressed_files,
            req.args,
            ignore_pattern=ignore_pattern,
            include_logs=comp_include_logs,
            do_compress=True,
        )
        if err_rc is not None:
            return "", "full", [], "full", err_rc
        if comp_packed:
            parts.append(comp_packed)

    overall_status, sha_files, sha_status = _finalize_split_status(
        full_files, compressed_files, full_status, comp_status
    )
    return "\n\n".join(parts), overall_status, sha_files, sha_status, None


def _finalize_split_status(
    full_files: list[str],
    compressed_files: list[str],
    full_status: CompressStatus,
    comp_status: CompressStatus,
) -> tuple[CompressStatus, list[str], CompressStatus]:
    if full_files and compressed_files:
        if full_status == "full" and comp_status == "full":
            return "full", [*full_files, *compressed_files], "full"
        overall: CompressStatus = "partial" if comp_status != "full" else full_status
        return overall, full_files, full_status
    if compressed_files:
        sha_files = compressed_files if comp_status == "full" else []
        return comp_status, sha_files, comp_status
    return full_status, full_files, full_status


def _collect_write_step_seed_rels(
    repo_root: Path,
    task_plan: TaskPlan,
    selection: _TargetSelection,
    *,
    ignore_pattern: str,
) -> list[str]:
    if not selection.step_new_files or len(selection.step_existing) > 1:
        return []
    excluded = {p.replace("\\", "/") for p in selection.stdin_files}
    texts = [step.raw_text for step in reversed(task_plan.steps) if step.checked]
    if task_plan.goal:
        texts.append(task_plan.goal)
    if task_plan.constraints:
        texts.append(task_plan.constraints)
    candidates: dict[str, None] = {}
    for text in texts:
        step_paths = extract_step_paths(text, repo_root, ignore_pattern=ignore_pattern)
        for rel in step_paths.existing:
            if rel not in excluded:
                candidates[rel] = None
    if not candidates:
        return []
    if all(is_test_rel_path(p) for p in selection.step_new_files):
        return list(candidates)
    non_test = [rel for rel in candidates if not is_test_rel_path(rel)]
    return non_test or list(candidates)


def _handle_code_mode(
    repo_root: Path,
    git_root: Path | None,
    stack: StackKind,
    ignore_pattern: str,
    selection: _TargetSelection,
    task_plan: TaskPlan | None,
    *,
    sha_files: list[str],
    sha_compress_status: CompressStatus,
) -> _ModeExtras:
    deps_block = ""
    new_files_block = ""
    available_tests_block = ""
    if selection.auto_focused_step and task_plan is not None and task_plan.active_step is not None:
        if not selection.explicit_context:
            fallback_dep_rels: list[str] | None = None
            if selection.step_new_files and len(selection.step_existing) <= 1:
                fallback_dep_rels = _collect_write_step_seed_rels(
                    repo_root,
                    task_plan,
                    selection,
                    ignore_pattern=ignore_pattern,
                )
            deps_block = build_step_context_block(
                repo_root,
                selection.stdin_files,
                task_plan.active_step.raw_text,
                ignore_pattern=ignore_pattern,
                git_root=git_root,
                stack=stack,
                fallback_dep_rels=fallback_dep_rels,
            )
        if selection.step_new_files:
            new_lines = "\n".join(f"- `{p}`" for p in selection.step_new_files)
            new_files_block = f"### New files for this step (WRITE)\n{new_lines}"
        if selection.available_paired_tests:
            test_lines = "\n".join(f"- `{p}`" for p in selection.available_paired_tests)
            available_tests_block = f"### Available paired tests (use SIG/READ)\n{test_lines}"
    meta_line = build_project_meta(repo_root, stack, ignore_pattern=ignore_pattern)
    return _ModeExtras(
        deps_block=deps_block,
        read_slices_block=selection.read_slices_block,
        new_files_block=new_files_block,
        available_tests_block=available_tests_block,
        sha_block=_build_sha_block(repo_root, sha_files, compress_status=sha_compress_status),
        project_meta_block=f"### Project metadata\n{meta_line}" if meta_line else "",
    )


def _build_mode_extras(
    mode: str,
    repo_root: Path,
    git_root: Path | None,
    stack: StackKind,
    ignore_pattern: str,
    selection: _TargetSelection,
    task_plan: TaskPlan | None,
    *,
    sha_files: list[str],
    sha_compress_status: CompressStatus,
) -> _ModeExtras:
    if mode == "code":
        return _handle_code_mode(
            repo_root,
            git_root,
            stack,
            ignore_pattern,
            selection,
            task_plan,
            sha_files=sha_files,
            sha_compress_status=sha_compress_status,
        )
    if mode in ("test", "audit"):
        return _ModeExtras(
            sha_block=_build_sha_block(repo_root, sha_files, compress_status=sha_compress_status),
        )
    return _ModeExtras()


def _fetch_docs_block(
    doc_libs: list[str],
    doc_query: str,
    task_text: str,
    stack: StackKind,
) -> str:
    if not doc_libs:
        return ""
    ctx7_bin = shutil.which("ctx7")
    if not ctx7_bin:
        print("⚠️  ctx7 не найден (npm install -g ctx7) — пропускаю --doc.", file=sys.stderr)
        return ""
    q = doc_query or task_text or "API usage and examples"
    ctx_args = [ctx7_bin, "search", q]
    if stack == "python":
        ctx_args.extend(["--language", "Python"])
    elif stack == "android":
        ctx_args.extend(["--language", "Kotlin"])
    for lib in doc_libs:
        ctx_args.extend(["--library", lib])
    print(f"📚 Получаю доки через ctx7 ({' '.join(doc_libs)})...", file=sys.stderr)
    try:
        doc_res = subprocess.run(
            ctx_args,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        doc_raw = doc_res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        doc_raw = ""
    if doc_raw:
        return (
            f"### Documentation (Context7: {' '.join(doc_libs)})\n"
            f"{doc_raw[:6000]}"
        )
    print("⚠️  ctx7 не вернул документацию — продолжаю без неё.", file=sys.stderr)
    return ""


def _load_mode_prompt(
    repo_root: Path,
    mode: str,
    stack: StackKind,
    *,
    no_prompt: bool,
    fast: bool,
) -> str:
    if no_prompt:
        return ""
    proj_prompt = repo_root / ".ai" / "prompts" / f"{mode}.md"
    if proj_prompt.is_file():
        return proj_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
    user_prompt = Path.home() / ".ai" / "prompts" / f"{mode}.md"
    if user_prompt.is_file():
        return user_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
    return builtin_prompt(mode, stack, fast=fast)


def _build_map_file_block(
    mode: str,
    context_map: str | None,
    *,
    no_map: bool,
) -> str:
    if no_map or mode != "plan" or not context_map:
        return ""
    text = context_map.lstrip("\ufeff").strip()
    return f"### Exploration map (.ai/current-map.md)\n{text}" if text else ""


def _build_task_file_block(
    repo_root: Path,
    mode: str,
    task_plan: TaskPlan | None,
    *,
    no_task: bool,
) -> str:
    if no_task or mode == "map":
        return ""
    if mode == "code" and task_plan is not None and task_plan.has_checklist:
        rendered = render_active_step(task_plan)
        return f"### Current task (.ai/current-task.md)\n{rendered}" if rendered else ""
    tc = read_current_task(repo_root, errors="replace")
    return f"### Current task (.ai/current-task.md)\n{tc}" if tc else ""


def _assemble_output(
    *,
    prompt: str,
    packed: str,
    extras: _ModeExtras,
    docs_block: str,
    map_file_block: str = "",
    task_file_block: str,
    task_query: str,
) -> str:
    raw_sections = [
        prompt,
        extras.project_meta_block,
        docs_block,
        packed,
        extras.read_slices_block,
        extras.deps_block,
        extras.sha_block,
        extras.new_files_block,
        extras.available_tests_block,
        map_file_block,
        task_file_block,
        f"### User request\n{task_query}" if task_query else "",
    ]
    return "\n\n".join(s for s in raw_sections if s)


@dataclass(slots=True)
class _SectionScanState:
    sections: list[tuple[str, int]] = field(default_factory=list)
    current_path: str | None = None
    current_chars: int = 0
    fence_char: str = ""
    fence_len: int = 0

    def flush(self) -> None:
        if self.current_path is not None:
            self.sections.append((self.current_path, self.current_chars))
            self.current_path = None
            self.current_chars = 0

    def add_chars(self, count: int) -> None:
        if self.current_path is not None:
            self.current_chars += count

    def step(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if self.fence_char:
            self.add_chars(len(raw_line))
            if _is_closing_fence(line, self.fence_char, self.fence_len):
                self.fence_char = ""
                self.fence_len = 0
            return
        header_m = _FILE_HEADER_RE.match(line)
        if header_m is not None:
            self.flush()
            self.current_path = header_m.group(1)
            self.current_chars = len(raw_line)
            return
        if line.startswith("# "):
            self.flush()
            return
        self.add_chars(len(raw_line))
        fence_m = _OPEN_FENCE_RE.match(line)
        if fence_m is not None:
            fence = fence_m.group(1)
            self.fence_char = fence[0]
            self.fence_len = len(fence)


def _extract_packed_file_sections(packed: str) -> list[tuple[str, int]]:
    """Extract (path, char_count) pairs for `## File:` sections outside code fences."""
    if not packed:
        return []
    state = _SectionScanState()
    for raw_line in packed.splitlines(keepends=True):
        state.step(raw_line)
    state.flush()
    return state.sections


def _format_top_files_stderr(packed: str, total_chars: int, limit: int = 3) -> str:
    """Format top packed files by token estimate and share of total output chars."""
    if not packed or total_chars <= 0 or limit <= 0:
        return ""
    sections = _extract_packed_file_sections(packed)
    if not sections:
        return ""

    totals: dict[str, int] = {}
    for path, chars in sections:
        totals[path] = totals.get(path, 0) + chars

    top = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:limit]
    parts: list[str] = []
    for path, chars in top:
        tokens = estimate_tokens("x" * chars)
        tok_str = f"~{tokens / 1000:.1f}k tok" if tokens >= 1000 else f"~{tokens} tok"
        pct = round(chars * 100 / total_chars)
        parts.append(f"{path} {tok_str} ({pct}%)")
    return f"ℹ️  Крупнейшие файлы: {', '.join(parts)}"


@dataclass(frozen=True, slots=True)
class _PromptOverhead:
    intro: int
    output_rules: int
    patch_write: int
    request_proto: int
    total: int


_PATCH_WRITE_BLOCK_RE = re.compile(
    r"(?ms)(?:^FILE:[^\n]*\n.*?\n>>>>>>> REPLACE[ \t]*$|^WRITE:[^\n]*\n.*?\n>>>>>>> END[ \t]*$"
    r"|^MOVE:[^\n]*$|^DELETE:[^\n]*$)"
)
_REQUEST_BLOCK_RE = re.compile(
    rf"(?ms)^{re.escape(REQUEST_START_MARKER)}\n.*?\n{re.escape(REQUEST_END_MARKER)}[ \t]*$"
)


def _tokens(text: str) -> int:
    return estimate_tokens(normalize_newlines(text)) if text else 0


def _measure_prompt_overhead(prompt: str) -> _PromptOverhead:
    norm = normalize_newlines(prompt)
    if not norm.strip():
        return _PromptOverhead(intro=0, output_rules=0, patch_write=0, request_proto=0, total=0)

    total = estimate_tokens(norm)
    proto_idx = norm.find(PROTOCOL_REQUEST_INSTRUCTIONS)
    if proto_idx != -1:
        head = norm[:proto_idx].rstrip("\n")
        request_proto_text = norm[proto_idx:].strip("\n")
    else:
        req_m = _REQUEST_BLOCK_RE.search(norm)
        if req_m is not None:
            head = (norm[:req_m.start()] + norm[req_m.end():]).strip("\n")
            request_proto_text = req_m.group(0).strip("\n")
        else:
            head = norm.strip("\n")
            request_proto_text = ""

    marker_m = re.search(rf"(?m)^{re.escape(PROMPT_OUTPUT_MARKER)}[ \t]*$", head)
    if marker_m is not None:
        intro_text = head[:marker_m.start()].strip("\n")
        rules_and_patch = head[marker_m.start():].strip("\n")
    else:
        intro_text = head
        rules_and_patch = ""

    patch_blocks = _PATCH_WRITE_BLOCK_RE.findall(rules_and_patch)
    patch_write_text = "\n\n".join(patch_blocks)
    output_rules_text = re.sub(
        r"\n{3,}",
        "\n\n",
        _PATCH_WRITE_BLOCK_RE.sub("", rules_and_patch),
    ).strip("\n")

    return _PromptOverhead(
        intro=_tokens(intro_text),
        output_rules=_tokens(output_rules_text),
        patch_write=_tokens(patch_write_text),
        request_proto=_tokens(request_proto_text),
        total=total,
    )


def _format_overhead_table(stack: StackKind, *, fast: bool = False) -> str:
    lines = [
        f"Prompt overhead report (stack: {stack}):",
        "mode   | total | intro | output_rules | patch_write | request_proto",
        "-------+-------+-------+--------------+-------------+--------------",
    ]
    for mode in MODES:
        oh = _measure_prompt_overhead(builtin_prompt(mode, stack, fast=fast))
        lines.append(
            f"{mode:<6} | {oh.total:>5} | {oh.intro:>5} | "
            f"{oh.output_rules:>12} | {oh.patch_write:>11} | {oh.request_proto:>13}"
        )
    return "\n".join(lines)


def _format_overhead_report(
    *,
    mode: str,
    prompt: str,
    packed: str,
    extras_text: str = "",
) -> str:
    oh = _measure_prompt_overhead(prompt)
    files_tok = _tokens(packed)
    extras_tok = _tokens(extras_text)
    total_tok = oh.total + files_tok + extras_tok
    share = (oh.total * 100.0 / total_tok) if total_tok > 0 else 0.0
    return (
        f"ℹ️  Overhead ({mode}): "
        f"prompt {oh.total} tok ({share:.1f}% "
        f"[intro={oh.intro}, output_rules={oh.output_rules}, "
        f"patch_write={oh.patch_write}, request_proto={oh.request_proto}]), "
        f"files {files_tok} tok, extras {extras_tok} tok (total {total_tok} tok)"
    )


def _maybe_print_overhead_report(
    *,
    enabled: bool,
    mode: str,
    prompt: str,
    packed: str,
    extras: _ModeExtras,
    docs_block: str,
    map_file_block: str,
    task_file_block: str,
    task_query: str,
) -> None:
    if not enabled:
        return
    extras_text = "\n\n".join(
        s
        for s in (
            extras.project_meta_block,
            docs_block,
            extras.read_slices_block,
            extras.deps_block,
            extras.sha_block,
            extras.new_files_block,
            extras.available_tests_block,
            map_file_block,
            task_file_block,
            f"### User request\n{task_query}" if task_query else "",
        )
        if s
    )
    print(
        _format_overhead_report(
            mode=mode,
            prompt=prompt,
            packed=packed,
            extras_text=extras_text,
        ),
        file=sys.stderr,
    )


def _format_summary_line(
    mode: str,
    *,
    compress_status: CompressStatus,
    is_last: bool,
    auto_focused_step: bool,
    auto_focused_map: bool = False,
    use_stdin: bool,
    has_docs: bool,
    output_len: int,
) -> str:
    flags = [mode, compress_status]
    if is_last:
        flags.append("last")
    elif auto_focused_step:
        flags.append("task-focus")
    elif auto_focused_map:
        flags.append("map-focus")
    elif use_stdin:
        flags.append("stdin/fzf")
    if has_docs:
        flags.append("docs")
    return f"✅ [{' | '.join(flags)}] Скопировано! Символов: {output_len}"


def _emit_packed_context(
    req: _RunRequest,
    *,
    repomix_bin: str | None,
    repomix_args: list[str],
    ignore_pattern: str,
    max_tokens: int,
    task_plan: TaskPlan | None,
    context_map: str | None,
    selection: _TargetSelection,
    do_compress: bool,
) -> int:
    args = req.args
    if not selection.use_stdin:
        expanded, err_rc = _expand_explicit_paths(selection.paths, req.repo_root, ignore_pattern)
        if err_rc is not None:
            return err_rc
        selection.stdin_files = expanded
        selection.use_stdin = True

    full_files, compressed_files = _split_pack_groups(req, selection, do_compress=do_compress)
    packed, compress_status, sha_files, sha_status, err_rc = _pack_split_targets(
        repomix_bin,
        repomix_args,
        req,
        full_files,
        compressed_files,
        ignore_pattern=ignore_pattern,
    )
    if err_rc is not None:
        return err_rc

    if selection.explicit_context:
        edit_set = set(selection.step_existing)
        sha_files = [p for p in sha_files if p in edit_set]

    extras = _build_mode_extras(
        req.mode,
        req.repo_root,
        req.git_root,
        req.stack,
        ignore_pattern,
        selection,
        task_plan,
        sha_files=sha_files,
        sha_compress_status=sha_status,
    )
    secret_target = "\n\n".join(
        part for part in (packed, extras.deps_block, extras.read_slices_block) if part
    )
    if secret_target and not check_secrets(secret_target, allow_secrets=args.allow_secrets):
        return 2

    return _emit_assembled_context(
        req,
        packed=packed,
        extras=extras,
        compress_status=compress_status,
        selection=selection,
        task_plan=task_plan,
        context_map=context_map,
        max_tokens=max_tokens,
    )


def _emit_assembled_context(
    req: _RunRequest,
    *,
    packed: str,
    extras: _ModeExtras,
    compress_status: CompressStatus,
    selection: _TargetSelection,
    task_plan: TaskPlan | None,
    context_map: str | None,
    max_tokens: int,
) -> int:
    args = req.args
    docs_block = _fetch_docs_block(args.doc_libs, args.doc_query, args.task, req.stack)
    prompt = _load_mode_prompt(
        req.repo_root, req.mode, req.stack, no_prompt=args.no_prompt, fast=args.fast
    )
    map_file_block = _build_map_file_block(req.mode, context_map, no_map=args.no_map)
    task_file_block = _build_task_file_block(
        req.repo_root, req.mode, task_plan, no_task=args.no_task
    )
    task_query = args.task.strip()
    output = _assemble_output(
        prompt=prompt,
        packed=packed,
        extras=extras,
        docs_block=docs_block,
        map_file_block=map_file_block,
        task_file_block=task_file_block,
        task_query=task_query,
    )
    _maybe_print_overhead_report(
        enabled=args.overhead_report,
        mode=req.mode,
        prompt=prompt,
        packed=packed,
        extras=extras,
        docs_block=docs_block,
        map_file_block=map_file_block,
        task_file_block=task_file_block,
        task_query=task_query,
    )
    summary = _format_summary_line(
        req.mode,
        compress_status=compress_status,
        is_last=args.last,
        auto_focused_step=selection.auto_focused_step,
        auto_focused_map=selection.auto_focused_map,
        use_stdin=selection.use_stdin,
        has_docs=bool(args.doc_libs),
        output_len=len(output),
    )
    rc = _dispatch_context_output(
        args,
        mode=req.mode,
        packed=packed,
        output=output,
        summary=summary,
        max_tokens=max_tokens,
    )
    if rc == 0:
        record_ctx_event(
            req.repo_root,
            tokens=estimate_tokens(output),
            mode=req.mode,
            target_count=len(selection.stdin_files),
            has_task=bool(task_file_block),
            has_map=bool(map_file_block),
            max_tokens=max_tokens,
            extra={"compress": compress_status},
        )
    return rc


def _dispatch_context_output(
    args: argparse.Namespace,
    *,
    mode: str,
    packed: str,
    output: str,
    summary: str,
    max_tokens: int,
) -> int:
    large_hint = f"Совет: 'ai-ctx {mode} --compress' или 'ai-ctx --tree <путь>'."
    if (args.clipboard and not args.stdout) or not should_use_stdout(args.stdout):
        top_files_line = _format_top_files_stderr(packed, len(output))
        if top_files_line:
            print(top_files_line, file=sys.stderr)
    if args.clipboard and not args.stdout:
        return _emit_to_clipboard(
            output,
            max_tokens=max_tokens,
            summary_line=summary,
            large_hint=large_hint,
        )
    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint=large_hint,
    )


def _emit_to_clipboard(
    output: str,
    *,
    max_tokens: int,
    summary_line: str,
    large_hint: str,
) -> int:
    tokens = estimate_tokens(output)
    if tokens > max_tokens:
        hint = f" {large_hint}" if large_hint else ""
        print(
            f"⚠️  Большой контекст: ~{tokens} токенов (лимит {max_tokens}).{hint}",
            file=sys.stderr,
        )
    if write_clipboard(output):
        if summary_line:
            print(f"{summary_line} (~{tokens} токенов)")
        else:
            print(f"✅ Скопировано! (~{tokens} токенов)")
        return 0
    print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
    sys.stdout.write(output if output.endswith("\n") else output + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    req = _parse_run_request(argv)
    if isinstance(req, int):
        return req

    if req.args.overhead_report and not req.mode and not req.args.tree:
        print(_format_overhead_table(req.stack, fast=req.args.fast))
        return 0

    repomix_bin = shutil.which("repomix")
    if req.args.tree:
        return _handle_tree_mode(req, repomix_bin)

    cfg = load_config(req.repo_root)
    max_tokens = cfg.max_tokens_ctx if req.args.max_tokens is None else req.args.max_tokens
    ignore_pattern = get_repomix_ignores(req.stack, cfg.extra_excludes)
    task_plan = None if (req.args.no_task or req.mode == "map") else load_task_plan(req.repo_root)
    context_map = (
        None if (req.args.no_map or req.mode != "plan") else load_context_map(req.repo_root)
    )
    selection = _resolve_targets(
        req.args,
        req.repo_root,
        req.git_root,
        req.mode,
        req.paths,
        ignore_pattern,
        task_plan,
        context_map,
    )
    if selection.exit_code is not None:
        return selection.exit_code

    repomix_args, do_compress = _build_repomix_args(
        req.args,
        req.mode,
        ignore_pattern,
        include_logs=req.include_logs,
        logs_count=req.logs_count,
    )
    return _emit_packed_context(
        req,
        repomix_bin=repomix_bin,
        repomix_args=repomix_args,
        ignore_pattern=ignore_pattern,
        max_tokens=max_tokens,
        task_plan=task_plan,
        context_map=context_map,
        selection=selection,
        do_compress=do_compress,
    )


if __name__ == "__main__":
    sys.exit(main())
