from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ai_kit.core.cli_io import estimate_tokens, should_use_stdout
from ai_kit.core.clipboard import (
    confirm_step_notification,
    notify_user,
    read_clipboard,
    write_clipboard,
)
from ai_kit.core.contracts import (
    PATCH_REJECT_MARKER,
    fence_for_text,
    is_patch_payload,
    is_request_payload,
    normalize_newlines,
)
from ai_kit.core.ctx_builder import collect_paired_tests
from ai_kit.core.git_repo import safe_resolve_repo_path
from ai_kit.core.patcher import PatchFailure, PatchOp, apply_patch_text, parse_patch_ops
from ai_kit.core.request import execute_request_text, parse_request_ops
from ai_kit.core.task_plan import (
    MAP_FILE_REL,
    TASK_FILE_REL,
    TaskStep,
    extract_step_paths,
    load_task_plan,
    mark_plan_step_done,
)
from ai_kit.core.telemetry import (
    classify_patch_failure,
    parse_request_manifest_stats,
    record_patch_event,
    record_request_event,
    record_verify_event,
)
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin
from ai_kit.core.undo import _snapshot_sha_lines, _sync_undo_snapshot_shas, create_undo_snapshot
from ai_kit.core.verify_output import (
    _is_verify_skip_allowed,
    check_python_syntax,
    collect_snapshot_files,
    collect_snapshot_removed_files,
    compact_verify_error,
    should_skip_verify_for_snapshot,
    write_last_test_log,
)

_MAX_VERIFY_ERROR_LINES = 75
_MAX_REJECT_ERROR_LINES = 60
_MAX_FAST_VERIFY_FILES = 3
_MAX_VERIFY_FAILURES_STOP = 2
_PYTEST_EXIT_NO_TESTS = 5
_WATCH_CONFIRM_TIMEOUT_SEC = 10
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SHARED_OR_CONFIG_NAMES = frozenset(
    {
        "__init__.py",
        "conftest.py",
        "contracts.py",
        "config.py",
        "settings.py",
        "pyproject.toml",
        "config.toml",
        "setup.py",
        "setup.cfg",
        "pytest.ini",
        "tox.ini",
        "ruff.toml",
        ".ruff.toml",
        "mypy.ini",
        ".mypy.ini",
        "complexipy.toml",
        ".complexipy.toml",
        ".flake8",
        ".coveragerc",
        "package.json",
        "tsconfig.json",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradle.properties",
        "makefile",
    }
)
_SHARED_OR_CONFIG_SUFFIXES = frozenset({".toml", ".ini", ".cfg", ".yaml", ".yml"})
_SHARED_OR_CONFIG_DIR_PARTS = frozenset({"shared", "common", "config", "configs", ".github"})
_UNSAFE_VERIFY_PREFIXES = frozenset(
    {"cd", "export", "source", ".", "set", "eval", "call", "pushd"}
)
_SHELL_META_CHARS = frozenset({"|", ";", "(", ")", "`"})
_COMPLEX_UNQUOTED_CHARS = frozenset({"<", ">", "$", "*", "?"})
_SHELL_SPLIT_RE = re.compile(r"&&|\|\||[|;\n\r()]")
_ESCAPABLE_CHARS = frozenset({"&", "|", ";", "(", ")", '"', "'", "\\", "`", "$"})
_DQUOTE_ESCAPABLE_CHARS = frozenset({'"', "\\", "$", "`"})
_PYTEST_VALUE_FLAGS = frozenset(
    {
        "-c",
        "-o",
        "-p",
        "-W",
        "-n",
        "--tb",
        "--maxfail",
        "--capture",
        "--color",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--junitxml",
        "--override-ini",
        "--import-mode",
        "--assert",
        "--durations",
        "--durations-min",
        "--log-level",
        "--log-cli-level",
        "--dist",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--timeout",
    }
)
_PYTEST_INCOMPATIBLE_FLAGS = frozenset(
    {
        "--keyword",
        "--testmon",
        "--no-testmon",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
        "--nf",
        "--new-first",
        "--sw",
        "--stepwise",
        "--co",
        "--collect-only",
        "--version",
        "--help",
        "--fixtures",
        "--markers",
        "--cov-fail-under",
    }
)
_RUFF_CHECK_VALUE_FLAGS = frozenset(
    {
        "--config",
        "--select",
        "--extend-select",
        "--ignore",
        "--extend-ignore",
        "--per-file-ignores",
        "--extend-per-file-ignores",
        "--exclude",
        "--extend-exclude",
        "--target-version",
        "--line-length",
        "--output-format",
        "--format",
        "--cache-dir",
        "--stdin-filename",
        "--output-file",
        "-o",
    }
)
_RUFF_CHECK_SKIP_FLAGS = frozenset({"--stdin-filename", "--watch", "-w"})
_RUFF_AUTOFIX_VALUE_FLAGS = frozenset(
    {
        "--config",
        "--select",
        "--extend-select",
        "--ignore",
        "--extend-ignore",
        "--per-file-ignores",
        "--extend-per-file-ignores",
        "--exclude",
        "--extend-exclude",
        "--target-version",
        "--line-length",
        "--cache-dir",
    }
)
_RUFF_AUTOFIX_BOOL_FLAGS = frozenset(
    {
        "--isolated",
        "--preview",
        "--no-preview",
        "--respect-gitignore",
        "--no-respect-gitignore",
        "--force-exclude",
        "--no-force-exclude",
        "--unsafe-fixes",
        "--no-unsafe-fixes",
    }
)
_RUFF_AUTOFIX_DISABLE_FLAGS = frozenset({"--no-fix", "--diff"})
_MYPY_VALUE_FLAGS = frozenset(
    {
        "--config-file",
        "--python-version",
        "--python-executable",
        "--platform",
        "--mypy-path",
        "--cache-dir",
        "--follow-imports",
        "--exclude",
        "--untyped-calls-exclude",
        "--deprecated-calls-exclude",
        "--enable-error-code",
        "--disable-error-code",
        "--custom-typeshed-dir",
        "--custom-partial-package-dir",
        "--custom-typing-module",
        "--num-workers",
        "--soft-error-limit",
        "--always-true",
        "--always-false",
        "--enable-incomplete-feature",
        "--junit-xml",
        "--html-report",
        "--txt-report",
        "--xml-report",
        "--cobertura-xml-report",
        "--any-exprs-report",
        "--linecount-report",
        "--linecoverage-report",
        "--lineprecision-report",
        "--output",
    }
)
_MYPY_SKIP_FLAGS = frozenset(
    {
        "-m",
        "--module",
        "-p",
        "--package",
        "-c",
        "--command",
        "--shadow-file",
        "--exclude",
        "-h",
        "--help",
        "-V",
        "--version",
        "--install-types",
    }
)
_COMPLEXIPY_VALUE_FLAGS = frozenset(
    {
        "--max-complexity-allowed",
        "--exclude",
        "--select",
        "--ignore",
        "--color",
        "--sort",
        "--top",
        "--output-format",
        "--output",
        "--cache-dir",
        "--diff",
        "--diff-only",
        "--config",
        "--explain",
    }
)
_COMPLEXIPY_SKIP_FLAGS = frozenset(
    {
        "lsp",
        "--version",
        "--help",
        "--explain",
        "--fix",
        "--dry-run",
        "--snapshot-create",
        "--diff",
        "--diff-only",
        "--staged",
    }
)
_KNOWN_VERIFY_TOOLS = frozenset(
    {
        "pytest",
        "ruff",
        "mypy",
        "lint-imports",
        "deptry",
        "complexipy",
        "pyscn",
        "ast.parse",
    }
)
_PYTHON_BIN_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|py)$")
_VERIFY_TOOL_RUNNERS = frozenset({"uv", "poetry", "pdm", "rye", "hatch", "pipenv"})
_RUNNER_VALUE_FLAGS = frozenset(
    {
        "-C",
        "-p",
        "--directory",
        "--env",
        "--env-file",
        "--extra",
        "--group",
        "--no-group",
        "--only-group",
        "--package",
        "--project",
        "--python",
        "--with",
        "--with-editable",
        "--with-requirements",
    }
)
_PYTHON_VALUE_FLAGS = frozenset({"-W", "-X"})
_PYTEST_FAILED_NODE_RE = re.compile(r"(?m)^\s*(FAILED|ERROR)\s+(?:collecting\s+)?([^\s]+)")
_RUFF_CODE_RE = re.compile(
    r"(?m)(?:^|:\d+:\d+:\s+|^[^\n:]+:\d+:\s+)([A-Z]{1,5}\d{3,4}|invalid-syntax)\b"
)
_MYPY_CODE_RE = re.compile(r"(?m)(?:error|warning):\s+.*\[([a-z][a-z0-9-]*)\]\s*$")
_DEPTRY_CODE_RE = re.compile(r"\b(DEP\d{3})\b")
_TRAILING_LINE_COL_RE = re.compile(r":\d+(?::\d+)?$")

AutoDiffRunner = Callable[[Path, str], int]
NextStepCtxRunner = Callable[[Path], int]

__all__ = [
    "AutoDiffRunner",
    "NextStepCtxRunner",
    "_extract_verify_failure_signature",
    "_handle_request",
    "_invoke_verify",
    "_invoke_verify_with_gate",
    "_maybe_handle_step_done",
    "_patch_touches_task_file",
    "_watch_loop",
    "format_patch_reject_feedback",
    "format_verify_feedback",
    "run_verify",
    "run_verify_headless",
]


@dataclass(slots=True)
class _WatchCtx:
    repo_root: Path
    args: argparse.Namespace
    verify_cmd: str | Sequence[str] | None
    max_req_tokens: int
    auto_diff_mode: str
    auto_diff_runner: AutoDiffRunner | None
    last_hash: str
    full_verify: bool = False
    verify_two_tier: bool = False
    next_step_ctx_runner: NextStepCtxRunner | None = None
    verify_fail_step_key: str = ""
    verify_fail_count: int = 0
    verify_fail_counts: dict[str, int] = field(default_factory=dict)


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _collect_reject_sha_lines(errors: list[PatchFailure]) -> list[str]:
    if any(err.is_security for err in errors):
        return []
    seen: set[str] = set()
    lines: list[str] = []
    for err in errors:
        if err.rel_path and err.actual_sha and err.rel_path not in seen:
            seen.add(err.rel_path)
            lines.append(f"- `{err.rel_path}` `[sha:{err.actual_sha}]`")
    return lines


def format_patch_reject_feedback(errors: list[PatchFailure]) -> str:
    has_security = any(err.is_security for err in errors)
    sha_lines = _collect_reject_sha_lines(errors)
    detail_lines: list[str] = []
    for err in errors:
        prefix = f"[{err.idx}] " if err.idx > 0 else ""
        detail_lines.append(f"{prefix}{err.reason}")
        if not has_security and err.hint:
            detail_lines.extend(err.hint.splitlines())
    if not detail_lines:
        detail_lines.append("Патч отклонён.")
    if len(detail_lines) > _MAX_REJECT_ERROR_LINES:
        omitted = len(detail_lines) - _MAX_REJECT_ERROR_LINES
        detail_lines = [*detail_lines[:_MAX_REJECT_ERROR_LINES], f"... (+{omitted} строк)"]
    body = "\n".join(detail_lines)
    fence = fence_for_text(body)
    sha_section = (
        "Актуальные [sha:] затронутых файлов:\n" + "\n".join(sha_lines) + "\n"
        if sha_lines
        else ""
    )
    return (
        f"{PATCH_REJECT_MARKER}\n"
        "Патч отклонён при применении.\n"
        f"{sha_section}"
        "Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE, WRITE, MOVE или DELETE "
        "внутри блока ```text (или ````text, если внутри есть ```):\n"
        f"{fence}text\n{body}\n{fence}\n"
    )


_format_patch_reject_feedback = format_patch_reject_feedback


def _send_patch_reject_feedback(errors: list[PatchFailure]) -> bool:
    feedback = format_patch_reject_feedback(errors)
    if not write_clipboard(feedback):
        return False
    print(
        "📋 Причина отказа патча скопирована в буфер — вставьте в чат (Ctrl+V).",
        file=sys.stderr,
    )
    return True


def format_verify_feedback(
    cmd_label: str,
    returncode: int,
    short_err: str,
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    verify_attempt: int = 0,
) -> str:
    fence = fence_for_text(short_err)
    sha_lines = _snapshot_sha_lines(repo_root, undo_snapshot)
    sha_section = (
        "Актуальные [sha:] затронутых файлов:\n" + "\n".join(sha_lines) + "\n"
        if sha_lines
        else ""
    )
    stop_section = (
        f"🛑 СТОП-СИГНАЛ (попытка {verify_attempt} подряд без успеха): "
        "не делай слепые правки — перепроверь корневую причину ошибки "
        "и при нехватке контекста запроси нужные файлы через REQUEST.\n"
        if verify_attempt >= _MAX_VERIFY_FAILURES_STOP
        else ""
    )
    return (
        f"После применения патча проверка `{cmd_label}` упала (exit {returncode}).\n"
        f"{stop_section}"
        f"{sha_section}"
        "Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE, WRITE, MOVE или DELETE "
        "внутри блока ```text (или ````text, если внутри есть ```):\n"
        f"{fence}text\n{short_err}\n{fence}\n"
    )


def _send_verify_feedback(
    cmd_label: str,
    returncode: int,
    short_err: str,
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    verify_attempt: int = 0,
) -> None:
    feedback = format_verify_feedback(
        cmd_label,
        returncode,
        short_err,
        repo_root,
        undo_snapshot,
        verify_attempt=verify_attempt,
    )
    write_clipboard(feedback)
    print("📋 Сжатый лог ошибки скопирован в буфер — вставьте в чат (Ctrl+V).", file=sys.stderr)


def _dispatch_verify_feedback(
    cmd_label: str,
    returncode: int,
    short_err: str,
    repo_root: Path,
    undo_snapshot: Path | None,
    *,
    verify_attempt: int = 0,
    send_clipboard: bool = True,
) -> str:
    if send_clipboard:
        _send_verify_feedback(
            cmd_label,
            returncode,
            short_err,
            repo_root,
            undo_snapshot,
            verify_attempt=verify_attempt,
        )
        return ""
    return format_verify_feedback(
        cmd_label,
        returncode,
        short_err,
        repo_root,
        undo_snapshot,
        verify_attempt=verify_attempt,
    )


def _is_shared_or_config_path(rel_posix: str) -> bool:
    posix = PurePosixPath(rel_posix.replace("\\", "/"))
    parts_lower = tuple(part.casefold() for part in posix.parts)
    if not parts_lower:
        return False
    name_lower = parts_lower[-1]
    if name_lower in _SHARED_OR_CONFIG_NAMES:
        return True
    if name_lower.startswith("requirements") and name_lower.endswith(".txt"):
        return True
    if posix.suffix.casefold() in _SHARED_OR_CONFIG_SUFFIXES:
        return True
    return any(part in _SHARED_OR_CONFIG_DIR_PARTS for part in parts_lower[:-1])


def _is_python_test_path(rel_posix: str) -> bool:
    posix = PurePosixPath(rel_posix.replace("\\", "/"))
    if posix.suffix.casefold() != ".py":
        return False
    name_lower = posix.name.casefold()
    return name_lower.startswith("test_") or posix.stem.casefold().endswith("_test")


def _collect_fast_test_targets(repo_root: Path, changed_py: list[str]) -> tuple[list[str], bool]:
    changed_tests = [rel for rel in changed_py if _is_python_test_path(rel)]
    non_test_py = [rel for rel in changed_py if not _is_python_test_path(rel)]
    if not non_test_py:
        return changed_tests, bool(changed_tests)
    paired_all: list[str] = []
    for rel in non_test_py:
        paired_for_file = [
            cand
            for cand in collect_paired_tests(repo_root, [rel])
            if PurePosixPath(cand).suffix.casefold() == ".py"
        ]
        if not paired_for_file:
            return [], False
        paired_all.extend(paired_for_file)
    targets = list(dict.fromkeys([*changed_tests, *paired_all]))
    return targets, bool(targets)


def _completed_step_py_paths(
    step: TaskStep, repo_root: Path, repo_root_resolved: Path
) -> list[str]:
    candidates = (
        _resolve_existing_changed_py(
            repo_root_resolved, (*step.edit_paths, *step.create_paths)
        )
        if step.has_explicit_context
        else extract_step_paths(f"{step.title}\n{step.body}", repo_root).existing
    )
    return [
        rel
        for rel in candidates
        if PurePosixPath(rel.replace("\\", "/")).suffix.casefold() == ".py"
    ]


def _collect_completed_step_test_targets(repo_root: Path) -> list[str]:
    plan = load_task_plan(repo_root)
    if plan is None or not plan.has_checklist:
        return []
    repo_root_resolved = repo_root.resolve()
    test_files: list[str] = []
    module_files: list[str] = []
    for step in plan.steps:
        if not step.checked:
            continue
        for rel in _completed_step_py_paths(step, repo_root, repo_root_resolved):
            if _is_python_test_path(rel):
                test_files.append(rel)
            else:
                module_files.append(rel)
    unique_modules = list(dict.fromkeys(module_files))
    paired = (
        [
            cand
            for cand in collect_paired_tests(repo_root, unique_modules)
            if PurePosixPath(cand.replace("\\", "/")).suffix.casefold() == ".py"
        ]
        if unique_modules
        else []
    )
    return list(dict.fromkeys([*test_files, *paired]))


def _has_pytest_testmon_for_cmd(repo_root: Path, pytest_prefix: Sequence[str]) -> bool:
    if not pytest_prefix:
        return False
    try:
        res = subprocess.run(
            [*pytest_prefix, "--help"],
            check=False,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return res.returncode == 0 and "--testmon" in res.stdout


def _has_pytest_testmon(repo_root: Path, pytest_exe: str | None) -> bool:
    return _has_pytest_testmon_for_cmd(repo_root, [pytest_exe] if pytest_exe else [])


def _is_final_or_missing_plan(repo_root: Path) -> tuple[bool, str]:
    plan = load_task_plan(repo_root)
    if plan is None:
        return True, "нет .ai/current-task.md"
    if not plan.has_checklist:
        return True, "в плане нет чеклиста"
    if sum(1 for step in plan.steps if not step.checked) <= 1:
        return True, "финальный шаг плана"
    return False, ""


def _has_non_py_code_file(files: list[str]) -> bool:
    return any(
        PurePosixPath(rel.replace("\\", "/")).suffix.casefold() != ".py"
        and not _is_verify_skip_allowed(rel)
        for rel in files
    )


def _escalate_reason_for_removed_files(removed_files: list[str]) -> str:
    if any(
        PurePosixPath(rel.replace("\\", "/")).suffix.casefold() == ".py"
        for rel in removed_files
    ):
        return "удалён или перемещён .py-файл"
    if _has_non_py_code_file(removed_files):
        return "удалён не-Python файл"
    return ""


def _escalate_reason_for_files(
    repo_root: Path,
    files: list[str],
    *,
    use_testmon: bool | None,
) -> str:
    if len(files) > _MAX_FAST_VERIFY_FILES:
        return f"изменено {len(files)} файлов (> {_MAX_FAST_VERIFY_FILES})"
    if any(_is_shared_or_config_path(rel) for rel in files):
        return "изменены shared/config-файлы"
    if _has_non_py_code_file(files):
        return "изменены не-Python файлы"
    changed_py = [rel for rel in files if PurePosixPath(rel).suffix.casefold() == ".py"]
    if not changed_py:
        return "нет изменённых .py файлов"
    has_testmon = (
        _has_pytest_testmon(repo_root, resolve_venv_bin(repo_root, "pytest"))
        if use_testmon is None
        else use_testmon
    )
    if not has_testmon and not _collect_fast_test_targets(repo_root, changed_py)[1]:
        return "нет парных тестов"
    return ""


def _should_escalate_full_verify(
    repo_root: Path,
    *,
    full_verify: bool = False,
    undo_snapshot: Path | None = None,
    changed_files: list[str] | None = None,
    use_testmon: bool | None = None,
) -> tuple[bool, str]:
    if full_verify:
        return True, "--full-verify"
    if undo_snapshot is None:
        return True, "нет undo-снимка"
    final_or_missing, plan_reason = _is_final_or_missing_plan(repo_root)
    if final_or_missing:
        return True, plan_reason
    removed_reason = _escalate_reason_for_removed_files(
        collect_snapshot_removed_files(repo_root, undo_snapshot)
    )
    if removed_reason:
        return True, removed_reason
    files = (
        collect_snapshot_files(repo_root, undo_snapshot)
        if changed_files is None
        else changed_files
    )
    if not files:
        return True, "нет данных об изменённых файлах"
    reason = _escalate_reason_for_files(repo_root, files, use_testmon=use_testmon)
    return (True, reason) if reason else (False, "")


def _build_fast_pytest_command(
    repo_root: Path,
    pytest_exe: str,
    changed_py: list[str],
    *,
    use_testmon: bool,
    test_targets: list[str] | None,
) -> tuple[str, list[str]] | None:
    if use_testmon:
        return "pytest -q --tb=short --testmon", [pytest_exe, "-q", "--tb=short", "--testmon"]
    targets = (
        _collect_fast_test_targets(repo_root, changed_py)[0]
        if test_targets is None
        else test_targets
    )
    if not targets:
        return None
    return f"pytest -q --tb=short {' '.join(targets)}", [pytest_exe, "-q", "--tb=short", *targets]


def _build_fast_verify_commands(
    repo_root: Path,
    changed_py: list[str],
    *,
    pytest_exe: str | None = None,
    ruff_exe: str | None = None,
    use_testmon: bool | None = None,
    test_targets: list[str] | None = None,
) -> tuple[list[tuple[str, list[str]]], bool, str | None]:
    existing_py = _resolve_existing_changed_py(repo_root.resolve(), changed_py)
    resolved_pytest = resolve_venv_bin(repo_root, "pytest") if pytest_exe is None else pytest_exe
    resolved_ruff = resolve_venv_bin(repo_root, "ruff") if ruff_exe is None else ruff_exe
    commands: list[tuple[str, list[str]]] = []
    will_run_pytest = False
    if resolved_pytest:
        testmon = (
            _has_pytest_testmon(repo_root, resolved_pytest)
            if use_testmon is None
            else use_testmon
        )
        pytest_entry = _build_fast_pytest_command(
            repo_root,
            resolved_pytest,
            existing_py,
            use_testmon=testmon,
            test_targets=test_targets,
        )
        if pytest_entry is not None:
            commands.append(pytest_entry)
            will_run_pytest = True
    if resolved_ruff:
        ruff_targets = existing_py or ["."]
        commands.append(
            (f"ruff check {' '.join(ruff_targets)}", [resolved_ruff, "check", *ruff_targets])
        )
    return commands, will_run_pytest, resolved_ruff or None


def _wrap_shell_cmd(cmd_str: str) -> list[str]:
    if os.name == "nt":
        return ["cmd", "/c", cmd_str]
    return ["bash" if shutil.which("bash") else "sh", "-c", cmd_str]


def _consume_quoted_step(text: str, idx: int, quote: str) -> tuple[int, str | None, bool]:
    ch = text[idx]
    if quote == "'":
        return idx + 1, (None if ch == "'" else quote), True
    if ch == "\\" and idx + 1 < len(text) and text[idx + 1] in _DQUOTE_ESCAPABLE_CHARS:
        return idx + 2, quote, True
    if ch == "`" or (ch == "$" and idx + 1 < len(text) and text[idx + 1] == "("):
        return idx, quote, False
    return idx + 1, (None if ch == '"' else quote), True


def _is_clean_and_split(text: str, idx: int) -> bool:
    length = len(text)
    if idx + 1 >= length or text[idx + 1] != "&":
        return False
    return not (idx + 2 < length and text[idx + 2] == "&")


def _consume_unquoted_step(text: str, idx: int) -> tuple[int, str | None, bool, bool]:
    ch = text[idx]
    if ch == "\\" and idx + 1 < len(text) and text[idx + 1] in _ESCAPABLE_CHARS:
        return idx + 2, None, True, False
    if ch in ("'", '"'):
        return idx + 1, ch, True, False
    if ch in _SHELL_META_CHARS:
        return idx, None, False, False
    if ch == "&":
        if _is_clean_and_split(text, idx):
            return idx + 2, None, True, True
        return idx, None, False, False
    return idx + 1, None, True, False


def _step_chain_scanner(
    text: str, idx: int, quote: str | None
) -> tuple[int, str | None, bool, bool]:
    if quote is not None:
        next_idx, next_quote, ok = _consume_quoted_step(text, idx, quote)
        return next_idx, next_quote, ok, False
    return _consume_unquoted_step(text, idx)


def _validate_chained_parts(parts: list[str]) -> bool:
    if len(parts) <= 1 or any(not part for part in parts):
        return False
    return all(part.split(None, 1)[0].casefold() not in _UNSAFE_VERIFY_PREFIXES for part in parts)


def _split_chained_verify_cmd(cmd: str) -> list[str]:
    stripped = cmd.strip()
    if not stripped:
        return []
    if "\n" in stripped or "\r" in stripped:
        return [stripped]
    parts: list[str] = []
    start = 0
    quote: str | None = None
    idx = 0
    while idx < len(stripped):
        next_idx, quote, ok, is_split = _step_chain_scanner(stripped, idx, quote)
        if not ok:
            return [stripped]
        if is_split:
            parts.append(stripped[start:idx].strip())
            start = next_idx
        idx = next_idx
    if quote is not None:
        return [stripped]
    parts.append(stripped[start:].strip())
    return parts if _validate_chained_parts(parts) else [stripped]


def _normalize_verify_cmd_list(verify_cmd: str | Sequence[str] | None) -> list[str]:
    if verify_cmd is None:
        return []
    if isinstance(verify_cmd, str):
        return _split_chained_verify_cmd(verify_cmd)
    if isinstance(verify_cmd, (bytes, bytearray)):
        return []
    result: list[str] = []
    for item in verify_cmd:
        if isinstance(item, str):
            stripped = item.strip()
            if stripped:
                result.append(stripped)
    return result


def _format_verify_tool_label(verify_cmd: str | Sequence[str] | None) -> str:
    if not verify_cmd:
        return "verify"
    if isinstance(verify_cmd, str):
        return verify_cmd.strip() or "verify"
    if isinstance(verify_cmd, (bytes, bytearray)):
        return "verify"
    cleaned = [item.strip() for item in verify_cmd if isinstance(item, str) and item.strip()]
    return ", ".join(cleaned) if cleaned else "verify"


def _build_verify_commands(
    repo_root: Path, verify_cmd: str | Sequence[str] | None
) -> tuple[list[tuple[str, list[str]]], bool, str | None]:
    explicit_cmds = _normalize_verify_cmd_list(verify_cmd)
    if explicit_cmds:
        commands = [(cmd_str, _wrap_shell_cmd(cmd_str)) for cmd_str in explicit_cmds]
        will_run_pytest = any("pytest" in cmd_str.lower() for cmd_str in explicit_cmds)
        return commands, will_run_pytest, None
    gradle_runner = find_gradle_runner(repo_root, ["ktlintCheck", "detekt", "--continue"], use_rtk=True)
    if gradle_runner is not None:
        return [gradle_runner], False, None
    if not (repo_root / "pyproject.toml").is_file():
        return [], False, None
    commands = []
    pytest_exe = resolve_venv_bin(repo_root, "pytest")
    ruff_exe = resolve_venv_bin(repo_root, "ruff")
    if pytest_exe:
        commands.append(("pytest -q --tb=short", [pytest_exe, "-q", "--tb=short"]))
    if ruff_exe:
        commands.append(("ruff check .", [ruff_exe, "check", "."]))
    return commands, bool(pytest_exe), ruff_exe


@dataclass(frozen=True, slots=True)
class _VerifySelection:
    commands: list[tuple[str, list[str]]]
    will_run_pytest: bool
    ruff_exe: str | None
    is_fast: bool
    tier: str
    escalated: bool = False
    escalate_reason: str = ""
    ruff_fix_prefix: tuple[str, ...] = ()
    ruff_fix_flags: tuple[str, ...] = ()


def _format_cmd_label(tokens: Sequence[str]) -> str:
    return " ".join(f'"{tok}"' if any(ch.isspace() for ch in tok) else tok for tok in tokens)


def _is_complex_unquoted_char(cmd_str: str, idx: int) -> bool:
    ch = cmd_str[idx]
    if ch in _COMPLEX_UNQUOTED_CHARS:
        return True
    return ch == "\\" and idx + 1 < len(cmd_str) and cmd_str[idx + 1] in _ESCAPABLE_CHARS


def _is_complex_shell_cmd(cmd_str: str) -> bool:
    if "\n" in cmd_str or "\r" in cmd_str:
        return True
    quote: str | None = None
    idx = 0
    while idx < len(cmd_str):
        if quote is None and _is_complex_unquoted_char(cmd_str, idx):
            return True
        next_idx, quote, ok, is_split = _step_chain_scanner(cmd_str, idx, quote)
        if not ok or is_split:
            return True
        idx = next_idx
    head = cmd_str.split(None, 1)[0]
    return quote is not None or head.casefold() in _UNSAFE_VERIFY_PREFIXES or "=" in head


def _split_simple_cmd_tokens(cmd_str: str) -> list[str] | None:
    stripped = cmd_str.strip()
    if not stripped or _is_complex_shell_cmd(stripped):
        return None
    try:
        raw_tokens = shlex.split(stripped, posix=False)
    except ValueError:
        return None
    if not raw_tokens:
        return None
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
            inner = tok[1:-1]
            if tok[0] in inner:
                return None
            tokens.append(inner)
        elif "'" in tok or '"' in tok:
            return None
        else:
            tokens.append(tok)
    return tokens


def _cmd_mentions_pytest_tool(cmd_str: str) -> bool:
    if _canonical_verify_tool(cmd_str) == "pytest":
        return True
    if _is_complex_shell_cmd(cmd_str):
        return any(
            _canonical_verify_tool(part) == "pytest"
            for part in _SHELL_SPLIT_RE.split(cmd_str)
            if part.strip()
        )
    return False


def _split_tool_prefix_and_args(tokens: list[str]) -> tuple[list[str], str, list[str]]:
    if (
        len(tokens) >= 3
        and _normalize_tool_token(tokens[0]) in _VERIFY_TOOL_RUNNERS
        and tokens[1].casefold() == "run"
    ):
        tool_idx = _skip_runner_flags(tokens, 2)
        if tool_idx >= len(tokens):
            return tokens, "verify", []
        prefix = tokens[:tool_idx]
        rest = tokens[tool_idx:]
    else:
        prefix = []
        rest = tokens
    head = _normalize_tool_token(rest[0])
    if _PYTHON_BIN_RE.match(head):
        mod_idx = _python_module_index(rest)
        if mod_idx is not None:
            return [*prefix, *rest[: mod_idx + 1]], _normalize_tool_token(rest[mod_idx]), rest[
                mod_idx + 1 :
            ]
    return [*prefix, rest[0]], head, rest[1:]


def _check_pytest_flag_incompatibility(tok: str) -> str:
    if tok == "--":
        return "в pytest задан '--' с путями"
    if not tok.startswith("-"):
        return f"в pytest задан путь/цель ({tok})"
    if not tok.startswith("--") and tok.startswith(("-k", "-m")):
        return f"в pytest задан фильтр {tok[:2]}"
    flag_name = tok.split("=", 1)[0]
    if flag_name.startswith("--testmon"):
        return "в pytest уже задан --testmon"
    if flag_name in _PYTEST_INCOMPATIBLE_FLAGS:
        return f"в pytest задан несовместимый флаг {flag_name}"
    return ""


def _extract_narrowable_pytest_flags(args: list[str]) -> tuple[list[str] | None, str]:
    safe_flags: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        reason = _check_pytest_flag_incompatibility(tok)
        if reason:
            return None, reason
        if tok in _PYTEST_VALUE_FLAGS:
            if idx + 1 >= len(args):
                return None, f"флаг pytest {tok} без значения"
            safe_flags.extend((tok, args[idx + 1]))
            idx += 2
            continue
        safe_flags.append(tok)
        idx += 1
    return safe_flags, ""


def _collect_custom_pytest_specs(
    explicit_cmds: Sequence[str],
) -> tuple[list[tuple[list[str], list[str]]], str]:
    pytest_specs: list[tuple[list[str], list[str]]] = []
    for cmd_str in explicit_cmds:
        if not _cmd_mentions_pytest_tool(cmd_str):
            continue
        tokens = _split_simple_cmd_tokens(cmd_str)
        if tokens is None:
            return [], f"сложная shell-команда pytest ({cmd_str})"
        prefix, tool, tool_args = _split_tool_prefix_and_args(tokens)
        if tool != "pytest":
            return [], f"нестандартный вызов pytest ({cmd_str})"
        safe_flags, reason = _extract_narrowable_pytest_flags(tool_args)
        if safe_flags is None:
            return [], reason
        pytest_specs.append((prefix, safe_flags))
    return pytest_specs, ""


def _consume_ruff_check_flag(
    tool_args: list[str], idx: int
) -> tuple[list[str] | None, int, bool]:
    tok = tool_args[idx]
    flag_name = tok.split("=", 1)[0]
    if flag_name in _RUFF_CHECK_SKIP_FLAGS:
        return None, idx, False
    has_no_fix = flag_name in _RUFF_AUTOFIX_DISABLE_FLAGS
    if tok in _RUFF_CHECK_VALUE_FLAGS:
        if idx + 1 >= len(tool_args):
            return None, idx, False
        return [tok, tool_args[idx + 1]], idx + 2, has_no_fix
    return [tok], idx + 1, has_no_fix


def _extract_ruff_autofix_flags(safe_flags: Sequence[str]) -> tuple[str, ...]:
    fix_flags: list[str] = []
    idx = 0
    while idx < len(safe_flags):
        tok = safe_flags[idx]
        flag_name = tok.split("=", 1)[0]
        if tok in _RUFF_CHECK_VALUE_FLAGS:
            if flag_name in _RUFF_AUTOFIX_VALUE_FLAGS and idx + 1 < len(safe_flags):
                fix_flags.extend((tok, safe_flags[idx + 1]))
            idx += 2
            continue
        if ("=" in tok and flag_name in _RUFF_AUTOFIX_VALUE_FLAGS) or (
            "=" not in tok and flag_name in _RUFF_AUTOFIX_BOOL_FLAGS
        ):
            fix_flags.append(tok)
        idx += 1
    return tuple(fix_flags)


def _extract_custom_ruff_fix_flags(explicit_cmds: Sequence[str]) -> tuple[str, ...]:
    for cmd_str in explicit_cmds:
        if _cmd_mentions_pytest_tool(cmd_str):
            continue
        tokens = _split_simple_cmd_tokens(cmd_str)
        if tokens is None:
            continue
        _prefix, tool, tool_args = _split_tool_prefix_and_args(tokens)
        if tool != "ruff" or not tool_args or tool_args[0] != "check":
            continue
        safe_flags, has_no_fix = _extract_ruff_check_flags(tool_args)
        if safe_flags is None:
            continue
        if has_no_fix:
            return ()
        return _extract_ruff_autofix_flags(safe_flags)
    return ()


def _extract_ruff_check_flags(tool_args: list[str]) -> tuple[list[str] | None, bool]:
    safe_flags: list[str] = []
    idx = 1
    has_no_fix = False
    while idx < len(tool_args) and tool_args[idx] != "--":
        if not tool_args[idx].startswith("-"):
            idx += 1
            continue
        consumed, idx, no_fix = _consume_ruff_check_flag(tool_args, idx)
        if consumed is None:
            return None, False
        has_no_fix = has_no_fix or no_fix
        safe_flags.extend(consumed)
    return safe_flags, has_no_fix


def _narrow_custom_ruff_check_cmd(
    cmd_str: str,
    changed_py: Sequence[str],
    *,
    repo_root: Path | None = None,
) -> tuple[list[str], list[str], bool] | None:
    tokens = _split_simple_cmd_tokens(cmd_str)
    if tokens is None:
        return None
    prefix, tool, tool_args = _split_tool_prefix_and_args(tokens)
    if tool != "ruff" or not tool_args or tool_args[0] != "check":
        return None
    safe_flags, has_no_fix = _extract_ruff_check_flags(tool_args)
    if safe_flags is None:
        return None
    effective_py = (
        _resolve_existing_changed_py(repo_root.resolve(), changed_py)
        if repo_root is not None
        else list(changed_py)
    )
    ruff_targets = effective_py or ["."]
    return prefix, [*prefix, "check", *safe_flags, *ruff_targets], has_no_fix


def _resolve_custom_pytest_targets(
    repo_root: Path,
    changed_py: list[str],
    test_targets: list[str] | None,
) -> tuple[list[str], str]:
    if test_targets is not None:
        if not test_targets:
            return [], "нет парных тестов"
        return list(dict.fromkeys(test_targets)), ""
    base_targets, has_targets = _collect_fast_test_targets(repo_root, changed_py)
    if not has_targets:
        return [], "нет парных тестов"
    completed_targets = _collect_completed_step_test_targets(repo_root)
    return list(dict.fromkeys([*base_targets, *completed_targets])), ""


def _consume_mypy_flag(
    tool_args: list[str], idx: int
) -> tuple[list[str] | None, int, bool]:
    tok = tool_args[idx]
    flag_name = tok.split("=", 1)[0]
    if flag_name in _MYPY_SKIP_FLAGS or (
        not tok.startswith("--") and tok.startswith(("-m", "-p", "-c"))
    ):
        return None, idx, False
    if flag_name == "--follow-imports":
        if "=" in tok:
            return ["--follow-imports=silent"], idx + 1, True
        if idx + 1 >= len(tool_args):
            return None, idx, False
        return ["--follow-imports=silent"], idx + 2, True
    if tok in _MYPY_VALUE_FLAGS:
        if idx + 1 >= len(tool_args):
            return None, idx, False
        return [tok, tool_args[idx + 1]], idx + 2, False
    return [tok], idx + 1, False


def _finalize_mypy_flags(safe_flags: list[str]) -> list[str]:
    result: list[str] = []
    seen_follow_imports = False
    idx = 0
    while idx < len(safe_flags):
        tok = safe_flags[idx]
        step = 2 if tok in _MYPY_VALUE_FLAGS else 1
        if tok == "--follow-imports=silent":
            if seen_follow_imports:
                idx += step
                continue
            seen_follow_imports = True
        result.extend(safe_flags[idx : idx + step])
        idx += step
    if not seen_follow_imports:
        result.append("--follow-imports=silent")
    return result


def _parse_mypy_args(tool_args: list[str]) -> tuple[list[str], list[str]] | None:
    safe_flags: list[str] = []
    targets: list[str] = []
    after_double_dash = False
    idx = 0
    while idx < len(tool_args):
        tok = tool_args[idx]
        if after_double_dash:
            targets.append(tok)
            idx += 1
            continue
        if tok == "--":
            after_double_dash = True
            idx += 1
            continue
        if tok.startswith("-") and tok != "-":
            consumed, idx, _is_follow = _consume_mypy_flag(tool_args, idx)
            if consumed is None:
                return None
            safe_flags.extend(consumed)
            continue
        targets.append(tok)
        idx += 1
    return _finalize_mypy_flags(safe_flags), targets


def _resolve_existing_changed_py(
    repo_root_resolved: Path, changed_py: Sequence[str]
) -> list[str]:
    existing: list[str] = []
    seen: set[str] = set()
    for raw_rel in changed_py:
        resolved = safe_resolve_repo_path(
            repo_root_resolved, raw_rel.replace("\\", "/"), reject_symlinks=True
        )
        if resolved is None:
            continue
        abs_path, rel_posix = resolved
        if not abs_path.is_file():
            continue
        rel_str = rel_posix.as_posix()
        if rel_str not in seen:
            seen.add(rel_str)
            existing.append(rel_str)
    return existing


def _collect_target_prefixes(
    repo_root_resolved: Path,
    targets: Sequence[str],
    *,
    is_nt: bool,
) -> list[str] | None:
    prefixes: list[str] = []
    for raw_target in targets:
        norm_target = raw_target.replace("\\", "/").strip()
        if not norm_target:
            continue
        if PurePosixPath(norm_target).as_posix() == ".":
            return None
        resolved_target = safe_resolve_repo_path(
            repo_root_resolved, norm_target, reject_symlinks=True
        )
        if resolved_target is None:
            continue
        t_str = resolved_target[1].as_posix()
        if t_str == ".":
            return None
        prefixes.append(t_str.casefold() if is_nt else t_str)
    return prefixes


def _filter_changed_py_for_targets(
    repo_root: Path,
    changed_py: Sequence[str],
    targets: Sequence[str],
) -> list[str]:
    if not changed_py:
        return []
    repo_root_resolved = repo_root.resolve()
    existing_py = _resolve_existing_changed_py(repo_root_resolved, changed_py)
    if not existing_py or not targets:
        return existing_py
    is_nt = os.name == "nt"
    prefixes = _collect_target_prefixes(repo_root_resolved, targets, is_nt=is_nt)
    if prefixes is None:
        return existing_py
    if not prefixes:
        return []
    matched: list[str] = []
    for rel in existing_py:
        rel_cmp = rel.casefold() if is_nt else rel
        if any(rel_cmp == prefix or rel_cmp.startswith(f"{prefix}/") for prefix in prefixes):
            matched.append(rel)
    return matched


def _narrow_custom_mypy_cmd(
    repo_root: Path, cmd_str: str, changed_py: Sequence[str]
) -> list[str] | None:
    if not changed_py:
        return None
    tokens = _split_simple_cmd_tokens(cmd_str)
    if tokens is None:
        return None
    prefix, tool, tool_args = _split_tool_prefix_and_args(tokens)
    if tool != "mypy":
        return None
    parsed = _parse_mypy_args(tool_args)
    if parsed is None:
        return None
    safe_flags, targets = parsed
    filtered = _filter_changed_py_for_targets(repo_root, changed_py, targets)
    if not filtered:
        return None
    return [*prefix, *safe_flags, *filtered]


def _consume_complexipy_flag(
    tool_args: list[str], idx: int
) -> tuple[list[str] | None, int]:
    tok = tool_args[idx]
    flag_name = tok.split("=", 1)[0]
    if flag_name in _COMPLEXIPY_SKIP_FLAGS:
        return None, idx
    if tok in _COMPLEXIPY_VALUE_FLAGS:
        if idx + 1 >= len(tool_args):
            return None, idx
        return [tok, tool_args[idx + 1]], idx + 2
    return [tok], idx + 1


def _finalize_complexipy_flags(safe_flags: list[str]) -> list[str] | None:
    has_max_complexity = False
    has_failed = False
    has_exclude = False
    has_force_exclude = False
    idx = 0
    while idx < len(safe_flags):
        tok = safe_flags[idx]
        flag_name = tok.split("=", 1)[0]
        if flag_name == "--max-complexity-allowed":
            has_max_complexity = True
        elif flag_name == "--failed":
            has_failed = True
        elif flag_name == "--exclude":
            has_exclude = True
        elif flag_name == "--force-exclude":
            has_force_exclude = "=" not in tok or tok.split("=", 1)[1].casefold() == "true"
        idx += 2 if tok in _COMPLEXIPY_VALUE_FLAGS else 1
    if has_exclude and not has_force_exclude:
        return None
    result = list(safe_flags)
    if not has_max_complexity:
        result.extend(("--max-complexity-allowed", "15"))
    if not has_failed:
        result.append("--failed")
    return result


def _parse_complexipy_args(tool_args: list[str]) -> tuple[list[str], list[str]] | None:
    safe_flags: list[str] = []
    targets: list[str] = []
    after_double_dash = False
    idx = 0
    while idx < len(tool_args):
        tok = tool_args[idx]
        if after_double_dash:
            targets.append(tok)
            idx += 1
            continue
        if tok == "--":
            after_double_dash = True
            idx += 1
            continue
        if tok in _COMPLEXIPY_SKIP_FLAGS:
            return None
        if tok.startswith("-") and tok != "-":
            consumed, idx = _consume_complexipy_flag(tool_args, idx)
            if consumed is None:
                return None
            safe_flags.extend(consumed)
            continue
        targets.append(tok)
        idx += 1
    finalized = _finalize_complexipy_flags(safe_flags)
    if finalized is None:
        return None
    return finalized, targets


def _narrow_custom_complexipy_cmd(
    repo_root: Path, cmd_str: str, changed_py: Sequence[str]
) -> list[str] | None:
    if not changed_py:
        return None
    tokens = _split_simple_cmd_tokens(cmd_str)
    if tokens is None:
        return None
    prefix, tool, tool_args = _split_tool_prefix_and_args(tokens)
    if tool != "complexipy":
        return None
    parsed = _parse_complexipy_args(tool_args)
    if parsed is None:
        return None
    safe_flags, targets = parsed
    filtered = _filter_changed_py_for_targets(repo_root, changed_py, targets)
    if not filtered:
        return None
    return [*prefix, *safe_flags, *filtered]


def _assemble_fast_custom_commands(
    repo_root: Path,
    explicit_cmds: Sequence[str],
    pytest_specs: list[tuple[list[str], list[str]]],
    changed_py: list[str],
    pytest_extra: list[str],
) -> tuple[list[tuple[str, list[str]]], tuple[str, ...]]:
    pytest_iter = iter(pytest_specs)
    commands: list[tuple[str, list[str]]] = []
    ruff_fix_prefix: tuple[str, ...] = ()
    ruff_autofix_disabled = False
    for cmd_str in explicit_cmds:
        if _cmd_mentions_pytest_tool(cmd_str):
            prefix, safe_flags = next(pytest_iter)
            cmd = [*prefix, *safe_flags, *pytest_extra]
            commands.append((_format_cmd_label(cmd), cmd))
            continue
        ruff_entry = _narrow_custom_ruff_check_cmd(cmd_str, changed_py, repo_root=repo_root)
        if ruff_entry is not None:
            ruff_prefix, ruff_cmd, has_no_fix = ruff_entry
            commands.append((_format_cmd_label(ruff_cmd), ruff_cmd))
            if has_no_fix:
                ruff_autofix_disabled = True
            elif not ruff_fix_prefix:
                ruff_fix_prefix = tuple(ruff_prefix)
            continue
        mypy_cmd = _narrow_custom_mypy_cmd(repo_root, cmd_str, changed_py)
        if mypy_cmd is not None:
            commands.append((_format_cmd_label(mypy_cmd), mypy_cmd))
            continue
        complexipy_cmd = _narrow_custom_complexipy_cmd(repo_root, cmd_str, changed_py)
        if complexipy_cmd is not None:
            commands.append((_format_cmd_label(complexipy_cmd), complexipy_cmd))
    return commands, (() if ruff_autofix_disabled else ruff_fix_prefix)


def _build_fast_custom_commands(
    repo_root: Path,
    explicit_cmds: Sequence[str],
    changed_py: list[str],
    *,
    use_testmon: bool | None = None,
    test_targets: list[str] | None = None,
) -> tuple[list[tuple[str, list[str]]], bool, tuple[str, ...], str]:
    pytest_specs, reason = _collect_custom_pytest_specs(explicit_cmds)
    if reason:
        return [], False, (), reason
    if not pytest_specs:
        return [], False, (), "нет pytest-команд для сужения"
    effective_testmon = (
        _has_pytest_testmon_for_cmd(repo_root, pytest_specs[0][0])
        if use_testmon is None
        else use_testmon
    )
    if effective_testmon:
        pytest_extra = ["--testmon"]
    else:
        pytest_extra, target_reason = _resolve_custom_pytest_targets(
            repo_root, changed_py, test_targets
        )
        if target_reason:
            return [], False, (), target_reason
    commands, ruff_fix_prefix = _assemble_fast_custom_commands(
        repo_root, explicit_cmds, pytest_specs, changed_py, pytest_extra
    )
    return commands, True, ruff_fix_prefix, ""


def _select_custom_two_tier_commands(
    repo_root: Path,
    explicit_cmds: Sequence[str],
    *,
    full_commands: list[tuple[str, list[str]]],
    will_run_pytest: bool,
    ruff_exe: str | None,
    undo_snapshot: Path | None,
    full_verify: bool,
    changed_files: list[str],
    changed_py: list[str],
) -> _VerifySelection:
    escalate_pre, reason_pre = _should_escalate_full_verify(
        repo_root,
        full_verify=full_verify,
        undo_snapshot=undo_snapshot,
        changed_files=changed_files,
        use_testmon=True,
    )
    if escalate_pre:
        print(f"🔎 Режим verify: full ({reason_pre}).")
        return _VerifySelection(
            full_commands,
            will_run_pytest,
            ruff_exe,
            False,
            tier="tier2",
            escalated=True,
            escalate_reason=reason_pre,
        )
    fast_commands, fast_pytest, ruff_fix_prefix, escalate_reason = _build_fast_custom_commands(
        repo_root, explicit_cmds, changed_py
    )
    if escalate_reason or not fast_commands:
        reason = escalate_reason or "нет команд для быстрого режима"
        print(f"🔎 Режим verify: full ({reason}).")
        return _VerifySelection(
            full_commands,
            will_run_pytest,
            ruff_exe,
            False,
            tier="tier2",
            escalated=True,
            escalate_reason=reason,
        )
    first_cmd = fast_commands[0][1]
    mode_detail = (
        "pytest --testmon"
        if any("--testmon" in cmd for _, cmd in fast_commands)
        else _format_cmd_label(first_cmd)
    )
    ruff_fix_flags = _extract_custom_ruff_fix_flags(explicit_cmds) if ruff_fix_prefix else ()
    print(f"⚡ Режим verify: fast (промежуточный шаг, {mode_detail}).")
    return _VerifySelection(
        fast_commands,
        fast_pytest,
        ruff_fix_prefix[-1] if ruff_fix_prefix else None,
        True,
        tier="tier1",
        ruff_fix_prefix=ruff_fix_prefix,
        ruff_fix_flags=ruff_fix_flags,
    )


def _select_verify_commands(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    undo_snapshot: Path | None,
    full_verify: bool,
    changed_files: list[str],
    changed_py: list[str],
    verify_two_tier: bool = False,
) -> _VerifySelection:
    explicit_cmds = _normalize_verify_cmd_list(verify_cmd)
    full_commands, will_run_pytest, ruff_exe = _build_verify_commands(repo_root, verify_cmd)
    if explicit_cmds:
        if not verify_two_tier or not any(_cmd_mentions_pytest_tool(c) for c in explicit_cmds):
            return _VerifySelection(full_commands, will_run_pytest, ruff_exe, False, tier="custom")
        return _select_custom_two_tier_commands(
            repo_root,
            explicit_cmds,
            full_commands=full_commands,
            will_run_pytest=will_run_pytest,
            ruff_exe=ruff_exe,
            undo_snapshot=undo_snapshot,
            full_verify=full_verify,
            changed_files=changed_files,
            changed_py=changed_py,
        )
    if not (repo_root / "pyproject.toml").is_file() or not full_commands:
        return _VerifySelection(full_commands, will_run_pytest, ruff_exe, False, tier="custom")
    escalate_pre, reason_pre = _should_escalate_full_verify(
        repo_root,
        full_verify=full_verify,
        undo_snapshot=undo_snapshot,
        changed_files=changed_files,
        use_testmon=True,
    )
    if escalate_pre:
        print(f"🔎 Режим verify: full ({reason_pre}).")
        return _VerifySelection(
            full_commands,
            will_run_pytest,
            ruff_exe,
            False,
            tier="tier2",
            escalated=True,
            escalate_reason=reason_pre,
        )
    pytest_exe = resolve_venv_bin(repo_root, "pytest")
    use_testmon = _has_pytest_testmon(repo_root, pytest_exe)
    test_targets: list[str] = []
    if not use_testmon:
        test_targets, has_targets = _collect_fast_test_targets(repo_root, changed_py)
        if not has_targets:
            print("🔎 Режим verify: full (нет парных тестов).")
            return _VerifySelection(
                full_commands,
                will_run_pytest,
                ruff_exe,
                False,
                tier="tier2",
                escalated=True,
                escalate_reason="нет парных тестов",
            )
        completed_targets = _collect_completed_step_test_targets(repo_root)
        test_targets = list(dict.fromkeys([*test_targets, *completed_targets]))
    mode_detail = "pytest --testmon" if use_testmon else f"tests: {' '.join(test_targets)}"
    print(f"⚡ Режим verify: fast (промежуточный шаг, {mode_detail}).")
    fast_commands, fast_pytest, fast_ruff = _build_fast_verify_commands(
        repo_root,
        changed_py,
        pytest_exe=pytest_exe or "",
        ruff_exe=ruff_exe or "",
        use_testmon=use_testmon,
        test_targets=test_targets,
    )
    return _VerifySelection(fast_commands, fast_pytest, fast_ruff, True, tier="tier1")


@dataclass(frozen=True, slots=True)
class _VerifyFailure:
    cmd_label: str
    returncode: int
    cleaned_stdout: str


def _decode_subprocess_output(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return normalize_newlines(raw.decode("utf-8", errors="replace"))
    return normalize_newlines(raw)


def _clean_verify_output(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", normalize_newlines(text)).strip("\n")


def _normalize_tool_token(raw_token: str) -> str:
    cleaned = raw_token.strip("\"'")
    name = PurePosixPath(cleaned.replace("\\", "/")).name.casefold()
    if name in _KNOWN_VERIFY_TOOLS:
        return name
    for ext in (".exe", ".cmd", ".bat"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return name or "verify"


def _skip_runner_flags(tokens: list[str], start: int) -> int:
    idx = start
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            return idx + 1
        if not tok.startswith("-"):
            return idx
        idx += 2 if tok in _RUNNER_VALUE_FLAGS else 1
    return idx


def _unwrap_runner_tokens(tokens: list[str]) -> list[str]:
    if (
        len(tokens) < 3
        or _normalize_tool_token(tokens[0]) not in _VERIFY_TOOL_RUNNERS
        or tokens[1].casefold() != "run"
    ):
        return tokens
    idx = _skip_runner_flags(tokens, 2)
    return tokens[idx:] if idx < len(tokens) else tokens


def _python_module_index(tokens: list[str]) -> int | None:
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "-m" and idx + 1 < len(tokens):
            return idx + 1
        if tok in _PYTHON_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-") and tok not in ("-", "--", "-c"):
            idx += 1
            continue
        return None
    return None


def _python_module_tool(tokens: list[str]) -> str | None:
    mod_idx = _python_module_index(tokens)
    return _normalize_tool_token(tokens[mod_idx]) if mod_idx is not None else None


def _canonical_verify_tool(cmd_label: str) -> str:
    stripped = cmd_label.strip()
    if not stripped:
        return "verify"
    try:
        tokens = shlex.split(stripped, posix=False)
    except ValueError:
        tokens = stripped.split()
    if not tokens:
        return "verify"
    tokens = _unwrap_runner_tokens(tokens)
    head = _normalize_tool_token(tokens[0])
    if _PYTHON_BIN_RE.match(head):
        mod_tool = _python_module_tool(tokens)
        if mod_tool is not None:
            return mod_tool
    return head


def _extract_tool_failure_details(tool: str, cleaned: str) -> list[str]:
    if tool == "pytest":
        nodes: set[str] = set()
        for kind, raw_node in _PYTEST_FAILED_NODE_RE.findall(cleaned):
            node = _TRAILING_LINE_COL_RE.sub("", raw_node.replace("\\", "/"))
            if any(ch.isalnum() for ch in node):
                nodes.add(f"{kind} {node}")
        return sorted(nodes)
    if tool == "ruff":
        return sorted(set(_RUFF_CODE_RE.findall(cleaned)))
    if tool == "mypy":
        return [f"[{code}]" for code in sorted(set(_MYPY_CODE_RE.findall(cleaned)))]
    if tool == "deptry":
        return sorted(set(_DEPTRY_CODE_RE.findall(cleaned)))
    return []


def _extract_verify_failure_signature(failures: Sequence[_VerifyFailure]) -> str:
    if not failures:
        return ""
    parts: set[str] = set()
    for item in failures:
        tool = _canonical_verify_tool(item.cmd_label)
        cleaned = _clean_verify_output(item.cleaned_stdout)
        details = _extract_tool_failure_details(tool, cleaned)
        parts.add(f"{tool}:{','.join(details)}" if details else tool)
    return " | ".join(sorted(parts))


def _effective_verify_attempt(
    fail_sig: str,
    verify_attempt: int,
    prev_fail_counts: dict[str, int] | None,
) -> int:
    if prev_fail_counts is None or not fail_sig:
        return verify_attempt
    return prev_fail_counts.get(fail_sig, 0) + 1


def _check_syntax_before_pytest(
    repo_root: Path,
    changed_py: list[str],
    undo_snapshot: Path | None,
    *,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
    send_clipboard: bool = True,
    feedback_out: list[str] | None = None,
) -> bool:
    syntax_errors = check_python_syntax(repo_root, changed_py)
    if not syntax_errors:
        return True
    short_err = "\n\n".join(syntax_errors)
    print("❌ SyntaxError перед запуском pytest:", file=sys.stderr)
    print(short_err, file=sys.stderr)
    write_last_test_log(repo_root, f"=== ast.parse (exit 1) ===\n{short_err}")
    fail_sig = _extract_verify_failure_signature([_VerifyFailure("ast.parse", 1, short_err)])
    if out_fail_sig is not None and fail_sig:
        out_fail_sig.append(fail_sig)
    effective_attempt = _effective_verify_attempt(fail_sig, verify_attempt, prev_fail_counts)
    feedback = _dispatch_verify_feedback(
        "ast.parse",
        1,
        short_err,
        repo_root,
        undo_snapshot,
        verify_attempt=effective_attempt,
        send_clipboard=send_clipboard,
    )
    if feedback_out is not None and feedback:
        feedback_out.append(feedback)
    return False


def _maybe_run_ruff_autofix(
    repo_root: Path,
    ruff_exe: str | None,
    *,
    allow_autofix: bool,
    undo_snapshot: Path | None,
    changed_py: list[str],
    ruff_prefix: Sequence[str] = (),
    ruff_fix_flags: Sequence[str] = (),
) -> None:
    cmd_prefix = list(ruff_prefix) if ruff_prefix else ([ruff_exe] if ruff_exe else [])
    if not cmd_prefix or not allow_autofix:
        return
    fix_targets = (
        _resolve_existing_changed_py(repo_root.resolve(), changed_py)
        if undo_snapshot is not None
        else ["."]
    )
    if not fix_targets:
        return
    print(f"🔧 Автоисправление: ruff check --fix {' '.join(fix_targets)}")
    with suppress(subprocess.SubprocessError, OSError):
        subprocess.run(
            [*cmd_prefix, "check", "--fix", *ruff_fix_flags, *fix_targets],
            check=False,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    if undo_snapshot is not None and fix_targets != ["."]:
        _sync_undo_snapshot_shas(repo_root, undo_snapshot, fix_targets)


def _run_single_verify_cmd(
    repo_root: Path, cmd_label: str, cmd: list[str]
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            check=False,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        err_msg = f"Verify не завершился ({cmd_label}): {exc}"
        print(f"❌ {err_msg}", file=sys.stderr)
        raw_out = (
            exc.stdout
            if isinstance(exc, (subprocess.TimeoutExpired, subprocess.CalledProcessError))
            else None
        )
        partial = _decode_subprocess_output(raw_out)
        combined = f"{partial.rstrip()}\n{err_msg}" if partial.strip() else err_msg
        return subprocess.CompletedProcess(cmd, returncode=1, stdout=combined)


def _empty_output_placeholder(returncode: int) -> str:
    return f"(команда завершилась с кодом {returncode} без вывода)"


def _build_combined_verify_log(failures: list[_VerifyFailure]) -> str:
    sections: list[str] = []
    for item in failures:
        body = (
            item.cleaned_stdout
            if item.cleaned_stdout.strip()
            else _empty_output_placeholder(item.returncode)
        )
        sections.append(f"=== {item.cmd_label} (exit {item.returncode}) ===\n{body}")
    return "\n\n".join(sections)


def _render_failure_section(
    item: _VerifyFailure,
    *,
    repo_root: Path,
    per_cmd_budget: int,
    include_header: bool,
) -> list[str]:
    header = f"=== {item.cmd_label} (exit {item.returncode}) ==="
    if not item.cleaned_stdout.strip():
        body_lines = [_empty_output_placeholder(item.returncode)]
    else:
        compacted = compact_verify_error(
            item.cleaned_stdout,
            max_lines_per_test=max(6, min(15, per_cmd_budget // 2)),
            max_total_lines=per_cmd_budget,
            fallback_tail=min(45, per_cmd_budget),
            repo_root=repo_root,
            write_log=False,
        )
        body_lines = (
            compacted.splitlines()
            if compacted.strip()
            else [_empty_output_placeholder(item.returncode)]
        )
    return [header, *body_lines] if include_header else body_lines


def _allocate_section_budgets(lengths: list[int], total_budget: int) -> list[int]:
    n = len(lengths)
    if n == 0 or sum(lengths) <= total_budget:
        return list(lengths)
    budgets = [0] * n
    rem = total_budget
    remaining = n
    for idx, length in sorted(enumerate(lengths), key=lambda pair: pair[1]):
        share = max(2, rem // remaining)
        alloc = min(length, share)
        budgets[idx] = alloc
        rem -= alloc
        remaining -= 1
    return budgets


def _clip_body_lines(body: list[str], limit: int) -> list[str]:
    if len(body) <= limit:
        return body
    if limit <= 2:
        return body[-limit:] if limit > 0 else []
    head_n = limit // 2
    tail_n = limit - head_n - 1
    omitted = len(body) - head_n - tail_n
    tail = body[-tail_n:] if tail_n > 0 else []
    return [*body[:head_n], f"... (+{omitted} строк)", *tail]


def _clip_section_lines(
    lines: list[str], limit: int, *, keep_first: bool
) -> tuple[list[str], bool]:
    if len(lines) <= limit:
        return lines, False
    if keep_first and limit >= 1:
        return [lines[0], *_clip_body_lines(lines[1:], limit - 1)], True
    return _clip_body_lines(lines, limit), True


def _aggregate_verify_failures(
    repo_root: Path, failures: list[_VerifyFailure]
) -> tuple[str, str | None]:
    combined_log = _build_combined_verify_log(failures)
    log_rel = write_last_test_log(repo_root, combined_log)
    n = len(failures)
    content_budget = max(n * 2, _MAX_VERIFY_ERROR_LINES - (1 if log_rel else 0))
    per_cmd_budget = _MAX_VERIFY_ERROR_LINES if n == 1 else max(6, (content_budget - n) // n)
    include_header = n > 1
    sections = [
        _render_failure_section(
            item,
            repo_root=repo_root,
            per_cmd_budget=per_cmd_budget,
            include_header=include_header,
        )
        for item in failures
    ]
    budgets = _allocate_section_budgets([len(s) for s in sections], content_budget)
    clipped_sections: list[list[str]] = []
    was_clipped = False
    for section, limit in zip(sections, budgets, strict=True):
        clipped, did_clip = _clip_section_lines(section, limit, keep_first=include_header)
        clipped_sections.append(clipped)
        was_clipped = was_clipped or did_clip
    raw_lines = sum(len(item.cleaned_stdout.splitlines()) for item in failures)
    shown_body_lines = sum(len(sec) - (1 if include_header else 0) for sec in clipped_sections)
    out_lines = [ln for section in clipped_sections for ln in section]
    if log_rel and (was_clipped or shown_body_lines < raw_lines):
        out_lines.append(f"📄 Полный лог сохранён: {log_rel}")
    return "\n".join(out_lines), log_rel


_LAST_VERIFY_FULL_GATE: bool | None = None


def _record_verify_outcome(
    repo_root: Path,
    *,
    rc: int,
    tool: str,
    status: str,
    tier: str,
    started: float,
    escalated: bool = False,
    escalate_reason: str = "",
) -> None:
    extra: dict[str, object] = {"tier": tier, "escalated": escalated}
    if escalate_reason:
        extra["escalate_reason"] = escalate_reason
    record_verify_event(
        repo_root,
        rc=rc,
        tool=tool,
        status=status,
        duration_ms=max(0, int((time.monotonic() - started) * 1000)),
        extra=extra,
    )


def _record_selection_verify_outcome(
    repo_root: Path,
    selection: _VerifySelection,
    *,
    rc: int,
    tool: str,
    status: str,
    started: float,
) -> None:
    _record_verify_outcome(
        repo_root,
        rc=rc,
        tool=tool,
        status=status,
        tier=selection.tier,
        started=started,
        escalated=selection.escalated,
        escalate_reason=selection.escalate_reason,
    )


def _execute_verify_commands(
    repo_root: Path, commands: list[tuple[str, list[str]]]
) -> list[_VerifyFailure]:
    failures: list[_VerifyFailure] = []
    for cmd_label, cmd in commands:
        print(f"🔍 Проверяю: {cmd_label}")
        res = _run_single_verify_cmd(repo_root, cmd_label, cmd)
        if (
            res.returncode == _PYTEST_EXIT_NO_TESTS
            and "--testmon" in cmd
            and "deselected" in res.stdout.lower()
        ):
            print("ℹ️  pytest --testmon: затронутых тестов нет (все пропущены).")
            continue
        if res.returncode != 0:
            failures.append(
                _VerifyFailure(cmd_label, res.returncode, _clean_verify_output(res.stdout))
            )
    return failures


def _report_verify_failures(
    repo_root: Path,
    failures: list[_VerifyFailure],
    *,
    undo_snapshot: Path | None,
    verify_attempt: int,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
    selection: _VerifySelection,
    started: float,
    send_clipboard: bool = True,
) -> tuple[int, str]:
    short_err, _ = _aggregate_verify_failures(repo_root, failures)
    first_rc = failures[0].returncode
    failed_label = ", ".join(item.cmd_label for item in failures)
    fail_sig = _extract_verify_failure_signature(failures)
    if out_fail_sig is not None and fail_sig:
        out_fail_sig.append(fail_sig)
    effective_attempt = _effective_verify_attempt(fail_sig, verify_attempt, prev_fail_counts)
    print(f"❌ Verify упал (exit {first_rc}):", file=sys.stderr)
    if short_err:
        print(short_err, file=sys.stderr)
    feedback = _dispatch_verify_feedback(
        failed_label,
        first_rc,
        short_err,
        repo_root,
        undo_snapshot,
        verify_attempt=effective_attempt,
        send_clipboard=send_clipboard,
    )
    _record_selection_verify_outcome(
        repo_root, selection, rc=first_rc, tool=failed_label, status="fail", started=started
    )
    return first_rc, feedback


def _run_verify_detail(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
    send_clipboard: bool = True,
) -> tuple[int, bool, str]:
    started = time.monotonic()
    if (
        undo_snapshot is not None
        and not full_verify
        and should_skip_verify_for_snapshot(repo_root, undo_snapshot)
    ):
        print("⏭️  Verify пропущен: изменены только документация/план (allowlist без кода).")
        _record_verify_outcome(
            repo_root, rc=0, tool="verify", status="skip", tier="skip", started=started
        )
        return 0, False, ""
    changed_files = collect_snapshot_files(repo_root, undo_snapshot)
    changed_py = [rel for rel in changed_files if PurePosixPath(rel).suffix.casefold() == ".py"]
    selection = _select_verify_commands(
        repo_root,
        verify_cmd,
        undo_snapshot=undo_snapshot,
        full_verify=full_verify,
        changed_files=changed_files,
        changed_py=changed_py,
        verify_two_tier=verify_two_tier,
    )
    syntax_feedback: list[str] = []
    if (
        (selection.will_run_pytest or selection.is_fast)
        and changed_py
        and not _check_syntax_before_pytest(
            repo_root,
            changed_py,
            undo_snapshot,
            verify_attempt=verify_attempt,
            prev_fail_counts=prev_fail_counts,
            out_fail_sig=out_fail_sig,
            send_clipboard=send_clipboard,
            feedback_out=syntax_feedback,
        )
    ):
        _record_selection_verify_outcome(
            repo_root, selection, rc=1, tool="ast.parse", status="syntax_error", started=started
        )
        return 1, False, syntax_feedback[0] if syntax_feedback else ""
    _maybe_run_ruff_autofix(
        repo_root,
        selection.ruff_exe,
        allow_autofix=allow_autofix,
        undo_snapshot=undo_snapshot,
        changed_py=changed_py,
        ruff_prefix=selection.ruff_fix_prefix,
        ruff_fix_flags=selection.ruff_fix_flags,
    )
    if not selection.commands:
        print("ℹ️  --verify: команды проверки не найдены (gradlew / pyproject.toml / --verify-cmd).")
        _record_selection_verify_outcome(
            repo_root, selection, rc=0, tool="verify", status="no_commands", started=started
        )
        return 0, True, ""
    failures = _execute_verify_commands(repo_root, selection.commands)
    if not failures:
        print("✅ Verify: OK")
        _record_selection_verify_outcome(
            repo_root,
            selection,
            rc=0,
            tool=_format_verify_tool_label(verify_cmd),
            status="ok",
            started=started,
        )
        return 0, not selection.is_fast, ""
    first_rc, feedback = _report_verify_failures(
        repo_root,
        failures,
        undo_snapshot=undo_snapshot,
        verify_attempt=verify_attempt,
        prev_fail_counts=prev_fail_counts,
        out_fail_sig=out_fail_sig,
        selection=selection,
        started=started,
        send_clipboard=send_clipboard,
    )
    return first_rc, False, feedback


def run_verify(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
) -> int:
    global _LAST_VERIFY_FULL_GATE
    rc, is_full_gate, _feedback = _run_verify_detail(
        repo_root,
        verify_cmd,
        allow_autofix=allow_autofix,
        undo_snapshot=undo_snapshot,
        full_verify=full_verify,
        verify_two_tier=verify_two_tier,
        verify_attempt=verify_attempt,
        prev_fail_counts=prev_fail_counts,
        out_fail_sig=out_fail_sig,
        send_clipboard=True,
    )
    _LAST_VERIFY_FULL_GATE = is_full_gate
    return rc


def run_verify_headless(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
) -> tuple[int, bool, str]:
    return _run_verify_detail(
        repo_root,
        verify_cmd,
        allow_autofix=allow_autofix,
        undo_snapshot=undo_snapshot,
        full_verify=full_verify,
        verify_two_tier=verify_two_tier,
        verify_attempt=verify_attempt,
        prev_fail_counts=prev_fail_counts,
        out_fail_sig=out_fail_sig,
        send_clipboard=False,
    )


_REAL_RUN_VERIFY = run_verify


def _invoke_verify(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
) -> int:
    if run_verify is _REAL_RUN_VERIFY:
        return run_verify(
            repo_root,
            verify_cmd,
            allow_autofix=allow_autofix,
            undo_snapshot=undo_snapshot,
            full_verify=full_verify,
            verify_two_tier=verify_two_tier,
            verify_attempt=verify_attempt,
            prev_fail_counts=prev_fail_counts,
            out_fail_sig=out_fail_sig,
        )
    return run_verify(repo_root, verify_cmd)


def _infer_custom_full_verify_gate(
    repo_root: Path,
    explicit_cmds: Sequence[str],
    *,
    undo_snapshot: Path,
    full_verify: bool,
    verify_two_tier: bool,
) -> bool:
    if not verify_two_tier or not any(_cmd_mentions_pytest_tool(c) for c in explicit_cmds):
        return True
    escalate_pre, _ = _should_escalate_full_verify(
        repo_root,
        full_verify=full_verify,
        undo_snapshot=undo_snapshot,
        use_testmon=True,
    )
    if escalate_pre:
        return True
    pytest_specs, reason = _collect_custom_pytest_specs(explicit_cmds)
    if reason or not pytest_specs:
        return True
    if _has_pytest_testmon_for_cmd(repo_root, pytest_specs[0][0]):
        return False
    changed_files = collect_snapshot_files(repo_root, undo_snapshot)
    changed_py = [rel for rel in changed_files if PurePosixPath(rel).suffix.casefold() == ".py"]
    return not _collect_fast_test_targets(repo_root, changed_py)[1]


def _infer_full_verify_gate(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    undo_snapshot: Path | None,
    full_verify: bool,
    verify_two_tier: bool = False,
) -> bool:
    if (
        undo_snapshot is not None
        and not full_verify
        and should_skip_verify_for_snapshot(repo_root, undo_snapshot)
    ):
        return False
    if full_verify or undo_snapshot is None:
        return True
    explicit_cmds = _normalize_verify_cmd_list(verify_cmd)
    if explicit_cmds:
        return _infer_custom_full_verify_gate(
            repo_root,
            explicit_cmds,
            undo_snapshot=undo_snapshot,
            full_verify=full_verify,
            verify_two_tier=verify_two_tier,
        )
    if not (repo_root / "pyproject.toml").is_file():
        return True
    escalate, _ = _should_escalate_full_verify(
        repo_root,
        full_verify=full_verify,
        undo_snapshot=undo_snapshot,
    )
    return escalate


def _accepts_kwarg(fn: Callable[..., object], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _current_verify_step_key(repo_root: Path) -> str:
    plan = load_task_plan(repo_root)
    if plan is not None and plan.has_checklist and plan.active_step is not None:
        return f"{plan.active_step.index}:{plan.active_step.title}"
    return "<no-plan>"


def _invoke_verify_with_gate(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
    verify_attempt: int = 0,
    prev_fail_counts: dict[str, int] | None = None,
    out_fail_sig: list[str] | None = None,
    invoker: Callable[..., int] | None = None,
) -> tuple[int, bool]:
    global _LAST_VERIFY_FULL_GATE
    _LAST_VERIFY_FULL_GATE = None
    verify_fn: Callable[..., int] = _invoke_verify if invoker is None else invoker
    kwargs: dict[str, object] = {
        "allow_autofix": allow_autofix,
        "undo_snapshot": undo_snapshot,
        "full_verify": full_verify,
    }
    if _accepts_kwarg(verify_fn, "verify_two_tier"):
        kwargs["verify_two_tier"] = verify_two_tier
    if _accepts_kwarg(verify_fn, "verify_attempt"):
        kwargs["verify_attempt"] = verify_attempt
    if _accepts_kwarg(verify_fn, "prev_fail_counts"):
        kwargs["prev_fail_counts"] = prev_fail_counts
    if _accepts_kwarg(verify_fn, "out_fail_sig"):
        kwargs["out_fail_sig"] = out_fail_sig
    try:
        rc = verify_fn(repo_root, verify_cmd, **kwargs)
        gate = _LAST_VERIFY_FULL_GATE
    finally:
        _LAST_VERIFY_FULL_GATE = None
    if rc != 0:
        return rc, False
    if gate is not None:
        return 0, gate
    return 0, _infer_full_verify_gate(
        repo_root,
        verify_cmd,
        undo_snapshot=undo_snapshot,
        full_verify=full_verify,
        verify_two_tier=verify_two_tier,
    )


def _handle_request(
    payload: str,
    repo_root: Path,
    *,
    max_req_tokens: int,
    allow_test: bool,
    allow_secrets: bool = False,
    force_clipboard: bool,
) -> tuple[int, str]:
    started = time.monotonic()
    rc, response = execute_request_text(
        payload,
        repo_root,
        max_tokens=max_req_tokens,
        allow_test=allow_test,
        allow_secrets=allow_secrets,
    )
    duration_ms = max(0, int((time.monotonic() - started) * 1000))
    ops_count = len(parse_request_ops(payload))
    if rc != 0:
        record_request_event(repo_root, rc=rc, ops=ops_count, tokens=0, duration_ms=duration_ms)
        if rc == 2:
            print("🛑 REQUEST отклонён проверкой секретов.", file=sys.stderr)
        elif response:
            print(f"❌ {response}", file=sys.stderr)
        return rc, ""
    tokens = estimate_tokens(response)
    truncated, unchanged = parse_request_manifest_stats(response)
    record_request_event(
        repo_root,
        rc=rc,
        ops=ops_count,
        tokens=tokens,
        duration_ms=duration_ms,
        truncated=truncated,
        unchanged=unchanged,
    )
    if not force_clipboard and should_use_stdout(False):
        sys.stdout.write(response if response.endswith("\n") else response + "\n")
        return 0, response
    if write_clipboard(response):
        print(f"📋 Контекст по REQUEST скопирован (~{tokens} токенов) — вставьте в чат (Ctrl+V).")
        return 0, response
    print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
    sys.stdout.write(response if response.endswith("\n") else response + "\n")
    return 0, ""


def _iter_patch_op_paths(op: PatchOp) -> tuple[str, ...]:
    if op.op_type == "ERROR":
        return ()
    paths: list[str] = []
    if op.rel_path:
        paths.append(op.rel_path)
    if op.op_type == "MOVE" and op.dst_path:
        paths.append(op.dst_path)
    return tuple(paths)


def _patch_touches_task_file(patch_text: str, repo_root: Path) -> bool:
    repo_root_resolved = repo_root.resolve()
    is_nt = os.name == "nt"
    target_rels = tuple(
        rel.casefold() if is_nt else rel for rel in (TASK_FILE_REL, MAP_FILE_REL)
    )
    for op in parse_patch_ops(patch_text):
        if op.op_type not in ("PATCH", "WRITE", "MOVE", "DELETE"):
            continue
        for raw_path in _iter_patch_op_paths(op):
            resolved = safe_resolve_repo_path(
                repo_root_resolved, raw_path, reject_symlinks=True
            )
            if resolved is None:
                continue
            rel_posix = resolved[1].as_posix()
            if (rel_posix.casefold() if is_nt else rel_posix) in target_rels:
                return True
    return False


def _confirm_watch_notification(
    step_index: int, total_steps: int, step_title: str
) -> bool | None:
    title = f"ai-apply: шаг {step_index}/{total_steps}"
    message = (
        f"Отметить выполненным: {step_title}?"
        if step_title
        else "Отметить шаг выполненным?"
    )
    try:
        return confirm_step_notification(title, message, timeout_sec=_WATCH_CONFIRM_TIMEOUT_SEC)
    except KeyboardInterrupt:
        print()
        return False


def _confirm_step_done(
    step_index: int,
    total_steps: int,
    *,
    step_title: str = "",
    watch: bool = False,
) -> bool:
    if watch:
        decision = _confirm_watch_notification(step_index, total_steps, step_title)
        if decision is not None:
            return decision
    if not (sys.stdin and sys.stdin.isatty()):
        print(
            f"ℹ️  Чтобы отметить шаг {step_index}/{total_steps} выполненным, передайте --done.",
            file=sys.stderr,
        )
        return False
    try:
        answer = input(f"Отметить шаг {step_index}/{total_steps} выполненным? [Y/n] ")
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.strip().lower() in ("", "y", "yes", "д", "да")


def _report_completed_plan() -> None:
    print(f"🎉 Все шаги выполнены — {TASK_FILE_REL} сохранён для финального ревью.")
    print(
        "💡 Архивация отложена: выполните `ai-apply --archive` после ревью "
        f"или запишите новый план в {TASK_FILE_REL} (предыдущий заархивируется автоматически). "
        "Рекомендуется начать новый чат для следующей задачи."
    )


def _maybe_handle_step_done(
    repo_root: Path,
    patch_text: str,
    *,
    done: bool = False,
    no_done: bool = False,
    watch: bool = False,
) -> bool:
    if no_done or _patch_touches_task_file(patch_text, repo_root):
        return False
    plan = load_task_plan(repo_root)
    if plan is None or not plan.has_checklist or plan.active_step is None:
        return False
    active = plan.active_step
    if not done and not _confirm_step_done(
        active.index,
        plan.total_steps,
        step_title=active.title,
        watch=watch,
    ):
        return False
    done_step = mark_plan_step_done(repo_root, active.index)
    if done_step is None:
        return False
    print(f"✅ Шаг {done_step.index}/{plan.total_steps} отмечен выполненным: {done_step.title}")
    updated_plan = load_task_plan(repo_root)
    if updated_plan is not None and updated_plan.is_completed:
        _report_completed_plan()
        return False
    next_step = updated_plan.active_step if updated_plan is not None else None
    if updated_plan is not None and next_step is not None:
        print(
            f"💡 Рекомендуется начать новый чат для следующего шага "
            f"({next_step.index}/{updated_plan.total_steps}: {next_step.title})."
        )
        return True
    print("💡 Рекомендуется начать новый чат для следующего шага.")
    return False


def _print_watch_banner(ctx: _WatchCtx, init_clip: str) -> None:
    print(f"👀 [ai-apply --watch] Репозиторий: {ctx.repo_root}")
    if ctx.args.verify:
        mode_note = " (полный режим --full-verify)" if ctx.full_verify else ""
        print(f"   🔍 Автопроверка (--verify) включена{mode_note}.")
        if ctx.auto_diff_mode:
            print(f"   📎 Авто-diff ({ctx.auto_diff_mode}, с untracked) включён.")
    if ctx.args.allow_test:
        print("   🧪 Команда TEST: внутри REQUEST разрешена.")
    if is_patch_payload(init_clip) or is_request_payload(init_clip):
        print("ℹ️  В буфере уже есть патч/REQUEST! Нажмите Copy ещё раз или выполните 'ai-apply' разово.")
    print("   Жду новый патч/REQUEST в буфере обмена (Ctrl+C для выхода)...")


def _handle_watch_request(ctx: _WatchCtx, clip: str, cur_hash: str) -> None:
    print(f"\n🔎 REQUEST обнаружен ({time.strftime('%H:%M:%S')}):")
    rc, response = _handle_request(
        clip,
        ctx.repo_root,
        max_req_tokens=ctx.max_req_tokens,
        allow_test=ctx.args.allow_test,
        allow_secrets=ctx.args.allow_secrets,
        force_clipboard=True,
    )
    if rc == 0:
        if response:
            ctx.last_hash = _hash_text(read_clipboard())
            notify_user("ai-apply 📋", "Контекст готов — жми Ctrl+V")
        else:
            ctx.last_hash = cur_hash
            notify_user("ai-apply ⚠️", "Контекст выведен в терминал (буфер недоступен)")
    elif rc == 2:
        notify_user("ai-apply 🛑", "REQUEST заблокирован: найдены секреты")
    else:
        notify_user("ai-apply ⚠️", "Ошибка REQUEST — проверь терминал")


def _notify_post_verify(
    ctx: _WatchCtx,
    *,
    has_next_step: bool,
    is_full_gate: bool,
) -> None:
    if has_next_step:
        if ctx.next_step_ctx_runner is not None:
            ctx_rc = ctx.next_step_ctx_runner(ctx.repo_root)
            ctx.last_hash = _hash_text(read_clipboard())
            if ctx_rc == 0:
                notify_user(
                    "ai-apply ✅",
                    f"Шаг выполнен — контекст следующего шага в буфере ({ctx.repo_root.name})",
                )
            else:
                notify_user(
                    "ai-apply ⚠️",
                    f"Шаг выполнен, но ai-ctx code завершился ({ctx_rc})",
                )
            return
        notify_user("ai-apply ✅", f"Фиксы применены и проверены ({ctx.repo_root.name})")
        return
    if is_full_gate and ctx.auto_diff_mode and ctx.auto_diff_runner is not None:
        diff_rc = ctx.auto_diff_runner(ctx.repo_root, ctx.auto_diff_mode)
        ctx.last_hash = _hash_text(read_clipboard())
        if diff_rc == 0:
            notify_user(
                "ai-apply ✅",
                f"Проверено и diff ({ctx.auto_diff_mode}) в буфере ({ctx.repo_root.name})",
            )
        else:
            notify_user("ai-apply ⚠️", f"Проверено, но ai-diff завершился ({diff_rc})")
        return
    notify_user("ai-apply ✅", f"Фиксы применены и проверены ({ctx.repo_root.name})")


def _handle_watch_verify(
    ctx: _WatchCtx,
    clip: str,
    undo_snapshot: Path | None,
    *,
    full_verify: bool | None = None,
) -> None:
    step_key = _current_verify_step_key(ctx.repo_root)
    if step_key != ctx.verify_fail_step_key:
        ctx.verify_fail_step_key = step_key
        ctx.verify_fail_count = 0
        ctx.verify_fail_counts.clear()
    next_attempt = ctx.verify_fail_count + 1
    out_fail_sig: list[str] = []
    effective_full = (
        ctx.full_verify or bool(getattr(ctx.args, "full_verify", False))
        if full_verify is None
        else full_verify
    )
    verify_rc, is_full_gate = _invoke_verify_with_gate(
        ctx.repo_root,
        ctx.verify_cmd,
        undo_snapshot=undo_snapshot,
        full_verify=effective_full,
        verify_two_tier=ctx.verify_two_tier,
        verify_attempt=next_attempt,
        prev_fail_counts=ctx.verify_fail_counts,
        out_fail_sig=out_fail_sig,
    )
    if verify_rc != 0:
        ctx.verify_fail_count = next_attempt
        if out_fail_sig:
            sig = out_fail_sig[0]
            sig_attempt = ctx.verify_fail_counts.get(sig, 0) + 1
            ctx.verify_fail_counts[sig] = sig_attempt
        else:
            sig_attempt = next_attempt
        ctx.last_hash = _hash_text(read_clipboard())
        notify_msg = (
            f"Проверка упала (попытка {sig_attempt} подряд) — стоп-сигнал и лог в буфере"
            if sig_attempt >= _MAX_VERIFY_FAILURES_STOP
            else "Патч применён, но проверка упала — лог в буфере"
        )
        notify_user("ai-apply ⚠️", notify_msg)
        return
    ctx.verify_fail_count = 0
    ctx.verify_fail_counts.clear()
    has_next_step = bool(
        _maybe_handle_step_done(
            ctx.repo_root,
            clip,
            done=ctx.args.done,
            no_done=ctx.args.no_done,
            watch=True,
        )
    )
    _notify_post_verify(ctx, has_next_step=has_next_step, is_full_gate=is_full_gate)


def _summarize_patch_failures(errors: list[PatchFailure]) -> tuple[dict[str, int], bool]:
    failure_kinds: dict[str, int] = {}
    is_security = False
    for err in errors:
        kind = classify_patch_failure(err.reason, is_security=err.is_security)
        failure_kinds[kind] = failure_kinds.get(kind, 0) + 1
        if err.is_security or kind == "security":
            is_security = True
    return failure_kinds, is_security


def _compute_patch_telemetry(
    repo_root: Path,
    patch_text: str,
    *,
    rc: int,
    snap_out: list[Path],
    reject_errors: list[PatchFailure],
) -> tuple[int, int, int, dict[str, int], bool]:
    failure_kinds, is_security = _summarize_patch_failures(reject_errors)
    ops = parse_patch_ops(patch_text)
    failed = len(reject_errors) if reject_errors else (1 if rc != 0 else 0)
    touched_snap: set[str] = set()
    if snap_out:
        touched_snap = set(collect_snapshot_files(repo_root, snap_out[0])) | set(
            collect_snapshot_removed_files(repo_root, snap_out[0])
        )
    if rc == 0:
        applied = len(ops) if ops else 1
        if touched_snap:
            files = len(touched_snap)
        else:
            files = len({path for op in ops for path in _iter_patch_op_paths(op)})
    elif snap_out:
        applied = max(0, len(ops) - failed)
        files = len(touched_snap)
    else:
        applied = 0
        files = 0
    return applied, failed, files, failure_kinds, is_security


def _handle_watch_patch(ctx: _WatchCtx, clip: str) -> None:
    print(f"\n📥 Патч обнаружен ({time.strftime('%H:%M:%S')}):")
    snap_out: list[Path] = []
    reject_errors: list[PatchFailure] = []
    started = time.monotonic()
    rc = apply_patch_text(
        clip,
        ctx.repo_root,
        dry_run=ctx.args.dry_run,
        partial=ctx.args.partial,
        force_write=ctx.args.force_write,
        ignore_sha=ctx.args.ignore_sha,
        mode="watch",
        out_snapshot=snap_out,
        snapshot_writer=create_undo_snapshot,
        out_errors=reject_errors,
    )
    if not ctx.args.dry_run and rc != 2 and clip.strip():
        applied, failed, files, failure_kinds, is_security = _compute_patch_telemetry(
            ctx.repo_root,
            clip,
            rc=rc,
            snap_out=snap_out,
            reject_errors=reject_errors,
        )
        record_patch_event(
            ctx.repo_root,
            rc=rc,
            source="watch",
            applied=applied,
            failed=failed,
            files=files,
            failure_kinds=failure_kinds,
            duration_ms=max(0, int((time.monotonic() - started) * 1000)),
            extra={"is_security": is_security},
        )
    if rc != 0:
        copied = rc == 1 and _send_patch_reject_feedback(reject_errors)
        if copied:
            ctx.last_hash = _hash_text(read_clipboard())
        notify_msg = (
            "Патч отклонён — причина в буфере"
            if copied
            else "Патч отклонён — проверь терминал"
        )
        notify_user("ai-apply ⚠️", notify_msg)
        return
    if ctx.args.dry_run:
        notify_user(
            "ai-apply 🧪",
            f"Dry-run пройден в {ctx.repo_root.name} (изменения не записаны)",
        )
        return
    if not ctx.args.verify:
        notify_user("ai-apply ✅", f"Фиксы применены в {ctx.repo_root.name}")
        return
    _handle_watch_verify(
        ctx,
        clip,
        snap_out[0] if snap_out else None,
        full_verify=ctx.full_verify or bool(getattr(ctx.args, "full_verify", False)),
    )


def _process_watch_clipboard(ctx: _WatchCtx, clip: str, cur_hash: str) -> None:
    has_patch = is_patch_payload(clip)
    has_req = is_request_payload(clip)
    if has_patch and has_req:
        msg = (
            "Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — "
            "правки отклонены, чтобы не менять код на неполном контексте."
        )
        print(
            f"\n⚠️  Смешанный ответ ({time.strftime('%H:%M:%S')}): "
            "REQUEST + FILE/WRITE — пропущено."
        )
        if _send_patch_reject_feedback(
            [PatchFailure(idx=0, rel_path="", reason=msg, is_security=False)]
        ):
            ctx.last_hash = _hash_text(read_clipboard())
        notify_user("ai-apply ⚠️", "Смешанный REQUEST и патч — не применено")
        print("\n👀 Жду следующий патч/REQUEST...")
    elif has_req:
        _handle_watch_request(ctx, clip, cur_hash)
        print("\n👀 Жду следующий патч/REQUEST...")
    elif has_patch:
        _handle_watch_patch(ctx, clip)
        print("\n👀 Жду следующий патч/REQUEST...")


def _run_watch_poll_loop(ctx: _WatchCtx) -> None:
    while True:
        clip = read_clipboard()
        cur_hash = _hash_text(clip)
        if cur_hash != ctx.last_hash:
            ctx.last_hash = cur_hash
            _process_watch_clipboard(ctx, clip, cur_hash)
        time.sleep(0.5)


def _watch_loop(
    repo_root: Path,
    args: argparse.Namespace,
    verify_cmd: str | Sequence[str] | None,
    max_req_tokens: int,
    auto_diff_mode: str = "",
    *,
    auto_diff_runner: AutoDiffRunner | None = None,
    next_step_ctx_runner: NextStepCtxRunner | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
) -> int:
    init_clip = read_clipboard()
    ctx = _WatchCtx(
        repo_root=repo_root,
        args=args,
        verify_cmd=verify_cmd,
        max_req_tokens=max_req_tokens,
        auto_diff_mode=auto_diff_mode,
        auto_diff_runner=auto_diff_runner,
        last_hash=_hash_text(init_clip),
        full_verify=full_verify or bool(getattr(args, "full_verify", False)),
        verify_two_tier=verify_two_tier,
        next_step_ctx_runner=next_step_ctx_runner,
    )
    _print_watch_banner(ctx, init_clip)
    try:
        _run_watch_poll_loop(ctx)
    except KeyboardInterrupt:
        print("\n👋 Watch остановлен.")
        return 0
    return 0
