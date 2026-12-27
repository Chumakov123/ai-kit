from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ai_kit.core.cli_io import estimate_tokens, should_use_stdout
from ai_kit.core.clipboard import (
    confirm_step_notification,
    notify_user,
    read_clipboard,
    write_clipboard,
)
from ai_kit.core.contracts import (
    fence_for_text,
    is_patch_payload,
    is_request_payload,
    normalize_newlines,
)
from ai_kit.core.git_repo import safe_resolve_repo_path
from ai_kit.core.patcher import apply_patch_text, parse_patch_ops
from ai_kit.core.request import execute_request_text
from ai_kit.core.task_plan import (
    MAP_FILE_REL,
    TASK_FILE_REL,
    archive_plan,
    load_task_plan,
    mark_plan_step_done,
)
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin
from ai_kit.core.undo import _snapshot_sha_lines, _sync_undo_snapshot_shas, create_undo_snapshot
from ai_kit.core.verify_output import (
    check_python_syntax,
    collect_snapshot_py_files,
    compact_verify_error,
    write_last_test_log,
)

_MAX_VERIFY_ERROR_LINES = 75
_WATCH_CONFIRM_TIMEOUT_SEC = 10
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

AutoDiffRunner = Callable[[Path, str], int]

__all__ = [
    "AutoDiffRunner",
    "_handle_request",
    "_invoke_verify",
    "_maybe_handle_step_done",
    "_patch_touches_task_file",
    "_watch_loop",
    "run_verify",
]


@dataclass(slots=True)
class _WatchCtx:
    repo_root: Path
    args: argparse.Namespace
    verify_cmd: str | None
    max_req_tokens: int
    auto_diff_mode: str
    auto_diff_runner: AutoDiffRunner | None
    last_hash: str


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _send_verify_feedback(
    cmd_label: str, returncode: int, short_err: str, repo_root: Path, undo_snapshot: Path | None
) -> None:
    fence = fence_for_text(short_err)
    sha_lines = _snapshot_sha_lines(repo_root, undo_snapshot)
    sha_section = "Актуальные [sha:] затронутых файлов:\n" + "\n".join(sha_lines) + "\n" if sha_lines else ""
    feedback = (
        f"После применения патча проверка `{cmd_label}` упала (exit {returncode}).\n"
        f"{sha_section}"
        "Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE (или WRITE) "
        "внутри блока ```text (или ````text, если внутри есть ```):\n"
        f"{fence}text\n{short_err}\n{fence}\n"
    )
    write_clipboard(feedback)
    print("📋 Сжатый лог ошибки скопирован в буфер — вставьте в чат (Ctrl+V).", file=sys.stderr)


def _build_verify_commands(
    repo_root: Path, verify_cmd: str | None
) -> tuple[list[tuple[str, list[str]]], bool, str | None]:
    if verify_cmd:
        shell_cmd = (
            ["cmd", "/c", verify_cmd]
            if os.name == "nt"
            else ["bash" if shutil.which("bash") else "sh", "-c", verify_cmd]
        )
        return [(verify_cmd, shell_cmd)], "pytest" in verify_cmd.lower(), None
    gradle_runner = find_gradle_runner(repo_root, ["ktlintCheck", "detekt", "--continue"], use_rtk=True)
    if gradle_runner is not None:
        return [gradle_runner], False, None
    if not (repo_root / "pyproject.toml").is_file():
        return [], False, None
    commands: list[tuple[str, list[str]]] = []
    pytest_exe = resolve_venv_bin(repo_root, "pytest")
    ruff_exe = resolve_venv_bin(repo_root, "ruff")
    if pytest_exe:
        commands.append(("pytest -q --tb=short", [pytest_exe, "-q", "--tb=short"]))
    if ruff_exe:
        commands.append(("ruff check .", [ruff_exe, "check", "."]))
    return commands, bool(pytest_exe), ruff_exe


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


def _check_syntax_before_pytest(
    repo_root: Path, changed_py: list[str], undo_snapshot: Path | None
) -> bool:
    syntax_errors = check_python_syntax(repo_root, changed_py)
    if not syntax_errors:
        return True
    short_err = "\n\n".join(syntax_errors)
    print("❌ SyntaxError перед запуском pytest:", file=sys.stderr)
    print(short_err, file=sys.stderr)
    write_last_test_log(repo_root, f"=== ast.parse (exit 1) ===\n{short_err}")
    _send_verify_feedback("ast.parse", 1, short_err, repo_root, undo_snapshot)
    return False


def _maybe_run_ruff_autofix(
    repo_root: Path,
    ruff_exe: str | None,
    *,
    allow_autofix: bool,
    undo_snapshot: Path | None,
    changed_py: list[str],
) -> None:
    if not ruff_exe or not allow_autofix:
        return
    fix_targets = changed_py if undo_snapshot is not None else ["."]
    if not fix_targets:
        return
    print(f"🔧 Автоисправление: ruff check --fix {' '.join(fix_targets)}")
    with suppress(subprocess.SubprocessError, OSError):
        subprocess.run(
            [ruff_exe, "check", "--fix", *fix_targets],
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


def run_verify(
    repo_root: Path,
    verify_cmd: str | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
) -> int:
    commands, will_run_pytest, ruff_exe = _build_verify_commands(repo_root, verify_cmd)
    changed_py = collect_snapshot_py_files(repo_root, undo_snapshot)
    if will_run_pytest and changed_py and not _check_syntax_before_pytest(
        repo_root, changed_py, undo_snapshot
    ):
        return 1
    _maybe_run_ruff_autofix(
        repo_root,
        ruff_exe,
        allow_autofix=allow_autofix,
        undo_snapshot=undo_snapshot,
        changed_py=changed_py,
    )
    if not commands:
        print("ℹ️  --verify: команды проверки не найдены (gradlew / pyproject.toml / --verify-cmd).")
        return 0
    failures: list[_VerifyFailure] = []
    for cmd_label, cmd in commands:
        print(f"🔍 Проверяю: {cmd_label}")
        res = _run_single_verify_cmd(repo_root, cmd_label, cmd)
        if res.returncode != 0:
            failures.append(
                _VerifyFailure(cmd_label, res.returncode, _clean_verify_output(res.stdout))
            )
    if not failures:
        print("✅ Verify: OK")
        return 0
    short_err, _ = _aggregate_verify_failures(repo_root, failures)
    first_rc = failures[0].returncode
    failed_label = ", ".join(item.cmd_label for item in failures)
    print(f"❌ Verify упал (exit {first_rc}):", file=sys.stderr)
    if short_err:
        print(short_err, file=sys.stderr)
    _send_verify_feedback(failed_label, first_rc, short_err, repo_root, undo_snapshot)
    return first_rc


_REAL_RUN_VERIFY = run_verify


def _invoke_verify(
    repo_root: Path,
    verify_cmd: str | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
) -> int:
    if run_verify is _REAL_RUN_VERIFY:
        return run_verify(repo_root, verify_cmd, allow_autofix=allow_autofix, undo_snapshot=undo_snapshot)
    return run_verify(repo_root, verify_cmd)


def _handle_request(
    payload: str,
    repo_root: Path,
    *,
    max_req_tokens: int,
    allow_test: bool,
    allow_secrets: bool = False,
    force_clipboard: bool,
) -> tuple[int, str]:
    rc, response = execute_request_text(
        payload, repo_root, max_tokens=max_req_tokens, allow_test=allow_test, allow_secrets=allow_secrets
    )
    if rc != 0:
        if rc == 2:
            print("🛑 REQUEST отклонён проверкой секретов.", file=sys.stderr)
        elif response:
            print(f"❌ {response}", file=sys.stderr)
        return rc, ""
    tokens = estimate_tokens(response)
    if not force_clipboard and should_use_stdout(False):
        sys.stdout.write(response if response.endswith("\n") else response + "\n")
        return 0, response
    if write_clipboard(response):
        print(f"📋 Контекст по REQUEST скопирован (~{tokens} токенов) — вставьте в чат (Ctrl+V).")
        return 0, response
    print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
    sys.stdout.write(response if response.endswith("\n") else response + "\n")
    return 0, ""


def _patch_touches_task_file(patch_text: str, repo_root: Path) -> bool:
    repo_root_resolved = repo_root.resolve()
    is_nt = os.name == "nt"
    target_rels = tuple(
        rel.casefold() if is_nt else rel for rel in (TASK_FILE_REL, MAP_FILE_REL)
    )
    for op in parse_patch_ops(patch_text):
        if op.op_type not in ("PATCH", "WRITE") or not op.rel_path:
            continue
        resolved = safe_resolve_repo_path(repo_root_resolved, op.rel_path, reject_symlinks=True)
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


def _report_completed_plan(repo_root: Path) -> None:
    archived = archive_plan(repo_root)
    if archived is not None:
        try:
            archived_label = archived.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            archived_label = str(archived)
        print(f"📦 Все шаги выполнены — план архивирован в {archived_label}.")
    else:
        print(
            "⚠️  Все шаги выполнены, но не удалось архивировать .ai/current-task.md.",
            file=sys.stderr,
        )
    print("💡 План завершён. Рекомендуется начать новый чат для следующей задачи.")


def _maybe_handle_step_done(
    repo_root: Path,
    patch_text: str,
    *,
    done: bool = False,
    no_done: bool = False,
    watch: bool = False,
) -> None:
    if no_done or _patch_touches_task_file(patch_text, repo_root):
        return
    plan = load_task_plan(repo_root)
    if plan is None or not plan.has_checklist or plan.active_step is None:
        return
    active = plan.active_step
    if not done and not _confirm_step_done(
        active.index,
        plan.total_steps,
        step_title=active.title,
        watch=watch,
    ):
        return
    done_step = mark_plan_step_done(repo_root, active.index)
    if done_step is None:
        return
    print(f"✅ Шаг {done_step.index}/{plan.total_steps} отмечен выполненным: {done_step.title}")
    updated_plan = load_task_plan(repo_root)
    if updated_plan is not None and updated_plan.is_completed:
        _report_completed_plan(repo_root)
        return
    next_step = updated_plan.active_step if updated_plan is not None else None
    if updated_plan is not None and next_step is not None:
        print(
            f"💡 Рекомендуется начать новый чат для следующего шага "
            f"({next_step.index}/{updated_plan.total_steps}: {next_step.title})."
        )
    else:
        print("💡 Рекомендуется начать новый чат для следующего шага.")


def _print_watch_banner(ctx: _WatchCtx, init_clip: str) -> None:
    print(f"👀 [ai-apply --watch] Репозиторий: {ctx.repo_root}")
    if ctx.args.verify:
        print("   🔍 Автопроверка (--verify) включена.")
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


def _handle_watch_verify(ctx: _WatchCtx, clip: str, undo_snapshot: Path | None) -> None:
    if _invoke_verify(ctx.repo_root, ctx.verify_cmd, undo_snapshot=undo_snapshot) != 0:
        ctx.last_hash = _hash_text(read_clipboard())
        notify_user("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")
        return
    if ctx.auto_diff_mode and ctx.auto_diff_runner is not None:
        diff_rc = ctx.auto_diff_runner(ctx.repo_root, ctx.auto_diff_mode)
        ctx.last_hash = _hash_text(read_clipboard())
        if diff_rc == 0:
            notify_user(
                "ai-apply ✅",
                f"Проверено и diff ({ctx.auto_diff_mode}) в буфере ({ctx.repo_root.name})",
            )
        else:
            notify_user("ai-apply ⚠️", f"Проверено, но ai-diff завершился ({diff_rc})")
    else:
        notify_user("ai-apply ✅", f"Фиксы применены и проверены ({ctx.repo_root.name})")
    _maybe_handle_step_done(
        ctx.repo_root,
        clip,
        done=ctx.args.done,
        no_done=ctx.args.no_done,
        watch=True,
    )


def _handle_watch_patch(ctx: _WatchCtx, clip: str) -> None:
    print(f"\n📥 Патч обнаружен ({time.strftime('%H:%M:%S')}):")
    snap_out: list[Path] = []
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
    )
    if rc != 0:
        notify_user("ai-apply ⚠️", "Патч отклонён — проверь терминал")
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
    _handle_watch_verify(ctx, clip, snap_out[0] if snap_out else None)


def _process_watch_clipboard(ctx: _WatchCtx, clip: str, cur_hash: str) -> None:
    has_patch = is_patch_payload(clip)
    has_req = is_request_payload(clip)
    if has_patch and has_req:
        print(f"\n⚠️  Смешанный ответ ({time.strftime('%H:%M:%S')}): REQUEST + FILE/WRITE — пропущено.")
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
    verify_cmd: str | None,
    max_req_tokens: int,
    auto_diff_mode: str = "",
    *,
    auto_diff_runner: AutoDiffRunner | None = None,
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
    )
    _print_watch_banner(ctx, init_clip)
    try:
        _run_watch_poll_loop(ctx)
    except KeyboardInterrupt:
        print("\n👋 Watch остановлен.")
        return 0
    return 0
