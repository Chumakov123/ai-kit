from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from ai_kit.commands import diff as diff_mod
from ai_kit.core.clipboard import read_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import is_patch_payload, is_request_payload
from ai_kit.core.git_repo import find_repo_root
from ai_kit.core.patcher import PatchFailure
from ai_kit.core.patcher import apply_patch_text as _core_apply_patch_text
from ai_kit.core.task_plan import TASK_FILE_REL, archive_plan
from ai_kit.core.telemetry import (
    TELEMETRY_FILE_REL,
    format_telemetry_stats,
    load_telemetry_events,
    record_patch_event,
    summarize_telemetry,
)
from ai_kit.core.undo import create_undo_snapshot, undo_last_patch
from ai_kit.core.watcher import (
    NextStepCtxRunner,
    _accepts_kwarg,
    _compute_patch_telemetry,
    _handle_request,
    _invoke_verify,
    _invoke_verify_with_gate,
    _maybe_handle_step_done,
    _watch_loop,
)

__all__ = ["apply_patch_text", "build_parser", "main"]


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
    out_errors: list[PatchFailure] | None = None,
) -> int:
    return _core_apply_patch_text(
        patch_text,
        repo_root,
        dry_run=dry_run,
        partial=partial,
        force_write=force_write,
        ignore_sha=ignore_sha,
        mode=mode,
        out_snapshot=out_snapshot,
        snapshot_writer=create_undo_snapshot,
        out_errors=out_errors,
    )


def _resolve_auto_diff_mode(args: argparse.Namespace, cfg_auto_diff: str) -> str:
    if args.no_diff:
        return ""
    if args.diff:
        return str(args.diff)
    return cfg_auto_diff if cfg_auto_diff in ("review", "commit", "agent") else ""


def _run_auto_diff(repo_root: Path, mode: str) -> int:
    diff_argv = ["--untracked"]
    if mode in ("commit", "agent"):
        diff_argv.append(f"--{mode}")
    print(f"📎 Авто-diff ({mode}, с untracked) -> буфер обмена...")
    rc = diff_mod.main(diff_argv, include_untracked=True, force_clipboard=True, repo_root=repo_root)
    if rc != 0:
        print(f"⚠️  ai-diff завершился с кодом {rc}.", file=sys.stderr)
    return rc


def _run_next_step_ctx(repo_root: Path) -> int:
    ai_ctx_bin = shutil.which("ai-ctx")
    cmd = (
        [ai_ctx_bin, "code", "--clipboard"]
        if ai_ctx_bin
        else [sys.executable, "-m", "ai_kit.commands.ctx", "code", "--clipboard"]
    )
    print("📋 Готовлю контекст следующего шага (ai-ctx code) -> буфер обмена...")
    try:
        res = subprocess.run(
            cmd,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except OSError as exc:
        print(f"⚠️  Не удалось запустить ai-ctx code: {exc}", file=sys.stderr)
        return 1
    if res.returncode != 0:
        print(f"⚠️  ai-ctx code завершился с кодом {res.returncode}.", file=sys.stderr)
    return res.returncode


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer (> 0)")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-apply", description="Apply AI SEARCH/REPLACE, WRITE & REQUEST blocks")
    p.add_argument("-w", "--watch", action="store_true", help="Watch clipboard and apply patches/REQUEST automatically")
    p.add_argument("-n", "--dry-run", action="store_true", help="Validate and preview without writing files")
    p.add_argument("--undo", action="store_true", help="Rollback the latest applied patch snapshot (LIFO)")
    p.add_argument("--partial", action="store_true", help="Apply valid hunks even if some hunks fail")
    p.add_argument("--force-write", action="store_true", help="Allow WRITE: to overwrite existing files outside .ai/")
    p.add_argument("--ignore-sha", action="store_true", help="Ignore [sha:...] drift checks on FILE: headers")
    p.add_argument("--allow-test", action="store_true", help="Allow TEST: directives inside REQUEST blocks")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort REQUEST if secret scanner flags context")
    p.add_argument(
        "--max-req-tokens",
        type=_positive_int,
        default=None,
        help="Token budget for REQUEST responses (overrides config max_req_tokens/max_tokens_ctx)",
    )
    p.add_argument("--verify", action="store_true", help="Run verification after applying (ai-gradle / gradlew / pytest)")
    p.add_argument("--verify-cmd", default="", help="Custom shell command for --verify")
    p.add_argument(
        "--full-verify",
        action="store_true",
        help="Always run full verification instead of fast two-tier verify",
    )
    p.add_argument(
        "--diff",
        nargs="?",
        const="review",
        choices=("review", "commit", "agent"),
        default=None,
        help="Run ai-diff --untracked to clipboard after successful --verify (default mode: review)",
    )
    p.add_argument(
        "--no-diff",
        action="store_true",
        help="Disable auto-diff even if auto_diff is enabled in config",
    )
    p.add_argument(
        "--done",
        action="store_true",
        help="Mark active checklist step in .ai/current-task.md as done after green --verify",
    )
    p.add_argument(
        "--no-done",
        action="store_true",
        help="Do not mark or prompt to mark active checklist step as done",
    )
    p.add_argument(
        "--archive",
        action="store_true",
        help="Archive .ai/current-task.md to .ai/archive/ and clear .ai/current-map.md",
    )
    p.add_argument(
        "--stats",
        action="store_true",
        help="Show summary metrics from .ai/telemetry.jsonl",
    )
    return p


def _run_archive_command(repo_root: Path, args: argparse.Namespace) -> int:
    if args.watch or args.undo:
        print("❌ Флаг --archive нельзя использовать вместе с --watch или --undo.", file=sys.stderr)
        return 1
    task_file = repo_root / TASK_FILE_REL
    if not task_file.is_file():
        print(f"ℹ️  Файл {TASK_FILE_REL} не найден — нечего архивировать.", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"🔎 Dry-run: план {TASK_FILE_REL} будет архивирован в .ai/archive/.")
        return 0
    archived = archive_plan(repo_root)
    if archived is None:
        print(f"❌ Не удалось архивировать {TASK_FILE_REL}.", file=sys.stderr)
        return 1
    try:
        archived_label = archived.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        archived_label = str(archived)
    print(f"📦 План архивирован в {archived_label}.")
    return 0


def _run_stats_command(repo_root: Path, args: argparse.Namespace) -> int:
    if args.watch or args.undo or args.archive:
        print(
            "❌ Флаг --stats нельзя использовать вместе с --watch, --undo или --archive.",
            file=sys.stderr,
        )
        return 1
    events, corrupt_lines = load_telemetry_events(repo_root)
    if not events and corrupt_lines == 0:
        print(f"ℹ️  Телеметрия отсутствует или пуста ({TELEMETRY_FILE_REL.as_posix()}).")
        return 0
    summary = summarize_telemetry(events, corrupt_lines=corrupt_lines)
    print(format_telemetry_stats(summary))
    return 0


def _run_undo_command(
    repo_root: Path,
    args: argparse.Namespace,
    verify_cmd: str | Sequence[str] | None,
    *,
    verify_two_tier: bool = False,
) -> int:
    if args.watch:
        print("❌ Флаги --undo и --watch нельзя использовать вместе.", file=sys.stderr)
        return 1
    rc = undo_last_patch(
        repo_root,
        dry_run=args.dry_run,
        ignore_sha=args.ignore_sha,
        force_write=args.force_write,
    )
    if rc == 0 and not args.dry_run and args.verify:
        if _accepts_kwarg(_invoke_verify, "verify_two_tier"):
            return _invoke_verify(
                repo_root,
                verify_cmd,
                allow_autofix=False,
                full_verify=args.full_verify,
                verify_two_tier=verify_two_tier,
            )
        return _invoke_verify(
            repo_root,
            verify_cmd,
            allow_autofix=False,
            full_verify=args.full_verify,
        )
    return rc


def _record_once_patch_telemetry(
    repo_root: Path,
    payload: str,
    *,
    rc: int,
    dry_run: bool,
    snap_out: list[Path],
    reject_errors: list[PatchFailure],
    started: float,
) -> None:
    if dry_run or rc == 2 or not payload.strip():
        return
    applied, failed, files, failure_kinds, is_security = _compute_patch_telemetry(
        repo_root,
        payload,
        rc=rc,
        snap_out=snap_out,
        reject_errors=reject_errors,
    )
    record_patch_event(
        repo_root,
        rc=rc,
        source="once",
        applied=applied,
        failed=failed,
        files=files,
        failure_kinds=failure_kinds,
        duration_ms=max(0, int((time.monotonic() - started) * 1000)),
        extra={"is_security": is_security},
    )


def _call_verify_with_gate(
    repo_root: Path,
    verify_cmd: str | Sequence[str] | None,
    *,
    undo_snapshot: Path | None,
    full_verify: bool,
    verify_two_tier: bool,
) -> tuple[int, bool]:
    if _accepts_kwarg(_invoke_verify_with_gate, "verify_two_tier"):
        return _invoke_verify_with_gate(
            repo_root,
            verify_cmd,
            undo_snapshot=undo_snapshot,
            full_verify=full_verify,
            verify_two_tier=verify_two_tier,
            invoker=_invoke_verify,
        )
    return _invoke_verify_with_gate(
        repo_root,
        verify_cmd,
        undo_snapshot=undo_snapshot,
        full_verify=full_verify,
        invoker=_invoke_verify,
    )


def _run_once(
    repo_root: Path,
    args: argparse.Namespace,
    verify_cmd: str | Sequence[str] | None,
    max_req_tokens: int,
    auto_diff_mode: str,
    *,
    next_step_ctx_runner: NextStepCtxRunner | None = None,
    full_verify: bool = False,
    verify_two_tier: bool = False,
) -> int:
    payload = sys.stdin.read() if not sys.stdin.isatty() else read_clipboard()
    has_patch = is_patch_payload(payload)
    has_req = is_request_payload(payload)
    if has_patch and has_req:
        print(
            "❌ Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — "
            "правки отклонены, чтобы не менять код на неполном контексте.",
            file=sys.stderr,
        )
        return 1
    if has_req:
        rc, _ = _handle_request(
            payload,
            repo_root,
            max_req_tokens=max_req_tokens,
            allow_test=args.allow_test,
            allow_secrets=args.allow_secrets,
            force_clipboard=False,
        )
        return rc
    snap_out: list[Path] = []
    reject_errors: list[PatchFailure] = []
    started = time.monotonic()
    rc = apply_patch_text(
        payload,
        repo_root,
        dry_run=args.dry_run,
        partial=args.partial,
        force_write=args.force_write,
        ignore_sha=args.ignore_sha,
        mode="once",
        out_snapshot=snap_out,
        out_errors=reject_errors,
    )
    _record_once_patch_telemetry(
        repo_root,
        payload,
        rc=rc,
        dry_run=args.dry_run,
        snap_out=snap_out,
        reject_errors=reject_errors,
        started=started,
    )
    if rc != 0 or args.dry_run or not args.verify:
        return rc
    rc, is_full_gate = _call_verify_with_gate(
        repo_root,
        verify_cmd,
        undo_snapshot=snap_out[0] if snap_out else None,
        full_verify=full_verify,
        verify_two_tier=verify_two_tier,
    )
    if rc == 0:
        has_next_step = bool(
            _maybe_handle_step_done(repo_root, payload, done=args.done, no_done=args.no_done)
        )
        if has_next_step:
            if next_step_ctx_runner is not None:
                next_step_ctx_runner(repo_root)
        elif is_full_gate and auto_diff_mode:
            _run_auto_diff(repo_root, auto_diff_mode)
    return rc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cli_verify_cmd = args.verify_cmd.strip()
    if cli_verify_cmd or args.full_verify:
        args.verify = True
    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1
    cfg = load_config(repo_root)
    verify_cmd: str | Sequence[str] | None = cli_verify_cmd or cfg.verify_cmds or cfg.verify_cmd
    cfg_max_req = cfg.max_req_tokens if cfg.max_req_tokens is not None else cfg.max_tokens_ctx
    max_req_tokens = args.max_req_tokens if args.max_req_tokens is not None else cfg_max_req
    auto_diff_mode = _resolve_auto_diff_mode(args, cfg.auto_diff)
    if args.stats:
        return _run_stats_command(repo_root, args)
    if args.archive:
        return _run_archive_command(repo_root, args)
    if args.undo:
        return _run_undo_command(
            repo_root,
            args,
            verify_cmd,
            verify_two_tier=cfg.verify_two_tier,
        )
    if args.watch:
        if _accepts_kwarg(_watch_loop, "verify_two_tier"):
            return _watch_loop(
                repo_root,
                args,
                verify_cmd,
                max_req_tokens,
                auto_diff_mode,
                auto_diff_runner=_run_auto_diff,
                next_step_ctx_runner=_run_next_step_ctx,
                full_verify=args.full_verify,
                verify_two_tier=cfg.verify_two_tier,
            )
        return _watch_loop(
            repo_root,
            args,
            verify_cmd,
            max_req_tokens,
            auto_diff_mode,
            auto_diff_runner=_run_auto_diff,
            next_step_ctx_runner=_run_next_step_ctx,
            full_verify=args.full_verify,
        )
    return _run_once(
        repo_root,
        args,
        verify_cmd,
        max_req_tokens,
        auto_diff_mode,
        next_step_ctx_runner=_run_next_step_ctx,
        full_verify=args.full_verify,
        verify_two_tier=cfg.verify_two_tier,
    )


if __name__ == "__main__":
    sys.exit(main())
