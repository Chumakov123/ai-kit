from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from ai_kit.core.cli_io import estimate_tokens
from ai_kit.core.config import AiKitConfig, RunConfig, load_config
from ai_kit.core.context_gc import (
    ContextGcConfig,
    GcStats,
    TrackedMessage,
    apply_context_gc,
    build_rebuild_messages,
    count_gc_refetches,
)
from ai_kit.core.contracts import is_patch_payload, is_request_payload, normalize_newlines
from ai_kit.core.git_repo import find_repo_root, run_git, safe_resolve_repo_path
from ai_kit.core.llm_client import (
    ChatMessage,
    LlmClientError,
    LlmTurnResult,
    send_chat_turn_result,
    validate_backend_config,
)
from ai_kit.core.patcher import PatchFailure, apply_patch_text
from ai_kit.core.request import RequestOp, execute_request_text, parse_request_ops
from ai_kit.core.secrets import check_secrets
from ai_kit.core.task_plan import (
    TASK_FILE_REL,
    TaskPlan,
    TaskStep,
    load_task_plan,
    mark_plan_step_done,
)
from ai_kit.core.telemetry import TELEMETRY_FILE_REL, record_run_event
from ai_kit.core.undo import create_undo_snapshot
from ai_kit.core.verify_output import LAST_TEST_LOG_REL
from ai_kit.core.watcher import (
    _accepts_kwarg,
    _patch_touches_task_file,
    format_patch_reject_feedback,
    run_verify_headless,
)

LAST_RUN_LOG_REL = Path(".ai") / "last-run.log"
_MAX_VERIFY_FAILURES_STOP = 2
_MAX_VERIFY_TOTAL_FAILURES_STOP = 5
_MAX_STATUS_FILES = 10
_MAX_FALLBACK_SIG_LEN = 120
_MAX_STDERR_DETAIL = 400
_MAX_REQUEST_OPS_DISPLAY = 4
_MAX_OP_ARG_LEN = 32
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
_REFUSAL_FINISH_REASONS = frozenset({"refusal"})

__all__ = ["LAST_RUN_LOG_REL", "build_parser", "main"]


@dataclass(frozen=True, slots=True)
class _RunOptions:
    run_cfg: RunConfig
    max_req_tokens: int
    dry_run: bool
    allow_test: bool
    allow_secrets: bool
    partial: bool
    force_write: bool
    ignore_sha: bool
    run_diff: bool
    verbose: bool = False
    max_verify_attempts: int = _MAX_VERIFY_TOTAL_FAILURES_STOP
    context_gc: bool = True


@dataclass(slots=True)
class _RunStats:
    turns: int = 0
    verify_failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    has_estimated: bool = False
    duration_ms: int = 0
    gc_masked_msgs: int = 0
    gc_saved_tokens: int = 0
    ctx_rebuilds: int = 0
    gc_refetches: int = 0

    def add_usage(self, result: LlmTurnResult) -> None:
        self.input_tokens += result.usage.input_tokens
        self.output_tokens += result.usage.output_tokens
        self.thought_tokens += result.usage.thought_tokens
        if result.usage.estimated:
            self.has_estimated = True
        self.duration_ms += max(0, result.duration_ms)

    def add_stats(self, other: _RunStats) -> None:
        self.turns += other.turns
        self.verify_failures += other.verify_failures
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.thought_tokens += other.thought_tokens
        if other.has_estimated:
            self.has_estimated = True
        self.duration_ms += other.duration_ms
        self.gc_masked_msgs += other.gc_masked_msgs
        self.gc_saved_tokens += other.gc_saved_tokens
        self.ctx_rebuilds += other.ctx_rebuilds
        self.gc_refetches += other.gc_refetches


@dataclass(slots=True)
class _AbortDiag:
    reason: str = ""
    detail: str = ""
    last_undo_snapshot: Path | None = None


@dataclass(frozen=True, slots=True)
class _TurnOutcome:
    rc: int
    step_done: bool
    feedback: str | None
    verify_fail_count: int
    label: str
    feedback_kind: str = ""
    verify_failed: bool = False
    stop_reason: str = ""
    stop_detail: str = ""
    undo_snapshot: Path | None = None


class _RunLog:
    def __init__(self, repo_root: Path, *, verbose: bool = False) -> None:
        self._repo_root = repo_root
        self._verbose = verbose
        self._path: Path | None = None
        self._disabled = False
        self._warned = False

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"⚠️  {message}", file=sys.stderr)

    def _ensure_trailing_lf(self, text: str) -> str:
        normalized = normalize_newlines(text)
        return normalized if normalized.endswith("\n") else f"{normalized}\n"

    def open(self, header: str) -> None:
        content = self._ensure_trailing_lf(header)
        if self._verbose:
            print(content, end="")
        rel_posix = LAST_RUN_LOG_REL.as_posix()
        resolved = safe_resolve_repo_path(self._repo_root, rel_posix, reject_symlinks=True)
        if resolved is None:
            self._disabled = True
            self._warn_once(
                f"Не удалось безопасно открыть {rel_posix} "
                "(симлинк или путь вне репозитория) — запись лога отключена."
            )
            return
        path, _ = resolved
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                self._disabled = True
                self._warn_once(f"Путь {rel_posix} является директорией — запись лога отключена.")
                return
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            self._path = path
        except OSError as exc:
            self._disabled = True
            self._warn_once(f"Не удалось записать {rel_posix}: {exc}")

    def write(self, text: str, *, echo: bool = True) -> None:
        content = self._ensure_trailing_lf(text)
        if self._verbose and echo:
            print(content, end="")
        if self._disabled or self._path is None:
            return
        try:
            with self._path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
        except OSError as exc:
            self._disabled = True
            self._warn_once(f"Не удалось дописать {LAST_RUN_LOG_REL.as_posix()}: {exc}")


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer (> 0)")
    return value


def _add_backend_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Validate plan, ai-ctx output, secrets, and backend config without API calls or writes",
    )
    p.add_argument(
        "--backend",
        default="",
        help="Override [run].backend (openai|gemini|anthropic|cli)",
    )
    p.add_argument("--model", default="", help="Override [run].model")
    p.add_argument("--base-url", default="", help="Override [run].base_url")
    p.add_argument("--api-key-env", default="", help="Override [run].api_key_env")
    p.add_argument("--cli-cmd", default="", help="Override [run].cli_cmd")
    p.add_argument("--timeout", type=_positive_int, default=None, help="Override [run].timeout_sec")


def _add_run_limit_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-turns",
        type=_positive_int,
        default=None,
        help="Max LLM turns per step (default: 8 or [run].max_turns)",
    )
    p.add_argument(
        "--max-total-turns",
        type=_positive_int,
        default=None,
        help="Optional global cap on LLM turns across all steps",
    )
    p.add_argument(
        "--max-req-tokens",
        type=_positive_int,
        default=None,
        help="Token budget for REQUEST responses",
    )
    p.add_argument(
        "--max-verify-attempts",
        type=_positive_int,
        default=_MAX_VERIFY_TOTAL_FAILURES_STOP,
        help=(
            "Max total verification failures allowed per step before stopping "
            f"(default: {_MAX_VERIFY_TOTAL_FAILURES_STOP})"
        ),
    )
    p.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run verification after applying patches (enabled by default)",
    )
    p.add_argument(
        "--full-verify",
        action="store_true",
        help="Always run full verification instead of fast two-tier verify",
    )
    p.add_argument("--verify-cmd", default="", help="Custom shell command for verification")


def _add_policy_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--allow-test",
        action="store_true",
        help="Allow TEST: directives inside REQUEST blocks",
    )
    p.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Allow sending payloads even if secret scanner flags content",
    )
    p.add_argument(
        "--partial",
        action="store_true",
        help="Apply valid hunks even if some hunks fail",
    )
    p.add_argument(
        "--force-write",
        action="store_true",
        help="Allow WRITE: to overwrite existing files outside .ai/",
    )
    p.add_argument(
        "--ignore-sha",
        action="store_true",
        help="Ignore [sha:...] drift checks on FILE: headers",
    )
    p.add_argument(
        "--no-context-gc",
        action="store_true",
        help="Disable context garbage collection (observation masking)",
    )
    p.add_argument(
        "--context-rebuild-turns",
        type=_positive_int,
        default=None,
        help="Rebuild fresh context via ai-ctx every N turns (default: disabled)",
    )
    p.add_argument(
        "--diff",
        action="store_true",
        help="Run `ai-diff -N` at the end of a successful run",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print detailed dialog transcript to stdout (also saved to .ai/last-run.log)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-run",
        description="Headless LLM/CLI runner for executing .ai/current-task.md steps",
    )
    _add_backend_arguments(p)
    _add_run_limit_arguments(p)
    _add_policy_arguments(p)
    return p


def _pick_str(override: str, fallback: str) -> str:
    cleaned = override.strip()
    return cleaned if cleaned else fallback


def _pick_opt_int(override: int | None, fallback: int | None) -> int | None:
    return override if override is not None else fallback


def _resolve_verify_enabled(args: argparse.Namespace, base: RunConfig) -> bool:
    if args.verify is not None:
        return bool(args.verify)
    if args.verify_cmd.strip() or args.full_verify:
        return True
    return base.verify


def _resolve_verify_target(
    cli_verify_cmd: str,
    base: RunConfig,
    cfg: AiKitConfig,
) -> tuple[str | None, list[str]]:
    if cli_verify_cmd:
        return cli_verify_cmd, []
    if base.verify_cmds:
        return None, list(base.verify_cmds)
    if base.verify_cmd:
        return base.verify_cmd, []
    if cfg.verify_cmds:
        return None, list(cfg.verify_cmds)
    return cfg.verify_cmd, []


def _merge_cli_run_config(args: argparse.Namespace, cfg: AiKitConfig) -> RunConfig:
    base = cfg.run
    verify_cmd, verify_cmds = _resolve_verify_target(args.verify_cmd.strip(), base, cfg)
    timeout_sec = args.timeout if args.timeout is not None else base.timeout_sec
    max_turns = args.max_turns if args.max_turns is not None else base.max_turns
    return replace(
        base,
        backend=_pick_str(args.backend, base.backend),
        model=_pick_str(args.model, base.model),
        base_url=_pick_str(args.base_url, base.base_url),
        api_key_env=_pick_str(args.api_key_env, base.api_key_env),
        timeout_sec=timeout_sec,
        max_turns=max_turns,
        max_total_turns=_pick_opt_int(args.max_total_turns, base.max_total_turns),
        cli_cmd=_pick_str(args.cli_cmd, base.cli_cmd),
        verify=_resolve_verify_enabled(args, base),
        full_verify=bool(args.full_verify or base.full_verify),
        verify_cmd=verify_cmd,
        verify_cmds=verify_cmds,
        context_gc=False if args.no_context_gc else base.context_gc,
        context_rebuild_turns=_pick_opt_int(
            args.context_rebuild_turns, base.context_rebuild_turns
        ),
    )


def _build_run_options(args: argparse.Namespace, cfg: AiKitConfig) -> _RunOptions:
    cfg_max_req = cfg.max_req_tokens if cfg.max_req_tokens is not None else cfg.max_tokens_ctx
    max_req_tokens = args.max_req_tokens if args.max_req_tokens is not None else cfg_max_req
    run_cfg = _merge_cli_run_config(args, cfg)
    return _RunOptions(
        run_cfg=run_cfg,
        max_req_tokens=max_req_tokens,
        dry_run=bool(args.dry_run),
        allow_test=bool(args.allow_test),
        allow_secrets=bool(args.allow_secrets),
        partial=bool(args.partial),
        force_write=bool(args.force_write),
        ignore_sha=bool(args.ignore_sha),
        run_diff=bool(args.diff),
        verbose=bool(args.verbose),
        max_verify_attempts=args.max_verify_attempts,
        context_gc=run_cfg.context_gc,
    )


def _build_gc_config(opts: _RunOptions) -> ContextGcConfig:
    cfg = opts.run_cfg
    return ContextGcConfig(
        keep_recent_turns=cfg.context_keep_turns,
        trigger_tokens=cfg.context_gc_trigger_tokens,
        min_saved_tokens=cfg.context_gc_min_saved_tokens,
        enabled=opts.context_gc and cfg.context_gc,
    )


def _guard_outgoing(text: str, *, allow_secrets: bool) -> bool:
    if check_secrets(text, allow_secrets=allow_secrets):
        return True
    print("🛑 Отправка во внешний бэкенд остановлена проверкой секретов.", file=sys.stderr)
    return False


def _run_ctx_command(repo_root: Path, *, allow_secrets: bool) -> tuple[int, str]:
    ai_ctx_bin = shutil.which("ai-ctx")
    cmd = (
        [ai_ctx_bin, "code", "--stdout"]
        if ai_ctx_bin
        else [sys.executable, "-m", "ai_kit.commands.ctx", "code", "--stdout"]
    )
    if allow_secrets:
        cmd.append("--allow-secrets")

    proc_env = dict(os.environ)
    proc_env["AI_AGENT"] = "1"
    try:
        res = subprocess.run(
            cmd,
            cwd=repo_root,
            env=proc_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"❌ Не удалось запустить ai-ctx code: {exc}", file=sys.stderr)
        return 1, ""

    if res.returncode != 0:
        detail = normalize_newlines((res.stderr or res.stdout or "").strip())
        suffix = f": {detail[:_MAX_STDERR_DETAIL]}" if detail else ""
        print(f"❌ ai-ctx code завершился с кодом {res.returncode}{suffix}", file=sys.stderr)
        return res.returncode, ""

    prompt_text = normalize_newlines(res.stdout or "")
    if not prompt_text.strip():
        print("❌ ai-ctx code вернул пустой контекст.", file=sys.stderr)
        return 1, ""
    return 0, prompt_text


def _run_diff_command(repo_root: Path) -> int:
    ai_diff_bin = shutil.which("ai-diff")
    cmd = (
        [ai_diff_bin, "-N"]
        if ai_diff_bin
        else [sys.executable, "-m", "ai_kit.commands.diff", "-N"]
    )
    try:
        res = subprocess.run(
            cmd,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"❌ Не удалось запустить ai-diff -N: {exc}", file=sys.stderr)
        return 1
    if res.returncode != 0:
        print(f"⚠️  ai-diff -N завершился с кодом {res.returncode}.", file=sys.stderr)
    return res.returncode


def _format_duration(duration_ms: int) -> str:
    return f"{max(0, duration_ms) / 1000.0:.1f}s"


def _format_tokens(
    input_tokens: int,
    output_tokens: int,
    thought_tokens: int,
    *,
    estimated: bool,
) -> str:
    prefix = "~" if estimated else ""
    parts = f"in={prefix}{input_tokens} out={prefix}{output_tokens}"
    if thought_tokens > 0:
        parts += f" (th={prefix}{thought_tokens})"
    return parts


def _estimate_messages_tokens(messages: Sequence[ChatMessage]) -> int:
    return sum(estimate_tokens(msg.content) for msg in messages)


def _format_finish_reason_flag(finish_reason: str) -> str:
    cleaned = finish_reason.strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in _TRUNCATED_FINISH_REASONS:
        return f"[TRUNCATED:{cleaned}]"
    if lowered in _REFUSAL_FINISH_REASONS:
        return "[REFUSAL]"
    return ""


def _format_request_op(op: RequestOp) -> str:
    if op.kind == "ERROR":
        return "ERROR"
    if not op.arg:
        return op.kind
    arg = op.arg if len(op.arg) <= _MAX_OP_ARG_LEN else f"{op.arg[: _MAX_OP_ARG_LEN - 3]}..."
    return f"{op.kind}:{arg}"


def _format_request_label(reply: str) -> str:
    ops = parse_request_ops(reply)
    if not ops:
        return "REQUEST"
    shown = ", ".join(_format_request_op(op) for op in ops[:_MAX_REQUEST_OPS_DISPLAY])
    extra = len(ops) - _MAX_REQUEST_OPS_DISPLAY
    if extra > 0:
        return f"REQUEST[{shown} +{extra}]"
    return f"REQUEST[{shown}]"


def _format_turn_status(
    *,
    turn: int,
    max_turns: int,
    ctx_tokens: int,
    msg_count: int,
    label: str,
    result: LlmTurnResult | None = None,
    gc_stats: GcStats | None = None,
    rebuild_saved_tokens: int | None = None,
) -> str:
    parts = [f"  [{turn}/{max_turns}] ctx=~{ctx_tokens} ({msg_count} msg)", label]
    if result is not None:
        parts.append(
            _format_tokens(
                result.usage.input_tokens,
                result.usage.output_tokens,
                result.usage.thought_tokens,
                estimated=result.usage.estimated,
            )
        )
        flag = _format_finish_reason_flag(result.finish_reason)
        if flag:
            parts.append(flag)
        parts.append(_format_duration(result.duration_ms))
    if gc_stats is not None and gc_stats.triggered and gc_stats.saved_tokens > 0:
        parts.append(f"GC:-{gc_stats.saved_tokens}t ({gc_stats.masked_messages} msg)")
    if rebuild_saved_tokens is not None:
        parts.append(f"REBUILD:-{rebuild_saved_tokens}t")
    return " | ".join(parts)


def _format_stats_summary(stats: _RunStats) -> str:
    tokens = _format_tokens(
        stats.input_tokens,
        stats.output_tokens,
        stats.thought_tokens,
        estimated=stats.has_estimated,
    )
    parts = [f"ходы={stats.turns}"]
    if stats.verify_failures > 0:
        parts.append(f"verify-провалов={stats.verify_failures}")
    parts.append(tokens)
    parts.append(_format_duration(stats.duration_ms))
    if stats.gc_masked_msgs > 0 or stats.gc_saved_tokens > 0:
        parts.append(f"gc=-{stats.gc_saved_tokens}t ({stats.gc_masked_msgs} msg)")
    if stats.gc_refetches > 0:
        parts.append(f"gc_refetches={stats.gc_refetches}")
    if stats.ctx_rebuilds > 0:
        parts.append(f"rebuilds={stats.ctx_rebuilds}")
    return ", ".join(parts)


def _print_step_summary(
    active: TaskStep,
    total_steps: int,
    stats: _RunStats,
    *,
    rc: int,
) -> None:
    suffix = "" if rc == 0 else f" (остановка, rc={rc})"
    print(f"📊 Итог шага {active.index}/{total_steps}{suffix}: {_format_stats_summary(stats)}")


def _print_session_abort_summary(completed_steps: int, stats: _RunStats, *, rc: int) -> None:
    print(
        f"\n🛑 Остановка ai-run (код {rc}). Выполнено шагов: {completed_steps} "
        f"({_format_stats_summary(stats)}).",
        file=sys.stderr,
    )


def _fallback_verify_sig(verify_rc: int, verify_feedback: str) -> str:
    for raw_line in normalize_newlines(verify_feedback).splitlines():
        cleaned = " ".join(raw_line.split())
        if cleaned and any(ch.isalnum() for ch in cleaned):
            snippet = (
                cleaned
                if len(cleaned) <= _MAX_FALLBACK_SIG_LEN
                else f"{cleaned[: _MAX_FALLBACK_SIG_LEN - 3]}..."
            )
            return f"fallback:{snippet}"
    return f"exit:{verify_rc}"


def _format_snapshot_path(repo_root: Path, snapshot: Path) -> str:
    try:
        return snapshot.resolve().relative_to(repo_root.resolve()).as_posix()
    except (OSError, ValueError):
        return str(snapshot)


def _format_git_status_lines(repo_root: Path) -> list[str]:
    raw = normalize_newlines(run_git(repo_root, ["status", "--short"]))
    entries = [line.strip() for line in raw.splitlines() if line.strip()]
    if not entries:
        return ["  git status: чисто или недоступно (нет изменений / git недоступен)"]
    shown = entries[:_MAX_STATUS_FILES]
    lines = [f"  git status ({len(entries)}):"]
    lines.extend(f"    {entry}" for entry in shown)
    extra = len(entries) - len(shown)
    if extra > 0:
        lines.append(f"    ... и ещё {extra}")
    return lines


def _print_abort_diagnostics(
    repo_root: Path,
    *,
    diag: _AbortDiag,
    run_log: _RunLog,
) -> None:
    reason = diag.reason or "error"
    reason_line = f"{reason}: {diag.detail}" if diag.detail else reason
    lines = [
        "🧭 Диагностика остановки:",
        f"  Причина: {reason_line}",
        *_format_git_status_lines(repo_root),
    ]
    if diag.last_undo_snapshot is not None:
        lines.append(f"  Undo-снапшот: {_format_snapshot_path(repo_root, diag.last_undo_snapshot)}")
    log_paths = [
        LAST_RUN_LOG_REL.as_posix(),
        TELEMETRY_FILE_REL.as_posix(),
        Path(TASK_FILE_REL).as_posix(),
    ]
    if (repo_root / LAST_TEST_LOG_REL).is_file():
        log_paths.insert(1, LAST_TEST_LOG_REL)
    lines.append(f"  Файлы: {', '.join(log_paths)}")
    block = "\n".join(lines)
    print(block, file=sys.stderr)
    run_log.write(block, echo=False)


def _format_run_header(opts: _RunOptions) -> str:
    ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    cfg = opts.run_cfg
    gc_enabled = opts.context_gc and cfg.context_gc
    gc_parts = [f"context_gc={gc_enabled}"]
    if gc_enabled:
        if cfg.context_keep_turns > 0:
            gc_parts.append(f"gc_keep_turns={cfg.context_keep_turns}")
        if cfg.context_gc_trigger_tokens is not None and cfg.context_gc_trigger_tokens > 0:
            gc_parts.append(f"gc_trigger_tokens={cfg.context_gc_trigger_tokens}")
        if cfg.context_gc_min_saved_tokens > 0:
            gc_parts.append(f"gc_min_saved={cfg.context_gc_min_saved_tokens}")
    if cfg.context_rebuild_turns is not None:
        gc_parts.append(f"context_rebuild_turns={cfg.context_rebuild_turns}")
    return (
        f"=== ai-run session {ts} ===\n"
        f"backend={cfg.backend} model={cfg.model or '-'} "
        f"max_turns={cfg.max_turns} max_total_turns={cfg.max_total_turns or '-'} "
        f"max_verify_attempts={opts.max_verify_attempts} "
        f"verify={cfg.verify} full_verify={cfg.full_verify} "
        f"allow_test={opts.allow_test} allow_secrets={opts.allow_secrets} "
        f"{' '.join(gc_parts)}"
    )


def _format_assistant_meta(result: LlmTurnResult) -> str:
    parts = [
        _format_tokens(
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.usage.thought_tokens,
            estimated=result.usage.estimated,
        )
    ]
    flag = _format_finish_reason_flag(result.finish_reason)
    if flag:
        parts.append(flag)
    parts.append(_format_duration(result.duration_ms))
    return " | ".join(parts)


def _record_run_summary(
    repo_root: Path,
    opts: _RunOptions,
    *,
    rc: int,
    completed_steps: int,
    stats: _RunStats,
    stop_reason: str,
) -> None:
    extra: dict[str, object] | None = (
        {"gc_refetches": stats.gc_refetches} if stats.gc_refetches > 0 else None
    )
    record_run_event(
        repo_root,
        rc=rc,
        status="ok" if rc == 0 else "fail",
        backend=opts.run_cfg.backend,
        model=opts.run_cfg.model,
        steps_completed=completed_steps,
        turns=stats.turns,
        verify_fails=stats.verify_failures,
        input_tokens=stats.input_tokens,
        output_tokens=stats.output_tokens,
        thought_tokens=stats.thought_tokens,
        tokens_estimated=stats.has_estimated,
        duration_ms=stats.duration_ms,
        stop_reason=stop_reason,
        gc_masked_msgs=stats.gc_masked_msgs,
        gc_saved_tokens=stats.gc_saved_tokens,
        ctx_rebuilds=stats.ctx_rebuilds,
        extra=extra,
    )


def _finish_run(
    repo_root: Path,
    opts: _RunOptions,
    *,
    completed_steps: int,
    stats: _RunStats,
    run_log: _RunLog | None = None,
    stop_reason: str = "completed",
) -> int:
    print(f"\n🎉 Готово! Выполнено шагов: {completed_steps} ({_format_stats_summary(stats)}).")
    print("👉 Для финального ревью выполните: ai-diff -N")
    if run_log is not None:
        run_log.write(
            f"\n=== Finish: status=ok, rc=0, completed_steps={completed_steps}, "
            f"stop_reason={stop_reason}, {_format_stats_summary(stats)} ===",
            echo=False,
        )
    _record_run_summary(
        repo_root,
        opts,
        rc=0,
        completed_steps=completed_steps,
        stats=stats,
        stop_reason=stop_reason,
    )
    if opts.run_diff:
        return _run_diff_command(repo_root)
    return 0


def _handle_request_reply(
    repo_root: Path,
    opts: _RunOptions,
    *,
    reply: str,
    verify_fail_count: int,
) -> _TurnOutcome:
    req_label = _format_request_label(reply)
    req_rc, req_response = execute_request_text(
        reply,
        repo_root,
        max_tokens=opts.max_req_tokens,
        allow_test=opts.allow_test,
        allow_secrets=opts.allow_secrets,
    )
    if req_rc == 2:
        print("🛑 REQUEST отклонён проверкой секретов.", file=sys.stderr)
        return _TurnOutcome(
            2,
            False,
            None,
            verify_fail_count,
            label=f"{req_label} -> REJECT",
            stop_reason="secrets_blocked",
            stop_detail="секреты в ответе REQUEST",
        )
    if req_rc != 0:
        err_msg = normalize_newlines(req_response or "Ошибка выполнения REQUEST.")
        print(f"⚠️  {err_msg}", file=sys.stderr)
        return _TurnOutcome(
            0,
            False,
            err_msg,
            verify_fail_count,
            label=f"{req_label} -> ERROR",
            feedback_kind="request_error",
        )
    return _TurnOutcome(
        0,
        False,
        normalize_newlines(req_response),
        verify_fail_count,
        label=req_label,
        feedback_kind="request",
    )


def _handle_patch_reply(
    repo_root: Path,
    opts: _RunOptions,
    *,
    reply: str,
    active: TaskStep,
    total_steps: int,
    verify_fail_count: int,
    verify_fail_counts: dict[str, int],
) -> _TurnOutcome:
    snap_out: list[Path] = []
    reject_errors: list[PatchFailure] = []
    patch_rc = apply_patch_text(
        reply,
        repo_root,
        dry_run=False,
        partial=opts.partial,
        force_write=opts.force_write,
        ignore_sha=opts.ignore_sha,
        mode="run",
        out_snapshot=snap_out,
        snapshot_writer=create_undo_snapshot,
        out_errors=reject_errors,
    )
    if patch_rc != 0:
        feedback = normalize_newlines(format_patch_reject_feedback(reject_errors))
        return _TurnOutcome(
            0,
            False,
            feedback,
            verify_fail_count,
            label="REJECT",
            feedback_kind="patch_reject",
        )

    undo_snapshot = snap_out[0] if snap_out else None
    if not opts.run_cfg.verify:
        verify_fail_counts.clear()
        return _TurnOutcome(0, True, None, 0, label="PATCH", undo_snapshot=undo_snapshot)

    verify_target = opts.run_cfg.verify_cmds or opts.run_cfg.verify_cmd
    next_attempt = verify_fail_count + 1
    out_fail_sig: list[str] = []
    if _accepts_kwarg(run_verify_headless, "verify_two_tier"):
        verify_rc, _is_full_gate, verify_feedback = run_verify_headless(
            repo_root,
            verify_target,
            allow_autofix=True,
            undo_snapshot=undo_snapshot,
            full_verify=opts.run_cfg.full_verify,
            verify_two_tier=opts.run_cfg.verify_two_tier,
            verify_attempt=next_attempt,
            prev_fail_counts=verify_fail_counts,
            out_fail_sig=out_fail_sig,
        )
    else:
        verify_rc, _is_full_gate, verify_feedback = run_verify_headless(
            repo_root,
            verify_target,
            allow_autofix=True,
            undo_snapshot=undo_snapshot,
            full_verify=opts.run_cfg.full_verify,
            verify_attempt=next_attempt,
            prev_fail_counts=verify_fail_counts,
            out_fail_sig=out_fail_sig,
        )
    if verify_rc == 0:
        verify_fail_counts.clear()
        return _TurnOutcome(
            0, True, None, 0, label="PATCH -> verify PASS", undo_snapshot=undo_snapshot
        )

    return _evaluate_verify_failure(
        opts,
        verify_rc=verify_rc,
        verify_feedback=verify_feedback,
        out_fail_sig=out_fail_sig,
        verify_fail_counts=verify_fail_counts,
        next_attempt=next_attempt,
        active=active,
        total_steps=total_steps,
        undo_snapshot=undo_snapshot,
    )


def _evaluate_verify_failure(
    opts: _RunOptions,
    *,
    verify_rc: int,
    verify_feedback: str,
    out_fail_sig: list[str],
    verify_fail_counts: dict[str, int],
    next_attempt: int,
    active: TaskStep,
    total_steps: int,
    undo_snapshot: Path | None,
) -> _TurnOutcome:
    sig = out_fail_sig[0] if out_fail_sig else _fallback_verify_sig(verify_rc, verify_feedback)
    sig_attempt = verify_fail_counts.get(sig, 0) + 1
    verify_fail_counts[sig] = sig_attempt

    if sig_attempt >= _MAX_VERIFY_FAILURES_STOP:
        print(
            f"🛑 Проверка упала {sig_attempt} раза подряд с одной сигнатурой [{sig}] на шаге "
            f"{active.index}/{total_steps} — останавливаю ai-run.",
            file=sys.stderr,
        )
        return _TurnOutcome(
            1,
            False,
            None,
            next_attempt,
            label="PATCH -> verify FAIL",
            verify_failed=True,
            stop_reason="verify_failed",
            stop_detail=(
                f"повтор сигнатуры '{sig}' ({sig_attempt}/{_MAX_VERIFY_FAILURES_STOP}), "
                f"всего провалов verify: {next_attempt}/{opts.max_verify_attempts}"
            ),
            undo_snapshot=undo_snapshot,
        )

    if next_attempt >= opts.max_verify_attempts:
        print(
            f"🛑 Достигнут общий лимит провалов проверки "
            f"(--max-verify-attempts={opts.max_verify_attempts}) на шаге "
            f"{active.index}/{total_steps} (последняя сигнатура: {sig}) — останавливаю ai-run.",
            file=sys.stderr,
        )
        return _TurnOutcome(
            1,
            False,
            None,
            next_attempt,
            label="PATCH -> verify FAIL",
            verify_failed=True,
            stop_reason="verify_max_attempts",
            stop_detail=(
                f"общий лимит провалов --verify ({next_attempt}/{opts.max_verify_attempts}), "
                f"последняя сигнатура: '{sig}'"
            ),
            undo_snapshot=undo_snapshot,
        )

    feedback = normalize_newlines(verify_feedback or f"Проверка завершилась с кодом {verify_rc}.")
    return _TurnOutcome(
        0,
        False,
        feedback,
        next_attempt,
        label="PATCH -> verify FAIL",
        feedback_kind="verify_fail",
        verify_failed=True,
        undo_snapshot=undo_snapshot,
    )


def _process_assistant_reply(
    repo_root: Path,
    opts: _RunOptions,
    *,
    reply: str,
    active: TaskStep,
    total_steps: int,
    verify_fail_count: int,
    verify_fail_counts: dict[str, int],
) -> _TurnOutcome:
    has_req = is_request_payload(reply)
    has_patch = is_patch_payload(reply)

    if has_req and has_patch:
        msg = (
            "Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — "
            "правки отклонены, чтобы не менять код на неполном контексте."
        )
        print(f"⚠️  {msg}", file=sys.stderr)
        feedback = normalize_newlines(
            format_patch_reject_feedback([PatchFailure(idx=0, rel_path="", reason=msg)])
        )
        return _TurnOutcome(
            0,
            False,
            feedback,
            verify_fail_count,
            label="MIXED",
            feedback_kind="patch_reject",
        )

    if has_req:
        return _handle_request_reply(
            repo_root,
            opts,
            reply=reply,
            verify_fail_count=verify_fail_count,
        )

    if has_patch:
        return _handle_patch_reply(
            repo_root,
            opts,
            reply=reply,
            active=active,
            total_steps=total_steps,
            verify_fail_count=verify_fail_count,
            verify_fail_counts=verify_fail_counts,
        )

    feedback = (
        "В ответе не найдены блоки REQUEST, FILE/SEARCH/REPLACE или WRITE/CONTENT.\n"
        "Верни либо блок <<<<<<< REQUEST ... >>>>>>> END, либо правки FILE:/WRITE:."
    )
    return _TurnOutcome(
        0,
        False,
        feedback,
        verify_fail_count,
        label="NO_PAYLOAD",
        feedback_kind="no_payload",
    )


def _complete_step(
    repo_root: Path,
    *,
    active: TaskStep,
    total_steps: int,
    reply: str,
) -> int:
    if _patch_touches_task_file(reply, repo_root):
        updated = load_task_plan(repo_root)
        if updated is None or updated.is_completed or updated.active_step is None:
            print(f"✅ Шаг {active.index}/{total_steps} завершён: {active.title}")
            return 0
        if updated.active_step.index != active.index:
            print(f"✅ Шаг {active.index}/{total_steps} завершён: {active.title}")
            return 0

    done_step = mark_plan_step_done(repo_root, active.index)
    if done_step is None:
        print(
            f"❌ Не удалось отметить шаг {active.index}/{total_steps} выполненным "
            f"в {TASK_FILE_REL}.",
            file=sys.stderr,
        )
        return 1
    print(f"✅ Шаг {done_step.index}/{total_steps} отмечен выполненным: {done_step.title}")
    return 0


def _check_turn_limits(
    opts: _RunOptions,
    *,
    active: TaskStep,
    total_steps: int,
    step_turns: int,
    total_turns_so_far: int,
) -> tuple[str, str] | None:
    if step_turns >= opts.run_cfg.max_turns:
        print(
            f"❌ Достигнут лимит ходов (--max-turns={opts.run_cfg.max_turns}) "
            f"на шаге {active.index}/{total_steps}: {active.title}.",
            file=sys.stderr,
        )
        return (
            "max_turns",
            f"шаг {active.index}/{total_steps}, ходы={step_turns}/{opts.run_cfg.max_turns}",
        )
    max_total = opts.run_cfg.max_total_turns
    if max_total is not None and (total_turns_so_far + step_turns) >= max_total:
        print(f"❌ Достигнут общий лимит ходов (--max-total-turns={max_total}).", file=sys.stderr)
        return (
            "max_total_turns",
            f"всего ходов={total_turns_so_far + step_turns}/{max_total}",
        )
    return None


def _extract_first_two_lines(text: str) -> tuple[str, str]:
    first = ""
    for raw_line in normalize_newlines(text).splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("```"):
            continue
        if not first:
            first = stripped
            if first.startswith("[GC:"):
                return first, ""
        else:
            return first, stripped
    return first, ""


def _format_dropped_error_line(msg: TrackedMessage) -> str | None:
    first, detail = _extract_first_two_lines(msg.content)
    if not first:
        return None
    if first.startswith("[GC:"):
        return f"- {first}"
    snippet = f"{first}: {detail}" if detail else first
    if len(snippet) > _MAX_FALLBACK_SIG_LEN:
        snippet = f"{snippet[: _MAX_FALLBACK_SIG_LEN - 3]}..."
    return f"- turn {msg.turn} ({msg.kind}): {snippet}"


def _summarize_dropped_errors(
    history: Sequence[TrackedMessage],
    rebuilt: Sequence[TrackedMessage],
) -> str:
    kept_ids = {id(msg) for msg in rebuilt[1:]}
    lines = [
        line
        for msg in history[1:]
        if id(msg) not in kept_ids
        and msg.kind in ("verify_fail", "patch_reject")
        and (line := _format_dropped_error_line(msg)) is not None
    ]
    if not lines:
        return ""
    return "### Earlier Step Errors (summary)\n" + "\n".join(lines)


def _try_rebuild_context(
    repo_root: Path,
    opts: _RunOptions,
    tracked: list[TrackedMessage],
    *,
    turn: int,
    step_stats: _RunStats,
    run_log: _RunLog,
    diag: _AbortDiag,
) -> tuple[int, int | None]:
    max_turns = opts.run_cfg.max_turns
    ctx_rc, fresh_context = _run_ctx_command(repo_root, allow_secrets=opts.allow_secrets)
    if ctx_rc != 0 or not fresh_context.strip():
        warn = (
            f"Не удалось пересобрать контекст на ходе {turn}/{max_turns} "
            f"(rc={ctx_rc}) — продолжаю с текущим контекстом."
        )
        print(f"⚠️  {warn}", file=sys.stderr)
        run_log.write(
            f"\n--- [Turn {turn}/{max_turns}] CONTEXT_REBUILD: WARN ({warn}) ---",
            echo=False,
        )
        return 0, None

    if not _guard_outgoing(fresh_context, allow_secrets=opts.allow_secrets):
        run_log.write(
            f"\n--- [Turn {turn}/{max_turns}] CONTEXT_REBUILD: blocked by secret scanner ---",
            echo=False,
        )
        diag.reason = "secrets_blocked"
        diag.detail = f"секреты в пересобранном контексте ai-ctx (ход {turn}/{max_turns})"
        return 2, None

    before_tokens = sum(estimate_tokens(msg.content) for msg in tracked)
    rebuilt = build_rebuild_messages(
        fresh_context,
        tracked,
        keep_recent_turns=opts.run_cfg.context_keep_turns,
    )
    err_summary = _summarize_dropped_errors(tracked, rebuilt)
    if err_summary and rebuilt:
        rebuilt[0] = replace(rebuilt[0], content=f"{rebuilt[0].content}\n\n{err_summary}")

    after_tokens = sum(estimate_tokens(msg.content) for msg in rebuilt)
    saved_tokens = max(0, before_tokens - after_tokens)
    tracked[:] = rebuilt
    step_stats.ctx_rebuilds += 1
    step_stats.gc_saved_tokens += saved_tokens
    run_log.write(
        f"\n--- [Turn {turn}/{max_turns}] CONTEXT_REBUILD: "
        f"kept_msgs={len(rebuilt) - 1} saved_tokens={saved_tokens} "
        f"({before_tokens}->{after_tokens}) ---",
        echo=False,
    )
    return 0, saved_tokens


def _fetch_llm_reply(
    repo_root: Path,
    run_cfg: RunConfig,
    messages: list[ChatMessage],
) -> LlmTurnResult | None:
    try:
        result = send_chat_turn_result(run_cfg, messages, cwd=repo_root, env=os.environ)
    except LlmClientError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return None
    return replace(result, text=normalize_newlines(result.text))


def _prepare_turn_context(
    repo_root: Path,
    opts: _RunOptions,
    messages: list[ChatMessage],
    tracked: list[TrackedMessage],
    *,
    turn: int,
    last_rebuild_turn: int,
    step_stats: _RunStats,
    run_log: _RunLog,
    diag: _AbortDiag,
) -> tuple[int, int, GcStats, int | None]:
    max_turns = opts.run_cfg.max_turns
    rebuild_turns = opts.run_cfg.context_rebuild_turns
    rebuild_saved_tokens: int | None = None
    if (
        rebuild_turns is not None
        and rebuild_turns > 0
        and (turn - last_rebuild_turn) >= rebuild_turns
    ):
        last_rebuild_turn = turn
        rebuild_rc, rebuild_saved_tokens = _try_rebuild_context(
            repo_root,
            opts,
            tracked,
            turn=turn,
            step_stats=step_stats,
            run_log=run_log,
            diag=diag,
        )
        if rebuild_rc != 0:
            return rebuild_rc, last_rebuild_turn, GcStats(), None
        if rebuild_saved_tokens is not None:
            messages[:] = [ChatMessage(role=msg.role, content=msg.content) for msg in tracked]

    new_tracked, gc_stats = apply_context_gc(
        tracked,
        _build_gc_config(opts),
        current_turn=max(0, turn - 1),
    )
    if gc_stats.triggered:
        tracked[:] = new_tracked
        messages[:] = [ChatMessage(role=msg.role, content=msg.content) for msg in tracked]
        step_stats.gc_masked_msgs += gc_stats.masked_messages
        step_stats.gc_saved_tokens += gc_stats.saved_tokens
        run_log.write(
            f"\n--- [Turn {turn}/{max_turns}] CONTEXT_GC: "
            f"masked_msgs={gc_stats.masked_messages} "
            f"masked_sections={gc_stats.masked_sections} "
            f"saved_tokens={gc_stats.saved_tokens} "
            f"({gc_stats.before_tokens}->{gc_stats.after_tokens}) ---",
            echo=False,
        )
    return 0, last_rebuild_turn, gc_stats, rebuild_saved_tokens


def _request_assistant_reply(
    repo_root: Path,
    opts: _RunOptions,
    messages: list[ChatMessage],
    *,
    turn: int,
    ctx_tokens: int,
    msg_count: int,
    gc_stats: GcStats,
    rebuild_saved_tokens: int | None,
    step_stats: _RunStats,
    run_log: _RunLog,
    diag: _AbortDiag,
) -> LlmTurnResult | None:
    max_turns = opts.run_cfg.max_turns
    result = _fetch_llm_reply(repo_root, opts.run_cfg, messages)
    if result is None:
        run_log.write(f"\n--- [Turn {turn}/{max_turns}] ERROR: llm_error ---", echo=False)
        print(
            _format_turn_status(
                turn=turn,
                max_turns=max_turns,
                ctx_tokens=ctx_tokens,
                msg_count=msg_count,
                label="ERROR",
                gc_stats=gc_stats,
                rebuild_saved_tokens=rebuild_saved_tokens,
            )
        )
        diag.reason = "llm_error"
        diag.detail = f"ошибка бэкенда {opts.run_cfg.backend} (ход {turn}/{max_turns})"
        return None

    step_stats.add_usage(result)
    if not result.text.strip():
        run_log.write(
            f"\n--- [Turn {turn}/{max_turns}] ASSISTANT (empty) | ERROR: empty_reply ---",
            echo=False,
        )
        print(
            _format_turn_status(
                turn=turn,
                max_turns=max_turns,
                ctx_tokens=ctx_tokens,
                msg_count=msg_count,
                label="ERROR",
                result=result,
                gc_stats=gc_stats,
                rebuild_saved_tokens=rebuild_saved_tokens,
            )
        )
        print("❌ Получен пустой ответ от LLM.", file=sys.stderr)
        diag.reason = "empty_reply"
        diag.detail = f"пустой ответ от бэкенда {opts.run_cfg.backend} (ход {turn}/{max_turns})"
        return None

    return result


def _execute_step_turn(
    repo_root: Path,
    opts: _RunOptions,
    messages: list[ChatMessage],
    tracked: list[TrackedMessage],
    *,
    active: TaskStep,
    total_steps: int,
    turn: int,
    verify_fail_count: int,
    verify_fail_counts: dict[str, int],
    step_stats: _RunStats,
    run_log: _RunLog,
    diag: _AbortDiag,
    last_rebuild_turn: int = 1,
) -> tuple[int, bool, int, int]:
    max_turns = opts.run_cfg.max_turns
    prep_rc, last_rebuild_turn, gc_stats, rebuild_saved_tokens = _prepare_turn_context(
        repo_root,
        opts,
        messages,
        tracked,
        turn=turn,
        last_rebuild_turn=last_rebuild_turn,
        step_stats=step_stats,
        run_log=run_log,
        diag=diag,
    )
    if prep_rc != 0:
        return prep_rc, False, verify_fail_count, last_rebuild_turn

    ctx_tokens = _estimate_messages_tokens(messages)
    msg_count = len(messages)
    step_stats.turns += 1

    result = _request_assistant_reply(
        repo_root,
        opts,
        messages,
        turn=turn,
        ctx_tokens=ctx_tokens,
        msg_count=msg_count,
        gc_stats=gc_stats,
        rebuild_saved_tokens=rebuild_saved_tokens,
        step_stats=step_stats,
        run_log=run_log,
        diag=diag,
    )
    if result is None:
        return 1, False, verify_fail_count, last_rebuild_turn

    reply = result.text
    run_log.write(
        f"\n--- [Turn {turn}/{max_turns}] ASSISTANT ({_format_assistant_meta(result)}) ---\n{reply}"
    )
    messages.append(ChatMessage(role="assistant", content=reply))
    tracked.append(TrackedMessage(role="assistant", content=reply, turn=turn, kind="assistant"))
    outcome = _process_assistant_reply(
        repo_root,
        opts,
        reply=reply,
        active=active,
        total_steps=total_steps,
        verify_fail_count=verify_fail_count,
        verify_fail_counts=verify_fail_counts,
    )
    if outcome.undo_snapshot is not None:
        diag.last_undo_snapshot = outcome.undo_snapshot
    if outcome.verify_failed:
        step_stats.verify_failures += 1
    run_log.write(f"--- [Turn {turn}/{max_turns}] OUTCOME: {outcome.label} ---", echo=False)
    print(
        _format_turn_status(
            turn=turn,
            max_turns=max_turns,
            ctx_tokens=ctx_tokens,
            msg_count=msg_count,
            label=outcome.label,
            result=result,
            gc_stats=gc_stats,
            rebuild_saved_tokens=rebuild_saved_tokens,
        )
    )
    turn_rc, finished, next_verify_fail_count = _apply_turn_outcome(
        repo_root,
        opts,
        messages,
        tracked,
        outcome=outcome,
        reply=reply,
        active=active,
        total_steps=total_steps,
        turn=turn,
        step_stats=step_stats,
        run_log=run_log,
        diag=diag,
    )
    return turn_rc, finished, next_verify_fail_count, last_rebuild_turn


def _apply_turn_outcome(
    repo_root: Path,
    opts: _RunOptions,
    messages: list[ChatMessage],
    tracked: list[TrackedMessage],
    *,
    outcome: _TurnOutcome,
    reply: str,
    active: TaskStep,
    total_steps: int,
    turn: int,
    step_stats: _RunStats,
    run_log: _RunLog,
    diag: _AbortDiag,
) -> tuple[int, bool, int]:
    max_turns = opts.run_cfg.max_turns
    if outcome.rc != 0:
        diag.reason = outcome.stop_reason or "error"
        diag.detail = outcome.stop_detail
        return outcome.rc, False, outcome.verify_fail_count
    if outcome.step_done:
        done_rc = _complete_step(repo_root, active=active, total_steps=total_steps, reply=reply)
        if done_rc != 0:
            diag.reason = "step_complete_failed"
            diag.detail = f"шаг {active.index}/{total_steps} в {Path(TASK_FILE_REL).as_posix()}"
        return done_rc, True, outcome.verify_fail_count
    if outcome.feedback is None:
        diag.reason = outcome.stop_reason or "error"
        diag.detail = outcome.stop_detail
        return 1, False, outcome.verify_fail_count
    if not _guard_outgoing(outcome.feedback, allow_secrets=opts.allow_secrets):
        run_log.write(
            f"\n--- USER (blocked by secret scanner, after turn {turn}/{max_turns}) ---",
            echo=False,
        )
        diag.reason = "secrets_blocked"
        diag.detail = f"секреты в исходящем сообщении (ход {turn}/{max_turns})"
        return 2, False, outcome.verify_fail_count
    if outcome.feedback_kind == "request":
        refetches = count_gc_refetches(tracked, outcome.feedback)
        if refetches > 0:
            step_stats.gc_refetches += refetches
    fb_kind = "REQUEST response" if outcome.label.startswith("REQUEST") else "feedback"
    run_log.write(
        f"\n--- USER ({fb_kind}, after turn {turn}/{max_turns}) ---\n{outcome.feedback}"
    )
    messages.append(ChatMessage(role="user", content=outcome.feedback))
    tracked.append(
        TrackedMessage(
            role="user",
            content=outcome.feedback,
            turn=turn,
            kind=outcome.feedback_kind,
        )
    )
    return 0, False, outcome.verify_fail_count


def _run_single_step(
    repo_root: Path,
    opts: _RunOptions,
    *,
    plan: TaskPlan,
    active: TaskStep,
    total_turns_so_far: int,
    run_log: _RunLog,
    diag: _AbortDiag,
) -> tuple[int, _RunStats]:
    print(f"\n🚀 Шаг {active.index}/{plan.total_steps}: {active.title}")
    run_log.write(f"\n=== Step {active.index}/{plan.total_steps}: {active.title} ===", echo=False)
    step_stats = _RunStats()
    diag.reason = ""
    diag.detail = ""
    ctx_rc, prompt_text = _run_ctx_command(repo_root, allow_secrets=opts.allow_secrets)
    if ctx_rc != 0:
        run_log.write("--- ERROR: ctx_error ---", echo=False)
        diag.reason = "ctx_error"
        diag.detail = f"ошибка ai-ctx code (rc={ctx_rc})"
        _print_step_summary(active, plan.total_steps, step_stats, rc=ctx_rc)
        return ctx_rc, step_stats
    if not _guard_outgoing(prompt_text, allow_secrets=opts.allow_secrets):
        run_log.write("--- USER (initial context blocked by secret scanner) ---", echo=False)
        diag.reason = "secrets_blocked"
        diag.detail = "секреты в исходном контексте ai-ctx"
        _print_step_summary(active, plan.total_steps, step_stats, rc=2)
        return 2, step_stats

    run_log.write(
        f"\n--- [Turn 1/{opts.run_cfg.max_turns}] USER (initial context) ---\n{prompt_text}"
    )
    messages: list[ChatMessage] = [ChatMessage(role="user", content=prompt_text)]
    tracked: list[TrackedMessage] = [
        TrackedMessage(role="user", content=prompt_text, turn=0, kind="initial")
    ]
    step_turns = 0
    verify_fail_count = 0
    verify_fail_counts: dict[str, int] = {}
    last_rebuild_turn = 1

    while True:
        limit = _check_turn_limits(
            opts,
            active=active,
            total_steps=plan.total_steps,
            step_turns=step_turns,
            total_turns_so_far=total_turns_so_far,
        )
        if limit is not None:
            diag.reason, diag.detail = limit
            _print_step_summary(active, plan.total_steps, step_stats, rc=1)
            return 1, step_stats
        step_turns += 1
        turn_rc, finished, verify_fail_count, last_rebuild_turn = _execute_step_turn(
            repo_root,
            opts,
            messages,
            tracked,
            active=active,
            total_steps=plan.total_steps,
            turn=step_turns,
            verify_fail_count=verify_fail_count,
            verify_fail_counts=verify_fail_counts,
            step_stats=step_stats,
            run_log=run_log,
            diag=diag,
            last_rebuild_turn=last_rebuild_turn,
        )
        if turn_rc != 0 or finished:
            _print_step_summary(active, plan.total_steps, step_stats, rc=turn_rc)
            return turn_rc, step_stats


def _run_step_loop(repo_root: Path, opts: _RunOptions) -> int:
    completed_steps = 0
    session_stats = _RunStats()
    run_log = _RunLog(repo_root, verbose=opts.verbose)
    run_log.open(_format_run_header(opts))
    diag = _AbortDiag()

    while True:
        plan = load_task_plan(repo_root)
        if plan is None or not plan.has_checklist:
            print(
                f"❌ Файл {TASK_FILE_REL} не найден, пуст или без шагов чеклиста.",
                file=sys.stderr,
            )
            diag.reason = "plan_missing"
            diag.detail = f"файл {Path(TASK_FILE_REL).as_posix()} отсутствует или без чеклиста"
            run_log.write(
                f"\n=== Abort: status=fail, rc=1, completed_steps={completed_steps}, "
                f"stop_reason=plan_missing, {_format_stats_summary(session_stats)} ===",
                echo=False,
            )
            if session_stats.turns > 0 or completed_steps > 0:
                _print_session_abort_summary(completed_steps, session_stats, rc=1)
            _print_abort_diagnostics(repo_root, diag=diag, run_log=run_log)
            _record_run_summary(
                repo_root,
                opts,
                rc=1,
                completed_steps=completed_steps,
                stats=session_stats,
                stop_reason="plan_missing",
            )
            return 1
        active = plan.active_step
        if active is None or plan.is_completed:
            break

        step_rc, step_stats = _run_single_step(
            repo_root,
            opts,
            plan=plan,
            active=active,
            total_turns_so_far=session_stats.turns,
            run_log=run_log,
            diag=diag,
        )
        session_stats.add_stats(step_stats)
        if step_rc != 0:
            reason = diag.reason or "error"
            diag.reason = reason
            run_log.write(
                f"\n=== Abort: status=fail, rc={step_rc}, completed_steps={completed_steps}, "
                f"stop_reason={reason}, {_format_stats_summary(session_stats)} ===",
                echo=False,
            )
            _print_session_abort_summary(completed_steps, session_stats, rc=step_rc)
            _print_abort_diagnostics(repo_root, diag=diag, run_log=run_log)
            _record_run_summary(
                repo_root,
                opts,
                rc=step_rc,
                completed_steps=completed_steps,
                stats=session_stats,
                stop_reason=reason,
            )
            return step_rc
        completed_steps += 1

    return _finish_run(
        repo_root,
        opts,
        completed_steps=completed_steps,
        stats=session_stats,
        run_log=run_log,
        stop_reason="completed",
    )


def _run_dry_check(repo_root: Path, opts: _RunOptions, plan: TaskPlan) -> int:
    active = plan.active_step
    if active is None or plan.is_completed:
        print("✅ Все шаги в .ai/current-task.md уже выполнены (dry-run OK).")
        return 0
    ctx_rc, prompt_text = _run_ctx_command(repo_root, allow_secrets=opts.allow_secrets)
    if ctx_rc != 0:
        return ctx_rc
    if not _guard_outgoing(prompt_text, allow_secrets=opts.allow_secrets):
        return 2
    print(
        f"🔎 Dry-run OK: шаг {active.index}/{plan.total_steps} ({active.title}), "
        f"бэкенд={opts.run_cfg.backend}, контекст={len(prompt_text)} символов."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    opts = _build_run_options(args, cfg)

    plan = load_task_plan(repo_root)
    if plan is None or not plan.has_checklist:
        print(
            f"❌ Файл {TASK_FILE_REL} не найден, пуст или без шагов чеклиста.",
            file=sys.stderr,
        )
        return 1

    if not opts.dry_run and (plan.is_completed or plan.active_step is None):
        print("✅ Все шаги в .ai/current-task.md уже выполнены.")
        return _finish_run(
            repo_root,
            opts,
            completed_steps=0,
            stats=_RunStats(),
            stop_reason="already_completed",
        )

    try:
        validate_backend_config(opts.run_cfg, env=os.environ, check_cli_binary=True)
    except LlmClientError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    if opts.dry_run:
        return _run_dry_check(repo_root, opts, plan)

    return _run_step_loop(repo_root, opts)


if __name__ == "__main__":
    sys.exit(main())
