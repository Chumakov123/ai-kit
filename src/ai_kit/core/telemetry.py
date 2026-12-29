from __future__ import annotations

import json
import os
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ai_kit.core.git_repo import safe_resolve_repo_path

TELEMETRY_FILE_REL = Path(".ai") / "telemetry.jsonl"
TELEMETRY_ARCHIVE_REL = Path(".ai") / "telemetry.jsonl.1"
MAX_TELEMETRY_BYTES = 1_048_576

_MANIFEST_HEADER_RE = re.compile(r"^### Manifest\s+\[(TRUNCATED|COMPLETE)\]\s*$")
_UNCHANGED_ENTRY_RE = re.compile(r"^-\s+`UNCHANGED(?:\s*\([^)]*\))?`")

_PARSE_ERROR_MARKERS: tuple[str, ...] = (
    "незакрытый",
    "лишний маркер",
    "не указан file: / write:",
    "без активного file:/write:",
    "не найден блок search/replace или content",
    "для блока content требуется",
    "пустой search-блок",
    "ожидается ",
    "встретился ",
    "вне блока",
)

_SECURITY_MARKERS: tuple[str, ...] = (
    "небезопасный путь",
    "путь вне репозитория",
    "защищённую директорию",
    "является директорией",
    "файл уже существует",
    "не удалось прочитать",
)

_FAILURE_RULES: tuple[tuple[str, Callable[[str], bool]], ...] = (
    ("mixed_payload", lambda low: "смешанный ответ" in low),
    ("no_blocks", lambda low: "блоки file/search/replace или write/content не найдены" in low),
    ("sha_mismatch", lambda low: "дрейф файла" in low or "ожидался sha:" in low),
    ("ambiguous_match", lambda low: "найдено" in low and "совпадений" in low),
    ("search_miss", lambda low: "search-блок не найден" in low),
    ("missing_file", lambda low: "файл не найден" in low),
    ("parse_error", lambda low: any(marker in low for marker in _PARSE_ERROR_MARKERS)),
    ("security", lambda low: any(marker in low for marker in _SECURITY_MARKERS)),
)

__all__ = [
    "MAX_TELEMETRY_BYTES",
    "TELEMETRY_ARCHIVE_REL",
    "TELEMETRY_FILE_REL",
    "TelemetrySummary",
    "classify_patch_failure",
    "format_telemetry_stats",
    "load_telemetry_events",
    "parse_request_manifest_stats",
    "record_ctx_event",
    "record_patch_event",
    "record_request_event",
    "record_run_event",
    "record_verify_event",
    "summarize_telemetry",
]

_TOP_FAILURES_LIMIT = 5
_VERIFY_TIERS: frozenset[str] = frozenset({"tier1", "tier2", "skip", "custom"})


@dataclass(frozen=True, slots=True)
class TelemetrySummary:
    total_events: int
    corrupt_lines: int
    ctx_count: int
    ctx_tokens_avg: float | None
    ctx_tokens_median: float | None
    ctx_tokens_min: int | None
    ctx_tokens_max: int | None
    request_count: int
    requests_per_ctx: float | None
    requests_per_applied_patch: float | None
    request_truncated: int
    request_unchanged: int
    patch_count: int
    patch_applied: int
    patch_rejected: int
    patch_security: int
    patch_failure_kinds: dict[str, int]
    verify_count: int
    verify_tier1: int
    verify_tier2: int
    verify_skip: int
    verify_custom: int
    verify_escalations: int
    verify_tier1_share: float | None
    verify_tier2_share: float | None
    verify_avg_duration_ms: dict[str, float]
    run_count: int = 0
    run_ok: int = 0
    run_failed: int = 0
    run_steps_completed: int = 0
    run_turns: int = 0
    run_verify_fails: int = 0
    run_input_tokens: int = 0
    run_output_tokens: int = 0
    run_thought_tokens: int = 0
    run_tokens_estimated: int = 0
    run_avg_duration_ms: float | None = None
    run_gc_masked_msgs: int = 0
    run_gc_saved_tokens: int = 0
    run_ctx_rebuilds: int = 0


def _as_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _as_non_neg_int(value: object) -> int | None:
    parsed = _as_int(value)
    return parsed if parsed is not None and parsed >= 0 else None


def _as_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _is_valid_failure_kinds(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    return all(isinstance(k, str) and _as_non_neg_int(v) is not None for k, v in value.items())


_FIELD_VALIDATORS: dict[str, Callable[[object], bool]] = {
    "int": lambda v: _as_int(v) is not None,
    "non_neg_int": lambda v: _as_non_neg_int(v) is not None,
    "bool": lambda v: _as_bool(v) is not None,
    "str": lambda v: _as_str(v) is not None,
    "failure_kinds": _is_valid_failure_kinds,
}

_FIELD_SCHEMAS: dict[str, dict[str, str]] = {
    "ctx": {
        "tokens": "non_neg_int",
        "mode": "str",
        "target_count": "non_neg_int",
        "has_task": "bool",
        "has_map": "bool",
        "max_tokens": "non_neg_int",
    },
    "request": {
        "rc": "int",
        "ops": "non_neg_int",
        "tokens": "non_neg_int",
        "duration_ms": "non_neg_int",
        "truncated": "bool",
        "unchanged": "non_neg_int",
        "dedup_saved": "non_neg_int",
    },
    "patch": {
        "rc": "int",
        "source": "str",
        "applied": "non_neg_int",
        "failed": "non_neg_int",
        "files": "non_neg_int",
        "failure_kinds": "failure_kinds",
        "duration_ms": "non_neg_int",
        "is_security": "bool",
    },
    "verify": {
        "rc": "int",
        "tool": "str",
        "status": "str",
        "duration_ms": "non_neg_int",
        "tier": "str",
        "escalated": "bool",
    },
    "run": {
        "rc": "int",
        "status": "str",
        "backend": "str",
        "model": "str",
        "steps_completed": "non_neg_int",
        "turns": "non_neg_int",
        "verify_fails": "non_neg_int",
        "input_tokens": "non_neg_int",
        "output_tokens": "non_neg_int",
        "thought_tokens": "non_neg_int",
        "tokens_estimated": "bool",
        "duration_ms": "non_neg_int",
        "stop_reason": "str",
        "gc_masked_msgs": "non_neg_int",
        "gc_saved_tokens": "non_neg_int",
        "ctx_rebuilds": "non_neg_int",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _resolve_telemetry_paths(repo_root: Path) -> tuple[Path, Path] | None:
    try:
        main_resolved = safe_resolve_repo_path(
            repo_root, TELEMETRY_FILE_REL.as_posix(), reject_symlinks=True
        )
        archive_resolved = safe_resolve_repo_path(
            repo_root, TELEMETRY_ARCHIVE_REL.as_posix(), reject_symlinks=True
        )
    except OSError:
        return None

    if main_resolved is None or archive_resolved is None:
        return None

    main_path = main_resolved[0]
    archive_path = archive_resolved[0]
    parent = main_path.parent
    try:
        if parent.exists() and not parent.is_dir():
            return None
        if main_path.is_dir() or archive_path.is_dir():
            return None
    except OSError:
        return None

    return main_path, archive_path


def _rotate_if_needed(
    path: Path,
    archive_path: Path,
    incoming_size: int,
    max_bytes: int,
) -> None:
    if max_bytes <= 0 or not path.exists():
        return
    current_size = path.stat().st_size
    if current_size > 0 and current_size + incoming_size > max_bytes:
        os.replace(path, archive_path)


def _merge_extra(record: dict[str, object], extra: dict[str, object] | None) -> None:
    if not extra:
        return
    for key, value in extra.items():
        if key not in ("ts", "event"):
            record[key] = value


def _append_event(
    repo_root: Path,
    event: str,
    payload: dict[str, object],
    *,
    max_bytes: int | None = None,
) -> bool:
    record: dict[str, object] = {"ts": _utc_now_iso(), "event": event}
    _merge_extra(record, payload)

    try:
        encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
    except (TypeError, ValueError):
        return False

    resolved = _resolve_telemetry_paths(repo_root)
    if resolved is None:
        return False
    main_path, archive_path = resolved
    limit = MAX_TELEMETRY_BYTES if max_bytes is None else max_bytes

    try:
        main_path.parent.mkdir(parents=True, exist_ok=True)
        if main_path.parent.is_symlink() or main_path.is_symlink() or archive_path.is_symlink():
            return False
        _rotate_if_needed(main_path, archive_path, len(encoded), limit)
        with open(main_path, "ab") as fh:
            fh.write(encoded)
    except OSError:
        return False

    return True


def record_ctx_event(
    repo_root: Path,
    *,
    tokens: int,
    mode: str = "",
    target_count: int = 0,
    has_task: bool = False,
    has_map: bool = False,
    max_tokens: int | None = None,
    extra: dict[str, object] | None = None,
) -> bool:
    payload: dict[str, object] = {
        "tokens": tokens,
        "mode": mode,
        "target_count": target_count,
        "has_task": has_task,
        "has_map": has_map,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    _merge_extra(payload, extra)
    return _append_event(repo_root, "ctx", payload)


def record_request_event(
    repo_root: Path,
    *,
    rc: int,
    ops: int = 0,
    tokens: int = 0,
    duration_ms: int | None = None,
    truncated: bool = False,
    unchanged: int = 0,
    dedup_saved: int = 0,
    extra: dict[str, object] | None = None,
) -> bool:
    payload: dict[str, object] = {
        "rc": rc,
        "ops": ops,
        "tokens": tokens,
        "truncated": truncated,
        "unchanged": unchanged,
        "dedup_saved": dedup_saved,
    }
    if duration_ms is not None:
        payload["duration_ms"] = duration_ms
    _merge_extra(payload, extra)
    return _append_event(repo_root, "request", payload)


def record_patch_event(
    repo_root: Path,
    *,
    rc: int,
    source: str = "apply",
    applied: int = 0,
    failed: int = 0,
    files: int = 0,
    failure_kinds: dict[str, int] | None = None,
    duration_ms: int | None = None,
    extra: dict[str, object] | None = None,
) -> bool:
    payload: dict[str, object] = {
        "rc": rc,
        "source": source,
        "applied": applied,
        "failed": failed,
        "files": files,
        "failure_kinds": dict(failure_kinds) if failure_kinds else {},
    }
    if duration_ms is not None:
        payload["duration_ms"] = duration_ms
    _merge_extra(payload, extra)
    return _append_event(repo_root, "patch", payload)


def record_verify_event(
    repo_root: Path,
    *,
    rc: int,
    tool: str = "verify",
    status: str = "",
    duration_ms: int | None = None,
    extra: dict[str, object] | None = None,
) -> bool:
    payload: dict[str, object] = {
        "rc": rc,
        "tool": tool,
        "status": status or ("ok" if rc == 0 else "fail"),
    }
    if duration_ms is not None:
        payload["duration_ms"] = duration_ms
    _merge_extra(payload, extra)
    return _append_event(repo_root, "verify", payload)


def record_run_event(
    repo_root: Path,
    *,
    rc: int,
    status: str = "",
    backend: str = "",
    model: str = "",
    steps_completed: int = 0,
    turns: int = 0,
    verify_fails: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    tokens_estimated: bool = False,
    duration_ms: int | None = None,
    stop_reason: str = "",
    gc_masked_msgs: int = 0,
    gc_saved_tokens: int = 0,
    ctx_rebuilds: int = 0,
    extra: dict[str, object] | None = None,
) -> bool:
    payload: dict[str, object] = {
        "rc": rc,
        "status": status or ("ok" if rc == 0 else "fail"),
        "backend": backend,
        "model": model,
        "steps_completed": steps_completed,
        "turns": turns,
        "verify_fails": verify_fails,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thought_tokens,
        "tokens_estimated": tokens_estimated,
        "stop_reason": stop_reason,
        "gc_masked_msgs": gc_masked_msgs,
        "gc_saved_tokens": gc_saved_tokens,
        "ctx_rebuilds": ctx_rebuilds,
    }
    if duration_ms is not None:
        payload["duration_ms"] = duration_ms
    _merge_extra(payload, extra)
    return _append_event(repo_root, "run", payload)


def classify_patch_failure(reason: str, *, is_security: bool = False) -> str:
    if is_security:
        return "security"
    low = reason.lower()
    for category, predicate in _FAILURE_RULES:
        if predicate(low):
            return category
    return "other"


def parse_request_manifest_stats(text: str) -> tuple[bool, int]:
    lines = text.splitlines()
    header_idx = -1
    truncated = False
    for idx, line in enumerate(lines):
        match = _MANIFEST_HEADER_RE.match(line)
        if match is not None:
            header_idx = idx
            truncated = match.group(1) == "TRUNCATED"

    if header_idx < 0:
        return False, 0

    unchanged = 0
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped or stripped == "<!-- EOF -->" or stripped.startswith("### "):
            break
        if _UNCHANGED_ENTRY_RE.match(stripped) is not None:
            unchanged += 1

    return truncated, unchanged


def _parse_telemetry_line(line: str) -> dict[str, object] | None:
    try:
        parsed = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None

    ts = _as_str(parsed.get("ts"))
    event = _as_str(parsed.get("event"))
    if not ts or event is None or event not in _FIELD_SCHEMAS:
        return None

    schema = _FIELD_SCHEMAS[event]
    for key, kind in schema.items():
        if key not in parsed or parsed[key] is None:
            continue
        if not _FIELD_VALIDATORS[kind](parsed[key]):
            return None
    return parsed


def _read_telemetry_file(path: Path) -> tuple[list[dict[str, object]], int]:
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return [], 0

    text = raw_bytes.decode("utf-8", errors="replace")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    events: list[dict[str, object]] = []
    corrupt = 0
    for raw_line in normalized.split("\n"):
        if not raw_line.strip():
            continue
        record = _parse_telemetry_line(raw_line)
        if record is None:
            corrupt += 1
        else:
            events.append(record)
    return events, corrupt


def load_telemetry_events(repo_root: Path) -> tuple[list[dict[str, object]], int]:
    resolved = _resolve_telemetry_paths(repo_root)
    if resolved is None:
        return [], 0
    main_path, archive_path = resolved
    if main_path.parent.is_symlink() or main_path.is_symlink() or archive_path.is_symlink():
        return [], 0

    all_events: list[dict[str, object]] = []
    corrupt_total = 0
    for path in (archive_path, main_path):
        try:
            exists = path.is_file()
        except OSError:
            continue
        if not exists:
            continue
        file_events, file_corrupt = _read_telemetry_file(path)
        all_events.extend(file_events)
        corrupt_total += file_corrupt
    return all_events, corrupt_total


def _agg_ctx_events(
    events: list[dict[str, object]],
) -> tuple[int, float | None, float | None, int | None, int | None]:
    tokens_list: list[int] = []
    for ev in events:
        tokens = _as_non_neg_int(ev.get("tokens"))
        if tokens is not None:
            tokens_list.append(tokens)
    if not tokens_list:
        return len(events), None, None, None, None
    avg = sum(tokens_list) / len(tokens_list)
    med = float(statistics.median(tokens_list))
    return len(events), avg, med, min(tokens_list), max(tokens_list)


def _agg_request_events(events: list[dict[str, object]]) -> tuple[int, int, int]:
    truncated = 0
    unchanged = 0
    for ev in events:
        if _as_bool(ev.get("truncated")) is True:
            truncated += 1
        inc = _as_non_neg_int(ev.get("unchanged"))
        if inc is not None:
            unchanged += inc
    return len(events), truncated, unchanged


def _collect_patch_failures(ev: dict[str, object], failure_kinds: dict[str, int]) -> int:
    sec_from_kinds = 0
    raw_kinds = ev.get("failure_kinds")
    if isinstance(raw_kinds, dict):
        for kind, raw_count in raw_kinds.items():
            count = _as_non_neg_int(raw_count)
            if isinstance(kind, str) and count is not None and count > 0:
                failure_kinds[kind] = failure_kinds.get(kind, 0) + count
                if kind == "security":
                    sec_from_kinds += count
    if sec_from_kinds > 0:
        return sec_from_kinds
    if _as_bool(ev.get("is_security")) is True:
        failure_kinds["security"] = failure_kinds.get("security", 0) + 1
        return 1
    return 0


def _agg_patch_events(
    events: list[dict[str, object]],
) -> tuple[int, int, int, int, dict[str, int]]:
    applied = 0
    rejected = 0
    security = 0
    failure_kinds: dict[str, int] = {}
    for ev in events:
        rc = _as_int(ev.get("rc"))
        if rc == 0:
            applied += 1
        elif rc is not None:
            rejected += 1
        security += _collect_patch_failures(ev, failure_kinds)
    sorted_kinds = dict(sorted(failure_kinds.items(), key=lambda item: (-item[1], item[0])))
    return len(events), applied, rejected, security, sorted_kinds


def _classify_verify_tier(ev: dict[str, object]) -> str:
    for field_name in ("tier", "status", "tool"):
        value = _as_str(ev.get(field_name))
        if value:
            low = value.strip().lower()
            if low in _VERIFY_TIERS:
                return low
    return "other"


def _agg_verify_events(
    events: list[dict[str, object]],
) -> tuple[int, dict[str, int], int, dict[str, float]]:
    tier_counts: dict[str, int] = {"tier1": 0, "tier2": 0, "skip": 0, "custom": 0}
    durations: dict[str, list[int]] = {}
    escalations = 0
    for ev in events:
        tier = _classify_verify_tier(ev)
        if tier in tier_counts:
            tier_counts[tier] += 1
        status = _as_str(ev.get("status"))
        if _as_bool(ev.get("escalated")) is True or (
            status is not None and status.strip().lower() == "escalated"
        ):
            escalations += 1
        dur = _as_non_neg_int(ev.get("duration_ms"))
        if dur is not None:
            durations.setdefault(tier, []).append(dur)
    avg_durations = {k: sum(vals) / len(vals) for k, vals in durations.items()}
    return len(events), tier_counts, escalations, avg_durations


def _agg_run_events(
    events: list[dict[str, object]],
) -> tuple[dict[str, int], float | None]:
    counts: dict[str, int] = {
        "ok": 0,
        "failed": 0,
        "steps_completed": 0,
        "turns": 0,
        "verify_fails": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "tokens_estimated": 0,
        "gc_masked_msgs": 0,
        "gc_saved_tokens": 0,
        "ctx_rebuilds": 0,
    }
    durations: list[int] = []
    sum_fields = (
        "steps_completed",
        "turns",
        "verify_fails",
        "input_tokens",
        "output_tokens",
        "thought_tokens",
        "gc_masked_msgs",
        "gc_saved_tokens",
        "ctx_rebuilds",
    )
    for ev in events:
        rc = _as_int(ev.get("rc"))
        if rc == 0:
            counts["ok"] += 1
        elif rc is not None:
            counts["failed"] += 1
        for field in sum_fields:
            val = _as_non_neg_int(ev.get(field))
            if val is not None:
                counts[field] += val
        if _as_bool(ev.get("tokens_estimated")) is True:
            counts["tokens_estimated"] += 1
        dur = _as_non_neg_int(ev.get("duration_ms"))
        if dur is not None:
            durations.append(dur)
    avg_duration = (sum(durations) / len(durations)) if durations else None
    return counts, avg_duration


def summarize_telemetry(
    events: list[dict[str, object]],
    *,
    corrupt_lines: int = 0,
) -> TelemetrySummary:
    grouped: dict[str, list[dict[str, object]]] = {
        "ctx": [],
        "request": [],
        "patch": [],
        "verify": [],
        "run": [],
    }
    for ev in events:
        event_name = ev.get("event")
        if isinstance(event_name, str) and event_name in grouped:
            grouped[event_name].append(ev)

    ctx_count, ctx_avg, ctx_med, ctx_min, ctx_max = _agg_ctx_events(grouped["ctx"])
    req_count, req_truncated, req_unchanged = _agg_request_events(grouped["request"])
    patch_count, patch_applied, patch_rejected, patch_security, patch_kinds = _agg_patch_events(
        grouped["patch"]
    )
    verify_count, tier_counts, verify_escalations, avg_durations = _agg_verify_events(
        grouped["verify"]
    )
    run_counts, run_avg_duration = _agg_run_events(grouped["run"])

    tier1 = tier_counts["tier1"]
    tier2 = tier_counts["tier2"]
    tiered_total = tier1 + tier2
    tier1_share = (tier1 / tiered_total) if tiered_total > 0 else None
    tier2_share = (tier2 / tiered_total) if tiered_total > 0 else None

    return TelemetrySummary(
        total_events=len(events),
        corrupt_lines=corrupt_lines,
        ctx_count=ctx_count,
        ctx_tokens_avg=ctx_avg,
        ctx_tokens_median=ctx_med,
        ctx_tokens_min=ctx_min,
        ctx_tokens_max=ctx_max,
        request_count=req_count,
        requests_per_ctx=(req_count / ctx_count) if ctx_count > 0 else None,
        requests_per_applied_patch=(req_count / patch_applied) if patch_applied > 0 else None,
        request_truncated=req_truncated,
        request_unchanged=req_unchanged,
        patch_count=patch_count,
        patch_applied=patch_applied,
        patch_rejected=patch_rejected,
        patch_security=patch_security,
        patch_failure_kinds=patch_kinds,
        verify_count=verify_count,
        verify_tier1=tier1,
        verify_tier2=tier2,
        verify_skip=tier_counts["skip"],
        verify_custom=tier_counts["custom"],
        verify_escalations=verify_escalations,
        verify_tier1_share=tier1_share,
        verify_tier2_share=tier2_share,
        verify_avg_duration_ms=avg_durations,
        run_count=len(grouped["run"]),
        run_ok=run_counts["ok"],
        run_failed=run_counts["failed"],
        run_steps_completed=run_counts["steps_completed"],
        run_turns=run_counts["turns"],
        run_verify_fails=run_counts["verify_fails"],
        run_input_tokens=run_counts["input_tokens"],
        run_output_tokens=run_counts["output_tokens"],
        run_thought_tokens=run_counts["thought_tokens"],
        run_tokens_estimated=run_counts["tokens_estimated"],
        run_avg_duration_ms=run_avg_duration,
        run_gc_masked_msgs=run_counts["gc_masked_msgs"],
        run_gc_saved_tokens=run_counts["gc_saved_tokens"],
        run_ctx_rebuilds=run_counts["ctx_rebuilds"],
    )


def _format_ratio(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "—"


def _format_tier_count(count: int, share: float | None) -> str:
    if share is None:
        return str(count)
    return f"{count} ({share * 100:.1f}%)"


def _format_ctx_telemetry_line(summary: TelemetrySummary) -> str:
    if (
        summary.ctx_tokens_avg is not None
        and summary.ctx_tokens_median is not None
        and summary.ctx_tokens_min is not None
        and summary.ctx_tokens_max is not None
    ):
        return (
            f"- ai-ctx: {summary.ctx_count} | объём (tokens): "
            f"avg={summary.ctx_tokens_avg:.0f}, "
            f"median={summary.ctx_tokens_median:.0f}, "
            f"range={summary.ctx_tokens_min}..{summary.ctx_tokens_max}"
        )
    return f"- ai-ctx: {summary.ctx_count}"


def _format_run_telemetry_lines(summary: TelemetrySummary) -> list[str]:
    if summary.run_count <= 0:
        return []
    lines = [
        (
            f"- RUN: {summary.run_count} | "
            f"ok: {summary.run_ok} | "
            f"failed: {summary.run_failed} | "
            f"steps: {summary.run_steps_completed} | "
            f"turns: {summary.run_turns} | "
            f"verify_fails: {summary.run_verify_fails}"
        )
    ]
    token_parts = [
        f"in={summary.run_input_tokens}",
        f"out={summary.run_output_tokens}",
        f"thought={summary.run_thought_tokens}",
    ]
    if summary.run_tokens_estimated > 0:
        token_parts.append(f"est={summary.run_tokens_estimated}")
    detail = f"  tokens: {', '.join(token_parts)}"
    if summary.run_avg_duration_ms is not None:
        detail += f" | duration_ms (avg): {summary.run_avg_duration_ms:.0f} ms"
    lines.append(detail)
    gc_parts: list[str] = []
    if summary.run_gc_masked_msgs > 0:
        gc_parts.append(f"masked={summary.run_gc_masked_msgs}")
    if summary.run_gc_saved_tokens > 0:
        gc_parts.append(f"saved_tokens={summary.run_gc_saved_tokens}")
    if summary.run_ctx_rebuilds > 0:
        gc_parts.append(f"rebuilds={summary.run_ctx_rebuilds}")
    if gc_parts:
        lines.append(f"  gc: {', '.join(gc_parts)}")
    return lines


def format_telemetry_stats(summary: TelemetrySummary) -> str:
    lines = [
        f"📊 Телеметрия (событий: {summary.total_events}, битых строк: {summary.corrupt_lines})",
        _format_ctx_telemetry_line(summary),
        (
            f"- REQUEST: {summary.request_count} | "
            f"на ai-ctx: {_format_ratio(summary.requests_per_ctx)} | "
            f"на применённый PATCH: {_format_ratio(summary.requests_per_applied_patch)} | "
            f"truncated: {summary.request_truncated} | "
            f"unchanged: {summary.request_unchanged}"
        ),
        (
            f"- PATCH: {summary.patch_count} | "
            f"applied: {summary.patch_applied} | "
            f"rejected: {summary.patch_rejected} | "
            f"security: {summary.patch_security}"
        ),
    ]
    if summary.patch_failure_kinds:
        top_items = list(summary.patch_failure_kinds.items())[:_TOP_FAILURES_LIMIT]
        top_str = ", ".join(f"{kind}={count}" for kind, count in top_items)
        lines.append(f"  причины отказа: {top_str}")

    tier1_str = _format_tier_count(summary.verify_tier1, summary.verify_tier1_share)
    tier2_str = _format_tier_count(summary.verify_tier2, summary.verify_tier2_share)
    lines.append(
        f"- VERIFY: {summary.verify_count} | "
        f"tier1: {tier1_str} | "
        f"tier2: {tier2_str} | "
        f"skip: {summary.verify_skip} | "
        f"custom: {summary.verify_custom} | "
        f"эскалаций: {summary.verify_escalations}"
    )
    if summary.verify_avg_duration_ms:
        order = ("tier1", "tier2", "custom", "skip", "other")
        dur_parts = [
            f"{tier}={summary.verify_avg_duration_ms[tier]:.0f} ms"
            for tier in order
            if tier in summary.verify_avg_duration_ms
        ]
        if dur_parts:
            lines.append(f"  duration_ms (avg): {', '.join(dur_parts)}")

    lines.extend(_format_run_telemetry_lines(summary))
    return "\n".join(lines)
