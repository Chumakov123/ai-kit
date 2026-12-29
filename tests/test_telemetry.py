from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.core import telemetry
from ai_kit.core.telemetry import (
    MAX_TELEMETRY_BYTES,
    TELEMETRY_ARCHIVE_REL,
    TELEMETRY_FILE_REL,
    classify_patch_failure,
    format_telemetry_stats,
    load_telemetry_events,
    parse_request_manifest_stats,
    record_ctx_event,
    record_patch_event,
    record_request_event,
    record_run_event,
    record_verify_event,
    summarize_telemetry,
)


def _read_events(repo_root: Path) -> list[dict[str, object]]:
    path = repo_root / TELEMETRY_FILE_REL
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    lines = raw.decode("utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _make_symlink_or_skip(link_path: Path, target: Path, *, target_is_dir: bool = False) -> None:
    try:
        os.symlink(target, link_path, target_is_directory=target_is_dir)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable in test environment: {exc}")


def test_record_all_event_types(tmp_path: Path) -> None:
    assert MAX_TELEMETRY_BYTES == 1_048_576

    assert record_ctx_event(
        tmp_path,
        tokens=1234,
        mode="task",
        target_count=3,
        has_task=True,
        has_map=False,
        max_tokens=8000,
        extra={"ts": "bad", "event": "spoof", "note": "привет"},
    )
    assert record_request_event(
        tmp_path,
        rc=0,
        ops=4,
        tokens=2500,
        duration_ms=42,
        truncated=True,
        unchanged=2,
        dedup_saved=1,
    )
    assert record_patch_event(
        tmp_path,
        rc=1,
        source="watch",
        applied=2,
        failed=1,
        files=2,
        failure_kinds={"search_miss": 1},
        duration_ms=17,
    )
    assert record_verify_event(
        tmp_path,
        rc=0,
        tool="pytest+ruff",
        duration_ms=310,
    )

    raw_text = (tmp_path / TELEMETRY_FILE_REL).read_text(encoding="utf-8")
    assert "привет" in raw_text
    assert "\\u043f" not in raw_text

    events = _read_events(tmp_path)
    assert [ev["event"] for ev in events] == ["ctx", "request", "patch", "verify"]

    for ev in events:
        ts = ev["ts"]
        assert isinstance(ts, str)
        parsed = datetime.fromisoformat(ts)
        assert parsed.tzinfo is not None

    ctx_ev, req_ev, patch_ev, verify_ev = events
    assert ctx_ev["tokens"] == 1234
    assert ctx_ev["mode"] == "task"
    assert ctx_ev["target_count"] == 3
    assert ctx_ev["has_task"] is True
    assert ctx_ev["has_map"] is False
    assert ctx_ev["max_tokens"] == 8000
    assert ctx_ev["note"] == "привет"

    assert req_ev["rc"] == 0
    assert req_ev["ops"] == 4
    assert req_ev["tokens"] == 2500
    assert req_ev["duration_ms"] == 42
    assert req_ev["truncated"] is True
    assert req_ev["unchanged"] == 2
    assert req_ev["dedup_saved"] == 1

    assert patch_ev["rc"] == 1
    assert patch_ev["source"] == "watch"
    assert patch_ev["applied"] == 2
    assert patch_ev["failed"] == 1
    assert patch_ev["files"] == 2
    assert patch_ev["failure_kinds"] == {"search_miss": 1}
    assert patch_ev["duration_ms"] == 17

    assert verify_ev["rc"] == 0
    assert verify_ev["tool"] == "pytest+ruff"
    assert verify_ev["status"] == "ok"
    assert verify_ev["duration_ms"] == 310


def test_record_run_event(tmp_path: Path) -> None:
    assert record_run_event(
        tmp_path,
        rc=0,
        backend="openai",
        model="gpt-5",
        steps_completed=2,
        turns=5,
        verify_fails=1,
        input_tokens=12000,
        output_tokens=1500,
        thought_tokens=300,
        tokens_estimated=False,
        duration_ms=4200,
        stop_reason="completed",
        gc_masked_msgs=4,
        gc_saved_tokens=1500,
        ctx_rebuilds=1,
        extra={"ts": "bad", "event": "spoof", "tag": "ok"},
    )
    assert record_run_event(tmp_path, rc=1, stop_reason="verify_limit")

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert [ev["event"] for ev in events] == ["run", "run"]

    first, second = events
    assert first["rc"] == 0
    assert first["status"] == "ok"
    assert first["backend"] == "openai"
    assert first["model"] == "gpt-5"
    assert first["steps_completed"] == 2
    assert first["turns"] == 5
    assert first["verify_fails"] == 1
    assert first["input_tokens"] == 12000
    assert first["output_tokens"] == 1500
    assert first["thought_tokens"] == 300
    assert first["tokens_estimated"] is False
    assert first["duration_ms"] == 4200
    assert first["stop_reason"] == "completed"
    assert first["gc_masked_msgs"] == 4
    assert first["gc_saved_tokens"] == 1500
    assert first["ctx_rebuilds"] == 1
    assert first["tag"] == "ok"

    assert second["rc"] == 1
    assert second["status"] == "fail"
    assert second["stop_reason"] == "verify_limit"
    assert second["gc_masked_msgs"] == 0
    assert second["gc_saved_tokens"] == 0
    assert second["ctx_rebuilds"] == 0
    assert "duration_ms" not in second


def test_load_telemetry_events_validates_run_schema(tmp_path: Path) -> None:
    tel_path = tmp_path / TELEMETRY_FILE_REL
    tel_path.parent.mkdir(parents=True)
    lines = [
        (
            '{"ts":"2026-01-01T00:00:00Z","event":"run","rc":0,"status":"ok",'
            '"backend":"anthropic","model":"claude","steps_completed":1,"turns":2,'
            '"verify_fails":0,"input_tokens":100,"output_tokens":50,"thought_tokens":10,'
            '"tokens_estimated":true,"duration_ms":900,"stop_reason":"done"}'
        ),
        (
            '{"ts":"2026-01-01T00:00:00Z","event":"run","rc":0,'
            '"gc_masked_msgs":2,"gc_saved_tokens":800,"ctx_rebuilds":1}'
        ),
        '{"ts":"2026-01-01T00:00:01Z","event":"run","rc":true}',
        '{"ts":"2026-01-01T00:00:02Z","event":"run","rc":0,"steps_completed":-1}',
        '{"ts":"2026-01-01T00:00:03Z","event":"run","rc":0,"input_tokens":"bad"}',
        '{"ts":"2026-01-01T00:00:04Z","event":"run","rc":0,"tokens_estimated":"yes"}',
        '{"ts":"2026-01-01T00:00:05Z","event":"run","rc":0,"duration_ms":-5}',
        '{"ts":"2026-01-01T00:00:06Z","event":"run","rc":0,"stop_reason":123}',
        '{"ts":"2026-01-01T00:00:07Z","event":"run","rc":0,"gc_masked_msgs":-1}',
        '{"ts":"2026-01-01T00:00:08Z","event":"run","rc":0,"gc_saved_tokens":"bad"}',
        '{"ts":"2026-01-01T00:00:09Z","event":"run","rc":0,"ctx_rebuilds":true}',
    ]
    tel_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    events, corrupt = load_telemetry_events(tmp_path)
    assert len(events) == 2
    assert all(ev["event"] == "run" for ev in events)
    assert corrupt == 9


def test_rotation_keeps_single_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "MAX_TELEMETRY_BYTES", 180)
    main_path = tmp_path / TELEMETRY_FILE_REL
    archive_path = tmp_path / TELEMETRY_ARCHIVE_REL

    assert record_verify_event(tmp_path, rc=0, tool="step1")
    assert main_path.exists()
    assert not archive_path.exists()

    assert record_verify_event(tmp_path, rc=0, tool="step2-rotate")
    assert main_path.exists()
    assert archive_path.exists()

    first_archive = archive_path.read_text(encoding="utf-8")
    assert '"tool":"step1"' in first_archive

    assert record_verify_event(tmp_path, rc=1, tool="step3-rotate-again")
    second_archive = archive_path.read_text(encoding="utf-8")
    assert '"tool":"step2-rotate"' in second_archive
    assert '"tool":"step3-rotate-again"' in main_path.read_text(encoding="utf-8")

    # Only telemetry.jsonl and telemetry.jsonl.1 exist inside .ai
    assert sorted(p.name for p in main_path.parent.iterdir()) == [
        "telemetry.jsonl",
        "telemetry.jsonl.1",
    ]


def test_rejects_symlink_ai_dir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _make_symlink_or_skip(repo / ".ai", outside, target_is_dir=True)

    assert not record_verify_event(repo, rc=0, tool="pytest")
    assert not (outside / "telemetry.jsonl").exists()


def test_rejects_symlink_telemetry_file(tmp_path: Path) -> None:
    ai_dir = tmp_path / ".ai"
    ai_dir.mkdir()
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("keep\n", encoding="utf-8")
    _make_symlink_or_skip(ai_dir / "telemetry.jsonl", outside_file)

    assert not record_ctx_event(tmp_path, tokens=100)
    assert outside_file.read_text(encoding="utf-8") == "keep\n"


def test_rejects_symlink_archive_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "MAX_TELEMETRY_BYTES", 50)
    ai_dir = tmp_path / ".ai"
    ai_dir.mkdir()
    outside_archive = tmp_path / "outside.jsonl.1"
    outside_archive.write_text("keep\n", encoding="utf-8")
    _make_symlink_or_skip(ai_dir / "telemetry.jsonl.1", outside_archive)

    assert not record_verify_event(tmp_path, rc=0, tool="pytest")
    assert outside_archive.read_text(encoding="utf-8") == "keep\n"


def test_fail_open_on_os_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise OSError("disk full")

    monkeypatch.setattr("builtins.open", _boom)
    assert not record_patch_event(tmp_path, rc=0, applied=1)


def test_resolve_rejects_dir_at_telemetry_path(tmp_path: Path) -> None:
    (tmp_path / TELEMETRY_FILE_REL).mkdir(parents=True)
    assert not record_verify_event(tmp_path, rc=0, tool="ruff")


@pytest.mark.parametrize(
    ("reason", "is_security", "expected"),
    [
        ("любая причина", True, "security"),
        ("Небезопасный путь или путь вне репозитория: ../x.py", False, "security"),
        ("Запись в защищённую директорию снапшотов .ai/undo/ запрещена: .ai/undo/a", False, "security"),
        ("Целевой путь является директорией: src", False, "security"),
        ("Файл уже существует: a.py (для перезаписи вне .ai/ используйте --force-write)", False, "security"),
        ("Не удалось прочитать a.py как UTF-8: bad byte", False, "security"),
        ("Дрейф файла a.py: ожидался sha:12345678, на диске sha:deadbeef", False, "sha_mismatch"),
        ("SEARCH-блок не найден в src/a.py", False, "search_miss"),
        ("Найдено 3 совпадений в src/a.py — нужен больший контекст", False, "ambiguous_match"),
        ("Найдено >1 совпадений (indent-agnostic) в src/a.py", False, "ambiguous_match"),
        ("FILE: a.py (line 10): незакрытый SEARCH-блок перед новым SEARCH", False, "parse_error"),
        ("без активного FILE:/WRITE: лишний маркер '>>>>>>> REPLACE' вне блока", False, "parse_error"),
        ("Не указан FILE: / WRITE: перед блоком", False, "parse_error"),
        ("Для блока CONTENT требуется явная директива WRITE: или NEW_FILE: (a.py)", False, "parse_error"),
        ("Пустой SEARCH-блок для a.py", False, "parse_error"),
        (
            "Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — правки отклонены",
            False,
            "mixed_payload",
        ),
        ("Блоки FILE/SEARCH/REPLACE или WRITE/CONTENT не найдены.", False, "no_blocks"),
        ("Файл не найден: src/missing.py", False, "missing_file"),
        ("Непонятный сбой", False, "other"),
    ],
)
def test_classify_patch_failure(reason: str, is_security: bool, expected: str) -> None:
    assert classify_patch_failure(reason, is_security=is_security) == expected


def test_parse_request_manifest_stats_complete_and_truncated() -> None:
    complete_text = (
        "### REQUEST Context\n\n"
        "### Manifest [COMPLETE]\n"
        "- `OK` — `READ: a.py`\n"
        "- `UNCHANGED` — `READ: b.py`\n"
        "- `UNCHANGED (cached)` — `READ: c.py`\n"
        "\n<!-- EOF -->\n"
    )
    assert parse_request_manifest_stats(complete_text) == (False, 2)

    truncated_crlf = (
        "### REQUEST Context\r\n"
        "### Manifest [TRUNCATED]\r\n"
        "- `TRUNCATED` — `GLOB: src/**`\r\n"
        "- `UNCHANGED` — `READ: d.py`\r\n"
        "- `OMITTED (budget)` — `READ: e.py`\r\n"
        "\r\n<!-- EOF -->\r\n"
    )
    assert parse_request_manifest_stats(truncated_crlf) == (True, 1)


def test_parse_request_manifest_stats_missing_and_embedded() -> None:
    assert parse_request_manifest_stats("no manifest here") == (False, 0)

    embedded = (
        "```markdown\n"
        "### Manifest [TRUNCATED]\n"
        "- `UNCHANGED` — `READ: fake.py`\n"
        "```\n\n"
        "### Manifest [COMPLETE]\n"
        "- `OK` — `READ: real.py`\n"
    )
    assert parse_request_manifest_stats(embedded) == (False, 0)


def test_load_telemetry_events_missing_and_empty(tmp_path: Path) -> None:
    assert load_telemetry_events(tmp_path) == ([], 0)

    tel_path = tmp_path / TELEMETRY_FILE_REL
    tel_path.parent.mkdir(parents=True)
    tel_path.write_text("\n   \r\n", encoding="utf-8")
    assert load_telemetry_events(tmp_path) == ([], 0)


def test_load_telemetry_events_crlf_corrupt_and_bad_types(tmp_path: Path) -> None:
    tel_path = tmp_path / TELEMETRY_FILE_REL
    tel_path.parent.mkdir(parents=True)
    lines = [
        b'{"ts":"2026-01-01T00:00:00Z","event":"ctx","tokens":1000}',
        b"not json at all",
        b"[1, 2, 3]",
        b'{"ts":"2026-01-01T00:00:01Z","event":"unknown"}',
        b'{"event":"ctx","tokens":500}',
        b'{"ts":"2026-01-01T00:00:02Z","event":"ctx","tokens":"bad"}',
        b'{"ts":"2026-01-01T00:00:03Z","event":"patch","rc":true}',
        b'{"ts":"2026-01-01T00:00:04Z","event":"patch","rc":1,"failure_kinds":{"x":-1}}',
        b'\xff\xfe{"broken":true}',
        b'{"ts":"2026-01-01T00:00:05Z","event":"request","rc":0,"truncated":true,"unchanged":2}',
        b"",
    ]
    tel_path.write_bytes(b"\r\n".join(lines))

    events, corrupt = load_telemetry_events(tmp_path)
    assert [ev["event"] for ev in events] == ["ctx", "request"]
    assert corrupt == 8


def test_load_telemetry_events_reads_archive_then_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telemetry, "MAX_TELEMETRY_BYTES", 180)
    assert record_ctx_event(tmp_path, tokens=1000)
    assert record_verify_event(tmp_path, rc=0, tool="pytest", extra={"tier": "tier1"})

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert (tmp_path / TELEMETRY_ARCHIVE_REL).exists()
    assert [ev["event"] for ev in events] == ["ctx", "verify"]


def test_load_telemetry_events_rejects_symlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "telemetry.jsonl").write_text(
        '{"ts":"2026-01-01T00:00:00Z","event":"ctx","tokens":500}\n',
        encoding="utf-8",
    )
    _make_symlink_or_skip(repo / ".ai", outside, target_is_dir=True)
    assert load_telemetry_events(repo) == ([], 0)


def test_summarize_and_format_telemetry_full() -> None:
    events: list[dict[str, object]] = [
        {"ts": "2026-01-01T00:00:00Z", "event": "ctx", "tokens": 1000},
        {"ts": "2026-01-01T00:01:00Z", "event": "ctx", "tokens": 2000},
        {"ts": "2026-01-01T00:02:00Z", "event": "ctx", "tokens": 6000},
        {"ts": "2026-01-01T00:03:00Z", "event": "request", "rc": 0, "truncated": True, "unchanged": 2},
        {"ts": "2026-01-01T00:04:00Z", "event": "request", "rc": 0, "truncated": False, "unchanged": 1},
        {"ts": "2026-01-01T00:05:00Z", "event": "request", "rc": 0, "truncated": False, "unchanged": 0},
        {"ts": "2026-01-01T00:06:00Z", "event": "request", "rc": 0, "truncated": True, "unchanged": 3},
        {"ts": "2026-01-01T00:07:00Z", "event": "patch", "rc": 0, "applied": 2, "failed": 0},
        {"ts": "2026-01-01T00:08:00Z", "event": "patch", "rc": 0, "applied": 1, "failed": 0},
        {
            "ts": "2026-01-01T00:09:00Z",
            "event": "patch",
            "rc": 1,
            "applied": 0,
            "failed": 2,
            "failure_kinds": {"search_miss": 2, "security": 1},
        },
        {
            "ts": "2026-01-01T00:10:00Z",
            "event": "patch",
            "rc": 1,
            "is_security": True,
            "failure_kinds": {},
        },
        {
            "ts": "2026-01-01T00:11:00Z",
            "event": "verify",
            "rc": 1,
            "tier": "tier1",
            "duration_ms": 100,
            "escalated": True,
        },
        {
            "ts": "2026-01-01T00:12:00Z",
            "event": "verify",
            "rc": 0,
            "tier": "tier1",
            "duration_ms": 200,
        },
        {
            "ts": "2026-01-01T00:13:00Z",
            "event": "verify",
            "rc": 0,
            "tier": "tier2",
            "duration_ms": 1000,
        },
        {"ts": "2026-01-01T00:14:00Z", "event": "verify", "rc": 0, "status": "skip"},
        {
            "ts": "2026-01-01T00:15:00Z",
            "event": "verify",
            "rc": 0,
            "tier": "custom",
            "duration_ms": 400,
        },
        # Invalid field types passed directly must be ignored safely
        {"ts": "2026-01-01T00:16:00Z", "event": "ctx", "tokens": "oops"},
    ]

    summary = summarize_telemetry(events, corrupt_lines=3)
    assert summary.total_events == 17
    assert summary.corrupt_lines == 3
    assert summary.ctx_count == 4
    assert summary.ctx_tokens_avg == 3000.0
    assert summary.ctx_tokens_median == 2000.0
    assert summary.ctx_tokens_min == 1000
    assert summary.ctx_tokens_max == 6000

    assert summary.request_count == 4
    assert summary.requests_per_ctx == 1.0
    assert summary.requests_per_applied_patch == 2.0
    assert summary.request_truncated == 2
    assert summary.request_unchanged == 6

    assert summary.patch_count == 4
    assert summary.patch_applied == 2
    assert summary.patch_rejected == 2
    assert summary.patch_security == 2
    assert summary.patch_failure_kinds == {"search_miss": 2, "security": 2}

    assert summary.verify_count == 5
    assert summary.verify_tier1 == 2
    assert summary.verify_tier2 == 1
    assert summary.verify_skip == 1
    assert summary.verify_custom == 1
    assert summary.verify_escalations == 1
    assert summary.verify_tier1_share == pytest.approx(2 / 3)
    assert summary.verify_tier2_share == pytest.approx(1 / 3)
    assert summary.verify_avg_duration_ms == {"tier1": 150.0, "tier2": 1000.0, "custom": 400.0}

    rendered = format_telemetry_stats(summary)
    assert "событий: 17, битых строк: 3" in rendered
    assert "avg=3000, median=2000, range=1000..6000" in rendered
    assert "на ai-ctx: 1.00 | на применённый PATCH: 2.00" in rendered
    assert "truncated: 2 | unchanged: 6" in rendered
    assert "applied: 2 | rejected: 2 | security: 2" in rendered
    assert "причины отказа: search_miss=2, security=2" in rendered
    assert "tier1: 2 (66.7%) | tier2: 1 (33.3%) | skip: 1 | custom: 1 | эскалаций: 1" in rendered
    assert "duration_ms (avg): tier1=150 ms, tier2=1000 ms, custom=400 ms" in rendered
    assert "- RUN:" not in rendered


def test_summarize_and_format_telemetry_with_run_events() -> None:
    events: list[dict[str, object]] = [
        {
            "ts": "2026-01-01T00:00:00Z",
            "event": "run",
            "rc": 0,
            "steps_completed": 2,
            "turns": 4,
            "verify_fails": 1,
            "input_tokens": 1000,
            "output_tokens": 200,
            "thought_tokens": 50,
            "tokens_estimated": False,
            "duration_ms": 1000,
        },
        {
            "ts": "2026-01-01T00:05:00Z",
            "event": "run",
            "rc": 1,
            "steps_completed": 1,
            "turns": 3,
            "verify_fails": 2,
            "input_tokens": 500,
            "output_tokens": 100,
            "thought_tokens": 0,
            "tokens_estimated": True,
            "duration_ms": 3000,
        },
        # Invalid field types passed directly must be ignored safely
        {
            "ts": "2026-01-01T00:10:00Z",
            "event": "run",
            "rc": True,
            "steps_completed": -1,
            "input_tokens": "oops",
            "tokens_estimated": "yes",
            "duration_ms": -10,
        },
    ]

    summary = summarize_telemetry(events)
    assert summary.total_events == 3
    assert summary.corrupt_lines == 0
    assert summary.run_count == 3
    assert summary.run_ok == 1
    assert summary.run_failed == 1
    assert summary.run_steps_completed == 3
    assert summary.run_turns == 7
    assert summary.run_verify_fails == 3
    assert summary.run_input_tokens == 1500
    assert summary.run_output_tokens == 300
    assert summary.run_thought_tokens == 50
    assert summary.run_tokens_estimated == 1
    assert summary.run_avg_duration_ms == 2000.0
    assert summary.run_gc_masked_msgs == 0
    assert summary.run_gc_saved_tokens == 0
    assert summary.run_ctx_rebuilds == 0

    rendered = format_telemetry_stats(summary)
    assert "- RUN: 3 | ok: 1 | failed: 1 | steps: 3 | turns: 7 | verify_fails: 3" in rendered
    assert "tokens: in=1500, out=300, thought=50, est=1 | duration_ms (avg): 2000 ms" in rendered
    assert "  gc:" not in rendered


def test_summarize_and_format_telemetry_with_run_gc_and_rebuild() -> None:
    events: list[dict[str, object]] = [
        {"ts": "2026-01-01T00:00:00Z", "event": "run", "rc": 0},
        {
            "ts": "2026-01-01T00:01:00Z",
            "event": "run",
            "rc": 0,
            "gc_masked_msgs": 3,
            "gc_saved_tokens": 1200,
            "ctx_rebuilds": 1,
        },
        {
            "ts": "2026-01-01T00:02:00Z",
            "event": "run",
            "rc": 1,
            "gc_masked_msgs": -1,
            "gc_saved_tokens": True,
            "ctx_rebuilds": "bad",
        },
    ]

    summary = summarize_telemetry(events)
    assert summary.run_gc_masked_msgs == 3
    assert summary.run_gc_saved_tokens == 1200
    assert summary.run_ctx_rebuilds == 1

    rendered = format_telemetry_stats(summary)
    assert "  gc: masked=3, saved_tokens=1200, rebuilds=1" in rendered

    partial_summary = summarize_telemetry(
        [{"ts": "2026-01-01T00:03:00Z", "event": "run", "rc": 0, "ctx_rebuilds": 2}]
    )
    partial_rendered = format_telemetry_stats(partial_summary)
    assert "  gc: rebuilds=2" in partial_rendered
    assert "masked=" not in partial_rendered
    assert "saved_tokens=" not in partial_rendered


def test_apply_stats_missing_file_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda **_kw: tmp_path)
    rc = apply_mod.main(["--stats"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "отсутствует или пуста" in captured.out


def test_apply_stats_outputs_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda **_kw: tmp_path)
    assert record_ctx_event(tmp_path, tokens=1500)
    assert record_request_event(tmp_path, rc=0, truncated=False, unchanged=1)
    assert record_patch_event(tmp_path, rc=0, applied=1)
    assert record_verify_event(tmp_path, rc=0, duration_ms=250, extra={"tier": "tier1"})

    rc = apply_mod.main(["--stats"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Телеметрия (событий: 4, битых строк: 0)" in captured.out
    assert "avg=1500, median=1500, range=1500..1500" in captured.out
    assert "tier1: 1 (100.0%)" in captured.out


@pytest.mark.parametrize("conflict_flag", ["--watch", "--undo", "--archive"])
def test_apply_stats_rejects_incompatible_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    conflict_flag: str,
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda **_kw: tmp_path)
    rc = apply_mod.main(["--stats", conflict_flag])
    captured = capsys.readouterr()
    assert rc == 1
    assert "--stats" in captured.err
