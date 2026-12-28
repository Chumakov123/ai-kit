from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.core import watcher as watcher_mod
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    PROMPT_OUTPUT_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
)
from ai_kit.core.patcher import PatchFailure
from ai_kit.core.telemetry import (
    TELEMETRY_FILE_REL,
    load_telemetry_events,
    summarize_telemetry,
)


def _write_block(rel_path: str, content: str, *, directive: str = "WRITE") -> str:
    return (
        f"{directive}: {rel_path}\n"
        f"{CONTENT_START_MARKER}\n"
        f"{content}\n"
        f"{CONTENT_END_MARKER}\n"
    )


def _patch_block(
    rel_path: str,
    search: str,
    replace: str,
    *,
    sha: str = "",
) -> str:
    sha_suffix = f" [sha:{sha}]" if sha else ""
    return (
        f"FILE: {rel_path}{sha_suffix}\n"
        f"{SEARCH_START_MARKER}\n"
        f"{search}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{replace}\n"
        f"{SEARCH_END_MARKER}\n"
    )


def _make_watch_ctx(repo_root: Path, *, argv: list[str] | None = None) -> watcher_mod._WatchCtx:
    args = apply_mod.build_parser().parse_args(argv or [])
    return watcher_mod._WatchCtx(
        repo_root=repo_root,
        args=args,
        verify_cmd=None,
        max_req_tokens=4000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )


def test_apply_wrapper_forwards_out_errors(tmp_path: Path) -> None:
    errors: list[PatchFailure] = []
    rc = apply_mod.apply_patch_text(
        _patch_block("missing.py", "a", "b"),
        tmp_path,
        out_errors=errors,
    )
    assert rc == 1
    assert len(errors) == 1
    assert "missing.py" in errors[0].reason
    assert errors[0].is_security is False


def test_run_once_records_applied_patch_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    payload = _write_block("a.py", "x = 1", directive="NEW_FILE") + _write_block(
        "b.py", "y = 2", directive="NEW_FILE"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))

    rc = apply_mod.main([])
    assert rc == 0

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "patch"
    assert ev["source"] == "once"
    assert ev["rc"] == 0
    assert ev["applied"] == 2
    assert ev["failed"] == 0
    assert ev["files"] == 2
    assert ev["failure_kinds"] == {}
    assert ev["is_security"] is False
    assert isinstance(ev["duration_ms"], int) and ev["duration_ms"] >= 0


def test_run_once_records_rejected_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    payload = _patch_block("app.py", "missing", "new") + _patch_block(
        "app.py", "value = 1", "value = 2", sha="0000000"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))

    rc = apply_mod.main([])
    assert rc == 1

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "patch"
    assert ev["source"] == "once"
    assert ev["rc"] == 1
    assert ev["applied"] == 0
    assert ev["failed"] == 2
    assert ev["files"] == 0
    assert ev["is_security"] is False
    assert ev["failure_kinds"] == {"search_miss": 1, "sha_mismatch": 1}

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.patch_count == 1
    assert summary.patch_applied == 0
    assert summary.patch_rejected == 1
    assert summary.patch_security == 0
    assert summary.patch_failure_kinds == {"search_miss": 1, "sha_mismatch": 1}


def test_run_once_records_security_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    (tmp_path / "existing.py").write_text("keep = True\n", encoding="utf-8")
    payload = _write_block("../escape.py", "bad = 1", directive="WRITE") + _write_block(
        "existing.py", "overwrite", directive="WRITE"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))

    rc = apply_mod.main([])
    assert rc == 1

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "patch"
    assert ev["source"] == "once"
    assert ev["rc"] == 1
    assert ev["failed"] == 2
    assert ev["is_security"] is True
    assert ev["failure_kinds"] == {"security": 2}

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.patch_rejected == 1
    assert summary.patch_security == 2


@pytest.mark.parametrize(
    ("argv", "payload"),
    [
        (["--dry-run"], _write_block("dry.py", "x = 1", directive="NEW_FILE")),
        (
            [],
            (
                f"{PROMPT_OUTPUT_MARKER}\n{SEARCH_START_MARKER}\na\n"
                f"{BLOCK_SEP_MARKER}\nb\n{SEARCH_END_MARKER}\n"
            ),
        ),
        ([], ""),
        ([], "   \n\t  "),
    ],
)
def test_run_once_skips_dry_run_outgoing_prompt_and_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    payload: str,
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))

    apply_mod.main(argv)
    assert not (tmp_path / TELEMETRY_FILE_REL).exists()
    assert load_telemetry_events(tmp_path) == ([], 0)


def test_watch_patch_records_applied_rejected_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *_a, **_kw: None)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    ctx = _make_watch_ctx(tmp_path)
    watcher_mod._handle_watch_patch(ctx, _write_block("ok.py", "x = 1", directive="NEW_FILE"))
    watcher_mod._handle_watch_patch(
        ctx,
        _patch_block("ok.py", "absent", "x = 2") + _patch_block("missing.py", "a", "b"),
    )
    watcher_mod._handle_watch_patch(ctx, _write_block("../outside.py", "bad = 1", directive="WRITE"))

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 3

    ev_ok, ev_fail, ev_sec = events
    assert ev_ok["event"] == "patch"
    assert ev_ok["source"] == "watch"
    assert ev_ok["rc"] == 0
    assert ev_ok["applied"] == 1
    assert ev_ok["failed"] == 0
    assert ev_ok["files"] == 1
    assert ev_ok["failure_kinds"] == {}
    assert ev_ok["is_security"] is False

    assert ev_fail["source"] == "watch"
    assert ev_fail["rc"] == 1
    assert ev_fail["applied"] == 0
    assert ev_fail["failed"] == 2
    assert ev_fail["is_security"] is False
    assert ev_fail["failure_kinds"] == {"missing_file": 1, "search_miss": 1}

    assert ev_sec["source"] == "watch"
    assert ev_sec["rc"] == 1
    assert ev_sec["applied"] == 0
    assert ev_sec["failed"] == 1
    assert ev_sec["is_security"] is True
    assert ev_sec["failure_kinds"] == {"security": 1}

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.patch_count == 3
    assert summary.patch_applied == 1
    assert summary.patch_rejected == 2
    assert summary.patch_security == 1
    assert summary.patch_failure_kinds == {
        "missing_file": 1,
        "search_miss": 1,
        "security": 1,
    }


@pytest.mark.parametrize(
    ("argv", "payload"),
    [
        (["--dry-run"], _write_block("dry.py", "x = 1", directive="NEW_FILE")),
        (
            [],
            (
                f"{PROMPT_OUTPUT_MARKER}\n{SEARCH_START_MARKER}\na\n"
                f"{BLOCK_SEP_MARKER}\nb\n{SEARCH_END_MARKER}\n"
            ),
        ),
        ([], ""),
        ([], "  \r\n "),
    ],
)
def test_watch_patch_skips_dry_run_outgoing_prompt_and_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    payload: str,
) -> None:
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *_a, **_kw: None)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    ctx = _make_watch_ctx(tmp_path, argv=argv)
    watcher_mod._handle_watch_patch(ctx, payload)
    assert not (tmp_path / TELEMETRY_FILE_REL).exists()
    assert load_telemetry_events(tmp_path) == ([], 0)
