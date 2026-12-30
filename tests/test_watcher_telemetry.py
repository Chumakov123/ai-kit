from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ai_kit.core import watcher as watcher_mod
from ai_kit.core.contracts import REQUEST_END_MARKER, REQUEST_START_MARKER
from ai_kit.core.telemetry import load_telemetry_events, summarize_telemetry


def _make_py_project(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")
    return pytest_bin, ruff_bin


def _write_plan(tmp_path: Path, body: str) -> None:
    plan_dir = tmp_path / ".ai"
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / "current-task.md").write_text(body, encoding="utf-8")


def _write_snapshot_manifest(tmp_path: Path, name: str, rel_paths: list[str]) -> Path:
    snap_dir = tmp_path / ".ai" / "undo" / name
    snap_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"entries": [{"rel_path": rel} for rel in rel_paths]}
    (snap_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return snap_dir


def _fake_subprocess_factory(
    *,
    has_testmon: bool = False,
    pytest_rc: int = 0,
    custom_rc: int = 0,
) -> tuple[list[list[str]], object]:
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if "--help" in cmd:
            out = "--testmon" if has_testmon else "no plugin"
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=out)
        if any("pytest" in part for part in cmd):
            return subprocess.CompletedProcess(
                cmd,
                returncode=pytest_rc,
                stdout="ok" if pytest_rc == 0 else "FAILED tests/test_app.py::test_x",
            )
        if any("ruff" in part for part in cmd):
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="All checks passed!")
        return subprocess.CompletedProcess(
            cmd,
            returncode=custom_rc,
            stdout="ok" if custom_rc == 0 else "custom failure",
        )

    return ran, fake_run


def test_handle_request_records_truncated_unchanged_and_keeps_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = (
        f"{REQUEST_START_MARKER}\n"
        "READ: src/a.py\n"
        "READ: src/b.py\n"
        "SIG: src/c.py\n"
        f"{REQUEST_END_MARKER}\n"
    )
    response = (
        "### REQUEST Context\n\n"
        "### Manifest [TRUNCATED]\n"
        "- `OK` — `READ: src/a.py`\n"
        "- `UNCHANGED` — `READ: src/b.py`\n"
        "- `UNCHANGED (sha)` — `SIG: src/c.py`\n"
    )
    calls: list[tuple[str, Path, int, bool, bool]] = []

    def fake_exec(
        text: str,
        repo_root: Path,
        *,
        max_tokens: int,
        allow_test: bool,
        allow_secrets: bool = False,
    ) -> tuple[int, str]:
        calls.append((text, repo_root, max_tokens, allow_test, allow_secrets))
        return 0, response

    monkeypatch.setattr(watcher_mod, "execute_request_text", fake_exec)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    rc, out = watcher_mod._handle_request(
        payload,
        tmp_path,
        max_req_tokens=4000,
        allow_test=False,
        allow_secrets=True,
        force_clipboard=True,
    )

    assert (rc, out) == (0, response)
    assert calls == [(payload, tmp_path, 4000, False, True)]

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "request"
    assert ev["rc"] == 0
    assert ev["ops"] == 3
    assert isinstance(ev["tokens"], int) and ev["tokens"] > 0
    assert isinstance(ev["duration_ms"], int) and ev["duration_ms"] >= 0
    assert ev["truncated"] is True
    assert ev["unchanged"] == 2


def test_handle_request_records_error_and_secret_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = f"{REQUEST_START_MARKER}\nREAD: secret.env\nREAD: app.py\n{REQUEST_END_MARKER}\n"
    outcomes = iter([(1, "bad request"), (2, "secret detected")])
    monkeypatch.setattr(watcher_mod, "execute_request_text", lambda *_a, **_kw: next(outcomes))

    rc1, out1 = watcher_mod._handle_request(
        payload, tmp_path, max_req_tokens=4000, allow_test=False, force_clipboard=True
    )
    rc2, out2 = watcher_mod._handle_request(
        payload, tmp_path, max_req_tokens=4000, allow_test=False, force_clipboard=True
    )

    assert (rc1, out1) == (1, "")
    assert (rc2, out2) == (2, "")

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert [ev["rc"] for ev in events] == [1, 2]
    for ev in events:
        assert ev["event"] == "request"
        assert ev["ops"] == 2
        assert ev["tokens"] == 0
        assert ev["truncated"] is False
        assert ev["unchanged"] == 0
        assert isinstance(ev["duration_ms"], int) and ev["duration_ms"] >= 0


def test_run_verify_records_skip_event(tmp_path: Path) -> None:
    _make_py_project(tmp_path)
    (tmp_path / "README.md").write_text("# Docs\n", encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_skip", ["README.md"])

    rc = watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap)
    assert rc == 0

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "verify"
    assert ev["rc"] == 0
    assert ev["tier"] == "skip"
    assert ev["status"] == "skip"
    assert ev["escalated"] is False
    assert isinstance(ev["duration_ms"], int) and ev["duration_ms"] >= 0
    assert "escalate_reason" not in ev


def test_run_verify_records_syntax_error_for_tier1_and_tier2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_py_project(tmp_path)
    _write_plan(tmp_path, "- [ ] Step 1\n- [ ] Step 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "app.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", "utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_syntax", ["src/app.py"])

    _ran, fake_run = _fake_subprocess_factory(has_testmon=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    rc_t1 = watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap)
    rc_t2 = watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap, full_verify=True)

    assert rc_t1 == 1
    assert rc_t2 == 1

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 2

    ev1, ev2 = events
    assert ev1["tier"] == "tier1"
    assert ev1["status"] == "syntax_error"
    assert ev1["tool"] == "ast.parse"
    assert ev1["rc"] == 1
    assert ev1["escalated"] is False
    assert "escalate_reason" not in ev1

    assert ev2["tier"] == "tier2"
    assert ev2["status"] == "syntax_error"
    assert ev2["tool"] == "ast.parse"
    assert ev2["rc"] == 1
    assert ev2["escalated"] is True
    assert ev2["escalate_reason"] == "--full-verify"


def test_run_verify_records_tier1_tier2_escalation_and_custom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_py_project(tmp_path)
    _write_plan(tmp_path, "- [ ] Step 1\n- [ ] Step 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "app.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", "utf-8")
    (tmp_path / "conftest.py").write_text("", encoding="utf-8")

    snap_t1 = _write_snapshot_manifest(tmp_path, "snap_t1", ["src/app.py"])
    snap_t2_cfg = _write_snapshot_manifest(tmp_path, "snap_t2_cfg", ["conftest.py"])
    (tmp_path / "src" / "orphan.py").write_text("X = 1\n", encoding="utf-8")
    snap_t2_orphan = _write_snapshot_manifest(tmp_path, "snap_t2_orphan", ["src/orphan.py"])

    _ran, fake_run = _fake_subprocess_factory(has_testmon=False, pytest_rc=0, custom_rc=2)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_t1) == 0
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_t2_cfg) == 0
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_t2_orphan) == 0
    assert watcher_mod.run_verify(tmp_path, "echo custom-fail", undo_snapshot=snap_t1) == 2

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 4

    ev_t1, ev_cfg, ev_orphan, ev_custom = events
    assert ev_t1["tier"] == "tier1"
    assert ev_t1["status"] == "ok"
    assert ev_t1["escalated"] is False
    assert "escalate_reason" not in ev_t1

    assert ev_cfg["tier"] == "tier2"
    assert ev_cfg["status"] == "ok"
    assert ev_cfg["escalated"] is True
    assert ev_cfg["escalate_reason"] == "изменены shared/config-файлы"

    assert ev_orphan["tier"] == "tier2"
    assert ev_orphan["status"] == "ok"
    assert ev_orphan["escalated"] is True
    assert ev_orphan["escalate_reason"] == "нет парных тестов"

    assert ev_custom["tier"] == "custom"
    assert ev_custom["status"] == "fail"
    assert ev_custom["rc"] == 2
    assert ev_custom["tool"] == "echo custom-fail"
    assert ev_custom["escalated"] is False

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.verify_count == 4
    assert summary.verify_tier1 == 1
    assert summary.verify_tier2 == 2
    assert summary.verify_custom == 1
    assert summary.verify_escalations == 2


def test_run_verify_cmds_telemetry_tier1_tier2_custom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_py_project(tmp_path)
    _write_plan(tmp_path, "- [ ] Step 1\n- [ ] Step 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "app.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    (tmp_path / "src" / "orphan.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", "utf-8")

    snap_t1 = _write_snapshot_manifest(tmp_path, "snap_cmds_t1", ["src/app.py"])
    snap_orphan = _write_snapshot_manifest(tmp_path, "snap_cmds_orphan", ["src/orphan.py"])
    verify_cmds = ["pytest", "ruff check .", "mypy src"]

    ran, fake_run = _fake_subprocess_factory(has_testmon=False, pytest_rc=0, custom_rc=0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _txt: True)

    ran.clear()
    assert watcher_mod.run_verify(
        tmp_path, verify_cmds, undo_snapshot=snap_t1, verify_two_tier=True
    ) == 0
    assert ["mypy", "--follow-imports=silent", "src/app.py"] in ran

    ran.clear()
    assert watcher_mod.run_verify(
        tmp_path, verify_cmds, undo_snapshot=snap_t1, full_verify=True, verify_two_tier=True
    ) == 0
    assert any("mypy" in part for cmd in ran for part in cmd)

    ran.clear()
    assert watcher_mod.run_verify(
        tmp_path, verify_cmds, undo_snapshot=snap_orphan, verify_two_tier=True
    ) == 0
    assert any("mypy" in part for cmd in ran for part in cmd)

    ran.clear()
    assert watcher_mod.run_verify(
        tmp_path, verify_cmds, undo_snapshot=snap_t1, verify_two_tier=False
    ) == 0
    assert any("mypy" in part for cmd in ran for part in cmd)

    assert watcher_mod.run_verify(
        tmp_path, ["echo custom-ok"], undo_snapshot=snap_t1, verify_two_tier=True
    ) == 0

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 5

    ev_t1, ev_full, ev_orphan, ev_disabled, ev_non_py = events
    assert ev_t1["tier"] == "tier1"
    assert ev_t1["status"] == "ok"
    assert ev_t1["rc"] == 0
    assert ev_t1["escalated"] is False
    assert "escalate_reason" not in ev_t1

    assert ev_full["tier"] == "tier2"
    assert ev_full["status"] == "ok"
    assert ev_full["rc"] == 0
    assert ev_full["escalated"] is True
    assert ev_full["escalate_reason"] == "--full-verify"

    assert ev_orphan["tier"] == "tier2"
    assert ev_orphan["status"] == "ok"
    assert ev_orphan["rc"] == 0
    assert ev_orphan["escalated"] is True
    assert ev_orphan["escalate_reason"] == "нет парных тестов"

    assert ev_disabled["tier"] == "custom"
    assert ev_disabled["status"] == "ok"
    assert ev_disabled["rc"] == 0
    assert ev_disabled["escalated"] is False
    assert "escalate_reason" not in ev_disabled

    assert ev_non_py["tier"] == "custom"
    assert ev_non_py["status"] == "ok"
    assert ev_non_py["rc"] == 0
    assert ev_non_py["escalated"] is False
    assert "escalate_reason" not in ev_non_py

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.verify_count == 5
    assert summary.verify_tier1 == 1
    assert summary.verify_tier2 == 2
    assert summary.verify_custom == 2
    assert summary.verify_escalations == 2
