from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ai_kit.core import watcher as watcher_mod
from ai_kit.core.contracts import PATCH_REJECT_MARKER
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.patcher import PatchFailure


def _make_py_project(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")
    return pytest_bin, ruff_bin


def _write_snapshot_manifest(tmp_path: Path, name: str, rel_paths: list[str]) -> Path:
    snap_dir = tmp_path / ".ai" / "undo" / name
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "manifest.json").write_text(
        json.dumps({"entries": [{"rel_path": rel} for rel in rel_paths]}),
        encoding="utf-8",
    )
    return snap_dir


def _forbid_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("clipboard must not be called in headless mode")

    monkeypatch.setattr(watcher_mod, "write_clipboard", _fail)
    monkeypatch.setattr(watcher_mod, "read_clipboard", _fail)


def test_format_verify_feedback_attempt_1_and_stop_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_clipboard(monkeypatch)
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.parent.mkdir(parents=True)
    content = "x = 1\n"
    mod_file.write_text(content, encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_fmt", ["src/mod.py"])

    err_with_fence = "AssertionError\n```python\nassert 1 == 2\n```"
    fb_attempt_1 = watcher_mod.format_verify_feedback(
        "pytest -q",
        1,
        err_with_fence,
        tmp_path,
        snap,
        verify_attempt=1,
    )
    assert "Проверка `pytest -q`" in fb_attempt_1 or "`pytest -q` упала (exit 1)" in fb_attempt_1
    assert "СТОП-СИГНАЛ" not in fb_attempt_1
    assert f"`src/mod.py` `[sha:{norm_sha8(content)}]`" in fb_attempt_1
    assert "````text\n" in fb_attempt_1
    assert err_with_fence in fb_attempt_1

    fb_attempt_2 = watcher_mod.format_verify_feedback(
        "pytest -q",
        1,
        "boom",
        tmp_path,
        snap,
        verify_attempt=watcher_mod._MAX_VERIFY_FAILURES_STOP,
    )
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb_attempt_2
    assert "REQUEST" in fb_attempt_2

    fb_attempt_3 = watcher_mod.format_verify_feedback(
        "pytest -q",
        1,
        "boom",
        tmp_path,
        None,
        verify_attempt=3,
    )
    assert "🛑 СТОП-СИГНАЛ (попытка 3 подряд без успеха)" in fb_attempt_3


def test_send_verify_feedback_matches_format_verify_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)

    expected = watcher_mod.format_verify_feedback(
        "pytest",
        1,
        "boom",
        tmp_path,
        None,
        verify_attempt=2,
    )
    watcher_mod._send_verify_feedback("pytest", 1, "boom", tmp_path, None, verify_attempt=2)
    assert captured == [expected]


def test_format_patch_reject_feedback_public_api() -> None:
    normal = watcher_mod.format_patch_reject_feedback(
        [
            PatchFailure(
                idx=1,
                rel_path="src/app.py",
                reason="SHA не совпал",
                actual_sha="deadbeef",
                hint="Актуальный контекст строки",
            )
        ]
    )
    assert normal.startswith(PATCH_REJECT_MARKER)
    assert "`src/app.py` `[sha:deadbeef]`" in normal
    assert "[1] SHA не совпал" in normal
    assert "Актуальный контекст строки" in normal

    secured = watcher_mod.format_patch_reject_feedback(
        [
            PatchFailure(
                idx=1,
                rel_path=".env",
                reason="Секрет запрещён",
                actual_sha="12345678",
                hint="API_KEY=secret",
                is_security=True,
            )
        ]
    )
    assert "12345678" not in secured
    assert "API_KEY=secret" not in secured

    fallback = watcher_mod.format_patch_reject_feedback([])
    assert "Патч отклонён." in fallback


def test_run_verify_headless_never_touches_clipboard_on_pass_skip_fail_and_syntax_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_clipboard(monkeypatch)
    pytest_bin, _ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Docs\n", encoding="utf-8")
    (tmp_path / ".ai").mkdir()
    (tmp_path / ".ai" / "current-task.md").write_text(
        "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n",
        encoding="utf-8",
    )

    snap_code = _write_snapshot_manifest(tmp_path, "snap_code", ["src/mod.py"])
    snap_docs = _write_snapshot_manifest(tmp_path, "snap_docs", ["README.md"])

    pytest_rc = {"code": 0}

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="-q")
        if cmd[:3] == [str(pytest_bin), "-q", "--tb=short"]:
            out = "FAILED tests/test_mod.py::test_x" if pytest_rc["code"] else "1 passed"
            return subprocess.CompletedProcess(cmd, returncode=pytest_rc["code"], stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Allowlist skip: rc=0, is_full_gate=False, empty feedback
    assert watcher_mod.run_verify_headless(tmp_path, None, undo_snapshot=snap_docs) == (0, False, "")

    # Passing fast verify (intermediate step): rc=0, is_full_gate=False, empty feedback
    assert watcher_mod.run_verify_headless(tmp_path, None, undo_snapshot=snap_code) == (0, False, "")

    # Passing full verify: rc=0, is_full_gate=True, empty feedback
    assert watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_code, full_verify=True
    ) == (0, True, "")

    # Failing verify attempt 1: no stop signal
    pytest_rc["code"] = 1
    rc1, gate1, fb1 = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_code, verify_attempt=1
    )
    assert rc1 == 1
    assert gate1 is False
    expected_sha = norm_sha8("x = 1\n")
    assert "FAILED tests/test_mod.py::test_x" in fb1
    assert f"`src/mod.py` `[sha:{expected_sha}]`" in fb1
    assert "СТОП-СИГНАЛ" not in fb1

    # Failing verify attempt 2: stop signal included
    rc2, gate2, fb2 = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_code, verify_attempt=2
    )
    assert rc2 == 1
    assert gate2 is False
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb2

    # SyntaxError before pytest: returns (1, False, feedback) without calling clipboard
    mod_file.write_text("def broken(:\n", encoding="utf-8")
    rc_syn, gate_syn, fb_syn = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_code, verify_attempt=2
    )
    assert rc_syn == 1
    assert gate_syn is False
    assert "ast.parse" in fb_syn
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb_syn
