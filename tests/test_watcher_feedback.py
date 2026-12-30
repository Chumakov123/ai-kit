from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ai_kit.core import watcher as watcher_mod
from ai_kit.core.contracts import PATCH_REJECT_MARKER, is_patch_payload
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
    assert "FILE/SEARCH/REPLACE, WRITE, MOVE или DELETE" in fb_attempt_1
    assert not is_patch_payload(fb_attempt_1)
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
    assert "FILE/SEARCH/REPLACE, WRITE, MOVE или DELETE" in normal
    assert not is_patch_payload(normal)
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


def test_extract_verify_failure_signature_tools_codes_and_normalization() -> None:
    sig_fn = watcher_mod._extract_verify_failure_signature
    vf = watcher_mod._VerifyFailure

    assert sig_fn([]) == ""

    # pytest: normalized node-ids, strips ANSI, reason, and line/col
    pytest_out = (
        "\x1b[31mFAILED\x1b[0m tests\\test_mod.py::test_a - AssertionError: boom\n"
        "FAILED tests/test_mod.py::TestCls::test_b[x-1]\n"
        "ERROR collecting tests/test_broken.py\n"
        "ERROR tests/test_broken.py\n"
        "ERROR: usage: pytest [options]\n"
    )
    assert sig_fn([vf(r".venv\Scripts\pytest.exe -q", 1, pytest_out)]) == (
        "pytest:ERROR tests/test_broken.py,"
        "FAILED tests/test_mod.py::TestCls::test_b[x-1],"
        "FAILED tests/test_mod.py::test_a"
    )
    assert sig_fn([vf("python -m pytest -q", 1, "no tests ran")]) == "pytest"
    assert sig_fn([vf("python -X utf8 -m pytest -q", 1, "no tests ran")]) == "pytest"
    assert sig_fn([vf("uv run pytest -q", 1, "FAILED tests/test_a.py::test_x")]) == (
        "pytest:FAILED tests/test_a.py::test_x"
    )
    assert sig_fn([vf("uv run --frozen ruff check .", 1, "src/a.py:1:1: F401 unused")]) == (
        "ruff:F401"
    )
    assert sig_fn(
        [vf("uv run --group dev python -X utf8 -m mypy src", 1, "src/a.py:1: error: x  [assignment]")]
    ) == "mypy:[assignment]"
    assert sig_fn([vf("poetry run ruff check .", 1, "src/a.py:1:1: E501 long")]) == "ruff:E501"
    assert sig_fn([vf("python -c 'print(1) -m pytest'", 1, "boom")]) == "python"

    # ruff: rule codes without line/col/ANSI, supports concise and full formats
    ruff_1 = "\x1b[1msrc/a.py\x1b[0m:10:5: \x1b[31mF401\x1b[0m [*] `os` unused"
    ruff_2 = "src/a.py:99:1: F401 [*] `os` unused"
    assert sig_fn([vf("ruff check src", 1, ruff_1)]) == "ruff:F401"
    assert sig_fn([vf("ruff check .", 1, ruff_2)]) == "ruff:F401"
    assert sig_fn([vf("ruff check .", 1, "E501 line too long\n --> src/a.py:1:1")]) == "ruff:E501"
    assert sig_fn([vf("ruff check .", 1, "src/a.py:3:1: invalid-syntax: bad")]) == (
        "ruff:invalid-syntax"
    )
    assert sig_fn([vf("ruff check .", 1, "boom")]) == "ruff"

    # mypy: [code] from error/warning lines only
    mypy_out = (
        "src/a.py:10:5: error: Bad arg  [arg-type]\n"
        "src/a.py:12: error: Incompatible assignment  [assignment]\n"
        "src/a.py:12: note: Hint  [ignored-note]\n"
    )
    assert sig_fn([vf("python3 -m mypy src", 1, mypy_out)]) == "mypy:[arg-type],[assignment]"
    assert sig_fn([vf("mypy src", 1, "error: untyped failure")]) == "mypy"

    # deptry: DEP00x codes
    assert sig_fn([vf("deptry .", 1, "a.py:1:1: DEP002 unused\nDEP001 missing")]) == (
        "deptry:DEP001,DEP002"
    )
    assert sig_fn([vf("deptry .", 1, "unexpected error")]) == "deptry"

    # fallback tool names and custom basename
    assert sig_fn([vf("lint-imports", 1, "broken contract")]) == "lint-imports"
    assert sig_fn([vf("complexipy src", 1, "complexity 25")]) == "complexipy"
    assert sig_fn([vf("pyscn check .", 1, "clone found")]) == "pyscn"
    assert sig_fn([vf("ast.parse", 1, "SyntaxError: line 4")]) == "ast.parse"
    assert sig_fn([vf("/usr/local/bin/my-check.exe --flag", 1, "oops")]) == "my-check"

    # multiple failures sorted canonically
    combined = sig_fn(
        [
            vf("ruff check .", 1, "src/a.py:1:1: F401 unused"),
            vf("pytest -q", 1, "FAILED tests/test_a.py::test_x"),
        ]
    )
    assert combined == "pytest:FAILED tests/test_a.py::test_x | ruff:F401"


def test_verify_signature_counter_prevents_waterfall_false_stop_and_catches_ping_pong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_clipboard(monkeypatch)
    outputs: dict[str, str] = {
        "pytest -q": "FAILED tests/test_a.py::test_x",
        "ruff check .": "src/a.py:1:1: F401 unused",
        "mypy src": "src/a.py:1: error: Bad type  [assignment]",
        "complexipy src": "src/a.py:1 complexity 20",
    }

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        cmd_str = cmd[-1]
        return subprocess.CompletedProcess(cmd, returncode=1, stdout=outputs[cmd_str])

    monkeypatch.setattr(subprocess, "run", fake_run)

    # 1. Waterfall pytest -> ruff -> mypy -> complexipy: no false stop signal
    counts: dict[str, int] = {}
    for cmd_str in ("pytest -q", "ruff check .", "mypy src", "complexipy src"):
        sig_out: list[str] = []
        snapshot = dict(counts)
        rc, is_full, fb = watcher_mod.run_verify_headless(
            tmp_path,
            cmd_str,
            prev_fail_counts=counts,
            out_fail_sig=sig_out,
        )
        assert rc == 1
        assert is_full is False
        assert counts == snapshot  # prev_fail_counts is not mutated
        assert len(sig_out) == 1
        assert "СТОП-СИГНАЛ" not in fb
        counts[sig_out[0]] = counts.get(sig_out[0], 0) + 1

    assert counts == {
        "pytest:FAILED tests/test_a.py::test_x": 1,
        "ruff:F401": 1,
        "mypy:[assignment]": 1,
        "complexipy": 1,
    }

    # 2. Incremental progress in ruff (F401 -> E501): no false stop signal
    ruff_counts: dict[str, int] = {}
    sig_f401: list[str] = []
    outputs["ruff check ."] = "src/a.py:1:1: F401 unused"
    _rc, _full, fb_f401 = watcher_mod.run_verify_headless(
        tmp_path,
        "ruff check .",
        prev_fail_counts=ruff_counts,
        out_fail_sig=sig_f401,
    )
    assert sig_f401 == ["ruff:F401"]
    assert "СТОП-СИГНАЛ" not in fb_f401
    ruff_counts[sig_f401[0]] = 1

    sig_e501: list[str] = []
    outputs["ruff check ."] = "src/a.py:10:1: E501 line too long"
    _rc, _full, fb_e501 = watcher_mod.run_verify_headless(
        tmp_path,
        "ruff check .",
        prev_fail_counts=ruff_counts,
        out_fail_sig=sig_e501,
    )
    assert sig_e501 == ["ruff:E501"]
    assert "СТОП-СИГНАЛ" not in fb_e501
    ruff_counts[sig_e501[0]] = 1

    # 3. Repeat A -> A triggers stop signal
    repeat_counts: dict[str, int] = {}
    outputs["ruff check ."] = "src/a.py:1:1: F401 unused"
    sig_r1: list[str] = []
    _rc, _full, fb_r1 = watcher_mod.run_verify_headless(
        tmp_path,
        "ruff check .",
        prev_fail_counts=repeat_counts,
        out_fail_sig=sig_r1,
    )
    assert "СТОП-СИГНАЛ" not in fb_r1
    repeat_counts[sig_r1[0]] = 1

    outputs["ruff check ."] = "src/a.py:42:5: F401 unused"
    sig_r2: list[str] = []
    _rc, _full, fb_r2 = watcher_mod.run_verify_headless(
        tmp_path,
        "ruff check .",
        prev_fail_counts=repeat_counts,
        out_fail_sig=sig_r2,
    )
    assert sig_r2 == ["ruff:F401"]
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb_r2

    # 4. Ping-pong A -> B -> A triggers stop signal on the second A
    sig_pp: list[str] = []
    outputs["ruff check ."] = "src/a.py:1:1: F401 unused"
    _rc, _full, fb_pp = watcher_mod.run_verify_headless(
        tmp_path,
        "ruff check .",
        prev_fail_counts=ruff_counts,
        out_fail_sig=sig_pp,
    )
    assert sig_pp == ["ruff:F401"]
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb_pp


def test_run_verify_headless_syntax_error_populates_out_fail_sig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_clipboard(monkeypatch)
    pytest_bin, _ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.write_text("def broken(:\n", encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_syn", ["src/mod.py"])

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="-q")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    sig_out: list[str] = []
    rc, is_full, fb = watcher_mod.run_verify_headless(
        tmp_path,
        None,
        undo_snapshot=snap,
        prev_fail_counts={"ast.parse": 1},
        out_fail_sig=sig_out,
    )
    assert rc == 1
    assert is_full is False
    assert sig_out == ["ast.parse"]
    assert "🛑 СТОП-СИГНАЛ (попытка 2 подряд без успеха)" in fb
