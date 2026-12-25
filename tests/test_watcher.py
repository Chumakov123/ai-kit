from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.core import watcher as watcher_mod
from ai_kit.core.config import AiKitConfig
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    is_patch_payload,
)
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.verify_output import compact_verify_error


def _write_block(path: str, content: str, *, directive: str = "WRITE") -> str:
    return f"{directive}: {path}\n{CONTENT_START_MARKER}\n{content}\n{CONTENT_END_MARKER}\n"


def _make_py_project(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")
    return pytest_bin, ruff_bin


def test_watch_ignores_outgoing_prompt():
    prompt = "Ты Senior Android.\n\nПравила вывода:\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE"
    assert not is_patch_payload(prompt)


def test_watch_ignores_packer_and_repomix_payloads():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    assert not is_patch_payload(f"# Files\n\n## File: tests/test_apply.py\n{s_mark}\nx\n=======\ny\n{e_mark}")
    assert not is_patch_payload(f"This file is a merged representation\n{s_mark}\nx\n=======\ny\n{e_mark}")


def test_patch_modifying_prompt_marker_constant_is_not_ignored():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    marker = "Правила " + "вывода:"
    patch = f'FILE: contracts.py\n{s_mark}\nPROMPT = "{marker}"\n=======\nPROMPT = "{marker}"\n{e_mark}'
    assert is_patch_payload(patch)


def test_is_patch_payload_tolerates_trailing_whitespace_on_markers():
    payload = (
        f"FILE: app.py\n{SEARCH_START_MARKER}   \t\r\na\r\n"
        f"{BLOCK_SEP_MARKER}  \r\nb\r\n{SEARCH_END_MARKER}\t "
    )
    assert is_patch_payload(payload)


def test_run_verify_no_commands_returns_0(tmp_path: Path):
    assert watcher_mod.run_verify(tmp_path, None) == 0


def test_run_verify_failure_copies_last_45_lines_to_clipboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)
    long_output = "\n".join(f"line-{i}" for i in range(60))
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode=2, stdout=long_output)
    )
    assert watcher_mod.run_verify(tmp_path, "custom-check") == 2
    assert len(captured) == 1
    assert "line-59" in captured[0]
    assert "line-15" in captured[0]
    assert "line-14" not in captured[0]


def test_run_verify_subprocess_error_returns_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", boom)
    assert watcher_mod.run_verify(tmp_path, "bad-cmd") == 1


def test_run_verify_pyproject_runs_detected_pytest_and_ruff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert watcher_mod.run_verify(tmp_path, None) == 0
    assert ran == [
        [str(ruff_bin), "check", "--fix", "."],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]


def test_run_verify_pyproject_runs_final_checks_after_ruff_fix_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(ruff_bin), "check", "--fix", "."]:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="unfixable")
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="1 passed")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="F821 undefined")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert watcher_mod.run_verify(tmp_path, None) == 1
    assert ran == [
        [str(ruff_bin), "check", "--fix", "."],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]
    assert len(captured) == 1
    assert "F821 undefined" in captured[0]


def test_run_verify_scoped_ruff_autofix_syncs_undo_manifest_and_undo_skips_autofix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    mod_file = tmp_path / "mod.py"
    mod_file.write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "other.py").write_text("other = 1\n", encoding="utf-8")
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[:3] == [str(ruff_bin), "check", "--fix"]:
            mod_file.write_text("value = 2  # autofixed\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    patch = "FILE: mod.py\n<<<<<<< SEARCH\nvalue = 1\n=======\nimport os\nvalue = 2\n>>>>>>> REPLACE\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert apply_mod.main(["--verify"]) == 0
    assert ran == [
        [str(ruff_bin), "check", "--fix", "mod.py"],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]
    ran.clear()
    assert apply_mod.main(["--undo", "--verify"]) == 0
    assert mod_file.read_text(encoding="utf-8") == "value = 1\n"
    assert ran == [[str(pytest_bin), "-q", "--tb=short"], [str(ruff_bin), "check", "."]]


def test_compact_verify_error_parses_failures_errors_summary_and_fallback():
    long_tb_lines = [f"    frame_{i}()" for i in range(25)]
    pytest_out = "\n".join(
        [
            "FE.                                                                      [100%]",
            "=================================== ERRORS ====================================",
            "____________________ ERROR collecting tests/test_broken.py ____________________",
            "tests/test_broken.py:1: in <module>",
            "    import missing_mod",
            "E   ModuleNotFoundError: No module named 'missing_mod'",
            "================================== FAILURES ===================================",
            "_________________________________ test_first __________________________________",
            "tests/test_ok.py:10: in test_first",
            *long_tb_lines,
            "E   AssertionError: boom",
            "_________________________________ test_second _________________________________",
            "tests/test_ok.py:50: in test_second",
            "    assert 1 == 2",
            "E   assert 1 == 2",
            "============================== warnings summary ===============================",
            *[f"warning noise {i}" for i in range(30)],
            "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
            "=========================== short test summary info ===========================",
            "FAILED tests/test_ok.py::test_first - AssertionError: boom",
            "FAILED tests/test_ok.py::test_second - assert 1 == 2",
            "ERROR tests/test_broken.py",
            "2 failed, 1 passed, 30 warnings, 1 error in 0.25s",
        ]
    )
    compact = compact_verify_error(pytest_out)
    assert "ERROR collecting tests/test_broken.py" in compact
    assert "test_first" in compact
    assert "frame_0()" in compact
    assert "... (+" in compact
    assert "test_second" in compact
    assert "warning noise" not in compact
    assert "FAILED tests/test_ok.py::test_first" in compact
    assert "2 failed, 1 passed, 30 warnings, 1 error in 0.25s" in compact

    plain_compact = compact_verify_error("\n".join(f"err-{i}" for i in range(60)))
    assert "err-59" in plain_compact
    assert "err-15" in plain_compact
    assert "err-14" not in plain_compact


def test_run_verify_failure_uses_dynamic_fence_and_attaches_norm_sha8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    app_file = tmp_path / "app.py"
    app_file.write_bytes(b"x = 1\r\n")
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == [str(ruff_bin), "check", "--fix"]:
            app_file.write_bytes(b"x = 2  # autofixed\r\n")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="")
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            out = (
                "================================== FAILURES ===================================\n"
                "_________________________________ test_fence __________________________________\n"
                "tests/test_app.py:5: in test_fence\n"
                "    assert '```text' in res\n"
                "E   AssertionError: expected ```text\n"
                "=========================== short test summary info ===========================\n"
                "FAILED tests/test_app.py::test_fence - AssertionError\n"
                "1 failed in 0.05s\n"
            )
            return subprocess.CompletedProcess(cmd, returncode=1, stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    patch = "FILE: app.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert apply_mod.main(["--verify"]) == 1
    feedback = captured[0]
    expected_norm_sha = norm_sha8("x = 2  # autofixed\n")
    assert expected_norm_sha != hashlib.sha256(b"x = 2  # autofixed\r\n").hexdigest()[:8]
    assert f"- `app.py` `[sha:{expected_norm_sha}]`" in feedback
    assert "````text\n" in feedback
    assert "\n````\n" in feedback
    assert "test_fence" in feedback


def test_watch_loop_auto_diff_syncs_last_hash_and_commit_marker_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    commit_out = (
        "Напиши краткий commit message по стандарту Conventional Commits на основе этих изменений:\n\n"
        "### Метаданные diff\n- **Ветка:** main\n\n### Diff\n```diff\n"
        "+FILE: sample.py\n+<<<<<<< SEARCH\n+x = 1\n+=======\n+x = 2\n+>>>>>>> REPLACE\n```"
    )
    fenced_diff_out = (
        "### Diff\n````diff\n+```python\n"
        "+FILE: sample.py\n+<<<<<<< SEARCH\n+x = 1\n+=======\n+x = 2\n+>>>>>>> REPLACE\n+```\n````"
    )
    assert not is_patch_payload(commit_out)
    assert not is_patch_payload(fenced_diff_out)

    patch = _write_block("w.txt", "hello", directive="NEW_FILE")
    clipboard_state = {"text": "initial"}
    reads = 0

    def fake_read() -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            clipboard_state["text"] = patch
        elif reads >= 6:
            raise KeyboardInterrupt
        return clipboard_state["text"]

    diff_runs = 0

    def fake_auto_diff(_root: Path, _mode: str) -> int:
        nonlocal diff_runs
        diff_runs += 1
        clipboard_state["text"] = "unmarked-diff-payload"
        return 0

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda t: clipboard_state.__setitem__("text", t) or True)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)
    args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--diff", "commit"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "commit", auto_diff_runner=fake_auto_diff) == 0
    assert diff_runs == 1
    assert clipboard_state["text"] == "unmarked-diff-payload"


def test_watch_loop_branches_and_handle_request_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    req = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\n"
    req2 = "<<<<<<< REQUEST\nREAD: b.py\n>>>>>>> END\n"
    req3 = "<<<<<<< REQUEST\nREAD: c.py\n>>>>>>> END\n"
    mixed = req + _write_block("m.txt", "x", directive="NEW_FILE")
    bad_patch = "FILE: missing.txt\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n"
    dry_patch = _write_block("d.txt", "dry", directive="NEW_FILE")
    events = [req, mixed, req, req2, req3, bad_patch, dry_patch]
    seq = iter(events)
    state = {"clip": req}
    notes: list[str] = []

    def fake_read() -> str:
        nxt = next(seq, None)
        if nxt is None:
            raise KeyboardInterrupt
        state["clip"] = nxt
        return nxt

    req_results = iter([(0, "ctx"), (2, ""), (1, "boom")])
    monkeypatch.setattr(watcher_mod, "execute_request_text", lambda *a, **k: next(req_results))
    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _t: False)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda title, _msg: notes.append(title))
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(watcher_mod, "should_use_stdout", lambda _f: False)

    args = apply_mod.build_parser().parse_args(["--watch", "--dry-run", "--allow-test"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "") == 0
    assert any("ai-apply" in n for n in notes)
    assert "REQUEST отклонён проверкой секретов" in capsys.readouterr().err

    monkeypatch.setattr(watcher_mod, "execute_request_text", lambda *a, **k: (0, "stdout-ctx"))
    monkeypatch.setattr(watcher_mod, "should_use_stdout", lambda _f: True)
    assert watcher_mod._handle_request(
        req, tmp_path, max_req_tokens=1000, allow_test=False, force_clipboard=False
    ) == (0, "stdout-ctx")
    assert "stdout-ctx" in capsys.readouterr().out
