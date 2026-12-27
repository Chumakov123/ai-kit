from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
    prompt = (
        "You are a senior Android developer.\n\nOutput rules:\n"
        f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}"
    )
    assert not is_patch_payload(prompt)


def test_watch_ignores_packer_and_repomix_payloads():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    assert not is_patch_payload(f"# Files\n\n## File: tests/test_apply.py\n{s_mark}\nx\n=======\ny\n{e_mark}")
    assert not is_patch_payload(f"This file is a merged representation\n{s_mark}\nx\n=======\ny\n{e_mark}")


def test_patch_modifying_prompt_marker_constant_is_not_ignored():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    marker = "Output " + "rules:"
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
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)

    def boom(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", boom)
    assert watcher_mod.run_verify(tmp_path, "bad-cmd") == 1
    assert len(captured) == 1
    assert "missing binary" in captured[0]
    log_file = tmp_path / ".ai" / "last-test.log"
    assert log_file.is_file()
    assert "missing binary" in log_file.read_text(encoding="utf-8")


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
        "Write a concise commit message following Conventional Commits based on these changes "
        "(subject line only, plus 2-3 bullet points in the body if needed).\n\n"
        "### Diff metadata\n- **Branch:** main\n\n### Diff\n```diff\n"
        "+FILE: sample.py\n+<<<<<<< SEARCH\n+x = 1\n+=======\n+x = 2\n+>>>>>>> REPLACE\n```"
    )
    commit_marker_only = (
        "Write a concise commit message following Conventional Commits based on these changes.\n\n"
        "FILE: sample.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"
    )
    legacy_commit = (
        "Напиши краткий commit message по стандарту Conventional Commits:\n\n"
        "FILE: sample.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"
    )
    fenced_diff_out = (
        "### Diff\n````diff\n+```python\n"
        "+FILE: sample.py\n+<<<<<<< SEARCH\n+x = 1\n+=======\n+x = 2\n+>>>>>>> REPLACE\n+```\n````"
    )
    assert not is_patch_payload(commit_out)
    assert not is_patch_payload(commit_marker_only)
    assert is_patch_payload(legacy_commit)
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


def test_run_verify_runs_all_commands_aggregates_only_failures_and_caps_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)
    log_writes: list[str] = []
    orig_write_log = watcher_mod.write_last_test_log

    def spy_write_log(root: Path | None, text: str) -> str | None:
        log_writes.append(text)
        return orig_write_log(root, text)

    monkeypatch.setattr(watcher_mod, "write_last_test_log", spy_write_log)

    ran: list[list[str]] = []
    pytest_err = "\n".join(f"pytest-fail-{i}" for i in range(70))
    ruff_err = "\n".join(f"src/a.py:{i}:1: F821 undef_{i}" for i in range(70))

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            return subprocess.CompletedProcess(cmd, returncode=2, stdout=pytest_err)
        if cmd == [str(ruff_bin), "check", "."]:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout=ruff_err)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = watcher_mod.run_verify(tmp_path, None, allow_autofix=False)
    assert rc == 2
    assert ran == [[str(pytest_bin), "-q", "--tb=short"], [str(ruff_bin), "check", "."]]
    assert len(log_writes) == 1
    assert len(captured) == 1
    feedback = captured[0]
    assert "pytest -q --tb=short, ruff check ." in feedback
    assert "pytest-fail-69" in feedback
    assert "undef_69" in feedback
    assert ".ai/last-test.log" in feedback

    fence_start = feedback.index("text\n") + len("text\n")
    fence_end = feedback.rindex("\n")
    fenced_body = feedback[fence_start:fence_end].rsplit("\n", 1)[0]
    assert len(fenced_body.splitlines()) <= watcher_mod._MAX_VERIFY_ERROR_LINES

    log_text = (tmp_path / ".ai" / "last-test.log").read_text(encoding="utf-8")
    assert "pytest-fail-0" in log_text
    assert "undef_0" in log_text

    captured.clear()
    log_writes.clear()

    def fake_run_one_pass(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="10 passed in 0.1s")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="src/a.py:1:1: F401 unused")

    monkeypatch.setattr(subprocess, "run", fake_run_one_pass)
    assert watcher_mod.run_verify(tmp_path, None, allow_autofix=False) == 1
    assert len(log_writes) == 1
    assert "10 passed" not in log_writes[0]
    assert "10 passed" not in captured[0]
    assert "F401 unused" in captured[0]


def test_run_verify_timeout_partial_stdout_empty_output_and_syntax_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)

    def timeout_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(
            cmd, 180, output=b"partial line 1\r\n\x1b[31mpartial line 2\x1b[0m\r\n"
        )

    monkeypatch.setattr(subprocess, "run", timeout_run)
    assert watcher_mod.run_verify(tmp_path, "slow-cmd") == 1
    assert len(captured) == 1
    assert "partial line 1" in captured[0]
    assert "partial line 2" in captured[0]
    assert "\x1b[" not in captured[0]
    assert "timed out" in captured[0]
    log_file = tmp_path / ".ai" / "last-test.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "partial line 1" in log_text
    assert "\x1b[" not in log_text

    captured.clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=3, stdout=""),
    )
    assert watcher_mod.run_verify(tmp_path, "silent-fail") == 3
    assert len(captured) == 1
    assert "без вывода" in captured[0]
    assert "без вывода" in log_file.read_text(encoding="utf-8")

    captured.clear()
    broken = tmp_path / "broken.py"
    broken.write_text("def bad(:\n    pass\n", encoding="utf-8")
    assert not watcher_mod._check_syntax_before_pytest(tmp_path, ["broken.py"], None)
    assert len(captured) == 1
    assert "broken.py:1:" in log_file.read_text(encoding="utf-8")


def test_watch_dry_run_vs_no_verify_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    notes: list[tuple[str, str]] = []
    verify_calls: list[Path] = []
    monkeypatch.setattr(watcher_mod, "notify_user", lambda title, msg: notes.append((title, msg)))
    monkeypatch.setattr(
        watcher_mod,
        "_invoke_verify",
        lambda root, *_a, **_k: verify_calls.append(root) or 0,
    )
    patch = _write_block("demo.txt", "hello", directive="WRITE")

    dry_args = apply_mod.build_parser().parse_args(["--watch", "--dry-run"])
    dry_ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=dry_args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_patch(dry_ctx, patch)
    assert verify_calls == []
    assert not (tmp_path / "demo.txt").exists()
    assert len(notes) == 1
    assert "Dry-run" in notes[0][1]
    assert "Фиксы применены" not in notes[0][1]

    notes.clear()
    no_verify_args = apply_mod.build_parser().parse_args(["--watch"])
    no_verify_ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=no_verify_args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_patch(no_verify_ctx, patch)
    assert verify_calls == []
    assert (tmp_path / "demo.txt").read_text(encoding="utf-8") == "hello\n"
    assert len(notes) == 1
    assert "Фиксы применены" in notes[0][1]


def test_handle_watch_verify_notifies_before_step_done_with_and_without_auto_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    events: list[str] = []
    verify_rc = {"code": 0}
    diff_rc = {"code": 0}

    def fake_invoke(*_a: object, **_k: object) -> int:
        events.append("verify")
        return verify_rc["code"]

    def fake_diff(_root: Path, mode: str) -> int:
        events.append(f"diff:{mode}")
        return diff_rc["code"]

    def fake_notify(title: str, msg: str) -> None:
        events.append(f"notify:{title}:{msg}")

    def fake_step_done(
        _root: Path, _clip: str, *, done: bool = False, no_done: bool = False, watch: bool = False
    ) -> None:
        events.append(f"step_done:watch={watch}:done={done}:no_done={no_done}")

    monkeypatch.setattr(watcher_mod, "_invoke_verify", fake_invoke)
    monkeypatch.setattr(watcher_mod, "notify_user", fake_notify)
    monkeypatch.setattr(watcher_mod, "_maybe_handle_step_done", fake_step_done)
    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: "clip")

    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])

    # 1. auto_diff succeeds -> notify before step_done
    ctx_diff_ok = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="review",
        auto_diff_runner=fake_diff,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx_diff_ok, "patch", None)
    assert events == [
        "verify",
        "diff:review",
        f"notify:ai-apply ✅:Проверено и diff (review) в буфере ({tmp_path.name})",
        "step_done:watch=True:done=False:no_done=False",
    ]

    # 2. auto_diff fails -> warning notify before step_done
    events.clear()
    diff_rc["code"] = 2
    watcher_mod._handle_watch_verify(ctx_diff_ok, "patch", None)
    assert events == [
        "verify",
        "diff:review",
        "notify:ai-apply ⚠️:Проверено, но ai-diff завершился (2)",
        "step_done:watch=True:done=False:no_done=False",
    ]

    # 3. no auto_diff -> notify before step_done
    events.clear()
    ctx_plain = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx_plain, "patch", None)
    assert events == [
        "verify",
        f"notify:ai-apply ✅:Фиксы применены и проверены ({tmp_path.name})",
        "step_done:watch=True:done=False:no_done=False",
    ]

    # 4. verify fails -> neither auto_diff nor step_done runs
    events.clear()
    verify_rc["code"] = 1
    watcher_mod._handle_watch_verify(ctx_diff_ok, "patch", None)
    assert events == [
        "verify",
        "notify:ai-apply ⚠️:Патч применён, но проверка упала — лог в буфере",
    ]


def test_patch_touches_task_file_includes_map_file_and_skips_step_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    map_patch = _write_block(".ai/current-map.md", "# Map", directive="WRITE")
    map_patch_mixed = _write_block(".AI/Current-Map.MD", "# Map", directive="WRITE")
    task_patch = _write_block(".ai/current-task.md", "# Task", directive="WRITE")
    other_patch = _write_block("src/app.py", "x = 1", directive="WRITE")

    assert watcher_mod._patch_touches_task_file(map_patch, tmp_path)
    assert watcher_mod._patch_touches_task_file(task_patch, tmp_path)
    assert not watcher_mod._patch_touches_task_file(other_patch, tmp_path)

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="posix"))
    assert not watcher_mod._patch_touches_task_file(map_patch_mixed, tmp_path)

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="nt"))
    assert watcher_mod._patch_touches_task_file(map_patch_mixed, tmp_path)

    calls: list[str] = []
    monkeypatch.setattr(
        watcher_mod, "load_task_plan", lambda _root: calls.append("load") or None
    )
    monkeypatch.setattr(
        watcher_mod, "_confirm_step_done", lambda *_a, **_k: calls.append("confirm") or False
    )
    monkeypatch.setattr(
        watcher_mod, "mark_plan_step_done", lambda *_a, **_k: calls.append("mark") or None
    )

    watcher_mod._maybe_handle_step_done(tmp_path, map_patch, watch=True)
    watcher_mod._maybe_handle_step_done(tmp_path, map_patch_mixed, watch=True)
    assert calls == []
