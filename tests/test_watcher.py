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
    PATCH_REJECT_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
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


def test_run_verify_and_invoke_verify_skip_allowlist_unless_full_or_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import json

    _make_py_project(tmp_path)
    (tmp_path / "README.md").write_text("# Docs\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.RST").write_text("Guide\n", encoding="utf-8")
    (tmp_path / ".ai" / "archive").mkdir(parents=True)
    (tmp_path / ".ai" / "current-task.md").write_text("# Task\n", encoding="utf-8")
    (tmp_path / ".ai" / "current-map.md").write_text("# Map\n", encoding="utf-8")
    (tmp_path / ".ai" / "archive" / "old.txt").write_text("old\n", encoding="utf-8")

    snap_allow = tmp_path / ".ai" / "undo" / "snap_allow"
    snap_allow.mkdir(parents=True)
    (snap_allow / "manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {"rel_path": "README.md"},
                    {"rel_path": "docs\\guide.RST"},
                    {"rel_path": ".ai/current-task.md"},
                    {"rel_path": ".ai/current-map.md"},
                    {"rel_path": ".ai/archive/old.txt"},
                ]
            }
        ),
        encoding="utf-8",
    )

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_allow) == 0
    assert ran == []
    assert "пропущен" in capsys.readouterr().out

    assert watcher_mod._invoke_verify(tmp_path, "custom-cmd", undo_snapshot=snap_allow) == 0
    assert ran == []

    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_allow, full_verify=True) == 0
    assert len(ran) == 2

    ran.clear()
    assert watcher_mod._invoke_verify(tmp_path, None, undo_snapshot=snap_allow, full_verify=True) == 0
    assert len(ran) == 2

    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=None) == 0
    assert len(ran) == 3

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "config.toml").write_text("k = 1\n", encoding="utf-8")
    snap_cfg = tmp_path / ".ai" / "undo" / "snap_cfg"
    snap_cfg.mkdir(parents=True)
    (snap_cfg / "manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {"rel_path": "README.md"},
                    {"rel_path": "pkg\\config.toml"},
                ]
            }
        ),
        encoding="utf-8",
    )
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_cfg) == 0
    assert len(ran) == 2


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
        "step_done:watch=True:done=False:no_done=False",
        "diff:review",
        f"notify:ai-apply ✅:Проверено и diff (review) в буфере ({tmp_path.name})",
    ]

    # 2. auto_diff fails -> warning notify after step_done
    events.clear()
    diff_rc["code"] = 2
    watcher_mod._handle_watch_verify(ctx_diff_ok, "patch", None)
    assert events == [
        "verify",
        "step_done:watch=True:done=False:no_done=False",
        "diff:review",
        "notify:ai-apply ⚠️:Проверено, но ai-diff завершился (2)",
    ]

    # 3. no auto_diff -> notify after step_done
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
        "step_done:watch=True:done=False:no_done=False",
        f"notify:ai-apply ✅:Фиксы применены и проверены ({tmp_path.name})",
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


def test_watch_patch_reject_normal_copies_hint_sha_and_prevents_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "app.py"
    target.write_text("def greet():\n    x = 1\n    return x\n", encoding="utf-8")
    expected_sha = norm_sha8(target.read_text(encoding="utf-8"))
    bad_patch = (
        "FILE: app.py\n"
        f"{SEARCH_START_MARKER}\n"
        "def greet():\n"
        "    x = 999\n"
        "    return x\n"
        f"{BLOCK_SEP_MARKER}\n"
        "def greet():\n"
        "    return 2\n"
        f"{SEARCH_END_MARKER}\n"
    )
    clip = {"text": "initial"}
    polls = {"n": 0}
    notes: list[tuple[str, str]] = []

    def fake_read() -> str:
        polls["n"] += 1
        if polls["n"] == 2:
            clip["text"] = bad_patch
        elif polls["n"] >= 6:
            raise KeyboardInterrupt
        return clip["text"]

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(
        watcher_mod, "write_clipboard", lambda t: clip.__setitem__("text", t) or True
    )
    monkeypatch.setattr(watcher_mod, "notify_user", lambda t, m: notes.append((t, m)))
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)

    args = apply_mod.build_parser().parse_args(["--watch"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "") == 0

    fb = clip["text"]
    assert fb.startswith(PATCH_REJECT_MARKER)
    assert f"- `app.py` `[sha:{expected_sha}]`" in fb
    assert "SEARCH-блок не найден в app.py" in fb
    assert "Actual lines on disk" in fb
    assert "copy into SEARCH:" in fb
    assert is_outgoing_prompt(fb)
    assert not is_patch_payload(fb)
    assert not is_request_payload(fb)
    assert len(notes) == 1
    assert "буфере" in notes[0][1]

    # Re-polling the generated reject feedback must not trigger another reject
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="different",
    )
    notes.clear()
    watcher_mod._process_watch_clipboard(ctx, fb, watcher_mod._hash_text(fb))
    assert notes == []


def test_watch_patch_reject_security_suppresses_content_hint_and_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE_SECRET_DATA", encoding="utf-8")
    existing = repo / "secret.py"
    existing.write_text("SECRET_TOKEN = 'super-secret-value'\n", encoding="utf-8")
    normal = repo / "normal.py"
    normal.write_text("def f():\n    val = 1\n    return val\n", encoding="utf-8")
    bad_utf8 = repo / "bin.dat"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")

    link = repo / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not supported in this environment")

    security_payloads = [
        f"FILE: ../outside.txt\n{SEARCH_START_MARKER}\nOUT\n{BLOCK_SEP_MARKER}\nX\n{SEARCH_END_MARKER}\n",
        f"FILE: link.txt\n{SEARCH_START_MARKER}\nOUT\n{BLOCK_SEP_MARKER}\nX\n{SEARCH_END_MARKER}\n",
        _write_block(".ai/undo/snap/f.txt", "x"),
        f"FILE: bin.dat\n{SEARCH_START_MARKER}\na\n{BLOCK_SEP_MARKER}\nb\n{SEARCH_END_MARKER}\n",
        _write_block("secret.py", "new")
        + f"FILE: normal.py\n{SEARCH_START_MARKER}\ndef f():\n    val = 999\n    return val\n"
        + f"{BLOCK_SEP_MARKER}\npass\n{SEARCH_END_MARKER}\n",
    ]
    clip = {"text": ""}
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: clip["text"])
    monkeypatch.setattr(
        watcher_mod, "write_clipboard", lambda t: clip.__setitem__("text", t) or True
    )
    monkeypatch.setattr(watcher_mod, "notify_user", lambda t, m: notes.append((t, m)))

    args = apply_mod.build_parser().parse_args(["--watch"])
    for payload in security_payloads:
        clip["text"] = payload
        ctx = watcher_mod._WatchCtx(
            repo_root=repo,
            args=args,
            verify_cmd=None,
            max_req_tokens=16000,
            auto_diff_mode="",
            auto_diff_runner=None,
            last_hash=watcher_mod._hash_text(payload),
        )
        watcher_mod._process_watch_clipboard(ctx, payload, ctx.last_hash)
        fb = clip["text"]
        assert fb.startswith(PATCH_REJECT_MARKER)
        assert ctx.last_hash == watcher_mod._hash_text(fb)
        assert "OUTSIDE_SECRET_DATA" not in fb
        assert "super-secret-value" not in fb
        assert "Actual lines on disk" not in fb
        assert "copy into SEARCH:" not in fb
        assert "[sha:" not in fb
        assert is_outgoing_prompt(fb)
        assert not is_patch_payload(fb)


def test_watch_mixed_request_and_patch_sends_reject_feedback_and_updates_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mixed = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\n" + _write_block("a.py", "x")
    clip = {"text": mixed}
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: clip["text"])
    monkeypatch.setattr(
        watcher_mod, "write_clipboard", lambda t: clip.__setitem__("text", t) or True
    )
    monkeypatch.setattr(watcher_mod, "notify_user", lambda t, m: notes.append((t, m)))

    args = apply_mod.build_parser().parse_args(["--watch"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash=watcher_mod._hash_text(mixed),
    )
    watcher_mod._process_watch_clipboard(ctx, mixed, ctx.last_hash)
    fb = clip["text"]
    assert fb.startswith(PATCH_REJECT_MARKER)
    assert "REQUEST" in fb
    assert ctx.last_hash == watcher_mod._hash_text(fb)
    assert is_outgoing_prompt(fb)
    assert not is_patch_payload(fb)
    assert not is_request_payload(fb)
    assert len(notes) == 1


def _write_plan(tmp_path: Path, body: str) -> None:
    ai_dir = tmp_path / ".ai"
    ai_dir.mkdir(parents=True, exist_ok=True)
    (ai_dir / "current-task.md").write_text(body, encoding="utf-8")


def _write_snapshot_manifest(
    tmp_path: Path,
    name: str,
    rel_paths: list[str],
    *,
    removed_paths: list[str] | None = None,
) -> Path:
    import json

    snap = tmp_path / ".ai" / "undo" / name
    snap.mkdir(parents=True, exist_ok=True)
    entries = [{"rel_path": rel} for rel in rel_paths]
    if removed_paths:
        entries.extend({"rel_path": rel, "deleted": True} for rel in removed_paths)
    (snap / "manifest.json").write_text(
        json.dumps({"entries": entries}),
        encoding="utf-8",
    )
    return snap


def test_is_shared_or_config_path_and_has_pytest_testmon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for shared_rel in (
        "pyproject.toml",
        "pkg/config.toml",
        "tests/conftest.py",
        "src/pkg/__init__.py",
        "src/ai_kit/core/contracts.py",
        "src/ai_kit/core/config.py",
        "src/shared/utils.py",
        "pkg/common/helpers.py",
        "requirements-dev.txt",
        ".github/workflows/ci.yml",
        "ruff.toml",
    ):
        assert watcher_mod._is_shared_or_config_path(shared_rel), shared_rel

    for normal_rel in (
        "src/ai_kit/core/watcher.py",
        "src/app/feature.py",
        "tests/test_watcher.py",
        "README.md",
        ".ai/current-task.md",
    ):
        assert not watcher_mod._is_shared_or_config_path(normal_rel), normal_rel

    assert not watcher_mod._has_pytest_testmon(tmp_path, None)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, returncode=0, stdout="options:\n  --testmon"
        ),
    )
    assert watcher_mod._has_pytest_testmon(tmp_path, "pytest")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout="options:\n  -q"),
    )
    assert not watcher_mod._has_pytest_testmon(tmp_path, "pytest")

    def boom(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("failed")

    monkeypatch.setattr(subprocess, "run", boom)
    assert not watcher_mod._has_pytest_testmon(tmp_path, "pytest")


def test_two_tier_verify_intermediate_step_uses_paired_or_changed_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "other.py").write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_other.py").write_text("def test_o(): pass\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Doc\n", encoding="utf-8")

    snap_paired = _write_snapshot_manifest(tmp_path, "snap_paired", ["src/mod.py", "README.md"])
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_paired) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "src/mod.py"],
        [str(pytest_bin), "-q", "--tb=short", "tests/test_mod.py"],
        [str(ruff_bin), "check", "src/mod.py"],
    ]

    ran.clear()
    snap_test_only = _write_snapshot_manifest(tmp_path, "snap_test", ["tests/test_mod.py"])
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_test_only) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "tests/test_mod.py"],
        [str(pytest_bin), "-q", "--tb=short", "tests/test_mod.py"],
        [str(ruff_bin), "check", "tests/test_mod.py"],
    ]


def test_two_tier_verify_uses_testmon_and_treats_deselected_exit5_as_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "orphan.py").write_text("x = 1\n", encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_tm", ["src/orphan.py"])

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="  --testmon")
        if cmd == [str(pytest_bin), "-q", "--tb=short", "--testmon"]:
            return subprocess.CompletedProcess(cmd, returncode=5, stdout="5 deselected in 0.01s")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "src/orphan.py"],
        [str(pytest_bin), "-q", "--tb=short", "--testmon"],
        [str(ruff_bin), "check", "src/orphan.py"],
    ]


def test_two_tier_verify_escalates_to_full_on_all_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    for name in ("a", "b", "c", "d"):
        (tmp_path / "src" / f"{name}.py").write_text("v = 1\n", encoding="utf-8")
        (tmp_path / "tests" / f"test_{name}.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "orphan.py").write_text("v = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "conftest.py").write_text("", encoding="utf-8")

    ran: list[list[str]] = []
    testmon_enabled = {"on": True}

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "--help"]:
            out = "--testmon" if testmon_enabled["on"] else "-q"
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    snap_one = _write_snapshot_manifest(tmp_path, "snap_one", ["src/a.py"])
    snap_many = _write_snapshot_manifest(
        tmp_path, "snap_many", ["src/a.py", "src/b.py", "src/c.py", "src/d.py"]
    )
    snap_shared = _write_snapshot_manifest(tmp_path, "snap_shared", ["tests/conftest.py"])
    snap_orphan = _write_snapshot_manifest(tmp_path, "snap_orphan", ["src/orphan.py"])

    def assert_full_ran() -> None:
        assert [str(pytest_bin), "-q", "--tb=short"] in ran
        assert [str(ruff_bin), "check", "."] in ran

    # 1. Missing plan -> full
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_one) == 0
    assert_full_ran()

    # 2. Plan without checklist -> full
    _write_plan(tmp_path, "# Task\nJust text without checkboxes.\n")
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_one) == 0
    assert_full_ran()

    # 3. Final step -> full
    _write_plan(tmp_path, "# Task\n- [x] Шаг 1\n- [ ] Шаг 2\n")
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_one) == 0
    assert_full_ran()

    # Intermediate step for remaining checks
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")

    # 4. --full-verify -> full
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_one, full_verify=True) == 0
    assert_full_ran()

    # 5. undo_snapshot is None -> full
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=None) == 0
    assert_full_ran()

    # 6. > 3 files -> full
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_many) == 0
    assert_full_ran()

    # 7. shared/config file (even with --testmon) -> full
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_shared) == 0
    assert_full_ran()

    # 8. Missing paired test without --testmon -> full
    testmon_enabled["on"] = False
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_orphan) == 0
    assert_full_ran()


def test_watch_loop_and_handle_watch_verify_forward_full_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen_full: list[bool] = []

    def fake_invoke(
        repo_root: Path,
        verify_cmd: str | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
    ) -> int:
        seen_full.append(full_verify)
        return 0

    monkeypatch.setattr(watcher_mod, "_invoke_verify", fake_invoke)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "_maybe_handle_step_done", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)

    patch = _write_block("w.txt", "hello", directive="NEW_FILE")
    reads = {"n": 0}

    def fake_read() -> str:
        reads["n"] += 1
        if reads["n"] == 2:
            return patch
        if reads["n"] >= 4:
            raise KeyboardInterrupt
        return "initial"

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--full-verify"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "", full_verify=True) == 0
    assert seen_full == [True]


def test_handle_watch_verify_step_done_runs_next_step_ctx_or_full_gate_auto_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, _ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Doc\n", encoding="utf-8")

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    clip_state = {"text": "initial"}
    notes: list[tuple[str, str]] = []
    ctx_calls: list[Path] = []
    diff_calls: list[str] = []
    ctx_rc = {"code": 0}

    def fake_next_ctx(root: Path) -> int:
        ctx_calls.append(root)
        clip_state["text"] = f"next-ctx-{len(ctx_calls)}"
        return ctx_rc["code"]

    def fake_diff(_root: Path, mode: str) -> int:
        diff_calls.append(mode)
        clip_state["text"] = f"diff-{len(diff_calls)}"
        return 0

    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: clip_state["text"])
    monkeypatch.setattr(watcher_mod, "notify_user", lambda t, m: notes.append((t, m)))

    snap_code = _write_snapshot_manifest(tmp_path, "snap_code", ["src/mod.py"])
    snap_doc = _write_snapshot_manifest(tmp_path, "snap_doc", ["README.md"])

    # 1. Intermediate step not marked (--no-done) + Tier 1 fast verify -> NO auto_diff
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    args_no_done = apply_mod.build_parser().parse_args(["--watch", "--verify", "--no-done"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args_no_done,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="review",
        auto_diff_runner=fake_diff,
        next_step_ctx_runner=fake_next_ctx,
        last_hash="stale",
    )
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 2"), snap_code)
    assert ctx_calls == []
    assert diff_calls == []

    # 2. Allowlist-skip + --no-done -> NO auto_diff
    notes.clear()
    watcher_mod._handle_watch_verify(ctx, _write_block("README.md", "# Updated"), snap_doc)
    assert ctx_calls == []
    assert diff_calls == []

    # 3. Intermediate step marked (--done) -> runs next_step_ctx_runner, syncs last_hash, skips auto_diff
    notes.clear()
    args_done = apply_mod.build_parser().parse_args(["--watch", "--verify", "--done"])
    ctx_done = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args_done,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="review",
        auto_diff_runner=fake_diff,
        next_step_ctx_runner=fake_next_ctx,
        last_hash="stale",
        full_verify=True,
    )
    watcher_mod._handle_watch_verify(ctx_done, _write_block("src/mod.py", "x = 3"), snap_code)
    assert ctx_calls == [tmp_path]
    assert diff_calls == []
    assert ctx_done.last_hash == watcher_mod._hash_text("next-ctx-1")
    assert notes[-1][0] == "ai-apply ✅"
    assert "контекст следующего шага" in notes[-1][1]

    # 4. Final step marked (--done) -> full verify gate runs auto_diff, skips next_step_ctx_runner
    notes.clear()
    watcher_mod._handle_watch_verify(ctx_done, _write_block("src/mod.py", "x = 4"), snap_code)
    assert ctx_calls == [tmp_path]
    assert diff_calls == ["review"]
    assert ctx_done.last_hash == watcher_mod._hash_text("diff-1")
    assert "diff (review)" in notes[-1][1]

    # 5. Non-zero next_step_ctx_runner -> warning notify and last_hash synced
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    notes.clear()
    ctx_calls.clear()
    ctx_rc["code"] = 2
    watcher_mod._handle_watch_verify(ctx_done, _write_block("src/mod.py", "x = 5"), snap_code)
    assert ctx_calls == [tmp_path]
    assert ctx_done.last_hash == watcher_mod._hash_text("next-ctx-1")
    assert notes[-1] == ("ai-apply ⚠️", "Шаг выполнен, но ai-ctx code завершился (2)")


def test_two_tier_verify_includes_completed_step_tests_and_skips_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    pytest_bin, ruff_bin = _make_py_project(repo)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    for name in ("prev_mod", "curr_mod", "future_mod", "old_orphan"):
        (repo / "src" / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
    for name in ("prev_mod", "curr_mod", "future_mod", "direct"):
        (repo / "tests" / f"test_{name}.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (repo / "README.md").write_text("# Doc\n", encoding="utf-8")

    _write_plan(
        repo,
        "# Task\n"
        "- [x] Шаг 1 (`src/prev_mod.py`, `src/old_orphan.py`, `README.md`)\n"
        "  - Дополнительно: `tests/test_direct.py`, `src/deleted.py`, `../outside.py`\n"
        "- [x] Шаг 2 (`src/prev_mod.py`, `src/curr_mod.py`, `tests/test_curr_mod.py`)\n"
        "- [ ] Шаг 3 (`src/curr_mod.py`)\n"
        "- [ ] Шаг 4 (`src/future_mod.py`)\n",
    )

    snap_curr = _write_snapshot_manifest(repo, "snap_curr", ["src/curr_mod.py"])
    ran: list[list[str]] = []
    testmon_enabled = {"on": False}

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "--help"]:
            out = "  --testmon" if testmon_enabled["on"] else "usage: pytest [-q]"
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert watcher_mod.run_verify(repo, None, undo_snapshot=snap_curr) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "src/curr_mod.py"],
        [
            str(pytest_bin),
            "-q",
            "--tb=short",
            "tests/test_curr_mod.py",
            "tests/test_direct.py",
            "tests/test_prev_mod.py",
        ],
        [str(ruff_bin), "check", "src/curr_mod.py"],
    ]

    ran.clear()
    testmon_enabled["on"] = True
    assert watcher_mod.run_verify(repo, None, undo_snapshot=snap_curr) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "src/curr_mod.py"],
        [str(pytest_bin), "-q", "--tb=short", "--testmon"],
        [str(ruff_bin), "check", "src/curr_mod.py"],
    ]


def test_two_tier_verify_completed_step_explicit_context_uses_only_edit_and_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    pytest_bin, ruff_bin = _make_py_project(repo)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    for name in (
        "a_edit",
        "b_create",
        "c_legacy",
        "read_mod",
        "sig_mod",
        "title_mod",
        "curr",
    ):
        (repo / "src" / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
    for name in (
        "a_edit",
        "b_create",
        "c_legacy",
        "read_mod",
        "sig_mod",
        "title_mod",
        "curr",
        "direct",
    ):
        (repo / "tests" / f"test_{name}.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (repo / "README.md").write_text("# Doc\n", encoding="utf-8")

    link_entry = ""
    try:
        (repo / "src" / "link_mod.py").symlink_to(outside)
        (repo / "tests" / "test_link_mod.py").write_text("def test_l(): pass\n", encoding="utf-8")
        link_entry = ", `src/link_mod.py`"
    except (OSError, NotImplementedError):
        pass

    _write_plan(
        repo,
        "# Task\n"
        "- [x] Шаг 1: Explicit (`src/title_mod.py`)\n"
        "  - Edit: `src/a_edit.py`, `src/missing.py`, `../outside.py`, `README.md`"
        f"{link_entry}\n"
        "  - Create: `src\\b_create.py`, `tests/test_direct.py`\n"
        "  - Read: `src/read_mod.py`, `src/read_mod.py::fn`\n"
        "  - Sig: `src/sig_mod.py`\n"
        "- [x] Шаг 2: Read-only (`src/title_mod.py`)\n"
        "  - Read: `src/read_mod.py`\n"
        "  - Sig: `src/sig_mod.py`\n"
        "- [x] Шаг 3: Legacy (`src/c_legacy.py`)\n"
        "- [ ] Шаг 4: Current\n"
        "  - Edit: `src/curr.py`\n"
        "- [ ] Шаг 5: Next\n",
    )

    assert watcher_mod._collect_completed_step_test_targets(repo) == [
        "tests/test_direct.py",
        "tests/test_a_edit.py",
        "tests/test_b_create.py",
        "tests/test_c_legacy.py",
    ]

    snap_curr = _write_snapshot_manifest(repo, "snap_explicit", ["src/curr.py"])
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert watcher_mod.run_verify(repo, None, undo_snapshot=snap_curr) == 0
    assert ran == [
        [str(pytest_bin), "--help"],
        [str(ruff_bin), "check", "--fix", "src/curr.py"],
        [
            str(pytest_bin),
            "-q",
            "--tb=short",
            "tests/test_curr.py",
            "tests/test_direct.py",
            "tests/test_a_edit.py",
            "tests/test_b_create.py",
            "tests/test_c_legacy.py",
        ],
        [str(ruff_bin), "check", "src/curr.py"],
    ]


def test_watch_verify_failure_counter_stop_signal_and_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, _ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_fail", ["src/mod.py"])

    pytest_rc = {"code": 1}

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if cmd == [str(pytest_bin), "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="-q")
        if cmd[:3] == [str(pytest_bin), "-q", "--tb=short"]:
            out = "FAILED tests/test_mod.py::test_x" if pytest_rc["code"] else "1 passed"
            return subprocess.CompletedProcess(cmd, returncode=pytest_rc["code"], stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    clip_state = {"text": "init"}
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: clip_state["text"])
    monkeypatch.setattr(
        watcher_mod, "write_clipboard", lambda t: clip_state.__setitem__("text", t) or True
    )
    monkeypatch.setattr(watcher_mod, "notify_user", lambda t, m: notes.append((t, m)))

    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--no-done"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="init",
    )

    # 1st failure: no stop signal yet
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 2"), snap)
    assert ctx.verify_fail_step_key == "1:Шаг 1"
    assert ctx.verify_fail_count == 1
    assert "СТОП-СИГНАЛ" not in clip_state["text"]
    assert notes[-1] == ("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")

    # Patch reject before --verify must not increment failure counter
    bad_patch = (
        f"FILE: src/mod.py\n{SEARCH_START_MARKER}\nmissing\n"
        f"{BLOCK_SEP_MARKER}\nnew\n{SEARCH_END_MARKER}\n"
    )
    watcher_mod._handle_watch_patch(ctx, bad_patch)
    assert ctx.verify_fail_count == 1

    # 2nd failure (SyntaxError): different failure signature -> no false stop signal
    mod_file.write_text("def broken(:\n", encoding="utf-8")
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "def broken(:"), snap)
    assert ctx.verify_fail_count == 2
    assert ctx.verify_fail_counts == {
        "pytest:FAILED tests/test_mod.py::test_x": 1,
        "ast.parse": 1,
    }
    assert "СТОП-СИГНАЛ" not in clip_state["text"]
    assert notes[-1] == ("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")

    # 3rd failure (pytest again): ping-pong A -> B -> A triggers stop signal at attempt 2
    mod_file.write_text("x = 3\n", encoding="utf-8")
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 3"), snap)
    assert ctx.verify_fail_count == 3
    assert ctx.verify_fail_counts == {
        "pytest:FAILED tests/test_mod.py::test_x": 2,
        "ast.parse": 1,
    }
    assert "СТОП-СИГНАЛ" in clip_state["text"]
    assert "попытка 2" in clip_state["text"]
    assert "REQUEST" in clip_state["text"]
    assert "попытка 2" in notes[-1][1]
    assert not is_patch_payload(clip_state["text"])
    assert not is_request_payload(clip_state["text"])

    # Switching active step resets failure counter and per-signature counts
    _write_plan(tmp_path, "# Task\n- [x] Шаг 1\n- [ ] Шаг 2\n")
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 4"), snap)
    assert ctx.verify_fail_step_key == "2:Шаг 2"
    assert ctx.verify_fail_count == 1
    assert ctx.verify_fail_counts == {"pytest:FAILED tests/test_mod.py::test_x": 1}
    assert "СТОП-СИГНАЛ" not in clip_state["text"]
    assert notes[-1] == ("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")

    # Passing verify resets counter and per-signature counts back to empty
    pytest_rc["code"] = 0
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 5"), snap)
    assert ctx.verify_fail_count == 0
    assert ctx.verify_fail_counts == {}

    # Failure after pass starts at attempt 1 again
    pytest_rc["code"] = 1
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 6"), snap)
    assert ctx.verify_fail_count == 1
    assert "СТОП-СИГНАЛ" not in clip_state["text"]

    # Without plan uses "<no-plan>" key and still triggers stop signal on 2nd failure
    (tmp_path / ".ai" / "current-task.md").unlink()
    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 7"), snap)
    assert ctx.verify_fail_step_key == "<no-plan>"
    assert ctx.verify_fail_count == 1
    assert "СТОП-СИГНАЛ" not in clip_state["text"]

    watcher_mod._handle_watch_verify(ctx, _write_block("src/mod.py", "x = 8"), snap)
    assert ctx.verify_fail_count == 2
    assert "СТОП-СИГНАЛ" in clip_state["text"]
    assert "попытка 2" in clip_state["text"]


def test_verify_attempt_backward_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[str] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda t: captured.append(t) or True)

    watcher_mod._send_verify_feedback("pytest", 1, "boom", tmp_path, None)
    assert "СТОП-СИГНАЛ" not in captured[-1]

    watcher_mod._send_verify_feedback("pytest", 1, "boom", tmp_path, None, verify_attempt=2)
    assert "СТОП-СИГНАЛ" in captured[-1]
    assert "попытка 2" in captured[-1]

    def legacy_invoker(
        repo_root: Path,
        verify_cmd: str | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
    ) -> int:
        return 0

    assert watcher_mod._invoke_verify_with_gate(
        tmp_path,
        None,
        verify_attempt=2,
        invoker=legacy_invoker,
    ) == (0, True)


def test_split_chained_verify_cmd_simple_and_quoted():
    assert watcher_mod._split_chained_verify_cmd("") == []
    assert watcher_mod._split_chained_verify_cmd("   ") == []
    assert watcher_mod._split_chained_verify_cmd("pytest -q") == ["pytest -q"]
    assert watcher_mod._split_chained_verify_cmd("pytest -q && ruff check . && mypy src") == [
        "pytest -q",
        "ruff check .",
        "mypy src",
    ]
    assert watcher_mod._split_chained_verify_cmd(
        'pytest -k "a|b;c&&d" && python -c \'x|y;z&&w\' && ruff check .'
    ) == ['pytest -k "a|b;c&&d"', "python -c 'x|y;z&&w'", "ruff check ."]
    assert watcher_mod._split_chained_verify_cmd(
        r".venv\Scripts\pytest.exe -q && .venv\Scripts\ruff.exe check ."
    ) == [r".venv\Scripts\pytest.exe -q", r".venv\Scripts\ruff.exe check ."]
    assert watcher_mod._split_chained_verify_cmd(r"echo a\\ && echo b") == [
        r"echo a\\",
        "echo b",
    ]
    assert watcher_mod._split_chained_verify_cmd("settings-check && ruff check .") == [
        "settings-check",
        "ruff check .",
    ]
    assert watcher_mod._split_chained_verify_cmd('python -c "print(1)" && ruff check .') == [
        'python -c "print(1)"',
        "ruff check .",
    ]


@pytest.mark.parametrize(
    "cmd",
    [
        "pytest -q | tee out && ruff check .",
        "pytest -q || true && ruff check .",
        "pytest -q; ruff check .",
        "pytest -q\nruff check .",
        "pytest -q\r\nruff check .",
        "(pytest -q && ruff check .)",
        "pytest -q && (ruff check .)",
        "pytest -q & ruff check .",
        "pytest -q &&& ruff check .",
        "echo `pwd` && ruff check .",
        'echo "$(pwd)" && ruff check .',
        'echo "`pwd`" && ruff check .',
        'pytest -k "unclosed && ruff check .',
        "pytest -q &&",
        "&& pytest -q",
        "pytest -q && && ruff check .",
        r"pytest -q \&& ruff check .",
        "cd pkg && pytest -q",
        "CD pkg && pytest -q",
        "pytest -q && cd pkg && ruff check .",
        "export FOO=1 && pytest -q",
        "source .venv/bin/activate && pytest -q",
        ". .venv/bin/activate && pytest -q",
        r"call .venv\Scripts\activate.bat && pytest -q",
        "pushd pkg && pytest -q",
        "set -e && pytest -q",
        'eval "pytest -q" && ruff check .',
    ],
)
def test_split_chained_verify_cmd_preserves_complex_shell_expressions(cmd: str):
    assert watcher_mod._split_chained_verify_cmd(cmd) == [cmd.strip()]


def test_build_verify_commands_wraps_each_cmd_and_ignores_extra_linters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    bin_dir = pytest_bin.parent
    for tool in ("mypy", "lint-imports", "deptry", "complexipy", "pyscn"):
        (bin_dir / (f"{tool}.exe" if os.name == "nt" else tool)).write_text("", encoding="utf-8")

    auto_cmds, will_pytest, detected_ruff = watcher_mod._build_verify_commands(tmp_path, None)
    assert auto_cmds == [
        ("pytest -q --tb=short", [str(pytest_bin), "-q", "--tb=short"]),
        ("ruff check .", [str(ruff_bin), "check", "."]),
    ]
    assert will_pytest is True
    assert detected_ruff == str(ruff_bin)

    for empty_val in ([], ["", "   "], "   "):
        fallback_cmds, _, _ = watcher_mod._build_verify_commands(tmp_path, empty_val)
        assert fallback_cmds == auto_cmds

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="nt"))
    cmds_nt, _, _ = watcher_mod._build_verify_commands(
        tmp_path, ["pytest -q", "", "  ", "mypy src"]
    )
    assert cmds_nt == [
        ("pytest -q", ["cmd", "/c", "pytest -q"]),
        ("mypy src", ["cmd", "/c", "mypy src"]),
    ]

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(watcher_mod.shutil, "which", lambda _name: None)
    cmds_sh, _, _ = watcher_mod._build_verify_commands(tmp_path, "pytest -q && ruff check .")
    assert cmds_sh == [
        ("pytest -q", ["sh", "-c", "pytest -q"]),
        ("ruff check .", ["sh", "-c", "ruff check ."]),
    ]


def test_run_verify_sequence_chained_missing_cli_and_complex_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[str] = []
    recorded: list[dict[str, object]] = []
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured.append(text) or True)
    monkeypatch.setattr(
        watcher_mod, "record_verify_event", lambda _root, **kw: recorded.append(kw)
    )
    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(watcher_mod.shutil, "which", lambda _name: "/bin/bash")

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        cmd_str = cmd[-1]
        if cmd_str == "pytest -q":
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="FAILED test_a.py::test_x")
        if cmd_str == "missing-cli":
            raise FileNotFoundError("No such file or directory: 'missing-cli'")
        if cmd_str == "ruff check .":
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="a.py:1:1: F401 unused")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Sequence of independent commands runs all and aggregates all failures
    rc = watcher_mod.run_verify(tmp_path, ["pytest -q", "missing-cli", "ruff check ."])
    assert rc == 1
    assert ran == [
        ["bash", "-c", "pytest -q"],
        ["bash", "-c", "missing-cli"],
        ["bash", "-c", "ruff check ."],
    ]
    assert len(captured) == 1
    assert "FAILED test_a.py::test_x" in captured[0]
    assert "missing-cli" in captured[0]
    assert "F401 unused" in captured[0]
    assert isinstance(recorded[-1]["tool"], str)
    assert "pytest -q, missing-cli, ruff check ." == recorded[-1]["tool"]

    # Chained string splits safely into independent shell calls
    ran.clear()
    captured.clear()
    rc2, is_full, feedback = watcher_mod.run_verify_headless(
        tmp_path, "pytest -q && ruff check . && ok-cmd"
    )
    assert rc2 == 1
    assert is_full is False
    assert ran == [
        ["bash", "-c", "pytest -q"],
        ["bash", "-c", "ruff check ."],
        ["bash", "-c", "ok-cmd"],
    ]
    assert "FAILED test_a.py::test_x" in feedback
    assert "F401 unused" in feedback

    # All commands pass -> record_verify_event receives string tool label
    ran.clear()
    recorded.clear()
    assert watcher_mod.run_verify(tmp_path, ["ok-1", "ok-2"]) == 0
    assert recorded[-1]["tool"] == "ok-1, ok-2"

    # Complex chained command stays a single shell invocation
    ran.clear()
    assert watcher_mod.run_verify(tmp_path, "cd pkg && pytest -q && ruff check .") == 0
    assert ran == [["bash", "-c", "cd pkg && pytest -q && ruff check ."]]


def test_infer_full_verify_gate_and_watch_loop_accept_sequence_verify_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _make_py_project(tmp_path)
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    snap = _write_snapshot_manifest(tmp_path, "snap_seq", ["src/mod.py"])

    monkeypatch.setattr(watcher_mod, "_has_pytest_testmon", lambda *_a: False)
    assert not watcher_mod._infer_full_verify_gate(
        tmp_path, [], undo_snapshot=snap, full_verify=False
    )
    assert watcher_mod._infer_full_verify_gate(
        tmp_path, ["pytest -q"], undo_snapshot=snap, full_verify=False
    )

    reads = {"n": 0}

    def fake_read() -> str:
        reads["n"] += 1
        if reads["n"] >= 2:
            raise KeyboardInterrupt
        return "initial"

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    assert watcher_mod._watch_loop(tmp_path, args, ["pytest -q", "ruff check ."], 16000) == 0


def test_custom_verify_two_tier_narrows_pytest_and_ruff_with_paired_and_completed_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "prev.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "mod.py").write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_prev.py").write_text("def test_p(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    _write_plan(
        tmp_path,
        "# Task\n"
        "- [x] Шаг 1 (`src/prev.py`)\n"
        "- [ ] Шаг 2 (`src/mod.py`)\n"
        "- [ ] Шаг 3 (`src/mod.py`)\n",
    )
    snap = _write_snapshot_manifest(tmp_path, "snap_c1", ["src/mod.py"])

    ran: list[list[str]] = []
    recorded: list[dict[str, object]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == ["pytest", "--help"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        watcher_mod, "record_verify_event", lambda _root, **kw: recorded.append(kw)
    )

    cmds = ["pytest -q --tb=short", "ruff check .", "mypy src"]
    rc, is_full_gate, feedback = watcher_mod.run_verify_headless(
        tmp_path, cmds, undo_snapshot=snap, verify_two_tier=True
    )
    assert (rc, is_full_gate, feedback) == (0, False, "")
    assert ran == [
        ["pytest", "--help"],
        ["ruff", "check", "--fix", "src/mod.py"],
        ["pytest", "-q", "--tb=short", "tests/test_mod.py", "tests/test_prev.py"],
        ["ruff", "check", "src/mod.py"],
        ["mypy", "--follow-imports=silent", "src/mod.py"],
    ]
    assert recorded[-1]["extra"] == {"tier": "tier1", "escalated": False}
    assert not watcher_mod._infer_full_verify_gate(
        tmp_path, cmds, undo_snapshot=snap, full_verify=False, verify_two_tier=True
    )

    # Chained string verify_cmd also narrows identically
    ran.clear()
    rc2 = watcher_mod.run_verify(
        tmp_path,
        "pytest -q --tb=short && ruff check . && mypy src",
        undo_snapshot=snap,
        verify_two_tier=True,
    )
    assert rc2 == 0
    assert watcher_mod._LAST_VERIFY_FULL_GATE is False
    assert ["mypy", "src"] not in ran
    assert ["mypy", "--follow-imports=silent", "src/mod.py"] in ran
    assert [
        "pytest",
        "-q",
        "--tb=short",
        "tests/test_mod.py",
        "tests/test_prev.py",
    ] in ran
    assert ["ruff", "check", "src/mod.py"] in ran


def test_custom_verify_two_tier_preserves_runner_testmon_and_ruff_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    snap = _write_snapshot_manifest(tmp_path, "snap_runner", ["src/mod.py"])

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[-1] == "--help":
            out = "  --testmon" if cmd[0] == "uv" else "usage: pytest [-q]"
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=out)
        if "--testmon" in cmd:
            return subprocess.CompletedProcess(cmd, returncode=5, stdout="3 deselected in 0.01s")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # uv run pytest with --testmon and no ruff -> no autofix, exit 5 deselected = OK
    cmds_uv = ["uv run --group dev pytest -q", "mypy src"]
    rc, is_full, _fb = watcher_mod.run_verify_headless(
        tmp_path, cmds_uv, undo_snapshot=snap, verify_two_tier=True
    )
    assert (rc, is_full) == (0, False)
    assert ran == [
        ["uv", "run", "--group", "dev", "pytest", "--help"],
        ["uv", "run", "--group", "dev", "pytest", "-q", "--testmon"],
        ["mypy", "--follow-imports=silent", "src/mod.py"],
    ]
    assert not watcher_mod._infer_full_verify_gate(
        tmp_path, cmds_uv, undo_snapshot=snap, full_verify=False, verify_two_tier=True
    )

    # uv run pytest + uv run ruff -> autofix preserves runner prefix
    ran.clear()
    cmds_uv_ruff = ["uv run pytest -q", "uv run ruff check .", "mypy src"]
    assert (
        watcher_mod.run_verify(tmp_path, cmds_uv_ruff, undo_snapshot=snap, verify_two_tier=True)
        == 0
    )
    assert ran == [
        ["uv", "run", "pytest", "--help"],
        ["uv", "run", "ruff", "check", "--fix", "src/mod.py"],
        ["uv", "run", "pytest", "-q", "--testmon"],
        ["uv", "run", "ruff", "check", "src/mod.py"],
        ["mypy", "--follow-imports=silent", "src/mod.py"],
    ]

    # python -m ruff check --no-fix preserves flags and disables autofix
    ran.clear()
    cmds_py = ["python -m pytest -q", "python -m ruff check --select F --no-fix src"]
    assert (
        watcher_mod.run_verify(tmp_path, cmds_py, undo_snapshot=snap, verify_two_tier=True) == 0
    )
    assert ran == [
        ["python", "-m", "pytest", "--help"],
        ["python", "-m", "pytest", "-q", "tests/test_mod.py"],
        ["python", "-m", "ruff", "check", "--select", "F", "--no-fix", "src/mod.py"],
    ]


def test_custom_verify_two_tier_escalates_on_plan_and_incompatible_pytest_cmds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    for name in ("a", "b", "c", "d"):
        (tmp_path / "src" / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "tests" / f"test_{name}.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "orphan.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "conftest.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "script.sh").write_text("echo hi\n", encoding="utf-8")
    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(watcher_mod.shutil, "which", lambda _name: "/bin/bash")

    recorded: list[dict[str, object]] = []
    monkeypatch.setattr(
        watcher_mod, "record_verify_event", lambda _root, **kw: recorded.append(kw)
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest"),
    )

    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    snap_a = _write_snapshot_manifest(tmp_path, "snap_a", ["src/a.py"])
    snap_many = _write_snapshot_manifest(
        tmp_path, "snap_many", ["src/a.py", "src/b.py", "src/c.py", "src/d.py"]
    )
    snap_shared = _write_snapshot_manifest(tmp_path, "snap_shared", ["tests/conftest.py"])
    snap_non_py = _write_snapshot_manifest(tmp_path, "snap_non_py", ["src/a.py", "src/script.sh"])
    snap_orphan = _write_snapshot_manifest(tmp_path, "snap_orphan", ["src/orphan.py"])

    for bad_cmds in (
        ["pytest -q -k unit", "mypy src"],
        ["pytest -q -m fast", "mypy src"],
        ["pytest -q tests/test_a.py", "mypy src"],
        ["pytest -q --testmon", "mypy src"],
        ["pytest -q --cov-fail-under=90", "mypy src"],
        ["pytest -q | tee out.log"],
        ["cd pkg && pytest -q"],
    ):
        recorded.clear()
        rc, is_full, _fb = watcher_mod.run_verify_headless(
            tmp_path, bad_cmds, undo_snapshot=snap_a, verify_two_tier=True
        )
        assert (rc, is_full) == (0, True), bad_cmds
        extra = recorded[-1]["extra"]
        assert isinstance(extra, dict)
        assert extra["tier"] == "tier2", bad_cmds
        assert extra["escalated"] is True, bad_cmds
        assert watcher_mod._infer_full_verify_gate(
            tmp_path, bad_cmds, undo_snapshot=snap_a, full_verify=False, verify_two_tier=True
        ), bad_cmds

    compat_cmds = ["pytest -q", "ruff check .", "mypy src"]
    for snap, full_flag in (
        (None, False),
        (snap_a, True),
        (snap_many, False),
        (snap_shared, False),
        (snap_non_py, False),
        (snap_orphan, False),
    ):
        recorded.clear()
        rc, is_full, _fb = watcher_mod.run_verify_headless(
            tmp_path,
            compat_cmds,
            undo_snapshot=snap,
            full_verify=full_flag,
            verify_two_tier=True,
        )
        assert (rc, is_full) == (0, True)
        extra = recorded[-1]["extra"]
        assert isinstance(extra, dict)
        assert extra["tier"] == "tier2"
        assert extra["escalated"] is True
        assert watcher_mod._infer_full_verify_gate(
            tmp_path,
            compat_cmds,
            undo_snapshot=snap,
            full_verify=full_flag,
            verify_two_tier=True,
        )

    # Final step and missing plan also escalate to tier2
    _write_plan(tmp_path, "# Task\n- [x] Шаг 1\n- [ ] Шаг 2\n")
    rc_fin, full_fin, _ = watcher_mod.run_verify_headless(
        tmp_path, compat_cmds, undo_snapshot=snap_a, verify_two_tier=True
    )
    assert (rc_fin, full_fin) == (0, True)
    assert watcher_mod._infer_full_verify_gate(
        tmp_path, compat_cmds, undo_snapshot=snap_a, full_verify=False, verify_two_tier=True
    )

    (tmp_path / ".ai" / "current-task.md").unlink()
    rc_noplan, full_noplan, _ = watcher_mod.run_verify_headless(
        tmp_path, compat_cmds, undo_snapshot=snap_a, verify_two_tier=True
    )
    assert (rc_noplan, full_noplan) == (0, True)


def test_custom_verify_two_tier_keeps_custom_tier_syntax_error_and_missing_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    snap = _write_snapshot_manifest(tmp_path, "snap_cust", ["src/mod.py"])

    recorded: list[dict[str, object]] = []
    monkeypatch.setattr(
        watcher_mod, "record_verify_event", lambda _root, **kw: recorded.append(kw)
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout="ok"),
    )

    # Non-pytest commands stay in tier="custom" even with verify_two_tier=True
    for custom_cmds in (
        ["echo custom-fail"],
        ["./gradlew check"],
        ["ruff check .", "mypy src"],
    ):
        recorded.clear()
        rc, is_full, _fb = watcher_mod.run_verify_headless(
            tmp_path, custom_cmds, undo_snapshot=snap, verify_two_tier=True
        )
        assert (rc, is_full) == (0, True)
        extra = recorded[-1]["extra"]
        assert isinstance(extra, dict)
        assert extra["tier"] == "custom"
        assert watcher_mod._infer_full_verify_gate(
            tmp_path, custom_cmds, undo_snapshot=snap, full_verify=False, verify_two_tier=True
        )

    # verify_two_tier=False (default) keeps custom pytest commands in tier="custom"
    recorded.clear()
    rc_off, full_off, _ = watcher_mod.run_verify_headless(
        tmp_path, ["pytest -q", "mypy src"], undo_snapshot=snap
    )
    assert (rc_off, full_off) == (0, True)
    assert isinstance(recorded[-1]["extra"], dict)
    assert recorded[-1]["extra"]["tier"] == "custom"

    # SyntaxError before pytest returns exit 1 without invoking pytest
    ran: list[list[str]] = []

    def spy_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest")

    monkeypatch.setattr(subprocess, "run", spy_run)
    mod_file.write_text("def broken(:\n", encoding="utf-8")
    rc_syn, full_syn, fb_syn = watcher_mod.run_verify_headless(
        tmp_path, ["pytest -q", "mypy src"], undo_snapshot=snap, verify_two_tier=True
    )
    assert rc_syn == 1
    assert full_syn is False
    assert "ast.parse" in fb_syn
    assert "invalid syntax" in fb_syn
    assert ran == [["pytest", "--help"]]

    # Missing pytest binary does not crash
    mod_file.write_text("x = 1\n", encoding="utf-8")

    def boom(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("pytest not found")

    monkeypatch.setattr(subprocess, "run", boom)
    rc_miss, full_miss, fb_miss = watcher_mod.run_verify_headless(
        tmp_path, ["pytest -q"], undo_snapshot=snap, verify_two_tier=True
    )
    assert rc_miss == 1
    assert full_miss is False
    assert "pytest not found" in fb_miss


def test_watch_loop_and_gate_forward_verify_two_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen: list[bool] = []

    def fake_invoker(
        repo_root: Path,
        verify_cmd: str | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_two_tier: bool = False,
    ) -> int:
        seen.append(verify_two_tier)
        return 0

    assert watcher_mod._invoke_verify_with_gate(
        tmp_path, ["pytest -q"], verify_two_tier=True, invoker=fake_invoker
    ) == (0, True)
    assert seen == [True]

    monkeypatch.setattr(watcher_mod, "_invoke_verify_with_gate", lambda *a, **kw: (seen.append(kw["verify_two_tier"]) or (0, False)))
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "_maybe_handle_step_done", lambda *a, **k: False)
    monkeypatch.setattr(watcher_mod, "read_clipboard", lambda: "clip")

    seen.clear()
    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=["pytest -q", "mypy src"],
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="clip",
        verify_two_tier=True,
    )
    watcher_mod._handle_watch_verify(ctx, "patch", None)
    assert seen == [True]

    reads = {"n": 0}

    def fake_read() -> str:
        reads["n"] += 1
        if reads["n"] == 2:
            return _write_block("w.py", "x = 1", directive="NEW_FILE")
        if reads["n"] >= 4:
            raise KeyboardInterrupt
        return "initial"

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)
    seen.clear()
    assert (
        watcher_mod._watch_loop(
            tmp_path, args, ["pytest -q", "mypy src"], 16000, verify_two_tier=True
        )
        == 0
    )
    assert seen == [True]


def test_build_fast_custom_commands_edge_cases(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    # Empty test_targets with use_testmon=False escalates cleanly
    cmds, will_pytest, ruff_prefix, reason = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "ruff check ."],
        ["src/mod.py"],
        use_testmon=False,
        test_targets=[],
    )
    assert (cmds, will_pytest, ruff_prefix, reason) == ([], False, (), "нет парных тестов")

    # Windows/quoted paths preserved; ruff format / ruff check --watch / --stdin-filename skipped
    cmds_win, will_pytest_win, ruff_prefix_win, reason_win = (
        watcher_mod._build_fast_custom_commands(
            tmp_path,
            [
                r'"C:\My Tools\pytest.exe" -q',
                r".venv\Scripts\ruff.exe check .",
                "ruff format --check .",
                "ruff check --watch .",
                "ruff check --stdin-filename a.py .",
            ],
            ["src/mod.py"],
            use_testmon=False,
            test_targets=["tests/test_mod.py"],
        )
    )
    assert reason_win == ""
    assert will_pytest_win is True
    assert ruff_prefix_win == (r".venv\Scripts\ruff.exe",)
    assert cmds_win == [
        (
            r'"C:\My Tools\pytest.exe" -q tests/test_mod.py',
            [r"C:\My Tools\pytest.exe", "-q", "tests/test_mod.py"],
        ),
        (
            r".venv\Scripts\ruff.exe check src/mod.py",
            [r".venv\Scripts\ruff.exe", "check", "src/mod.py"],
        ),
    ]


def test_custom_verify_two_tier_ruff_autofix_flags_diff_and_short_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    snap = _write_snapshot_manifest(tmp_path, "snap_ruff_flags", ["src/mod.py"])

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[-1] == "--help":
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    cmds_cfg = [
        "pytest -q",
        "ruff check --config custom.toml --ignore=F401 --output-format=json .",
        "ruff check -w .",
    ]
    assert (
        watcher_mod.run_verify(tmp_path, cmds_cfg, undo_snapshot=snap, verify_two_tier=True) == 0
    )
    assert ran == [
        ["pytest", "--help"],
        ["ruff", "check", "--fix", "--config", "custom.toml", "--ignore=F401", "src/mod.py"],
        ["pytest", "-q", "tests/test_mod.py"],
        [
            "ruff",
            "check",
            "--config",
            "custom.toml",
            "--ignore=F401",
            "--output-format=json",
            "src/mod.py",
        ],
    ]

    ran.clear()
    cmds_diff = ["pytest -q", "ruff check --diff ."]
    assert (
        watcher_mod.run_verify(tmp_path, cmds_diff, undo_snapshot=snap, verify_two_tier=True) == 0
    )
    assert ran == [
        ["pytest", "--help"],
        ["pytest", "-q", "tests/test_mod.py"],
        ["ruff", "check", "--diff", "src/mod.py"],
    ]


def test_custom_verify_two_tier_mypy_narrowing_and_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src_extra").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src_extra" / "other.py").write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")

    # 1. Filters changed_py to target dirs (no prefix collision, normalizes backslashes)
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path,
        r"mypy src\pkg",
        [r"src\pkg\mod.py", "src_extra/other.py", "tests/test_mod.py", "src/pkg/missing.py"],
    ) == ["mypy", "--follow-imports=silent", "src/pkg/mod.py"]

    # 2. Only tests/ changed -> mypy src skipped
    assert watcher_mod._narrow_custom_mypy_cmd(tmp_path, "mypy src", ["tests/test_mod.py"]) is None

    # 3. Empty targets or "." -> all existing changed_py inside repo_root
    for cmd_all in ("mypy", "mypy .", "mypy ./"):
        assert watcher_mod._narrow_custom_mypy_cmd(
            tmp_path, cmd_all, ["src/pkg/mod.py", "tests/test_mod.py", "../outside.py"]
        ) == ["mypy", "--follow-imports=silent", "src/pkg/mod.py", "tests/test_mod.py"]

    # 4. Empty changed_py -> skipped
    assert watcher_mod._narrow_custom_mypy_cmd(tmp_path, "mypy src", []) is None

    # 5. Replaces --follow-imports=normal / space-separated form without duplication
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path,
        "mypy --follow-imports=normal --follow-imports skip --config-file mypy.ini src",
        ["src/pkg/mod.py"],
    ) == ["mypy", "--follow-imports=silent", "--config-file", "mypy.ini", "src/pkg/mod.py"]

    # 6. Preserves uv run / python -m prefixes and *-calls-exclude value flags
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path, "uv run --group dev mypy --deprecated-calls-exclude foo src", ["src/pkg/mod.py"]
    ) == [
        "uv",
        "run",
        "--group",
        "dev",
        "mypy",
        "--deprecated-calls-exclude",
        "foo",
        "--follow-imports=silent",
        "src/pkg/mod.py",
    ]
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path, "mypy --untyped-calls-exclude bar src", ["src/pkg/mod.py"]
    ) == [
        "mypy",
        "--untyped-calls-exclude",
        "bar",
        "--follow-imports=silent",
        "src/pkg/mod.py",
    ]
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path, "mypy --untyped-calls-exclude bar", ["src/pkg/mod.py"]
    ) == [
        "mypy",
        "--untyped-calls-exclude",
        "bar",
        "--follow-imports=silent",
        "src/pkg/mod.py",
    ]
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path, "python -m mypy --python-version 3.11 src", ["src/pkg/mod.py"]
    ) == [
        "python",
        "-m",
        "mypy",
        "--python-version",
        "3.11",
        "--follow-imports=silent",
        "src/pkg/mod.py",
    ]

    # 7. Skips incompatible flags
    for bad_mypy in (
        "mypy --exclude build src",
        "mypy --exclude=build src",
        "mypy --shadow-file a.py b.py src",
        "mypy -m pkg",
        "mypy --module pkg",
        "mypy -p pkg",
        "mypy --package pkg",
        'mypy -c "print(1)"',
        'mypy --command "print(1)"',
        "mypy -h",
        "mypy --help",
        "mypy -V",
        "mypy --version",
        "mypy --install-types src",
    ):
        assert watcher_mod._narrow_custom_mypy_cmd(
            tmp_path, bad_mypy, ["src/pkg/mod.py"]
        ) is None, bad_mypy

    # 8. Order preserved and ruff_fix_prefix unchanged when mypy precedes ruff
    cmds, will_pytest, ruff_prefix, reason = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "mypy src", "uv run ruff check ."],
        ["src/pkg/mod.py", "tests/test_mod.py"],
        use_testmon=False,
        test_targets=["tests/test_mod.py"],
    )
    assert reason == ""
    assert will_pytest is True
    assert ruff_prefix == ("uv", "run", "ruff")
    assert [cmd for _, cmd in cmds] == [
        ["pytest", "-q", "tests/test_mod.py"],
        ["mypy", "--follow-imports=silent", "src/pkg/mod.py"],
        ["uv", "run", "ruff", "check", "src/pkg/mod.py", "tests/test_mod.py"],
    ]

    # 9. Empty changed_py skips mypy in _build_fast_custom_commands
    cmds_empty, _, _, _ = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "mypy src"],
        [],
        use_testmon=True,
    )
    assert [cmd for _, cmd in cmds_empty] == [["pytest", "-q", "--testmon"]]

    # 10. complexipy.toml and .complexipy.toml escalate to tier2
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest"),
    )
    for cfg_name in ("complexipy.toml", ".complexipy.toml"):
        assert watcher_mod._is_shared_or_config_path(cfg_name)
        (tmp_path / cfg_name).write_text("max_complexity_allowed = 10\n", encoding="utf-8")
        snap_cfg = _write_snapshot_manifest(tmp_path, f"snap_{cfg_name}", [cfg_name])
        rc, is_full, _fb = watcher_mod.run_verify_headless(
            tmp_path, ["pytest -q", "mypy src"], undo_snapshot=snap_cfg, verify_two_tier=True
        )
        assert (rc, is_full) == (0, True)


def test_custom_verify_two_tier_complexipy_narrowing_and_combined_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src_extra").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src_extra" / "other.py").write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")

    # 1. Filters changed_py to target dirs, adds defaults (no -mx, no --force-exclude).
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        r"complexipy src\pkg",
        [r"src\pkg\mod.py", "src_extra/other.py", "tests/test_mod.py", "src/pkg/missing.py"],
    ) == ["complexipy", "--max-complexity-allowed", "15", "--failed", "src/pkg/mod.py"]

    # 2. Only tests/ changed -> complexipy src skipped.
    assert (
        watcher_mod._narrow_custom_complexipy_cmd(
            tmp_path, "complexipy src", ["tests/test_mod.py"]
        )
        is None
    )

    # 3. Empty targets / "." / "./" -> all existing changed_py inside repo_root.
    for cmd_all in ("complexipy", "complexipy .", "complexipy ./"):
        assert watcher_mod._narrow_custom_complexipy_cmd(
            tmp_path, cmd_all, ["src/pkg/mod.py", "tests/test_mod.py", "../outside.py"]
        ) == [
            "complexipy",
            "--max-complexity-allowed",
            "15",
            "--failed",
            "src/pkg/mod.py",
            "tests/test_mod.py",
        ]

    # 4. Empty changed_py -> skipped.
    assert watcher_mod._narrow_custom_complexipy_cmd(tmp_path, "complexipy src", []) is None

    # 5. Preserves custom --max-complexity-allowed and avoids duplicating --failed.
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "complexipy --max-complexity-allowed 12 --failed src",
        ["src/pkg/mod.py"],
    ) == ["complexipy", "--max-complexity-allowed", "12", "--failed", "src/pkg/mod.py"]
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "complexipy --max-complexity-allowed=10 --failed=false src",
        ["src/pkg/mod.py"],
    ) == ["complexipy", "--max-complexity-allowed=10", "--failed=false", "src/pkg/mod.py"]

    # 6. Preserves value flags and runner prefixes; missing trailing flag value skips.
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "uv run --group dev complexipy --config complexipy.toml --output-format json src",
        ["src/pkg/mod.py"],
    ) == [
        "uv",
        "run",
        "--group",
        "dev",
        "complexipy",
        "--config",
        "complexipy.toml",
        "--output-format",
        "json",
        "--max-complexity-allowed",
        "15",
        "--failed",
        "src/pkg/mod.py",
    ]
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "python -m complexipy --top 5 src",
        ["src/pkg/mod.py"],
    ) == [
        "python",
        "-m",
        "complexipy",
        "--top",
        "5",
        "--max-complexity-allowed",
        "15",
        "--failed",
        "src/pkg/mod.py",
    ]
    assert (
        watcher_mod._narrow_custom_complexipy_cmd(
            tmp_path, "complexipy --max-complexity-allowed", ["src/pkg/mod.py"]
        )
        is None
    )

    # 7. Skips special modes, flags, and --exclude without --force-exclude.
    for bad_cmd in (
        "complexipy lsp",
        "complexipy --version",
        "complexipy --help",
        "complexipy --explain src",
        "complexipy --explain=foo src",
        "complexipy --fix src",
        "complexipy --dry-run src",
        "complexipy --snapshot-create src",
        "complexipy --diff HEAD src",
        "complexipy --diff=HEAD src",
        "complexipy --diff-only src",
        "complexipy --staged",
        "complexipy --exclude build src",
        "complexipy --exclude=build src",
        "complexipy --exclude build --force-exclude=false src",
    ):
        assert (
            watcher_mod._narrow_custom_complexipy_cmd(tmp_path, bad_cmd, ["src/pkg/mod.py"])
            is None
        ), bad_cmd

    # 8. Allows --exclude together with --force-exclude (either order).
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "complexipy --exclude build --force-exclude src",
        ["src/pkg/mod.py"],
    ) == [
        "complexipy",
        "--exclude",
        "build",
        "--force-exclude",
        "--max-complexity-allowed",
        "15",
        "--failed",
        "src/pkg/mod.py",
    ]
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path,
        "complexipy --force-exclude=true --exclude=build src",
        ["src/pkg/mod.py"],
    ) == [
        "complexipy",
        "--force-exclude=true",
        "--exclude=build",
        "--max-complexity-allowed",
        "15",
        "--failed",
        "src/pkg/mod.py",
    ]

    # 9. Combined Tier 1 keeps command order and ruff_fix_prefix.
    cmds, will_pytest, ruff_prefix, reason = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "complexipy src", "mypy src", "uv run ruff check ."],
        ["src/pkg/mod.py", "tests/test_mod.py"],
        use_testmon=False,
        test_targets=["tests/test_mod.py"],
    )
    assert reason == ""
    assert will_pytest is True
    assert ruff_prefix == ("uv", "run", "ruff")
    assert [cmd for _, cmd in cmds] == [
        ["pytest", "-q", "tests/test_mod.py"],
        ["complexipy", "--max-complexity-allowed", "15", "--failed", "src/pkg/mod.py"],
        ["mypy", "--follow-imports=silent", "src/pkg/mod.py"],
        ["uv", "run", "ruff", "check", "src/pkg/mod.py", "tests/test_mod.py"],
    ]

    # 10. End-to-end run_verify_headless in Tier 1 runs autofix and all narrowed commands.
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")
    snap = _write_snapshot_manifest(tmp_path, "snap_cpx_all", ["src/pkg/mod.py"])
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[-1] == "--help":
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="usage: pytest [-q]")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, is_full, fb = watcher_mod.run_verify_headless(
        tmp_path,
        ["pytest -q", "uv run ruff check .", "mypy src", "complexipy src"],
        undo_snapshot=snap,
        verify_two_tier=True,
    )
    assert (rc, is_full, fb) == (0, False, "")
    assert ran == [
        ["pytest", "--help"],
        ["uv", "run", "ruff", "check", "--fix", "src/pkg/mod.py"],
        ["pytest", "-q", "tests/test_mod.py"],
        ["uv", "run", "ruff", "check", "src/pkg/mod.py"],
        ["mypy", "--follow-imports=silent", "src/pkg/mod.py"],
        ["complexipy", "--max-complexity-allowed", "15", "--failed", "src/pkg/mod.py"],
    ]

    # 11. Empty changed_py skips both mypy and complexipy in _build_fast_custom_commands.
    cmds_empty, _, _, _ = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "mypy src", "complexipy src"],
        [],
        use_testmon=True,
    )
    assert [cmd for _, cmd in cmds_empty] == [["pytest", "-q", "--testmon"]]


def test_removed_or_moved_py_excluded_from_fast_linters_and_autofix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    snap = _write_snapshot_manifest(
        tmp_path, "snap_del_filter", ["src/mod.py"], removed_paths=["src/deleted.py"]
    )

    fast_cmds, will_pytest, _ = watcher_mod._build_fast_verify_commands(
        tmp_path,
        ["src/deleted.py", "src/mod.py"],
        pytest_exe=str(pytest_bin),
        ruff_exe=str(ruff_bin),
        use_testmon=False,
    )
    assert will_pytest is True
    assert fast_cmds == [
        (
            "pytest -q --tb=short tests/test_mod.py",
            [str(pytest_bin), "-q", "--tb=short", "tests/test_mod.py"],
        ),
        ("ruff check src/mod.py", [str(ruff_bin), "check", "src/mod.py"]),
    ]

    only_del_cmds, only_del_pytest, _ = watcher_mod._build_fast_verify_commands(
        tmp_path,
        ["src/deleted.py"],
        pytest_exe=str(pytest_bin),
        ruff_exe=str(ruff_bin),
        use_testmon=False,
    )
    assert only_del_pytest is False
    assert only_del_cmds == [("ruff check .", [str(ruff_bin), "check", "."])]

    assert watcher_mod._narrow_custom_ruff_check_cmd(
        "ruff check .", ["src/deleted.py", "src/mod.py"], repo_root=tmp_path
    ) == (["ruff"], ["ruff", "check", "src/mod.py"], False)
    assert watcher_mod._narrow_custom_ruff_check_cmd(
        "ruff check .", ["src/deleted.py"], repo_root=tmp_path
    ) == (["ruff"], ["ruff", "check", "."], False)
    assert watcher_mod._narrow_custom_mypy_cmd(
        tmp_path, "mypy src", ["src/deleted.py", "src/mod.py"]
    ) == ["mypy", "--follow-imports=silent", "src/mod.py"]
    assert watcher_mod._narrow_custom_mypy_cmd(tmp_path, "mypy src", ["src/deleted.py"]) is None
    assert watcher_mod._narrow_custom_complexipy_cmd(
        tmp_path, "complexipy src", ["src/deleted.py", "src/mod.py"]
    ) == ["complexipy", "--max-complexity-allowed", "15", "--failed", "src/mod.py"]
    assert (
        watcher_mod._narrow_custom_complexipy_cmd(
            tmp_path, "complexipy src", ["src/deleted.py"]
        )
        is None
    )

    custom_cmds, _, _, reason = watcher_mod._build_fast_custom_commands(
        tmp_path,
        ["pytest -q", "ruff check .", "mypy src", "complexipy src"],
        ["src/deleted.py", "src/mod.py"],
        use_testmon=False,
        test_targets=["tests/test_mod.py"],
    )
    assert reason == ""
    assert [cmd for _, cmd in custom_cmds] == [
        ["pytest", "-q", "tests/test_mod.py"],
        ["ruff", "check", "src/mod.py"],
        ["mypy", "--follow-imports=silent", "src/mod.py"],
        ["complexipy", "--max-complexity-allowed", "15", "--failed", "src/mod.py"],
    ]

    ran: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: (
            ran.append(cmd) or subprocess.CompletedProcess(cmd, returncode=0, stdout="")
        ),
    )
    watcher_mod._maybe_run_ruff_autofix(
        tmp_path,
        str(ruff_bin),
        allow_autofix=True,
        undo_snapshot=snap,
        changed_py=["src/deleted.py", "src/mod.py"],
    )
    assert ran == [[str(ruff_bin), "check", "--fix", "src/mod.py"]]

    ran.clear()
    watcher_mod._maybe_run_ruff_autofix(
        tmp_path,
        str(ruff_bin),
        allow_autofix=True,
        undo_snapshot=snap,
        changed_py=["src/deleted.py"],
    )
    assert ran == []


def test_move_and_delete_escalate_to_full_and_never_skip_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest_bin, ruff_bin = _make_py_project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "new_mod.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_new_mod.py").write_text("def test_n(): pass\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Doc\n", encoding="utf-8")
    _write_plan(tmp_path, "# Task\n- [ ] Шаг 1\n- [ ] Шаг 2\n")

    ran: list[list[str]] = []
    recorded: list[dict[str, object]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[-1] == "--help":
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="  --testmon")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        watcher_mod, "record_verify_event", lambda _root, **kw: recorded.append(kw)
    )

    # 1. Pure DELETE of .py file must NOT skip verify and must escalate to full
    snap_del_only = _write_snapshot_manifest(
        tmp_path, "snap_del_only", [], removed_paths=["src/old.py"]
    )
    assert not watcher_mod.should_skip_verify_for_snapshot(tmp_path, snap_del_only)
    rc, is_full, _fb = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_del_only
    )
    assert (rc, is_full) == (0, True)
    assert ran == [
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]
    assert recorded[-1]["status"] == "ok"
    assert recorded[-1]["extra"] == {
        "tier": "tier2",
        "escalated": True,
        "escalate_reason": "удалён или перемещён .py-файл",
    }

    # 2. MOVE of .py escalates to full even with --testmon and paired test (auto & custom)
    snap_move = _write_snapshot_manifest(
        tmp_path, "snap_move", ["src/new_mod.py"], removed_paths=["src/old.py"]
    )
    assert watcher_mod._should_escalate_full_verify(
        tmp_path, undo_snapshot=snap_move, use_testmon=True
    ) == (True, "удалён или перемещён .py-файл")
    assert watcher_mod._infer_full_verify_gate(
        tmp_path,
        ["pytest -q", "ruff check .", "mypy src"],
        undo_snapshot=snap_move,
        full_verify=False,
        verify_two_tier=True,
    )
    ran.clear()
    recorded.clear()
    rc_m, full_m, _ = watcher_mod.run_verify_headless(
        tmp_path,
        ["pytest -q", "ruff check .", "mypy src"],
        undo_snapshot=snap_move,
        verify_two_tier=True,
    )
    assert (rc_m, full_m) == (0, True)
    assert recorded[-1]["extra"] == {
        "tier": "tier2",
        "escalated": True,
        "escalate_reason": "удалён или перемещён .py-файл",
    }

    # 3. Mixed patch (FILE mod.py + DELETE old.py) escalates to full even with testmon=True
    snap_mixed = _write_snapshot_manifest(
        tmp_path, "snap_mixed", ["src/mod.py"], removed_paths=["src/old.py"]
    )
    ran.clear()
    recorded.clear()
    rc_mix, full_mix, _ = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_mixed
    )
    assert (rc_mix, full_mix) == (0, True)
    assert ran == [
        [str(ruff_bin), "check", "--fix", "src/mod.py"],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]
    assert recorded[-1]["extra"] == {
        "tier": "tier2",
        "escalated": True,
        "escalate_reason": "удалён или перемещён .py-файл",
    }

    # 4. Deleting non-allowlisted non-Python file escalates to full
    snap_sh = _write_snapshot_manifest(
        tmp_path, "snap_sh", ["src/mod.py"], removed_paths=["src/script.sh"]
    )
    rc_sh, full_sh, _ = watcher_mod.run_verify_headless(tmp_path, None, undo_snapshot=snap_sh)
    assert (rc_sh, full_sh) == (0, True)
    assert isinstance(recorded[-1]["extra"], dict)
    assert recorded[-1]["extra"]["tier"] == "tier2"
    assert recorded[-1]["extra"]["escalated"] is True

    # 5. Deleting allowlisted file + valid .py stays in fast tier1
    snap_doc = _write_snapshot_manifest(
        tmp_path, "snap_doc_del", ["src/mod.py"], removed_paths=["README.md"]
    )
    rc_doc, full_doc, _ = watcher_mod.run_verify_headless(
        tmp_path, None, undo_snapshot=snap_doc
    )
    assert (rc_doc, full_doc) == (0, False)
    assert recorded[-1]["extra"] == {"tier": "tier1", "escalated": False}


def test_patch_touches_task_file_and_compute_telemetry_for_move_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    del_task = "DELETE: .ai/current-task.md\n"
    del_map = "DELETE: .ai/current-map.md\n"
    move_to_task = "MOVE: notes.md -> .ai/current-task.md\n"
    move_from_map = "MOVE: .ai/current-map.md -> docs/old-map.md\n"
    move_mixed_case = "MOVE: notes.md -> .AI/Current-Task.MD\n"
    normal_ops = "MOVE: src/a.py -> src/b.py\nDELETE: src/c.py\n"

    assert watcher_mod._patch_touches_task_file(del_task, tmp_path)
    assert watcher_mod._patch_touches_task_file(del_map, tmp_path)
    assert watcher_mod._patch_touches_task_file(move_to_task, tmp_path)
    assert watcher_mod._patch_touches_task_file(move_from_map, tmp_path)
    assert not watcher_mod._patch_touches_task_file(normal_ops, tmp_path)

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="posix"))
    assert not watcher_mod._patch_touches_task_file(move_mixed_case, tmp_path)

    monkeypatch.setattr(watcher_mod, "os", SimpleNamespace(name="nt"))
    assert watcher_mod._patch_touches_task_file(move_mixed_case, tmp_path)

    calls: list[str] = []
    monkeypatch.setattr(
        watcher_mod, "load_task_plan", lambda _root: calls.append("load") or None
    )
    watcher_mod._maybe_handle_step_done(tmp_path, del_task, watch=True)
    watcher_mod._maybe_handle_step_done(tmp_path, move_to_task, watch=True)
    assert calls == []

    # Telemetry for DELETE (with and without snapshot)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "b.py").write_text("b = 1\n", encoding="utf-8")
    (tmp_path / "src" / "d.py").write_text("d = 1\n", encoding="utf-8")
    snap_del = _write_snapshot_manifest(tmp_path, "snap_tel_del", [], removed_paths=["src/a.py"])
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, "DELETE: src/a.py\n", rc=0, snap_out=[snap_del], reject_errors=[]
    ) == (1, 0, 1, {}, False)
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, "DELETE: src/a.py\n", rc=0, snap_out=[], reject_errors=[]
    ) == (1, 0, 1, {}, False)

    # Telemetry for MOVE (with and without snapshot: counts both src and dst)
    snap_move = _write_snapshot_manifest(
        tmp_path, "snap_tel_move", ["src/b.py"], removed_paths=["src/a.py"]
    )
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, "MOVE: src/a.py -> src/b.py\n", rc=0, snap_out=[snap_move], reject_errors=[]
    ) == (1, 0, 2, {}, False)
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, "MOVE: src/a.py -> src/b.py\n", rc=0, snap_out=[], reject_errors=[]
    ) == (1, 0, 2, {}, False)

    # Telemetry for combined MOVE + DELETE + WRITE
    snap_comb = _write_snapshot_manifest(
        tmp_path,
        "snap_tel_comb",
        ["src/b.py", "src/d.py"],
        removed_paths=["src/a.py", "src/c.py"],
    )
    comb_patch = (
        "MOVE: src/a.py -> src/b.py\n"
        "DELETE: src/c.py\n"
        + _write_block("src/d.py", "d = 1")
    )
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, comb_patch, rc=0, snap_out=[snap_comb], reject_errors=[]
    ) == (3, 0, 4, {}, False)

    # Telemetry on partial failure and full reject
    err = [watcher_mod.PatchFailure(idx=2, rel_path="src/x.py", reason="missing", is_security=False)]
    assert watcher_mod._compute_patch_telemetry(
        tmp_path,
        "DELETE: src/a.py\nDELETE: src/x.py\n",
        rc=1,
        snap_out=[snap_del],
        reject_errors=err,
    ) == (1, 1, 1, {"other": 1}, False)
    assert watcher_mod._compute_patch_telemetry(
        tmp_path, "DELETE: src/x.py\n", rc=1, snap_out=[], reject_errors=err
    ) == (0, 1, 0, {"other": 1}, False)
