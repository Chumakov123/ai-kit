from __future__ import annotations

import builtins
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
)
from ai_kit.core.task_plan import ARCHIVE_DIR_REL, MAP_FILE_REL, TASK_FILE_REL

PLAN_TWO_STEPS = (
    "# План: Демо\n\n"
    "## Цель\n"
    "Сделать задачу.\n\n"
    "## Шаги\n"
    "- [ ] Шаг 1: Создать модуль `app.py`\n"
    "- [ ] Шаг 2: Добавить тесты\n"
)

PLAN_LAST_STEP = (
    "# План: Демо\n\n"
    "## Цель\n"
    "Сделать задачу.\n\n"
    "## Шаги\n"
    "- [x] Шаг 1: Создать модуль `app.py`\n"
    "- [ ] Шаг 2: Добавить тесты\n"
)


class _FakeTTYInput(io.StringIO):
    def isatty(self) -> bool:
        return True


def _write_block(path: str, content: str, *, directive: str = "NEW_FILE") -> str:
    return (
        f"{directive}: {path}\n"
        f"{CONTENT_START_MARKER}\n"
        f"{content}\n"
        f"{CONTENT_END_MARKER}\n"
    )


def _patch_block(path: str, search: str, replace: str) -> str:
    return (
        f"FILE: {path}\n"
        f"{SEARCH_START_MARKER}\n"
        f"{search}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{replace}\n"
        f"{SEARCH_END_MARKER}\n"
    )


def _setup_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan_text: str | None,
) -> Path:
    task_file = tmp_path / TASK_FILE_REL
    if plan_text is not None:
        task_file.parent.mkdir(parents=True, exist_ok=True)
        task_file.write_text(plan_text, encoding="utf-8")
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    monkeypatch.setattr(apply_mod, "_run_next_step_ctx", lambda _root: 0)
    return task_file


def test_done_flag_marks_intermediate_step_and_prints_new_chat_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("app.py", "x = 1")))

    assert apply_mod.main(["--verify", "--done"]) == 0

    updated = task_file.read_text(encoding="utf-8")
    assert "- [x] Шаг 1: Создать модуль `app.py`" in updated
    assert "- [ ] Шаг 2: Добавить тесты" in updated
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()

    out = capsys.readouterr().out
    assert "Шаг 1/2 отмечен выполненным" in out
    assert "новый чат" in out
    assert "2/2" in out


def test_done_flag_on_last_step_keeps_completed_plan_and_defers_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_LAST_STEP)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("tests.py", "assert True")))

    assert apply_mod.main(["--verify", "--done"]) == 0

    assert task_file.is_file()
    updated_text = task_file.read_text(encoding="utf-8")
    assert "- [x] Шаг 1: Создать модуль `app.py`" in updated_text
    assert "- [x] Шаг 2: Добавить тесты" in updated_text
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()

    out = capsys.readouterr().out
    assert "Шаг 2/2 отмечен выполненным" in out
    assert "--archive" in out
    assert TASK_FILE_REL in out
    assert "новый чат" in out


@pytest.mark.parametrize(
    ("user_input", "expected_marked"),
    [
        ("\n", True),
        ("y\n", True),
        ("Y\n", True),
        ("n\n", False),
        ("N\n", False),
        ("", False),
    ],
)
def test_tty_prompt_handles_enter_yes_no_and_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    user_input: str,
    expected_marked: bool,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(apply_mod, "read_clipboard", lambda: _write_block("app.py", "x = 1"))
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(user_input))

    prompts: list[str] = []

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        line = sys.stdin.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")

    monkeypatch.setattr(builtins, "input", fake_input)

    assert apply_mod.main(["--verify"]) == 0
    assert prompts == ["Отметить шаг 1/2 выполненным? [Y/n] "]

    content = task_file.read_text(encoding="utf-8")
    if expected_marked:
        assert "- [x] Шаг 1:" in content
        assert "новый чат" in capsys.readouterr().out
    else:
        assert "- [ ] Шаг 1:" in content


def test_tty_prompt_ctrl_c_skips_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(apply_mod, "read_clipboard", lambda: _write_block("app.py", "x = 1"))
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(""))

    def raise_interrupt(prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", raise_interrupt)

    assert apply_mod.main(["--verify"]) == 0
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")


def test_non_tty_without_flag_prints_hint_to_stderr_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("app.py", "x = 1")))

    assert apply_mod.main(["--verify"]) == 0
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "--done" in err
    assert "1/2" in err


def test_no_done_suppresses_prompt_hint_and_done_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)

    # Non-TTY with --no-done: no stderr hint
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("a.py", "a = 1")))
    assert apply_mod.main(["--verify", "--no-done"]) == 0
    assert "--done" not in capsys.readouterr().err
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")

    # TTY with --no-done and --done: neither prompts nor marks
    monkeypatch.setattr(apply_mod, "read_clipboard", lambda: _write_block("b.py", "b = 2"))
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(""))
    monkeypatch.setattr(
        builtins,
        "input",
        lambda _p="": pytest.fail("input() must not be called with --no-done"),
    )
    assert apply_mod.main(["--verify", "--done", "--no-done"]) == 0
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")


def test_patch_touching_current_task_skips_auto_done_even_on_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)

    # Case 1: patch explicitly updates .ai/current-task.md (step 1) -> step 2 must NOT be marked
    patch_task = _patch_block(
        TASK_FILE_REL,
        "- [ ] Шаг 1: Создать модуль `app.py`",
        "- [x] Шаг 1: Создать модуль `app.py`",
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch_task))
    assert apply_mod.main(["--verify", "--done"]) == 0
    updated = task_file.read_text(encoding="utf-8")
    assert "- [x] Шаг 1:" in updated
    assert "- [ ] Шаг 2:" in updated

    # Case 2: no-op WRITE to ./.ai/current-task.md with identical content -> must NOT mark step 2
    noop_write = _write_block("./.ai/current-task.md", updated.rstrip("\n"), directive="WRITE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(noop_write))
    assert apply_mod.main(["--verify", "--done"]) == 0
    assert "- [ ] Шаг 2:" in task_file.read_text(encoding="utf-8")
    assert "--done" not in capsys.readouterr().err


def test_legacy_missing_empty_and_skip_conditions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    # Missing .ai/current-task.md
    _setup_repo(tmp_path, monkeypatch, None)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("a.py", "1")))
    assert apply_mod.main(["--verify", "--done"]) == 0

    # Legacy plan without checkboxes
    legacy = "# Задача\nСделай что-нибудь без чеклиста.\n"
    task_file = _setup_repo(tmp_path, monkeypatch, legacy)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("b.py", "2")))
    assert apply_mod.main(["--verify", "--done"]) == 0
    assert task_file.read_text(encoding="utf-8") == legacy
    assert "--done" not in capsys.readouterr().err

    # Plan with checkboxes: skipped when no --verify, --dry-run, or --undo
    task_file.write_text(PLAN_TWO_STEPS, encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("c.py", "3")))
    assert apply_mod.main(["--done"]) == 0
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("d.py", "4")))
    assert apply_mod.main(["--verify", "--dry-run", "--done"]) == 0
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("e.py", "5")))
    assert apply_mod.main(["--verify", "--done"]) == 0
    assert "- [x] Шаг 1:" in task_file.read_text(encoding="utf-8")

    # --undo --verify --done does not advance step 2
    assert apply_mod.main(["--undo", "--verify", "--done"]) == 0
    assert "- [ ] Шаг 2:" in task_file.read_text(encoding="utf-8")


def test_verify_with_ruff_pipeline_gates_step_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda _t: True)

    ruff_rc = {"code": 1}
    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(ruff_bin), "check", "."]:
            return subprocess.CompletedProcess(
                cmd,
                returncode=ruff_rc["code"],
                stdout="F401 unused" if ruff_rc["code"] else "",
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # First patch: pytest passes, ruff check . fails -> step MUST NOT be marked done
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("m1.py", "x = 1")))
    assert apply_mod.main(["--verify", "--done"]) == 1
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")
    assert [str(ruff_bin), "check", "."] in ran

    # Second patch: pytest and ruff both pass -> step IS marked done
    ruff_rc["code"] = 0
    ran.clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("m2.py", "y = 2")))
    assert apply_mod.main(["--verify", "--done"]) == 0
    assert "- [x] Шаг 1:" in task_file.read_text(encoding="utf-8")
    assert [str(ruff_bin), "check", "."] in ran


def test_watch_loop_done_with_auto_diff_syncs_last_hash_and_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_LAST_STEP)
    patch = _write_block("final.py", "done = True")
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

    def fake_write(text: str) -> bool:
        clipboard_state["text"] = text
        return True

    diff_saw_task_before_archive: list[bool] = []

    def fake_diff_main(
        argv: list[str] | None = None,
        *,
        include_untracked: bool | None = None,
        force_clipboard: bool = False,
        repo_root: Path | None = None,
    ) -> int:
        diff_saw_task_before_archive.append(task_file.exists())
        fake_write("diff-clipboard-output")
        return 0

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod, "write_clipboard", fake_write)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)

    args = apply_mod.build_parser().parse_args(
        ["--watch", "--verify", "--done", "--diff", "review"]
    )
    assert (
        watcher_mod._watch_loop(
            tmp_path, args, None, 16000, "review", auto_diff_runner=lambda _r, _m: fake_diff_main()
        )
        == 0
    )

    assert diff_saw_task_before_archive == [True]
    assert clipboard_state["text"] == "diff-clipboard-output"
    assert task_file.is_file()
    assert "- [x] Шаг 2: Добавить тесты" in task_file.read_text(encoding="utf-8")
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()


def test_watch_loop_tty_ctrl_c_at_prompt_skips_step_and_continues_watch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    patch = _write_block("w.py", "x = 1")
    clipboard_state = {"text": "initial"}
    reads = 0

    def fake_read() -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            clipboard_state["text"] = patch
        elif reads >= 4:
            raise KeyboardInterrupt
        return clipboard_state["text"]

    confirm_timeouts: list[int] = []

    def fake_confirm(
        _title: str, _message: str, *, timeout_sec: int = 15
    ) -> bool | None:
        confirm_timeouts.append(timeout_sec)
        return None

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "confirm_step_notification", fake_confirm)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(""))

    prompted: list[str] = []

    def raise_ctrl_c(prompt: str = "") -> str:
        prompted.append(prompt)
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", raise_ctrl_c)

    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "") == 0

    assert len(confirm_timeouts) == 1
    assert 0 < confirm_timeouts[0] <= 15
    assert prompted == ["Отметить шаг 1/2 выполненным? [Y/n] "]
    assert reads == 4
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("decision", [True, False])
def test_watch_confirm_notification_yes_no_skips_input_and_runs_after_notify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    decision: bool,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    patch = _write_block("w.py", "x = 1")
    events: list[str] = []

    def fake_notify(title: str, message: str) -> None:
        events.append(f"notify:{title}:{message}")

    def fake_confirm(
        title: str, message: str, *, timeout_sec: int = 15
    ) -> bool | None:
        events.append(f"confirm:{title}:{message}:{timeout_sec}")
        return decision

    monkeypatch.setattr(watcher_mod, "notify_user", fake_notify)
    monkeypatch.setattr(watcher_mod, "confirm_step_notification", fake_confirm)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(""))
    monkeypatch.setattr(
        builtins,
        "input",
        lambda _p="": pytest.fail("input() must not be called when notification decided"),
    )

    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx, patch, None)

    assert len(events) == 2
    assert events[0].startswith("confirm:ai-apply: шаг 1/2:")
    assert "Создать модуль" in events[0]
    assert events[1].startswith("notify:ai-apply ✅:")
    assert "--done" not in capsys.readouterr().err
    expected_marker = "- [x] Шаг 1:" if decision else "- [ ] Шаг 1:"
    assert expected_marker in task_file.read_text(encoding="utf-8")


def test_watch_confirm_notification_timeout_falls_back_to_non_tty_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    patch = _write_block("w.py", "x = 1")
    calls: list[int] = []

    def fake_confirm(
        _title: str, _message: str, *, timeout_sec: int = 15
    ) -> bool | None:
        calls.append(timeout_sec)
        return None

    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "confirm_step_notification", fake_confirm)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    ctx = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx, patch, None)

    assert len(calls) == 1
    assert "--done" in capsys.readouterr().err
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")


def test_watch_confirm_notification_keyboard_interrupt_continues_watch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    patch = _write_block("w.py", "x = 1")
    clipboard_state = {"text": "initial"}
    reads = 0

    def fake_read() -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            clipboard_state["text"] = patch
        elif reads >= 4:
            raise KeyboardInterrupt
        return clipboard_state["text"]

    def raise_interrupt(
        _title: str, _message: str, *, timeout_sec: int = 15
    ) -> bool | None:
        raise KeyboardInterrupt

    monkeypatch.setattr(watcher_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "confirm_step_notification", raise_interrupt)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(watcher_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(sys, "stdin", _FakeTTYInput(""))
    monkeypatch.setattr(
        builtins,
        "input",
        lambda _p="": pytest.fail("input() must not be called after KeyboardInterrupt"),
    )

    args = apply_mod.build_parser().parse_args(["--watch", "--verify"])
    assert watcher_mod._watch_loop(tmp_path, args, None, 16000, "") == 0

    assert reads == 4
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")


def test_watch_done_and_no_done_skip_confirm_notification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_TWO_STEPS)
    patch = _write_block("w.py", "x = 1")

    def fail_confirm(
        _title: str, _message: str, *, timeout_sec: int = 15
    ) -> bool | None:
        pytest.fail("confirm_step_notification must not be called with --done or --no-done")

    monkeypatch.setattr(watcher_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(watcher_mod, "confirm_step_notification", fail_confirm)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)

    no_done_args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--no-done"])
    ctx_no_done = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=no_done_args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx_no_done, patch, None)
    assert "- [ ] Шаг 1:" in task_file.read_text(encoding="utf-8")

    done_args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--done"])
    ctx_done = watcher_mod._WatchCtx(
        repo_root=tmp_path,
        args=done_args,
        verify_cmd=None,
        max_req_tokens=16000,
        auto_diff_mode="",
        auto_diff_runner=None,
        last_hash="",
    )
    watcher_mod._handle_watch_verify(ctx_done, patch, None)
    assert "- [x] Шаг 1:" in task_file.read_text(encoding="utf-8")


def test_writing_new_plan_archives_completed_plan_and_preserves_undo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    completed_plan = (
        "# План: Старый\n\n"
        "## Шаги\n"
        "- [x] Шаг 1: Готово\n"
        "- [x] Шаг 2: Тоже готово\n"
    )
    new_plan = "# План: Новый\n\n## Шаги\n- [ ] Шаг 1: Начать заново\n"
    task_file = _setup_repo(tmp_path, monkeypatch, completed_plan)
    map_file = tmp_path / MAP_FILE_REL
    map_file.write_text("# Old map\n", encoding="utf-8")

    # dry-run must not archive
    assert (
        apply_mod.apply_patch_text(
            _write_block(TASK_FILE_REL, new_plan.rstrip("\n"), directive="WRITE"),
            tmp_path,
            dry_run=True,
        )
        == 0
    )
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert task_file.read_text(encoding="utf-8") == completed_plan

    # rollback on failing op must not archive
    failing_batch = _write_block(
        TASK_FILE_REL, new_plan.rstrip("\n"), directive="WRITE"
    ) + _patch_block("missing.py", "a", "b")
    assert apply_mod.apply_patch_text(failing_batch, tmp_path) == 1
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert task_file.read_text(encoding="utf-8") == completed_plan

    # snapshot_writer failure must not archive or clear map
    def fail_snapshot(_root: Path, _writes: object) -> Path:
        raise OSError("snapshot failed")

    with monkeypatch.context() as mp:
        mp.setattr(apply_mod, "create_undo_snapshot", fail_snapshot)
        assert (
            apply_mod.apply_patch_text(
                _write_block(TASK_FILE_REL, new_plan.rstrip("\n"), directive="WRITE"),
                tmp_path,
            )
            == 1
        )
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert map_file.is_file()
    assert task_file.read_text(encoding="utf-8") == completed_plan

    # write_bytes failure must not archive or clear map
    def fail_write(self: Path, data: bytes) -> int:
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(Path, "write_bytes", fail_write)
        assert (
            apply_mod.apply_patch_text(
                _write_block(TASK_FILE_REL, new_plan.rstrip("\n"), directive="WRITE"),
                tmp_path,
            )
            == 1
        )
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert map_file.is_file()
    assert task_file.read_text(encoding="utf-8") == completed_plan

    # valid WRITE archives completed plan, clears map, writes new plan, and supports undo
    assert (
        apply_mod.apply_patch_text(
            _write_block(TASK_FILE_REL, new_plan.rstrip("\n"), directive="WRITE"),
            tmp_path,
        )
        == 0
    )
    archived = list((tmp_path / ARCHIVE_DIR_REL).glob("*.md"))
    assert len(archived) == 1
    assert archived[0].read_text(encoding="utf-8") == completed_plan
    assert not map_file.exists()
    assert task_file.read_text(encoding="utf-8") == new_plan

    assert apply_mod.main(["--undo"]) == 0
    assert task_file.read_text(encoding="utf-8") == completed_plan


def test_writing_new_plan_does_not_archive_incomplete_or_patched_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = _setup_repo(tmp_path, monkeypatch, PLAN_LAST_STEP)
    assert (
        apply_mod.apply_patch_text(
            _write_block(TASK_FILE_REL, "# Новый\n- [ ] Шаг 1", directive="NEW_FILE"),
            tmp_path,
        )
        == 0
    )
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert task_file.read_text(encoding="utf-8") == "# Новый\n- [ ] Шаг 1\n"

    completed = "# План\n- [x] Шаг 1\n"
    task_file.write_text(completed, encoding="utf-8")
    assert (
        apply_mod.apply_patch_text(
            _patch_block(TASK_FILE_REL, "# План", "# План v2"),
            tmp_path,
        )
        == 0
    )
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()
    assert "# План v2" in task_file.read_text(encoding="utf-8")
