from __future__ import annotations

import ast
import io
import subprocess
import sys
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.commands.apply import apply_patch_text, main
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
from ai_kit.core.undo import UNDO_DIR_REL


def _patch_block(path: str, search: str, replace: str, *, sha: str | None = None) -> str:
    header = f"FILE: {path}" + (f" [sha:{sha}]" if sha else "")
    return (
        f"{header}\n"
        f"{SEARCH_START_MARKER}\n"
        f"{search}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{replace}\n"
        f"{SEARCH_END_MARKER}\n"
    )


def _write_block(path: str, content: str, *, directive: str = "WRITE") -> str:
    return (
        f"{directive}: {path}\n"
        f"{CONTENT_START_MARKER}\n"
        f"{content}\n"
        f"{CONTENT_END_MARKER}\n"
    )


def _list_snapshots(repo_root: Path) -> list[Path]:
    undo_root = repo_root / UNDO_DIR_REL
    if not undo_root.is_dir():
        return []
    return sorted(p for p in undo_root.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# apply_patch_text: edge cases and CLI orchestration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", ["", "   \n\t\n", "no patch markers here"])
def test_apply_empty_or_invalid_input_returns_1_and_no_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: str
):
    rc = apply_patch_text(payload, tmp_path)
    assert rc == 1
    assert capsys.readouterr().err
    assert _list_snapshots(tmp_path) == []


def test_apply_outgoing_prompt_returns_2_and_no_snapshot(tmp_path: Path):
    prompt = (
        "You are a Senior Python developer.\nOutput rules:\n"
        f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
    )
    assert apply_patch_text(prompt, tmp_path) == 2
    assert _list_snapshots(tmp_path) == []


def test_apply_rejects_missing_file_empty_search_ambiguous_and_not_found(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_text("dup\ndup\n", encoding="utf-8")

    assert apply_patch_text(_patch_block("missing.txt", "a", "b"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "", "x"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "dup", "x"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "absent", "x"), tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "dup\ndup\n"
    assert _list_snapshots(tmp_path) == []


def test_main_cli_errors_undo_and_stdin_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: None)
    assert main([]) == 1

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    assert main(["--undo", "--watch"]) == 1

    mixed = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\n" + _write_block("m.txt", "1", directive="NEW_FILE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(mixed))
    assert main([]) == 1

    monkeypatch.setattr(apply_mod, "_watch_loop", lambda *a, **k: 0)
    assert main(["--watch"]) == 0

    verify_calls: list[str | None] = []
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: verify_calls.append(cmd) or 0)

    patch = _write_block("hello.txt", "world", directive="NEW_FILE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert main(["--verify-cmd", "echo ok"]) == 0
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "world\n"
    assert verify_calls == ["echo ok"]

    assert main(["--undo", "--dry-run", "--verify"]) == 0
    assert verify_calls == ["echo ok"]

    assert main(["--undo", "--verify"]) == 0
    assert not (tmp_path / "hello.txt").exists()
    assert verify_calls == ["echo ok", None]


def test_apply_patch_errors_on_dir_non_utf8_and_forwards_allow_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "subdir").mkdir()
    bad_file = tmp_path / "bin.dat"
    bad_file.write_bytes(b"\xff\xfe\x00")

    dir_write = _write_block("subdir", "x", directive="WRITE")
    assert apply_mod.apply_patch_text(dir_write, tmp_path) == 1

    dir_patch = (
        "FILE: subdir\n"
        "<<<<<<< SEARCH\n"
        "a\n"
        "=======\n"
        "b\n"
        ">>>>>>> REPLACE\n"
    )
    assert apply_mod.apply_patch_text(dir_patch, tmp_path) == 1

    bin_write = _write_block("bin.dat", "text", directive="WRITE")
    assert apply_mod.apply_patch_text(bin_write, tmp_path, force_write=True) == 1

    bin_patch = (
        "FILE: bin.dat\n"
        "<<<<<<< SEARCH\n"
        "a\n"
        "=======\n"
        "b\n"
        ">>>>>>> REPLACE\n"
    )
    assert apply_mod.apply_patch_text(bin_patch, tmp_path) == 1

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    seen: list[bool] = []

    def fake_exec_req(payload: str, root: Path, **kwargs: object) -> tuple[int, str]:
        seen.append(bool(kwargs.get("allow_secrets")))
        return 0, "ok"

    monkeypatch.setattr(watcher_mod, "execute_request_text", fake_exec_req)
    req_payload = "<<<<<<< REQUEST\nREAD: foo.py\n>>>>>>> END\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(req_payload))
    assert main(["--allow-secrets"]) == 0
    assert seen == [True]


def test_main_auto_diff_flags_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    diff_calls: list[tuple[list[str], bool | None, bool, Path | None]] = []

    def fake_diff_main(
        argv: list[str] | None = None,
        *,
        include_untracked: bool | None = None,
        force_clipboard: bool = False,
        repo_root: Path | None = None,
    ) -> int:
        diff_calls.append((list(argv or []), include_untracked, force_clipboard, repo_root))
        return 0

    monkeypatch.setattr(apply_mod.diff_mod, "main", fake_diff_main)
    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 0)

    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig(auto_diff="review"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("a.txt", "1", directive="NEW_FILE")))
    assert main(["--diff"]) == 0
    assert diff_calls == []

    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig(auto_diff="agent"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("b.txt", "2", directive="NEW_FILE")))
    assert main(["--verify"]) == 0
    assert diff_calls == [(["--untracked", "--agent"], True, True, tmp_path)]

    diff_calls.clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("c.txt", "3", directive="NEW_FILE")))
    assert main(["--verify", "--no-diff"]) == 0
    assert diff_calls == []

    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("d.txt", "4", directive="NEW_FILE")))
    assert main(["--verify", "--diff", "commit"]) == 0
    assert diff_calls == [(["--untracked", "--commit"], True, True, tmp_path)]

    diff_calls.clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("e.txt", "5", directive="NEW_FILE")))
    assert main(["--verify", "--dry-run", "--diff"]) == 0
    assert main(["--undo", "--verify", "--diff"]) == 0
    assert diff_calls == []

    monkeypatch.setattr(watcher_mod, "run_verify", lambda root, cmd: 1)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("f.txt", "6", directive="NEW_FILE")))
    assert main(["--verify", "--diff"]) == 1
    assert diff_calls == []


def test_main_max_req_tokens_precedence_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    seen_budgets: list[int] = []

    def fake_handle_request(
        payload: str,
        repo_root: Path,
        *,
        max_req_tokens: int,
        allow_test: bool,
        allow_secrets: bool = False,
        force_clipboard: bool,
    ) -> tuple[int, str]:
        seen_budgets.append(max_req_tokens)
        return 0, "ok"

    monkeypatch.setattr(apply_mod, "_handle_request", fake_handle_request)
    req_payload = "<<<<<<< REQUEST\nREAD: foo.py\n>>>>>>> END\n"

    monkeypatch.setattr(
        apply_mod,
        "load_config",
        lambda root: AiKitConfig(max_tokens_ctx=28000, max_req_tokens=None),
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(req_payload))
    assert main([]) == 0

    monkeypatch.setattr(
        apply_mod,
        "load_config",
        lambda root: AiKitConfig(max_tokens_ctx=28000, max_req_tokens=20000),
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(req_payload))
    assert main([]) == 0

    monkeypatch.setattr(sys, "stdin", io.StringIO(req_payload))
    assert main(["--max-req-tokens", "32000"]) == 0

    assert seen_budgets == [28000, 20000, 32000]

    for bad_value in ("0", "-10", "abc"):
        with pytest.raises(SystemExit) as exc:
            main(["--max-req-tokens", bad_value])
        assert exc.value.code != 0


def test_main_full_verify_flag_forwards_to_run_once_and_watch_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())

    assert apply_mod.build_parser().parse_args(["--full-verify"]).full_verify is True

    invoke_full: list[bool] = []
    monkeypatch.setattr(
        apply_mod,
        "_invoke_verify",
        lambda root, cmd, *, allow_autofix=True, undo_snapshot=None, full_verify=False: (
            invoke_full.append(full_verify) or 0
        ),
    )

    p1 = _write_block("f1.txt", "1", directive="NEW_FILE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(p1))
    assert main(["--verify"]) == 0
    p2 = _write_block("f2.txt", "2", directive="NEW_FILE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(p2))
    assert main(["--full-verify"]) == 0
    assert invoke_full == [False, True]

    watch_full: list[bool] = []
    watch_ctx_runners: list[object] = []

    def fake_watch(
        repo_root: Path,
        args: object,
        verify_cmd: str | None,
        max_req_tokens: int,
        auto_diff_mode: str = "",
        *,
        auto_diff_runner: object = None,
        next_step_ctx_runner: object = None,
        full_verify: bool = False,
    ) -> int:
        watch_full.append(full_verify)
        watch_ctx_runners.append(next_step_ctx_runner)
        return 0

    monkeypatch.setattr(apply_mod, "_watch_loop", fake_watch)
    assert main(["--watch", "--full-verify"]) == 0
    assert watch_full == [True]
    assert watch_ctx_runners == [apply_mod._run_next_step_ctx]


def test_main_archive_flag_behaviour_and_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())

    # Missing .ai/current-task.md -> returns 1
    assert main(["--archive"]) == 1
    assert TASK_FILE_REL in capsys.readouterr().err

    task_file = tmp_path / TASK_FILE_REL
    map_file = tmp_path / MAP_FILE_REL
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_body = "# План\n- [x] Шаг 1\n"
    task_file.write_text(task_body, encoding="utf-8")
    map_file.write_text("# Map\n", encoding="utf-8")

    # Incompatible with --watch and --undo
    assert main(["--archive", "--watch"]) == 1
    assert main(["--archive", "--undo"]) == 1
    assert task_file.is_file()
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()

    # --dry-run does not move or clear anything
    assert main(["--archive", "--dry-run"]) == 0
    assert task_file.is_file()
    assert map_file.is_file()
    assert not (tmp_path / ARCHIVE_DIR_REL).exists()

    # Successful --archive
    capsys.readouterr()
    assert main(["--archive"]) == 0
    assert not task_file.exists()
    assert not map_file.exists()
    archived = list((tmp_path / ARCHIVE_DIR_REL).glob("*.md"))
    assert len(archived) == 1
    assert archived[0].read_text(encoding="utf-8") == task_body
    assert ".ai/archive/" in capsys.readouterr().out


def test_run_next_step_ctx_subprocess_fallback_and_no_ctx_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    tree = ast.parse(Path(apply_mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all("ai_kit.commands.ctx" not in alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "ai_kit.commands.ctx"

    calls: list[tuple[list[str], object, object, bool]] = []

    def fake_run(
        cmd: list[str], *, cwd: object = None, stdin: object = None, check: bool = False
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, cwd, stdin, check))
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(apply_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        apply_mod.shutil, "which", lambda name: "/bin/ai-ctx" if name == "ai-ctx" else None
    )
    assert apply_mod._run_next_step_ctx(tmp_path) == 0
    assert calls[-1] == (
        ["/bin/ai-ctx", "code", "--clipboard"],
        tmp_path,
        subprocess.DEVNULL,
        False,
    )

    monkeypatch.setattr(apply_mod.shutil, "which", lambda _name: None)
    assert apply_mod._run_next_step_ctx(tmp_path) == 0
    assert calls[-1] == (
        [sys.executable, "-m", "ai_kit.commands.ctx", "code", "--clipboard"],
        tmp_path,
        subprocess.DEVNULL,
        False,
    )

    monkeypatch.setattr(
        apply_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=2),
    )
    assert apply_mod._run_next_step_ctx(tmp_path) == 2
    assert "кодом 2" in capsys.readouterr().err

    def boom(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("missing executable")

    monkeypatch.setattr(apply_mod.subprocess, "run", boom)
    assert apply_mod._run_next_step_ctx(tmp_path) == 1
    assert "ai-ctx code" in capsys.readouterr().err


def test_run_once_calls_next_step_ctx_or_auto_diff_after_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    task_file = tmp_path / TASK_FILE_REL
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_text("# План\n- [ ] Шаг 1: `a.py`\n- [ ] Шаг 2: `b.py`\n", encoding="utf-8")

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda _root: AiKitConfig(auto_diff="review"))
    monkeypatch.setattr(watcher_mod, "run_verify", lambda _root, _cmd: 0)

    ctx_calls: list[Path] = []
    diff_calls: list[str] = []
    monkeypatch.setattr(apply_mod, "_run_next_step_ctx", lambda root: ctx_calls.append(root) or 0)
    monkeypatch.setattr(apply_mod, "_run_auto_diff", lambda _root, mode: diff_calls.append(mode) or 0)

    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("a.py", "x = 1")))
    assert main(["--verify", "--done"]) == 0
    assert ctx_calls == [tmp_path]
    assert diff_calls == []

    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("b.py", "y = 2")))
    assert main(["--verify", "--done"]) == 0
    assert ctx_calls == [tmp_path]
    assert diff_calls == ["review"]