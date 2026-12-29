from __future__ import annotations

import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.commands import run as run_mod
from ai_kit.core import secrets as secrets_mod
from ai_kit.core.config import AiKitConfig, RunConfig
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    PATCH_REJECT_MARKER,
    REQUEST_END_MARKER,
    REQUEST_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
)
from ai_kit.core.llm_client import ChatMessage
from ai_kit.core.task_plan import TASK_FILE_REL, load_task_plan


def _write_task(repo_root: Path, text: str) -> Path:
    path = repo_root / TASK_FILE_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_cfg(**run_overrides: object) -> AiKitConfig:
    run_cfg = RunConfig(
        backend="openai",
        model="gpt-4o-mini",
        **run_overrides,  # type: ignore[arg-type]
    )
    return AiKitConfig(run=run_cfg)


def _patch_block(path: str, search: str, replace: str) -> str:
    return (
        f"FILE: {path}\n"
        f"{SEARCH_START_MARKER}\n"
        f"{search}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{replace}\n"
        f"{SEARCH_END_MARKER}\n"
    )


def _write_block(path: str, content: str) -> str:
    return (
        f"WRITE: {path}\n"
        f"{CONTENT_START_MARKER}\n"
        f"{content}\n"
        f"{CONTENT_END_MARKER}\n"
    )


def _request_block(body: str) -> str:
    return f"{REQUEST_START_MARKER}\n{body}\n{REQUEST_END_MARKER}\n"


def test_pyproject_registers_ai_run_and_importlinter() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    scripts = data["project"]["scripts"]
    assert scripts["ai-run"] == "ai_kit.commands.run:main"

    contracts = data["tool"]["importlinter"]["contracts"]
    independence = next(c for c in contracts if c["type"] == "independence")
    assert "ai_kit.commands.run" in independence["modules"]


def test_run_full_multi_step_cycle_request_patch_verify_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(
        tmp_path,
        "# Plan\n- [ ] Step 1: create `hello.py`\n- [ ] Step 2: update `hello.py`\n",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg())
    monkeypatch.setattr(
        run_mod.shutil,
        "which",
        lambda name: "/usr/bin/ai-ctx" if name == "ai-ctx" else None,
    )

    ctx_envs: list[str | None] = []
    ctx_calls: list[list[str]] = []
    ctx_counter = 0

    def fake_subprocess_run(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        nonlocal ctx_counter
        ctx_counter += 1
        ctx_calls.append(cmd)
        env = kwargs.get("env")
        ctx_envs.append(env.get("AI_AGENT") if isinstance(env, dict) else None)
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        return subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout=f"Prompt for step {ctx_counter}\r\nOutput rules:\r\n",
            stderr="",
        )

    monkeypatch.setattr(run_mod.subprocess, "run", fake_subprocess_run)

    req_calls: list[tuple[str, bool, bool]] = []

    def fake_exec_req(
        text: str,
        root: Path,
        *,
        max_tokens: int | None = None,
        allow_test: bool = False,
        allow_secrets: bool = False,
    ) -> tuple[int, str]:
        assert root == tmp_path
        assert max_tokens is not None and max_tokens > 0
        req_calls.append((text, allow_test, allow_secrets))
        return 0, "### REQUEST Context (ai-kit)\r\nREAD ok\r\n"

    monkeypatch.setattr(run_mod, "execute_request_text", fake_exec_req)

    verify_calls: list[tuple[Path | None, int]] = []

    def fake_verify(
        root: Path,
        verify_cmd: str | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_attempt: int = 0,
        prev_fail_counts: dict[str, int] | None = None,
        out_fail_sig: list[str] | None = None,
    ) -> tuple[int, bool, str]:
        assert root == tmp_path
        assert allow_autofix is True
        verify_calls.append((undo_snapshot, verify_attempt))
        return 0, True, ""

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    conversations: list[list[ChatMessage]] = []
    replies = [
        _request_block("SIG: hello.py"),
        _write_block("hello.py", "def greet() -> str:\n    return 'hi'"),
        _patch_block("hello.py", "return 'hi'", "return 'hello'").replace("\n", "\r\n"),
    ]

    def fake_send_chat_turn(
        cfg: RunConfig,
        messages: list[ChatMessage],
        *,
        cwd: Path | None = None,
        env: object = None,
    ) -> str:
        assert cwd == tmp_path
        assert cfg.backend == "openai"
        conversations.append(list(messages))
        return replies.pop(0)

    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send_chat_turn)

    rc = run_mod.main([])
    assert rc == 0
    assert replies == []

    # ai-ctx called once per step with AI_AGENT=1 and --stdout
    assert ctx_calls == [
        ["/usr/bin/ai-ctx", "code", "--stdout"],
        ["/usr/bin/ai-ctx", "code", "--stdout"],
    ]
    assert ctx_envs == ["1", "1"]

    # Step 1 had REQUEST -> response -> PATCH; Step 2 started with fresh conversation
    assert len(conversations) == 3
    assert len(conversations[0]) == 1
    assert conversations[0][0].content == "Prompt for step 1\nOutput rules:\n"
    assert len(conversations[1]) == 3
    assert conversations[1][2].content == "### REQUEST Context (ai-kit)\nREAD ok\n"
    assert len(conversations[2]) == 1
    assert conversations[2][0].content == "Prompt for step 2\nOutput rules:\n"

    # allow_test defaults to False
    assert len(req_calls) == 1
    assert req_calls[0][1] is False
    assert req_calls[0][2] is False

    # Files written & CRLF normalized in patches, verify called twice with snapshots
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == (
        "def greet() -> str:\n    return 'hello'\n"
    )
    assert len(verify_calls) == 2
    assert all(snap is not None for snap, _ in verify_calls)

    plan = load_task_plan(tmp_path)
    assert plan is not None and plan.is_completed

    out = capsys.readouterr().out
    assert "ai-diff -N" in out


def test_run_stops_after_two_consecutive_verify_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg())
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "step 1 prompt"),
    )

    attempts: list[int] = []

    def fake_verify(
        root: Path,
        verify_cmd: str | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_attempt: int = 0,
        prev_fail_counts: dict[str, int] | None = None,
        out_fail_sig: list[str] | None = None,
    ) -> tuple[int, bool, str]:
        attempts.append(verify_attempt)
        return 1, False, f"AssertionError attempt {verify_attempt}"

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    patches = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _patch_block("a.py", "x = 2", "x = 3"),
        _patch_block("a.py", "x = 3", "x = 4"),
    ]
    seen_msgs: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> str:
        seen_msgs.append(list(msgs))
        return patches.pop(0)

    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send)

    rc = run_mod.main([])
    assert rc == 1
    assert attempts == [1, 2]
    assert len(seen_msgs) == 2
    assert "AssertionError attempt 1" in seen_msgs[1][-1].content
    assert "2 раза подряд" in capsys.readouterr().err

    plan = load_task_plan(tmp_path)
    assert plan is not None and not plan.is_completed


def test_run_stops_on_secrets_and_allows_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(secrets_mod.shutil, "which", lambda _exe: None)

    aws_secret = "AKIA" + "0123456789ABCDEF"
    gh_secret = "ghp_" + "a1B2c3" * 6

    # 1. Secret in initial ai-ctx prompt blocks before LLM call
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, f"token = {aws_secret}"),
    )
    llm_called = False

    def fail_if_called(*_a: object, **_k: object) -> str:
        nonlocal llm_called
        llm_called = True
        return ""

    monkeypatch.setattr(run_mod, "send_chat_turn", fail_if_called)
    assert run_mod.main([]) == 2
    assert llm_called is False

    # 2. Secret in execute_request_text output blocks before sending back to LLM
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **kw: (0, gh_secret) if not kw["allow_secrets"] else (0, "ok"),
    )
    turns = 0

    def fake_send(_cfg: RunConfig, _msgs: list[ChatMessage], **_kw: object) -> str:
        nonlocal turns
        turns += 1
        if turns == 1:
            return _request_block("READ: a.py")
        return _patch_block("a.py", "x = 1", "x = 2")

    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send)
    assert run_mod.main([]) == 2
    assert turns == 1

    # 3. Secret in verify feedback blocks before sending back to LLM
    monkeypatch.setattr(
        run_mod,
        "load_config",
        lambda _root: _make_cfg(verify=True),
    )
    monkeypatch.setattr(
        run_mod,
        "run_verify_headless",
        lambda *_a, **_k: (1, False, f"leaked={gh_secret}"),
    )
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn",
        lambda *_a, **_k: _patch_block("a.py", "x = 1", "x = 2"),
    )
    assert run_mod.main([]) == 2

    # 4. With --allow-secrets it proceeds and completes
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    turns = 0
    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send)
    assert run_mod.main(["--allow-secrets"]) == 0
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 2\n"


def test_run_stops_on_max_turns_and_max_total_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: `a.py`\n- [ ] Step 2: `b.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    call_count = 0

    def always_request(*_a: object, **_k: object) -> str:
        nonlocal call_count
        call_count += 1
        return _request_block("SIG: a.py")

    monkeypatch.setattr(run_mod, "send_chat_turn", always_request)
    assert run_mod.main(["--max-turns", "2"]) == 1
    assert call_count == 2

    # --max-total-turns across steps
    replies = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _request_block("SIG: b.py"),
    ]
    monkeypatch.setattr(run_mod, "send_chat_turn", lambda *_a, **_k: replies.pop(0))
    assert run_mod.main(["--max-total-turns", "1"]) == 1
    assert len(replies) == 1


def test_run_passes_allow_test_and_cli_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("CUSTOM_KEY", "sk-custom-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: AiKitConfig())
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )

    allow_test_seen: list[bool] = []

    def fake_req(
        _text: str,
        _root: Path,
        *,
        max_tokens: int | None = None,
        allow_test: bool = False,
        allow_secrets: bool = False,
    ) -> tuple[int, str]:
        allow_test_seen.append(allow_test)
        assert max_tokens == 1500
        return 0, "ok"

    monkeypatch.setattr(run_mod, "execute_request_text", fake_req)
    monkeypatch.setattr(
        run_mod,
        "run_verify_headless",
        lambda *_a, **_k: pytest.fail("verify must be skipped with --no-verify"),
    )

    seen_cfgs: list[RunConfig] = []
    replies = [
        _request_block("TEST: all"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]

    def fake_send(cfg: RunConfig, _msgs: list[ChatMessage], **_kw: object) -> str:
        seen_cfgs.append(cfg)
        return replies.pop(0)

    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send)

    rc = run_mod.main(
        [
            "--backend",
            "openai",
            "--model",
            "gpt-4o",
            "--api-key-env",
            "CUSTOM_KEY",
            "--max-req-tokens",
            "1500",
            "--no-verify",
            "--allow-test",
        ]
    )
    assert rc == 0
    assert allow_test_seen == [True]
    assert seen_cfgs[0].verify is False
    assert seen_cfgs[0].model == "gpt-4o"


def test_run_dry_run_is_offline_and_validates_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg())
    monkeypatch.setattr(secrets_mod.shutil, "which", lambda _exe: None)
    monkeypatch.setattr(
        run_mod.shutil,
        "which",
        lambda name: "/usr/bin/ai-ctx" if name == "ai-ctx" else None,
    )

    def fake_ctx_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        assert isinstance(env, dict) and env.get("AI_AGENT") == "1"
        return subprocess.CompletedProcess(cmd, 0, stdout="clean context", stderr="")

    monkeypatch.setattr(run_mod.subprocess, "run", fake_ctx_run)
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn",
        lambda *_a, **_k: pytest.fail("send_chat_turn must not be called in --dry-run"),
    )

    assert run_mod.main(["--dry-run"]) == 0
    assert "Dry-run OK" in capsys.readouterr().out
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 1\n"

    # Dry-run fails on secret in ai-ctx output
    aws_secret = "AKIA" + "0123456789ABCDEF"
    monkeypatch.setattr(
        run_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=aws_secret, stderr=""),
    )
    assert run_mod.main(["--dry-run"]) == 2

    # Dry-run fails on missing API key
    monkeypatch.delenv("OPENAI_API_KEY")
    assert run_mod.main(["--dry-run"]) == 1


def test_run_edge_cases_empty_plan_mixed_empty_llm_crlf_and_diff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")

    # 1. Missing or empty .ai/current-task.md
    assert run_mod.main([]) == 1
    _write_task(tmp_path, "   \n")
    assert run_mod.main([]) == 1
    _write_task(tmp_path, "# Plan without checkboxes\nJust text\n")
    assert run_mod.main([]) == 1

    # 2. Already completed plan returns 0 without LLM calls
    _write_task(tmp_path, "# Plan\n- [x] Done step\n")
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn",
        lambda *_a, **_k: pytest.fail("should not call LLM on completed plan"),
    )
    assert run_mod.main([]) == 0

    # 3. Missing ai-ctx subprocess OSError
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    def boom_subproc(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise OSError("ai-ctx missing")

    monkeypatch.setattr(run_mod.subprocess, "run", boom_subproc)
    assert run_mod.main([]) == 1

    # 4. Empty LLM response stops with 1
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "prompt\r\n"),
    )
    monkeypatch.setattr(run_mod, "send_chat_turn", lambda *_a, **_k: "  \r\n ")
    assert run_mod.main([]) == 1

    # 5. Mixed LLM response (REQUEST + FILE/WRITE) is rejected, then recovers
    mixed = _request_block("SIG: a.py") + "\r\n" + _patch_block("a.py", "x = 1", "x = 2")
    fixed = _patch_block("a.py", "x = 1", "x = 2").replace("\n", "\r\n")
    seen_feedbacks: list[str] = []
    replies = [mixed, fixed]

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> str:
        if len(msgs) > 1:
            seen_feedbacks.append(msgs[-1].content)
        return replies.pop(0)

    monkeypatch.setattr(run_mod, "send_chat_turn", fake_send)
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: pytest.fail("REQUEST must not execute on mixed response"),
    )

    diff_cmds: list[list[str]] = []
    monkeypatch.setattr(
        run_mod.shutil,
        "which",
        lambda name: "/usr/bin/ai-diff" if name == "ai-diff" else None,
    )

    def fake_diff_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        diff_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_mod.subprocess, "run", fake_diff_run)

    assert run_mod.main(["--diff"]) == 0
    assert len(seen_feedbacks) == 1
    assert PATCH_REJECT_MARKER in seen_feedbacks[0]
    assert "Смешанный ответ" in seen_feedbacks[0]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert diff_cmds == [["/usr/bin/ai-diff", "-N"]]


def test_run_missing_cli_runner_binary_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: `a.py`\n")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(
        run_mod,
        "load_config",
        lambda _root: AiKitConfig(run=RunConfig(backend="cli", cli_cmd="nonexistent-agent")),
    )
    monkeypatch.setattr(sys.modules["ai_kit.core.llm_client"].shutil, "which", lambda _exe: None)
    assert run_mod.main(["--dry-run"]) == 1


@pytest.mark.parametrize(
    ("cli_args", "cfg", "expected"),
    [
        (
            ["--verify-cmd", "echo cli"],
            AiKitConfig(
                verify_cmd="echo global",
                verify_cmds=["global-lint"],
                run=RunConfig(
                    backend="openai",
                    model="gpt-4o-mini",
                    verify_cmd="echo run",
                    verify_cmds=["run-pytest", "run-ruff"],
                ),
            ),
            "echo cli",
        ),
        (
            [],
            AiKitConfig(
                verify_cmd="echo global",
                verify_cmds=["global-lint"],
                run=RunConfig(
                    backend="openai",
                    model="gpt-4o-mini",
                    verify_cmd="echo run",
                    verify_cmds=["run-pytest", "run-ruff"],
                ),
            ),
            ["run-pytest", "run-ruff"],
        ),
        (
            [],
            AiKitConfig(
                verify_cmd="echo global",
                verify_cmds=["global-lint"],
                run=RunConfig(
                    backend="openai",
                    model="gpt-4o-mini",
                    verify_cmd="echo run",
                ),
            ),
            "echo run",
        ),
        (
            [],
            AiKitConfig(
                verify_cmd="echo global",
                verify_cmds=["global-pytest", "global-ruff"],
                run=RunConfig(backend="openai", model="gpt-4o-mini"),
            ),
            ["global-pytest", "global-ruff"],
        ),
        (
            [],
            AiKitConfig(
                verify_cmd="echo global",
                run=RunConfig(backend="openai", model="gpt-4o-mini"),
            ),
            "echo global",
        ),
        (
            [],
            AiKitConfig(run=RunConfig(backend="openai", model="gpt-4o-mini")),
            None,
        ),
    ],
)
def test_run_verify_cmd_priority_forwarded_to_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    cfg: AiKitConfig,
    expected: str | list[str] | None,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: cfg)
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn",
        lambda *_a, **_k: _patch_block("a.py", "x = 1", "x = 2"),
    )

    seen_verify_cmds: list[str | Sequence[str] | None] = []

    def fake_verify(
        root: Path,
        verify_cmd: str | Sequence[str] | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_attempt: int = 0,
        prev_fail_counts: dict[str, int] | None = None,
        out_fail_sig: list[str] | None = None,
    ) -> tuple[int, bool, str]:
        assert root == tmp_path
        seen_verify_cmds.append(verify_cmd)
        return 0, True, ""

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    assert run_mod.main(cli_args) == 0
    assert seen_verify_cmds == [expected]


def test_run_verify_different_signatures_do_not_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg())
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "step 1 prompt"),
    )

    outcomes: list[tuple[int, str]] = [
        (1, "pytest:test_a"),
        (1, "ruff:E501"),
        (1, "mypy:arg-type"),
        (0, ""),
    ]
    attempts: list[int] = []
    seen_counts: list[dict[str, int]] = []

    def fake_verify(
        root: Path,
        verify_cmd: str | Sequence[str] | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_attempt: int = 0,
        prev_fail_counts: dict[str, int] | None = None,
        out_fail_sig: list[str] | None = None,
    ) -> tuple[int, bool, str]:
        assert prev_fail_counts is not None
        assert out_fail_sig is not None
        attempts.append(verify_attempt)
        seen_counts.append(dict(prev_fail_counts))
        rc, sig = outcomes.pop(0)
        if sig:
            out_fail_sig.append(sig)
            return rc, False, f"Failure {sig}"
        return rc, True, ""

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    patches = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _patch_block("a.py", "x = 2", "x = 3"),
        _patch_block("a.py", "x = 3", "x = 4"),
        _patch_block("a.py", "x = 4", "x = 5"),
    ]
    monkeypatch.setattr(run_mod, "send_chat_turn", lambda *_a, **_k: patches.pop(0))

    assert run_mod.main([]) == 0
    assert attempts == [1, 2, 3, 4]
    assert seen_counts == [
        {},
        {"pytest:test_a": 1},
        {"pytest:test_a": 1, "ruff:E501": 1},
        {"pytest:test_a": 1, "ruff:E501": 1, "mypy:arg-type": 1},
    ]
    assert patches == []
    plan = load_task_plan(tmp_path)
    assert plan is not None and plan.is_completed


def test_run_verify_ping_pong_signature_stops_on_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg())
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "step 1 prompt"),
    )

    sigs = ["pytest:test_a", "ruff:E501", "pytest:test_a", "ruff:E501"]
    attempts: list[int] = []
    seen_counts: list[dict[str, int]] = []

    def fake_verify(
        root: Path,
        verify_cmd: str | Sequence[str] | None,
        *,
        allow_autofix: bool = True,
        undo_snapshot: Path | None = None,
        full_verify: bool = False,
        verify_attempt: int = 0,
        prev_fail_counts: dict[str, int] | None = None,
        out_fail_sig: list[str] | None = None,
    ) -> tuple[int, bool, str]:
        assert prev_fail_counts is not None
        assert out_fail_sig is not None
        attempts.append(verify_attempt)
        seen_counts.append(dict(prev_fail_counts))
        sig = sigs.pop(0)
        out_fail_sig.append(sig)
        return 1, False, f"Failure {sig}"

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    patches = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _patch_block("a.py", "x = 2", "x = 3"),
        _patch_block("a.py", "x = 3", "x = 4"),
        _patch_block("a.py", "x = 4", "x = 5"),
    ]
    monkeypatch.setattr(run_mod, "send_chat_turn", lambda *_a, **_k: patches.pop(0))

    assert run_mod.main([]) == 1
    assert attempts == [1, 2, 3]
    assert seen_counts == [
        {},
        {"pytest:test_a": 1},
        {"pytest:test_a": 1, "ruff:E501": 1},
    ]
    assert len(patches) == 1
    assert "2 раза подряд" in capsys.readouterr().err
    plan = load_task_plan(tmp_path)
    assert plan is not None and not plan.is_completed


@pytest.mark.parametrize(
    ("cli_args", "cfg", "expected"),
    [
        (
            ["--verify", "--verify-cmd", "echo cli"],
            AiKitConfig(verify_cmd="echo global", verify_cmds=["pytest", "ruff check"]),
            "echo cli",
        ),
        (
            ["--verify"],
            AiKitConfig(verify_cmd="echo global", verify_cmds=["pytest", "ruff check"]),
            ["pytest", "ruff check"],
        ),
        (
            ["--verify"],
            AiKitConfig(verify_cmd="echo global"),
            "echo global",
        ),
        (
            ["--verify"],
            AiKitConfig(),
            None,
        ),
    ],
)
def test_apply_verify_cmd_priority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    cfg: AiKitConfig,
    expected: str | list[str] | None,
) -> None:
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda _root: cfg)

    seen_verify_cmds: list[str | Sequence[str] | None] = []

    def fake_run_once(
        root: Path,
        _args: object,
        verify_cmd: str | Sequence[str] | None,
        _max_req_tokens: int,
        _auto_diff_mode: str,
        **_kwargs: object,
    ) -> int:
        assert root == tmp_path
        seen_verify_cmds.append(verify_cmd)
        return 0

    monkeypatch.setattr(apply_mod, "_run_once", fake_run_once)

    assert apply_mod.main(cli_args) == 0
    assert seen_verify_cmds == [expected]
