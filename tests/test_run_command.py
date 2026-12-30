from __future__ import annotations

import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.commands import run as run_mod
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
from ai_kit.core.foundation import secrets as secrets_mod
from ai_kit.core.llm_client import ChatMessage, LlmClientError, LlmTurnResult, LlmUsage
from ai_kit.core.task_plan import TASK_FILE_REL, load_task_plan
from ai_kit.core.telemetry import (
    TELEMETRY_FILE_REL,
    format_telemetry_stats,
    load_telemetry_events,
    summarize_telemetry,
)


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


def _turn_result(
    text: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    estimated: bool = False,
    finish_reason: str = "",
    duration_ms: int = 0,
) -> LlmTurnResult:
    return LlmTurnResult(
        text=text,
        usage=LlmUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            estimated=estimated,
        ),
        finish_reason=finish_reason,
        duration_ms=duration_ms,
    )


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

    results = [
        _turn_result(replies[0], input_tokens=100, output_tokens=20, duration_ms=400),
        _turn_result(
            replies[1],
            input_tokens=150,
            output_tokens=60,
            thought_tokens=25,
            duration_ms=1100,
        ),
        _turn_result(replies[2], input_tokens=120, output_tokens=40, duration_ms=500),
    ]

    def fake_send_chat_turn_result(
        cfg: RunConfig,
        messages: list[ChatMessage],
        *,
        cwd: Path | None = None,
        env: object = None,
    ) -> LlmTurnResult:
        assert cwd == tmp_path
        assert cfg.backend == "openai"
        conversations.append(list(messages))
        return results.pop(0)

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send_chat_turn_result)

    rc = run_mod.main([])
    assert rc == 0
    assert results == []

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
    assert "[1/8]" in out
    assert "REQUEST[SIG:hello.py]" in out
    assert "PATCH -> verify PASS" in out
    assert "in=150 out=60 (th=25)" in out
    assert "1.1s" in out
    assert "Итог шага 1/2: ходы=2, in=250 out=80 (th=25), 1.5s" in out
    assert "Итог шага 2/2: ходы=1, in=120 out=40, 0.5s" in out
    assert "Выполнено шагов: 2 (ходы=3, in=370 out=120 (th=25), 2.0s)" in out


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
        if out_fail_sig is not None:
            out_fail_sig.append("pytest:test_a")
        return 1, False, f"AssertionError attempt {verify_attempt}"

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)

    patches = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _patch_block("a.py", "x = 2", "x = 3"),
        _patch_block("a.py", "x = 3", "x = 4"),
    ]
    seen_msgs: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        seen_msgs.append(list(msgs))
        return _turn_result(
            patches.pop(0),
            input_tokens=50,
            output_tokens=15,
            duration_ms=300,
        )

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    rc = run_mod.main([])
    assert rc == 1
    assert attempts == [1, 2]
    assert len(seen_msgs) == 2
    assert "AssertionError attempt 1" in seen_msgs[1][-1].content
    captured = capsys.readouterr()
    assert "PATCH -> verify FAIL" in captured.out
    assert "Итог шага 1/1 (остановка, rc=1): ходы=2, verify-провалов=2" in captured.out
    assert "2 раза подряд" in captured.err
    assert (
        "Остановка ai-run (код 1). Выполнено шагов: 0 (ходы=2, verify-провалов=2"
        in captured.err
    )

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

    def fail_if_called(*_a: object, **_k: object) -> LlmTurnResult:
        nonlocal llm_called
        llm_called = True
        return _turn_result("")

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fail_if_called)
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

    def fake_send(_cfg: RunConfig, _msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        nonlocal turns
        turns += 1
        if turns == 1:
            return _turn_result(_request_block("READ: a.py"))
        return _turn_result(_patch_block("a.py", "x = 1", "x = 2"))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)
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
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(_patch_block("a.py", "x = 1", "x = 2")),
    )
    assert run_mod.main([]) == 2

    # 4. With --allow-secrets it proceeds and completes
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    turns = 0
    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)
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

    def always_request(*_a: object, **_k: object) -> LlmTurnResult:
        nonlocal call_count
        call_count += 1
        return _turn_result(_request_block("SIG: a.py"))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", always_request)
    assert run_mod.main(["--max-turns", "2"]) == 1
    assert call_count == 2

    # --max-total-turns across steps
    replies = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _request_block("SIG: b.py"),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(replies.pop(0)),
    )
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

    def fake_send(cfg: RunConfig, _msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        seen_cfgs.append(cfg)
        return _turn_result(replies.pop(0))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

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
        "send_chat_turn_result",
        lambda *_a, **_k: pytest.fail("send_chat_turn_result must not be called in --dry-run"),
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
        "send_chat_turn_result",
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
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result("  \r\n "),
    )
    assert run_mod.main([]) == 1

    # 5. Mixed LLM response (REQUEST + FILE/WRITE) is rejected, then recovers
    mixed = _request_block("SIG: a.py") + "\r\n" + _patch_block("a.py", "x = 1", "x = 2")
    fixed = _patch_block("a.py", "x = 1", "x = 2").replace("\n", "\r\n")
    seen_feedbacks: list[str] = []
    replies = [mixed, fixed]

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        if len(msgs) > 1:
            seen_feedbacks.append(msgs[-1].content)
        return _turn_result(replies.pop(0))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)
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
    assert "FILE:/WRITE:/MOVE:/DELETE:" in seen_feedbacks[0]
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
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(_patch_block("a.py", "x = 1", "x = 2")),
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
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(patches.pop(0)),
    )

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
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(patches.pop(0)),
    )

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


def test_run_live_status_labels_estimated_tokens_and_finish_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "123456789"),
    )
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    many_ops_req = _request_block(
        "READ: a.py\nSIG: b.py\nGLOB: *.py\nGREP: foo | src\nREAD: c.py\nSIG: d.py"
    )
    results = [
        _turn_result(
            many_ops_req,
            input_tokens=10,
            output_tokens=20,
            thought_tokens=5,
            estimated=True,
            finish_reason="MAX_TOKENS",
            duration_ms=200,
        ),
        _turn_result(
            "just prose without payload",
            input_tokens=30,
            output_tokens=10,
            finish_reason="refusal",
            duration_ms=100,
        ),
        _turn_result(
            _patch_block("a.py", "missing = 999", "x = 2"),
            input_tokens=40,
            output_tokens=15,
            finish_reason="length",
            duration_ms=200,
        ),
        _turn_result(
            _request_block("SIG: a.py") + "\n" + _patch_block("a.py", "x = 1", "x = 2"),
            input_tokens=50,
            output_tokens=15,
            duration_ms=200,
        ),
        _turn_result(
            _patch_block("a.py", "x = 1", "x = 2"),
            input_tokens=60,
            output_tokens=20,
            duration_ms=300,
        ),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: results.pop(0),
    )

    rc = run_mod.main([])
    assert rc == 0
    assert results == []

    out = capsys.readouterr().out
    assert (
        "[1/8] ctx=~3 (1 msg) | REQUEST[READ:a.py, SIG:b.py, GLOB:*.py, GREP:foo +2] "
        "| in=~10 out=~20 (th=~5) | [TRUNCATED:MAX_TOKENS] | 0.2s"
    ) in out
    assert "[2/8]" in out and "| NO_PAYLOAD | in=30 out=10 | [REFUSAL] | 0.1s" in out
    assert "[3/8]" in out and "| REJECT | in=40 out=15 | [TRUNCATED:length] | 0.2s" in out
    assert "[4/8]" in out and "| MIXED | in=50 out=15 | 0.2s" in out
    assert "[5/8]" in out and "| PATCH | in=60 out=20 | 0.3s" in out
    assert "Итог шага 1/1: ходы=5, in=~190 out=~80 (th=~5), 1.0s" in out
    assert "Выполнено шагов: 1 (ходы=5, in=~190 out=~80 (th=~5), 1.0s)" in out


def test_run_live_status_on_llm_error_prints_step_and_session_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "123456"),
    )

    def boom(*_a: object, **_k: object) -> LlmTurnResult:
        raise LlmClientError("network timeout")

    monkeypatch.setattr(run_mod, "send_chat_turn_result", boom)

    assert run_mod.main([]) == 1
    captured = capsys.readouterr()
    assert "[1/8] ctx=~2 (1 msg) | ERROR" in captured.out
    assert "Итог шага 1/1 (остановка, rc=1): ходы=1, in=0 out=0, 0.0s" in captured.out
    assert "network timeout" in captured.err
    assert (
        "Остановка ai-run (код 1). Выполнено шагов: 0 (ходы=1, in=0 out=0, 0.0s)."
        in captured.err
    )


def test_run_writes_last_run_log_overwrites_and_records_telemetry_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    log_path = tmp_path / run_mod.LAST_RUN_LOG_REL
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("STALE PREVIOUS SESSION\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=True))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "INITIAL CONTEXT LINE\r\nSECRET_FREE_MARKER"),
    )
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (0, "REQUEST RESPONSE BODY\r\n"),
    )

    verify_outcomes = [(1, False, "pytest failure details"), (0, True, "")]
    monkeypatch.setattr(
        run_mod,
        "run_verify_headless",
        lambda *_a, **_k: verify_outcomes.pop(0),
    )

    results = [
        _turn_result(
            _request_block("SIG: a.py"),
            input_tokens=100,
            output_tokens=20,
            duration_ms=250,
        ),
        _turn_result(
            _patch_block("a.py", "x = 1", "x = 2"),
            input_tokens=120,
            output_tokens=30,
            thought_tokens=10,
            estimated=True,
            duration_ms=500,
        ),
        _turn_result(
            _patch_block("a.py", "x = 2", "x = 3"),
            input_tokens=140,
            output_tokens=40,
            duration_ms=250,
        ),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: results.pop(0),
    )

    assert run_mod.main([]) == 0

    out = capsys.readouterr().out
    assert "INITIAL CONTEXT LINE" not in out
    assert "REQUEST RESPONSE BODY" not in out

    raw_bytes = log_path.read_bytes()
    assert b"\r" not in raw_bytes
    log_text = raw_bytes.decode("utf-8")
    assert "STALE PREVIOUS SESSION" not in log_text
    assert "=== ai-run session " in log_text
    assert "=== Step 1/1: Step 1: edit `a.py` ===" in log_text
    assert "INITIAL CONTEXT LINE\nSECRET_FREE_MARKER" in log_text
    assert "REQUEST RESPONSE BODY" in log_text
    assert "pytest failure details" in log_text
    assert "OUTCOME: REQUEST[SIG:a.py]" in log_text
    assert "OUTCOME: PATCH -> verify FAIL" in log_text
    assert "OUTCOME: PATCH -> verify PASS" in log_text
    assert "stop_reason=completed" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "run"
    assert ev["rc"] == 0
    assert ev["status"] == "ok"
    assert ev["backend"] == "openai"
    assert ev["model"] == "gpt-4o-mini"
    assert ev["steps_completed"] == 1
    assert ev["turns"] == 3
    assert ev["verify_fails"] == 1
    assert ev["input_tokens"] == 360
    assert ev["output_tokens"] == 90
    assert ev["thought_tokens"] == 10
    assert ev["tokens_estimated"] is True
    assert ev["duration_ms"] == 1000
    assert ev["stop_reason"] == "completed"

    raw_telemetry = (tmp_path / TELEMETRY_FILE_REL).read_text(encoding="utf-8")
    assert "INITIAL CONTEXT LINE" not in raw_telemetry
    assert "REQUEST RESPONSE BODY" not in raw_telemetry
    assert "pytest failure details" not in raw_telemetry

    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.run_count == 1
    assert summary.run_ok == 1
    assert summary.run_failed == 0
    assert summary.corrupt_lines == 0


def test_run_verbose_echoes_full_dialog_to_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "VERBOSE_PROMPT_TEXT"),
    )
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (0, "VERBOSE_REQUEST_REPLY"),
    )

    results = [
        _turn_result(_request_block("READ: a.py"), input_tokens=10, output_tokens=5),
        _turn_result(_patch_block("a.py", "x = 1", "x = 2"), input_tokens=20, output_tokens=10),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: results.pop(0),
    )

    assert run_mod.main(["-v"]) == 0
    out = capsys.readouterr().out
    assert "=== ai-run session " in out
    assert "VERBOSE_PROMPT_TEXT" in out
    assert "VERBOSE_REQUEST_REPLY" in out
    assert "READ: a.py" in out
    assert "x = 2" in out
    assert "REQUEST[READ:a.py]" in out
    assert "PATCH" in out


def test_run_last_run_log_best_effort_on_symlink_outside_and_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.log"
    outside.write_text("KEEP ME\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: repo)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )

    # 1. Symlink .ai/last-run.log pointing outside repo must not be written to
    _write_task(repo, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    link_path = repo / run_mod.LAST_RUN_LOG_REL
    try:
        link_path.symlink_to(outside)
    except OSError:
        symlink_supported = False
    else:
        symlink_supported = True

    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(_patch_block("a.py", "x = 1", "x = 2")),
    )
    if symlink_supported:
        assert run_mod.main([]) == 0
        assert outside.read_text(encoding="utf-8") == "KEEP ME\n"
        assert "запись лога отключена" in capsys.readouterr().err
        link_path.unlink()

    # 2. safe_resolve_repo_path returning None (outside path) disables log without crashing
    _write_task(repo, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_mod, "safe_resolve_repo_path", lambda *_a, **_k: None)
    assert run_mod.main([]) == 0
    assert "запись лога отключена" in capsys.readouterr().err

    # 3. Directory at .ai/last-run.log triggers best-effort warning without crashing
    monkeypatch.undo()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: repo)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(_patch_block("a.py", "x = 1", "x = 2")),
    )
    _write_task(repo, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    link_path.mkdir(parents=True, exist_ok=True)
    assert run_mod.main([]) == 0
    assert "директорией" in capsys.readouterr().err


def test_run_dry_run_skips_log_and_telemetry_and_abort_records_stop_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "clean context"),
    )

    assert run_mod.main(["--dry-run"]) == 0
    assert not (tmp_path / run_mod.LAST_RUN_LOG_REL).exists()
    assert not (tmp_path / TELEMETRY_FILE_REL).exists()

    def boom(*_a: object, **_k: object) -> LlmTurnResult:
        raise LlmClientError("timeout")

    monkeypatch.setattr(run_mod, "send_chat_turn_result", boom)
    assert run_mod.main([]) == 1

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "ERROR: llm_error" in log_text
    assert "stop_reason=llm_error" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert len(events) == 1
    assert events[0]["event"] == "run"
    assert events[0]["rc"] == 1
    assert events[0]["status"] == "fail"
    assert events[0]["stop_reason"] == "llm_error"
    assert events[0]["turns"] == 1
    assert events[0]["steps_completed"] == 0


def test_run_verify_fallback_keys_distinguish_different_errors_and_stop_on_repeat(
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

    outcomes = [
        (1, "\n---\nError A: foo\nmore details"),
        (1, "Error B: bar"),
        (1, "   \n==="),
        (2, ""),
        (0, ""),
    ]
    attempts: list[int] = []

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
        attempts.append(verify_attempt)
        rc, fb = outcomes.pop(0)
        return rc, rc == 0, fb

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)
    patches = [_patch_block("a.py", f"x = {i}", f"x = {i + 1}") for i in range(1, 6)]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(patches.pop(0)),
    )

    assert run_mod.main([]) == 0
    assert attempts == [1, 2, 3, 4, 5]
    assert outcomes == []

    # Repeated unrecognized error without out_fail_sig still stops at attempt 2
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    repeat_outcomes = [
        (1, "  Unrecognized   boom  \nline 2"),
        (1, "Unrecognized boom\nline 9"),
    ]
    monkeypatch.setattr(
        run_mod,
        "run_verify_headless",
        lambda *_a, **_k: (repeat_outcomes.pop(0)[0], False, "  Unrecognized   boom  "),
    )
    repeat_patches = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _patch_block("a.py", "x = 2", "x = 3"),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(repeat_patches.pop(0)),
    )

    capsys.readouterr()
    assert run_mod.main([]) == 1
    err = capsys.readouterr().err
    assert "fallback:Unrecognized boom" in err
    assert "2/2" in err
    events, _ = load_telemetry_events(tmp_path)
    assert events[-1]["stop_reason"] == "verify_failed"


def test_run_verify_max_attempts_cli_validation_and_total_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_zero:
        run_mod.build_parser().parse_args(["--max-verify-attempts", "0"])
    assert exc_zero.value.code == 2

    with pytest.raises(SystemExit) as exc_neg:
        run_mod.build_parser().parse_args(["--max-verify-attempts", "-2"])
    assert exc_neg.value.code == 2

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
    monkeypatch.setattr(run_mod, "run_git", lambda _root, _args: "M a.py")

    sigs = ["sig1", "sig2", "sig3", "sig4"]
    attempts: list[int] = []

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
        attempts.append(verify_attempt)
        if out_fail_sig is not None:
            out_fail_sig.append(sigs.pop(0))
        return 1, False, f"fail #{verify_attempt}"

    monkeypatch.setattr(run_mod, "run_verify_headless", fake_verify)
    patches = [_patch_block("a.py", f"x = {i}", f"x = {i + 1}") for i in range(1, 5)]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(patches.pop(0)),
    )

    assert run_mod.main(["--max-verify-attempts", "3"]) == 1
    assert attempts == [1, 2, 3]
    assert len(patches) == 1
    err = capsys.readouterr().err
    assert "--max-verify-attempts=3" in err
    assert "Диагностика остановки:" in err
    assert "verify_max_attempts" in err
    assert "sig3" in err
    assert "Undo-снапшот:" in err

    events, _ = load_telemetry_events(tmp_path)
    assert events[-1]["stop_reason"] == "verify_max_attempts"

    # Default cap (_MAX_VERIFY_TOTAL_FAILURES_STOP == 5)
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    sigs[:] = ["s1", "s2", "s3", "s4", "s5", "s6"]
    attempts.clear()
    patches[:] = [_patch_block("a.py", f"x = {i}", f"x = {i + 1}") for i in range(1, 7)]
    assert run_mod.main([]) == 1
    assert attempts == [1, 2, 3, 4, 5]


def test_run_abort_diagnostics_git_status_cap_last_test_log_and_missing_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n- [ ] Step 2: edit `b.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    # 1. With .ai/last-test.log and 12 modified files -> capped to 10 entries
    last_test_log = tmp_path / ".ai" / "last-test.log"
    last_test_log.parent.mkdir(parents=True, exist_ok=True)
    last_test_log.write_text("prev test failure\n", encoding="utf-8")

    many_files = "\n".join(f" M file_{i}.py" for i in range(1, 13))
    monkeypatch.setattr(run_mod, "run_git", lambda _root, _args: many_files)
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(_request_block("SIG: a.py")),
    )

    assert run_mod.main(["--max-turns", "1"]) == 1
    err = capsys.readouterr().err
    assert "Диагностика остановки:" in err
    assert "Причина: max_turns:" in err
    assert "git status (12):" in err
    assert "M file_10.py" in err
    assert "M file_11.py" not in err
    assert "... и ещё 2" in err
    assert ".ai/last-run.log" in err
    assert ".ai/last-test.log" in err
    assert ".ai/telemetry.jsonl" in err
    assert ".ai/current-task.md" in err

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "Диагностика остановки:" in log_text

    # 2. Without .ai/last-test.log and missing git binary (OSError in real run_git)
    last_test_log.unlink()
    monkeypatch.undo()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )

    def missing_git(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(sys.modules["ai_kit.core.foundation.git_repo"].subprocess, "run", missing_git)

    def boom_llm(*_a: object, **_k: object) -> LlmTurnResult:
        raise LlmClientError("network down")

    monkeypatch.setattr(run_mod, "send_chat_turn_result", boom_llm)

    assert run_mod.main([]) == 1
    err = capsys.readouterr().err
    assert "Диагностика остановки:" in err
    assert "Причина: llm_error:" in err
    assert "чисто или недоступно" in err
    assert ".ai/last-test.log" not in err
    assert ".ai/last-run.log" in err
    assert ".ai/telemetry.jsonl" in err
    assert ".ai/current-task.md" in err

    # 3. Stop on secrets_blocked also prints diagnostic block
    monkeypatch.setattr(secrets_mod.shutil, "which", lambda _exe: None)
    aws_secret = "AKIA" + "0123456789ABCDEF"
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, aws_secret),
    )
    assert run_mod.main([]) == 2
    err = capsys.readouterr().err
    assert "Причина: secrets_blocked:" in err
    assert "Диагностика остановки:" in err

    # 4. Stop on --max-total-turns prints diagnostic block
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )
    replies = [
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(replies.pop(0)),
    )
    assert run_mod.main(["--max-total-turns", "1"]) == 1
    err = capsys.readouterr().err
    assert "Причина: max_total_turns:" in err
    assert "Undo-снапшот:" in err


def test_run_context_gc_no_op_keeps_output_and_telemetry_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "short initial prompt"),
    )
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (0, "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:11111111]\nx=1"),
    )
    replies = [
        _request_block("READ: a.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(replies.pop(0), input_tokens=50, output_tokens=10),
    )

    assert run_mod.main([]) == 0
    out = capsys.readouterr().out
    assert "GC:" not in out
    assert "gc=" not in out
    assert "gc_refetches=" not in out
    assert "rebuilds=" not in out

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "CONTEXT_GC:" not in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert events[-1]["gc_masked_msgs"] == 0
    assert events[-1]["gc_saved_tokens"] == 0
    assert events[-1]["ctx_rebuilds"] == 0
    assert "gc_refetches" not in events[-1]
    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert "gc:" not in format_telemetry_stats(summary)


def test_run_context_gc_masks_stale_observations_logs_and_records_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    cfg = _make_cfg(
        verify=False,
        max_turns=8,
        context_gc=True,
        context_keep_turns=1,
        context_gc_trigger_tokens=100,
        context_gc_min_saved_tokens=50,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: cfg)
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "INITIAL_PROMPT_MARKER"),
    )

    glob_body = "### REQUEST Context (ai-kit)\n\n## GLOB: *.py (50 found)\n" + ("f.py\n" * 120)
    read1_body = (
        "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:11111111]\n```python\n"
        + ("x = 1\n" * 120)
        + "```\n"
    )
    read2_body = (
        "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:22222222]\n```python\n"
        + ("x = 2\n" * 120)
        + "```\n"
    )
    read3_body = (
        "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:33333333]\n```python\n"
        + ("x = 3\n" * 20)
        + "```\n"
    )
    req_outputs = [glob_body, read1_body, read2_body, read3_body]
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (0, req_outputs.pop(0)),
    )

    replies = [
        _request_block("GLOB: *.py"),
        _request_block("READ: a.py"),
        _request_block("READ: a.py"),
        _request_block("READ: a.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    conversations: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        conversations.append(list(msgs))
        return _turn_result(
            replies.pop(0),
            input_tokens=100,
            output_tokens=20,
            duration_ms=200,
        )

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main([]) == 0
    assert req_outputs == []
    assert replies == []
    assert len(conversations) == 5

    # messages[0] and assistant turns remain untouched across GC passes
    assert all(conv[0].content == "INITIAL_PROMPT_MARKER" for conv in conversations)
    assert conversations[2][1].content == _request_block("GLOB: *.py")
    # Turn 2 must still see Turn 1's unmasked GLOB output (keep_recent_turns=1)
    assert "## GLOB: *.py (50 found)" in conversations[1][2].content

    # Turn 3 triggers batch GC on Turn 1's GLOB (preamble preserved)
    assert conversations[2][2].content == (
        "### REQUEST Context (ai-kit)\n\n[GC: turn 1 GLOB *.py omitted]"
    )
    # Turn 4 triggers batch GC on Turn 2's READ a.py (superseded by Turn 3), while Turn 3 stays
    assert conversations[3][4].content == (
        "### REQUEST Context (ai-kit)\n\n[GC: turn 2 READ a.py superseded by turn 3]"
    )
    assert "[sha:22222222]" in conversations[3][6].content

    out = capsys.readouterr().out
    assert "GC:-" in out
    assert "gc=-" in out
    assert "gc_refetches=1" in out

    # .ai/last-run.log logs CONTEXT_GC events while preserving full unmasked observations
    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "CONTEXT_GC:" in log_text
    assert "## GLOB: *.py (50 found)" in log_text
    assert "[sha:11111111]" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    ev = events[-1]
    assert int(ev["gc_masked_msgs"]) >= 2
    assert int(ev["gc_saved_tokens"]) > 0
    assert ev["ctx_rebuilds"] == 0
    assert ev["gc_refetches"] == 1
    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert summary.run_gc_masked_msgs >= 2
    assert summary.run_gc_saved_tokens > 0
    assert "gc:" in format_telemetry_stats(summary)


def test_run_no_context_gc_flag_disables_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    cfg = _make_cfg(
        verify=False,
        max_turns=8,
        context_gc=True,
        context_keep_turns=1,
        context_gc_trigger_tokens=100,
        context_gc_min_saved_tokens=50,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: cfg)
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "INITIAL_PROMPT_MARKER"),
    )

    glob_body = "### REQUEST Context (ai-kit)\n\n## GLOB: *.py (50 found)\n" + ("f.py\n" * 120)
    read1_body = (
        "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:11111111]\n```python\n"
        + ("x = 1\n" * 120)
        + "```\n"
    )
    req_outputs = [glob_body, read1_body]
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (0, req_outputs.pop(0)),
    )

    replies = [
        _request_block("GLOB: *.py"),
        _request_block("READ: a.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    conversations: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        conversations.append(list(msgs))
        return _turn_result(replies.pop(0), input_tokens=80, output_tokens=20)

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main(["--no-context-gc"]) == 0
    assert len(conversations) == 3
    assert all("[GC:" not in msg.content for msg in conversations[-1])
    assert "## GLOB: *.py (50 found)" in conversations[-1][2].content

    out = capsys.readouterr().out
    assert "GC:" not in out
    assert "gc=" not in out

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "context_gc=False" in log_text
    assert "CONTEXT_GC:" not in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert events[-1]["gc_masked_msgs"] == 0
    assert events[-1]["gc_saved_tokens"] == 0


def test_run_context_rebuild_disabled_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))

    ctx_calls = 0

    def fake_ctx(_root: Path, *, allow_secrets: bool) -> tuple[int, str]:
        nonlocal ctx_calls
        ctx_calls += 1
        return 0, "INITIAL_CTX"

    monkeypatch.setattr(run_mod, "_run_ctx_command", fake_ctx)
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    replies = [
        _request_block("SIG: a.py"),
        _request_block("READ: a.py"),
        _request_block("GLOB: *.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    monkeypatch.setattr(
        run_mod,
        "send_chat_turn_result",
        lambda *_a, **_k: _turn_result(replies.pop(0)),
    )

    assert run_mod.main([]) == 0
    assert ctx_calls == 1
    out = capsys.readouterr().out
    assert "REBUILD:" not in out
    assert "rebuilds=" not in out
    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "CONTEXT_REBUILD:" not in log_text
    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert events[-1]["ctx_rebuilds"] == 0


def test_run_context_rebuild_success_preserves_error_summary_and_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_zero:
        run_mod.build_parser().parse_args(["--context-rebuild-turns", "0"])
    assert exc_zero.value.code == 2

    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    cfg = _make_cfg(verify=True, context_gc=False, context_keep_turns=1)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: cfg)

    ctx_outputs = [
        (0, "INITIAL_CTX_MARKER\n" + ("pad\n" * 120)),
        (0, "FRESH_CTX_V2"),
    ]
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: ctx_outputs.pop(0),
    )
    monkeypatch.setattr(
        run_mod,
        "execute_request_text",
        lambda *_a, **_k: (
            0,
            "### REQUEST Context (ai-kit)\n\n## File: a.py [sha:11111111]\n" + ("x = 1\n" * 150),
        ),
    )

    verify_outcomes = [
        (1, False, "FAILURES\nAssertionError: broken x"),
        (0, True, ""),
    ]
    monkeypatch.setattr(
        run_mod,
        "run_verify_headless",
        lambda *_a, **_k: verify_outcomes.pop(0),
    )

    replies = [
        _patch_block("a.py", "x = 1", "x = 2"),
        _request_block("READ: a.py"),
        _patch_block("a.py", "x = 2", "x = 3"),
    ]
    conversations: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        conversations.append(list(msgs))
        return _turn_result(replies.pop(0), input_tokens=80, output_tokens=20)

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main(["--context-rebuild-turns", "2"]) == 0
    assert ctx_outputs == []
    assert len(conversations) == 3

    rebuilt_conv = conversations[2]
    assert rebuilt_conv[0].role == "user"
    assert "FRESH_CTX_V2" in rebuilt_conv[0].content
    assert "INITIAL_CTX_MARKER" not in rebuilt_conv[0].content
    assert "Earlier Step Errors" in rebuilt_conv[0].content
    assert "AssertionError: broken x" in rebuilt_conv[0].content
    assert [m.role for m in rebuilt_conv] == ["user", "assistant", "user"]
    assert _request_block("READ: a.py") == rebuilt_conv[1].content

    out = capsys.readouterr().out
    assert "REBUILD:-" in out
    assert "rebuilds=1" in out

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "context_rebuild_turns=2" in log_text
    assert "CONTEXT_REBUILD:" in log_text
    assert "INITIAL_CTX_MARKER" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    ev = events[-1]
    assert ev["ctx_rebuilds"] == 1
    assert int(ev["gc_saved_tokens"]) > 0
    summary = summarize_telemetry(events, corrupt_lines=corrupt)
    assert "rebuilds=1" in format_telemetry_stats(summary)


def test_run_context_rebuild_fallback_on_ctx_error_and_rate_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(
        run_mod,
        "load_config",
        lambda _root: _make_cfg(verify=False, context_gc=False, context_rebuild_turns=2),
    )

    ctx_outputs = [
        (0, "INITIAL_CTX"),
        (1, ""),
    ]
    ctx_calls = 0

    def fake_ctx(_root: Path, *, allow_secrets: bool) -> tuple[int, str]:
        nonlocal ctx_calls
        ctx_calls += 1
        return ctx_outputs.pop(0)

    monkeypatch.setattr(run_mod, "_run_ctx_command", fake_ctx)
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    replies = [
        _request_block("SIG: a.py"),
        _request_block("READ: a.py"),
        _request_block("GLOB: *.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    conversations: list[list[ChatMessage]] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        conversations.append(list(msgs))
        return _turn_result(replies.pop(0))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main([]) == 0
    # Turn 1 (initial) + Turn 3 (failed rebuild); Turn 4 must not re-trigger within interval=2
    assert ctx_calls == 2
    assert len(conversations) == 4
    assert conversations[2][0].content == "INITIAL_CTX"
    assert len(conversations[2]) == 5

    captured = capsys.readouterr()
    assert "Не удалось пересобрать контекст" in captured.err
    assert "REBUILD:" not in captured.out

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "CONTEXT_REBUILD: WARN" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert events[-1]["ctx_rebuilds"] == 0


def test_run_context_rebuild_blocked_by_secrets_returns_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(
        run_mod,
        "load_config",
        lambda _root: _make_cfg(verify=False, context_gc=False),
    )
    monkeypatch.setattr(secrets_mod.shutil, "which", lambda _exe: None)

    aws_secret = "AKIA" + "0123456789ABCDEF"
    ctx_outputs = [
        (0, "CLEAN_INITIAL_CTX"),
        (0, f"leaked_key = {aws_secret}"),
    ]
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: ctx_outputs.pop(0),
    )
    monkeypatch.setattr(run_mod, "execute_request_text", lambda *_a, **_k: (0, "ctx"))

    llm_calls = 0
    replies = [
        _request_block("SIG: a.py"),
        _request_block("READ: a.py"),
        _patch_block("a.py", "x = 1", "x = 2"),
    ]

    def fake_send(_cfg: RunConfig, _msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        nonlocal llm_calls
        llm_calls += 1
        return _turn_result(replies.pop(0))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main(["--context-rebuild-turns", "2"]) == 2
    assert llm_calls == 2

    log_text = (tmp_path / run_mod.LAST_RUN_LOG_REL).read_text(encoding="utf-8")
    assert "CONTEXT_REBUILD: blocked by secret scanner" in log_text
    assert "stop_reason=secrets_blocked" in log_text

    events, corrupt = load_telemetry_events(tmp_path)
    assert corrupt == 0
    assert events[-1]["rc"] == 2
    assert events[-1]["stop_reason"] == "secrets_blocked"
    assert events[-1]["ctx_rebuilds"] == 0


def test_run_feedback_texts_and_apply_description(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        apply_mod.build_parser().description
        == "Apply AI SEARCH/REPLACE, WRITE, MOVE/DELETE & REQUEST blocks"
    )

    _write_task(tmp_path, "# Plan\n- [ ] Step 1: edit `a.py`\n")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345678901234567890")
    monkeypatch.setattr(run_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(run_mod, "load_config", lambda _root: _make_cfg(verify=False))
    monkeypatch.setattr(
        run_mod,
        "_run_ctx_command",
        lambda _root, *, allow_secrets: (0, "safe prompt"),
    )

    replies = [
        "just prose without payload",
        _request_block("SIG: a.py") + "\nMOVE: a.py -> b.py",
        _patch_block("a.py", "x = 1", "x = 2"),
    ]
    seen_feedbacks: list[str] = []

    def fake_send(_cfg: RunConfig, msgs: list[ChatMessage], **_kw: object) -> LlmTurnResult:
        if len(msgs) > 1:
            seen_feedbacks.append(msgs[-1].content)
        return _turn_result(replies.pop(0))

    monkeypatch.setattr(run_mod, "send_chat_turn_result", fake_send)

    assert run_mod.main([]) == 0
    assert len(seen_feedbacks) == 2
    assert "REQUEST, FILE/SEARCH/REPLACE, WRITE/CONTENT, MOVE или DELETE" in seen_feedbacks[0]
    assert "FILE:/WRITE:/MOVE:/DELETE:" in seen_feedbacks[0]
    assert "Смешанный ответ" in seen_feedbacks[1]
    assert "FILE:/WRITE:/MOVE:/DELETE:" in seen_feedbacks[1]
