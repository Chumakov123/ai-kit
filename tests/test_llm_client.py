from __future__ import annotations

import io
import json
import subprocess
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest

from ai_kit.core.config import RunConfig
from ai_kit.core.llm_client import (
    ChatMessage,
    LlmClientError,
    send_chat_turn,
    validate_backend_config,
)


class _FakeHttpResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def test_validate_backend_config_valid_variants() -> None:
    validate_backend_config(
        RunConfig(backend="openai", model="gpt-4o-mini"),
        env={"OPENAI_API_KEY": "sk-test"},
    )
    validate_backend_config(
        RunConfig(
            backend="openai-compatible",
            model="qwen-coder",
            base_url="http://localhost:11434/v1",
            api_key_env="LOCAL_KEY",
        ),
        env={"LOCAL_KEY": "token"},
    )
    validate_backend_config(
        RunConfig(backend="gemini", model="gemini-2.5-flash"),
        env={"GEMINI_API_KEY": "gem-key"},
    )
    validate_backend_config(
        RunConfig(backend="anthropic", model="claude-3-7-sonnet"),
        env={"ANTHROPIC_API_KEY": "ant-key"},
    )
    validate_backend_config(
        RunConfig(backend="cli", cli_cmd="codex exec --full-auto"),
        which_fn=lambda exe: f"/usr/bin/{exe}",
    )


def test_validate_backend_config_errors() -> None:
    with pytest.raises(LlmClientError, match="бэкенд"):
        validate_backend_config(RunConfig(backend=""))

    with pytest.raises(LlmClientError, match="бэкенд"):
        validate_backend_config(RunConfig(backend="unknown"))

    with pytest.raises(LlmClientError, match="timeout_sec"):
        validate_backend_config(
            RunConfig(backend="openai", model="gpt-4o", timeout_sec=0),
            env={"OPENAI_API_KEY": "sk"},
        )

    with pytest.raises(LlmClientError, match="модель"):
        validate_backend_config(
            RunConfig(backend="openai", model=" "),
            env={"OPENAI_API_KEY": "sk"},
        )

    with pytest.raises(LlmClientError, match="URL"):
        validate_backend_config(
            RunConfig(backend="openai", model="gpt-4o", base_url="ftp://bad"),
            env={"OPENAI_API_KEY": "sk"},
        )

    with pytest.raises(LlmClientError, match="OPENAI_API_KEY"):
        validate_backend_config(
            RunConfig(backend="openai", model="gpt-4o"),
            env={},
        )

    with pytest.raises(LlmClientError, match="CUSTOM_KEY"):
        validate_backend_config(
            RunConfig(backend="anthropic", model="claude", api_key_env="CUSTOM_KEY"),
            env={"ANTHROPIC_API_KEY": "ignored"},
        )

    with pytest.raises(LlmClientError, match="cli_cmd"):
        validate_backend_config(RunConfig(backend="cli", cli_cmd="   "))

    with pytest.raises(LlmClientError, match="синтаксис"):
        validate_backend_config(RunConfig(backend="cli", cli_cmd='agent "unclosed'))

    with pytest.raises(LlmClientError, match="CLI-бинарник"):
        validate_backend_config(
            RunConfig(backend="cli", cli_cmd="missing-agent-bin"),
            which_fn=lambda _exe: None,
        )


def test_send_chat_turn_openai_success_and_crlf() -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["timeout"] = timeout
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        payload = {"choices": [{"message": {"content": "line1\r\nline2\rline3"}}]}
        return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

    cfg = RunConfig(
        backend="openai-compatible",
        model="gpt-4o-mini",
        base_url="https://proxy.example/v1/",
        api_key_env="MY_OPENAI_KEY",
        timeout_sec=42,
    )
    reply = send_chat_turn(
        cfg,
        [
            ChatMessage(role="system", content="sys\r\nprompt"),
            ChatMessage(role="user", content="hello\r\nworld"),
        ],
        env={"MY_OPENAI_KEY": "sk-123"},
        urlopen_fn=fake_urlopen,
    )

    assert reply == "line1\nline2\nline3"
    assert captured["url"] == "https://proxy.example/v1/chat/completions"
    assert captured["timeout"] == 42
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer sk-123"
    assert headers["user-agent"] == "ai-kit/0.1.0"
    assert captured["body"] == {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "sys\nprompt"},
            {"role": "user", "content": "hello\nworld"},
        ],
    }


def test_send_chat_turn_gemini_success() -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        payload = {
            "candidates": [
                {"content": {"parts": [{"text": "part1\r\n"}, {"text": "part2"}]}}
            ]
        }
        return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

    cfg = RunConfig(backend="gemini", model="gemini-2.5-flash")
    reply = send_chat_turn(
        cfg,
        [
            ChatMessage(role="system", content="rules"),
            ChatMessage(role="user", content="step 1"),
            ChatMessage(role="assistant", content="ack"),
            ChatMessage(role="user", content="go"),
        ],
        env={"GEMINI_API_KEY": "gem-secret"},
        urlopen_fn=fake_urlopen,
    )

    assert reply == "part1\npart2"
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["x-goog-api-key"] == "gem-secret"
    assert headers["user-agent"] == "ai-kit/0.1.0"
    assert captured["body"] == {
        "systemInstruction": {"parts": [{"text": "rules"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "step 1"}]},
            {"role": "model", "parts": [{"text": "ack"}]},
            {"role": "user", "parts": [{"text": "go"}]},
        ],
    }


def test_send_chat_turn_anthropic_success() -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads((req.data or b"").decode("utf-8"))
        payload = {
            "content": [
                {"type": "thinking", "thinking": "ignored"},
                {"type": "text", "text": "answer\r\nhere"},
            ]
        }
        return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

    cfg = RunConfig(
        backend="anthropic",
        model="claude-3-7-sonnet",
        base_url="https://api.anthropic.com/v1",
    )
    reply = send_chat_turn(
        cfg,
        [
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="hi"),
        ],
        env={"ANTHROPIC_API_KEY": "ant-secret"},
        urlopen_fn=fake_urlopen,
    )

    assert reply == "answer\nhere"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["x-api-key"] == "ant-secret"
    assert headers["anthropic-version"] == "2023-06-01"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "claude-3-7-sonnet"
    assert body["system"] == "sys"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert isinstance(body["max_tokens"], int) and body["max_tokens"] > 0


@pytest.mark.parametrize(
    ("backend", "response_bytes", "match"),
    [
        ("openai", b"not-json", "JSON"),
        ("openai", b'{"choices": []}', "choices"),
        ("openai", b'{"choices": [{"message": {"content": "   "}}]}', "Пустой текст"),
        ("gemini", b'{"candidates": []}', "candidates"),
        ("gemini", b'{"candidates": [{"content": {"parts": []}}]}', "Пустой текст"),
        ("anthropic", b'{"content": []}', "content"),
        ("anthropic", b'{"content": [{"type": "text", "text": ""}]}', "Пустой текст"),
    ],
)
def test_send_chat_turn_http_empty_or_invalid_responses(
    backend: str, response_bytes: bytes, match: str
) -> None:
    cfg = RunConfig(backend=backend, model="test-model", api_key_env="TEST_KEY")

    def fake_urlopen(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        return _FakeHttpResponse(response_bytes)

    with pytest.raises(LlmClientError, match=match):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"TEST_KEY": "secret"},
            urlopen_fn=fake_urlopen,
        )


def test_send_chat_turn_http_errors_and_timeouts() -> None:
    cfg = RunConfig(backend="openai", model="gpt-4o", timeout_sec=15)
    err_fp = io.BytesIO(b'{"error": "rate limit"}')

    def raise_http_error(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        raise urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs=Message(),
            fp=err_fp,
        )

    with pytest.raises(LlmClientError, match="429"):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=raise_http_error,
            max_retries=0,
        )
    assert err_fp.closed

    def raise_timeout(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        raise TimeoutError("timed out")

    with pytest.raises(LlmClientError, match="таймаут"):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=raise_timeout,
        )

    def raise_url_timeout(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        raise urllib.error.URLError(TimeoutError("read timed out"))

    with pytest.raises(LlmClientError, match="таймаут"):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=raise_url_timeout,
        )

    def raise_url_error(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        raise urllib.error.URLError("connection refused")

    with pytest.raises(LlmClientError, match="соединения"):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=raise_url_error,
        )


def test_send_chat_turn_cli_stdin_and_crlf(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\r\ndone\r", stderr="")

    cfg = RunConfig(backend="cli", cli_cmd="codex exec --quiet", timeout_sec=75)
    reply = send_chat_turn(
        cfg,
        [ChatMessage(role="user", content="hello\r\nagent")],
        cwd=tmp_path,
        run_fn=fake_run,
        which_fn=lambda exe: f"C:\\tools\\{exe}.CMD" if exe == "codex" else None,
    )

    assert reply == "ok\ndone\n"
    assert captured["cmd"] == ["C:\\tools\\codex.CMD", "exec", "--quiet"]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert "shell" not in kwargs
    assert kwargs["cwd"] == tmp_path
    assert kwargs["input"] == "hello\nagent"
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["timeout"] == 75


def test_send_chat_turn_cli_prompt_placeholder_and_multiturn() -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="reply", stderr="")

    cfg = RunConfig(backend="cli", cli_cmd="runner --prompt {prompt}")
    reply = send_chat_turn(
        cfg,
        [
            ChatMessage(role="system", content="rules"),
            ChatMessage(role="user", content="task"),
        ],
        run_fn=fake_run,
    )

    assert reply == "reply"
    assert captured["cmd"] == ["runner", "--prompt", "### SYSTEM\nrules\n\n### USER\ntask"]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert "input" not in kwargs


def test_send_chat_turn_cli_errors() -> None:
    cfg = RunConfig(backend="cli", cli_cmd="my-cli", timeout_sec=10)

    def fail_rc(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom\r\ndetail")

    with pytest.raises(LlmClientError, match="кодом 2: boom"):
        send_chat_turn(cfg, [ChatMessage(role="user", content="hi")], run_fn=fail_rc)

    def empty_out(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="  \r\n ", stderr="")

    with pytest.raises(LlmClientError, match="Пустой вывод"):
        send_chat_turn(cfg, [ChatMessage(role="user", content="hi")], run_fn=empty_out)

    def timeout_err(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 10)

    with pytest.raises(LlmClientError, match="таймаут"):
        send_chat_turn(cfg, [ChatMessage(role="user", content="hi")], run_fn=timeout_err)

    def missing_bin(_cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("no such file")

    with pytest.raises(LlmClientError, match="не найден"):
        send_chat_turn(cfg, [ChatMessage(role="user", content="hi")], run_fn=missing_bin)


def test_send_chat_turn_message_validation() -> None:
    cfg = RunConfig(backend="cli", cli_cmd="echo")

    with pytest.raises(LlmClientError, match="пуст"):
        send_chat_turn(cfg, [])

    with pytest.raises(LlmClientError, match="роль"):
        send_chat_turn(cfg, [ChatMessage(role="tool", content="bad")])


def test_send_chat_turn_http_retries_503_with_backoff(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = RunConfig(backend="gemini", model="gemini-helium", timeout_sec=15)
    attempts = 0
    sleeps: list[float] = []

    def fake_urlopen(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise urllib.error.HTTPError(
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
                code=503,
                msg="Service Unavailable",
                hdrs=Message(),
                fp=io.BytesIO(b'{"error": {"code": 503}}'),
            )
        payload = {"candidates": [{"content": {"parts": [{"text": "recovered"}]}}]}
        return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

    reply = send_chat_turn(
        cfg,
        [ChatMessage(role="user", content="ping")],
        env={"GEMINI_API_KEY": "gem"},
        urlopen_fn=fake_urlopen,
        sleep_fn=sleeps.append,
    )

    assert reply == "recovered"
    assert attempts == 3
    assert sleeps == [2.0, 4.0]
    err = capsys.readouterr().err
    assert "HTTP 503" in err


def test_send_chat_turn_http_retry_after_and_non_retryable() -> None:
    cfg = RunConfig(backend="openai", model="gpt-4o", timeout_sec=15)
    sleeps: list[float] = []
    calls_429 = 0

    def fake_429_then_ok(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        nonlocal calls_429
        calls_429 += 1
        if calls_429 == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "5"
            raise urllib.error.HTTPError(
                url="https://api.openai.com/v1/chat/completions",
                code=429,
                msg="Too Many Requests",
                hdrs=hdrs,
                fp=io.BytesIO(b"rate limited"),
            )
        return _FakeHttpResponse(
            json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
        )

    assert (
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=fake_429_then_ok,
            max_retries=2,
            sleep_fn=sleeps.append,
        )
        == "ok"
    )
    assert sleeps == [5.0]

    calls_403 = 0

    def fake_403(_req: urllib.request.Request, *, timeout: float) -> _FakeHttpResponse:
        nonlocal calls_403
        calls_403 += 1
        raise urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=403,
            msg="Forbidden",
            hdrs=Message(),
            fp=io.BytesIO(b"forbidden"),
        )

    sleeps.clear()
    with pytest.raises(LlmClientError, match="403"):
        send_chat_turn(
            cfg,
            [ChatMessage(role="user", content="ping")],
            env={"OPENAI_API_KEY": "sk"},
            urlopen_fn=fake_403,
            max_retries=3,
            sleep_fn=sleeps.append,
        )
    assert calls_403 == 1
    assert sleeps == []
