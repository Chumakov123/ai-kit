from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

from ai_kit.core.config import RunConfig
from ai_kit.core.contracts import normalize_newlines

_OPENAI_ALIASES = frozenset({"openai", "openai-compatible", "openai_compatible"})
_HTTP_BACKENDS = frozenset({"openai", "gemini", "anthropic"})
_VALID_ROLES = frozenset({"system", "user", "assistant"})

_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com",
}

_DEFAULT_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

_ANTHROPIC_VERSION = "2023-06-01"
_ANTHROPIC_MAX_TOKENS = 8192
_MAX_ERROR_DETAIL = 400
_DEFAULT_USER_AGENT = "ai-kit/0.1.0"
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_HTTP_RETRIES = 3
_BASE_RETRY_DELAY_SEC = 2.0
_MAX_RETRY_DELAY_SEC = 30.0


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


class LlmClientError(RuntimeError):
    """Raised when backend configuration, request, or response fails."""


class _HttpResponse(Protocol):
    def read(self) -> bytes: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None: ...


def _normalize_backend(raw: str) -> str:
    norm = raw.strip().lower()
    if norm in _OPENAI_ALIASES:
        return "openai"
    if norm in {"gemini", "anthropic", "cli"}:
        return norm
    return ""


def _parse_cli_command(cli_cmd: str) -> list[str]:
    raw = cli_cmd.strip()
    if not raw:
        raise LlmClientError("Не указана команда CLI-раннера ([run].cli_cmd)")
    is_windows = os.name == "nt"
    try:
        parts = shlex.split(raw, posix=not is_windows)
    except ValueError as exc:
        raise LlmClientError(f"Некорректный синтаксис [run].cli_cmd: {exc}") from exc
    if is_windows:
        parts = [
            tok[1:-1] if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'") else tok
            for tok in parts
        ]
    if not parts:
        raise LlmClientError("Пустая команда CLI-раннера ([run].cli_cmd)")
    return parts


def _build_http_url(backend: str, base_url: str, model: str) -> str:
    base = (base_url.strip() or _DEFAULT_BASE_URLS[backend]).rstrip("/")
    if backend == "openai":
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"
    if backend == "anthropic":
        if base.endswith(("/v1/messages", "/messages")):
            return base
        if base.endswith("/v1"):
            return f"{base}/messages"
        return f"{base}/v1/messages"
    model_path = model if model.startswith("models/") else f"models/{model}"
    if base.endswith(":generateContent"):
        return base
    if base == "https://generativelanguage.googleapis.com":
        return f"{base}/v1beta/{model_path}:generateContent"
    return f"{base}/{model_path}:generateContent"


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LlmClientError(f"Некорректный URL бэкенда: {url}")


def _resolve_api_key(backend: str, api_key_env: str, env: Mapping[str, str]) -> str:
    env_name = api_key_env.strip() or _DEFAULT_API_KEY_ENV[backend]
    api_key = env.get(env_name, "").strip()
    if not api_key:
        raise LlmClientError(f"Отсутствует API-ключ в переменной окружения {env_name}")
    return api_key


def validate_backend_config(
    cfg: RunConfig,
    *,
    env: Mapping[str, str] | None = None,
    check_cli_binary: bool = True,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> None:
    backend = _normalize_backend(cfg.backend)
    if not backend:
        raise LlmClientError(f"Неподдерживаемый или пустой бэкенд: {cfg.backend!r}")
    if cfg.timeout_sec <= 0:
        raise LlmClientError("Таймаут ([run].timeout_sec) должен быть > 0")

    if backend == "cli":
        parts = _parse_cli_command(cfg.cli_cmd)
        if check_cli_binary and which_fn(parts[0]) is None and not Path(parts[0]).is_file():
            raise LlmClientError(f"CLI-бинарник не найден: {parts[0]}")
        return

    model = cfg.model.strip()
    if not model:
        raise LlmClientError("Не указана модель ([run].model)")

    url = _build_http_url(backend, cfg.base_url, model)
    _validate_http_url(url)
    active_env = os.environ if env is None else env
    _resolve_api_key(backend, cfg.api_key_env, active_env)


def _normalize_messages(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
    if not messages:
        raise LlmClientError("Список сообщений пуст")
    normalized: list[ChatMessage] = []
    for msg in messages:
        role = msg.role.strip().lower()
        if role not in _VALID_ROLES:
            raise LlmClientError(f"Неподдерживаемая роль сообщения: {msg.role!r}")
        normalized.append(ChatMessage(role=role, content=normalize_newlines(msg.content)))
    return normalized


def _build_openai_request(
    model: str, api_key: str, messages: list[ChatMessage]
) -> tuple[dict[str, str], dict[str, object]]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }
    return headers, payload


def _build_gemini_request(
    api_key: str, messages: list[ChatMessage]
) -> tuple[dict[str, str], dict[str, object]]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-goog-api-key": api_key,
    }
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, object]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append({"text": msg.content})
            continue
        gemini_role = "model" if msg.role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": msg.content}]})

    if not contents and system_parts:
        contents.append({"role": "user", "parts": system_parts})
        system_parts = []

    payload: dict[str, object] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    return headers, payload


def _build_anthropic_request(
    model: str, api_key: str, messages: list[ChatMessage]
) -> tuple[dict[str, str], dict[str, object]]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-api-key": api_key,
        "anthropic-version": _ANTHROPIC_VERSION,
    }
    system_texts: list[str] = []
    conv: list[dict[str, str]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_texts.append(msg.content)
            continue
        conv.append({"role": msg.role, "content": msg.content})

    if not conv and system_texts:
        conv.append({"role": "user", "content": "\n\n".join(system_texts)})
        system_texts = []

    payload: dict[str, object] = {
        "model": model,
        "max_tokens": _ANTHROPIC_MAX_TOKENS,
        "messages": conv,
    }
    if system_texts:
        payload["system"] = "\n\n".join(system_texts)
    return headers, payload


def _extract_text_parts(raw: object) -> str:
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return ""
    chunks: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "".join(chunks)


def _parse_openai_response(data: dict[str, object]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmClientError("Пустой ответ от OpenAI API (отсутствуют choices)")
    first = choices[0]
    if not isinstance(first, dict):
        raise LlmClientError("Некорректный формат choice в ответе OpenAI API")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LlmClientError("Отсутствует message в ответе OpenAI API")
    text = _extract_text_parts(message.get("content"))
    if not text.strip():
        raise LlmClientError("Пустой текст ответа от OpenAI API")
    return normalize_newlines(text)


def _parse_gemini_response(data: dict[str, object]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LlmClientError("Пустой ответ от Gemini API (отсутствуют candidates)")
    first = candidates[0]
    if not isinstance(first, dict):
        raise LlmClientError("Некорректный формат candidate в ответе Gemini API")
    content = first.get("content")
    if not isinstance(content, dict):
        raise LlmClientError("Пустой content в ответе Gemini API")
    text = _extract_text_parts(content.get("parts"))
    if not text.strip():
        raise LlmClientError("Пустой текст ответа от Gemini API")
    return normalize_newlines(text)


def _parse_anthropic_response(data: dict[str, object]) -> str:
    content = data.get("content")
    if not isinstance(content, list) or not content:
        raise LlmClientError("Пустой ответ от Anthropic API (отсутствует content)")
    chunks: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type not in (None, "text"):
            continue
        text = block.get("text")
        if isinstance(text, str):
            chunks.append(text)
    combined = "\n".join(chunks) if len(chunks) > 1 else "".join(chunks)
    if not combined.strip():
        raise LlmClientError("Пустой текст ответа от Anthropic API")
    return normalize_newlines(combined)


def _close_http_error(exc: urllib.error.HTTPError) -> None:
    try:
        exc.close()
    except (OSError, ValueError):
        pass


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read()
    except (OSError, ValueError):
        return ""
    finally:
        _close_http_error(exc)
    if not isinstance(raw, (bytes, bytearray)):
        return ""
    detail = normalize_newlines(bytes(raw).decode("utf-8", errors="replace")).strip()
    return detail[:_MAX_ERROR_DETAIL]


def _parse_retry_after(exc: urllib.error.HTTPError) -> float | None:
    if exc.headers is None:
        return None
    raw = exc.headers.get("Retry-After")
    if not isinstance(raw, str):
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, _MAX_RETRY_DELAY_SEC)


def _compute_retry_delay(attempt: int, exc: urllib.error.HTTPError) -> float:
    backoff = min(_BASE_RETRY_DELAY_SEC * (2**attempt), _MAX_RETRY_DELAY_SEC)
    hint = _parse_retry_after(exc)
    return min(max(backoff, hint), _MAX_RETRY_DELAY_SEC) if hint is not None else backoff


def _execute_http_request(
    req: urllib.request.Request,
    timeout_sec: int,
    urlopen_fn: Callable[..., _HttpResponse],
) -> bytes:
    try:
        with urlopen_fn(req, timeout=timeout_sec) as resp:
            return resp.read()
    except urllib.error.URLError as exc:
        if isinstance(exc, urllib.error.HTTPError):
            raise
        if isinstance(exc.reason, TimeoutError):
            raise LlmClientError(f"Превышен таймаут запроса к LLM API ({timeout_sec}s)") from exc
        raise LlmClientError(f"Ошибка соединения с LLM API: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LlmClientError(f"Превышен таймаут запроса к LLM API ({timeout_sec}s)") from exc
    except OSError as exc:
        raise LlmClientError(f"Сетевая ошибка при запросе к LLM API: {exc}") from exc


def _post_with_retries(
    req: urllib.request.Request,
    *,
    timeout_sec: int,
    urlopen_fn: Callable[..., _HttpResponse],
    max_retries: int,
    sleep_fn: Callable[[float], None],
) -> bytes:
    retries = max(0, max_retries)
    for attempt in range(retries + 1):
        try:
            return _execute_http_request(req, timeout_sec, urlopen_fn)
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < retries:
                _close_http_error(exc)
                delay = _compute_retry_delay(attempt, exc)
                print(
                    f"⏳ Временная ошибка LLM API (HTTP {exc.code}), "
                    f"повтор через {delay:.1f}с ({attempt + 1}/{retries})...",
                    file=sys.stderr,
                )
                sleep_fn(delay)
                continue
            detail = _read_http_error_detail(exc)
            suffix = f": {detail}" if detail else ""
            raise LlmClientError(f"HTTP ошибка {exc.code} от LLM API{suffix}") from exc
    raise LlmClientError("Не удалось выполнить HTTP-запрос к LLM API")


def _perform_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    timeout_sec: int,
    urlopen_fn: Callable[..., _HttpResponse],
    *,
    max_retries: int = _DEFAULT_HTTP_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    req_headers = dict(headers)
    if not any(k.lower() == "user-agent" for k in req_headers):
        req_headers["User-Agent"] = _DEFAULT_USER_AGENT
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method="POST")
    raw = _post_with_retries(
        req,
        timeout_sec=timeout_sec,
        urlopen_fn=urlopen_fn,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )

    body_text = raw.decode("utf-8", errors="replace")
    try:
        parsed: object = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise LlmClientError(f"Некорректный JSON в ответе LLM API: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LlmClientError("Некорректный JSON-ответ LLM API: ожидался объект")
    return {str(k): v for k, v in parsed.items()}


def _send_http_turn(
    backend: str,
    cfg: RunConfig,
    messages: list[ChatMessage],
    env: Mapping[str, str],
    urlopen_fn: Callable[..., _HttpResponse],
    *,
    max_retries: int = _DEFAULT_HTTP_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    model = cfg.model.strip()
    url = _build_http_url(backend, cfg.base_url, model)
    api_key = _resolve_api_key(backend, cfg.api_key_env, env)

    if backend == "openai":
        headers, payload = _build_openai_request(model, api_key, messages)
        data = _perform_http_post(
            url,
            headers,
            payload,
            cfg.timeout_sec,
            urlopen_fn,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        return _parse_openai_response(data)
    if backend == "gemini":
        headers, payload = _build_gemini_request(api_key, messages)
        data = _perform_http_post(
            url,
            headers,
            payload,
            cfg.timeout_sec,
            urlopen_fn,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        return _parse_gemini_response(data)

    headers, payload = _build_anthropic_request(model, api_key, messages)
    data = _perform_http_post(
        url,
        headers,
        payload,
        cfg.timeout_sec,
        urlopen_fn,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    return _parse_anthropic_response(data)


def _format_cli_prompt(messages: list[ChatMessage]) -> str:
    if len(messages) == 1:
        return messages[0].content
    chunks: list[str] = []
    for msg in messages:
        body = msg.content.strip("\n")
        chunks.append(f"### {msg.role.upper()}\n{body}")
    return "\n\n".join(chunks)


def _send_cli_turn(
    cfg: RunConfig,
    messages: list[ChatMessage],
    *,
    cwd: Path | None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]],
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str:
    parts = _parse_cli_command(cfg.cli_cmd)
    resolved_exe = which_fn(parts[0])
    if resolved_exe:
        parts = [resolved_exe, *parts[1:]]
    prompt = _format_cli_prompt(messages)
    uses_placeholder = any("{prompt}" in part for part in parts)
    cmd = [part.replace("{prompt}", prompt) for part in parts] if uses_placeholder else parts

    try:
        if uses_placeholder:
            res = run_fn(
                cmd,
                check=False,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=cfg.timeout_sec,
            )
        else:
            res = run_fn(
                cmd,
                check=False,
                cwd=cwd,
                input=prompt,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=cfg.timeout_sec,
            )
    except subprocess.TimeoutExpired as exc:
        raise LlmClientError(f"CLI-раннер превысил таймаут ({cfg.timeout_sec}s)") from exc
    except FileNotFoundError as exc:
        raise LlmClientError(f"CLI-бинарник не найден: {parts[0]}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise LlmClientError(f"Ошибка запуска CLI-раннера: {exc}") from exc

    if res.returncode != 0:
        detail = normalize_newlines((res.stderr or res.stdout or "").strip())
        suffix = f": {detail[:_MAX_ERROR_DETAIL]}" if detail else ""
        raise LlmClientError(f"CLI-раннер завершился с кодом {res.returncode}{suffix}")

    output = normalize_newlines(res.stdout or "")
    if not output.strip():
        raise LlmClientError("Пустой вывод от CLI-раннера")
    return output


def send_chat_turn(
    cfg: RunConfig,
    messages: Sequence[ChatMessage],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    urlopen_fn: Callable[..., _HttpResponse] = urllib.request.urlopen,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
    max_retries: int = _DEFAULT_HTTP_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    active_env = os.environ if env is None else env
    validate_backend_config(cfg, env=active_env, check_cli_binary=False)
    normalized = _normalize_messages(messages)
    backend = _normalize_backend(cfg.backend)
    if backend == "cli":
        return _send_cli_turn(cfg, normalized, cwd=cwd, run_fn=run_fn, which_fn=which_fn)
    if backend in _HTTP_BACKENDS:
        return _send_http_turn(
            backend,
            cfg,
            normalized,
            active_env,
            urlopen_fn,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
    raise LlmClientError(f"Неподдерживаемый бэкенд: {cfg.backend!r}")
