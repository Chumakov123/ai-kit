from __future__ import annotations

import re

# Маркеры исходящих промптов: по ним ai-apply --watch игнорирует собственный вывод скриптов ai-*
PROMPT_OUTPUT_MARKER = "Правила вывода:"
REQUEST_RESPONSE_MARKER = "### Контекст по запросу (ai-kit)"
WATCH_IGNORE_MARKERS = (
    PROMPT_OUTPUT_MARKER,
    REQUEST_RESPONSE_MARKER,
    "### Diff\n```",
    "This file is a merged representation",
    "# Files\n\n## File: ",
    "Напиши краткий commit message",
)

PATCH_BLOCK_INSTRUCTIONS = """\
FILE: путь/от/корня/репозитория [sha:xxxxxxxx]
<<<<<<< SEARCH
точный уникальный фрагмент старого кода
=======
новый код
>>>>>>> REPLACE"""

WRITE_BLOCK_INSTRUCTIONS = """\
WRITE: путь/от/корня/репозитория
<<<<<<< CONTENT
полное содержимое нового файла
>>>>>>> END"""


PROTOCOL_REQUEST_INSTRUCTIONS = """\
Если не хватает контекста — НЕ угадывай, запроси ОДНИМ блоком ```text (или ````text, если внутри есть ```):
- батчи все независимые `READ`/`SIG`/`GLOB`/`GREP`/`TEST` в одном блоке `REQUEST`;
- для поиска хелперов и сигнатур сначала используй `SIG:`, а `READ:` запрашивай точечно;
- не перечитывай через `READ` файлы с неизменным `[sha:]` (включая только что записанные).
<<<<<<< REQUEST
READ: путь/к/файлу[:start-end]
SIG: путь/к/файлу
GLOB: маска_или_путь
GREP: regex [| путь]
TEST: путь_к_тесту
>>>>>>> END"""

SEARCH_START_MARKER = "<<<<<<< SEARCH"
BLOCK_SEP_MARKER = "======="
SEARCH_END_MARKER = ">>>>>>> REPLACE"
CONTENT_START_MARKER = "<<<<<<< CONTENT"
CONTENT_END_MARKER = ">>>>>>> END"
REQUEST_START_MARKER = "<<<<<<< REQUEST"
REQUEST_END_MARKER = CONTENT_END_MARKER


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def fence_for_text(text: str, *, min_len: int = 3) -> str:
    """Return a markdown backtick fence strictly longer than any backtick run in text."""
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    return "`" * max(min_len, max_ticks + 1)


def format_code_fence(text: str, lang: str = "", *, min_len: int = 3) -> str:
    fence = fence_for_text(text, min_len=min_len)
    return f"{fence}{lang}\n{text}\n{fence}"


def _text_outside_blocks(normalized: str) -> str:
    outside: list[str] = []
    state = "IDLE"  # "IDLE" | "IN_SEARCH" | "IN_REPLACE" | "IN_CONTENT" | "IN_REQUEST"
    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")
        if state == "IDLE":
            if stripped == SEARCH_START_MARKER:
                state = "IN_SEARCH"
            elif stripped == CONTENT_START_MARKER:
                state = "IN_CONTENT"
            elif stripped == REQUEST_START_MARKER:
                state = "IN_REQUEST"
            else:
                outside.append(line)
        elif state == "IN_SEARCH":
            if stripped == BLOCK_SEP_MARKER:
                state = "IN_REPLACE"
            elif stripped == SEARCH_END_MARKER:
                state = "IDLE"
        elif state == "IN_REPLACE":
            if stripped == SEARCH_END_MARKER:
                state = "IDLE"
        elif state in ("IN_CONTENT", "IN_REQUEST") and stripped == CONTENT_END_MARKER:
            state = "IDLE"
    return "\n".join(outside)


def is_outgoing_prompt(text: str) -> bool:
    normalized = normalize_newlines(text)
    outside = _text_outside_blocks(normalized)
    prompt_line_re = rf"(?:^|\n){re.escape(PROMPT_OUTPUT_MARKER)}[ \t]*(?:\n|$)"
    if re.search(prompt_line_re, outside):
        return True
    if re.search(r"(?:^|\n)### Diff\n`{3,}diff(?:\n|$)", outside):
        return True
    return any(marker in outside for marker in WATCH_IGNORE_MARKERS[1:])


def is_patch_payload(text: str) -> bool:
    normalized = normalize_newlines(text)
    if is_outgoing_prompt(normalized):
        return False

    state = "IDLE"  # "IDLE" | "IN_SEARCH" | "IN_REPLACE" | "IN_CONTENT" | "IN_REQUEST"
    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")
        if state == "IDLE":
            if stripped == SEARCH_START_MARKER:
                state = "IN_SEARCH"
            elif stripped == CONTENT_START_MARKER:
                state = "IN_CONTENT"
            elif stripped == REQUEST_START_MARKER:
                state = "IN_REQUEST"
        elif state == "IN_SEARCH":
            if stripped == BLOCK_SEP_MARKER:
                state = "IN_REPLACE"
            elif stripped == SEARCH_END_MARKER:
                state = "IDLE"
        elif state == "IN_REPLACE":
            if stripped == SEARCH_END_MARKER:
                return True
        elif state == "IN_CONTENT":
            if stripped == CONTENT_END_MARKER:
                return True
        elif stripped == REQUEST_END_MARKER:
            state = "IDLE"
    return False


def is_request_payload(text: str) -> bool:
    normalized = normalize_newlines(text)
    if is_outgoing_prompt(normalized):
        return False

    state = "IDLE"  # "IDLE" | "IN_SEARCH" | "IN_REPLACE" | "IN_CONTENT" | "IN_REQUEST"
    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")
        if state == "IDLE":
            if stripped == REQUEST_START_MARKER:
                state = "IN_REQUEST"
            elif stripped == SEARCH_START_MARKER:
                state = "IN_SEARCH"
            elif stripped == CONTENT_START_MARKER:
                state = "IN_CONTENT"
        elif state == "IN_SEARCH":
            if stripped == BLOCK_SEP_MARKER:
                state = "IN_REPLACE"
            elif stripped == SEARCH_END_MARKER:
                state = "IDLE"
        elif state == "IN_REPLACE":
            if stripped == SEARCH_END_MARKER:
                state = "IDLE"
        elif state == "IN_CONTENT":
            if stripped == CONTENT_END_MARKER:
                state = "IDLE"
        elif stripped == REQUEST_END_MARKER:
            return True
    return False