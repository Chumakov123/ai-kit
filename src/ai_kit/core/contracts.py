from __future__ import annotations

import re

# Маркеры исходящих промптов: по ним ai-apply --watch игнорирует собственный вывод скриптов ai-*
PROMPT_OUTPUT_MARKER = "Правила вывода:"
WATCH_IGNORE_MARKERS = (
    PROMPT_OUTPUT_MARKER,
    "### Diff\n```diff",
    "This file is a merged representation",
    "# Files\n\n## File: ",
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


SEARCH_START_MARKER = "<<<<<<< SEARCH"
BLOCK_SEP_MARKER = "======="
SEARCH_END_MARKER = ">>>>>>> REPLACE"
CONTENT_START_MARKER = "<<<<<<< CONTENT"
CONTENT_END_MARKER = ">>>>>>> END"


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def is_outgoing_prompt(text: str) -> bool:
    normalized = normalize_newlines(text)
    prompt_line_re = rf"(?:^|\n){re.escape(PROMPT_OUTPUT_MARKER)}[ \t]*(?:\n|$)"
    if re.search(prompt_line_re, normalized):
        return True
    return any(marker in normalized for marker in WATCH_IGNORE_MARKERS[1:])


def is_patch_payload(text: str) -> bool:
    normalized = normalize_newlines(text)
    if is_outgoing_prompt(normalized):
        return False

    search_state = 0  # 0: none, 1: saw SEARCH, 2: saw SEP
    saw_content = False
    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")
        if stripped == SEARCH_START_MARKER:
            search_state = 1
        elif stripped == BLOCK_SEP_MARKER and search_state == 1:
            search_state = 2
        elif stripped == SEARCH_END_MARKER and search_state == 2:
            return True
        elif stripped == CONTENT_START_MARKER:
            saw_content = True
        elif stripped == CONTENT_END_MARKER and saw_content:
            return True
    return False