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


def is_outgoing_prompt(text: str) -> bool:
    prompt_line_re = rf"(?:^|\n){re.escape(PROMPT_OUTPUT_MARKER)}[ \t]*(?:\n|$)"
    if re.search(prompt_line_re, text):
        return True
    return any(marker in text for marker in WATCH_IGNORE_MARKERS[1:])


def is_patch_payload(text: str) -> bool:
    if is_outgoing_prompt(text):
        return False
    if "<<<<<<< SEARCH" in text and ">>>>>>> REPLACE" in text:
        return True
    return "<<<<<<< CONTENT" in text and ">>>>>>> END" in text