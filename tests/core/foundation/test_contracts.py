from __future__ import annotations

import re

from ai_kit.commands.ctx import MAP_WRITE_EXAMPLE, builtin_prompt
from ai_kit.core import contracts
from ai_kit.core.foundation.contracts import (
    DELETE_DIRECTIVE_RE,
    FILE_OPS_INSTRUCTIONS,
    MOVE_DIRECTIVE_RE,
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    REQUEST_RESPONSE_MARKER,
    WATCH_IGNORE_MARKERS,
    WRITE_BLOCK_INSTRUCTIONS,
    fence_for_text,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
    normalize_newlines,
)


def test_normalize_newlines() -> None:
    assert normalize_newlines("a\r\nb\rc\n") == "a\nb\nc\n"


def test_patch_and_request_state_machines_isolate_nested_markers() -> None:
    patch_with_request_literal = (
        "FILE: src/ai_kit/core/contracts.py\n"
        "<<<<<<< SEARCH\n"
        "<<<<<<< REQUEST\n"
        "READ: foo.py\n"
        ">>>>>>> END\n"
        "=======\n"
        "<<<<<<< REQUEST\n"
        "READ: bar.py\n"
        ">>>>>>> END\n"
        ">>>>>>> REPLACE\n"
    )
    assert is_patch_payload(patch_with_request_literal)
    assert not is_request_payload(patch_with_request_literal)

    req_with_search_literal = (
        "<<<<<<< REQUEST\n"
        "GREP: foo\n"
        "<<<<<<< SEARCH\n"
        "=======\n"
        ">>>>>>> REPLACE\n"
        ">>>>>>> END\n"
    )
    assert is_request_payload(req_with_search_literal)
    assert not is_patch_payload(req_with_search_literal)


def test_write_content_and_incomplete_search_do_not_cross_trigger() -> None:
    write_payload = (
        "WRITE: docs/note.md\n"
        "<<<<<<< CONTENT\n"
        "hello\n"
        ">>>>>>> END\n"
    )
    assert is_patch_payload(write_payload)
    assert not is_request_payload(write_payload)

    req_payload = (
        "<<<<<<< REQUEST\n"
        "READ: a.py\n"
        ">>>>>>> END\n"
    )
    assert is_request_payload(req_payload)
    assert not is_patch_payload(req_payload)

    incomplete_search = (
        "FILE: a.py\n"
        "<<<<<<< SEARCH\n"
        "x = 1\n"
        ">>>>>>> REPLACE\n"
    )
    assert not is_patch_payload(incomplete_search)

    incomplete_then_request = (
        f"{incomplete_search}"
        "<<<<<<< REQUEST\n"
        "READ: a.py\n"
        ">>>>>>> END\n"
    )
    assert not is_patch_payload(incomplete_then_request)
    assert is_request_payload(incomplete_then_request)


def test_is_outgoing_prompt_ignores_markers_inside_content_and_request() -> None:
    write_with_prompt_marker = (
        "WRITE: docs/prompt.md\n"
        "<<<<<<< CONTENT\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        f"{REQUEST_RESPONSE_MARKER}\n"
        ">>>>>>> END\n"
    )
    assert not is_outgoing_prompt(write_with_prompt_marker)
    assert is_patch_payload(write_with_prompt_marker)

    outside_prompt = f"{PROMPT_OUTPUT_MARKER}\n\nWRITE: x.py\n<<<<<<< CONTENT\na\n>>>>>>> END\n"
    assert is_outgoing_prompt(outside_prompt)
    assert not is_patch_payload(outside_prompt)


def test_request_response_marker_uses_english_without_legacy_fallback() -> None:
    assert REQUEST_RESPONSE_MARKER == "### REQUEST Context (ai-kit)"

    request_block = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\n"
    new_response = f"{REQUEST_RESPONSE_MARKER}\n\n{request_block}"
    assert is_outgoing_prompt(new_response)
    assert not is_request_payload(new_response)

    old_response = f"### Контекст по запросу (ai-kit)\n\n{request_block}"
    assert not is_outgoing_prompt(old_response)
    assert is_request_payload(old_response)


def test_prompt_output_and_commit_markers_use_english_without_legacy_fallback() -> None:
    assert PROMPT_OUTPUT_MARKER == "Output rules:"
    assert "Write a concise commit message" in WATCH_IGNORE_MARKERS

    write_block = "WRITE: a.py\n<<<<<<< CONTENT\nx = 1\n>>>>>>> END\n"
    new_prompt = f"{PROMPT_OUTPUT_MARKER}\n\n{write_block}"
    assert is_outgoing_prompt(new_prompt)
    assert not is_patch_payload(new_prompt)

    legacy_prompt = f"Правила вывода:\n\n{write_block}"
    assert not is_outgoing_prompt(legacy_prompt)
    assert is_patch_payload(legacy_prompt)

    assert is_outgoing_prompt("Write a concise commit message for this diff.")
    assert not is_outgoing_prompt("Напиши краткий commit message")


def test_protocol_instructions_are_english_and_include_tools_and_scope_rule() -> None:
    cyrillic_re = re.compile(r"[а-яА-ЯёЁ]")
    for text in (
        PROMPT_OUTPUT_MARKER,
        PATCH_BLOCK_INSTRUCTIONS,
        WRITE_BLOCK_INSTRUCTIONS,
        PROTOCOL_REQUEST_INSTRUCTIONS,
        *WATCH_IGNORE_MARKERS,
    ):
        assert not cyrillic_re.search(text)

    assert "FILE: path/from/repo/root [sha:xxxxxxxx]" in PATCH_BLOCK_INSTRUCTIONS
    assert "WRITE: path/from/repo/root" in WRITE_BLOCK_INSTRUCTIONS
    assert "Tool selection:" not in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "| Tool | Purpose | Syntax |" not in PROTOCOL_REQUEST_INSTRUCTIONS
    for tool in ("GLOB:", "GREP:", "SIG:", "READ:", "TEST:"):
        assert PROTOCOL_REQUEST_INSTRUCTIONS.count(tool) == 1
    assert "::Symbol" in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "contradictions" in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "Russian" in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "[sha:xxxxxxxx]" not in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "[sha:...]" not in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "\nSIG: path/to/file\n" in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "\nREAD: path/to/file[:start-end|:line|::Symbol]\n" in PROTOCOL_REQUEST_INSTRUCTIONS
    assert "\nTEST: all|ruff|path\n" in PROTOCOL_REQUEST_INSTRUCTIONS
    for line in PROTOCOL_REQUEST_INSTRUCTIONS.splitlines():
        if line.startswith(("SIG:", "READ:")):
            assert "[sha:" not in line

    prompt_with_request_guide = f"{PROMPT_OUTPUT_MARKER}\n\n{PROTOCOL_REQUEST_INSTRUCTIONS}"
    assert is_outgoing_prompt(prompt_with_request_guide)
    assert not is_request_payload(prompt_with_request_guide)


def test_fence_helpers_and_dynamic_diff_ignore_marker() -> None:
    assert fence_for_text("plain text") == "```"
    assert fence_for_text("inline `code` and ``pair``") == "```"
    assert fence_for_text("nested\n```python\nx = 1\n```\n") == "````"
    assert fence_for_text("deep ```` fence") == "`````"

    dynamic_diff_prompt = (
        "### Diff\n"
        "````diff\n"
        "+<<<<<<< SEARCH\n"
        "+old\n"
        "+=======\n"
        "+new\n"
        "+>>>>>>> REPLACE\n"
        "````\n"
    )
    assert is_outgoing_prompt(dynamic_diff_prompt)
    assert not is_patch_payload(dynamic_diff_prompt)

    patch_mentioning_diff_header = (
        "WRITE: docs/diff_example.md\n"
        "<<<<<<< CONTENT\n"
        "### Diff\n"
        "````diff\n"
        "+x = 1\n"
        "````\n"
        ">>>>>>> END\n"
    )
    assert not is_outgoing_prompt(patch_mentioning_diff_header)
    assert is_patch_payload(patch_mentioning_diff_header)


def test_map_prompt_and_write_payload_contract_classification() -> None:
    for fast in (False, True):
        prompt = builtin_prompt("map", "python", fast=fast)
        assert is_outgoing_prompt(prompt)
        assert not is_patch_payload(prompt)
        assert not is_request_payload(prompt)

    map_write_payload = (
        "WRITE: .ai/current-map.md\n"
        "<<<<<<< CONTENT\n"
        "# Map: demo\n"
        ">>>>>>> END\n"
    )
    assert not is_outgoing_prompt(map_write_payload)
    assert is_patch_payload(map_write_payload)
    assert not is_request_payload(map_write_payload)
    assert not is_outgoing_prompt(MAP_WRITE_EXAMPLE)
    assert is_patch_payload(MAP_WRITE_EXAMPLE)
    assert not is_request_payload(MAP_WRITE_EXAMPLE)


def test_file_ops_instructions_contract_and_reexport() -> None:
    assert contracts.FILE_OPS_INSTRUCTIONS is FILE_OPS_INSTRUCTIONS
    assert "FILE_OPS_INSTRUCTIONS" in contracts.__all__
    assert not re.search(r"[а-яА-ЯёЁ]", FILE_OPS_INSTRUCTIONS)

    lines = FILE_OPS_INSTRUCTIONS.splitlines()
    assert lines == [
        "MOVE: old/path -> new/path [sha:xxxxxxxx]",
        "DELETE: path/from/repo/root [sha:xxxxxxxx]",
    ]
    assert MOVE_DIRECTIVE_RE.match(lines[0])
    assert DELETE_DIRECTIVE_RE.match(lines[1])

    assert not is_outgoing_prompt(FILE_OPS_INSTRUCTIONS)
    assert is_patch_payload(FILE_OPS_INSTRUCTIONS)

    prompt_with_file_ops = f"{PROMPT_OUTPUT_MARKER}\n\n{FILE_OPS_INSTRUCTIONS}"
    assert is_outgoing_prompt(prompt_with_file_ops)
    assert not is_patch_payload(prompt_with_file_ops)
    assert not is_request_payload(prompt_with_file_ops)
