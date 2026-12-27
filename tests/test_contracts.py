from __future__ import annotations

from ai_kit.core.contracts import (
    PROMPT_OUTPUT_MARKER,
    REQUEST_RESPONSE_MARKER,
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
