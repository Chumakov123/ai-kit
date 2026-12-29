from __future__ import annotations

from ai_kit.core.cli_io import estimate_tokens
from ai_kit.core.context_gc import (
    ContextGcConfig,
    TrackedMessage,
    apply_context_gc,
    build_rebuild_messages,
    count_gc_refetches,
    extract_read_paths,
)
from ai_kit.core.contracts import PATCH_REJECT_MARKER, REQUEST_RESPONSE_MARKER


def _make_request_msg(turn: int, *sections: str, eof: bool = True) -> TrackedMessage:
    parts = [REQUEST_RESPONSE_MARKER, *sections]
    if eof:
        parts.append("<!-- EOF -->")
    return TrackedMessage(role="user", content="\n\n".join(parts), turn=turn, kind="request")


def _make_assistant_msg(turn: int, text: str = "Thinking...") -> TrackedMessage:
    return TrackedMessage(role="assistant", content=text, turn=turn, kind="assistant")


def _make_file_section(
    path: str,
    body_lines: int = 100,
    *,
    sha: str = "12345678",
    extra_after: str = "",
) -> str:
    body = "\n".join(f"{i}| value_{i} = 'payload_data_line_{i}'" for i in range(1, body_lines + 1))
    section = f"## File: {path} [sha:{sha}] ({body_lines} lines)\n```python\n{body}\n```"
    if extra_after:
        section = f"{section}\n\n{extra_after}"
    return section


def _make_glob_section(pattern: str, count: int = 80) -> str:
    body = "\n".join(f"src/module_{i}/file_{i}.py" for i in range(count))
    return f"## GLOB: {pattern} ({count} found)\n```text\n{body}\n```"


def _make_grep_section(pattern: str, count: int = 60) -> str:
    body = "\n".join(f"src/mod_{i}.py:{i}: match {pattern} in long context" for i in range(count))
    return f"## GREP: {pattern} ({count} matches, context ±2)\n```text\n{body}\n```"


def _make_patch_reject_msg(
    turn: int,
    files: list[str],
    reason: str,
    *,
    extra_lines: int = 40,
) -> TrackedMessage:
    sha_lines = "\n".join(f"- `{path}` `[sha:abcdef12]`" for path in files)
    detail = [reason, *[f"context hint line {i}: expected unique match" for i in range(extra_lines)]]
    body = "\n".join(detail)
    content = (
        f"{PATCH_REJECT_MARKER}\n"
        "Патч отклонён при применении.\n"
        f"Актуальные [sha:] затронутых файлов:\n{sha_lines}\n"
        "Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE:\n"
        f"```text\n{body}\n```\n"
    )
    return TrackedMessage(role="user", content=content, turn=turn, kind="patch_reject")


def _make_verify_fail_msg(
    turn: int,
    cmd: str,
    rc: int,
    sig_line: str,
    *,
    extra_lines: int = 40,
) -> TrackedMessage:
    noise = [f"trace line {i}: internal frame details here" for i in range(extra_lines)]
    body = "\n".join([*noise, sig_line, "more trailing output"])
    content = (
        f"После применения патча проверка `{cmd}` упала (exit {rc}).\n"
        "Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE:\n"
        f"```text\n{body}\n```\n"
    )
    return TrackedMessage(role="user", content=content, turn=turn, kind="verify_fail")


def _make_initial_msg(text: str = "Initial task prompt") -> TrackedMessage:
    return TrackedMessage(role="user", content=text, turn=0, kind="initial")


def test_noop_on_empty_and_initial_only_and_empty_reply() -> None:
    msgs, stats = apply_context_gc([])
    assert msgs == []
    assert stats.triggered is False
    assert stats.saved_tokens == 0

    only_init = [_make_initial_msg("x" * 1000)]
    msgs, stats = apply_context_gc(only_init)
    assert msgs == only_init
    assert stats.triggered is False
    assert stats.before_tokens == estimate_tokens(only_init[0].content)
    assert stats.after_tokens == stats.before_tokens

    with_empty = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        TrackedMessage(role="user", content="   \r\n  ", turn=1),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_glob_section("*.py", 10)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("src/a.py", 10)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("src/b.py", 10)),
        _make_assistant_msg(5),
        _make_request_msg(5, _make_file_section("src/c.py", 10)),
    ]
    cfg = ContextGcConfig(trigger_tokens=0, min_saved_tokens=0)
    msgs, stats = apply_context_gc(with_empty, cfg)
    assert msgs[2] == with_empty[2]
    assert stats.triggered is True


def test_disabled_config_is_noop() -> None:
    messages = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        _make_request_msg(1, _make_glob_section("src/**/*.py", 120)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_file_section("a.py", 20)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("b.py", 20)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("c.py", 20)),
    ]
    cfg = ContextGcConfig(enabled=False, trigger_tokens=0, min_saved_tokens=0)
    out, stats = apply_context_gc(messages, cfg)
    assert out == messages
    assert stats.triggered is False
    assert stats.saved_tokens == 0


def test_initial_and_assistant_immutable_and_roles_preserved() -> None:
    init_like_request = _make_initial_msg(
        f"{REQUEST_RESPONSE_MARKER}\n\n{_make_glob_section('**/*.py', 150)}"
    )
    assistant_like_request = _make_assistant_msg(
        1, f"{REQUEST_RESPONSE_MARKER}\n\n{_make_grep_section('secret', 150)}"
    )
    messages = [
        init_like_request,
        assistant_like_request,
        _make_request_msg(1, _make_glob_section("src/**/*.py", 150)),
        _make_assistant_msg(2, "turn 2 answer"),
        _make_request_msg(2, _make_file_section("src/a.py", 10)),
        _make_assistant_msg(3, "turn 3 answer"),
        _make_request_msg(3, _make_file_section("src/b.py", 10)),
        _make_assistant_msg(4, "turn 4 answer"),
        _make_request_msg(4, _make_file_section("src/c.py", 10)),
    ]
    cfg = ContextGcConfig(keep_recent_turns=3, trigger_tokens=0, min_saved_tokens=100)
    out, stats = apply_context_gc(messages, cfg)
    assert stats.triggered is True
    assert out[0] == init_like_request
    assert [m.role for m in out] == [m.role for m in messages]
    for orig, new in zip(messages, out, strict=True):
        if orig.role == "assistant":
            assert new == orig


def test_keep_recent_turns_window_default_3() -> None:
    messages = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        _make_request_msg(1, _make_glob_section("t1/*.py", 120)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_glob_section("t2/*.py", 120)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_glob_section("t3/*.py", 120)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_glob_section("t4/*.py", 120)),
    ]
    cfg = ContextGcConfig(trigger_tokens=0, min_saved_tokens=100)
    out, stats = apply_context_gc(messages, cfg)
    assert stats.triggered is True
    assert stats.omitted_glob == 1
    assert "[GC: turn 1 GLOB t1/*.py omitted]" in out[2].content
    assert out[4] == messages[4]
    assert out[6] == messages[6]
    assert out[8] == messages[8]


def test_batch_thresholds_default_trigger_and_min_saved() -> None:
    # Default trigger: max(initial + 4000, int(initial * 1.5)).
    small_init = _make_initial_msg("task " * 20)
    below_trigger = [
        small_init,
        _make_assistant_msg(1),
        _make_request_msg(1, _make_glob_section("*.py", 120)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_file_section("a.py", 10)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("b.py", 10)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("c.py", 10)),
    ]
    out, stats = apply_context_gc(below_trigger)
    assert out == below_trigger
    assert stats.triggered is False
    assert stats.saved_tokens == 0

    # Large init triggers default multiplier rule: int(initial * 1.5) > initial + 4000.
    big_init = _make_initial_msg("a" * 30000)  # ~10000 tokens -> trigger 15000
    below_mult = [
        big_init,
        _make_assistant_msg(1),
        _make_request_msg(1, _make_glob_section("*.py", 160)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_file_section("a.py", 10)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("b.py", 10)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("c.py", 10)),
    ]
    out_mult, stats_mult = apply_context_gc(below_mult)
    assert out_mult == below_mult
    assert stats_mult.triggered is False

    # Explicit trigger passes, but min_saved_tokens=1000 blocks small cleanup.
    above_trigger_small_save = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        _make_request_msg(1, _make_glob_section("*.py", 10)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_file_section("a.py", 10)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("b.py", 10)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("c.py", 10)),
    ]
    out_save, stats_save = apply_context_gc(
        above_trigger_small_save,
        ContextGcConfig(trigger_tokens=10, min_saved_tokens=1000),
    )
    assert out_save == above_trigger_small_save
    assert stats_save.triggered is False
    assert stats_save.saved_tokens == 0


def test_all_five_markers_and_keep_unsuperseded_and_last_error() -> None:
    sig_block = "### Signatures `src/superseded.py`\n```python\ndef foo(): ...\n```"
    messages = [
        _make_initial_msg("task"),
        _make_assistant_msg(1),
        _make_request_msg(
            1,
            _make_glob_section("src/**/*.py", 100),
            _make_grep_section("foo | src/ai_kit", 80),
            _make_file_section("src/superseded.py", 120, extra_after=sig_block),
            _make_file_section("src/keep_me.py", 40),
            _make_file_section("src/unchanged_only.py", 40),
        ),
        _make_assistant_msg(2),
        _make_patch_reject_msg(
            2,
            ["src/a.py", "src/b.py"],
            "[1] src/a.py: SEARCH block not found",
            extra_lines=50,
        ),
        _make_assistant_msg(3),
        _make_verify_fail_msg(
            3,
            "pytest tests/test_a.py",
            1,
            "FAILED tests/test_a.py::test_x - AssertionError: 1 != 2",
            extra_lines=50,
        ),
        _make_assistant_msg(4),
        _make_verify_fail_msg(
            4,
            "pytest tests/test_b.py",
            1,
            "FAILED tests/test_b.py::test_y - ValueError: boom",
            extra_lines=20,
        ),
        _make_assistant_msg(5),
        _make_request_msg(5, _make_file_section("src/superseded.py", 50, sha="87654321")),
        _make_assistant_msg(6),
        _make_request_msg(
            6,
            "## File: src/unchanged_only.py:1-40 — UNCHANGED [sha:12345678]",
        ),
        _make_assistant_msg(7),
        _make_request_msg(7, _make_file_section("src/latest.py", 20)),
    ]
    cfg = ContextGcConfig(keep_recent_turns=3, trigger_tokens=10, min_saved_tokens=100)
    out, stats = apply_context_gc(messages, cfg)

    assert stats.triggered is True
    assert stats.omitted_glob == 1
    assert stats.omitted_grep == 1
    assert stats.superseded_reads == 1
    assert stats.superseded_rejects == 1
    assert stats.superseded_verify == 1
    assert stats.masked_sections == 5
    assert stats.masked_messages == 3
    assert stats.saved_tokens == stats.before_tokens - stats.after_tokens
    assert stats.saved_tokens >= 100

    turn1 = out[2].content
    assert "[GC: turn 1 GLOB src/**/*.py omitted]" in turn1
    assert "[GC: turn 1 GREP foo | src/ai_kit omitted]" in turn1
    assert "[GC: turn 1 READ src/superseded.py superseded by turn 5]" in turn1
    assert "### Signatures `src/superseded.py`" not in turn1
    assert "## File: src/keep_me.py" in turn1
    assert "## File: src/unchanged_only.py" in turn1

    assert out[4].content == (
        "[GC: turn 2 PATCH Rejected (src/a.py, src/b.py: SEARCH block not found) superseded]"
    )
    assert out[6].content == (
        "[GC: turn 3 verify FAIL (pytest tests/test_a.py, exit 1: "
        "FAILED tests/test_a.py::test_x - AssertionError: 1 != 2) superseded]"
    )
    # Latest active error (turn 4) is NOT masked even though it is at cutoff boundary.
    assert out[8] == messages[8]

    # Idempotency: second run does nothing.
    out2, stats2 = apply_context_gc(out, cfg)
    assert out2 == out
    assert stats2.triggered is False
    assert stats2.saved_tokens == 0
    assert stats2.masked_sections == 0


def test_crlf_and_windows_paths_and_dotfile_preservation() -> None:
    req1 = _make_request_msg(
        1,
        _make_file_section(r"src\pkg\mod.py", 120),
        _make_file_section(".env", 20),
    )
    req1_crlf = TrackedMessage(
        role=req1.role,
        content=req1.content.replace("\n", "\r\n"),
        turn=req1.turn,
        kind=req1.kind,
    )
    req5 = _make_request_msg(5, _make_file_section("src/pkg/mod.py", 40))
    messages = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        req1_crlf,
        _make_assistant_msg(2),
        _make_request_msg(2, _make_file_section("x.py", 5)),
        _make_assistant_msg(3),
        _make_request_msg(3, _make_file_section("y.py", 5)),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("z.py", 5)),
        _make_assistant_msg(5),
        req5,
    ]
    cfg = ContextGcConfig(keep_recent_turns=3, trigger_tokens=10, min_saved_tokens=100)
    out, stats = apply_context_gc(messages, cfg)
    assert stats.triggered is True
    assert "\r" not in out[2].content
    assert "[GC: turn 1 READ src/pkg/mod.py superseded by turn 5]" in out[2].content
    assert "## File: .env" in out[2].content


def test_headers_inside_code_fences_are_ignored() -> None:
    tricky_body = (
        "1| example = '''\n"
        "2| ## File: fake/inside.py [sha:00000000] (99 lines)\n"
        "3| ## GLOB: fake/** (10 found)\n"
        "4| '''\n"
    )
    fenced_section = (
        "## File: src/real.py [sha:11111111] (4 lines)\n"
        f"````python\n{tricky_body}````"
    )
    assert extract_read_paths(fenced_section.replace("\n", "\r\n")) == {"src/real.py"}

    tricky_unchanged = "## File: src\\real.py:10-20 — UNCHANGED [sha:11111111]"
    assert extract_read_paths(tricky_unchanged) == {"src/real.py"}
    assert extract_read_paths("") == set()


def test_out_of_range_file_header_does_not_supersede_prior_read() -> None:
    out_of_range = "## File: src/a.py [sha:12345678] (line 999 out of range, file has 100 lines)"
    assert extract_read_paths(out_of_range) == set()

    messages = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        _make_request_msg(1, _make_file_section("src/a.py", 120)),
        _make_assistant_msg(2),
        _make_request_msg(2, _make_glob_section("*.py", 100)),
        _make_assistant_msg(3),
        _make_request_msg(3, out_of_range),
        _make_assistant_msg(4),
        _make_request_msg(4, _make_file_section("src/b.py", 10)),
    ]
    cfg = ContextGcConfig(keep_recent_turns=1, trigger_tokens=10, min_saved_tokens=50)
    out, stats = apply_context_gc(messages, cfg)
    assert stats.triggered is True
    assert stats.superseded_reads == 0
    assert "## File: src/a.py" in out[2].content


def test_count_gc_refetches() -> None:
    messages = [
        _make_initial_msg("init"),
        _make_assistant_msg(1),
        TrackedMessage(
            role="user",
            turn=1,
            content=(
                f"{REQUEST_RESPONSE_MARKER}\r\n\r\n"
                "[GC: turn 1 READ src/a.py superseded by turn 5]\r\n\r\n"
                "[GC: turn 1 READ src/b.py superseded by turn 6]"
            ),
        ),
    ]
    resp = (
        f"{REQUEST_RESPONSE_MARKER}\r\n\r\n"
        "## File: src\\a.py [sha:12345678] (10 lines)\r\n"
        "## File: src/c.py [sha:12345678] (10 lines)"
    )
    assert count_gc_refetches(messages, resp) == 1
    assert count_gc_refetches(messages, "") == 0
    assert count_gc_refetches([], resp) == 0


def test_build_rebuild_messages_preserves_alternation_and_tail() -> None:
    history = [
        _make_initial_msg("old init"),
        _make_assistant_msg(1, "a1"),
        _make_request_msg(1, "## File: a.py [sha:12345678] (1 line)"),
        _make_assistant_msg(2, "a2"),
        _make_request_msg(2, "## File: b.py [sha:12345678] (1 line)"),
        _make_assistant_msg(3, "a3"),
        _make_request_msg(3, "## File: c.py [sha:12345678] (1 line)"),
        _make_assistant_msg(4, "a4"),
        _make_request_msg(4, "## File: d.py [sha:12345678] (1 line)"),
    ]
    rebuilt = build_rebuild_messages("fresh\r\ncontext", history, keep_recent_turns=2)
    assert rebuilt[0] == TrackedMessage(
        role="user", content="fresh\ncontext", turn=0, kind="initial"
    )
    assert [(m.role, m.turn) for m in rebuilt[1:]] == [
        ("assistant", 3),
        ("user", 3),
        ("assistant", 4),
        ("user", 4),
    ]

    # Empty fresh_context returns original history unchanged.
    assert build_rebuild_messages("   ", history, keep_recent_turns=2) == history

    # keep_recent_turns=0 keeps only fresh initial message.
    assert build_rebuild_messages("fresh", history, keep_recent_turns=0) == [
        TrackedMessage(role="user", content="fresh", turn=0, kind="initial")
    ]

    # Leading orphan user message in tail is dropped to preserve user/assistant alternation.
    odd_history = [
        _make_initial_msg("old"),
        TrackedMessage(role="user", content="orphan", turn=3),
        _make_assistant_msg(4, "a4"),
        _make_request_msg(4, "## File: d.py [sha:12345678] (1 line)"),
    ]
    rebuilt_odd = build_rebuild_messages("fresh", odd_history, keep_recent_turns=2)
    assert [(m.role, m.turn) for m in rebuilt_odd] == [
        ("user", 0),
        ("assistant", 4),
        ("user", 4),
    ]
