from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.core import patcher as patcher_mod
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    DELETE_DIRECTIVE_RE,
    MOVE_DIRECTIVE_RE,
    PROMPT_OUTPUT_MARKER,
    REQUEST_RESPONSE_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
)
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.patcher import (
    PatchFailure,
    PatchOp,
    _format_link,
    _load_target,
    _print_diff_summary,
    apply_patch_text,
    find_indent_agnostic_match,
    find_trimmed_eol_match,
    parse_patch_ops,
    read_safe_repo_bytes,
    reindent_replace,
)
from ai_kit.core.verify_output import format_search_miss_hint


def _patch_block(path: str, search: str, replace: str, *, sha: str | None = None) -> str:
    header = f"FILE: {path}" + (f" [sha:{sha}]" if sha else "")
    return (
        f"{header}\n"
        f"{SEARCH_START_MARKER}\n"
        f"{search}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{replace}\n"
        f"{SEARCH_END_MARKER}\n"
    )


def _write_block(path: str, content: str, *, directive: str = "WRITE") -> str:
    return (
        f"{directive}: {path}\n"
        f"{CONTENT_START_MARKER}\n"
        f"{content}\n"
        f"{CONTENT_END_MARKER}\n"
    )


def _try_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not supported in this environment")


# ---------------------------------------------------------------------------
# parse_patch_ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n\t\r\n", "just some notes without blocks"])
def test_parse_patch_ops_empty_or_prose(text: str):
    assert parse_patch_ops(text) == []


def test_parse_patch_ops_crlf_bare_cr_trailing_ws_and_no_final_newline():
    raw = (
        "FILE: `src/app.py` [sha:ABCDEF12]   \r\n"
        f"{SEARCH_START_MARKER}  \t\r\n"
        "old\r"
        f"{BLOCK_SEP_MARKER}\t \r\n"
        "new\r\n"
        f"{SEARCH_END_MARKER}   "
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 1
    op = ops[0]
    assert op.op_type == "PATCH"
    assert op.directive == "FILE"
    assert op.rel_path == "src/app.py"
    assert op.expected_sha == "abcdef12"
    assert op.search_block == "old"
    assert op.replace_block == "new"


def test_parse_patch_ops_heading_and_empty_blocks():
    raw = (
        "## `src/Main.kt`\n"
        f"{SEARCH_START_MARKER}\n"
        "drop_me\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"{SEARCH_END_MARKER}\n"
        "NEW_FILE: empty.txt\n"
        f"{CONTENT_START_MARKER}\n"
        f"{CONTENT_END_MARKER}"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 2
    assert ops[0].op_type == "PATCH"
    assert ops[0].rel_path == "src/Main.kt"
    assert ops[0].expected_sha is None
    assert ops[0].replace_block == ""
    assert ops[1].op_type == "WRITE"
    assert ops[1].directive == "NEW_FILE"
    assert ops[1].rel_path == "empty.txt"
    assert ops[1].replace_block == ""


def test_parse_patch_ops_directives_inside_blocks_are_data():
    raw = (
        "FILE: outer.py\n"
        f"{SEARCH_START_MARKER}\n"
        "FILE: fake.py\n"
        "## Heading.kt\n"
        f"{BLOCK_SEP_MARKER}\n"
        "  WRITE: fake2.py\n"
        "\tNEW_FILE: fake3.py\n"
        "## ReplaceHeading.kt\n"
        f"{SEARCH_END_MARKER}\n"
        "WRITE: doc.md\n"
        f"{CONTENT_START_MARKER}\n"
        "  FILE: inside_content.py\n"
        "## InsideHeading.md\n"
        f"{CONTENT_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 2
    assert ops[0].rel_path == "outer.py"
    assert ops[0].search_block == "FILE: fake.py\n## Heading.kt"
    assert ops[0].replace_block == "  WRITE: fake2.py\n\tNEW_FILE: fake3.py\n## ReplaceHeading.kt"
    assert ops[1].rel_path == "doc.md"
    assert ops[1].replace_block == "  FILE: inside_content.py\n## InsideHeading.md"


@pytest.mark.parametrize(
    "bad_text",
    [
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{BLOCK_SEP_MARKER}\nnew\n",
        f"WRITE: a.py\n{CONTENT_START_MARKER}\nbody\n",
        f"{BLOCK_SEP_MARKER}\n",
        f"{SEARCH_END_MARKER}\n",
        f"{CONTENT_END_MARKER}\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{SEARCH_END_MARKER}\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{CONTENT_END_MARKER}\n",
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n"
            f"{BLOCK_SEP_MARKER}\n{BLOCK_SEP_MARKER}\n{SEARCH_END_MARKER}\n"
        ),
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n"
            f"{BLOCK_SEP_MARKER}\nnew\n{CONTENT_END_MARKER}\ntrailing text\n"
        ),
        (
            f"WRITE: a.py\n{CONTENT_START_MARKER}\nbody\n"
            f"{BLOCK_SEP_MARKER}\n{CONTENT_END_MARKER}\n"
        ),
        f"WRITE: a.py\n{CONTENT_START_MARKER}\nbody\n{SEARCH_END_MARKER}\n",
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n"
            f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
        ),
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n"
            f"{CONTENT_START_MARKER}\nb\n{CONTENT_END_MARKER}\n"
        ),
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{BLOCK_SEP_MARKER}\nnew\n"
            f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
        ),
        (
            f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{BLOCK_SEP_MARKER}\nnew\n"
            f"{CONTENT_START_MARKER}\nb\n{CONTENT_END_MARKER}\n"
        ),
        (
            f"WRITE: a.py\n{CONTENT_START_MARKER}\na\n"
            f"{CONTENT_START_MARKER}\nb\n{CONTENT_END_MARKER}\n"
        ),
        (
            f"WRITE: a.py\n{CONTENT_START_MARKER}\na\n"
            f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
        ),
        "FILE: a.py\n",
    ],
)
def test_parse_patch_ops_malformed_emits_error_op(bad_text: str):
    ops = parse_patch_ops(bad_text)
    assert any(op.op_type == "ERROR" for op in ops)


def test_parse_patch_ops_consecutive_directives_and_heading_emit_error():
    raw = (
        "FILE: orphan.py\n"
        "## Second.py\n"
        f"{SEARCH_START_MARKER}\n"
        "a\n"
        f"{BLOCK_SEP_MARKER}\n"
        "b\n"
        f"{SEARCH_END_MARKER}\n"
        "FILE: orphan2.py\n"
        "FILE: real.py\n"
        f"{SEARCH_START_MARKER}\n"
        "c\n"
        f"{BLOCK_SEP_MARKER}\n"
        "d\n"
        f"{SEARCH_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 4
    assert ops[0].op_type == "ERROR"
    assert ops[0].rel_path == "orphan.py"
    assert ops[1].op_type == "PATCH"
    assert ops[1].rel_path == "Second.py"
    assert ops[2].op_type == "ERROR"
    assert ops[2].rel_path == "orphan2.py"
    assert ops[3].op_type == "PATCH"
    assert ops[3].rel_path == "real.py"


# ---------------------------------------------------------------------------
# read_safe_repo_bytes (SKY-D325)
# ---------------------------------------------------------------------------


def test_read_safe_repo_bytes_validates_bounds_symlinks_type_and_size(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")

    ok = repo / "ok.txt"
    ok.write_bytes(b"hello")
    assert read_safe_repo_bytes(repo, ok) == b"hello"

    # Outside repo
    with pytest.raises(OSError, match="вне репозитория"):
        read_safe_repo_bytes(repo, outside)

    # Directory
    subdir = repo / "sub"
    subdir.mkdir()
    with pytest.raises(OSError, match="обычным файлом"):
        read_safe_repo_bytes(repo, subdir)

    # Size limit
    big = repo / "big.txt"
    big.write_bytes(b"x" * 20)
    with pytest.raises(OSError, match="слишком большой"):
        read_safe_repo_bytes(repo, big, max_bytes=10)

    # Symlink file
    link = repo / "link.txt"
    _try_symlink(link, outside)
    with pytest.raises(OSError, match="небезопасный путь"):
        read_safe_repo_bytes(repo, link)


def test_read_safe_repo_bytes_rejects_oversized_during_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "grow.txt"
    target.write_bytes(b"0123456789ABCDEF")

    real_fstat = patcher_mod.os.fstat

    class FakeStat:
        def __init__(self, real: object) -> None:
            self.st_mode = real.st_mode
            self.st_size = 5

    monkeypatch.setattr(patcher_mod.os, "fstat", lambda fd: FakeStat(real_fstat(fd)))
    with pytest.raises(OSError, match="слишком большой"):
        read_safe_repo_bytes(repo, target, max_bytes=10)


def test_load_target_defaults_to_parent_when_repo_root_omitted(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("hi\r\n", encoding="utf-8")
    states: dict[Path, patcher_mod.FileState] = {}
    st = _load_target(states, f)
    assert st.eol == "\r\n"
    assert st.content == "hi\n"


# ---------------------------------------------------------------------------
# Matchers & reindent
# ---------------------------------------------------------------------------


def test_find_indent_agnostic_match_edge_cases():
    assert find_indent_agnostic_match("a\nb\n", "   \n")[0] is None
    assert find_indent_agnostic_match("a\n", "a\nb\nc\n")[0] is None
    assert find_indent_agnostic_match("  a\n  b\n\n  c\n", "a\nb\nc\n")[0] is None
    assert find_indent_agnostic_match("  a\n\n  b\n", "a\nx\nb\n")[0] is None
    assert find_indent_agnostic_match("  a\n  x\n  b\n", "a\n\nb\n")[0] is None
    assert find_indent_agnostic_match("  a\n    a\n", "a\n") == (None, 2)


def test_find_trimmed_eol_match_edge_cases():
    assert find_trimmed_eol_match("a\n", "") == (None, 0)
    assert find_trimmed_eol_match("a\n", "a\nb\n") == (None, 0)
    assert find_trimmed_eol_match("x  \ny\nx\ny   \n", "x\ny") == (None, 2)
    assert find_trimmed_eol_match("a  \nb\nc\n", "a\nb") == ((0, 2), 1)


def test_reindent_replace_variants():
    assert reindent_replace("", "  ", "    ") == ""
    assert reindent_replace("a\n\nb", "", "    ") == "    a\n\n    b"
    assert reindent_replace("    a\n      b", "  ", "      ") == "        a\n          b"
    assert reindent_replace(" x\n  y", "  ", "    ") == "   x\n    y"
    assert reindent_replace("    a\n  b", "    ", "  ") == "  a\nb"


# ---------------------------------------------------------------------------
# apply_patch_text
# ---------------------------------------------------------------------------


def test_tier1_exact_patch_with_sha(tmp_path: Path):
    target = tmp_path / "Foo.kt"
    target.write_text('fun greet() {\n    println("old")\n}\n', encoding="utf-8")
    sha = norm_sha8(target.read_text(encoding="utf-8"))

    patch = _patch_block("Foo.kt", '    println("old")', '    println("new")', sha=sha)
    assert apply_patch_text(patch, tmp_path) == 0
    assert 'println("new")' in target.read_text(encoding="utf-8")


def test_sha_drift_aborts_atomically(tmp_path: Path):
    a = tmp_path / "A.kt"
    b = tmp_path / "B.kt"
    a.write_text("val a = 1\n", encoding="utf-8")
    b.write_text("val b = 1\n", encoding="utf-8")

    patch = (
        _patch_block("A.kt", "val a = 1", "val a = 2")
        + _patch_block("B.kt", "val b = 1", "val b = 2", sha="deadbeef")
    )
    assert apply_patch_text(patch, tmp_path) == 1
    assert a.read_text(encoding="utf-8") == "val a = 1\n"
    assert b.read_text(encoding="utf-8") == "val b = 1\n"


def test_tier1_empty_replace_deletes_line(tmp_path: Path):
    target = tmp_path / "lines.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")
    assert apply_patch_text(_patch_block("lines.txt", "two", ""), tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "one\nthree\n"


def test_tier2_matches_whole_lines_only_and_deletes(tmp_path: Path):
    target = tmp_path / "Sample.kt"
    target.write_text("val max_x = 1   \nval y = 0\nx = 1   \nval y = 0\n", encoding="utf-8")

    patch = _patch_block("Sample.kt", "x = 1\nval y = 0", "x = 2\nval y = 0")
    assert apply_patch_text(patch, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "val max_x = 1   \nval y = 0\nx = 2\nval y = 0\n"

    assert apply_patch_text(_patch_block("Sample.kt", "x = 2\nval y = 0", ""), tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "val max_x = 1   \nval y = 0\n"


def test_tier2_ambiguous_rejected(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_text("x = 1  \ny = 2\nx = 1   \ny = 2  \n", encoding="utf-8")
    assert apply_patch_text(_patch_block("dup.txt", "x = 1\ny = 2", "z = 3"), tmp_path) == 1


def test_tier3_indent_agnostic_reindents_replace_and_deletes(tmp_path: Path):
    target = tmp_path / "Screen.kt"
    target.write_text(
        "class Screen {\n        fun render() {\n            val x = 1\n        }\n}\n",
        encoding="utf-8",
    )

    patch = _patch_block(
        "Screen.kt",
        "fun render() {\n    val x = 1\n}",
        "fun render() {\n    val x = 2\n}",
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert (
        "        fun render() {\n            val x = 2\n        }"
        in target.read_text(encoding="utf-8")
    )

    delete_patch = _patch_block("Screen.kt", "fun render() {\n    val x = 2\n}", "")
    assert apply_patch_text(delete_patch, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "class Screen {\n}\n"


def test_tier3_reindent_handles_tabs_and_spaces_and_ambiguity(tmp_path: Path):
    target = tmp_path / "Tabbed.kt"
    target.write_text("class T {\n\tval a = 1\n\tval b = 2\n}\n", encoding="utf-8")

    patch = _patch_block(
        "Tabbed.kt",
        "  val a = 1\n  val b = 2",
        "  val a = 1\n  val b = 3",
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert "\tval a = 1\n\tval b = 3\n" in target.read_text(encoding="utf-8")

    amb = tmp_path / "Amb.kt"
    amb.write_text("  val a = 1\n  val b = 2\n    val a = 1\n    val b = 2\n", encoding="utf-8")
    amb_patch = _patch_block("Amb.kt", "val a = 1\nval b = 2", "val a = 9\nval b = 9")
    assert apply_patch_text(amb_patch, tmp_path) == 1


def test_write_protects_existing_outside_ai_dir(tmp_path: Path):
    target = tmp_path / "Main.kt"
    target.write_text("original", encoding="utf-8")

    patch = _write_block("Main.kt", "overwritten")
    assert apply_patch_text(patch, tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "original"
    assert apply_patch_text(patch, tmp_path, force_write=True) == 0
    assert target.read_text(encoding="utf-8") == "overwritten\n"


def test_apply_content_requires_write_or_new_file_directive(tmp_path: Path):
    patch = _write_block("a.py", "print(1)", directive="FILE")
    assert apply_patch_text(patch, tmp_path) == 1
    assert not (tmp_path / "a.py").exists()


def test_apply_mixed_request_and_watch_prompt_and_missing_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    prompt = (
        "You are a Senior Python developer.\nOutput rules:\n"
        f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
    )
    assert apply_patch_text(prompt, tmp_path, mode="watch") == 2
    assert capsys.readouterr().err == ""

    mixed = (
        "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\n"
        + _patch_block("a.py", "old", "new")
    )
    assert apply_patch_text(mixed, tmp_path) == 1
    assert "Смешанный" in capsys.readouterr().err

    no_header = f"{SEARCH_START_MARKER}\na\n{BLOCK_SEP_MARKER}\nb\n{SEARCH_END_MARKER}\n"
    assert apply_patch_text(no_header, tmp_path) == 1


def test_apply_multiple_ops_same_file_write_then_patch_and_line_shift(tmp_path: Path):
    target = tmp_path / "multi.py"
    target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    # Patch bottom first, then expand top so prev.line shifts
    patch = (
        _patch_block("multi.py", "c = 3", "c = 30")
        + _patch_block("multi.py", "a = 1", "a = 10\na2 = 11")
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "a = 10\na2 = 11\nb = 2\nc = 30\n"

    # Two consecutive WRITE ops on same file
    two_writes = _write_block("new.txt", "first", directive="NEW_FILE") + _write_block(
        "new.txt", "second", directive="WRITE"
    )
    assert apply_patch_text(two_writes, tmp_path) == 0
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "second\n"


def test_apply_rejects_oversized_file_on_patch_and_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "big.txt"
    target.write_text("hello world 1234567890\n", encoding="utf-8")
    monkeypatch.setattr(patcher_mod, "MAX_PATCH_FILE_BYTES", 8)

    assert apply_patch_text(_patch_block("big.txt", "hello", "hi"), tmp_path) == 1
    assert apply_patch_text(_write_block("big.txt", "hi"), tmp_path, force_write=True) == 1


def test_apply_snapshot_writer_and_write_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "x.txt"
    target.write_text("old\n", encoding="utf-8")
    fake_snap = tmp_path / ".ai" / "undo" / "snap1"
    out: list[Path] = []

    def ok_writer(root: Path, pending: list[object]) -> Path:
        assert len(pending) == 1
        return fake_snap

    rc = apply_patch_text(
        _patch_block("x.txt", "old", "new"),
        tmp_path,
        out_snapshot=out,
        snapshot_writer=ok_writer,
    )
    assert rc == 0
    assert out == [fake_snap]

    def fail_writer(root: Path, pending: list[object]) -> Path:
        raise OSError("snap fail")

    assert (
        apply_patch_text(
            _patch_block("x.txt", "new", "newer"),
            tmp_path,
            snapshot_writer=fail_writer,
        )
        == 1
    )
    assert target.read_text(encoding="utf-8") == "new\n"

    real_write_bytes = Path.write_bytes

    def fail_write(self: Path, data: bytes) -> int:
        if self == target.resolve():
            raise OSError("ro fs")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_write)
    assert apply_patch_text(_patch_block("x.txt", "new", "newer"), tmp_path) == 1


def test_apply_dry_run_partial_and_diff_summary_helpers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "app.py"
    target.write_text("def f():\n    if True:\n        x = 1\n", encoding="utf-8")

    # dry-run with T3 + partial error returns 1 without modifying disk
    patch = _patch_block("app.py", "if True:\n    x = 1", "if True:\n    x = 2") + _patch_block(
        "missing.py", "a", "b"
    )
    assert apply_patch_text(patch, tmp_path, dry_run=True, partial=True) == 1
    assert "T3-indent" in capsys.readouterr().out
    assert target.read_text(encoding="utf-8") == "def f():\n    if True:\n        x = 1\n"

    # miss hint is printed on stderr
    assert apply_patch_text(_patch_block("app.py", "def f():\n    x = 99", "pass"), tmp_path) == 1
    assert "SEARCH-блок не найден" in capsys.readouterr().err

    # diff summary for long new file (>40 lines) and modified file without trailing newline
    long_body = "\n".join(f"line_{i}" for i in range(45))
    states = {
        tmp_path / "long.txt": patcher_mod.FileState(
            content=long_body, orig=None, eol="\n", existed=False, written=True
        ),
        tmp_path / "notrail.txt": patcher_mod.FileState(
            content="b", orig="a", eol="\n", existed=True, written=True
        ),
    }
    _print_diff_summary(tmp_path, states)
    out = capsys.readouterr().out
    assert "... ещё 5 строк" in out
    assert "notrail.txt" in out

    # _format_link plain label for jetbrains / non-tty
    assert _format_link(target, 12, is_jetbrains=True) == "app.py:12"
    assert _format_link(target, 12, is_jetbrains=False) == "app.py:12"


def test_apply_patch_text_records_non_security_out_errors(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("def greet():\n    x = 1\n    return x\n", encoding="utf-8")
    actual_sha = norm_sha8(target.read_text(encoding="utf-8"))

    # SEARCH miss populates hint and actual_sha with is_security=False
    miss_errors: list[PatchFailure] = []
    rc = apply_patch_text(
        _patch_block("app.py", "def greet():\n    x = 999\n    return x", "pass"),
        tmp_path,
        out_errors=miss_errors,
    )
    assert rc == 1
    assert len(miss_errors) == 1
    assert miss_errors[0].is_security is False
    assert miss_errors[0].rel_path == "app.py"
    assert miss_errors[0].actual_sha == actual_sha
    assert "Actual lines on disk" in miss_errors[0].hint
    assert "copy into SEARCH:" in miss_errors[0].hint

    # SHA drift populates actual_sha with is_security=False
    drift_errors: list[PatchFailure] = []
    assert (
        apply_patch_text(
            _patch_block("app.py", "x = 1", "x = 2", sha="deadbeef"),
            tmp_path,
            out_errors=drift_errors,
        )
        == 1
    )
    assert len(drift_errors) == 1
    assert drift_errors[0].is_security is False
    assert drift_errors[0].actual_sha == actual_sha


def test_apply_patch_text_marks_security_errors_without_hint_or_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    existing = repo / "secret.py"
    existing.write_text("API_KEY = 'do-not-leak'\n", encoding="utf-8")
    bad_utf8 = repo / "bin.dat"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    big = repo / "big.txt"
    big.write_text("BIG_CONTENT_LINE\n" * 5, encoding="utf-8")
    subdir = repo / "dir"
    subdir.mkdir()
    link = repo / "sym.txt"
    _try_symlink(link, outside)

    monkeypatch.setattr(patcher_mod, "MAX_PATCH_FILE_BYTES", 20)

    cases = [
        _patch_block("../outside.txt", "TOP", "X"),
        _patch_block("sym.txt", "TOP", "X"),
        _write_block(".ai/undo/snap/f.txt", "x"),
        _patch_block("dir", "a", "b"),
        _patch_block("big.txt", "BIG", "SMALL"),
        _patch_block("bin.dat", "a", "b"),
        _write_block("secret.py", "overwrite"),
    ]
    for payload in cases:
        errors: list[PatchFailure] = []
        assert apply_patch_text(payload, repo, out_errors=errors) == 1
        assert len(errors) == 1
        assert errors[0].is_security is True
        assert errors[0].hint == ""
        assert errors[0].actual_sha is None


# ---------------------------------------------------------------------------
# Parse diagnostics in PatchFailure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected_rel", "expected_reason_part", "expected_hint_line"),
    [
        (
            f"FILE: src/a.py\n{SEARCH_START_MARKER}\nold\n{CONTENT_END_MARKER}\n",
            "src/a.py",
            f"FILE: src/a.py (line 4): неожиданный маркер '{CONTENT_END_MARKER}' внутри SEARCH",
            f"> 4 | {CONTENT_END_MARKER}",
        ),
        (
            (
                f"FILE: src/b.py\n{SEARCH_START_MARKER}\nold\n"
                f"{BLOCK_SEP_MARKER}\nnew\n{CONTENT_END_MARKER}\nextra prose\n"
            ),
            "src/b.py",
            f"ожидался '{SEARCH_END_MARKER}'",
            f"> 6 | {CONTENT_END_MARKER}",
        ),
        (
            f"WRITE: docs/note.md\n{CONTENT_START_MARKER}\nbody\n{SEARCH_END_MARKER}\n",
            "docs/note.md",
            f"ожидался '{CONTENT_END_MARKER}'",
            f"> 4 | {SEARCH_END_MARKER}",
        ),
    ],
)
def test_parse_error_unexpected_marker_inside_blocks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payload: str,
    expected_rel: str,
    expected_reason_part: str,
    expected_hint_line: str,
):
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.is_security is False
    assert err.rel_path == expected_rel
    assert "\n" not in err.reason
    assert expected_reason_part in err.reason
    assert expected_hint_line in err.hint

    stderr = capsys.readouterr().err
    assert f"❌ [1] {err.reason}" in stderr
    assert err.hint in stderr
    assert err.reason.count(expected_rel) == 1


def test_indented_markers_inside_blocks_are_treated_as_data():
    raw = (
        "FILE: outer.py\n"
        f"{SEARCH_START_MARKER}\n"
        f"  {CONTENT_END_MARKER}\n"
        f"    {BLOCK_SEP_MARKER}\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"  {SEARCH_END_MARKER}\n"
        f"{SEARCH_END_MARKER}\n"
        "WRITE: doc.md\n"
        f"{CONTENT_START_MARKER}\n"
        f"  {SEARCH_END_MARKER}\n"
        f"\t{BLOCK_SEP_MARKER}\n"
        f"{CONTENT_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 2
    assert all(op.op_type != "ERROR" for op in ops)
    assert ops[0].search_block == f"  {CONTENT_END_MARKER}\n    {BLOCK_SEP_MARKER}"
    assert ops[0].replace_block == f"  {SEARCH_END_MARKER}"
    assert ops[1].replace_block == f"  {SEARCH_END_MARKER}\n\t{BLOCK_SEP_MARKER}"


def test_parse_error_stray_marker_before_first_directive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    payload = f"{BLOCK_SEP_MARKER}\nFILE: a.py\n"
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert len(errors) == 2

    stray = errors[0]
    assert stray.rel_path == ""
    assert stray.reason == (
        f"без активного FILE:/WRITE: (line 1): лишний маркер '{BLOCK_SEP_MARKER}' вне блока"
    )
    assert f"> 1 | {BLOCK_SEP_MARKER}" in stray.hint
    assert "  2 | FILE: a.py" in stray.hint

    stderr = capsys.readouterr().err
    assert f"❌ [1] {stray.reason}" in stderr
    assert stray.hint in stderr


def test_parse_error_unclosed_block_at_eof_shows_last_non_empty_lines(tmp_path: Path):
    (tmp_path / "ok.py").write_text("a\n", encoding="utf-8")
    payload = (
        _patch_block("ok.py", "a", "b")
        + "FILE: broken.py\n"
        + f"{SEARCH_START_MARKER}\n"
        + "line1\n"
        + "line2\n"
        + "line3\n"
        + "\n\n"
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.rel_path == "broken.py"
    assert err.reason == "FILE: broken.py (line 11): незакрытый SEARCH-блок"
    assert "ok.py" not in err.hint
    assert "line1" in err.hint
    assert "line2" in err.hint
    assert "> 11 | line3" in err.hint


def test_parse_error_consecutive_directives_no_prefix_duplication(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "real.py").write_text("old\n", encoding="utf-8")
    payload = (
        "FILE: orphan.py\n"
        "FILE: real.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
        f"{SEARCH_END_MARKER}\n"
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.rel_path == "orphan.py"
    assert err.reason == "FILE: orphan.py (line 2): не найден блок SEARCH/REPLACE или CONTENT"
    assert "  1 | FILE: orphan.py" in err.hint
    assert "> 2 | FILE: real.py" in err.hint
    stderr = capsys.readouterr().err
    assert f"❌ [1] {err.reason}" in stderr
    assert err.reason.count("FILE: orphan.py") == 1


def test_parse_error_crlf_and_long_line_truncation(tmp_path: Path):
    long_line = "x" * 160
    payload = (
        "FILE: crlf.py\r\n"
        f"{SEARCH_START_MARKER}\r\n"
        f"{long_line}\r\n"
        f"{CONTENT_END_MARKER}\r\n"
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.rel_path == "crlf.py"
    assert "(line 4)" in err.reason
    assert "\r" not in err.hint
    hint_lines = err.hint.splitlines()
    assert len(hint_lines) == 2
    assert hint_lines[0].endswith("...")
    # Prefix "  3 | " is 6 chars; truncated line itself is 120 chars.
    assert len(hint_lines[0].split(" | ", 1)[1]) == 120
    assert hint_lines[1] == f"> 4 | {CONTENT_END_MARKER}"


def test_parse_op_backward_compat_and_empty_input():
    op = PatchOp("ERROR", "FILE", "x.py", None, "", "", error="custom error")
    assert op.line_no == 0
    assert op.hint == ""
    assert parse_patch_ops("") == []
    assert parse_patch_ops("   \r\n\t ") == []


# ---------------------------------------------------------------------------
# Soft fallback for unindented CONTENT_END_MARKER inside IN_REPLACE
# ---------------------------------------------------------------------------


def test_replace_content_end_fallback_before_eof_and_applies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "src" / "app.py"
    target.parent.mkdir(parents=True)
    target.write_text("value = 1\n", encoding="utf-8")

    payload = (
        "FILE: src/app.py\n"
        f"{SEARCH_START_MARKER}\n"
        "value = 1\n"
        f"{BLOCK_SEP_MARKER}\n"
        "value = 2\n"
        f"{CONTENT_END_MARKER}\n\n"
    )
    assert apply_patch_text(payload, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "value = 2\n"

    stderr = capsys.readouterr().err
    assert "src/app.py" in stderr
    assert "line 6" in stderr
    assert CONTENT_END_MARKER in stderr
    assert SEARCH_END_MARKER in stderr


@pytest.mark.parametrize(
    "boundary",
    [
        "FILE: b.py",
        "WRITE: b.py",
        "NEW_FILE: b.py",
        "## `src/b.py`",
    ],
)
def test_replace_content_end_fallback_before_next_directive_or_heading(
    capsys: pytest.CaptureFixture[str], boundary: str
):
    next_block = (
        f"{CONTENT_START_MARKER}\nbody\n{CONTENT_END_MARKER}\n"
        if boundary.startswith(("WRITE:", "NEW_FILE:"))
        else f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
    )
    payload = (
        "FILE: a.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
        f"{CONTENT_END_MARKER}\n"
        "\n"
        f"{boundary}\n"
        f"{next_block}"
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 2
    assert ops[0].op_type == "PATCH"
    assert ops[0].rel_path == "a.py"
    assert ops[0].search_block == "old"
    assert ops[0].replace_block == "new"
    assert ops[1].op_type in ("PATCH", "WRITE")

    stderr = capsys.readouterr().err
    assert "a.py" in stderr
    assert "line 6" in stderr


@pytest.mark.parametrize("fence", ["```", "````  ", "~~~", "~~~~\t"])
def test_replace_content_end_fallback_before_closing_fence(
    capsys: pytest.CaptureFixture[str], fence: str
):
    payload = (
        "FILE: a.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
        f"{CONTENT_END_MARKER}\n"
        "\n"
        f"{fence}\n"
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 1
    assert ops[0].op_type == "PATCH"
    assert ops[0].replace_block == "new"

    stderr = capsys.readouterr().err
    assert "a.py" in stderr
    assert "line 6" in stderr


def test_replace_content_end_fallback_crlf_and_trailing_ws(
    capsys: pytest.CaptureFixture[str],
):
    payload = (
        "FILE: crlf.py\r\n"
        f"{SEARCH_START_MARKER}\r\n"
        "old\r\n"
        f"{BLOCK_SEP_MARKER}\r\n"
        "new\r\n"
        f"{CONTENT_END_MARKER}  \t\r\n"
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 1
    assert ops[0].op_type == "PATCH"
    assert ops[0].rel_path == "crlf.py"
    assert ops[0].replace_block == "new"

    stderr = capsys.readouterr().err
    assert "crlf.py" in stderr
    assert "line 6" in stderr


@pytest.mark.parametrize(
    "after",
    [
        "arbitrary trailing text\n",
        "```python\n",
        f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n",
    ],
)
def test_replace_content_end_non_boundary_emits_error(after: str):
    payload = (
        "FILE: a.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
        f"{CONTENT_END_MARKER}\n"
        f"{after}"
    )
    ops = parse_patch_ops(payload)
    assert ops[0].op_type == "ERROR"
    assert ops[0].rel_path == "a.py"
    assert all(op.op_type != "PATCH" or op.search_block != "old" for op in ops)


def test_indented_content_end_inside_replace_is_literal(
    capsys: pytest.CaptureFixture[str],
):
    payload = (
        "FILE: doc.md\n"
        f"{SEARCH_START_MARKER}\n"
        "placeholder\n"
        f"{BLOCK_SEP_MARKER}\n"
        f"  {CONTENT_END_MARKER}\n"
        f"\t{CONTENT_END_MARKER}\n"
        f"{SEARCH_END_MARKER}\n"
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 1
    assert ops[0].op_type == "PATCH"
    assert ops[0].replace_block == f"  {CONTENT_END_MARKER}\n\t{CONTENT_END_MARKER}"
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# Recovery on column-0 directive inside unclosed IN_REPLACE / IN_CONTENT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("next_directive", ["FILE", "WRITE", "NEW_FILE"])
def test_unclosed_replace_switches_on_column0_directive(
    tmp_path: Path, next_directive: str
):
    next_file = tmp_path / "next.py"
    if next_directive == "FILE":
        next_file.write_text("x = 1\n", encoding="utf-8")
        next_block = _patch_block("next.py", "x = 1", "x = 2")
    else:
        next_block = _write_block("next.py", "x = 2", directive=next_directive)

    payload = (
        "FILE: broken.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "  FILE: indented_data.py\n"
        f"{next_block}"
    )
    errors: list[PatchFailure] = []
    rc = apply_patch_text(payload, tmp_path, partial=True, out_errors=errors)
    assert rc == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.rel_path == "broken.py"
    assert f"незакрытый REPLACE-блок перед {next_directive}:" in err.reason
    assert SEARCH_END_MARKER in err.reason
    assert "SEARCH-блок" not in err.reason
    assert f"> 6 | {next_directive}: next.py" in err.hint
    assert next_file.read_text(encoding="utf-8") == "x = 2\n"


@pytest.mark.parametrize("next_directive", ["FILE", "WRITE", "NEW_FILE"])
def test_unclosed_content_switches_on_column0_directive(
    tmp_path: Path, next_directive: str
):
    next_file = tmp_path / "next.py"
    if next_directive == "FILE":
        next_file.write_text("x = 1\n", encoding="utf-8")
        next_block = _patch_block("next.py", "x = 1", "x = 2")
    else:
        next_block = _write_block("next.py", "x = 2", directive=next_directive)

    payload = (
        "WRITE: broken.md\n"
        f"{CONTENT_START_MARKER}\n"
        "\tFILE: indented_data.py\n"
        f"{next_block}"
    )
    errors: list[PatchFailure] = []
    rc = apply_patch_text(payload, tmp_path, partial=True, out_errors=errors)
    assert rc == 1
    assert len(errors) == 1
    err = errors[0]
    assert err.rel_path == "broken.md"
    assert f"незакрытый CONTENT-блок перед {next_directive}:" in err.reason
    assert CONTENT_END_MARKER in err.reason
    assert f"> 4 | {next_directive}: next.py" in err.hint
    assert next_file.read_text(encoding="utf-8") == "x = 2\n"


def test_unclosed_replace_preserves_next_directive_sha():
    payload = (
        "FILE: a.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
        + _patch_block("b.py", "x = 1", "x = 2", sha="deadbeef")
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 2
    assert ops[0].op_type == "ERROR"
    assert ops[0].rel_path == "a.py"
    assert ops[0].line_no == 6
    assert "незакрытый REPLACE-блок перед FILE:" in ops[0].error
    assert ops[1].op_type == "PATCH"
    assert ops[1].rel_path == "b.py"
    assert ops[1].expected_sha == "deadbeef"
    assert ops[1].search_block == "x = 1"
    assert ops[1].replace_block == "x = 2"


def test_parse_error_unclosed_replace_at_eof():
    payload = (
        "FILE: broken.py\n"
        f"{SEARCH_START_MARKER}\n"
        "old\n"
        f"{BLOCK_SEP_MARKER}\n"
        "new\n"
    )
    ops = parse_patch_ops(payload)
    assert len(ops) == 1
    assert ops[0].op_type == "ERROR"
    assert ops[0].rel_path == "broken.py"
    assert ops[0].error == "незакрытый REPLACE-блок"
    assert "SEARCH-блок" not in ops[0].error


# ---------------------------------------------------------------------------
# Partial in-memory miss hints (no phantom "Actual lines on disk")
# ---------------------------------------------------------------------------


def test_format_search_miss_hint_source_label_default_and_override():
    default_hint = format_search_miss_hint("a = 1\nb = 2\n", "a = 1\nb = 9", "app.py")
    assert "Actual lines on disk in app.py" in default_hint

    custom_label = "Custom buffer label for app.py"
    custom_hint = format_search_miss_hint(
        "a = 1\nb = 2\n",
        "a = 1\nb = 9",
        "app.py",
        source_label=custom_label,
    )
    assert custom_label in custom_hint
    assert "Actual lines on disk" not in custom_hint


def test_partial_in_memory_miss_hint_uses_orig_with_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "app.py"
    original = "value = 1\nkeep = 2\nother = 3\n"
    target.write_text(original, encoding="utf-8")

    payload = (
        _patch_block("app.py", "value = 1", "value = 10")
        + _patch_block("app.py", "value = 999\nkeep = 2\nother = 3", "done")
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert target.read_text(encoding="utf-8") == original
    assert len(errors) == 1
    hint = errors[0].hint
    assert "изменён предыдущим блоком патча в памяти" in hint
    assert "Actual lines on disk in app.py" in hint
    assert "value = 1" in hint
    assert "value = 10" not in hint
    assert "In-memory buffer in" not in hint
    assert hint in capsys.readouterr().err


def test_partial_in_memory_miss_hint_falls_back_to_in_memory_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "app.py"
    original = "foo_bar_baz_qux\nquux_corge_grault\ngarply_waldo_fred\n"
    target.write_text(original, encoding="utf-8")

    payload = (
        _patch_block(
            "app.py",
            "foo_bar_baz_qux\nquux_corge_grault\ngarply_waldo_fred",
            "111111111111111\n22222222222222222\n33333333333333333",
        )
        + _patch_block(
            "app.py",
            "111111111111111\n22222222222222222\n33333333333333999",
            "44444444444444444",
        )
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert target.read_text(encoding="utf-8") == original
    assert len(errors) == 1
    hint = errors[0].hint
    assert (
        "In-memory buffer in app.py (modified by earlier patch block, NOT on disk)" in hint
    )
    assert "Actual lines on disk" not in hint
    assert "33333333333333333" in hint
    assert hint in capsys.readouterr().err


def test_partial_in_memory_miss_hint_when_block1_empties_file(tmp_path: Path):
    target = tmp_path / "empty.py"
    original = "only_line = 1\n"
    target.write_text(original, encoding="utf-8")

    payload = (
        _patch_block("empty.py", "only_line = 1", "")
        + _patch_block("empty.py", "ZZZZZZZZZZZZZZZZ", "new")
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert target.read_text(encoding="utf-8") == original
    assert len(errors) == 1
    assert errors[0].hint == ""


# ---------------------------------------------------------------------------
# MOVE: / DELETE: contract detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        "MOVE: src/a.py -> src/b.py\n",
        "DELETE: src/a.py\n",
        "MOVE: src/a.py -> src/b.py",
        "DELETE: src/a.py",
        "MOVE: src/a.py -> src/b.py [sha:abcdef12]\n",
        "DELETE: src/a.py [sha:ABCDEF12]\n",
        "MOVE: `src/a.py` -> `src/b.py`\n",
        "MOVE: `src/a b.py` -> `src/c d.py` [sha:1234567]\n",
        "DELETE: `src/a.py` [sha:12345678]\n",
        "MOVE: src/a.py -> src/b.py [sha:abcdef12]  \t\r\n",
        "DELETE: `src/a.py`  \r\n",
    ],
)
def test_is_patch_payload_detects_move_and_delete(payload: str):
    assert is_patch_payload(payload)
    assert not is_request_payload(payload)
    assert not is_outgoing_prompt(payload)


def test_move_and_delete_regex_groups():
    m = MOVE_DIRECTIVE_RE.match("MOVE: `src/a.py` -> `src/b.py` [sha:ABCDEF12]")
    assert m is not None
    assert m.group("src") == "`src/a.py`"
    assert m.group("dst") == "`src/b.py`"
    assert m.group("sha") == "ABCDEF12"

    d = DELETE_DIRECTIVE_RE.match("DELETE: src/old.py [sha:1234567]")
    assert d is not None
    assert d.group("path") == "src/old.py"
    assert d.group("sha") == "1234567"


@pytest.mark.parametrize(
    "payload",
    [
        "MOVE: only_one.py\n",
        "MOVE: a.py ->\n",
        "MOVE: a.py ->   \n",
        "DELETE:\n",
        "DELETE:   \n",
        "  MOVE: a.py -> b.py\n",
        "  DELETE: a.py\n",
        "Note: DELETE: a.py\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nDELETE: b.py\n",
        "<<<<<<< REQUEST\nMOVE: a.py -> b.py\nDELETE: c.py\n>>>>>>> END\n",
    ],
)
def test_is_patch_payload_ignores_invalid_or_nested_move_and_delete(payload: str):
    assert not is_patch_payload(payload)


def test_move_and_delete_inside_blocks_prompts_and_mixed_request():
    in_search = (
        f"FILE: a.py\n{SEARCH_START_MARKER}\n"
        "DELETE: b.py\nMOVE: x.py -> y.py\n"
        f"{BLOCK_SEP_MARKER}\npass\n{SEARCH_END_MARKER}\n"
    )
    assert is_patch_payload(in_search)
    assert not is_outgoing_prompt(in_search)

    in_content = (
        f"WRITE: doc.md\n{CONTENT_START_MARKER}\n"
        "MOVE: a.py -> b.py\nDELETE: c.py\n"
        f"{CONTENT_END_MARKER}\n"
    )
    assert is_patch_payload(in_content)
    assert not is_outgoing_prompt(in_content)

    for prompt_payload in (
        f"{PROMPT_OUTPUT_MARKER}\n\nMOVE: a.py -> b.py\n",
        f"{PROMPT_OUTPUT_MARKER}\n\nDELETE: a.py [sha:abcdef12]\n",
        f"{REQUEST_RESPONSE_MARKER}\n\nMOVE: a.py -> b.py\n",
        f"{REQUEST_RESPONSE_MARKER}\n\nDELETE: a.py\n",
    ):
        assert is_outgoing_prompt(prompt_payload)
        assert not is_patch_payload(prompt_payload)

    mixed = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\nDELETE: b.py\n"
    assert is_request_payload(mixed)
    assert is_patch_payload(mixed)
    assert not is_outgoing_prompt(mixed)


# ---------------------------------------------------------------------------
# parse_patch_ops: MOVE: / DELETE:
# ---------------------------------------------------------------------------


def test_parse_patch_ops_move_and_delete_valid_standalone():
    raw = (
        "MOVE: src/a.py -> src/b.py\r\n"
        "MOVE: `src/old name.py` -> `src/new name.py` [sha:ABCDEF12]  \t\r\n"
        "DELETE: src/drop.py\n"
        "DELETE: `src/other drop.py` [sha:1234567]  \n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 4

    assert ops[0].op_type == "MOVE"
    assert ops[0].directive == "MOVE"
    assert ops[0].rel_path == "src/a.py"
    assert ops[0].dst_path == "src/b.py"
    assert ops[0].expected_sha is None
    assert ops[0].line_no == 1

    assert ops[1].op_type == "MOVE"
    assert ops[1].rel_path == "src/old name.py"
    assert ops[1].dst_path == "src/new name.py"
    assert ops[1].expected_sha == "abcdef12"
    assert ops[1].line_no == 2

    assert ops[2].op_type == "DELETE"
    assert ops[2].directive == "DELETE"
    assert ops[2].rel_path == "src/drop.py"
    assert ops[2].dst_path is None
    assert ops[2].expected_sha is None
    assert ops[2].line_no == 3

    assert ops[3].op_type == "DELETE"
    assert ops[3].rel_path == "src/other drop.py"
    assert ops[3].dst_path is None
    assert ops[3].expected_sha == "1234567"
    assert ops[3].line_no == 4


@pytest.mark.parametrize(
    ("bad_line", "expected_directive"),
    [
        ("MOVE:", "MOVE"),
        ("MOVE:   ", "MOVE"),
        ("MOVE: a.py", "MOVE"),
        ("MOVE: -> b.py", "MOVE"),
        ("MOVE: a.py ->", "MOVE"),
        ("MOVE: a.py ->   ", "MOVE"),
        ("MOVE: `   ` -> b.py", "MOVE"),
        ("MOVE: a.py -> `   `", "MOVE"),
        ("MOVE: a.py -> b.py -> c.py", "MOVE"),
        ("DELETE:", "DELETE"),
        ("DELETE:   ", "DELETE"),
        ("DELETE: `   `", "DELETE"),
    ],
)
def test_parse_patch_ops_move_and_delete_malformed_emit_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_line: str,
    expected_directive: str,
):
    ops = parse_patch_ops(f"{bad_line}\n")
    assert len(ops) == 1
    assert ops[0].op_type == "ERROR"
    assert ops[0].directive == expected_directive
    assert ops[0].rel_path is None
    assert ops[0].dst_path is None
    assert ops[0].line_no == 1
    assert f"> 1 | {bad_line}" in ops[0].hint

    errors: list[PatchFailure] = []
    assert apply_patch_text(f"{bad_line}\n", tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    assert errors[0].reason.startswith(f"{expected_directive}: (line 1): ")
    assert "без активного FILE:/WRITE:" not in errors[0].reason
    assert errors[0].reason in capsys.readouterr().err


def test_parse_patch_ops_move_and_delete_chains():
    raw = (
        "MOVE: old.py -> new.py [sha:abcdef12]\n"
        + _patch_block("new.py", "a = 1", "a = 2")
        + "DELETE: obsolete.py\n"
        + _write_block("replacement.py", "print('ok')")
    )
    ops = parse_patch_ops(raw)
    assert [op.op_type for op in ops] == ["MOVE", "PATCH", "DELETE", "WRITE"]
    assert ops[0].rel_path == "old.py"
    assert ops[0].dst_path == "new.py"
    assert ops[0].expected_sha == "abcdef12"
    assert ops[1].rel_path == "new.py"
    assert ops[1].dst_path is None
    assert ops[2].rel_path == "obsolete.py"
    assert ops[3].rel_path == "replacement.py"


def test_parse_patch_ops_move_delete_pending_and_stray_block():
    raw = (
        "FILE: orphan.py\n"
        "MOVE: a.py -> b.py\n"
        f"{SEARCH_START_MARKER}\n"
        "x\n"
        f"{BLOCK_SEP_MARKER}\n"
        "y\n"
        f"{SEARCH_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert [op.op_type for op in ops] == ["ERROR", "MOVE", "PATCH"]
    assert ops[0].rel_path == "orphan.py"
    assert ops[1].rel_path == "a.py"
    assert ops[1].dst_path == "b.py"
    assert ops[2].rel_path is None


def test_parse_patch_ops_move_and_delete_inside_blocks_are_data():
    raw = (
        "FILE: outer.py\n"
        f"{SEARCH_START_MARKER}\n"
        "MOVE: s1.py -> s2.py\n"
        "DELETE: s3.py\n"
        f"{BLOCK_SEP_MARKER}\n"
        "MOVE: r1.py -> r2.py\n"
        "DELETE: r3.py\n"
        f"{SEARCH_END_MARKER}\n"
        "WRITE: doc.md\n"
        f"{CONTENT_START_MARKER}\n"
        "MOVE: c1.py -> c2.py\n"
        "DELETE: c3.py\n"
        f"{CONTENT_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert [op.op_type for op in ops] == ["PATCH", "WRITE"]
    assert ops[0].search_block == "MOVE: s1.py -> s2.py\nDELETE: s3.py"
    assert ops[0].replace_block == "MOVE: r1.py -> r2.py\nDELETE: r3.py"
    assert ops[1].replace_block == "MOVE: c1.py -> c2.py\nDELETE: c3.py"


def test_replace_content_end_fallback_before_move_and_delete(
    capsys: pytest.CaptureFixture[str],
):
    for single in ("MOVE: b.py -> c.py", "DELETE: b.py"):
        payload = (
            "FILE: a.py\n"
            f"{SEARCH_START_MARKER}\n"
            "old\n"
            f"{BLOCK_SEP_MARKER}\n"
            "new\n"
            f"{CONTENT_END_MARKER}\n"
            "\n"
            f"{single}\n"
        )
        ops = parse_patch_ops(payload)
        assert [op.op_type for op in ops] == ["PATCH", single.split(":", 1)[0]]
        assert "a.py" in capsys.readouterr().err


def test_apply_patch_text_messages_and_patch_op_default_dst_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    op = PatchOp("ERROR", "FILE", "x.py", None, "", "", error="err")
    assert op.dst_path is None

    assert apply_patch_text("", tmp_path) == 1
    assert "MOVE/DELETE" in capsys.readouterr().err

    mixed = "<<<<<<< REQUEST\nREAD: a.py\n>>>>>>> END\nMOVE: a.py -> b.py\n"
    assert apply_patch_text(mixed, tmp_path) == 1
    err = capsys.readouterr().err
    assert "Смешанный" in err
    assert "MOVE:/DELETE:" in err

    errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: a.py -> b.py\n", tmp_path, out_errors=errors) == 1
    assert len(errors) == 1
    assert "не найден" in errors[0].reason


# ---------------------------------------------------------------------------
# apply_patch_text: DELETE:
# ---------------------------------------------------------------------------


def test_file_state_defaults_for_delete_and_move():
    st = patcher_mod.FileState(content="", orig=None, eol="\n", existed=False, written=False)
    assert st.deleted is False
    assert st.out_bytes is None


def test_apply_delete_utf8_and_cleans_empty_parent_dirs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    repo = tmp_path / "repo"
    nested = repo / "src" / "pkg" / "deep"
    nested.mkdir(parents=True)
    target = nested / "obsolete.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    keep = repo / "src" / "keep.py"
    keep.write_text("k = 1\n", encoding="utf-8")

    assert apply_patch_text("DELETE: src/pkg/deep/obsolete.py\n", repo) == 0
    assert not target.exists()
    assert not nested.exists()
    assert not (repo / "src" / "pkg").exists()
    assert (repo / "src").exists()
    assert keep.exists()

    out = capsys.readouterr().out
    assert "удалён src/pkg/deep/obsolete.py" in out
    assert "deleted/src/pkg/deep/obsolete.py" in out
    assert "-x = 1" in out


def test_apply_delete_binary_and_sha_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    raw_bin = b"\xff\xfe\x00\x80\x01\r\n"
    bin_file = tmp_path / "blob.bin"
    bin_file.write_bytes(raw_bin)
    captured: list[tuple[Path, Path, patcher_mod.FileState, bytes]] = []

    def snap_writer(root: Path, pending: list[object]) -> Path:
        assert bin_file.exists()
        captured.extend(pending)  # type: ignore[arg-type]
        return root / ".ai" / "undo" / "s1"

    # With [sha:] on binary fails without --ignore-sha
    errors: list[PatchFailure] = []
    assert (
        apply_patch_text(
            "DELETE: blob.bin [sha:deadbeef]\n", tmp_path, out_errors=errors
        )
        == 1
    )
    assert bin_file.exists()
    assert errors[0].is_security is False
    assert "бинарного" in errors[0].reason

    # Without [sha:] deletes cleanly without UTF-8 decoding
    assert apply_patch_text("DELETE: blob.bin\n", tmp_path, snapshot_writer=snap_writer) == 0
    assert not bin_file.exists()
    assert len(captured) == 1
    assert captured[0][2].deleted is True
    assert captured[0][2].existed is True
    assert captured[0][2].orig_bytes == raw_bin
    assert captured[0][3] == b""
    assert "бинарный файл" in capsys.readouterr().out

    # With --ignore-sha also deletes binary file
    bin2 = tmp_path / "blob2.bin"
    bin2.write_bytes(raw_bin)
    assert apply_patch_text("DELETE: blob2.bin [sha:deadbeef]\n", tmp_path, ignore_sha=True) == 0
    assert not bin2.exists()


def test_apply_delete_crlf_and_sha_ok_drift_ignore(tmp_path: Path):
    target = tmp_path / "win.txt"
    raw = b"line1\r\nline2\r\n"
    target.write_bytes(raw)
    expected_sha = norm_sha8("line1\nline2\n")
    captured: list[tuple[Path, Path, patcher_mod.FileState, bytes]] = []

    def snap_writer(root: Path, pending: list[object]) -> Path:
        captured.extend(pending)  # type: ignore[arg-type]
        return root / ".ai" / "undo" / "s1"

    # Drift fails atomically
    drift_errors: list[PatchFailure] = []
    assert (
        apply_patch_text(
            "DELETE: win.txt [sha:deadbeef]\n", tmp_path, out_errors=drift_errors
        )
        == 1
    )
    assert target.exists()
    assert drift_errors[0].is_security is False
    assert drift_errors[0].actual_sha == expected_sha

    # Matching normalized SHA deletes and preserves CRLF orig_bytes & eol
    assert (
        apply_patch_text(
            f"DELETE: win.txt [sha:{expected_sha}]\n", tmp_path, snapshot_writer=snap_writer
        )
        == 0
    )
    assert not target.exists()
    assert captured[0][2].eol == "\r\n"
    assert captured[0][2].orig_bytes == raw

    # --ignore-sha bypasses drift
    target.write_bytes(raw)
    assert apply_patch_text("DELETE: win.txt [sha:deadbeef]\n", tmp_path, ignore_sha=True) == 0
    assert not target.exists()


def test_apply_delete_security_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    (repo / ".ai" / "undo" / "s1").mkdir(parents=True)
    (repo / ".ai" / "current-task.md").write_text("task", encoding="utf-8")
    (repo / ".ai" / "undo" / "s1" / "f.txt").write_text("snap", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("cfg", encoding="utf-8")
    (repo / "subdir").mkdir()
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "big.txt").write_text("0123456789" * 4, encoding="utf-8")
    link = repo / "link.py"
    _try_symlink(link, outside)

    link_dir = repo / "linkdir"
    outside_dir = tmp_path / "odir"
    outside_dir.mkdir()
    (outside_dir / "x.py").write_text("x", encoding="utf-8")
    _try_symlink(link_dir, outside_dir)

    monkeypatch.setattr(patcher_mod, "MAX_PATCH_FILE_BYTES", 16)

    cases = [
        "DELETE: .ai/current-task.md\n",
        "DELETE: .AI/current-task.md\n",
        "DELETE: ./.ai/current-task.md\n",
        "DELETE: .ai/undo/s1/f.txt\n",
        "DELETE: .git/config\n",
        "DELETE: ../outside.txt\n",
        "DELETE: *.py\n",
        "DELETE: a?.py\n",
        "DELETE: [a].py\n",
        "DELETE: subdir\n",
        "DELETE: link.py\n",
        "DELETE: linkdir/x.py\n",
        "DELETE: big.txt\n",
    ]
    for payload in cases:
        errors: list[PatchFailure] = []
        assert apply_patch_text(payload, repo, out_errors=errors) == 1
        assert len(errors) == 1
        assert errors[0].is_security is True
        assert errors[0].hint == ""
        assert errors[0].actual_sha is None

    assert (repo / ".ai" / "current-task.md").exists()
    assert (repo / ".git" / "config").exists()
    assert outside.exists()


def test_apply_delete_rejects_junction_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    jdir = repo / "jdir"
    jdir.mkdir(parents=True)
    target = jdir / "file.py"
    target.write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setattr(
        Path,
        "is_junction",
        lambda self: self == jdir.resolve(),
        raising=False,
    )
    errors: list[PatchFailure] = []
    assert apply_patch_text("DELETE: jdir/file.py\n", repo, out_errors=errors) == 1
    assert errors[0].is_security is True
    assert "junction" in errors[0].reason
    assert target.exists()


def test_apply_delete_atomic_rollback_dry_run_and_snapshot_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    a = tmp_path / "a.py"
    a.write_text("a = 1\n", encoding="utf-8")

    # Atomic rollback on later error
    assert apply_patch_text("DELETE: a.py\nDELETE: missing.py\n", tmp_path) == 1
    assert a.exists()

    # dry_run does not delete
    assert apply_patch_text("DELETE: a.py\n", tmp_path, dry_run=True) == 0
    assert a.exists()
    assert "Dry-run OK [DELETE]: a.py" in capsys.readouterr().out

    # snapshot_writer OSError aborts before unlink
    def fail_snap(root: Path, pending: list[object]) -> Path:
        raise OSError("disk full")

    errors: list[PatchFailure] = []
    assert (
        apply_patch_text(
            "DELETE: a.py\n", tmp_path, snapshot_writer=fail_snap, out_errors=errors
        )
        == 1
    )
    assert a.exists()
    assert errors[0].is_security is True


def test_apply_delete_interactions_with_patch_write_and_double_delete(tmp_path: Path):
    f1 = tmp_path / "f1.py"
    f1.write_text("old = 1\n", encoding="utf-8")

    # FILE: after DELETE: fails
    errors: list[PatchFailure] = []
    payload = "DELETE: f1.py\n" + _patch_block("f1.py", "old = 1", "new = 2")
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert "удалён" in errors[0].reason
    assert f1.exists()

    # Double DELETE: fails
    dup_errors: list[PatchFailure] = []
    assert apply_patch_text("DELETE: f1.py\nDELETE: f1.py\n", tmp_path, out_errors=dup_errors) == 1
    assert "уже удалён" in dup_errors[0].reason
    assert f1.exists()

    # WRITE: after DELETE: succeeds without --force-write and preserves existed/orig_bytes
    captured: list[tuple[Path, Path, patcher_mod.FileState, bytes]] = []

    def snap_writer(root: Path, pending: list[object]) -> Path:
        captured.extend(pending)  # type: ignore[arg-type]
        return root / ".ai" / "undo" / "s1"

    rewrite = "DELETE: f1.py\n" + _write_block("f1.py", "new = 2")
    assert apply_patch_text(rewrite, tmp_path, snapshot_writer=snap_writer) == 0
    assert f1.read_text(encoding="utf-8") == "new = 2\n"
    assert len(captured) == 1
    assert captured[0][2].existed is True
    assert captured[0][2].orig_bytes == b"old = 1\n"
    assert captured[0][2].deleted is False

    # DELETE: binary then WRITE: text succeeds without crashing diff summary
    binf = tmp_path / "data.dat"
    binf.write_bytes(b"\xff\xfe\x00")
    assert apply_patch_text("DELETE: data.dat\n" + _write_block("data.dat", "text"), tmp_path) == 0
    assert binf.read_text(encoding="utf-8") == "text\n"

    # NEW_FILE: then DELETE: in same patch -> no disk write/unlink and no snapshot call
    called = False

    def no_snap(root: Path, pending: list[object]) -> Path:
        nonlocal called
        called = True
        return root / ".ai" / "undo" / "s1"

    ephemeral = _write_block("temp.py", "tmp = 1", directive="NEW_FILE") + "DELETE: temp.py\n"
    assert apply_patch_text(ephemeral, tmp_path, snapshot_writer=no_snap) == 0
    assert not (tmp_path / "temp.py").exists()
    assert called is False

    # FILE: patch then DELETE: checks SHA against disk original and deletes
    f2 = tmp_path / "f2.py"
    f2.write_text("v = 1\n", encoding="utf-8")
    f2_sha = norm_sha8("v = 1\n")
    patch_then_del = _patch_block("f2.py", "v = 1", "v = 2") + f"DELETE: f2.py [sha:{f2_sha}]\n"
    assert apply_patch_text(patch_then_del, tmp_path) == 0
    assert not f2.exists()


# ---------------------------------------------------------------------------
# apply_patch_text: MOVE:
# ---------------------------------------------------------------------------


def test_apply_move_simple_cleans_empty_parent_dirs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    repo = tmp_path / "repo"
    old_dir = repo / "src" / "old_pkg" / "deep"
    old_dir.mkdir(parents=True)
    src = old_dir / "mod.py"
    src.write_text("x = 1\n", encoding="utf-8")
    (repo / "src" / "keep.py").write_text("k = 1\n", encoding="utf-8")

    assert apply_patch_text("MOVE: src/old_pkg/deep/mod.py -> src/new/mod.py\n", repo) == 0
    assert not src.exists()
    assert not old_dir.exists()
    assert not (repo / "src" / "old_pkg").exists()
    assert (repo / "src").exists()
    dst = repo / "src" / "new" / "mod.py"
    assert dst.read_text(encoding="utf-8") == "x = 1\n"

    out = capsys.readouterr().out
    assert "перенесён src/old_pkg/deep/mod.py -> src/new/mod.py" in out
    assert "deleted/src/old_pkg/deep/mod.py" in out
    assert "new/src/new/mod.py" in out
    assert "+x = 1" in out


def test_apply_move_binary_and_patch_dst_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    raw_bin = b"\xff\xfe\x00\x80\x01\r\n"
    src = tmp_path / "a.bin"
    src.write_bytes(raw_bin)
    captured: list[tuple[Path, Path, patcher_mod.FileState, bytes]] = []

    def snap_writer(root: Path, pending: list[object]) -> Path:
        captured.extend(pending)  # type: ignore[arg-type]
        return root / ".ai" / "undo" / "s1"

    assert (
        apply_patch_text("MOVE: a.bin -> b.bin\n", tmp_path, snapshot_writer=snap_writer) == 0
    )
    dst = tmp_path / "b.bin"
    assert not src.exists()
    assert dst.read_bytes() == raw_bin
    assert len(captured) == 2
    by_path = {p: (st, data) for p, _, st, data in captured}
    assert by_path[src.resolve()][0].deleted is True
    assert by_path[src.resolve()][0].orig_bytes == raw_bin
    assert by_path[dst.resolve()][0].deleted is False
    assert by_path[dst.resolve()][0].existed is False
    assert by_path[dst.resolve()][1] == raw_bin
    assert "бинарный файл" in capsys.readouterr().out

    # MOVE binary then FILE patch fails with UTF-8 decode error
    errors: list[PatchFailure] = []
    payload = "MOVE: b.bin -> c.bin\n" + _patch_block("c.bin", "a", "b")
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert dst.exists()
    assert not (tmp_path / "c.bin").exists()
    assert errors[0].is_security is True
    assert "UTF-8" in errors[0].reason


def test_apply_move_crlf_and_follow_up_file_patch_and_old_path_error(tmp_path: Path):
    src = tmp_path / "win.py"
    raw = b"a = 1\r\nb = 2\r\n"
    src.write_bytes(raw)
    src_sha = norm_sha8("a = 1\nb = 2\n")

    # MOVE + FILE new_path with same SHA succeeds and preserves CRLF
    payload = (
        f"MOVE: win.py -> moved.py [sha:{src_sha}]\n"
        + _patch_block("moved.py", "a = 1", "a = 10", sha=src_sha)
    )
    assert apply_patch_text(payload, tmp_path) == 0
    dst = tmp_path / "moved.py"
    assert not src.exists()
    assert dst.read_bytes() == b"a = 10\r\nb = 2\r\n"

    # MOVE + FILE old_path fails atomically
    errors: list[PatchFailure] = []
    bad = (
        "MOVE: moved.py -> again.py\n"
        + _patch_block("moved.py", "a = 10", "a = 20")
    )
    assert apply_patch_text(bad, tmp_path, out_errors=errors) == 1
    assert dst.exists()
    assert not (tmp_path / "again.py").exists()
    assert "удалён" in errors[0].reason


def test_apply_move_chain_and_swap_via_temp(tmp_path: Path):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("val = 'A'\n", encoding="utf-8")
    b.write_text("val = 'B'\n", encoding="utf-8")

    # Chain MOVE: a -> mid -> final (mid never written or snapshotted)
    captured_chain: list[Path] = []

    def chain_snap(root: Path, pending: list[object]) -> Path:
        captured_chain.extend(rel for _, rel, _, _ in pending)  # type: ignore[misc]
        return root / ".ai" / "undo" / "s1"

    chain = "MOVE: a.py -> mid.py\nMOVE: mid.py -> final.py\n"
    assert apply_patch_text(chain, tmp_path, snapshot_writer=chain_snap) == 0
    assert not a.exists()
    assert not (tmp_path / "mid.py").exists()
    assert (tmp_path / "final.py").read_text(encoding="utf-8") == "val = 'A'\n"
    assert set(captured_chain) == {Path("a.py"), Path("final.py")}

    # Swap via temp: final <-> b (tmp never written or snapshotted)
    captured_swap: list[tuple[Path, patcher_mod.FileState, bytes]] = []

    def swap_snap(root: Path, pending: list[object]) -> Path:
        captured_swap.extend((rel, st, data) for _, rel, st, data in pending)  # type: ignore[misc]
        return root / ".ai" / "undo" / "s2"

    swap = (
        "MOVE: final.py -> tmp.py\n"
        "MOVE: b.py -> final.py\n"
        "MOVE: tmp.py -> b.py\n"
    )
    assert apply_patch_text(swap, tmp_path, snapshot_writer=swap_snap) == 0
    assert not (tmp_path / "tmp.py").exists()
    assert (tmp_path / "final.py").read_text(encoding="utf-8") == "val = 'B'\n"
    assert b.read_text(encoding="utf-8") == "val = 'A'\n"
    by_rel = {rel: (st, data) for rel, st, data in captured_swap}
    assert set(by_rel) == {Path("final.py"), Path("b.py")}
    assert by_rel[Path("final.py")][0].orig_bytes == b"val = 'A'\n"
    assert by_rel[Path("final.py")][1] == b"val = 'B'\n"
    assert by_rel[Path("b.py")][0].orig_bytes == b"val = 'B'\n"
    assert by_rel[Path("b.py")][1] == b"val = 'A'\n"


def test_apply_move_after_delete_preserves_dst_orig_bytes(tmp_path: Path):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("from_a = 1\n", encoding="utf-8")
    b.write_text("old_b = 2\n", encoding="utf-8")
    captured: dict[Path, tuple[patcher_mod.FileState, bytes]] = {}

    def snap_writer(root: Path, pending: list[object]) -> Path:
        for _, rel, st, data in pending:  # type: ignore[misc]
            captured[rel] = (st, data)
        return root / ".ai" / "undo" / "s1"

    payload = "DELETE: b.py\nMOVE: a.py -> b.py\n"
    assert apply_patch_text(payload, tmp_path, snapshot_writer=snap_writer) == 0
    assert not a.exists()
    assert b.read_text(encoding="utf-8") == "from_a = 1\n"
    assert captured[Path("a.py")][0].deleted is True
    assert captured[Path("a.py")][0].orig_bytes == b"from_a = 1\n"
    assert captured[Path("b.py")][0].deleted is False
    assert captured[Path("b.py")][0].existed is True
    assert captured[Path("b.py")][0].orig_bytes == b"old_b = 2\n"
    assert captured[Path("b.py")][1] == b"from_a = 1\n"


def test_apply_move_dst_collision_and_same_target_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    a = tmp_path / "Foo.py"
    b = tmp_path / "bar.py"
    d = tmp_path / "dir"
    a.write_text("a = 1\n", encoding="utf-8")
    b.write_text("b = 2\n", encoding="utf-8")
    d.mkdir()

    # Collision with existing dst file
    errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: Foo.py -> bar.py\n", tmp_path, out_errors=errors) == 1
    assert errors[0].is_security is True
    assert "уже существует" in errors[0].reason
    assert a.exists() and b.exists()

    # Collision with dst directory
    dir_errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: Foo.py -> dir\n", tmp_path, out_errors=dir_errors) == 1
    assert dir_errors[0].is_security is True
    assert "директорией" in dir_errors[0].reason

    # Exact src == dst
    same_errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: Foo.py -> Foo.py\n", tmp_path, out_errors=same_errors) == 1
    assert same_errors[0].is_security is False
    assert "совпадают" in same_errors[0].reason

    # Collision with in-memory WRITE dst
    mem_errors: list[PatchFailure] = []
    mem_payload = _write_block("mem.py", "m = 1") + "MOVE: Foo.py -> mem.py\n"
    assert apply_patch_text(mem_payload, tmp_path, out_errors=mem_errors) == 1
    assert mem_errors[0].is_security is True
    assert "уже существует" in mem_errors[0].reason

    # Case-only collision via mocked samefile (simulates NTFS / APFS)
    real_samefile = patcher_mod.os.path.samefile

    def mock_samefile(p1: object, p2: object) -> bool:
        n1, n2 = Path(p1).name, Path(p2).name  # type: ignore[arg-type]
        if {n1, n2} == {"Foo.py", "foo.py"}:
            return True
        return real_samefile(p1, p2)  # type: ignore[arg-type]

    monkeypatch.setattr(patcher_mod.os.path, "samefile", mock_samefile)
    case_errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: Foo.py -> foo.py\n", tmp_path, out_errors=case_errors) == 1
    assert case_errors[0].is_security is False
    assert "2 шага" in case_errors[0].reason

    # Samefile for differently named paths (hardlink / NFC-NFD)
    def mock_hardlink(p1: object, p2: object) -> bool:
        n1, n2 = Path(p1).name, Path(p2).name  # type: ignore[arg-type]
        if {n1, n2} == {"Foo.py", "alias.py"}:
            return True
        return real_samefile(p1, p2)  # type: ignore[arg-type]

    monkeypatch.setattr(patcher_mod.os.path, "samefile", mock_hardlink)
    hl_errors: list[PatchFailure] = []
    assert apply_patch_text("MOVE: Foo.py -> alias.py\n", tmp_path, out_errors=hl_errors) == 1
    assert hl_errors[0].is_security is False
    assert "один и тот же файл" in hl_errors[0].reason


def test_apply_move_two_step_case_rename_with_samefile_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = tmp_path / "Foo.py"
    src.write_text("x = 1\n", encoding="utf-8")
    real_samefile = patcher_mod.os.path.samefile

    def mock_samefile(p1: object, p2: object) -> bool:
        n1, n2 = Path(p1).name, Path(p2).name  # type: ignore[arg-type]
        if {n1, n2} == {"Foo.py", "foo.py"}:
            return True
        return real_samefile(p1, p2)  # type: ignore[arg-type]

    monkeypatch.setattr(patcher_mod.os.path, "samefile", mock_samefile)
    payload = "MOVE: Foo.py -> Foo.tmp\nMOVE: Foo.tmp -> foo.py\n"
    assert apply_patch_text(payload, tmp_path) == 0
    assert not (tmp_path / "Foo.tmp").exists()
    assert (tmp_path / "foo.py").read_text(encoding="utf-8") == "x = 1\n"


def test_apply_move_sha_drift_atomicity_and_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("a = 1\n", encoding="utf-8")
    b.write_text("b = 1\n", encoding="utf-8")
    a_sha = norm_sha8("a = 1\n")

    # SHA drift aborts atomically
    drift_errors: list[PatchFailure] = []
    drift_payload = (
        "MOVE: b.py -> b2.py\n"
        "MOVE: a.py -> a2.py [sha:deadbeef]\n"
    )
    assert apply_patch_text(drift_payload, tmp_path, out_errors=drift_errors) == 1
    assert a.exists() and b.exists()
    assert not (tmp_path / "a2.py").exists()
    assert not (tmp_path / "b2.py").exists()
    assert drift_errors[0].is_security is False
    assert drift_errors[0].actual_sha == a_sha

    # dry_run validates without touching disk
    assert (
        apply_patch_text(f"MOVE: a.py -> a2.py [sha:{a_sha}]\n", tmp_path, dry_run=True) == 0
    )
    assert a.exists() and not (tmp_path / "a2.py").exists()
    assert "Dry-run OK [MOVE]: a.py -> a2.py" in capsys.readouterr().out

    # --ignore-sha bypasses drift
    assert (
        apply_patch_text("MOVE: a.py -> a2.py [sha:deadbeef]\n", tmp_path, ignore_sha=True) == 0
    )
    assert not a.exists() and (tmp_path / "a2.py").read_text(encoding="utf-8") == "a = 1\n"


def test_apply_move_security_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    (repo / ".ai" / "undo" / "s1").mkdir(parents=True)
    (repo / ".ai" / "current-task.md").write_text("task", encoding="utf-8")
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "big.txt").write_text("0123456789" * 4, encoding="utf-8")
    (repo / "subdir").mkdir()
    link = repo / "link.py"
    _try_symlink(link, outside)
    monkeypatch.setattr(patcher_mod, "MAX_PATCH_FILE_BYTES", 16)

    cases = [
        "MOVE: .ai/current-task.md -> out.md\n",
        "MOVE: a.py -> .AI/copy.py\n",
        "MOVE: a.py -> .ai/undo/s1/x.py\n",
        "MOVE: a.py -> ../escape.py\n",
        "MOVE: ../outside.txt -> inside.txt\n",
        "MOVE: *.py -> b.py\n",
        "MOVE: a.py -> b?.py\n",
        "MOVE: subdir -> other\n",
        "MOVE: link.py -> dest.py\n",
        "MOVE: big.txt -> small.txt\n",
    ]
    for payload in cases:
        errors: list[PatchFailure] = []
        assert apply_patch_text(payload, repo, out_errors=errors) == 1
        assert len(errors) == 1
        assert errors[0].is_security is True
        assert errors[0].hint == ""
        assert errors[0].actual_sha is None


def test_apply_move_case_only_nt_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(patcher_mod.os, "name", "nt")
    payload = _write_block("File.py", "x = 1") + "MOVE: File.py -> file.py\n"
    errors: list[PatchFailure] = []
    assert apply_patch_text(payload, tmp_path, out_errors=errors) == 1
    assert errors[0].is_security is False
    assert "2 шага" in errors[0].reason


def test_apply_move_two_step_case_rename_nt_distinct_states_and_unlink_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = tmp_path / "Foo.py"
    src.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(patcher_mod.os, "name", "nt")

    captured: list[tuple[Path, Path, patcher_mod.FileState, bytes]] = []

    def snap_writer(root: Path, pending: list[object]) -> Path:
        captured.extend(pending)  # type: ignore[arg-type]
        return root / ".ai" / "undo" / "s_nt"

    events: list[tuple[str, str]] = []
    orig_unlink = Path.unlink
    orig_write_bytes = Path.write_bytes

    def tracked_unlink(self: Path, missing_ok: bool = False) -> None:
        events.append(("unlink", self.name))
        orig_unlink(self, missing_ok=missing_ok)

    def tracked_write_bytes(self: Path, data: bytes) -> int:
        events.append(("write", self.name))
        return orig_write_bytes(self, data)

    monkeypatch.setattr(Path, "unlink", tracked_unlink)
    monkeypatch.setattr(Path, "write_bytes", tracked_write_bytes)

    payload = "MOVE: Foo.py -> Foo.tmp\nMOVE: Foo.tmp -> foo.py\n"
    assert apply_patch_text(payload, tmp_path, snapshot_writer=snap_writer) == 0
    assert len(captured) == 2
    by_rel = {rel.as_posix(): (st, data) for _, rel, st, data in captured}
    assert set(by_rel) == {"Foo.py", "foo.py"}
    assert by_rel["Foo.py"][0].deleted is True
    assert by_rel["Foo.py"][0].existed is True
    assert by_rel["foo.py"][0].deleted is False
    assert by_rel["foo.py"][0].existed is False
    assert events == [("unlink", "Foo.py"), ("write", "foo.py")]
    assert not src.exists()
    assert (tmp_path / "foo.py").read_text(encoding="utf-8") == "x = 1\n"

    # Active case-collision must still reject restoring old case while new case is active
    other = tmp_path / "other.py"
    other.write_text("o = 1\n", encoding="utf-8")
    col_payload = (
        "MOVE: foo.py -> foo.tmp\n"
        "MOVE: foo.tmp -> Foo.py\n"
        "MOVE: other.py -> foo.py\n"
    )
    col_errors: list[PatchFailure] = []
    assert apply_patch_text(col_payload, tmp_path, out_errors=col_errors) == 1
    assert col_errors[0].is_security is True
    assert "уже существует" in col_errors[0].reason


def test_apply_delete_file_then_write_or_move_inside_same_named_dir(tmp_path: Path):
    file_as_dir = tmp_path / "foo"
    file_as_dir.write_text("old file\n", encoding="utf-8")

    write_payload = "DELETE: foo\n" + _write_block("foo/bar.py", "x = 1")
    assert apply_patch_text(write_payload, tmp_path) == 0
    assert (tmp_path / "foo").is_dir()
    assert (tmp_path / "foo" / "bar.py").read_text(encoding="utf-8") == "x = 1\n"

    # Reset foo back to a regular file and test DELETE: foo + MOVE: baz.py -> foo/bar.py
    (tmp_path / "foo" / "bar.py").unlink()
    (tmp_path / "foo").rmdir()
    file_as_dir.write_text("old file\n", encoding="utf-8")
    baz = tmp_path / "baz.py"
    baz.write_text("z = 9\n", encoding="utf-8")

    move_payload = "DELETE: foo\nMOVE: baz.py -> foo/bar.py\n"
    assert apply_patch_text(move_payload, tmp_path) == 0
    assert not baz.exists()
    assert (tmp_path / "foo").is_dir()
    assert (tmp_path / "foo" / "bar.py").read_text(encoding="utf-8") == "z = 9\n"
