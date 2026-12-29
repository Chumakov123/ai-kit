from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.core import patcher as patcher_mod
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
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
