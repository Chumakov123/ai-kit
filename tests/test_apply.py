from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.commands.apply import (
    UNDO_BLOBS_DIR,
    UNDO_DIR_REL,
    UNDO_MANIFEST_NAME,
    UNDO_MAX_SNAPSHOTS,
    apply_patch_text,
    main,
    parse_patch_ops,
    run_verify,
    undo_last_patch,
)
from ai_kit.core.config import AiKitConfig
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    is_patch_payload,
)
from ai_kit.core.git_repo import norm_sha8


def test_watch_ignores_outgoing_prompt():
    prompt = "Ты Senior Android.\n\nПравила вывода:\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE"
    assert not is_patch_payload(prompt)


def test_tier1_exact_patch_with_sha(tmp_path: Path):
    target = tmp_path / "Foo.kt"
    target.write_text("fun greet() {\n    println(\"old\")\n}\n", encoding="utf-8")
    sha = norm_sha8(target.read_text(encoding="utf-8"))

    patch = (
        f"FILE: Foo.kt [sha:{sha}]\n"
        "<<<<<<< SEARCH\n"
        '    println("old")\n'
        "=======\n"
        '    println("new")\n'
        ">>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 0
    assert 'println("new")' in target.read_text(encoding="utf-8")


def test_sha_drift_aborts_atomically(tmp_path: Path):
    a = tmp_path / "A.kt"
    b = tmp_path / "B.kt"
    a.write_text("val a = 1\n", encoding="utf-8")
    b.write_text("val b = 1\n", encoding="utf-8")

    patch = (
        "FILE: A.kt\n<<<<<<< SEARCH\nval a = 1\n=======\nval a = 2\n>>>>>>> REPLACE\n"
        "FILE: B.kt [sha:deadbeef]\n<<<<<<< SEARCH\nval b = 1\n=======\nval b = 2\n>>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 1
    assert a.read_text(encoding="utf-8") == "val a = 1\n"
    assert b.read_text(encoding="utf-8") == "val b = 1\n"


def test_tier3_indent_agnostic_reindents_replace(tmp_path: Path):
    target = tmp_path / "Screen.kt"
    target.write_text("class Screen {\n        fun render() {\n            val x = 1\n        }\n}\n", encoding="utf-8")

    patch = (
        "FILE: Screen.kt\n"
        "<<<<<<< SEARCH\n"
        "fun render() {\n"
        "    val x = 1\n"
        "}\n"
        "=======\n"
        "fun render() {\n"
        "    val x = 2\n"
        "}\n"
        ">>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 0
    assert "        fun render() {\n            val x = 2\n        }" in target.read_text(encoding="utf-8")


def test_write_protects_existing_outside_ai_dir(tmp_path: Path):
    target = tmp_path / "Main.kt"
    target.write_text("original", encoding="utf-8")

    patch = "WRITE: Main.kt\n<<<<<<< CONTENT\noverwritten\n>>>>>>> END\n"
    assert apply_patch_text(patch, tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "original"
    assert apply_patch_text(patch, tmp_path, force_write=True) == 0
    assert target.read_text(encoding="utf-8") == "overwritten\n"


def test_tier2_matches_whole_lines_only(tmp_path: Path):
    target = tmp_path / "Sample.kt"
    target.write_text("val max_x = 1   \nval y = 0\nx = 1   \nval y = 0\n", encoding="utf-8")

    patch = (
        "FILE: Sample.kt\n"
        "<<<<<<< SEARCH\nx = 1\nval y = 0\n"
        "=======\nx = 2\nval y = 0\n>>>>>>> REPLACE\n"
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "val max_x = 1   \nval y = 0\nx = 2\nval y = 0\n"


def test_tier3_reindent_handles_tabs_and_spaces(tmp_path: Path):
    target = tmp_path / "Tabbed.kt"
    target.write_text("class T {\n\tval a = 1\n\tval b = 2\n}\n", encoding="utf-8")

    patch = (
        "FILE: Tabbed.kt\n"
        "<<<<<<< SEARCH\n"
        "  val a = 1\n"
        "  val b = 2\n"
        "=======\n"
        "  val a = 1\n"
        "  val b = 3\n"
        ">>>>>>> REPLACE\n"
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert "\tval a = 1\n\tval b = 3\n" in target.read_text(encoding="utf-8")


def test_watch_ignores_packer_and_repomix_payloads():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    packer_out = f"# Files\n\n## File: tests/test_apply.py\n{s_mark}\nx\n=======\ny\n{e_mark}"
    repomix_out = f"This file is a merged representation\n{s_mark}\nx\n=======\ny\n{e_mark}"
    assert not is_patch_payload(packer_out)
    assert not is_patch_payload(repomix_out)


def test_patch_modifying_prompt_marker_constant_is_not_ignored():
    s_mark = "<" * 7 + " SEARCH"
    e_mark = ">" * 7 + " REPLACE"
    marker = "Правила " + "вывода:"
    patch = f'FILE: contracts.py\n{s_mark}\nPROMPT = "{marker}"\n=======\nPROMPT = "{marker}"\n{e_mark}'
    assert is_patch_payload(patch)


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


def _list_snapshots(repo_root: Path) -> list[Path]:
    undo_root = repo_root / UNDO_DIR_REL
    if not undo_root.is_dir():
        return []
    return sorted(p for p in undo_root.iterdir() if p.is_dir())


def _try_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not supported in this environment")


def _make_raw_snapshot(
    repo_root: Path,
    manifest: object,
    *,
    name: str = "20260101T000000000000Z-00000001",
    blobs: dict[str, bytes] | None = None,
    raw_manifest: str | None = None,
) -> Path:
    snap_dir = repo_root / UNDO_DIR_REL / name
    snap_dir.mkdir(parents=True, exist_ok=True)
    if raw_manifest is not None:
        (snap_dir / UNDO_MANIFEST_NAME).write_text(raw_manifest, encoding="utf-8")
    elif manifest is not None:
        (snap_dir / UNDO_MANIFEST_NAME).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    for rel, data in (blobs or {}).items():
        bp = snap_dir / rel
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_bytes(data)
    return snap_dir


# ---------------------------------------------------------------------------
# Parser tests (parse_patch_ops) & is_patch_payload marker tolerance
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
        "WRITE: fake2.py\n"
        "NEW_FILE: fake3.py\n"
        f"{SEARCH_END_MARKER}\n"
        "WRITE: doc.md\n"
        f"{CONTENT_START_MARKER}\n"
        "FILE: inside_content.py\n"
        "## InsideHeading.md\n"
        f"{CONTENT_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 2
    assert ops[0].rel_path == "outer.py"
    assert ops[0].search_block == "FILE: fake.py\n## Heading.kt"
    assert ops[0].replace_block == "WRITE: fake2.py\nNEW_FILE: fake3.py"
    assert ops[1].rel_path == "doc.md"
    assert ops[1].replace_block == "FILE: inside_content.py\n## InsideHeading.md"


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
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{BLOCK_SEP_MARKER}\n{BLOCK_SEP_MARKER}\n{SEARCH_END_MARKER}\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{BLOCK_SEP_MARKER}\nnew\n{CONTENT_END_MARKER}\n",
        f"WRITE: a.py\n{CONTENT_START_MARKER}\nbody\n{BLOCK_SEP_MARKER}\n{CONTENT_END_MARKER}\n",
        f"WRITE: a.py\n{CONTENT_START_MARKER}\nbody\n{SEARCH_END_MARKER}\n",
        f"FILE: a.py\n{SEARCH_START_MARKER}\nold\n{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n",
        f"WRITE: a.py\n{CONTENT_START_MARKER}\na\n{CONTENT_START_MARKER}\nb\n{CONTENT_END_MARKER}\n",
        "FILE: a.py\n",
    ],
)
def test_parse_patch_ops_malformed_emits_error_op(bad_text: str):
    ops = parse_patch_ops(bad_text)
    assert any(op.op_type == "ERROR" for op in ops)


def test_parse_patch_ops_consecutive_directives_emit_error_and_keep_second():
    raw = (
        "FILE: orphan.py\n"
        "FILE: real.py\n"
        f"{SEARCH_START_MARKER}\n"
        "a\n"
        f"{BLOCK_SEP_MARKER}\n"
        "b\n"
        f"{SEARCH_END_MARKER}\n"
    )
    ops = parse_patch_ops(raw)
    assert len(ops) == 2
    assert ops[0].op_type == "ERROR"
    assert ops[0].rel_path == "orphan.py"
    assert ops[1].op_type == "PATCH"
    assert ops[1].rel_path == "real.py"


def test_is_patch_payload_tolerates_trailing_whitespace_on_markers():
    payload = (
        "FILE: app.py\n"
        f"{SEARCH_START_MARKER}   \t\r\n"
        "a\r\n"
        f"{BLOCK_SEP_MARKER}  \r\n"
        "b\r\n"
        f"{SEARCH_END_MARKER}\t "
    )
    assert is_patch_payload(payload)


# ---------------------------------------------------------------------------
# apply_patch_text: edge cases, security, CRLF/UTF-8, snapshots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", ["", "   \n\t\n", "no patch markers here"])
def test_apply_empty_or_invalid_input_returns_1_and_no_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: str
):
    rc = apply_patch_text(payload, tmp_path)
    assert rc == 1
    assert capsys.readouterr().err
    assert _list_snapshots(tmp_path) == []


def test_apply_outgoing_prompt_returns_2_and_no_snapshot(tmp_path: Path):
    prompt = (
        "Ты Senior Python.\nПравила вывода:\n"
        f"{SEARCH_START_MARKER}\nx\n{BLOCK_SEP_MARKER}\ny\n{SEARCH_END_MARKER}\n"
    )
    assert apply_patch_text(prompt, tmp_path) == 2
    assert _list_snapshots(tmp_path) == []


def test_apply_content_requires_write_or_new_file_directive(tmp_path: Path):
    patch = _write_block("a.py", "print(1)", directive="FILE")
    assert apply_patch_text(patch, tmp_path) == 1
    assert not (tmp_path / "a.py").exists()
    assert _list_snapshots(tmp_path) == []


def test_apply_write_allows_overwrite_inside_ai_dir_and_new_file_empty(tmp_path: Path):
    ai_doc = tmp_path / ".ai" / "notes.md"
    ai_doc.parent.mkdir(parents=True)
    ai_doc.write_text("old note\n", encoding="utf-8")

    patch = (
        _write_block(".ai/notes.md", "new note")
        + f"NEW_FILE: empty.txt\n{CONTENT_START_MARKER}\n{CONTENT_END_MARKER}\n"
    )
    assert apply_patch_text(patch, tmp_path) == 0
    assert ai_doc.read_text(encoding="utf-8") == "new note\n"
    assert (tmp_path / "empty.txt").read_bytes() == b""

    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == 1
    manifest = json.loads((snaps[0] / UNDO_MANIFEST_NAME).read_text(encoding="utf-8"))
    by_path = {e["rel_path"]: e for e in manifest["entries"]}
    assert by_path[".ai/notes.md"]["existed"] is True
    assert by_path[".ai/notes.md"]["blob"] is not None
    assert by_path["empty.txt"]["existed"] is False
    assert by_path["empty.txt"]["blob"] is None


def test_apply_rejects_paths_outside_root_symlink_escape_and_undo_dir(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")

    assert apply_patch_text(_write_block("../escape.txt", "pwn"), repo) == 1
    assert apply_patch_text(_write_block(".ai/undo/snap/manifest.json", "{}"), repo) == 1
    assert apply_patch_text(_write_block(".AI/UNDO/snap/manifest.json", "{}"), repo) == 1
    assert not (tmp_path / "escape.txt").exists()

    link = repo / "link.txt"
    _try_symlink(link, outside)
    assert apply_patch_text(_patch_block("link.txt", "secret", "pwn"), repo) == 1
    assert outside.read_text(encoding="utf-8") == "secret\n"
    assert _list_snapshots(repo) == []


def test_apply_rejects_missing_file_empty_search_ambiguous_and_not_found(tmp_path: Path):
    target = tmp_path / "dup.txt"
    target.write_text("dup\ndup\n", encoding="utf-8")

    assert apply_patch_text(_patch_block("missing.txt", "a", "b"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "", "x"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "dup", "x"), tmp_path) == 1
    assert apply_patch_text(_patch_block("dup.txt", "absent", "x"), tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "dup\ndup\n"
    assert _list_snapshots(tmp_path) == []


def test_apply_tier1_empty_replace_deletes_line(tmp_path: Path):
    target = tmp_path / "lines.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")

    patch = _patch_block("lines.txt", "two", "")
    assert apply_patch_text(patch, tmp_path) == 0
    assert target.read_text(encoding="utf-8") == "one\nthree\n"


def test_apply_dry_run_and_noop_do_not_create_snapshot(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_text("x = 1\n", encoding="utf-8")

    assert apply_patch_text(_patch_block("sample.py", "x = 1", "x = 2"), tmp_path, dry_run=True) == 0
    assert target.read_text(encoding="utf-8") == "x = 1\n"
    assert _list_snapshots(tmp_path) == []

    assert apply_patch_text(_patch_block("sample.py", "x = 1", "x = 1"), tmp_path) == 0
    assert apply_patch_text(_write_block("sample.py", "x = 1"), tmp_path, force_write=True) == 0
    assert _list_snapshots(tmp_path) == []


def test_apply_partial_and_ignore_sha(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha = 1\n", encoding="utf-8")
    b.write_text("beta = 1\n", encoding="utf-8")

    patch = (
        _patch_block("a.txt", "alpha = 1", "alpha = 2", sha="deadbeef")
        + _patch_block("b.txt", "missing", "beta = 2")
    )
    assert apply_patch_text(patch, tmp_path, partial=True) == 1
    assert a.read_text(encoding="utf-8") == "alpha = 1\n"
    assert _list_snapshots(tmp_path) == []

    partial_patch = (
        _patch_block("a.txt", "alpha = 1", "alpha = 2")
        + _patch_block("b.txt", "missing", "beta = 2")
    )
    assert apply_patch_text(partial_patch, tmp_path, partial=True) == 1
    assert a.read_text(encoding="utf-8") == "alpha = 2\n"
    assert b.read_text(encoding="utf-8") == "beta = 1\n"
    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == 1
    manifest = json.loads((snaps[0] / UNDO_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert [e["rel_path"] for e in manifest["entries"]] == ["a.txt"]
    assert undo_last_patch(tmp_path) == 0
    assert a.read_text(encoding="utf-8") == "alpha = 1\n"

    assert (
        apply_patch_text(
            _patch_block("a.txt", "alpha = 1", "alpha = 2", sha="deadbeef"),
            tmp_path,
            ignore_sha=True,
        )
        == 0
    )
    assert a.read_text(encoding="utf-8") == "alpha = 2\n"


def test_apply_handles_crlf_and_utf8_roundtrip_with_undo(tmp_path: Path):
    target = tmp_path / "msg.txt"
    orig_bytes = "привет мир\r\nстрока 2 🚀\r\n".encode()
    target.write_bytes(orig_bytes)

    patch = _patch_block("msg.txt", "строка 2 🚀", "строка 2 OK")
    assert apply_patch_text(patch, tmp_path) == 0
    expected_after = "привет мир\r\nстрока 2 OK\r\n".encode()
    assert target.read_bytes() == expected_after

    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == 1
    manifest = json.loads((snaps[0] / UNDO_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["created_at"].endswith("Z")
    assert manifest["entries"][0]["rel_path"] == "msg.txt"
    assert manifest["entries"][0]["after_sha8"] == hashlib.sha256(expected_after).hexdigest()[:8]

    assert undo_last_patch(tmp_path) == 0
    assert target.read_bytes() == orig_bytes
    assert _list_snapshots(tmp_path) == []


def test_apply_snapshot_rotation_keeps_last_20(tmp_path: Path):
    _make_raw_snapshot(tmp_path, {"version": 1, "created_at": "2020-01-01T00:00:00Z", "entries": []}, name="20200101T000000000000Z-aaaa0001")
    _make_raw_snapshot(tmp_path, {"version": 1, "created_at": "2020-01-01T00:00:00Z", "entries": []}, name="20200101T000000000001Z-aaaa0002")

    target = tmp_path / "counter.txt"
    target.write_text("v0\n", encoding="utf-8")
    for idx in range(1, UNDO_MAX_SNAPSHOTS + 1):
        rc = apply_patch_text(_patch_block("counter.txt", f"v{idx - 1}", f"v{idx}"), tmp_path)
        assert rc == 0

    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == UNDO_MAX_SNAPSHOTS
    names = {p.name for p in snaps}
    assert "20200101T000000000000Z-aaaa0001" not in names
    assert "20200101T000000000001Z-aaaa0002" not in names

    assert undo_last_patch(tmp_path) == 0
    assert target.read_text(encoding="utf-8") == f"v{UNDO_MAX_SNAPSHOTS - 1}\n"


def test_apply_snapshot_os_error_aborts_before_writing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "safe.txt"
    target.write_text("original\n", encoding="utf-8")

    real_write_bytes = Path.write_bytes

    def fail_on_undo_blob(self: Path, data: bytes) -> int:
        if UNDO_DIR_REL.parts[1] in self.parts and UNDO_BLOBS_DIR in self.parts:
            raise OSError("disk full")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_on_undo_blob)
    rc = apply_patch_text(_patch_block("safe.txt", "original", "changed"), tmp_path)
    assert rc == 1
    assert target.read_text(encoding="utf-8") == "original\n"
    assert _list_snapshots(tmp_path) == []


def test_apply_aborts_when_undo_dir_is_symlink(tmp_path: Path):
    target = tmp_path / "repo" / "a.txt"
    target.parent.mkdir()
    target.write_text("old\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_undo"
    outside_dir.mkdir()
    ai_dir = target.parent / ".ai"
    ai_dir.mkdir()
    _try_symlink(ai_dir / "undo", outside_dir)

    assert apply_patch_text(_patch_block("a.txt", "old", "new"), target.parent) == 1
    assert target.read_text(encoding="utf-8") == "old\n"
    assert undo_last_patch(target.parent) == 1


def test_apply_and_undo_abort_when_ai_dir_is_symlink(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    outside_ai = tmp_path / "outside_ai"
    outside_ai.mkdir()
    _try_symlink(repo / ".ai", outside_ai)

    assert apply_patch_text(_patch_block("a.txt", "old", "new"), repo) == 1
    assert target.read_text(encoding="utf-8") == "old\n"
    assert list(outside_ai.iterdir()) == []

    snap_dir = outside_ai / "undo" / "20260101T000000000000Z-00000001"
    (snap_dir / UNDO_BLOBS_DIR).mkdir(parents=True)
    (snap_dir / UNDO_BLOBS_DIR / "0001.bin").write_bytes(b"orig\n")
    (snap_dir / UNDO_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {"rel_path": "a.txt", "existed": True, "blob": "blobs/0001.bin", "after_sha8": "00000000"}
                ],
            }
        ),
        encoding="utf-8",
    )
    assert undo_last_patch(repo, ignore_sha=True) == 1
    assert target.read_text(encoding="utf-8") == "old\n"
    assert snap_dir.is_dir()


# ---------------------------------------------------------------------------
# undo_last_patch tests
# ---------------------------------------------------------------------------


def test_undo_empty_returns_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert undo_last_patch(tmp_path) == 1
    assert capsys.readouterr().err


def test_undo_lifo_chain_dry_run_and_empty_parent_cleanup(tmp_path: Path):
    orig = tmp_path / "keep.txt"
    orig.write_text("v1\n", encoding="utf-8")
    keep_dir = tmp_path / "keep_dir"
    keep_dir.mkdir()
    (keep_dir / "sibling.txt").write_text("stay\n", encoding="utf-8")

    # Patch 1: modify existing file
    assert apply_patch_text(_patch_block("keep.txt", "v1", "v2"), tmp_path) == 0
    # Patch 2: create nested file under non-empty parent and under .ai/docs/
    patch2 = (
        _write_block("keep_dir/sub/created.kt", "class C", directive="NEW_FILE")
        + _write_block(".ai/docs/temp.md", "tmp", directive="NEW_FILE")
    )
    assert apply_patch_text(patch2, tmp_path) == 0

    # dry-run preserves files and snapshots
    assert undo_last_patch(tmp_path, dry_run=True) == 0
    assert (keep_dir / "sub" / "created.kt").exists()
    assert (tmp_path / ".ai" / "docs" / "temp.md").exists()
    assert len(_list_snapshots(tmp_path)) == 2

    # First undo deletes created files, removes empty keep_dir/sub and .ai/docs, preserves keep_dir and .ai
    assert undo_last_patch(tmp_path) == 0
    assert not (keep_dir / "sub").exists()
    assert (keep_dir / "sibling.txt").exists()
    assert not (tmp_path / ".ai" / "docs").exists()
    assert (tmp_path / ".ai").is_dir()
    assert orig.read_text(encoding="utf-8") == "v2\n"

    # Second undo restores keep.txt
    assert undo_last_patch(tmp_path) == 0
    assert orig.read_text(encoding="utf-8") == "v1\n"

    # Third undo has no snapshots left
    assert undo_last_patch(tmp_path) == 1


def test_undo_drift_protection_and_override_flags(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")

    patch = _patch_block("a.txt", "a0", "a1") + _patch_block("b.txt", "b0", "b1")
    assert apply_patch_text(patch, tmp_path) == 0

    # External edit to b.txt blocks undo atomically
    b.write_text("manual edit\n", encoding="utf-8")
    assert undo_last_patch(tmp_path) == 1
    assert a.read_text(encoding="utf-8") == "a1\n"
    assert len(_list_snapshots(tmp_path)) == 1

    # Missing file also blocks undo
    b.unlink()
    assert undo_last_patch(tmp_path) == 1
    assert len(_list_snapshots(tmp_path)) == 1

    # ignore_sha restores both files
    assert undo_last_patch(tmp_path, ignore_sha=True) == 0
    assert a.read_text(encoding="utf-8") == "a0\n"
    assert b.read_text(encoding="utf-8") == "b0\n"

    # force_write also bypasses drift
    assert apply_patch_text(_patch_block("a.txt", "a0", "a2"), tmp_path) == 0
    a.write_text("edited again\n", encoding="utf-8")
    assert undo_last_patch(tmp_path, force_write=True) == 0
    assert a.read_text(encoding="utf-8") == "a0\n"


@pytest.mark.parametrize(
    ("manifest", "raw_manifest", "blobs"),
    [
        (None, None, {}),  # missing manifest.json
        (None, "{invalid json", {}),
        ([], None, {}),
        ({"version": True, "entries": [{"rel_path": "a.txt", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 2, "entries": [{"rel_path": "a.txt", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": []}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "../escape.txt", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "/etc/passwd", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a\\b.txt", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "C:foo.txt", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": ".ai/undo/x/manifest.json", "existed": False, "blob": None, "after_sha8": "00000000"}]}, None, {}),
        (
            {
                "version": 1,
                "entries": [
                    {"rel_path": "a.txt", "existed": False, "blob": None, "after_sha8": "00000000"},
                    {"rel_path": "a.txt", "existed": False, "blob": None, "after_sha8": "00000000"},
                ],
            },
            None,
            {},
        ),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": "yes", "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": False, "blob": None, "after_sha8": "not-sha!"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": True, "blob": "blobs/0001.bin", "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": True, "blob": "../outside.bin", "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": False, "blob": "blobs/0001.bin", "after_sha8": "00000000"}]}, None, {"blobs/0001.bin": b"x"}),
    ],
)
def test_undo_rejects_corrupted_or_unsafe_snapshots(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    manifest: object,
    raw_manifest: str | None,
    blobs: dict[str, bytes],
):
    _make_raw_snapshot(tmp_path, manifest, raw_manifest=raw_manifest, blobs=blobs)
    assert undo_last_patch(tmp_path, ignore_sha=True) == 1
    assert capsys.readouterr().err


def test_undo_rejects_symlink_target_and_symlink_blob(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    # Symlink target
    target_link = repo / "link.txt"
    _try_symlink(target_link, outside)
    _make_raw_snapshot(
        repo,
        {
            "version": 1,
            "entries": [
                {"rel_path": "link.txt", "existed": True, "blob": "blobs/0001.bin", "after_sha8": "00000000"}
            ],
        },
        blobs={"blobs/0001.bin": b"orig"},
    )
    assert undo_last_patch(repo, ignore_sha=True) == 1

    # Symlink blob
    snap = _make_raw_snapshot(
        repo,
        {
            "version": 1,
            "entries": [
                {"rel_path": "ok.txt", "existed": True, "blob": "blobs/0001.bin", "after_sha8": "00000000"}
            ],
        },
        name="20260101T000000000001Z-00000002",
    )
    blob_dir = snap / UNDO_BLOBS_DIR
    blob_dir.mkdir()
    _try_symlink(blob_dir / "0001.bin", outside)
    assert undo_last_patch(repo, ignore_sha=True) == 1
    assert outside.read_text(encoding="utf-8") == "secret"


def test_undo_os_error_preserves_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "file.txt"
    target.write_text("orig\n", encoding="utf-8")
    assert apply_patch_text(_patch_block("file.txt", "orig", "new"), tmp_path) == 0

    real_write_bytes = Path.write_bytes

    def fail_on_target(self: Path, data: bytes) -> int:
        if self == target.resolve():
            raise PermissionError("read-only")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_on_target)
    assert undo_last_patch(tmp_path) == 1
    assert len(_list_snapshots(tmp_path)) == 1


# ---------------------------------------------------------------------------
# run_verify and main CLI tests
# ---------------------------------------------------------------------------


def test_run_verify_no_commands_returns_0(tmp_path: Path):
    assert run_verify(tmp_path, None) == 0


def test_run_verify_failure_copies_last_45_lines_to_clipboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[str] = []
    monkeypatch.setattr(apply_mod, "write_clipboard", lambda text: captured.append(text) or True)

    long_output = "\n".join(f"line-{i}" for i in range(60))

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=2, stdout=long_output)

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = run_verify(tmp_path, "custom-check")
    assert rc == 2
    assert len(captured) == 1
    assert "line-59" in captured[0]
    assert "line-15" in captured[0]
    assert "line-14" not in captured[0]


def test_run_verify_pyproject_runs_detected_pytest_and_ruff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_verify(tmp_path, None) == 0
    assert ran == [
        [str(ruff_bin), "check", "--fix", "."],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]


def test_run_verify_pyproject_runs_final_checks_after_ruff_fix_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    captured: list[str] = []
    monkeypatch.setattr(apply_mod, "write_clipboard", lambda text: captured.append(text) or True)

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd == [str(ruff_bin), "check", "--fix", "."]:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="unfixable")
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="1 passed")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="F821 undefined")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_verify(tmp_path, None) == 1
    assert ran == [
        [str(ruff_bin), "check", "--fix", "."],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]
    assert len(captured) == 1
    assert "F821 undefined" in captured[0]


def test_main_cli_errors_undo_and_stdin_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: None)
    assert main([]) == 1

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    assert main(["--undo", "--watch"]) == 1

    verify_calls: list[str | None] = []
    monkeypatch.setattr(
        apply_mod, "run_verify", lambda root, cmd: verify_calls.append(cmd) or 0
    )

    patch = _write_block("hello.txt", "world", directive="NEW_FILE")
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert main(["--verify-cmd", "echo ok"]) == 0
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "world\n"
    assert verify_calls == ["echo ok"]

    # --undo --dry-run must NOT trigger --verify
    assert main(["--undo", "--dry-run", "--verify"]) == 0
    assert verify_calls == ["echo ok"]

    # real --undo triggers --verify
    assert main(["--undo", "--verify"]) == 0
    assert not (tmp_path / "hello.txt").exists()
    assert verify_calls == ["echo ok", None]


def test_run_verify_scoped_ruff_autofix_syncs_undo_manifest_and_undo_skips_autofix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    mod_file = tmp_path / "mod.py"
    other_file = tmp_path / "other.py"
    mod_file.write_text("value = 1\n", encoding="utf-8")
    other_file.write_text("other = 1\n", encoding="utf-8")

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())

    ran: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[:3] == [str(ruff_bin), "check", "--fix"]:
            mod_file.write_text("value = 2  # autofixed\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    patch = (
        "FILE: mod.py\n"
        "<<<<<<< SEARCH\n"
        "value = 1\n"
        "=======\n"
        "import os\nvalue = 2\n"
        ">>>>>>> REPLACE\n"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert main(["--verify"]) == 0
    assert ran == [
        [str(ruff_bin), "check", "--fix", "mod.py"],
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]

    # Undo must succeed without --ignore-sha because manifest after_sha8 was synced
    ran.clear()
    assert main(["--undo", "--verify"]) == 0
    assert mod_file.read_text(encoding="utf-8") == "value = 1\n"
    assert ran == [
        [str(pytest_bin), "-q", "--tb=short"],
        [str(ruff_bin), "check", "."],
    ]


def test_apply_patch_errors_on_dir_non_utf8_and_forwards_allow_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "subdir").mkdir()
    bad_file = tmp_path / "bin.dat"
    bad_file.write_bytes(b"\xff\xfe\x00")

    dir_write = _write_block("subdir", "x", directive="WRITE")
    assert apply_mod.apply_patch_text(dir_write, tmp_path) == 1

    dir_patch = (
        "FILE: subdir\n"
        "<<<<<<< SEARCH\n"
        "a\n"
        "=======\n"
        "b\n"
        ">>>>>>> REPLACE\n"
    )
    assert apply_mod.apply_patch_text(dir_patch, tmp_path) == 1

    bin_write = _write_block("bin.dat", "text", directive="WRITE")
    assert apply_mod.apply_patch_text(bin_write, tmp_path, force_write=True) == 1

    bin_patch = (
        "FILE: bin.dat\n"
        "<<<<<<< SEARCH\n"
        "a\n"
        "=======\n"
        "b\n"
        ">>>>>>> REPLACE\n"
    )
    assert apply_mod.apply_patch_text(bin_patch, tmp_path) == 1

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())
    seen: list[bool] = []

    def fake_exec_req(payload: str, root: Path, **kwargs: object) -> tuple[int, str]:
        seen.append(bool(kwargs.get("allow_secrets")))
        return 0, "ok"

    monkeypatch.setattr(apply_mod, "execute_request_text", fake_exec_req)
    req_payload = "<<<<<<< REQUEST\nREAD: foo.py\n>>>>>>> END\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(req_payload))
    assert main(["--allow-secrets"]) == 0
    assert seen == [True]


def test_compact_verify_error_parses_failures_errors_summary_and_fallback():
    long_tb_lines = [f"    frame_{i}()" for i in range(25)]
    pytest_out = "\n".join([
        "FE.                                                                      [100%]",
        "=================================== ERRORS ====================================",
        "____________________ ERROR collecting tests/test_broken.py ____________________",
        "tests/test_broken.py:1: in <module>",
        "    import missing_mod",
        "E   ModuleNotFoundError: No module named 'missing_mod'",
        "================================== FAILURES ===================================",
        "_________________________________ test_first __________________________________",
        "tests/test_ok.py:10: in test_first",
        *long_tb_lines,
        "E   AssertionError: boom",
        "_________________________________ test_second _________________________________",
        "tests/test_ok.py:50: in test_second",
        "    assert 1 == 2",
        "E   assert 1 == 2",
        "============================== warnings summary ===============================",
        *[f"warning noise {i}" for i in range(30)],
        "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
        "=========================== short test summary info ===========================",
        "FAILED tests/test_ok.py::test_first - AssertionError: boom",
        "FAILED tests/test_ok.py::test_second - assert 1 == 2",
        "ERROR tests/test_broken.py",
        "2 failed, 1 passed, 30 warnings, 1 error in 0.25s",
    ])
    compact = apply_mod.compact_verify_error(pytest_out)
    assert "ERROR collecting tests/test_broken.py" in compact
    assert "test_first" in compact
    assert "frame_0()" in compact
    assert "... (+" in compact
    assert "test_second" in compact
    assert "warning noise" not in compact
    assert "FAILED tests/test_ok.py::test_first" in compact
    assert "2 failed, 1 passed, 30 warnings, 1 error in 0.25s" in compact

    # Fallback on non-pytest output
    plain = "\n".join(f"err-{i}" for i in range(60))
    plain_compact = apply_mod.compact_verify_error(plain)
    assert "err-59" in plain_compact
    assert "err-15" in plain_compact
    assert "err-14" not in plain_compact


def test_run_verify_failure_uses_dynamic_fence_and_attaches_norm_sha8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    app_file = tmp_path / "app.py"
    app_file.write_bytes(b"x = 1\r\n")

    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig())

    captured: list[str] = []
    monkeypatch.setattr(apply_mod, "write_clipboard", lambda text: captured.append(text) or True)

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == [str(ruff_bin), "check", "--fix"]:
            app_file.write_bytes(b"x = 2  # autofixed\r\n")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="")
        if cmd == [str(pytest_bin), "-q", "--tb=short"]:
            out = (
                "================================== FAILURES ===================================\n"
                "_________________________________ test_fence __________________________________\n"
                "tests/test_app.py:5: in test_fence\n"
                "    assert '```text' in res\n"
                "E   AssertionError: expected ```text\n"
                "=========================== short test summary info ===========================\n"
                "FAILED tests/test_app.py::test_fence - AssertionError\n"
                "1 failed in 0.05s\n"
            )
            return subprocess.CompletedProcess(cmd, returncode=1, stdout=out)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    patch = (
        "FILE: app.py\n"
        "<<<<<<< SEARCH\n"
        "x = 1\n"
        "=======\n"
        "x = 2\n"
        ">>>>>>> REPLACE\n"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch))
    assert main(["--verify"]) == 1
    assert len(captured) == 1

    feedback = captured[0]
    expected_norm_sha = norm_sha8("x = 2  # autofixed\n")
    raw_crlf_sha = hashlib.sha256(b"x = 2  # autofixed\r\n").hexdigest()[:8]
    assert expected_norm_sha != raw_crlf_sha
    assert f"- `app.py` `[sha:{expected_norm_sha}]`" in feedback
    assert "````text\n" in feedback
    assert "\n````\n" in feedback
    assert "test_fence" in feedback


def test_main_auto_diff_flags_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(apply_mod, "find_repo_root", lambda require_git=True: tmp_path)
    diff_calls: list[tuple[list[str], bool | None, bool, Path | None]] = []

    def fake_diff_main(
        argv: list[str] | None = None,
        *,
        include_untracked: bool | None = None,
        force_clipboard: bool = False,
        repo_root: Path | None = None,
    ) -> int:
        diff_calls.append((list(argv or []), include_untracked, force_clipboard, repo_root))
        return 0

    monkeypatch.setattr(apply_mod.diff_mod, "main", fake_diff_main)
    monkeypatch.setattr(apply_mod, "run_verify", lambda root, cmd: 0)

    # --diff without --verify does NOT trigger auto-diff
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig(auto_diff="review"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("a.txt", "1", directive="NEW_FILE")))
    assert main(["--diff"]) == 0
    assert diff_calls == []

    # cfg.auto_diff="agent" triggers after --verify rc==0
    monkeypatch.setattr(apply_mod, "load_config", lambda root: AiKitConfig(auto_diff="agent"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("b.txt", "2", directive="NEW_FILE")))
    assert main(["--verify"]) == 0
    assert diff_calls == [(["--untracked", "--agent"], True, True, tmp_path)]

    # --no-diff suppresses cfg.auto_diff
    diff_calls.clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("c.txt", "3", directive="NEW_FILE")))
    assert main(["--verify", "--no-diff"]) == 0
    assert diff_calls == []

    # --diff commit overrides cfg.auto_diff
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("d.txt", "4", directive="NEW_FILE")))
    assert main(["--verify", "--diff", "commit"]) == 0
    assert diff_calls == [(["--untracked", "--commit"], True, True, tmp_path)]

    # --dry-run and --undo do NOT trigger auto-diff
    diff_calls.clear()
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("e.txt", "5", directive="NEW_FILE")))
    assert main(["--verify", "--dry-run", "--diff"]) == 0
    assert main(["--undo", "--verify", "--diff"]) == 0
    assert diff_calls == []

    # verify failure does NOT trigger auto-diff
    monkeypatch.setattr(apply_mod, "run_verify", lambda root, cmd: 1)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_write_block("f.txt", "6", directive="NEW_FILE")))
    assert main(["--verify", "--diff"]) == 1
    assert diff_calls == []


def test_watch_loop_auto_diff_syncs_last_hash_and_commit_marker_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    commit_out = (
        "Напиши краткий commit message по стандарту Conventional Commits на основе этих изменений:\n\n"
        "### Метаданные diff\n"
        "- **Ветка:** main\n\n"
        "### Diff\n"
        "```diff\n"
        "+FILE: sample.py\n"
        "+<<<<<<< SEARCH\n"
        "+x = 1\n"
        "+=======\n"
        "+x = 2\n"
        "+>>>>>>> REPLACE\n"
        "```"
    )
    assert not is_patch_payload(commit_out)

    fenced_diff_out = (
        "### Diff\n"
        "````diff\n"
        "+```python\n"
        "+FILE: sample.py\n"
        "+<<<<<<< SEARCH\n"
        "+x = 1\n"
        "+=======\n"
        "+x = 2\n"
        "+>>>>>>> REPLACE\n"
        "+```\n"
        "````"
    )
    assert not is_patch_payload(fenced_diff_out)

    patch = _write_block("w.txt", "hello", directive="NEW_FILE")
    clipboard_state = {"text": "initial"}
    reads = 0

    def fake_read() -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            clipboard_state["text"] = patch
        elif reads >= 6:
            raise KeyboardInterrupt
        return clipboard_state["text"]

    def fake_write(text: str) -> bool:
        clipboard_state["text"] = text
        return True

    diff_runs = 0

    def fake_diff_main(
        argv: list[str] | None = None,
        *,
        include_untracked: bool | None = None,
        force_clipboard: bool = False,
        repo_root: Path | None = None,
    ) -> int:
        nonlocal diff_runs
        diff_runs += 1
        fake_write("unmarked-diff-payload")
        return 0

    monkeypatch.setattr(apply_mod, "read_clipboard", fake_read)
    monkeypatch.setattr(apply_mod, "write_clipboard", fake_write)
    monkeypatch.setattr(apply_mod, "notify_user", lambda *a, **k: None)
    monkeypatch.setattr(apply_mod, "run_verify", lambda root, cmd: 0)
    monkeypatch.setattr(apply_mod.diff_mod, "main", fake_diff_main)
    monkeypatch.setattr(apply_mod.time, "sleep", lambda _s: None)

    args = apply_mod.build_parser().parse_args(["--watch", "--verify", "--diff", "commit"])
    assert apply_mod._watch_loop(tmp_path, args, None, 16000, "commit") == 0
    assert diff_runs == 1
    assert clipboard_state["text"] == "unmarked-diff-payload"