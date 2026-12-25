from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from ai_kit.commands.apply import apply_patch_text
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
)
from ai_kit.core.patcher import FileState
from ai_kit.core.undo import (
    UNDO_BLOBS_DIR,
    UNDO_DIR_REL,
    UNDO_MANIFEST_NAME,
    UNDO_MAX_SNAPSHOTS,
    UndoMissingBytesError,
    UndoProtectedPathError,
    _snapshot_sha_lines,
    _sync_undo_snapshot_shas,
    create_undo_snapshot,
    undo_last_patch,
)


def _patch_block(path: str, search: str, replace: str, *, sha: str | None = None) -> str:
    header = f"FILE: {path}" + (f" [sha:{sha}]" if sha else "")
    return f"{header}\n{SEARCH_START_MARKER}\n{search}\n{BLOCK_SEP_MARKER}\n{replace}\n{SEARCH_END_MARKER}\n"


def _write_block(path: str, content: str, *, directive: str = "WRITE") -> str:
    return f"{directive}: {path}\n{CONTENT_START_MARKER}\n{content}\n{CONTENT_END_MARKER}\n"


def _list_snapshots(repo_root: Path) -> list[Path]:
    undo_root = repo_root / UNDO_DIR_REL
    return sorted(p for p in undo_root.iterdir() if p.is_dir()) if undo_root.is_dir() else []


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
        (snap_dir / UNDO_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    for rel, data in (blobs or {}).items():
        bp = snap_dir / rel
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_bytes(data)
    return snap_dir


def test_apply_write_allows_overwrite_inside_ai_dir_and_new_file_empty(tmp_path: Path):
    ai_doc = tmp_path / ".ai" / "notes.md"
    ai_doc.parent.mkdir(parents=True)
    ai_doc.write_text("old note\n", encoding="utf-8")
    patch = _write_block(".ai/notes.md", "new note") + f"NEW_FILE: empty.txt\n{CONTENT_START_MARKER}\n{CONTENT_END_MARKER}\n"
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
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("alpha = 1\n", encoding="utf-8")
    b.write_text("beta = 1\n", encoding="utf-8")
    bad = _patch_block("a.txt", "alpha = 1", "alpha = 2", sha="deadbeef") + _patch_block("b.txt", "missing", "beta = 2")
    assert apply_patch_text(bad, tmp_path, partial=True) == 1
    assert a.read_text(encoding="utf-8") == "alpha = 1\n"
    assert _list_snapshots(tmp_path) == []
    partial_patch = _patch_block("a.txt", "alpha = 1", "alpha = 2") + _patch_block("b.txt", "missing", "beta = 2")
    assert apply_patch_text(partial_patch, tmp_path, partial=True) == 1
    assert a.read_text(encoding="utf-8") == "alpha = 2\n"
    assert b.read_text(encoding="utf-8") == "beta = 1\n"
    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == 1
    manifest = json.loads((snaps[0] / UNDO_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert [e["rel_path"] for e in manifest["entries"]] == ["a.txt"]
    assert undo_last_patch(tmp_path) == 0
    assert a.read_text(encoding="utf-8") == "alpha = 1\n"
    assert apply_patch_text(_patch_block("a.txt", "alpha = 1", "alpha = 2", sha="deadbeef"), tmp_path, ignore_sha=True) == 0
    assert a.read_text(encoding="utf-8") == "alpha = 2\n"


def test_apply_handles_crlf_and_utf8_roundtrip_with_undo(tmp_path: Path):
    target = tmp_path / "msg.txt"
    orig_bytes = "привет мир\r\nстрока 2 🚀\r\n".encode()
    target.write_bytes(orig_bytes)
    assert apply_patch_text(_patch_block("msg.txt", "строка 2 🚀", "строка 2 OK"), tmp_path) == 0
    expected_after = "привет мир\r\nстрока 2 OK\r\n".encode()
    assert target.read_bytes() == expected_after
    snaps = _list_snapshots(tmp_path)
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
        assert apply_patch_text(_patch_block("counter.txt", f"v{idx - 1}", f"v{idx}"), tmp_path) == 0
    snaps = _list_snapshots(tmp_path)
    assert len(snaps) == UNDO_MAX_SNAPSHOTS
    names = {p.name for p in snaps}
    assert "20200101T000000000000Z-aaaa0001" not in names
    assert "20200101T000000000001Z-aaaa0002" not in names
    assert undo_last_patch(tmp_path) == 0
    assert target.read_text(encoding="utf-8") == f"v{UNDO_MAX_SNAPSHOTS - 1}\n"


def test_apply_snapshot_os_error_aborts_before_writing_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "safe.txt"
    target.write_text("original\n", encoding="utf-8")
    real_write_bytes = Path.write_bytes

    def fail_on_undo_blob(self: Path, data: bytes) -> int:
        if UNDO_DIR_REL.parts[1] in self.parts and UNDO_BLOBS_DIR in self.parts:
            raise OSError("disk full")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_on_undo_blob)
    assert apply_patch_text(_patch_block("safe.txt", "original", "changed"), tmp_path) == 1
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
    entry = {"rel_path": "a.txt", "existed": True, "blob": "blobs/0001.bin", "after_sha8": "00000000"}
    (snap_dir / UNDO_MANIFEST_NAME).write_text(json.dumps({"version": 1, "entries": [entry]}), encoding="utf-8")
    assert undo_last_patch(repo, ignore_sha=True) == 1
    assert target.read_text(encoding="utf-8") == "old\n"
    assert snap_dir.is_dir()


def test_undo_empty_returns_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert undo_last_patch(tmp_path) == 1
    assert capsys.readouterr().err


def test_undo_lifo_chain_dry_run_and_empty_parent_cleanup(tmp_path: Path):
    orig = tmp_path / "keep.txt"
    orig.write_text("v1\n", encoding="utf-8")
    keep_dir = tmp_path / "keep_dir"
    keep_dir.mkdir()
    (keep_dir / "sibling.txt").write_text("stay\n", encoding="utf-8")
    assert apply_patch_text(_patch_block("keep.txt", "v1", "v2"), tmp_path) == 0
    patch2 = _write_block("keep_dir/sub/created.kt", "class C", directive="NEW_FILE") + _write_block(".ai/docs/temp.md", "tmp", directive="NEW_FILE")
    assert apply_patch_text(patch2, tmp_path) == 0
    assert undo_last_patch(tmp_path, dry_run=True) == 0
    assert (keep_dir / "sub" / "created.kt").exists()
    assert (tmp_path / ".ai" / "docs" / "temp.md").exists()
    assert len(_list_snapshots(tmp_path)) == 2
    assert undo_last_patch(tmp_path) == 0
    assert not (keep_dir / "sub").exists()
    assert (keep_dir / "sibling.txt").exists()
    assert not (tmp_path / ".ai" / "docs").exists()
    assert (tmp_path / ".ai").is_dir()
    assert orig.read_text(encoding="utf-8") == "v2\n"
    assert undo_last_patch(tmp_path) == 0
    assert orig.read_text(encoding="utf-8") == "v1\n"
    assert undo_last_patch(tmp_path) == 1


def test_undo_drift_protection_and_override_flags(tmp_path: Path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")
    assert apply_patch_text(_patch_block("a.txt", "a0", "a1") + _patch_block("b.txt", "b0", "b1"), tmp_path) == 0
    b.write_text("manual edit\n", encoding="utf-8")
    assert undo_last_patch(tmp_path) == 1
    assert a.read_text(encoding="utf-8") == "a1\n"
    assert len(_list_snapshots(tmp_path)) == 1
    b.unlink()
    assert undo_last_patch(tmp_path) == 1
    assert undo_last_patch(tmp_path, ignore_sha=True) == 0
    assert a.read_text(encoding="utf-8") == "a0\n"
    assert b.read_text(encoding="utf-8") == "b0\n"
    assert apply_patch_text(_patch_block("a.txt", "a0", "a2"), tmp_path) == 0
    a.write_text("edited again\n", encoding="utf-8")
    assert undo_last_patch(tmp_path, force_write=True) == 0
    assert a.read_text(encoding="utf-8") == "a0\n"


def _e(rel: str, existed: bool = False, blob: str | None = None, sha: str = "00000000") -> dict[str, object]:
    return {"rel_path": rel, "existed": existed, "blob": blob, "after_sha8": sha}


@pytest.mark.parametrize(
    ("manifest", "raw_manifest", "blobs"),
    [
        (None, None, {}),
        (None, "{invalid json", {}),
        ([], None, {}),
        ({"version": True, "entries": [_e("a.txt")]}, None, {}),
        ({"version": 2, "entries": [_e("a.txt")]}, None, {}),
        ({"version": 1, "entries": []}, None, {}),
        ({"version": 1, "entries": ["bad"]}, None, {}),
        ({"version": 1, "entries": [_e("../escape.txt")]}, None, {}),
        ({"version": 1, "entries": [_e("/etc/passwd")]}, None, {}),
        ({"version": 1, "entries": [_e("a\\b.txt")]}, None, {}),
        ({"version": 1, "entries": [_e("C:foo.txt")]}, None, {}),
        ({"version": 1, "entries": [_e(".ai/undo/x/manifest.json")]}, None, {}),
        ({"version": 1, "entries": [_e("a.txt"), _e("a.txt")]}, None, {}),
        ({"version": 1, "entries": [{"rel_path": "a.txt", "existed": "yes", "blob": None, "after_sha8": "00000000"}]}, None, {}),
        ({"version": 1, "entries": [_e("a.txt", sha="not-sha!")]}, None, {}),
        ({"version": 1, "entries": [_e("a.txt", True, "blobs/0001.bin")]}, None, {}),
        ({"version": 1, "entries": [_e("a.txt", True, "../outside.bin")]}, None, {}),
        ({"version": 1, "entries": [_e("a.txt", False, "blobs/0001.bin")]}, None, {"blobs/0001.bin": b"x"}),
    ],
)
def test_undo_rejects_corrupted_or_unsafe_snapshots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], manifest: object, raw_manifest: str | None, blobs: dict[str, bytes]
):
    _make_raw_snapshot(tmp_path, manifest, raw_manifest=raw_manifest, blobs=blobs)
    assert undo_last_patch(tmp_path, ignore_sha=True) == 1
    assert capsys.readouterr().err


def test_undo_rejects_symlink_target_and_symlink_blob(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    _try_symlink(repo / "link.txt", outside)
    _make_raw_snapshot(repo, {"version": 1, "entries": [_e("link.txt", True, "blobs/0001.bin")]}, blobs={"blobs/0001.bin": b"orig"})
    assert undo_last_patch(repo, ignore_sha=True) == 1
    snap = _make_raw_snapshot(
        repo,
        {"version": 1, "entries": [_e("ok.txt", True, "blobs/0001.bin")]},
        name="20260101T000000000001Z-00000002",
    )
    blob_dir = snap / UNDO_BLOBS_DIR
    blob_dir.mkdir()
    _try_symlink(blob_dir / "0001.bin", outside)
    assert undo_last_patch(repo, ignore_sha=True) == 1
    assert outside.read_text(encoding="utf-8") == "secret"


def test_undo_os_error_and_rmtree_failure_preserve_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    monkeypatch.setattr(Path, "write_bytes", real_write_bytes)

    def fail_rmtree(_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(shutil, "rmtree", fail_rmtree)
    assert undo_last_patch(tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "orig\n"
    assert len(_list_snapshots(tmp_path)) == 1


def test_create_snapshot_errors_dir_target_gone_file_and_sha_sync(tmp_path: Path):
    protected = FileState(content="", orig=None, eol="\n", existed=False, written=True, orig_bytes=None)
    with pytest.raises(UndoProtectedPathError):
        create_undo_snapshot(tmp_path, [(tmp_path / ".ai/undo/x", Path(".ai/undo/x"), protected, b"")])
    missing = FileState(content="a", orig="b", eol="\n", existed=True, written=True, orig_bytes=None)
    with pytest.raises(UndoMissingBytesError):
        create_undo_snapshot(tmp_path, [(tmp_path / "a.txt", Path("a.txt"), missing, b"a")])
    assert _list_snapshots(tmp_path) == []

    assert _snapshot_sha_lines(tmp_path, None) == []
    assert _snapshot_sha_lines(tmp_path, tmp_path / "no-snap") == []
    _sync_undo_snapshot_shas(tmp_path, tmp_path / "no-snap", ["a.txt"])
    bad_snap = _make_raw_snapshot(tmp_path, {"version": 1, "entries": "bad"})
    assert _snapshot_sha_lines(tmp_path, bad_snap) == []
    _sync_undo_snapshot_shas(tmp_path, bad_snap, ["a.txt"])

    (tmp_path / "dir_target").mkdir()
    _make_raw_snapshot(
        tmp_path, {"version": 1, "entries": [_e("dir_target")]}, name="20260101T000000000002Z-00000003"
    )
    assert undo_last_patch(tmp_path, ignore_sha=True) == 1
    _make_raw_snapshot(
        tmp_path, {"version": 1, "entries": [_e("already_gone.txt")]}, name="20260101T000000000003Z-00000004"
    )
    assert undo_last_patch(tmp_path, ignore_sha=True) == 0
