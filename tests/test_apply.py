from __future__ import annotations

from pathlib import Path

from ai_kit.commands.apply import apply_patch_text
from ai_kit.core.contracts import is_patch_payload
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