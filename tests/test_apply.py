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