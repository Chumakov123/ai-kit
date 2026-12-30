from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ai_kit.core.ctx_builder import (
    _append_task_candidates,
    add_candidate,
    build_android_meta,
    build_project_meta,
    build_python_meta,
    collect_files_for_sha,
    collect_last_commit_paths,
    collect_paired_tests,
    find_paired_tests,
    format_read_slices_block,
    infer_lazy_paths,
    resolve_explicit_step_context,
)
from ai_kit.core.task_plan import ReadSpec, TaskStep


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def test_build_python_meta_variants(tmp_path: Path) -> None:
    assert build_python_meta(tmp_path) == ""

    pyproj = tmp_path / "pyproject.toml"
    pyproj.write_text(
        '[project]\n'
        'requires-python = ">=3.11"\n'
        'dependencies = ["a>=1", "b", "c", "d", "e", "f", "g"]\n'
        '[project.optional-dependencies]\n'
        'dev = ["pytest>=8", "ruff"]\n'
        '[tool.ruff]\n'
        'line-length = 100\n'
        'target-version = "py311"\n',
        encoding="utf-8",
    )
    meta = build_python_meta(tmp_path)
    assert meta == (
        "Project (python): requires-python >=3.11 | "
        "deps: a>=1, b, c, d, e, f, +1 | "
        "tools: pytest, ruff (line-length=100, target-version=py311)"
    )

    pyproj.write_text('[project]\ndependencies = []\n', encoding="utf-8")
    assert build_python_meta(tmp_path) == "Project (python): deps: none"

    pyproj.write_text("not = [valid\n", encoding="utf-8")
    assert build_python_meta(tmp_path) == ""

    pyproj.write_bytes(b"\xff\xfe")
    assert build_python_meta(tmp_path) == ""

    real = tmp_path / "real.toml"
    real.write_text('[project]\nrequires-python = ">=3.12"\n', encoding="utf-8")
    pyproj.unlink()
    try:
        os.symlink(real, pyproj)
    except OSError:
        return
    assert build_python_meta(tmp_path) == ""


def test_build_android_meta_and_dispatch(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "gradle").mkdir()
    (tmp_path / "feature").mkdir()
    (tmp_path / "app" / "build.gradle.kts").write_text(
        "android { compileSdk = 35\n defaultConfig { minSdk = 26 } }\n",
        encoding="utf-8",
    )
    (tmp_path / "feature" / "build.gradle.kts").write_text(
        'defaultConfig { targetSdk = 35 }\n',
        encoding="utf-8",
    )
    (tmp_path / "gradle" / "libs.versions.toml").write_text(
        '[versions]\nkotlin = "2.1.0"\n',
        encoding="utf-8",
    )
    meta = build_android_meta(tmp_path)
    assert meta == "Project (android): minSdk=26 | compileSdk=35 | targetSdk=35 | kotlin=2.1.0"
    assert build_project_meta(tmp_path, "android") == meta
    assert build_project_meta(tmp_path, "generic") == ""


def test_collect_files_for_sha_and_candidates(tmp_path: Path, monkeypatch) -> None:
    _init_git(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    f1 = src / "a.py"
    f2 = src / "b.py"
    ignored = src / "skip.log"
    f1.write_text("a = 1\n", encoding="utf-8")
    f2.write_text("b = 2\n", encoding="utf-8")
    ignored.write_text("log\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/a.py"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    assert collect_files_for_sha(tmp_path, ["src/a.py", "src/a.py"]) == ["src/a.py"]
    assert collect_files_for_sha(tmp_path, ["src"], ignore_pattern="*.log") == ["src/a.py"]

    untracked_dir = tmp_path / "extra"
    untracked_dir.mkdir()
    (untracked_dir / "u1.py").write_text("u = 1\n", encoding="utf-8")
    (untracked_dir / "u2.py").write_text("u = 2\n", encoding="utf-8")
    res = collect_files_for_sha(tmp_path, ["extra"], limit=1)
    assert len(res) == 2

    cands: list[str] = []
    assert add_candidate(tmp_path, "src/a.py", cands, "*.log") is True
    assert add_candidate(tmp_path, "src/a.py", cands, "*.log") is False
    assert add_candidate(tmp_path, "src/skip.log", cands, "*.log") is False


def test_find_and_collect_paired_tests(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "alpha.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "src" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "test_alpha.py").write_text("def test_a(): pass\n", encoding="utf-8")

    assert find_paired_tests(tmp_path, "src/alpha.py") == ["tests/test_alpha.py"]
    assert find_paired_tests(tmp_path, "src/__init__.py") == []
    assert find_paired_tests(tmp_path, "tests/test_alpha.py") == []
    assert collect_paired_tests(tmp_path, ["src/alpha.py"]) == ["tests/test_alpha.py"]

    kt_main = tmp_path / "app" / "src" / "main" / "kotlin"
    kt_test = tmp_path / "app" / "src" / "test" / "kotlin"
    kt_main.mkdir(parents=True)
    kt_test.mkdir(parents=True)
    (tmp_path / "app" / "build.gradle.kts").write_text("", encoding="utf-8")
    (kt_main / "HomeVm.kt").write_text("class HomeVm\n", encoding="utf-8")
    (kt_test / "HomeVmTestExtra.kt").write_text("class HomeVmTestExtra\n", encoding="utf-8")
    (kt_test / "HomeVmTest.kt").write_text("class HomeVmTest\n", encoding="utf-8")
    assert find_paired_tests(tmp_path, "app/src/main/kotlin/HomeVm.kt") == [
        "app/src/test/kotlin/HomeVmTest.kt",
        "app/src/test/kotlin/HomeVmTestExtra.kt",
    ]


def test_find_paired_tests_strict_python_mirror_priority_and_safety(tmp_path: Path) -> None:
    src_mod = tmp_path / "src" / "ai_kit" / "core" / "watcher.py"
    src_mod.parent.mkdir(parents=True)
    src_mod.write_text("x = 1\n", encoding="utf-8")
    alpha = tmp_path / "src" / "alpha.py"
    alpha.write_text("a = 1\n", encoding="utf-8")
    flat_alpha = tmp_path / "tests" / "test_alpha.py"
    flat_alpha.parent.mkdir(parents=True)
    flat_alpha.write_text("def test_a(): pass\n", encoding="utf-8")

    # Unrelated subpackage test must never match.
    other_test = tmp_path / "tests" / "other" / "test_watcher.py"
    other_test.parent.mkdir(parents=True)
    other_test.write_text("def test_other(): pass\n", encoding="utf-8")
    rel_src = "src/ai_kit/core/watcher.py"
    assert find_paired_tests(tmp_path, rel_src) == []

    # Priority order: full mirror -> shortened mirror -> flat.
    flat_rel = "tests/test_watcher.py"
    mid_rel = "tests/core/test_watcher.py"
    deep_rel = "tests/ai_kit/core/test_watcher.py"
    for rel in (flat_rel, mid_rel, deep_rel):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_w(): pass\n", encoding="utf-8")
        assert find_paired_tests(tmp_path, rel_src) == [rel]

    # Ignored deeper candidates fall back to valid shallower/flat tests.
    assert find_paired_tests(tmp_path, rel_src, ignore_pattern="tests/ai_kit/**") == [mid_rel]
    assert find_paired_tests(
        tmp_path, rel_src, ignore_pattern="tests/ai_kit/**,tests/core/**"
    ) == [flat_rel]

    # Windows slashes work for both lookup and deduplication in collect_paired_tests.
    assert find_paired_tests(tmp_path, r"src\ai_kit\core\watcher.py") == [deep_rel]
    assert collect_paired_tests(tmp_path, [r"src\alpha.py"]) == ["tests/test_alpha.py"]
    assert collect_paired_tests(tmp_path, [r"src\alpha.py", r"tests\test_alpha.py"]) == []

    # Absolute paths and traversal segments are rejected.
    for bad_rel in (
        "",
        "/src/alpha.py",
        "../src/alpha.py",
        "src/../src/alpha.py",
        r"C:\repo\src\alpha.py",
        "C:/repo/src/alpha.py",
        r"\\server\share\src\alpha.py",
        str(alpha),
    ):
        assert find_paired_tests(tmp_path, bad_rel) == []

    # Symlink in deeper mirror falls back to next valid candidate.
    deep_path = tmp_path / deep_rel
    target_dummy = tmp_path / "dummy_test.py"
    target_dummy.write_text("def test_dummy(): pass\n", encoding="utf-8")
    deep_path.unlink()
    try:
        os.symlink(target_dummy, deep_path)
    except OSError:
        return
    assert find_paired_tests(tmp_path, rel_src) == [mid_rel]


def test_infer_lazy_paths_and_last_commit(tmp_path: Path) -> None:
    _init_git(tmp_path)
    (tmp_path / ".ai").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "one.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "two.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "test_one.py").write_text("def test_one(): pass\n", encoding="utf-8")
    (tmp_path / ".ai" / "current-task.md").write_text(
        "# Plan\n\n## Steps\n- [ ] Step 1 (`one.py`)\n",
        encoding="utf-8",
    )

    assert collect_last_commit_paths(tmp_path, "") == []

    subprocess.run(
        ["git", "add", "one.py", "two.py", "tests/test_one.py", ".ai/current-task.md"],
        check=True,
        cwd=tmp_path,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    files, src = infer_lazy_paths(tmp_path, "")
    assert src == "current-task.md"
    assert files == ["one.py", "tests/test_one.py"]

    files_no_task, src_no_task = infer_lazy_paths(tmp_path, "", use_task=False)
    assert src_no_task == "git log"
    assert "one.py" in files_no_task

    assert infer_lazy_paths(tmp_path, "", use_git=False, use_task=False) == ([], "")

    (tmp_path / "one.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "one.py"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "update one"], check=True, cwd=tmp_path, capture_output=True)
    assert collect_last_commit_paths(tmp_path, "") == ["one.py", "tests/test_one.py"]


def _make_step(
    *,
    edit_paths: tuple[str, ...] = (),
    create_paths: tuple[str, ...] = (),
    read_specs: tuple[ReadSpec, ...] = (),
    sig_paths: tuple[str, ...] = (),
) -> TaskStep:
    return TaskStep(
        index=1,
        line_index=0,
        checked=False,
        title="Step",
        body="",
        raw_text="- [ ] Step",
        edit_paths=edit_paths,
        create_paths=create_paths,
        read_specs=read_specs,
        sig_paths=sig_paths,
    )


def test_resolve_explicit_step_context_slices_and_format(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "target.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_target.py").write_text("def test_t(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_new_mod.py").write_text("def test_n(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "reader.py").write_text("r = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_reader.py").write_text("def test_r(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "sig_only.py").write_text("s = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_sig_only.py").write_text("def test_s(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "mod.py").write_text(
        "def helper(a: int) -> int:\n"
        "    return a + 1\n"
        "\n"
        "\n"
        "class Service:\n"
        "    @staticmethod\n"
        "    def run(value: str) -> str:\n"
        "        return value.strip()\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_mod.py").write_text("def test_m(): pass\n", encoding="utf-8")

    step = _make_step(
        edit_paths=("src/target.py",),
        create_paths=("src/new_mod.py",),
        read_specs=(
            ReadSpec("src/reader.py"),
            ReadSpec("src/mod.py", "helper"),
            ReadSpec("src/mod.py", "Service.run"),
        ),
        sig_paths=("src/sig_only.py",),
    )
    ctx = resolve_explicit_step_context(tmp_path, step)

    assert ctx.edit_files == ("src/target.py",)
    assert ctx.create_files == ("src/new_mod.py",)
    assert ctx.read_full_files == ("src/reader.py",)
    assert ctx.sig_files == ("src/sig_only.py",)
    assert ctx.paired_tests == ("tests/test_target.py", "tests/test_new_mod.py")
    assert ctx.warnings == ()

    assert len(ctx.read_slices) == 2
    s1, s2 = ctx.read_slices
    assert (s1.path, s1.symbol, s1.start_line, s1.end_line, s1.is_fallback) == (
        "src/mod.py",
        "helper",
        1,
        2,
        False,
    )
    assert s1.content == "def helper(a: int) -> int:\n    return a + 1"
    assert (s2.path, s2.symbol, s2.start_line, s2.end_line, s2.is_fallback) == (
        "src/mod.py",
        "Service.run",
        6,
        8,
        False,
    )
    assert s2.content == (
        "    @staticmethod\n    def run(value: str) -> str:\n        return value.strip()"
    )

    block = format_read_slices_block(ctx.read_slices)
    assert block.startswith("### Read-only slices\n\n")
    assert "#### `src/mod.py::helper` [L1-L2]" in block
    assert "#### `src/mod.py::Service.run` [L6-L8]" in block
    assert "```python\ndef helper(a: int) -> int:" in block
    assert format_read_slices_block(()) == ""


def test_resolve_explicit_step_context_fallbacks_and_create_existing(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def helper() -> None:\n    pass\n", encoding="utf-8")
    (tmp_path / "dup.py").write_text(
        "def dup_fn() -> int:\n    return 1\n\ndef dup_fn() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (tmp_path / "Main.kt").write_text("class Main {\n    fun start() {}\n}\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Title\nBody\n", encoding="utf-8")
    (tmp_path / "exists.py").write_text("ok = True\n", encoding="utf-8")

    step = _make_step(
        create_paths=("exists.py", "fresh.py"),
        read_specs=(
            ReadSpec("mod.py", "hlper"),
            ReadSpec("dup.py", "dup_fn"),
            ReadSpec("broken.py", "broken"),
            ReadSpec("Main.kt", "Main"),
            ReadSpec("notes.md", "Title"),
        ),
    )
    ctx = resolve_explicit_step_context(tmp_path, step)

    assert ctx.create_files == ("fresh.py",)
    assert any("exists.py" in w and "already exists" in w for w in ctx.warnings)
    assert len(ctx.read_slices) == 5

    by_key = {(sl.path, sl.symbol): sl for sl in ctx.read_slices}
    missing = by_key[("mod.py", "hlper")]
    assert missing.is_fallback is True
    assert "Did you mean" in missing.note
    assert "def helper() -> None: ..." in missing.content

    ambig = by_key[("dup.py", "dup_fn")]
    assert ambig.is_fallback is True
    assert "Ambiguous" in ambig.note
    assert "def dup_fn()" in ambig.content

    broken = by_key[("broken.py", "broken")]
    assert broken.is_fallback is True
    assert "SyntaxError" in broken.note
    assert "def broken(:" in broken.content

    kt = by_key[("Main.kt", "Main")]
    assert kt.is_fallback is True
    assert "Python" in kt.note
    assert "Main" in kt.content

    md = by_key[("notes.md", "Title")]
    assert md.is_fallback is True
    assert md.content == ""
    assert (md.start_line, md.end_line) == (0, 0)

    rendered = format_read_slices_block(ctx.read_slices)
    assert "#### `mod.py::hlper` (fallback: skeleton —" in rendered
    assert "#### `notes.md::Title` (fallback: skeleton unavailable —" in rendered


def test_resolve_explicit_step_context_security_dedup_and_encoding(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def fn() -> int:\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def fn() -> int:\n    return 2\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("def fn() -> int:\n    return 3\n", encoding="utf-8")
    (tmp_path / "d.py").write_text(
        "def fn() -> int:\n    return 4\n\ndef other() -> int:\n    return 5\n",
        encoding="utf-8",
    )
    (tmp_path / "secret.py").write_text("TOKEN = 'x'\n", encoding="utf-8")

    weird = tmp_path / "weird.py"
    weird.write_bytes(
        b"\xef\xbb\xbf# note \xff\xfe\r\ndef greet() -> str:\r\n    return 'hi'\r\n"
    )
    pure_cr = tmp_path / "pure_cr.py"
    pure_cr.write_bytes(b"\xef\xbb\xbfdef cr_fn() -> int:\r    return 7\r")

    link_path = tmp_path / "link.py"
    has_symlink = False
    try:
        os.symlink(tmp_path / "a.py", link_path)
        has_symlink = True
    except OSError:
        has_symlink = False

    bad_edit = ("../outside.py", str(tmp_path / "a.py"), "secret.py")
    if has_symlink:
        bad_edit = (*bad_edit, "link.py")

    step = _make_step(
        edit_paths=("a.py", "a.py", *bad_edit),
        create_paths=("../new_out.py", "secret.py"),
        read_specs=(
            ReadSpec("a.py"),
            ReadSpec("a.py", "fn"),
            ReadSpec("b.py"),
            ReadSpec("b.py", "fn"),
            ReadSpec("c.py", "missing_sym"),
            ReadSpec("d.py", "fn"),
            ReadSpec("d.py", "fn"),
            ReadSpec("d.py", "other"),
            ReadSpec("weird.py", "greet"),
            ReadSpec("pure_cr.py", "cr_fn"),
            ReadSpec("secret.py", "TOKEN"),
            ReadSpec("missing.py", "nope"),
        ),
        sig_paths=("a.py", "b.py", "c.py", "secret.py"),
    )
    ctx = resolve_explicit_step_context(tmp_path, step, ignore_pattern="secret.py")

    assert ctx.edit_files == ("a.py",)
    assert ctx.create_files == ()
    assert ctx.read_full_files == ("b.py",)
    assert ctx.sig_files == ()
    assert [(sl.path, sl.symbol) for sl in ctx.read_slices] == [
        ("c.py", "missing_sym"),
        ("d.py", "fn"),
        ("d.py", "other"),
        ("weird.py", "greet"),
        ("pure_cr.py", "cr_fn"),
    ]

    by_key = {(sl.path, sl.symbol): sl for sl in ctx.read_slices}
    assert by_key[("c.py", "missing_sym")].is_fallback is True
    assert by_key[("weird.py", "greet")].content == "def greet() -> str:\n    return 'hi'"
    assert (by_key[("weird.py", "greet")].start_line, by_key[("weird.py", "greet")].end_line) == (
        2,
        3,
    )
    assert by_key[("pure_cr.py", "cr_fn")].content == "def cr_fn() -> int:\n    return 7"
    assert "\r" not in by_key[("weird.py", "greet")].content
    assert "\ufeff" not in by_key[("weird.py", "greet")].content
    assert any("../outside.py" in w for w in ctx.warnings)
    assert any("secret.py" in w for w in ctx.warnings)
    assert any("missing.py" in w for w in ctx.warnings)
    if has_symlink:
        assert any("link.py" in w for w in ctx.warnings)


def test_append_task_candidates_explicit_vs_legacy(tmp_path: Path) -> None:
    (tmp_path / ".ai").mkdir()
    (tmp_path / "tests").mkdir()
    for name in ("prose.py", "edited.py", "read_ref.py", "sigged.py", "ignored.py"):
        (tmp_path / name).write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_edited.py").write_text("def test_e(): pass\n", encoding="utf-8")

    task_file = tmp_path / ".ai" / "current-task.md"
    task_file.write_text(
        "# Plan\n\n## Steps\n"
        "- [ ] Step 1 (`prose.py`)\n"
        "  - Edit: `edited.py`, `ignored.py`\n"
        "  - Read: `read_ref.py::helper`, `read_ref.py`\n"
        "  - Sig: `sigged.py`\n",
        encoding="utf-8",
    )
    cands: list[str] = []
    assert _append_task_candidates(tmp_path, cands, "ignored.py", limit=10) is True
    assert cands == ["edited.py", "read_ref.py", "sigged.py"]

    limited: list[str] = []
    assert _append_task_candidates(tmp_path, limited, "", limit=1) is True
    assert limited == ["edited.py"]

    files, src = infer_lazy_paths(tmp_path, "ignored.py", use_git=False)
    assert src == "current-task.md"
    assert files == ["edited.py", "read_ref.py", "sigged.py", "tests/test_edited.py"]

    # Explicit Read-only step includes read_specs paths.
    task_file.write_text(
        "# Plan\n\n## Steps\n"
        "- [ ] Step 1 (`prose.py`)\n"
        "  - Read: `read_ref.py::helper`\n",
        encoding="utf-8",
    )
    read_only: list[str] = []
    assert _append_task_candidates(tmp_path, read_only, "", limit=10) is True
    assert read_only == ["read_ref.py"]

    # Explicit Create-only step must not fall back to scanning prose.
    task_file.write_text(
        "# Plan\n\n## Steps\n"
        "- [ ] Step 1 (`prose.py`)\n"
        "  - Create: `brand_new.py`\n",
        encoding="utf-8",
    )
    create_only: list[str] = []
    assert _append_task_candidates(tmp_path, create_only, "", limit=10) is False
    assert create_only == []

    # Legacy step without explicit context keeps prose scanning behavior.
    task_file.write_text(
        "# Plan\n\n## Steps\n"
        "- [ ] Step 1 (`prose.py`)\n",
        encoding="utf-8",
    )
    legacy: list[str] = []
    assert _append_task_candidates(tmp_path, legacy, "", limit=10) is True
    assert legacy == ["prose.py"]
