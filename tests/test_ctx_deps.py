from __future__ import annotations

import ast
import os
from pathlib import Path

from ai_kit.core.ctx_deps import (
    _order_symbol_search_files,
    build_step_context_block,
    collect_kt_defs,
    collect_py_defs,
    extract_backtick_identifiers,
    format_py_node_sig,
    is_test_rel_path,
    read_code_file_safe,
    resolve_1hop_dependencies,
    sig_contains_symbol,
)


def test_extract_backtick_identifiers_filters_and_limits() -> None:
    text = (
        "Check `alpha_fn()`, `pkg.mod.BetaClass`, `src/app.py`, `ctx.py`, "
        "`--flag`, `a:b`, `python`, `xy`, `gamma_sym`, `alpha_fn`.\n"
        "```python\n`ignored_inside_fence`\n```\n"
    )
    assert extract_backtick_identifiers(text) == [
        "alpha_fn",
        "mod",
        "BetaClass",
        "gamma_sym",
    ]
    assert extract_backtick_identifiers(text, limit=2) == ["alpha_fn", "mod"]
    assert extract_backtick_identifiers("") == []


def test_read_code_file_safe_guards(tmp_path: Path) -> None:
    good = tmp_path / "ok.py"
    good.write_text("x = 1\n", encoding="utf-8")
    loaded = read_code_file_safe(tmp_path, "ok.py")
    assert loaded is not None
    assert loaded[1] == "ok.py"
    assert loaded[2] == "x = 1\n"

    assert read_code_file_safe(tmp_path, "ok.py", ignore_pattern="*.py") is None
    assert read_code_file_safe(tmp_path, "ok.py", max_bytes=2) is None
    assert read_code_file_safe(tmp_path, "../escape.py") is None

    bad_utf8 = tmp_path / "bad.bin"
    bad_utf8.write_bytes(b"\xff\xfe")
    assert read_code_file_safe(tmp_path, "bad.bin", errors="strict") is None

    link = tmp_path / "link.py"
    try:
        os.symlink(good, link)
    except OSError:
        return
    assert read_code_file_safe(tmp_path, "link.py") is None


def test_resolve_1hop_dependencies_python_and_jvm(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "demo"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text("def help_me() -> int:\n    return 1\n", encoding="utf-8")
    (pkg / "extra.py").write_text("VALUE = 1\n", encoding="utf-8")
    (sub / "mod.py").write_text("def run() -> None:\n    pass\n", encoding="utf-8")
    (pkg / "main.py").write_text(
        "import demo.helper\n"
        "from demo.sub import mod\n"
        "from . import extra\n",
        encoding="utf-8",
    )
    (pkg / "broken.py").write_text("def oops(:\n", encoding="utf-8")

    deps = resolve_1hop_dependencies(tmp_path, ["src/demo/main.py", "src/demo/broken.py"])
    assert deps == ["src/demo/helper.py", "src/demo/sub/mod.py", "src/demo/extra.py"]
    assert len(resolve_1hop_dependencies(tmp_path, ["src/demo/main.py"], max_deps=1)) == 1

    kt_dir = tmp_path / "app" / "src" / "main" / "kotlin" / "com" / "ex"
    kt_dir.mkdir(parents=True)
    (tmp_path / "app" / "build.gradle.kts").write_text("", encoding="utf-8")
    (kt_dir / "Repo.kt").write_text("class Repo {}\n", encoding="utf-8")
    (kt_dir / "Vm.kt").write_text(
        "import com.ex.Repo\nimport com.ex.*\nclass Vm(val r: Repo)\n",
        encoding="utf-8",
    )
    assert resolve_1hop_dependencies(tmp_path, ["app/src/main/kotlin/com/ex/Vm.kt"]) == [
        "app/src/main/kotlin/com/ex/Repo.kt"
    ]


def test_format_and_collect_defs() -> None:
    src = (
        "CONST: int = 1\n"
        "PLAIN = 2\n"
        "def single(): return 1\n"
        "async def multi(\n"
        "    alpha: str,\n"
        "    beta: int = 0,\n"
        ") -> str:\n"
        "    return alpha\n"
        "class Box:\n"
        "    def method(self) -> None:\n"
        "        pass\n"
    )
    defs = collect_py_defs(src)
    assert defs["CONST"][0] == 1
    assert defs["PLAIN"][0] == 2
    assert defs["single"][1] == "def single(): return 1"
    assert defs["multi"][1] == "async def multi( alpha: str, beta: int = 0, ) -> str: ..."
    assert "Box" in defs
    assert "method" in defs
    assert collect_py_defs("def broken(:") == {}

    long_fn = "def f(" + ", ".join(f"arg{i}: int" for i in range(30)) + "):\n    pass\n"
    tree = ast.parse(long_fn)
    sig = format_py_node_sig(long_fn.splitlines(), tree.body[0])
    assert sig.endswith("...")
    assert len(sig) == 163

    kt_src = "class Service {\n    suspend fun load(id: String) {\n    }\n    val ignored = 1\n}\n"
    kt_defs = collect_kt_defs(kt_src, {"Service", "load"})
    assert kt_defs["Service"] == (1, "class Service { ... }")
    assert kt_defs["load"] == (2, "suspend fun load(id: String) { ... }")
    assert "ignored" not in kt_defs


def test_predicates_and_build_step_context_block(tmp_path: Path) -> None:
    assert is_test_rel_path("tests/test_mod.py") is True
    assert is_test_rel_path("app/src/test/kotlin/FooTest.kt") is True
    assert is_test_rel_path("src/mod.py") is False
    assert sig_contains_symbol("def helper(x: int) -> None: ...", "helper") is True
    assert sig_contains_symbol("API: str = ...", "API") is True
    assert sig_contains_symbol("def other(): ...", "helper") is False

    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    (src_dir / "dep.py").write_text("def dep_fn() -> int:\n    return 1\n", encoding="utf-8")
    (src_dir / "target.py").write_text(
        "import dep\n\ndef local_sym() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (src_dir / "other.py").write_text("def external_sym() -> None:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_other.py").write_text(
        "def external_sym() -> None:\n    pass\n",
        encoding="utf-8",
    )

    block = build_step_context_block(
        tmp_path,
        ["src/target.py"],
        "Use `local_sym`, `dep_fn`, and `external_sym`.",
    )
    assert "### Active step dependencies and symbols" in block
    assert "#### `src/dep.py` (1-hop)" in block
    assert "def dep_fn() -> int: ..." in block
    assert "#### Symbols from active step" in block
    assert "`external_sym` (`src/other.py:1`)" in block
    assert "`local_sym`" not in block

    assert build_step_context_block(tmp_path, [], "No backticks here") == ""


def test_cross_stack_filtering_for_python_stack(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "app.py").write_text("def py_fn() -> None:\n    pass\n", encoding="utf-8")

    kt_dir = tmp_path / "app" / "src" / "main" / "kotlin" / "com" / "ex"
    kt_dir.mkdir(parents=True)
    (tmp_path / "app" / "build.gradle.kts").write_text("", encoding="utf-8")
    (kt_dir / "Repo.kt").write_text("class Repo {\n    fun fetch() {}\n}\n", encoding="utf-8")
    (kt_dir / "Legacy.java").write_text("class Legacy {}\n", encoding="utf-8")
    (kt_dir / "Vm.kt").write_text(
        "import com.ex.Repo\nimport com.ex.Legacy\nclass Vm(val r: Repo)\n",
        encoding="utf-8",
    )
    vm_rel = "app/src/main/kotlin/com/ex/Vm.kt"
    repo_rel = "app/src/main/kotlin/com/ex/Repo.kt"
    legacy_rel = "app/src/main/kotlin/com/ex/Legacy.java"
    gradle_rel = "app/build.gradle.kts"

    # resolve_1hop_dependencies filters .kt/.java when stack="python" unless mentioned
    assert resolve_1hop_dependencies(tmp_path, [vm_rel], stack="python") == []
    assert resolve_1hop_dependencies(
        tmp_path, [vm_rel], stack="python", step_text="Check MyRepo.kt"
    ) == []
    assert resolve_1hop_dependencies(
        tmp_path, [vm_rel], stack="python", step_text="Update `Repo.kt`"
    ) == [repo_rel]
    assert resolve_1hop_dependencies(
        tmp_path, [vm_rel], stack="python", step_text=f"Touch `{legacy_rel}`"
    ) == [legacy_rel]
    assert resolve_1hop_dependencies(tmp_path, [vm_rel], stack="android") == [
        repo_rel,
        legacy_rel,
    ]
    assert resolve_1hop_dependencies(tmp_path, [vm_rel], stack=None) == [
        repo_rel,
        legacy_rel,
    ]

    # _order_symbol_search_files filters .kt/.kts/.java when stack="python" unless mentioned
    pool = ["src/app.py", repo_rel, legacy_rel, gradle_rel]
    assert _order_symbol_search_files(pool, [], [repo_rel], "", stack="python") == ["src/app.py"]
    assert _order_symbol_search_files(
        pool,
        [],
        [repo_rel],
        "",
        stack="python",
        step_text="Inspect Repo.kt and build.gradle.kts",
    ) == [repo_rel, "src/app.py", gradle_rel]
    assert _order_symbol_search_files(pool, [], [repo_rel], "", stack="android") == [
        repo_rel,
        "src/app.py",
        legacy_rel,
        gradle_rel,
    ]
    assert _order_symbol_search_files(pool, [], [repo_rel], "", stack=None) == [
        repo_rel,
        "src/app.py",
        legacy_rel,
        gradle_rel,
    ]

    # build_step_context_block filters Kotlin deps and symbol hits under stack="python"
    block_py = build_step_context_block(
        tmp_path,
        [vm_rel],
        "Call `fetch` and `py_fn`.",
        stack="python",
    )
    assert repo_rel not in block_py
    assert legacy_rel not in block_py
    assert "`py_fn` (`src/app.py:1`)" in block_py

    block_py_mentioned = build_step_context_block(
        tmp_path,
        [vm_rel],
        "Check `Repo.kt` for `fetch` and `py_fn`.",
        stack="python",
    )
    assert f"#### `{repo_rel}` (1-hop)" in block_py_mentioned
    assert legacy_rel not in block_py_mentioned
    assert "`py_fn` (`src/app.py:1`)" in block_py_mentioned

    block_android = build_step_context_block(
        tmp_path,
        [vm_rel],
        "Call `fetch` and `py_fn`.",
        stack="android",
    )
    assert f"#### `{repo_rel}` (1-hop)" in block_android
    assert "`py_fn` (`src/app.py:1`)" in block_android


def test_build_step_context_block_fallback_dep_rels(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "dep.py").write_text("def dep_fn() -> int:\n    return 1\n", encoding="utf-8")
    (src_dir / "target.py").write_text("import dep\n", encoding="utf-8")
    (src_dir / "seed_a.py").write_text(
        "def seed_fn() -> str:\n    return 'a'\n",
        encoding="utf-8",
    )
    (src_dir / "seed_b.py").write_text(
        "def seed_b_fn() -> str:\n    return 'b'\n",
        encoding="utf-8",
    )
    (src_dir / "ignored.py").write_text("def ignored_fn() -> None:\n    pass\n", encoding="utf-8")
    (src_dir / "other.py").write_text("def ext_fn() -> None:\n    pass\n", encoding="utf-8")

    kt_dir = tmp_path / "app" / "src" / "main" / "kotlin" / "com" / "ex"
    kt_dir.mkdir(parents=True)
    kt_file = kt_dir / "Helper.kt"
    kt_file.write_text("class Helper {\n    fun assist() {}\n}\n", encoding="utf-8")
    kt_rel = "app/src/main/kotlin/com/ex/Helper.kt"

    assert build_step_context_block(tmp_path, [], "No backticks here") == ""
    assert (
        build_step_context_block(tmp_path, [], "No backticks here", fallback_dep_rels=[]) == ""
    )

    fallback_candidates = [
        "src/target.py",
        "./src/target.py",
        "src/dep.py",
        "src\\dep.py",
        "../outside.py",
        "src/missing.py",
        "src/ignored.py",
        kt_rel,
        "src/seed_a.py",
        "./src/seed_a.py",
        "src/seed_b.py",
    ]
    block = build_step_context_block(
        tmp_path,
        ["./src/target.py"],
        "Use `dep_fn`, `seed_fn`, and `ext_fn`.",
        ignore_pattern="src/ignored.py",
        max_deps=3,
        stack="python",
        fallback_dep_rels=fallback_candidates,
    )
    assert block.index("#### `src/dep.py` (1-hop)") < block.index("#### `src/seed_a.py` (seed)")
    assert block.count("#### `src/seed_a.py` (seed)") == 1
    assert "#### `src/seed_b.py` (seed)" in block
    assert "src/target.py" not in block
    assert "src/ignored.py" not in block
    assert kt_rel not in block
    assert "#### Symbols from active step" in block
    assert "`ext_fn` (`src/other.py:1`)" in block
    assert "`seed_fn` (" not in block
    assert "`dep_fn` (" not in block

    capped = build_step_context_block(
        tmp_path,
        ["src/target.py"],
        "Use `dep_fn` and `seed_fn`.",
        max_deps=1,
        fallback_dep_rels=["src/seed_a.py"],
    )
    assert "#### `src/dep.py` (1-hop)" in capped
    assert "#### `src/seed_a.py` (seed)" not in capped
    assert "`seed_fn` (`src/seed_a.py:1`)" in capped

    block_kt_mentioned = build_step_context_block(
        tmp_path,
        ["src/target.py"],
        "Check `Helper.kt` for `assist`.",
        max_deps=2,
        stack="python",
        fallback_dep_rels=[kt_rel],
    )
    assert f"#### `{kt_rel}` (seed)" in block_kt_mentioned
    assert "`assist` (" not in block_kt_mentioned

    block_android = build_step_context_block(
        tmp_path,
        ["src/target.py"],
        "Call `assist`.",
        max_deps=2,
        stack="android",
        fallback_dep_rels=[kt_rel],
    )
    assert f"#### `{kt_rel}` (seed)" in block_android

    link = src_dir / "seed_link.py"
    try:
        os.symlink(src_dir / "seed_a.py", link)
    except OSError:
        return
    block_sym = build_step_context_block(
        tmp_path,
        [],
        "Use `seed_fn`.",
        fallback_dep_rels=["src/seed_link.py"],
    )
    assert "seed_link.py" not in block_sym
