from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.core.test_context import (
    _collect_dep_snippets,
    _count_file_lines,
    all_repo_source_files,
    analyze_target,
    is_kotlin_main_file,
    is_python_source_file,
    is_python_test_path,
    resolve_target,
    resolve_target_candidates,
)


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def _commit_all(repo: Path) -> None:
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)


def test_path_predicates():
    assert is_python_test_path("tests/sample.py")
    assert is_python_test_path("pkg/foo_test.py")
    assert is_python_test_path("pkg/conftest.py")
    assert not is_python_test_path("src/pkg/service.py")

    assert is_python_source_file("src/pkg/service.py")
    assert not is_python_source_file("src/pkg/__init__.py")
    assert not is_python_source_file("src/pkg/conftest.py")
    assert not is_python_source_file("notes.md")
    assert not is_python_source_file("tests/test_service.py")

    assert is_kotlin_main_file("app/src/main/kotlin/com/acme/Vm.kt")
    assert is_kotlin_main_file("shared/src/commonMain/kotlin/com/acme/Repo.kt")
    assert is_kotlin_main_file("shared/src/androidMain/java/com/acme/Helper.java")
    assert not is_kotlin_main_file("app/src/test/kotlin/com/acme/VmTest.kt")


def test_all_repo_source_files_fallback_untracked(tmp_path: Path):
    py_file = tmp_path / "src/mod.py"
    skip_py = tmp_path / ".venv/ignored.py"
    kt_file = tmp_path / "app/src/main/kotlin/A.kt"
    skip_kt = tmp_path / "build/Gen.kt"
    for p in (py_file, skip_py, kt_file, skip_kt):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")

    assert all_repo_source_files(tmp_path, "python") == ["src/mod.py"]
    assert all_repo_source_files(tmp_path, "android") == ["app/src/main/kotlin/A.kt"]


def test_resolve_target_variants(tmp_path: Path, capsys):
    _init_git(tmp_path)
    (tmp_path / "src/pkg/alpha.py").parent.mkdir(parents=True)
    (tmp_path / "src/pkg/alpha.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "src/pkg/sub/alpha.py").parent.mkdir(parents=True)
    (tmp_path / "src/pkg/sub/alpha.py").write_text("a = 2\n", encoding="utf-8")
    (tmp_path / "src/pkg/beta_tool.py").write_text("b = 1\n", encoding="utf-8")
    (tmp_path / "app/src/main/kotlin/com/acme/AuthRepo.kt").parent.mkdir(parents=True)
    (tmp_path / "app/src/main/kotlin/com/acme/AuthRepo.kt").write_text(
        "package com.acme\nclass AuthRepo\n", encoding="utf-8"
    )
    _commit_all(tmp_path)

    # Direct file path inside repo
    direct = tmp_path / "src/pkg/beta_tool.py"
    assert resolve_target(str(direct), tmp_path, "python") == ("src/pkg/beta_tool.py", 0)

    # Stripped suffix test name and partial match
    assert resolve_target("beta_tool_test", tmp_path, "python") == ("src/pkg/beta_tool.py", 0)
    assert "Распознал имя теста" in capsys.readouterr().err
    assert resolve_target("beta", tmp_path, "python") == ("src/pkg/beta_tool.py", 0)
    assert resolve_target("AuthRepoTests", tmp_path, "android") == (
        "app/src/main/kotlin/com/acme/AuthRepo.kt",
        0,
    )
    capsys.readouterr()

    # Ambiguous resolution: picker, tty cancel, non-tty error
    assert resolve_target_candidates("alpha", tmp_path, "python").status == "ambiguous"
    assert resolve_target(
        "alpha", tmp_path, "python", picker=lambda items: [items[1]]
    ) == ("src/pkg/sub/alpha.py", 0)
    assert resolve_target("alpha", tmp_path, "python", is_tty=True) == (None, 0)
    assert "Выбор отменён" in capsys.readouterr().err
    assert resolve_target("alpha", tmp_path, "python", is_tty=False) == (None, 1)
    assert "Найдено несколько совпадений" in capsys.readouterr().err

    # Not found for python and kotlin
    assert resolve_target("missing", tmp_path, "python") == (None, 1)
    assert "проекте" in capsys.readouterr().err
    assert resolve_target("Missing.kt", tmp_path, "python") == (None, 1)
    assert "src/(main|commonMain|androidMain)" in capsys.readouterr().err


def test_python_analysis_relative_imports_suffix_and_edge_cases(tmp_path: Path):
    _init_git(tmp_path)
    pkg = tmp_path / "src/pkg"
    sub = pkg / "sub"
    tests = tmp_path / "tests"
    sub.mkdir(parents=True)
    tests.mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text("def help_me() -> int:\n    return 1\n", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "leaf.py").write_text("def leaf() -> str:\n    return 'x'\n", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "import pkg.helper\n"
        "from . import helper\n"
        "from .sub import leaf\n"
        "from . import missing_mod\n"
        "from .. import root_missing\n"
        "def run() -> int:\n"
        "    return helper.help_me()\n",
        encoding="utf-8",
    )
    (pkg / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (tests / "a_test.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tests / "b_test.py").write_text("def test_b(): pass\n", encoding="utf-8")
    sample_ext = tmp_path / "tests/custom_sample.py"
    sample_ext.write_text("def test_custom(): pass\n", encoding="utf-8")
    _commit_all(tmp_path)

    meta = analyze_target(tmp_path, "src/pkg/mod.py", sample_override=str(sample_ext))
    assert meta.expected_test_path == "tests/mod_test.py"
    assert meta.sample_test == "tests/custom_sample.py"
    assert meta.stack == ["pytest"]
    assert "src/pkg/helper.py" in meta.dep_files
    assert "src/pkg/sub/leaf.py" in meta.dep_files
    assert "src/pkg/sub/__init__.py" in meta.dep_files

    meta_no_deps = analyze_target(tmp_path, "src/pkg/mod.py", no_deps=True)
    assert meta_no_deps.dep_files == []

    meta_broken = analyze_target(tmp_path, "src/pkg/broken.py")
    assert meta_broken.dep_files == []

    # Invalid sample override outside repo is ignored
    outside = tmp_path.parent / f"outside_{tmp_path.name}.py"
    meta_bad_sample = analyze_target(tmp_path, "src/pkg/mod.py", sample_override=str(outside))
    assert meta_bad_sample.sample_test is None

    # Local diff stat populates diff_note
    (pkg / "mod.py").write_text(
        (pkg / "mod.py").read_text(encoding="utf-8") + "# changed\n", encoding="utf-8"
    )
    meta_diff = analyze_target(tmp_path, "src/pkg/mod.py")
    assert "mod.py" in meta_diff.diff_note

    # Existing test detected with sha8
    (tests / "mod_test.py").write_text("def test_mod(): assert True\n", encoding="utf-8")
    _commit_all(tmp_path)
    meta_existing = analyze_target(tmp_path, "src/pkg/mod.py")
    assert meta_existing.existing_test == "tests/mod_test.py"
    assert len(meta_existing.existing_test_sha) == 8
    assert meta_existing.sample_test is None
    assert meta_existing.verify_cmd == "pytest -q tests/mod_test.py"


def test_kotlin_analysis_source_sets_plural_and_helpers(tmp_path: Path):
    _init_git(tmp_path)
    (tmp_path / "settings.gradle.kts").write_text("", encoding="utf-8")
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared/build.gradle.kts").write_text("", encoding="utf-8")
    shared_src = tmp_path / "shared/src/commonMain/kotlin/com/acme/UserRepositoryImpl.kt"
    shared_test = tmp_path / "shared/src/commonTest/kotlin/com/acme/OtherTests.kt"
    android_main = tmp_path / "shared/src/androidMain/kotlin/com/acme/PlatformClient.kt"
    android_unit = tmp_path / "shared/src/androidUnitTest/kotlin/com/acme/PlatformTests.kt"
    dep_same = tmp_path / "shared/src/commonMain/kotlin/com/acme/UserDto.kt"
    dep_other = tmp_path / "shared/src/commonMain/kotlin/com/other/Logger.kt"
    rule_root = tmp_path / "other/src/test/kotlin/com/acme/TestDispatcherRule.kt"
    for p in (shared_src, shared_test, android_main, android_unit, dep_same, dep_other, rule_root):
        p.parent.mkdir(parents=True, exist_ok=True)

    dep_same.write_text("package com.acme\ndata class UserDto(val id: String)\n", encoding="utf-8")
    dep_other.write_text(
        "package com.other\ninterface Logger { fun log(m: String) }\n", encoding="utf-8"
    )
    shared_src.write_text(
        "package com.acme\n"
        "import com.other.Logger\n"
        "import kotlinx.coroutines.flow.Flow\n"
        "class UserRepositoryImpl(private val dto: UserDto, private val logger: Logger) {\n"
        "    suspend fun get(): Flow<UserDto> = TODO()\n"
        "}\n",
        encoding="utf-8",
    )
    shared_test.write_text("package com.acme\nclass OtherTests\n", encoding="utf-8")
    android_main.write_text("package com.acme\nclass PlatformClient\n", encoding="utf-8")
    android_unit.write_text("package com.acme\nclass PlatformTests\n", encoding="utf-8")
    rule_root.write_text("package com.acme\nclass TestDispatcherRule\n", encoding="utf-8")
    _commit_all(tmp_path)

    meta = analyze_target(tmp_path, "shared/src/commonMain/kotlin/com/acme/UserRepositoryImpl.kt")
    assert meta.role == "Repository"
    assert (
        meta.expected_test_path
        == "shared/src/commonTest/kotlin/com/acme/UserRepositoryImplTests.kt"
    )
    assert meta.verify_cmd == "ai-gradle :shared:allTests"
    assert meta.helpers == ["other/src/test/kotlin/com/acme/TestDispatcherRule.kt"]
    assert "shared/src/commonMain/kotlin/com/acme/UserDto.kt" in meta.dep_files
    assert "shared/src/commonMain/kotlin/com/other/Logger.kt" in meta.dep_files

    meta_android_main = analyze_target(
        tmp_path, "shared/src/androidMain/kotlin/com/acme/PlatformClient.kt"
    )
    assert (
        meta_android_main.expected_test_path
        == "shared/src/androidUnitTest/kotlin/com/acme/PlatformClientTests.kt"
    )

    meta_ui = analyze_target(
        tmp_path,
        "shared/src/commonMain/kotlin/com/acme/UserRepositoryImpl.kt",
        android_test=True,
    )
    assert "connectedDebugAndroidTest" in meta_ui.verify_cmd


def test_snippet_truncation_and_count_lines_oserror(tmp_path: Path):
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("def a(): pass\n", encoding="utf-8")
    f2.write_text("def b(): pass\n", encoding="utf-8")

    assert _count_file_lines(tmp_path / "missing.py") == 0

    def fake_extract(p: Path) -> str:
        if p.name == "a.py":
            return ""
        return "x" * 100

    assert _collect_dep_snippets(tmp_path, ["a.py", "b.py"], fake_extract, "#", max_chars=20) == ""
    out = _collect_dep_snippets(tmp_path, ["a.py", "b.py"], fake_extract, "#", max_chars=200)
    assert out == f"# b.py\n{'x' * 100}"
