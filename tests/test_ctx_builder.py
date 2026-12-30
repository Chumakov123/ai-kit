from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ai_kit.core.ctx_builder import (
    add_candidate,
    build_android_meta,
    build_project_meta,
    build_python_meta,
    collect_files_for_sha,
    collect_last_commit_paths,
    collect_paired_tests,
    find_paired_tests,
    infer_lazy_paths,
)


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
