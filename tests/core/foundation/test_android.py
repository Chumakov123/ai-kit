from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.core.foundation import android


@pytest.mark.parametrize(
    ("rel_path", "pattern", "expected"),
    [
        ("", "*.py", False),
        ("src/a.py", "", False),
        ("src/a.py", "   ", False),
        ("src/a.py", "*.py", True),
        ("a.py", "*.py", True),
        ("src/a.py", "src/*.py", True),
        ("pkg/src/a.py", "src/*.py", False),
        ("src/sub/a.py", "src/*.py", False),
        ("src/sub/a.py", "src/**/*.py", True),
        ("src/a.py", "src/**/*.py", True),
        ("app/build/out.txt", "**/build/**", True),
        ("build/out.txt", "**/build/**", True),
        ("build", "build/", True),
        ("build/nested/file.kt", "build/", True),
        ("builder/file.kt", "build/", False),
        ("app/a1.py", "a?.py", True),
        ("app/a12.py", "a?.py", False),
        ("app/a/b.py", "a?.py", False),
        ("pkg/foo_bar.py", "foo**bar.py", True),
        ("pkg/foo/sub/bar.py", "foo**bar.py", True),
        ("src/file.py", "./src/file.py", True),
        ("src\\file.py", "src/*.py", True),
        ("app/config.json", "*.json", True),
        ("app/configXjson", "*.json", False),
        ("tests/test_a.py", "tests/test_[a-l].py", True),
        ("tests/test_m.py", "tests/test_[a-l].py", False),
        ("src/b.py", "src/[abc].py", True),
        ("src/d.py", "src/[abc].py", False),
        ("tests/test_m.py", "tests/test_[!a-l].py", True),
        ("tests/test_a.py", "tests/test_[!a-l].py", False),
        ("tests/test_m.py", "tests/test_[^a-l].py", True),
        ("tests/test_a.py", "tests/test_[^a-l].py", False),
        ("a].py", "a[][].py", True),
        ("a[.py", "a[][].py", True),
        ("ab.py", "a[][].py", False),
        ("aa.py", "a[a-].py", True),
        ("a-.py", "a[a-].py", True),
        ("ab.py", "a[a-].py", False),
        ("a-.py", "a[-a].py", True),
        ("aa.py", "a[-a].py", True),
        ("ab.py", "a[-a].py", False),
        ("a/b", "a[%-0]b", False),
        ("a[%-0]b", "a[%-0]b", True),
        ("a/b", "a[!a]b", False),
        ("a/b", "a[^a]b", False),
        ("a/b", "a[a/b]b", False),
        ("a[a/b]b", "a[a/b]b", True),
        ("a[b.py", "a[b.py", True),
        ("ab.py", "a[b.py", False),
        ("a[z-a].py", "a[z-a].py", True),
        ("am.py", "a[z-a].py", False),
        ("a[].py", "a[].py", True),
        ("a[!].py", "a[!].py", True),
        ("a&.py", "a[&&].py", True),
        ("a-.py", "a[--].py", True),
        ("a~.py", "a[~~].py", True),
        ("a[.py", "a[[b].py", True),
    ],
)
def test_match_repo_glob(rel_path: str, pattern: str, expected: bool) -> None:
    assert android.match_repo_glob(rel_path, pattern) is expected


def test_glob_to_regex_empty_pattern() -> None:
    assert android._glob_to_regex("./").match("") is not None
    assert android._glob_to_regex("./").match("a") is None


@pytest.mark.parametrize(
    ("rel_path", "ignore_pattern", "expected"),
    [
        ("", "", True),
        ("./", "", True),
        ("/", "", True),
        (".git", "", True),
        (".git/config", "", True),
        (".env", "", True),
        ("sub/.env.local", "", True),
        ("app/release.keystore", "", True),
        ("certs/key.pem", "", True),
        ("local.properties", "", True),
        ("app/google-services.json", "", True),
        ("logs/debug.log", "*.log, , tmp/", True),
        ("tmp/cache.bin", "*.log, , tmp/", True),
        ("src/main.py", "*.log, , tmp/", False),
    ],
)
def test_is_ignored_repo_path(rel_path: str, ignore_pattern: str, expected: bool) -> None:
    assert android.is_ignored_repo_path(rel_path, ignore_pattern) is expected


def test_get_repomix_ignores_by_stack_and_deduplicates() -> None:
    py_ignores = android.get_repomix_ignores("python", ["**/custom/**", "**/uv.lock"])
    assert "**/__pycache__/**" in py_ignores.split(",")
    assert py_ignores.split(",").count("**/uv.lock") == 1
    assert "**/custom/**" in py_ignores.split(",")

    android_ignores = android.get_repomix_ignores("android")
    assert "**/build/**" in android_ignores.split(",")
    assert "**/local.properties" in android_ignores.split(",")

    generic_ignores = android.get_repomix_ignores("unknown")
    assert generic_ignores == ",".join(android.GENERIC_REPOMIX_IGNORES)


def test_infer_app_packages(tmp_path: Path) -> None:
    assert android.infer_app_packages(tmp_path, ["com.extra", "com.extra"]) == ["com.extra"]

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "build.gradle.kts").write_text(
        'android {\n'
        '    namespace = "com.example.app"\n'
        '    applicationId = "org.demo.client"\n'
        '    namespace = "single"\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "build.gradle").write_text(
        "android {\n"
        "    applicationId 'io.test.one'\n"
        "    namespace = 'com.example.other'\n"
        "}\n",
        encoding="utf-8",
    )

    assert android.infer_app_packages(tmp_path, ["com.extra"]) == [
        "com.extra",
        "com.example",
        "org.demo",
        "io.test",
    ]
