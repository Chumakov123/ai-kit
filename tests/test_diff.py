from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.diff import (
    build_enrichment_block,
    build_intent_block,
    extract_composable_param_types,
    main,
    safe_truncate_md,
)
from ai_kit.core.stack import detect_stack


def test_detect_stack_android_and_python(tmp_path: Path):
    py_dir = tmp_path / "py"
    py_dir.mkdir()
    (py_dir / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    assert detect_stack(py_dir) == "python"

    and_dir = tmp_path / "and"
    and_dir.mkdir()
    (and_dir / "gradlew").write_text("#!/bin/sh\n", encoding="utf-8")
    assert detect_stack(and_dir) == "android"


def test_extract_composable_param_types_handles_nested_lambdas():
    diff = """\
+@Composable
+fun UserCard(
+    state: UserUiState,
+    onClick: (UserAction) -> Unit,
+    modifier: Modifier = Modifier,
+) {
"""
    assert extract_composable_param_types(diff) == ["UserUiState", "UserAction"]


def test_safe_truncate_md_closes_open_fence():
    text = "```kotlin\n" + ("val x = 1\n" * 40) + "```"
    truncated = safe_truncate_md(text, 120)
    assert truncated.count("```") % 2 == 0
    assert "[обрезано" in truncated


def test_build_intent_block_reads_ticket_and_task(tmp_path: Path):
    (tmp_path / ".ai").mkdir()
    (tmp_path / ".ai" / "current-task.md").write_text("Fix login crash", encoding="utf-8")
    block = build_intent_block(
        tmp_path,
        branch="feat/PAY-123-fix",
        explicit_intent="Prevent NPE",
        base_ref="HEAD",
    )
    assert "PAY-123" in block
    assert "Prevent NPE" in block
    assert "Fix login crash" in block


def test_diff_main_blocks_secrets_in_git_repo(tmp_path: Path, monkeypatch):
    subprocess.run(["git", "init"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=tmp_path, capture_output=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    app = tmp_path / "app.py"
    app.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    app.write_text('TOKEN = "AKIA1234567890ABCDEF"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert main(["--stdout"]) == 2
    assert main(["--stdout", "--allow-secrets"]) == 0


def test_build_enrichment_block_python_paired_tests_and_tests_list(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "beta.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "test_alpha.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_helpers.py").write_text("def test_h(): pass\n", encoding="utf-8")

    block = build_enrichment_block(
        tmp_path,
        "+def fn():\n+    return 1\n",
        ["src/alpha.py", "src/beta.py"],
        stack="python",
        slim=False,
        no_callers=True,
        mode="review",
        lint_cli_out="",
    )
    assert "`src/alpha.py` -> `tests/test_alpha.py` (НЕ затронут в diff)" in block
    assert "`src/beta.py`: нет `test_beta.py`" in block
    assert "**Список `tests/`:**" in block
    assert "`tests/test_alpha.py`" in block
    assert "`tests/test_helpers.py`" in block
    assert "__init__.py" not in block

    no_tests_dir = tmp_path / "no_tests"
    no_tests_dir.mkdir()
    block_no_tests = build_enrichment_block(
        no_tests_dir,
        "+x = 1\n",
        ["alpha.py"],
        stack="python",
        slim=False,
        no_callers=True,
        mode="review",
        lint_cli_out="",
    )
    assert "Список `tests/`" not in block_no_tests


def test_build_enrichment_block_android_paired_tests_pattern(tmp_path: Path):
    (tmp_path / "app" / "src" / "main" / "kotlin").mkdir(parents=True)
    (tmp_path / "app" / "src" / "test" / "kotlin").mkdir(parents=True)
    (tmp_path / "app" / "build.gradle.kts").write_text("android { compileSdk = 35 }\n", encoding="utf-8")
    (tmp_path / "app" / "src" / "main" / "kotlin" / "LoginVm.kt").write_text("class LoginVm\n", encoding="utf-8")
    (tmp_path / "app" / "src" / "test" / "kotlin" / "LoginVmTestCases.kt").write_text(
        "class LoginVmTestCases\n", encoding="utf-8"
    )

    block = build_enrichment_block(
        tmp_path,
        "+fun submit() {}\n",
        ["app/src/main/kotlin/LoginVm.kt"],
        stack="android",
        slim=False,
        no_callers=True,
        mode="review",
        lint_cli_out="",
    )
    assert "`app/src/main/kotlin/LoginVm.kt` -> `app/src/test/kotlin/LoginVmTestCases.kt` (НЕ затронут в diff)" in block
