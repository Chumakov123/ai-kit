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
from ai_kit.core.config import read_current_task
from ai_kit.core.contracts import (
    FILE_OPS_INSTRUCTIONS,
    is_outgoing_prompt,
    is_patch_payload,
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
    assert "[truncated" in truncated


def test_diff_untracked_excludes_testmondata(tmp_path: Path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (repo / "feature.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (repo / ".testmondata").write_bytes(b"SQLite format 3\x00testmon")
    (repo / ".testmondata-wal").write_bytes(b"wal-data")

    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert main(["--stdout", "-N"]) == 0
    out = capsys.readouterr().out
    assert "feature.py" in out
    assert ".testmondata" not in out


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


def test_diff_includes_completed_task_while_default_read_skips_it(
    tmp_path: Path, monkeypatch, capsys
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (repo / "feature.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (repo / ".ai").mkdir()
    (repo / ".ai" / "current-task.md").write_text(
        "# Task: Completed feature\n\n## Steps\n- [x] Шаг 1: Implement feature\n",
        encoding="utf-8",
    )

    assert read_current_task(repo) == ""
    assert read_current_task(repo, errors="replace") == ""
    assert read_current_task(repo, max_lines=40) == ""

    block = build_intent_block(
        repo,
        branch="main",
        explicit_intent="",
        base_ref="HEAD",
    )
    assert "Completed feature" in block
    assert "Шаг 1: Implement feature" in block

    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert main(["--stdout", "-N"]) == 0
    out = capsys.readouterr().out
    assert "Current task (.ai/current-task.md)" in out
    assert "Completed feature" in out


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
    assert "`src/alpha.py` -> `tests/test_alpha.py` (not touched in diff)" in block
    assert "`src/beta.py`: missing `test_beta.py`" in block
    assert "**Tests list (`tests/`):**" in block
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
    assert "Tests list (`tests/`)" not in block_no_tests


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
    assert "`app/src/main/kotlin/LoginVm.kt` -> `app/src/test/kotlin/LoginVmTestCases.kt` (not touched in diff)" in block


def test_diff_untracked_empty_repo_crlf_binary_symlink_and_secrets(
    tmp_path: Path, monkeypatch, capsys
):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret outside\n", encoding="utf-8")

    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (repo / "new_mod.py").write_bytes(b"def hello():\r\n    return 'hi'")
    (repo / "empty.txt").write_bytes(b"")
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (repo / "bad_utf8.txt").write_bytes(b"\xff\xfe\x00")
    try:
        (repo / "escape.py").symlink_to(outside)
    except (OSError, NotImplementedError):
        pass

    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert main(["--stdout", "-N"]) == 0
    out = capsys.readouterr().out
    assert "diff --git a/new_mod.py b/new_mod.py" in out
    assert "new file mode 100644" in out
    assert "--- /dev/null" in out
    assert "+++ b/new_mod.py" in out
    assert "+def hello():\n+    return 'hi'\n\\ No newline at end of file" in out
    assert "diff --git a/empty.txt b/empty.txt" in out
    assert "new_mod.py | 2 ++" in out
    assert "`new_mod.py` `[sha:" in out
    assert "blob.bin" not in out
    assert "bad_utf8.txt" not in out
    assert "escape.py" not in out
    assert "Untracked files (not in diff)" not in out

    # Index must NOT be mutated by git add -N
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        cwd=repo,
        capture_output=True,
        text=True,
    ).stdout
    assert "?? new_mod.py" in status

    # Secret scanner must inspect untracked files
    (repo / "creds.py").write_text('TOKEN = "AKIA1234567890ABCDEF"\n', encoding="utf-8")
    assert main(["--stdout"], include_untracked=True) == 2
    assert main(["--stdout", "--allow-secrets"], include_untracked=True) == 0


def test_diff_force_clipboard_writes_clipboard(tmp_path: Path, monkeypatch):
    from ai_kit.commands import diff as diff_mod

    subprocess.run(["git", "init"], check=True, cwd=tmp_path, capture_output=True)
    (tmp_path / "hello.py").write_text("print(1)\n", encoding="utf-8")
    copied: list[str] = []
    monkeypatch.setattr(diff_mod, "write_clipboard", lambda text: copied.append(text) or True)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert diff_mod.main([], include_untracked=True, force_clipboard=True, repo_root=tmp_path) == 0
    assert len(copied) == 1
    assert "diff --git a/hello.py b/hello.py" in copied[0]


def test_diff_untracked_skips_oversized_and_ignores_rev_range(
    tmp_path: Path, monkeypatch, capsys
):
    from ai_kit.commands import diff as diff_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)
    (repo / "base.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.py"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)
    (repo / "base.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.py"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "second"], check=True, cwd=repo, capture_output=True)

    (repo / "huge.txt").write_bytes(b"a" * (diff_mod.MAX_UNTRACKED_FILE_BYTES + 1))
    (repo / "small.txt").write_text("ok\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert main(["--stdout", "-N"]) == 0
    out = capsys.readouterr().out
    assert "diff --git a/small.txt b/small.txt" in out
    assert "diff --git a/huge.txt b/huge.txt" not in out

    assert main(["--stdout", "-N", "HEAD~1..HEAD"]) == 0
    captured = capsys.readouterr()
    assert "diff --git a/base.py b/base.py" in captured.out
    assert "diff --git a/small.txt b/small.txt" not in captured.out
    assert "diff --git a/huge.txt b/huge.txt" not in captured.out
    assert "проигнорирован" in captured.err


def test_diff_modes_flags_and_prompt_variants(tmp_path: Path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    mod = repo / "mod.py"
    mod.write_text("def foo():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    mod.write_text("def foo():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "mod.py"], check=True, cwd=repo, capture_output=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert main(["--stdout", "--commit"]) == 0
    out_commit = capsys.readouterr().out
    assert "Conventional Commits" in out_commit
    assert "Write a concise commit message" in out_commit

    assert main(["--stdout", "--staged", "--agent", "--whole-fn", "--slim", "--no-prompt"]) == 0
    out_agent = capsys.readouterr().out
    assert "### Diff metadata" in out_agent
    assert "Reminder:" not in out_agent

    assert (
        main(
            [
                "--stdout",
                "--staged",
                "--compact",
                "--unified",
                "-i",
                "Check return value",
                "./mod.py",
            ]
        )
        == 0
    )
    out_review = capsys.readouterr().out
    assert "Check return value" in out_review
    assert "Account for the `Intent` section" in out_review
    assert "Reminder: confidence gate 80%+" in out_review
    assert out_review.index("### Intent") < out_review.index("### Diff metadata")
    assert out_review.index("### Diff metadata") < out_review.index("### Enrichment (Python Context)")
    assert out_review.index("### Enrichment (Python Context)") < out_review.index("### Diff\n")
    assert out_review.rindex("Reminder:") < out_review.index("### Diff\n")

    from ai_kit.commands.diff import _build_prompt

    assert "ai-gradle" in _build_prompt("agent", "android", False)
    assert "modified symbols" in _build_prompt("agent", "generic", False)
    assert "pytest / ruff" in _build_prompt("agent", "python", False)
    review_prompt = _build_prompt("review", "python", False)
    assert FILE_OPS_INSTRUCTIONS in review_prompt
    assert is_outgoing_prompt(review_prompt)
    assert not is_patch_payload(review_prompt)
    assert "senior Android developer" in _build_prompt("review", "android", True)
    assert "senior software engineer" in _build_prompt("review", "generic", False)
    assert "Write a concise commit message" in _build_prompt("commit", "python", False)


def test_diff_errors_empty_repo_and_clipboard_fallback(tmp_path: Path, monkeypatch, capsys):
    from ai_kit.commands import diff as diff_mod

    monkeypatch.setattr(diff_mod, "find_repo_root", lambda **_k: None)
    assert main(["--stdout"]) == 1
    assert "не является git-репозиторием" in capsys.readouterr().err

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    assert main(["--stdout"], repo_root=repo) == 1
    err_empty = capsys.readouterr().err
    assert "Нет отслеживаемых изменений" in err_empty
    assert "new.txt" in err_empty

    monkeypatch.setattr(diff_mod, "run_cmd", lambda *_a, **_k: None)
    assert main(["--stdout"], repo_root=repo) == 1
    assert "Ошибка запуска git diff" in capsys.readouterr().err

    monkeypatch.setattr(
        diff_mod,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["git"], returncode=128, stdout="", stderr="bad rev"),
    )
    assert main(["--stdout"], repo_root=repo) == 128
    assert "bad rev" in capsys.readouterr().err

    monkeypatch.setattr(
        diff_mod,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["git"], returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(diff_mod, "write_clipboard", lambda _text: False)
    assert main([], include_untracked=True, force_clipboard=True, repo_root=repo) == 0
    captured = capsys.readouterr()
    assert "Инструмент буфера обмена не найден" in captured.err
    assert "diff --git a/new.txt b/new.txt" in captured.out
