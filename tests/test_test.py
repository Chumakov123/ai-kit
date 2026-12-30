from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.test import analyze_target, main, resolve_target


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def test_python_target_resolution_ast_deps_and_stdout(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n[project.optional-dependencies]\ndev=["pytest>=8.0", "ruff"]\n',
        encoding="utf-8",
    )
    core_cfg = tmp_path / "src/my_pkg/cfg.py"
    svc = tmp_path / "src/my_pkg/service.py"
    existing_sample = tmp_path / "tests/test_other.py"
    conftest = tmp_path / "tests/conftest.py"
    core_cfg.parent.mkdir(parents=True)
    existing_sample.parent.mkdir(parents=True)

    core_cfg.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Settings:\n"
        "    limit: int = 10\n\n"
        "def load_settings(path: str) -> Settings:\n"
        "    return Settings()\n",
        encoding="utf-8",
    )
    svc.write_text(
        "from my_pkg.cfg import Settings, load_settings\n\n"
        "def compute(raw: str) -> int:\n"
        "    s: Settings = load_settings(raw)\n"
        "    return s.limit * 2\n",
        encoding="utf-8",
    )
    existing_sample.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    conftest.write_text("import pytest\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    rel, rc = resolve_target("test_service", tmp_path, "python")
    assert rc == 0
    assert rel == "src/my_pkg/service.py"

    meta = analyze_target(tmp_path, "src/my_pkg/service.py")
    assert meta.lang == "python"
    assert meta.expected_test_path == "tests/test_service.py"
    assert meta.sample_test == "tests/test_other.py"
    assert meta.helpers == ["tests/conftest.py"]
    assert "pytest" in meta.stack
    assert meta.dep_files == ["src/my_pkg/cfg.py"]
    assert "def load_settings(path: str) -> Settings: ..." in meta.dep_snippets
    assert meta.verify_cmd == "pytest -q tests/test_service.py"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    assert main(["--stdout", "service"]) == 0
    out = capsys.readouterr().out
    assert "senior Python developer" in out
    assert "tests/test_service.py" in out
    assert "def load_settings(path: str) -> Settings: ..." in out


def test_kotlin_analysis_resolves_test_name_stack_and_deps(tmp_path: Path):
    _init_git(tmp_path)
    (tmp_path / "gradlew").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app/build.gradle.kts").write_text(
        'dependencies { testImplementation("io.mockk:mockk:1.13") }\n', encoding="utf-8"
    )

    repo_f = tmp_path / "app/src/main/kotlin/com/acme/AuthRepo.kt"
    vm_f = tmp_path / "app/src/main/kotlin/com/acme/LoginViewModel.kt"
    rule_f = tmp_path / "app/src/test/kotlin/com/acme/MainDispatcherRule.kt"
    sample_f = tmp_path / "app/src/test/kotlin/com/acme/HomeViewModelTest.kt"
    for p in (repo_f, vm_f, rule_f, sample_f):
        p.parent.mkdir(parents=True, exist_ok=True)

    repo_f.write_text(
        "package com.acme\n"
        "interface AuthRepo {\n"
        "    suspend fun signIn(user: String): Boolean\n"
        "}\n",
        encoding="utf-8",
    )
    vm_f.write_text(
        "package com.acme\n"
        "import kotlinx.coroutines.flow.StateFlow\n"
        "class LoginViewModel(private val repo: AuthRepo) {\n"
        "    suspend fun login() = repo.signIn(\"a\")\n"
        "}\n",
        encoding="utf-8",
    )
    rule_f.write_text("package com.acme\nclass MainDispatcherRule\n", encoding="utf-8")
    sample_f.write_text("package com.acme\nclass HomeViewModelTest {\n" + ("// line\n" * 40) + "}\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    rel, rc = resolve_target("LoginViewModelTest", tmp_path, "android")
    assert rc == 0
    assert rel == "app/src/main/kotlin/com/acme/LoginViewModel.kt"

    meta = analyze_target(tmp_path, rel)
    assert meta.lang == "kotlin"
    assert meta.expected_test_path == "app/src/test/kotlin/com/acme/LoginViewModelTest.kt"
    assert meta.sample_test == "app/src/test/kotlin/com/acme/HomeViewModelTest.kt"
    assert "MockK" in meta.stack
    assert meta.helpers == ["app/src/test/kotlin/com/acme/MainDispatcherRule.kt"]
    assert meta.dep_files == ["app/src/main/kotlin/com/acme/AuthRepo.kt"]
    assert "suspend fun signIn(user: String): Boolean" in meta.dep_snippets
    assert meta.verify_cmd == 'ai-gradle :app:testDebugUnitTest --tests "com.acme.LoginViewModelTest"'


def test_test_main_blocks_secrets(tmp_path: Path, monkeypatch):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    mod = tmp_path / "mod.py"
    mod.write_text('API = "AKIA1234567890ABCDEF"\n', encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)

    assert main(["--stdout", "mod.py"]) == 2
    assert main(["--stdout", "--allow-secrets", "mod.py"]) == 0


def test_cli_validation_and_non_git_dir(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["--max-deps", "-1", "mod.py"]) == 2
    assert main(["--max-tokens", "0", "mod.py"]) == 2
    assert main(["mod.py"]) == 1
    assert "git-репозитория" in capsys.readouterr().err


def test_dry_list_existing_and_new_and_kotlin_prompt(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "src/pkg/cfg.py").parent.mkdir(parents=True)
    (tmp_path / "src/pkg/cfg.py").write_text("LIMIT = 1\n", encoding="utf-8")
    (tmp_path / "src/pkg/svc.py").write_text("from pkg.cfg import LIMIT\n", encoding="utf-8")
    (tmp_path / "tests/conftest.py").parent.mkdir(parents=True)
    (tmp_path / "tests/conftest.py").write_text("import pytest\n", encoding="utf-8")
    (tmp_path / "tests/test_other.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "app/src/main/kotlin/com/acme/LoginViewModel.kt").parent.mkdir(parents=True)
    (tmp_path / "app/src/main/kotlin/com/acme/LoginViewModel.kt").write_text(
        "package com.acme\nclass LoginViewModel\n", encoding="utf-8"
    )
    (tmp_path / "app/src/test/kotlin/com/acme/LoginViewModelTest.kt").parent.mkdir(parents=True)
    (tmp_path / "app/src/test/kotlin/com/acme/LoginViewModelTest.kt").write_text(
        "package com.acme\nclass LoginViewModelTest\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)

    assert main(["--dry-list", "src/pkg/svc.py"]) == 0
    out_new = capsys.readouterr().out
    assert "Тест (создать):  tests/test_svc.py" in out_new
    assert "Хелперы/Rules:" in out_new
    assert "src/pkg/cfg.py" in out_new

    assert main(["--dry-list", "app/src/main/kotlin/com/acme/LoginViewModel.kt"]) == 0
    out_kt = capsys.readouterr().out
    assert "(роль: ViewModel)" in out_kt
    assert "Тест (обновить): app/src/test/kotlin/com/acme/LoginViewModelTest.kt" in out_kt

    assert main(["--stdout", "app/src/main/kotlin/com/acme/LoginViewModel.kt"]) == 0
    kt_prompt = capsys.readouterr().out
    assert "senior Android developer" in kt_prompt
    assert "Existing test is already attached" in kt_prompt


def test_task_focus_diff_no_prompt_and_clipboard_hint(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "mod.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests/test_other.py").parent.mkdir(parents=True)
    (tmp_path / "tests/test_other.py").write_text("def test_o(): pass\n", encoding="utf-8")
    (tmp_path / ".ai/current-task.md").parent.mkdir(parents=True)
    (tmp_path / ".ai/current-task.md").write_text("Active task note\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)
    (tmp_path / "mod.py").write_text("def f() -> int:\n    return 2\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)

    assert main(["--stdout", "-f", "edge cases", "mod.py"]) == 0
    out = capsys.readouterr().out
    assert "Active task note" in out
    assert "edge cases" in out
    assert "Local changes:" in out

    assert main(["--stdout", "--no-prompt", "--no-task", "mod.py"]) == 0
    out_plain = capsys.readouterr().out
    assert "senior Python developer" not in out_plain
    assert "Active task note" not in out_plain

    monkeypatch.setattr("ai_kit.commands.test.emit_output", lambda *a, **kw: 0)
    assert main(["mod.py"]) == 0
    hints = capsys.readouterr().out
    assert "Эталон стиля: tests/test_other.py" in hints
    assert "Проверка после Copy: pytest -q tests/test_mod.py" in hints

    monkeypatch.setattr("ai_kit.commands.test.pack_files_markdown", lambda *a, **kw: "")
    assert main(["--stdout", "mod.py"]) == 1


def test_pick_changed_target_and_missing_target(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("b = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    # No changed files, non-tty -> exit 1
    assert main(["--stdout"]) == 1
    assert main(["--stdout", "nonexistent"]) == 1

    # Single changed file -> auto-select
    (tmp_path / "a.py").write_text("a = 2\n", encoding="utf-8")
    assert main(["--stdout"]) == 0
    assert "Автовыбор изменённого файла: a.py" in capsys.readouterr().err

    # Multiple changed files: non-tty picks first, fzf picks second, tty cancel returns 0
    (tmp_path / "b.py").write_text("b = 2\n", encoding="utf-8")
    monkeypatch.setattr("ai_kit.commands.test.pick_with_fzf", lambda items, **kw: [])
    assert main(["--stdout"]) == 0
    assert "беру первый: a.py" in capsys.readouterr().err

    monkeypatch.setattr("ai_kit.commands.test.pick_with_fzf", lambda items, **kw: ["b.py"])
    assert main(["--stdout", "--dry-list"]) == 0
    assert "b.py" in capsys.readouterr().out

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("ai_kit.commands.test.pick_with_fzf", lambda items, **kw: [])
    assert main(["--stdout"]) == 0
    assert "Выбор отменён" in capsys.readouterr().err
