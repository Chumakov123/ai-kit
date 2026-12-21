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
    monkeypatch.setattr("ai_kit.core.secrets.shutil.which", lambda _name: None)
    assert main(["--stdout", "service"]) == 0
    out = capsys.readouterr().out
    assert "Senior Python-разработчик" in out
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
    monkeypatch.setattr("ai_kit.core.secrets.shutil.which", lambda _name: None)

    assert main(["--stdout", "mod.py"]) == 2
    assert main(["--stdout", "--allow-secrets", "mod.py"]) == 0
