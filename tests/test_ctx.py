from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.ctx import _extract_logs_count, _infer_lazy_paths, builtin_prompt, main


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def test_extract_logs_count_does_not_swallow_paths():
    cleaned, inc, cnt = _extract_logs_count(["code", "--logs", "src/"])
    assert inc is True
    assert cnt == 15
    assert cleaned == ["code", "--logs"[:0] + "src/"] or cleaned == ["code", "src/"]

    cleaned2, inc2, cnt2 = _extract_logs_count(["code", "--logs", "25", "src/"])
    assert inc2 is True
    assert cnt2 == 25
    assert cleaned2 == ["code", "src/"]


def test_builtin_prompts_adapt_to_stack():
    py_prompt = builtin_prompt("code", "python")
    and_prompt = builtin_prompt("code", "android")
    assert "Python" in py_prompt
    assert "Jetpack Compose" in and_prompt


def test_init_prompts_does_not_overwrite_existing(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    pdir = fake_home / ".ai" / "prompts"
    pdir.mkdir(parents=True)
    (pdir / "map.md").write_text("custom map", encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.chdir(tmp_path)
    assert main(["--init-prompts"]) == 0
    assert (pdir / "map.md").read_text(encoding="utf-8") == "custom map"
    assert (pdir / "plan.md").is_file()
    assert (pdir / "code.md").is_file()


def test_ctx_main_mode_after_flags_sha_task_and_secrets(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / ".ai").mkdir()
    (tmp_path / ".ai" / "current-task.md").write_text("Implement ctx", encoding="utf-8")
    src = tmp_path / "app.py"
    src.write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda name: "/usr/bin/repomix" if name == "repomix" else None)

    real_run = subprocess.run
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            captured_cmds.append(cmd)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="# Files\n## File: app.py\n" + src.read_text(encoding="utf-8"),
                stderr="",
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_run)

    # Mode placed after flag (--stdout code app.py)
    rc = main(["--stdout", "code", "app.py", "-t", "Add feature"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Senior Python-разработчик" in out
    assert "### Контрольные SHA" in out
    assert "Implement ctx" in out
    assert "### Запрос\nAdd feature" in out
    assert any("**/__pycache__/**" in arg for arg in captured_cmds[0])

    # Map mode enables --compress and skips current-task.md
    captured_cmds.clear()
    rc_map = main(["map", "--stdout", "app.py"])
    assert rc_map == 0
    out_map = capsys.readouterr().out
    assert "--compress" in captured_cmds[0]
    assert "Implement ctx" not in out_map

    # Secret inside packed code aborts with exit 2 unless --allow-secrets
    src.write_text('KEY = "AKIA1234567890ABCDEF"\n', encoding="utf-8")
    assert main(["--stdout", "code", "app.py"]) == 2
    assert main(["--stdout", "--allow-secrets", "code", "app.py"]) == 0


def test_ctx_external_dir_and_audit_sha(tmp_path: Path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git(repo)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    inside = repo / "inside.py"
    inside.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    ext = tmp_path / "outside"
    ext.mkdir()
    ext_file = ext / "ext_file.py"
    ext_file.write_text("y = 2\n", encoding="utf-8")

    monkeypatch.chdir(repo)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda name: "/usr/bin/repomix" if name == "repomix" else None)

    real_run = subprocess.run
    repomix_inputs: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            repomix_inputs.append(str(kwargs.get("input", "")))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="# Files\n## File: sample.py\npass\n",
                stderr="",
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_run)

    assert main(["--stdout", "code", str(ext)]) == 0
    assert len(repomix_inputs) == 1
    assert str(ext_file.resolve()) in repomix_inputs[0]
    assert "inside.py" not in repomix_inputs[0]
    capsys.readouterr()

    assert main(["--stdout", "audit", "inside.py"]) == 0
    audit_out = capsys.readouterr().out
    assert "### Контрольные SHA" in audit_out


def test_infer_lazy_paths_untracked_paired_tests_and_no_crowding_out(tmp_path: Path):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "mod_a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_mod_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_new_mod.py").write_text("def test_n(): pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    # Dirty tracked + untracked + ignored secret file
    (tmp_path / "mod_a.py").write_text("a = 2\n", encoding="utf-8")
    (tmp_path / "new_mod.py").write_text("n = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")

    files, src = _infer_lazy_paths(tmp_path, "")
    assert "git diff" in src
    assert "untracked" in src
    assert files == ["mod_a.py", "new_mod.py", "tests/test_mod_a.py", "tests/test_new_mod.py"]

    # Primary candidates must not be crowded out by paired tests (limit=12)
    for i in range(10):
        (tmp_path / f"bulk_{i}.py").write_text(f"v = {i}\n", encoding="utf-8")
        (tmp_path / "tests" / f"test_bulk_{i}.py").write_text("def test_b(): pass\n", encoding="utf-8")

    files_bulk, _ = _infer_lazy_paths(tmp_path, "")
    assert len(files_bulk) == 12
    for i in range(10):
        assert f"bulk_{i}.py" in files_bulk
    assert len(set(files_bulk)) == len(files_bulk)


def test_infer_lazy_paths_android_and_empty_repo(tmp_path: Path):
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    _init_git(empty_repo)
    (empty_repo / "solo.py").write_text("x = 1\n", encoding="utf-8")
    files_empty, src_empty = _infer_lazy_paths(empty_repo, "")
    assert files_empty == ["solo.py"]
    assert src_empty == "untracked"

    and_repo = tmp_path / "android"
    and_repo.mkdir()
    _init_git(and_repo)
    (and_repo / "app" / "src" / "main" / "kotlin").mkdir(parents=True)
    (and_repo / "app" / "src" / "test" / "kotlin").mkdir(parents=True)
    (and_repo / "app" / "build.gradle.kts").write_text("plugins {}\n", encoding="utf-8")
    (and_repo / "app" / "src" / "main" / "kotlin" / "LoginVm.kt").write_text("class LoginVm\n", encoding="utf-8")
    (and_repo / "app" / "src" / "test" / "kotlin" / "LoginVmTestCases.kt").write_text(
        "class LoginVmTestCases\n", encoding="utf-8"
    )
    files_and, _ = _infer_lazy_paths(and_repo, "")
    assert "app/src/main/kotlin/LoginVm.kt" in files_and
    assert "app/src/test/kotlin/LoginVmTestCases.kt" in files_and


def test_ctx_last_commit_strict_with_paired_tests(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "old.py").write_text("old = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "first"], check=True, cwd=tmp_path, capture_output=True)

    (tmp_path / "app.py").write_text("app = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "second"], check=True, cwd=tmp_path, capture_output=True)

    # Dirty and untracked files must NOT be picked by --last
    (tmp_path / "old.py").write_text("old = 2\n", encoding="utf-8")
    (tmp_path / "extra.py").write_text("extra = 1\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda name: "/usr/bin/repomix" if name == "repomix" else None)

    real_run = subprocess.run
    repomix_inputs: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            repomix_inputs.append(str(kwargs.get("input", "")))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="# Files\n## File: app.py\napp = 1\n",
                stderr="",
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_run)

    assert main(["--stdout", "code", "--last"]) == 0
    out = capsys.readouterr().out
    assert "### Контрольные SHA" in out
    picked = repomix_inputs[0].splitlines()
    assert picked == ["app.py", "tests/test_app.py"]
    assert main(["--stdout", "code", "--last", "app.py"]) == 2

    empty_repo = tmp_path / "no_commits"
    empty_repo.mkdir()
    _init_git(empty_repo)
    monkeypatch.chdir(empty_repo)
    assert main(["--stdout", "code", "--last"]) == 1


def test_ctx_last_commit_handles_merge_commit(tmp_path: Path, monkeypatch):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / "base.py").write_text("base = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    subprocess.run(["git", "checkout", "-b", "feat"], check=True, cwd=tmp_path, capture_output=True)
    (tmp_path / "merged.py").write_text("m = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "merged.py"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "feat"], check=True, cwd=tmp_path, capture_output=True)

    subprocess.run(["git", "checkout", "-"], check=True, cwd=tmp_path, capture_output=True)
    (tmp_path / "base.py").write_text("base = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.py"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "main change"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "merge", "--no-ff", "feat", "-m", "merge feat"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda name: "/usr/bin/repomix" if name == "repomix" else None)

    real_run = subprocess.run
    repomix_inputs: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            repomix_inputs.append(str(kwargs.get("input", "")))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="# Files\n## File: merged.py\nm = 1\n",
                stderr="",
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_run)

    assert main(["--stdout", "code", "--last"]) == 0
    assert repomix_inputs[0].splitlines() == ["merged.py"]
