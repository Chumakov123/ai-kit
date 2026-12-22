from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.ctx import _extract_logs_count, builtin_prompt, main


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
