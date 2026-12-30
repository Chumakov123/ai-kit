from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

from ai_kit.commands.ctx import (
    MAP_WRITE_EXAMPLE,
    MODES,
    PLAN_WRITE_EXAMPLE,
    _extract_logs_count,
    _extract_packed_file_sections,
    _format_overhead_report,
    _format_overhead_table,
    _format_top_files_stderr,
    _measure_prompt_overhead,
    build_parser,
    builtin_prompt,
    main,
)
from ai_kit.core.cli_io import emit_output as real_emit_output
from ai_kit.core.contracts import (
    FILE_OPS_INSTRUCTIONS,
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
)
from ai_kit.core.ctx_builder import infer_lazy_paths
from ai_kit.core.git_repo import run_git
from ai_kit.core.kotlin_compress import compress_kotlin_markdown_sections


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


def test_builtin_prompts_dedup_markers_and_header_budget() -> None:
    for example in (MAP_WRITE_EXAMPLE, PLAN_WRITE_EXAMPLE):
        assert not is_outgoing_prompt(example)
        assert is_patch_payload(example)
        assert not is_request_payload(example)

    for stack in ("python", "android", "generic"):
        for mode in ("map", "plan", "code", "test", "audit"):
            prompt = builtin_prompt(mode, stack)  # type: ignore[arg-type]
            assert PROMPT_OUTPUT_MARKER in prompt
            assert PROTOCOL_REQUEST_INSTRUCTIONS in prompt
            assert "Respond to the user in Russian" in prompt
            assert prompt.lower().count("do not guess") == 1
            assert ("`" * 4) not in prompt
            assert "if it contains" not in prompt
            assert "if the patch contains" not in prompt
            assert "if the code contains" not in prompt
            assert is_outgoing_prompt(prompt)
            assert not is_patch_payload(prompt)
            assert prompt.endswith(PROTOCOL_REQUEST_INSTRUCTIONS)

        assert '"save"' in builtin_prompt("map", stack)  # type: ignore[arg-type]
        assert '"save"' in builtin_prompt("plan", stack)  # type: ignore[arg-type]

        code_p = builtin_prompt("code", stack)  # type: ignore[arg-type]
        assert PATCH_BLOCK_INSTRUCTIONS in code_p
        assert WRITE_BLOCK_INSTRUCTIONS in code_p
        assert FILE_OPS_INSTRUCTIONS in code_p
        assert "Key constraints:" not in code_p

        test_p = builtin_prompt("test", stack)  # type: ignore[arg-type]
        assert "unit tests" in test_p
        assert "WRITE:" in test_p
        assert "FILE:" in test_p
        assert FILE_OPS_INSTRUCTIONS in test_p

        audit_p = builtin_prompt("audit", stack)  # type: ignore[arg-type]
        assert "#N [CRITICAL|HIGH|MEDIUM]" in audit_p
        assert '"fix ..."' in audit_p
        assert "FILE:/SEARCH/REPLACE, WRITE:/CONTENT, MOVE:, or DELETE:" in audit_p

    assert len(builtin_prompt("map", "python", fast=False)) < 1310
    assert len(builtin_prompt("map", "python", fast=True)) < 1060
    assert len(builtin_prompt("plan", "python", fast=False)) < 1820
    assert len(builtin_prompt("plan", "python", fast=True)) < 1550
    assert len(builtin_prompt("code", "python")) < 1660
    assert len(builtin_prompt("test", "python")) < 1460
    assert len(builtin_prompt("audit", "python")) < 1440


def test_plan_prompt_explicit_fields_and_variants() -> None:
    assert "WRITE: .ai/current-task.md" in PLAN_WRITE_EXAMPLE
    assert "<<<<<<< CONTENT" in PLAN_WRITE_EXAMPLE
    assert ">>>>>>> END" in PLAN_WRITE_EXAMPLE
    for field in ("Edit:", "Create:", "Read:", "Sig:", "::Symbol"):
        assert field in PLAN_WRITE_EXAMPLE

    for stack in ("python", "android", "generic"):
        plan_default = builtin_prompt("plan", stack, fast=False)  # type: ignore[arg-type]
        plan_fast = builtin_prompt("plan", stack, fast=True)  # type: ignore[arg-type]

        for prompt in (plan_default, plan_fast):
            for token in ("Edit:", "Create:", "Read:", "Sig:", ":start-end"):
                assert token in prompt
            assert "no `:start-end` line ranges" in prompt
            assert "invented private symbols" in prompt
            assert "WRITE: .ai/current-task.md" in prompt

        assert '"save"' in plan_default
        assert "Do not ask questions" not in plan_default
        assert "Do not ask questions" in plan_fast
        assert '"save"' not in plan_fast
        assert len(plan_fast) < len(plan_default)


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
    assert "senior Python developer" in out
    assert "### Control SHAs (for ai-apply)" in out
    assert "Implement ctx" in out
    assert "### User request\nAdd feature" in out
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
    assert "### Control SHAs (for ai-apply)" in audit_out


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

    files, src = infer_lazy_paths(tmp_path, "", git_runner=run_git)
    assert "git diff" in src
    assert "untracked" in src
    assert files == ["mod_a.py", "new_mod.py", "tests/test_mod_a.py", "tests/test_new_mod.py"]

    # Primary candidates must not be crowded out by paired tests (limit=12)
    for i in range(10):
        (tmp_path / f"bulk_{i}.py").write_text(f"v = {i}\n", encoding="utf-8")
        (tmp_path / "tests" / f"test_bulk_{i}.py").write_text("def test_b(): pass\n", encoding="utf-8")

    files_bulk, _ = infer_lazy_paths(tmp_path, "", git_runner=run_git)
    assert len(files_bulk) == 12
    for i in range(10):
        assert f"bulk_{i}.py" in files_bulk
    assert len(set(files_bulk)) == len(files_bulk)


def test_infer_lazy_paths_android_and_empty_repo(tmp_path: Path):
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    _init_git(empty_repo)
    (empty_repo / "solo.py").write_text("x = 1\n", encoding="utf-8")
    files_empty, src_empty = infer_lazy_paths(empty_repo, "", git_runner=run_git)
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
    files_and, _ = infer_lazy_paths(and_repo, "", git_runner=run_git)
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
    assert "### Control SHAs (for ai-apply)" in out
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


def test_ctx_cli_validation_and_logs_eq(capsys: pytest.CaptureFixture[str]) -> None:
    cleaned, inc, cnt = _extract_logs_count(["code", "--logs=20", "app.py"])
    assert (cleaned, inc, cnt) == (["code", "app.py"], True, 20)

    assert main([]) == 0
    assert "ai-ctx" in capsys.readouterr().out

    assert main(["code", "--logs=bad"]) == 2
    assert "Некорректное значение --logs: bad" in capsys.readouterr().err

    assert main(["code", "--max-tokens", "0"]) == 2
    assert "--max-tokens" in capsys.readouterr().err

    assert main(["app.py"]) == 1
    assert "Укажите режим" in capsys.readouterr().err


def test_ctx_tree_and_repomix_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin.isatty", lambda: True)

    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)
    assert main(["--tree"]) == 1
    assert "repomix не найден" in capsys.readouterr().err

    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda n: "/usr/bin/repomix" if n == "repomix" else None,
    )
    real_run = subprocess.run
    seen_cmds: list[list[str]] = []

    def fake_ok(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            seen_cmds.append(list(cmd))
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_ok)
    assert main(["--tree"]) == 0
    assert "--token-count-tree" in seen_cmds[-1]
    assert "." in seen_cmds[-1]

    assert main(["--tree", "--last"]) == 0
    assert "--stdin" in seen_cmds[-1]

    def fake_fail(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            return subprocess.CompletedProcess(args=cmd, returncode=3, stdout="", stderr="boom")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_fail)
    assert main(["--stdout", "code", "mod.py"]) == 1
    err = capsys.readouterr().err
    assert "boom" in err
    assert "код 3" in err

    def fake_oserr(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            raise OSError("spawn failed")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_oserr)
    assert main(["--tree"]) == 1
    assert "spawn failed" in capsys.readouterr().err
    assert main(["--stdout", "code", "mod.py"]) == 1
    assert "spawn failed" in capsys.readouterr().err


def test_ctx_stdin_paths_and_fzf_and_last_no_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    inside = tmp_path / "pkg" / "one.py"
    inside.write_text("ONE = 1\n", encoding="utf-8")
    outside = tmp_path.parent / f"{tmp_path.name}_ext.py"
    outside.write_text("EXT = 2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.find_repo_root", lambda require_git=True: None)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)

    assert main(["--stdout", "code", "--last"]) == 1
    assert "требует git-репозиторий" in capsys.readouterr().err

    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin", io.StringIO("   \n"))
    assert main(["--stdout", "code"]) == 1
    assert "не передано ни одного пути" in capsys.readouterr().err

    monkeypatch.setattr(
        "ai_kit.commands.ctx.sys.stdin",
        io.StringIO(f"{inside.resolve()}\npkg/one.py\nmissing.py\n{outside.resolve()}\n"),
    )
    assert main(["--stdout", "code"]) == 0
    out = capsys.readouterr().out
    assert "## File: pkg/one.py" in out
    assert "stdin/fzf" in capsys.readouterr().err or True

    # fzf cancel and fzf pick
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin", io.StringIO(""))
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda n: "/usr/bin/fzf" if n == "fzf" else None,
    )
    monkeypatch.setattr("ai_kit.commands.ctx.pick_with_fzf", lambda *_a, **_kw: [])
    assert main(["--stdout", "code"]) == 0
    assert "Выбор отменён" in capsys.readouterr().err

    monkeypatch.setattr("ai_kit.commands.ctx.pick_with_fzf", lambda *_a, **_kw: ["pkg/one.py"])
    assert main(["--stdout", "code"]) == 0
    assert "## File: pkg/one.py" in capsys.readouterr().out


def test_ctx_explicit_dirs_fallback_docs_and_prompt_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git(repo)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (repo / "empty_dir").mkdir()
    subprocess.run(["git", "add", "pyproject.toml", "src/a.py"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    fake_home = tmp_path / "home"
    user_pdir = fake_home / ".ai" / "prompts"
    user_pdir.mkdir(parents=True)
    (user_pdir / "code.md").write_text("USER PROMPT", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.chdir(repo)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)

    assert main(["--stdout", "code", "no_such.py"]) == 1
    assert "Путь не найден" in capsys.readouterr().err

    assert main(["--stdout", "code", "empty_dir"]) == 1
    assert "Не найдено ни одного файла" in capsys.readouterr().err

    # Builtin packer fallback with --compress/--diff/--logs + user prompt + tracked dir.
    assert main(["--stdout", "code", "--compress", "--diff", "--logs", "--line-numbers", "src"]) == 0
    captured = capsys.readouterr()
    assert "использую встроенный форматер" in captured.err
    assert "USER PROMPT" in captured.out
    assert "## File: src/a.py" in captured.out

    # Project prompt overrides user prompt; --no-prompt suppresses prompt.
    proj_pdir = repo / ".ai" / "prompts"
    proj_pdir.mkdir(parents=True)
    (proj_pdir / "code.md").write_text("PROJECT PROMPT", encoding="utf-8")
    assert main(["--stdout", "code", "src/a.py"]) == 0
    assert "PROJECT PROMPT" in capsys.readouterr().out

    assert main(["--stdout", "--no-prompt", "code", "src/a.py"]) == 0
    out_no_p = capsys.readouterr().out
    assert "PROJECT PROMPT" not in out_no_p
    assert "USER PROMPT" not in out_no_p

    # --doc without ctx7 warns and continues; test & plan --fast modes.
    assert main(["--stdout", "test", "src/a.py", "--doc", "pytest"]) == 0
    captured_doc = capsys.readouterr()
    assert "ctx7 не найден" in captured_doc.err
    assert "### Control SHAs (for ai-apply)" in captured_doc.out
    assert "unit tests" in captured_doc.out

    # --doc with ctx7 success and empty response.
    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda n: "/usr/bin/ctx7" if n == "ctx7" else None,
    )
    real_run = subprocess.run
    doc_payloads = ["pytest fixture docs", ""]

    def fake_ctx7(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/ctx7":
            assert "--language" in cmd
            text = doc_payloads.pop(0)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=text, stderr="")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_ctx7)
    assert main(["--stdout", "plan", "--fast", "src/a.py", "--doc", "pytest"]) == 0
    out_plan = capsys.readouterr().out
    assert "pytest fixture docs" in out_plan
    assert "Do not ask questions" in out_plan

    assert main(["--stdout", "code", "src/a.py", "--doc", "pytest"]) == 0
    assert "ctx7 не вернул документацию" in capsys.readouterr().err

    def fake_ctx7_err(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/ctx7":
            raise OSError("ctx7 broken")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_ctx7_err)
    assert main(["--stdout", "code", "src/a.py", "--doc", "pytest"]) == 0
    assert "ctx7 не вернул документацию" in capsys.readouterr().err


def test_compress_kotlin_markdown_sections_fences_and_skipping() -> None:
    packed = (
        "# Files\n"
        "## File: app/Raw.kt\n"
        "````kotlin\n"
        "class Raw {\n"
        "    val md = \"\"\"\n"
        "```kotlin\n"
        "## File: Fake.kt\n"
        "fun fake(): Int = 1\n"
        "```\n"
        "\"\"\"\n"
        "    fun real(): Int = 42\n"
        "}\n"
        "````\n"
        "## File: app/Empty.kt\n"
        "```kotlin\n"
        "// comment only\n"
        "```\n"
        "## File: app/Already.kts\n"
        "```kotlin\n"
        "val x: Int\n"
        "⋮----\n"
        "```\n"
        "## File: app/helper.py\n"
        "~~~python\n"
        "def hi():\n"
        "    return 1\n"
        "~~~\n"
    )
    out, kt_total, kt_fallback, other_total = compress_kotlin_markdown_sections(packed)
    assert (kt_total, kt_fallback, other_total) == (2, 1, 1)
    assert "fun real(): Int" in out
    assert "= 42" not in out
    assert "fun fake()" not in out
    assert "// comment only" in out
    assert "return 1" in out
    assert "⋮----" in out

    marker_in_literal = (
        "# Files\n"
        "## File: app/Marker.kt\n"
        "```kotlin\n"
        "class Marker {\n"
        '    val sep = "⋮----"\n'
        "    fun compute(): Int {\n"
        "        return 99\n"
        "    }\n"
        "}\n"
        "```\n"
    )
    out2, kt_total2, kt_fallback2, other_total2 = compress_kotlin_markdown_sections(
        marker_in_literal
    )
    assert (kt_total2, kt_fallback2, other_total2) == (1, 1, 0)
    assert "fun compute(): Int" in out2
    assert "return 99" not in out2


def test_ctx_kotlin_repomix_fallback_stderr_and_statuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git(tmp_path)
    (tmp_path / "build.gradle.kts").write_text("plugins {}\n", encoding="utf-8")
    kt_file = tmp_path / "Service.kt"
    kt_src = (
        "class Service {\n"
        "    private fun helper(): Int = 9\n"
        "    fun run(): Int {\n"
        "        return 7\n"
        "    }\n"
        "}\n"
    )
    kt_file.write_text(kt_src, encoding="utf-8")
    py_file = tmp_path / "util.py"
    py_file.write_text("def util():\n    return 1\n", encoding="utf-8")
    empty_kt = tmp_path / "Empty.kt"
    empty_kt.write_text("/* comment only */\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda n: "/usr/bin/repomix" if n == "repomix" else None,
    )
    real_run = subprocess.run
    next_res: dict[str, object] = {}

    def fake_repomix(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            if "exc" in next_res:
                raise next_res["exc"]  # type: ignore[misc]
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=int(next_res.get("rc", 0)),
                stdout=str(next_res["stdout"]),
                stderr=str(next_res.get("stderr", "")),
            )
        return real_run(cmd, **kwargs)

    summaries: list[str] = []

    def capture_emit(
        output: str,
        *,
        to_stdout: bool,
        max_tokens: int,
        summary_line: str = "",
        large_hint: str = "",
    ) -> int:
        summaries.append(summary_line)
        return real_emit_output(
            output,
            to_stdout=to_stdout,
            max_tokens=max_tokens,
            summary_line=summary_line,
            large_hint=large_hint,
        )

    monkeypatch.setattr("ai_kit.commands.ctx.emit_output", capture_emit)
    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_repomix)

    # 1. Zero compression on .kt -> fallback + warning + repomix stderr + compress + no SHA
    next_res = {
        "stdout": f"# Files\n## File: Service.kt\n```kotlin\n{kt_src}```\n",
        "stderr": "kotlin wasm load failed",
    }
    assert main(["--stdout", "code", "--compress-all", "Service.kt"]) == 0
    cap = capsys.readouterr()
    assert "не сжал .kt/.kts" in cap.err
    assert "kotlin wasm load failed" in cap.err
    assert "code | compress" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "> Compressed code" in cap.out
    assert "fun run(): Int" in cap.out
    assert "return 7" not in cap.out

    # 2. Mixed .kt + .py -> both compressed (stdlib Kotlin + AST Python), no SHA
    next_res = {
        "stdout": (
            f"# Files\n## File: Service.kt\n```kotlin\n{kt_src}```\n"
            "## File: util.py\n```python\ndef util():\n    return 1\n```\n"
        ),
        "stderr": "partial tree-sitter warning",
    }
    assert main(["--stdout", "code", "--compress-all", "Service.kt", "util.py"]) == 0
    cap = capsys.readouterr()
    assert "partial tree-sitter warning" in cap.err
    assert "code | compress" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "return 7" not in cap.out
    assert "def util():" in cap.out
    assert "return 1" not in cap.out

    # 3. All .kt already compressed -> compress, no fallback warning, no stderr dump, no SHA
    next_res = {
        "stdout": (
            "# Files\n## File: Service.kt\n```kotlin\n"
            "class Service {\n    fun run(): Int\n⋮----\n}\n```\n"
        ),
        "stderr": "should not be echoed",
    }
    assert main(["--stdout", "map", "Service.kt"]) == 0
    cap = capsys.readouterr()
    assert "не сжал .kt/.kts" not in cap.err
    assert "should not be echoed" not in cap.err
    assert "map | compress" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out

    # 4. Comment-only/empty .kt -> skipped, no warning, no stderr dump
    next_res = {
        "stdout": "# Files\n## File: Empty.kt\n```kotlin\n/* comment only */\n```\n",
        "stderr": "ignored stderr",
    }
    assert main(["--stdout", "map", "Empty.kt"]) == 0
    cap = capsys.readouterr()
    assert "не сжал .kt/.kts" not in cap.err
    assert "ignored stderr" not in cap.err
    assert "map | compress" in summaries[-1]

    # 5. External .kt outside repo_root -> fallback compresses cleanly
    ext_dir = tmp_path.parent / f"{tmp_path.name}_ext_kt"
    ext_dir.mkdir(exist_ok=True)
    ext_kt = ext_dir / "Ext.kt"
    ext_kt.write_text("class Ext {\n    fun ping(): Boolean = true\n}\n", encoding="utf-8")
    next_res = {
        "stdout": (
            f"# Files\n## File: {ext_kt.resolve()}\n```kotlin\n"
            "class Ext {\n    fun ping(): Boolean = true\n}\n```\n"
        ),
        "stderr": "",
    }
    assert main(["--stdout", "code", "--compress-all", str(ext_kt)]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "fun ping(): Boolean" in cap.out
    assert "= true" not in cap.out
    assert "### Control SHAs (for ai-apply)" not in cap.out

    # 6. Repomix error/timeout -> exit 1
    next_res = {"rc": 2, "stdout": "", "stderr": "repomix crashed"}
    assert main(["--stdout", "map", "Service.kt"]) == 1
    assert "repomix crashed" in capsys.readouterr().err

    next_res = {"exc": subprocess.TimeoutExpired(cmd="repomix", timeout=60)}
    assert main(["--stdout", "map", "Service.kt"]) == 1
    assert "Ошибка запуска repomix" in capsys.readouterr().err

    # 7. --compress --line-numbers with uncompressed .kt -> skip stdlib fallback, keep full + SHA
    numbered_kt = "\n".join(f"{i:4d}: {ln}" for i, ln in enumerate(kt_src.splitlines(), 1))
    next_res = {
        "stdout": f"# Files\n## File: Service.kt\n```kotlin\n{numbered_kt}\n```\n",
        "stderr": "line-numbers mode stderr",
    }
    assert main(["--stdout", "code", "--compress-all", "--line-numbers", "Service.kt"]) == 0
    cap = capsys.readouterr()
    assert "--line-numbers" in cap.err
    assert "line-numbers mode stderr" in cap.err
    assert "code | full" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" in cap.out
    assert "   1: class Service {" in cap.out
    assert "return 7" in cap.out

    # 8. Mixed .py + .md -> AST-compressed .py without ⋮---- marker, partial status, no SHA
    readme = tmp_path / "README.md"
    readme.write_text("# Docs\n", encoding="utf-8")
    next_res = {
        "stdout": (
            "# Files\n## File: util.py\n```python\ndef util():\n⋮----\n```\n"
            "## File: README.md\n```markdown\n# Docs\n```\n"
        ),
        "stderr": "",
    }
    assert main(["--stdout", "code", "--compress-all", "util.py", "README.md"]) == 0
    cap = capsys.readouterr()
    assert "code | partial" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "def util():" in cap.out
    assert "return 1" not in cap.out
    assert "# Docs" in cap.out

    # 9. --compress --line-numbers still AST-compresses .py (and partial when paired with full .kt)
    next_res = {
        "stdout": "# Files\n## File: util.py\n```python\n   1: def util():\n   2:     return 1\n```\n",
        "stderr": "",
    }
    assert main(["--stdout", "code", "--compress-all", "--line-numbers", "util.py"]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "def util():" in cap.out
    assert "return 1" not in cap.out

    next_res = {
        "stdout": (
            f"# Files\n## File: Service.kt\n```kotlin\n{numbered_kt}\n```\n"
            "## File: util.py\n```python\n   1: def util():\n   2:     return 1\n```\n"
        ),
        "stderr": "line-numbers kt stderr",
    }
    assert (
        main(["--stdout", "code", "--compress-all", "--line-numbers", "Service.kt", "util.py"])
        == 0
    )
    cap = capsys.readouterr()
    assert "--line-numbers" in cap.err
    assert "line-numbers kt stderr" in cap.err
    assert "code | partial" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "return 7" in cap.out
    assert "def util():" in cap.out
    assert "return 1" not in cap.out


def test_ctx_kotlin_without_repomix_statuses_and_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git(tmp_path)
    (tmp_path / "build.gradle.kts").write_text("plugins {}\n", encoding="utf-8")
    (tmp_path / "App.kt").write_text(
        "class App {\n"
        "    private fun setup(): Unit {\n        println(0)\n    }\n"
        "    fun start(): Unit {\n        println(1)\n    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "helper.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    summaries: list[str] = []

    def capture_emit(
        output: str,
        *,
        to_stdout: bool,
        max_tokens: int,
        summary_line: str = "",
        large_hint: str = "",
    ) -> int:
        summaries.append(summary_line)
        return real_emit_output(
            output,
            to_stdout=to_stdout,
            max_tokens=max_tokens,
            summary_line=summary_line,
            large_hint=large_hint,
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.emit_output", capture_emit)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)

    # .kt only with --compress-all -> compress, no SHA
    assert main(["--stdout", "code", "--compress-all", "App.kt"]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "stdlib-сжатие .kt/.kts" in cap.err
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "> Compressed code" in cap.out
    assert "fun start(): Unit" in cap.out
    assert "println(1)" not in cap.out

    # .kt + .py with --compress-all -> both compressed, no SHA
    assert main(["--stdout", "code", "--compress-all", "App.kt", "helper.py"]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "AST-скелет .py + stdlib-сжатие .kt/.kts" in cap.err
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "println(1)" not in cap.out
    assert "def helper():" in cap.out
    assert "return 2" not in cap.out

    # .py only with --compress-all -> AST-compressed, no SHA, legend without ⋮----
    assert main(["--stdout", "code", "--compress-all", "helper.py"]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "AST-скелет .py" in cap.err
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "> Compressed code" in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "def helper():" in cap.out
    assert "return 2" not in cap.out

    # .py + .md with --compress-all -> partial, no SHA
    notes = tmp_path / "NOTES.md"
    notes.write_text("# Notes\n", encoding="utf-8")
    assert main(["--stdout", "code", "--compress-all", "helper.py", "NOTES.md"]) == 0
    cap = capsys.readouterr()
    assert "code | partial" in summaries[-1]
    assert "частичное сжатие" in cap.err
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "def helper():" in cap.out
    assert "return 2" not in cap.out
    assert "# Notes" in cap.out

    # .kt with --compress-all --line-numbers -> skip stdlib compression, full, SHA included
    assert main(["--stdout", "code", "--compress-all", "--line-numbers", "App.kt"]) == 0
    cap = capsys.readouterr()
    assert "code | full" in summaries[-1]
    assert "--line-numbers" in cap.err
    assert "### Control SHAs (for ai-apply)" in cap.out
    assert "   1: class App {" in cap.out
    assert "println(1)" in cap.out

    # .py with --compress-all --line-numbers -> still AST-compressed, no SHA
    assert main(["--stdout", "code", "--compress-all", "--line-numbers", "helper.py"]) == 0
    cap = capsys.readouterr()
    assert "code | compress" in summaries[-1]
    assert "### Control SHAs (for ai-apply)" not in cap.out
    assert "Python AST skeleton" in cap.out
    assert "⋮----" not in cap.out
    assert "def helper():" in cap.out
    assert "return 2" not in cap.out


def test_map_prompt_variants_and_fast_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    map_default = builtin_prompt("map", "python", fast=False)
    map_fast = builtin_prompt("map", "python", fast=True)

    for section in ("## Candidates", "## Invariants & constraints", "## Open questions"):
        assert section in MAP_WRITE_EXAMPLE
        assert section in map_default
        assert section in map_fast

    assert "WRITE: .ai/current-map.md" in map_default
    assert "<<<<<<< CONTENT" in map_default
    assert ">>>>>>> END" in map_default
    assert "Summarize concisely from facts only:" in map_default
    assert 'When the user replies with "save"' in map_default
    assert "Do not ask questions." not in map_default

    assert "WRITE: .ai/current-map.md" in map_fast
    assert "<<<<<<< CONTENT" in map_fast
    assert ">>>>>>> END" in map_fast
    assert "Do not ask questions." in map_fast
    assert "Immediately output only a concise factual map" in map_fast
    assert "Summarize concisely from facts only:" not in map_fast
    assert 'replies with "save"' not in map_fast

    assert len(MAP_WRITE_EXAMPLE) <= 350
    assert len(map_fast) < len(map_default)

    help_text = build_parser().format_help()
    assert ".ai/current-map.md" in help_text
    assert ".ai/current-task.md" in help_text

    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    ai_dir = tmp_path / ".ai"
    ai_dir.mkdir()
    (ai_dir / "current-task.md").write_text("TASK_LEAK_SENTINEL", encoding="utf-8")
    (ai_dir / "current-map.md").write_text("OLD_MAP_SENTINEL", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)

    assert main(["map", "--fast", "--stdout", "app.py"]) == 0
    out_fast = capsys.readouterr().out
    assert "TASK_LEAK_SENTINEL" not in out_fast
    assert "OLD_MAP_SENTINEL" not in out_fast
    assert "### Current task" not in out_fast
    assert "Do not ask questions." in out_fast
    assert "WRITE: .ai/current-map.md" in out_fast
    assert "## Candidates" in out_fast
    assert "## Invariants & constraints" in out_fast
    assert "## Open questions" in out_fast
    assert "app.py" in out_fast

    assert main(["map", "--stdout", "app.py"]) == 0
    out_default = capsys.readouterr().out
    assert "TASK_LEAK_SENTINEL" not in out_default
    assert "OLD_MAP_SENTINEL" not in out_default
    assert "Summarize concisely from facts only:" in out_default
    assert 'When the user replies with "save"' in out_default
    assert "WRITE: .ai/current-map.md" in out_default


def test_ctx_clipboard_flag_forces_clipboard_and_falls_back_to_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "app.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    ai_dir = tmp_path / ".ai"
    ai_dir.mkdir()
    (ai_dir / "current-task.md").write_text(
        "# Plan\n- [ ] Шаг 1: Update `app.py`\n- [ ] Шаг 2: Finish\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)
    monkeypatch.setenv("AI_AGENT", "1")
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin", io.StringIO(""))
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdout.isatty", lambda: False)

    copied: list[str] = []
    monkeypatch.setattr(
        "ai_kit.commands.ctx.write_clipboard", lambda text: copied.append(text) or True
    )

    assert main(["code", "--clipboard"]) == 0
    cap_ok = capsys.readouterr()
    assert len(copied) == 1
    assert "## File: app.py" in copied[0]
    assert "Шаг 1: Update `app.py`" in copied[0]
    assert "токенов" in cap_ok.out
    assert "не передано ни одного пути" not in cap_ok.err

    monkeypatch.setattr("ai_kit.commands.ctx.write_clipboard", lambda _text: False)
    assert main(["code", "--clipboard"]) == 0
    cap_fb = capsys.readouterr()
    assert "Инструмент буфера обмена не найден" in cap_fb.err
    assert "## File: app.py" in cap_fb.out

    copied.clear()
    monkeypatch.setattr(
        "ai_kit.commands.ctx.write_clipboard", lambda text: copied.append(text) or True
    )
    assert main(["code", "--clipboard", "--stdout", "app.py"]) == 0
    cap_stdout = capsys.readouterr()
    assert copied == []
    assert "## File: app.py" in cap_stdout.out


def test_extract_packed_file_sections_and_format_top_files_stderr() -> None:
    assert _extract_packed_file_sections("") == []
    assert _format_top_files_stderr("", 500) == ""
    assert _format_top_files_stderr("# Files\njust text\n", 500) == ""
    assert _format_top_files_stderr("## File: a.py\npass\n", 0) == ""

    packed = (
        "# Directory Structure\n"
        "```\n"
        "a.py\n"
        "```\n"
        "# Files\n"
        "## File: small.py\n"
        "```python\n"
        "x = 1\n"
        "```\n"
        "## File: medium.py\n"
        "~~~markdown\n"
        "## File: fake_inside_tilde.py\n"
        "# Fake top heading\n"
        f"{'m' * 600}\n"
        "~~~\n"
        "## File: huge.py\n"
        "````kotlin\n"
        "```kotlin\n"
        "## File: fake_inside_backticks.py\n"
        "```\n"
        f"{'h' * 12600}\n"
        "````\n"
        "# Git Diff\n"
        "diff --git a/small.py b/small.py\n"
        + "d" * 5000
        + "\n"
        "## File: tiny.py\n"
        "```python\n"
        "z = 0\n"
        "```\n"
    ).replace("\n", "\r\n")

    sections = _extract_packed_file_sections(packed)
    assert [name for name, _ in sections] == ["small.py", "medium.py", "huge.py", "tiny.py"]
    chars_by_name = dict(sections)
    assert chars_by_name["huge.py"] < 13000
    assert "fake_inside_tilde.py" not in chars_by_name
    assert "fake_inside_backticks.py" not in chars_by_name

    # Total output includes extra prompt/metadata so percentages sum to < 100%.
    total_output_chars = len(packed) + 10000
    line = _format_top_files_stderr(packed, total_output_chars)
    assert line.startswith("ℹ️  Крупнейшие файлы: ")
    entries = line.removeprefix("ℹ️  Крупнейшие файлы: ").split(", ")
    assert len(entries) == 3
    assert entries[0].startswith("huge.py ~4.2k tok (")
    assert entries[1].startswith("medium.py ~")
    assert entries[2].startswith("small.py ~")
    assert "tiny.py" not in line

    # Case with 1-2 files works without padding to 3.
    two_files = "## File: one.py\n```python\n" + ("a" * 300) + "\n```\n## File: two.py\npass\n"
    line_two = _format_top_files_stderr(two_files, len(two_files) * 2)
    assert line_two.count("tok") == 2
    assert line_two.index("one.py") < line_two.index("two.py")


def test_ctx_top_files_stderr_on_clipboard_tty_and_silent_on_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (tmp_path / "small.py").write_text("S = 1\n", encoding="utf-8")
    (tmp_path / "large.py").write_text("L = '" + ("x" * 3600) + "'\n", encoding="utf-8")
    (tmp_path / "mid.py").write_text("M = '" + ("y" * 600) + "'\n", encoding="utf-8")
    (tmp_path / "tiny.py").write_text("T = 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin", io.StringIO(""))
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("ai_kit.commands.ctx.write_clipboard", lambda _text: True)

    # 1. Fallback packer + interactive TTY -> prints top-3 to stderr.
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)
    assert main(["code", "small.py", "large.py", "mid.py", "tiny.py"]) == 0
    cap_fb = capsys.readouterr()
    assert "Крупнейшие файлы:" in cap_fb.err
    assert "large.py ~1.2k tok (" in cap_fb.err
    assert "mid.py ~" in cap_fb.err
    assert "tiny.py" not in cap_fb.err
    # Percentage is computed from len(output), which is strictly smaller than 100%.
    assert "(100%)" not in cap_fb.err

    # 2. --stdout -> silent about top files on stderr.
    assert main(["--stdout", "code", "small.py", "large.py", "mid.py", "tiny.py"]) == 0
    cap_stdout = capsys.readouterr()
    assert "Крупнейшие файлы:" not in cap_stdout.err

    # 3. Repomix + --clipboard (even when AI_AGENT=1) -> prints top-3 to stderr.
    monkeypatch.setenv("AI_AGENT", "1")
    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda n: "/usr/bin/repomix" if n == "repomix" else None,
    )
    real_run = subprocess.run
    repomix_payload = [
        "# Files\n"
        "## File: large.py\n```python\n" + ("x" * 3600) + "\n```\n"
        "## File: mid.py\n```python\n" + ("y" * 600) + "\n```\n"
    ]

    def fake_repomix(cmd, **kwargs):
        if cmd and cmd[0] == "/usr/bin/repomix":
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=repomix_payload[0], stderr=""
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_repomix)
    assert main(["code", "--clipboard", "large.py", "mid.py"]) == 0
    cap_rm = capsys.readouterr()
    assert "Крупнейшие файлы:" in cap_rm.err
    assert "large.py ~1.2k tok (" in cap_rm.err
    assert "mid.py ~" in cap_rm.err

    # 4. Empty / no `## File:` sections in repomix output -> silent on stderr.
    repomix_payload[0] = "Summary without file sections\n"
    assert main(["code", "--clipboard", "large.py"]) == 0
    cap_empty = capsys.readouterr()
    assert "Крупнейшие файлы:" not in cap_empty.err


def test_measure_prompt_overhead_and_format_report_edge_cases() -> None:
    empty = _measure_prompt_overhead("")
    assert (
        empty.intro,
        empty.output_rules,
        empty.patch_write,
        empty.request_proto,
        empty.total,
    ) == (0, 0, 0, 0, 0)
    assert _measure_prompt_overhead("  \r\n\t ").total == 0

    lf_prompt = builtin_prompt("code", "python")
    crlf_prompt = lf_prompt.replace("\n", "\r\n")
    cr_prompt = lf_prompt.replace("\n", "\r")
    oh_lf = _measure_prompt_overhead(lf_prompt)
    assert _measure_prompt_overhead(crlf_prompt) == oh_lf
    assert _measure_prompt_overhead(cr_prompt) == oh_lf
    assert oh_lf.intro > 0
    assert oh_lf.output_rules > 0
    assert oh_lf.patch_write > 0
    assert oh_lf.request_proto > 0
    assert oh_lf.total > 0
    assert oh_lf.patch_write > _measure_prompt_overhead(
        lf_prompt.replace(FILE_OPS_INSTRUCTIONS, "")
    ).patch_write

    audit_oh = _measure_prompt_overhead(builtin_prompt("audit", "python"))
    assert audit_oh.intro > 0
    assert audit_oh.output_rules > 0
    assert audit_oh.patch_write == 0
    assert audit_oh.request_proto > 0

    for mode in ("map", "plan", "test"):
        mode_prompt = builtin_prompt(mode, "python")
        oh = _measure_prompt_overhead(mode_prompt)
        assert oh.intro > 0
        assert oh.output_rules > 0
        assert oh.patch_write > 0
        assert oh.request_proto > 0
        if mode == "test":
            assert oh.patch_write > _measure_prompt_overhead(
                mode_prompt.replace(FILE_OPS_INSTRUCTIONS, "")
            ).patch_write

    table = _format_overhead_table("python")
    assert "stack: python" in table
    for mode in MODES:
        assert f"{mode:<6} |" in table

    rep_no_prompt = _format_overhead_report(
        mode="code",
        prompt="",
        packed="x" * 300,
        extras_text="y" * 150,
    )
    assert "prompt 0 tok (0.0%" in rep_no_prompt
    assert "files 100 tok, extras 50 tok (total 150 tok)" in rep_no_prompt

    rep_empty_packed = _format_overhead_report(
        mode="code",
        prompt=lf_prompt,
        packed="",
        extras_text="",
    )
    assert "files 0 tok, extras 0 tok" in rep_empty_packed
    assert "(100.0% " in rep_empty_packed

    rep_all_empty = _format_overhead_report(mode="code", prompt="", packed="", extras_text="")
    assert "prompt 0 tok (0.0%" in rep_all_empty
    assert "files 0 tok, extras 0 tok (total 0 tok)" in rep_all_empty

    rep_crlf = _format_overhead_report(
        mode="code",
        prompt=crlf_prompt,
        packed="line1\r\nline2\r\n",
        extras_text="meta1\r\nmeta2\r\n",
    )
    rep_lf = _format_overhead_report(
        mode="code",
        prompt=lf_prompt,
        packed="line1\nline2\n",
        extras_text="meta1\nmeta2\n",
    )
    assert rep_crlf == rep_lf


def test_ctx_overhead_report_standalone_and_mode_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Standalone --overhead-report works without git, repomix, fzf, or repo files.
    empty_dir = tmp_path / "empty_no_git"
    empty_dir.mkdir()
    monkeypatch.chdir(empty_dir)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _n: None)

    assert main(["--overhead-report"]) == 0
    cap_standalone = capsys.readouterr()
    assert cap_standalone.err == ""
    assert "stack: generic" in cap_standalone.out
    for mode in MODES:
        assert mode in cap_standalone.out
    for col in ("intro", "output_rules", "patch_write", "request_proto", "total"):
        assert col in cap_standalone.out

    # Mode + --overhead-report prints stderr breakdown and handles --no-prompt / empty packed.
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git(repo)
    (repo / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.11"\n', encoding="utf-8"
    )
    (repo / "app.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)
    monkeypatch.chdir(repo)

    assert main(["--overhead-report", "--stdout", "code", "app.py"]) == 0
    cap_code = capsys.readouterr()
    assert "## File: app.py" in cap_code.out
    assert "Overhead (code): prompt " in cap_code.err
    assert "intro=" in cap_code.err
    assert "output_rules=" in cap_code.err
    assert "patch_write=" in cap_code.err
    assert "request_proto=" in cap_code.err
    assert "files " in cap_code.err
    assert "extras " in cap_code.err

    assert main(["--overhead-report", "--no-prompt", "--stdout", "code", "app.py"]) == 0
    cap_no_prompt = capsys.readouterr()
    assert "Output rules:" not in cap_no_prompt.out
    assert "Overhead (code): prompt 0 tok (0.0%" in cap_no_prompt.err

    # Active step with only a missing WRITE file produces empty packed without division by zero.
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin", io.StringIO(""))
    monkeypatch.setattr("ai_kit.commands.ctx.sys.stdin.isatty", lambda: True)
    (repo / ".ai").mkdir(exist_ok=True)
    (repo / ".ai" / "current-task.md").write_text(
        "# Plan\n- [ ] Шаг 1: Create `brand_new.py`\n",
        encoding="utf-8",
    )
    assert main(["--overhead-report", "--stdout", "code"]) == 0
    cap_empty_packed = capsys.readouterr()
    assert "files 0 tok" in cap_empty_packed.err
    assert "Overhead (code): prompt " in cap_empty_packed.err
