from __future__ import annotations

import io
import subprocess
from pathlib import Path

from ai_kit.commands.fix import _build_prompt, main, parse_crash_log, read_adb_logcat
from ai_kit.core.contracts import PROMPT_OUTPUT_MARKER


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def test_parse_android_crash_strips_system_frames_and_orders_root_cause(tmp_path: Path):
    _init_git(tmp_path)
    (tmp_path / "app" / "build.gradle.kts").parent.mkdir(parents=True)
    (tmp_path / "app" / "build.gradle.kts").write_text(
        'android { namespace = "com.example.app" }\n', encoding="utf-8"
    )
    vm = tmp_path / "app/src/main/kotlin/com/example/app/ui/LoginViewModel.kt"
    repo = tmp_path / "app/src/main/kotlin/com/example/app/data/AuthRepo.kt"
    vm.parent.mkdir(parents=True)
    repo.parent.mkdir(parents=True)
    vm.write_text("package com.example.app.ui\nclass LoginViewModel\n", encoding="utf-8")
    repo.write_text("package com.example.app.data\nclass AuthRepo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    log = (
        "04-12 10:15:22.100 1234 1234 E Choreographer: Skipped 45 frames!\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: FATAL EXCEPTION: main\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: java.lang.IllegalStateException: login failed\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat androidx.lifecycle.ViewModel.foo(ViewModel.kt:12)\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat com.example.app.ui.LoginViewModel.submit(LoginViewModel.kt:44)\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: Caused by: java.io.IOException: timeout\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat okhttp3.RealCall.execute(RealCall.kt:99)\n"
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat com.example.app.data.AuthRepo$login$$inlined$map$1.collect(Emitters.kt:219)"
    )

    parsed = parse_crash_log(log, tmp_path)
    assert parsed.found is True
    assert parsed.trace_kind == "jvm"
    assert "Choreographer" not in parsed.trace
    assert "ViewModel.kt:12" not in parsed.trace
    assert "Emitters.kt:219" not in parsed.trace
    assert "[inlined in app/src/main/kotlin/com/example/app/data/AuthRepo.kt]" in parsed.trace
    assert parsed.system_frames_stripped == 2
    assert parsed.project_frames == 2
    # Root cause (AuthRepo in Caused by) comes before LoginViewModel
    assert parsed.files == [
        "app/src/main/kotlin/com/example/app/data/AuthRepo.kt",
        "app/src/main/kotlin/com/example/app/ui/LoginViewModel.kt",
    ]


def test_parse_python_chained_traceback_and_pytest_diagnostics(tmp_path: Path):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    core_f = tmp_path / "src/pkg/core.py"
    cli_f = tmp_path / "src/pkg/cli.py"
    core_f.parent.mkdir(parents=True)
    core_f.write_text("def parse():\n    raise ValueError('bad')\n", encoding="utf-8")
    cli_f.write_text("from .core import parse\ndef run():\n    parse()\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    log = "\n".join([
        "Traceback (most recent call last):",
        f'  File "{tmp_path / ".venv/lib/python3.11/site-packages/pluggy/_callers.py"}", line 10, in _multicall',
        "    res = hook_impl.function(*args)",
        f'  File "{core_f}", line 2, in parse',
        "    raise ValueError('bad')",
        "ValueError: bad",
        "",
        "The above exception was the direct cause of the following exception:",
        "",
        "Traceback (most recent call last):",
        f'  File "{cli_f}", line 3, in run',
        "    parse()",
        "RuntimeError: failed cli",
    ])

    parsed = parse_crash_log(log, tmp_path)
    assert parsed.found is True
    assert parsed.trace_kind == "python"
    assert "site-packages" not in parsed.trace
    assert "скрыто 1 системных фреймов" in parsed.trace
    assert parsed.files == ["src/pkg/core.py", "src/pkg/cli.py"]


def test_fix_main_python_stdout_and_secret_blocking(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python=">=3.11"\n', encoding="utf-8")
    app = tmp_path / "app.py"
    app.write_text("def f():\n    return 1 / 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    crash_log = tmp_path / "crash.log"
    crash_log.write_text(
        "Traceback (most recent call last):\n"
        f'  File "{app}", line 2, in f\n'
        "ZeroDivisionError: division by zero\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.fix.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert main(["--stdout", str(crash_log)]) == 0
    out = capsys.readouterr().out
    assert "senior Python developer" in out
    assert "[sha:" in out
    assert "ZeroDivisionError" in out

    # Secret inside crash log blocks execution unless --allow-secrets
    crash_log.write_text(
        "Traceback (most recent call last):\n"
        f'  File "{app}", line 2, in f\n'
        'ValueError: bad key AKIA1234567890ABCDEF\n',
        encoding="utf-8",
    )
    assert main(["--stdout", str(crash_log)]) == 2
    assert main(["--stdout", "--allow-secrets", str(crash_log)]) == 0


def test_fix_ignores_outgoing_prompt_in_clipboard(tmp_path: Path, monkeypatch):
    _init_git(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "ai_kit.commands.fix.read_clipboard",
        lambda: f"Ты Senior Android.\n\n{PROMPT_OUTPUT_MARKER}\nFILE: Foo.kt\n",
    )
    monkeypatch.setattr("ai_kit.commands.fix.read_adb_logcat", lambda _serial="": None)
    assert main([]) == 1


def test_fix_arg_validation_and_repo_and_file_errors(tmp_path: Path, monkeypatch) -> None:
    assert main(["--max-files", "0"]) == 2
    assert main(["--max-tokens", "0"]) == 2

    monkeypatch.chdir(tmp_path)
    assert main(["--stdout"]) == 1

    _init_git(tmp_path)
    assert main(["missing.log"]) == 1


def test_fix_logcat_stdin_clipboard_fallback_and_not_found(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    app = tmp_path / "app.py"
    app.write_text("def f():\n    raise ValueError('x')\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=tmp_path, capture_output=True)

    py_trace = (
        "Traceback (most recent call last):\n"
        f'  File "{app}", line 2, in f\n'
        "ValueError: x\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.packer.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)

    # --logcat failure
    monkeypatch.setattr("ai_kit.commands.fix.read_adb_logcat", lambda _serial="": None)
    assert main(["--logcat", "--stdout"]) == 1

    # --logcat success
    monkeypatch.setattr("ai_kit.commands.fix.read_adb_logcat", lambda _serial="": py_trace)
    assert main(["--logcat", "--stdout", "--no-prompt", "--no-git"]) == 0
    assert "ValueError: x" in capsys.readouterr().out

    # stdin input + --trace-only
    monkeypatch.setattr("sys.stdin", io.StringIO(py_trace))
    assert main(["--trace-only"]) == 0
    trace_out = capsys.readouterr().out
    assert "Источник: stdin" in trace_out
    assert "Точки падения" in trace_out

    # clipboard empty -> auto adb fallback
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("ai_kit.commands.fix.read_clipboard", lambda: "just text")
    monkeypatch.setattr("ai_kit.commands.fix.read_adb_logcat", lambda _serial="": py_trace)
    assert main(["--trace-only"]) == 0
    captured = capsys.readouterr()
    assert "проверяю adb logcat" in captured.err
    assert "Источник: adb-logcat(auto)" in captured.out

    # Android stack not-found hint
    (tmp_path / "build.gradle.kts").write_text("", encoding="utf-8")
    monkeypatch.setattr("ai_kit.commands.fix.read_adb_logcat", lambda _serial="": None)
    assert main([]) == 1
    assert "ai-fix --logcat" in capsys.readouterr().err


def test_fix_warns_on_obfuscated_and_missing_project_files(tmp_path: Path, monkeypatch, capsys):
    _init_git(tmp_path)
    crash_log = tmp_path / "crash.log"
    crash_log.write_text(
        "FATAL EXCEPTION: main\n"
        "java.lang.NullPointerException: boom\n"
        "    at a.b.c.d(SourceFile:1)\n"
        "    at x.y.z.w(SourceFile:2)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert main(["--stdout", str(crash_log)]) == 0
    captured = capsys.readouterr()
    assert "R8/ProGuard" in captured.err
    assert "--pkg" in captured.err
    assert "NullPointerException" in captured.out


def test_read_adb_logcat_branches(monkeypatch) -> None:
    monkeypatch.setattr("ai_kit.commands.fix.shutil.which", lambda _name: None)
    assert read_adb_logcat() is None

    monkeypatch.setattr("ai_kit.commands.fix.shutil.which", lambda _name: "/usr/bin/adb")

    # Offline device
    monkeypatch.setattr(
        "ai_kit.commands.fix.subprocess.run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=1, stdout=""),
    )
    assert read_adb_logcat("SER123") is None

    # Crash buffer hit
    responses = iter(
        [
            subprocess.CompletedProcess(args=[], returncode=0, stdout="device\n"),
            subprocess.CompletedProcess(args=[], returncode=0, stdout="FATAL EXCEPTION: main\n"),
        ]
    )
    monkeypatch.setattr("ai_kit.commands.fix.subprocess.run", lambda *_a, **_kw: next(responses))
    assert read_adb_logcat("SER123") == "FATAL EXCEPTION: main\n"

    # Empty crash buffer -> fallback *:E
    responses_fb = iter(
        [
            subprocess.CompletedProcess(args=[], returncode=0, stdout="device\n"),
            subprocess.CompletedProcess(args=[], returncode=0, stdout=""),
            subprocess.CompletedProcess(args=[], returncode=0, stdout="E/App: error\n"),
        ]
    )
    monkeypatch.setattr("ai_kit.commands.fix.subprocess.run", lambda *_a, **_kw: next(responses_fb))
    assert read_adb_logcat() == "E/App: error\n"

    # Empty fallback buffer
    responses_empty = iter(
        [
            subprocess.CompletedProcess(args=[], returncode=0, stdout="device\n"),
            subprocess.CompletedProcess(args=[], returncode=0, stdout=""),
            subprocess.CompletedProcess(args=[], returncode=0, stdout="   \n"),
        ]
    )
    monkeypatch.setattr(
        "ai_kit.commands.fix.subprocess.run", lambda *_a, **_kw: next(responses_empty)
    )
    assert read_adb_logcat() is None

    # Subprocess error
    def _boom(*_a, **_kw):
        raise OSError("adb failed")

    monkeypatch.setattr("ai_kit.commands.fix.subprocess.run", _boom)
    assert read_adb_logcat() is None


def test_build_prompt_variants() -> None:
    prompt_py = _build_prompt("python", "python")
    assert "senior Python developer" in prompt_py
    assert "senior software engineer" in _build_prompt("generic", "build")
    assert "senior Android developer" in _build_prompt("android", "jvm")

    from ai_kit.core.contracts import FILE_OPS_INSTRUCTIONS, is_outgoing_prompt, is_patch_payload

    assert FILE_OPS_INSTRUCTIONS in prompt_py
    assert is_outgoing_prompt(prompt_py) is True
    assert is_patch_payload(prompt_py) is False
