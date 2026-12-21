from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.fix import main, parse_crash_log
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

    log = "\n".join([
        "04-12 10:15:22.100 1234 1234 E Choreographer: Skipped 45 frames!",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: FATAL EXCEPTION: main",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: java.lang.IllegalStateException: login failed",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat androidx.lifecycle.ViewModel.foo(ViewModel.kt:12)",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat com.example.app.ui.LoginViewModel.submit(LoginViewModel.kt:44)",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: Caused by: java.io.IOException: timeout",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat okhttp3.RealCall.execute(RealCall.kt:99)",
        "04-12 10:15:22.200 1234 1234 E AndroidRuntime: \tat com.example.app.data.AuthRepo$login$$inlined$map$1.collect(Emitters.kt:219)",
    ])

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
    monkeypatch.setattr("ai_kit.core.secrets.shutil.which", lambda _name: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert main(["--stdout", str(crash_log)]) == 0
    out = capsys.readouterr().out
    assert "Senior Python-разработчик" in out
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
