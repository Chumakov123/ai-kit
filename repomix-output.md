This file is a merged representation of a subset of the codebase, containing files not matching ignore patterns, combined into a single document by Repomix.

# File Summary

## Purpose
This file contains a packed representation of a subset of the repository's contents that is considered the most important context.
It is designed to be easily consumable by AI systems for analysis, code review,
or other automated processes.

## File Format
The content is organized as follows:
1. This summary section
2. Repository information
3. Directory structure
4. Repository files (if enabled)
5. Multiple file entries, each consisting of:
  a. A header with the file path (## File: path/to/file)
  b. The full contents of the file in a code block

## Usage Guidelines
- This file should be treated as read-only. Any changes should be made to the
  original repository files, not this packed version.
- When processing this file, use the file path to distinguish
  between different files in the repository.
- Be aware that this file may contain sensitive information. Handle it with
  the same level of security as you would the original repository.

## Notes
- Some files may have been excluded based on .gitignore rules and Repomix's configuration
- Binary files are not included in this packed representation. Please refer to the Repository Structure section for a complete list of file paths, including binary files
- Files matching these patterns are excluded: **/*.lock, **/uv.lock, **/poetry.lock, **/__pycache__/**, **/*.pyc, **/.pytest_cache/**, **/.ruff_cache/**, **/.mypy_cache/**, **/.venv/**, **/venv/**, **/dist/**, **/build/**, **/*.egg-info/**, **/.env*, **/htmlcov/**, **/.coverage*
- Files matching patterns in .gitignore are excluded
- Files matching default ignore patterns are excluded
- Files are sorted by Git change count (files with more changes are at the bottom)

# Directory Structure
````
src/
  ai_kit/
    commands/
      __init__.py
      apply.py
      ctx.py
      diff.py
      fix.py
      gradle.py
      test.py
    core/
      __init__.py
      android.py
      cli_io.py
      clipboard.py
      config.py
      contracts.py
      git_repo.py
      packer.py
      secrets.py
      stack.py
    __init__.py
tests/
  test_apply.py
  test_cli_io.py
  test_ctx.py
  test_diff.py
  test_fix.py
  test_gradle.py
  test_test.py
.gitignore
pyproject.toml
````

# Files

## File: src/ai_kit/commands/__init__.py
````python

````

## File: src/ai_kit/core/__init__.py
````python

````

## File: src/ai_kit/core/clipboard.py
````python
from __future__ import annotations

import os
import shutil
import subprocess


def read_clipboard() -> str:
    cmd: list[str] | None = None
    if shutil.which("wl-paste") and os.environ.get("WAYLAND_DISPLAY"):
        cmd = ["wl-paste", "--no-newline"]
    elif shutil.which("pbpaste"):
        cmd = ["pbpaste"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-o", "-selection", "clipboard"]
    elif shutil.which("xsel"):
        cmd = ["xsel", "--clipboard", "--output"]

    if not cmd:
        return ""
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=3)
        return res.stdout if res.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def write_clipboard(content: str) -> bool:
    cmd: list[str] | None = None
    if shutil.which("wl-copy") and os.environ.get("WAYLAND_DISPLAY"):
        cmd = ["wl-copy"]
    elif shutil.which("pbcopy"):
        cmd = ["pbcopy"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-selection", "clipboard"]
    elif shutil.which("xsel"):
        cmd = ["xsel", "--clipboard", "--input"]

    if not cmd:
        return False
    try:
        res = subprocess.run(cmd, check=False, input=content, text=True, capture_output=True, timeout=3)
        return res.returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


def notify_user(title: str, message: str) -> None:
    try:
        if shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", title, message],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        elif shutil.which("osascript"):
            safe_title = title.replace('"', '\\"')
            safe_msg = message.replace('"', '\\"')
            subprocess.run(
                ["osascript", "-e", f'display notification "{safe_msg}" with title "{safe_title}"'],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
    except (subprocess.SubprocessError, OSError):
        pass
````

## File: src/ai_kit/core/config.py
````python
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class AiKitConfig:
    max_tokens: int = 24000
    max_tokens_ctx: int = 28000
    extra_packages: list[str] = field(default_factory=list)
    ignore_rules: list[str] = field(default_factory=list)
    extra_excludes: list[str] = field(default_factory=list)
    verify_cmd: str | None = None


def _read_toml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def load_config(repo_root: Path | None = None) -> AiKitConfig:
    cfg = AiKitConfig()
    sources = [Path.home() / ".config" / "ai-kit" / "config.toml"]
    if repo_root is not None:
        sources.append(repo_root / ".ai" / "config.toml")

    for src in sources:
        data = _read_toml(src)
        if not data:
            continue
        if isinstance(data.get("max_tokens"), int):
            cfg.max_tokens = data["max_tokens"]
        if isinstance(data.get("max_tokens_ctx"), int):
            cfg.max_tokens_ctx = data["max_tokens_ctx"]
        if isinstance(data.get("extra_packages"), list):
            cfg.extra_packages.extend(str(x) for x in data["extra_packages"])
        if isinstance(data.get("ignore_rules"), list):
            cfg.ignore_rules.extend(str(x) for x in data["ignore_rules"])
        if isinstance(data.get("extra_excludes"), list):
            cfg.extra_excludes.extend(str(x) for x in data["extra_excludes"])
        if isinstance(data.get("verify_cmd"), str) and data["verify_cmd"].strip():
            cfg.verify_cmd = data["verify_cmd"].strip()

    cfg.extra_packages = list(dict.fromkeys(cfg.extra_packages))
    cfg.ignore_rules = list(dict.fromkeys(cfg.ignore_rules))
    cfg.extra_excludes = list(dict.fromkeys(cfg.extra_excludes))
    return cfg
````

## File: src/ai_kit/core/contracts.py
````python
from __future__ import annotations

# Маркеры исходящих промптов: по ним ai-apply --watch игнорирует собственный вывод скриптов ai-*
PROMPT_OUTPUT_MARKER = "Правила вывода:"
WATCH_IGNORE_MARKERS = (
    PROMPT_OUTPUT_MARKER,
    "### Diff\n```diff",
)

PATCH_BLOCK_INSTRUCTIONS = """\
FILE: путь/от/корня/репозитория [sha:xxxxxxxx]
<<<<<<< SEARCH
точный уникальный фрагмент старого кода
=======
новый код
>>>>>>> REPLACE"""

WRITE_BLOCK_INSTRUCTIONS = """\
WRITE: путь/от/корня/репозитория
<<<<<<< CONTENT
полное содержимое нового файла
>>>>>>> END"""


def is_outgoing_prompt(text: str) -> bool:
    return any(marker in text for marker in WATCH_IGNORE_MARKERS)


def is_patch_payload(text: str) -> bool:
    if is_outgoing_prompt(text):
        return False
    if "<<<<<<< SEARCH" in text and ">>>>>>> REPLACE" in text:
        return True
    return "<<<<<<< CONTENT" in text and ">>>>>>> END" in text
````

## File: src/ai_kit/core/secrets.py
````python
from __future__ import annotations

import re
import shutil
import subprocess
import sys

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("GitHub Token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("LLM API Key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Private Key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "Hardcoded secret literal",
        re.compile(
            r"""(?i)\b(?:api[_-]?key|client[_-]?secret|secret[_-]?key|password|passwd|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*["']([^"'\s$]{12,})["']"""
        ),
    ),
]

IGNORE_LITERAL_WORDS = (
    "your_",
    "example",
    "placeholder",
    "changeme",
    "dummy",
    "mock",
    "sample",
    "xxxx",
    "****",
    "todo",
)


def _scan_with_cli(text: str, *, git_diff: bool) -> int | None:
    if shutil.which("betterleaks"):
        cmd = ["betterleaks", "stdin", "--redact", "--exit-code=2"]
        if git_diff:
            cmd.append("--git-diff")
        res = subprocess.run(cmd, check=False, input=text, text=True, capture_output=True)
        if res.returncode == 2:
            out = (res.stdout or res.stderr).splitlines()[:30]
            print("🛑 [betterleaks] Обнаружены потенциальные секреты (замаскировано):", file=sys.stderr)
            print("\n".join(out), file=sys.stderr)
            return 2
        if res.returncode == 0:
            return 0
        print(f"⚠️  betterleaks вернул код {res.returncode} — переключаюсь на regex.", file=sys.stderr)

    elif shutil.which("gitleaks"):
        cmd = ["gitleaks", "stdin", "--redact", "--exit-code", "2"]
        res = subprocess.run(cmd, check=False, input=text, text=True, capture_output=True)
        if res.returncode == 2:
            out = (res.stdout or res.stderr).splitlines()[:30]
            print("🛑 [gitleaks] Обнаружены потенциальные секреты (замаскировано):", file=sys.stderr)
            print("\n".join(out), file=sys.stderr)
            return 2
        if res.returncode == 0:
            return 0
        print(f"⚠️  gitleaks вернул код {res.returncode} — переключаюсь на regex.", file=sys.stderr)

    return None


def _scan_with_regex(text: str, *, git_diff: bool) -> int:
    findings: list[str] = []

    if git_diff:
        cur_file = "?"
        for raw in text.splitlines():
            if raw.startswith("+++ b/"):
                cur_file = raw[6:]
                continue
            if not raw.startswith("+") or raw.startswith("+++"):
                continue
            body = raw[1:]
            for label, rx in SECRET_PATTERNS:
                for m in rx.finditer(body):
                    val = m.group(1) if m.lastindex else m.group(0)
                    if label == "Hardcoded secret literal" and any(w in val.lower() for w in IGNORE_LITERAL_WORDS):
                        continue
                    masked = (val[:4] + "***") if len(val) > 4 else "***"
                    findings.append(f"  - [{label}] {cur_file}: {masked}")
                    break
    else:
        for label, rx in SECRET_PATTERNS:
            for m in rx.finditer(text):
                val = m.group(1) if m.lastindex else m.group(0)
                if label == "Hardcoded secret literal" and any(w in val.lower() for w in IGNORE_LITERAL_WORDS):
                    continue
                masked = (val[:4] + "***") if len(val) > 4 else "***"
                findings.append(f"  - [{label}] {masked}")
                break

    if findings:
        print("🛑 [secret-check] Найдены потенциальные секреты:", file=sys.stderr)
        for item in findings[:15]:
            print(item, file=sys.stderr)
        return 2
    return 0


def check_secrets(text: str, *, allow_secrets: bool = False, git_diff: bool = False) -> bool:
    """Возвращает True, если можно продолжать, и False, если нужно прервать выполнение."""
    cli_rc = _scan_with_cli(text, git_diff=git_diff)
    rc = cli_rc if cli_rc is not None else _scan_with_regex(text, git_diff=git_diff)

    if rc == 2:
        if allow_secrets:
            print("⚠️  Продолжаю из-за флага --allow-secrets.", file=sys.stderr)
            return True
        print("   Отменено для безопасности. Перезапустите с --allow-secrets при необходимости.", file=sys.stderr)
        return False
    return True
````

## File: src/ai_kit/core/stack.py
````python
from __future__ import annotations

from pathlib import Path
from typing import Literal

StackKind = Literal["android", "python", "generic"]


def detect_stack(repo_root: Path) -> StackKind:
    android_markers = (
        repo_root / "gradlew",
        repo_root / "settings.gradle.kts",
        repo_root / "settings.gradle",
        repo_root / "build.gradle.kts",
        repo_root / "build.gradle",
        repo_root / "app" / "build.gradle.kts",
    )
    if any(p.is_file() for p in android_markers):
        return "android"

    python_markers = (
        repo_root / "pyproject.toml",
        repo_root / "setup.py",
        repo_root / "setup.cfg",
        repo_root / "requirements.txt",
    )
    if any(p.is_file() for p in python_markers):
        return "python"

    return "generic"
````

## File: src/ai_kit/__init__.py
````python

````

## File: tests/test_apply.py
````python
from __future__ import annotations

from pathlib import Path

from ai_kit.commands.apply import apply_patch_text
from ai_kit.core.contracts import is_patch_payload
from ai_kit.core.git_repo import norm_sha8


def test_watch_ignores_outgoing_prompt():
    prompt = "Ты Senior Android.\n\nПравила вывода:\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE"
    assert not is_patch_payload(prompt)


def test_tier1_exact_patch_with_sha(tmp_path: Path):
    target = tmp_path / "Foo.kt"
    target.write_text("fun greet() {\n    println(\"old\")\n}\n", encoding="utf-8")
    sha = norm_sha8(target.read_text(encoding="utf-8"))

    patch = (
        f"FILE: Foo.kt [sha:{sha}]\n"
        "<<<<<<< SEARCH\n"
        '    println("old")\n'
        "=======\n"
        '    println("new")\n'
        ">>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 0
    assert 'println("new")' in target.read_text(encoding="utf-8")


def test_sha_drift_aborts_atomically(tmp_path: Path):
    a = tmp_path / "A.kt"
    b = tmp_path / "B.kt"
    a.write_text("val a = 1\n", encoding="utf-8")
    b.write_text("val b = 1\n", encoding="utf-8")

    patch = (
        "FILE: A.kt\n<<<<<<< SEARCH\nval a = 1\n=======\nval a = 2\n>>>>>>> REPLACE\n"
        "FILE: B.kt [sha:deadbeef]\n<<<<<<< SEARCH\nval b = 1\n=======\nval b = 2\n>>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 1
    assert a.read_text(encoding="utf-8") == "val a = 1\n"
    assert b.read_text(encoding="utf-8") == "val b = 1\n"


def test_tier3_indent_agnostic_reindents_replace(tmp_path: Path):
    target = tmp_path / "Screen.kt"
    target.write_text("class Screen {\n        fun render() {\n            val x = 1\n        }\n}\n", encoding="utf-8")

    patch = (
        "FILE: Screen.kt\n"
        "<<<<<<< SEARCH\n"
        "fun render() {\n"
        "    val x = 1\n"
        "}\n"
        "=======\n"
        "fun render() {\n"
        "    val x = 2\n"
        "}\n"
        ">>>>>>> REPLACE\n"
    )
    rc = apply_patch_text(patch, tmp_path)
    assert rc == 0
    assert "        fun render() {\n            val x = 2\n        }" in target.read_text(encoding="utf-8")


def test_write_protects_existing_outside_ai_dir(tmp_path: Path):
    target = tmp_path / "Main.kt"
    target.write_text("original", encoding="utf-8")

    patch = "WRITE: Main.kt\n<<<<<<< CONTENT\noverwritten\n>>>>>>> END\n"
    assert apply_patch_text(patch, tmp_path) == 1
    assert target.read_text(encoding="utf-8") == "original"
    assert apply_patch_text(patch, tmp_path, force_write=True) == 0
    assert target.read_text(encoding="utf-8") == "overwritten\n"
````

## File: tests/test_cli_io.py
````python
from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

from ai_kit.core import cli_io


def test_estimate_tokens() -> None:
    assert cli_io.estimate_tokens("") == 0
    assert cli_io.estimate_tokens("abcdef") == 2


def test_should_use_stdout(monkeypatch) -> None:
    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.setattr(cli_io.sys.stdout, "isatty", lambda: True)
    assert cli_io.should_use_stdout(False) is False
    assert cli_io.should_use_stdout(True) is True

    monkeypatch.setenv("AI_AGENT", "1")
    assert cli_io.should_use_stdout(False) is True

    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.setattr(cli_io.sys.stdout, "isatty", lambda: False)
    assert cli_io.should_use_stdout(False) is True


def test_emit_output_to_stdout(monkeypatch, capsys) -> None:
    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.setattr(cli_io.sys.stdout, "isatty", lambda: True)

    rc = cli_io.emit_output("hello", to_stdout=True, max_tokens=100)
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == "hello\n"
    assert captured.err == ""

    rc = cli_io.emit_output("hello\n", to_stdout=True, max_tokens=100)
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == "hello\n"


def test_emit_output_clipboard_and_fallback(monkeypatch, capsys) -> None:
    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.setattr(cli_io.sys.stdout, "isatty", lambda: True)

    monkeypatch.setattr(cli_io, "write_clipboard", lambda _text: True)
    rc = cli_io.emit_output("123456", to_stdout=False, max_tokens=100)
    captured = capsys.readouterr()
    assert rc == 0
    assert "Скопировано! (~2 токенов)" in captured.out

    rc = cli_io.emit_output(
        "1234567890",
        to_stdout=False,
        max_tokens=2,
        summary_line="Готово",
        large_hint="Уменьшите выборку.",
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "Готово (~3 токенов)" in captured.out
    assert "Большой контекст: ~3 токенов (лимит 2). Уменьшите выборку." in captured.err

    monkeypatch.setattr(cli_io, "write_clipboard", lambda _text: False)
    rc = cli_io.emit_output("fallback", to_stdout=False, max_tokens=100)
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == "fallback\n"
    assert "Инструмент буфера обмена не найден" in captured.err


def test_pick_with_fzf_guards(monkeypatch) -> None:
    assert cli_io.pick_with_fzf([], prompt="Pick> ") == []

    monkeypatch.setattr(cli_io.shutil, "which", lambda _name: None)
    monkeypatch.setattr(cli_io.sys.stdin, "isatty", lambda: True)
    assert cli_io.pick_with_fzf(["a"], prompt="Pick> ") == []

    monkeypatch.setattr(cli_io.shutil, "which", lambda _name: "/usr/bin/fzf")
    monkeypatch.setattr(cli_io.sys.stdin, "isatty", lambda: False)
    assert cli_io.pick_with_fzf(["a"], prompt="Pick> ") == []


def test_pick_with_fzf_runs_utf8_and_parses_output(monkeypatch) -> None:
    monkeypatch.setattr(cli_io.shutil, "which", lambda _name: "/usr/bin/fzf")
    monkeypatch.setattr(cli_io.sys.stdin, "isatty", lambda: True)

    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["fzf"],
            returncode=0,
            stdout="первый\n\nвторой\n",
        )
    )
    monkeypatch.setattr(cli_io.subprocess, "run", mock_run)

    selected = cli_io.pick_with_fzf(
        ["первый", "второй"],
        prompt="Выбор> ",
        multi=True,
        preview_cmd="cat {}",
        height="50%",
        extra_args=["--ansi"],
    )

    assert selected == ["первый", "второй"]
    mock_run.assert_called_once_with(
        [
            "fzf",
            "--prompt",
            "Выбор> ",
            "--height=50%",
            "--layout=reverse",
            "-m",
            "--preview",
            "cat {}",
            "--ansi",
        ],
        check=False,
        input="первый\nвторой",
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
    )


def test_pick_with_fzf_cancelled(monkeypatch) -> None:
    monkeypatch.setattr(cli_io.shutil, "which", lambda _name: "/usr/bin/fzf")
    monkeypatch.setattr(cli_io.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        cli_io.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["fzf"], returncode=130, stdout=""
        ),
    )
    assert cli_io.pick_with_fzf(["a"], prompt="Pick> ") == []
````

## File: tests/test_diff.py
````python
from __future__ import annotations

import subprocess
from pathlib import Path

from ai_kit.commands.diff import (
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
````

## File: tests/test_gradle.py
````python
from __future__ import annotations

import time
from pathlib import Path

from ai_kit.commands.gradle import main, normalize_path, parse_fresh_junit_xml, trim_stacktrace
from ai_kit.core.android import infer_app_packages


def test_normalize_path_strips_root_and_file_scheme(tmp_path: Path):
    sample = f"e: file://{tmp_path}/app/src/Main.kt:12:5 Unresolved reference"
    assert normalize_path(sample, tmp_path) == "e: app/src/Main.kt:12:5 Unresolved reference"


def test_infer_app_packages_reads_namespace_and_extra(tmp_path: Path):
    app_gradle = tmp_path / "app" / "build.gradle.kts"
    app_gradle.parent.mkdir(parents=True)
    app_gradle.write_text('android { namespace = "com.example.shop.ui" }\n', encoding="utf-8")

    pkgs = infer_app_packages(tmp_path, extra_packages=["org.shared"])
    assert pkgs == ["org.shared", "com.example"]


def test_trim_stacktrace_keeps_app_frames_and_collapses_noise():
    trace = (
        "java.lang.AssertionError: expected 1 but was 2\n"
        + "\tat org.junit.Assert.fail(Assert.java:89)\n"
        + "\tat io.mockk.impl.InternalPlatform.foo(Internal.kt:10)\n"
        + "\tat com.example.MyViewModelTest.load(MyViewModelTest.kt:42)"
    )
    trimmed = trim_stacktrace(trace, ["com.example"])
    assert trimmed[0].startswith("java.lang.AssertionError")
    assert any("framework frames omitted" in line for line in trimmed)
    assert any("MyViewModelTest.kt:42" in line for line in trimmed)


def test_parse_fresh_junit_xml_finds_failures(tmp_path: Path):
    xml_dir = tmp_path / "app" / "build" / "test-results" / "testDebugUnitTest"
    xml_dir.mkdir(parents=True)
    xml_file = xml_dir / "TEST-SampleTest.xml"
    xml_file.write_text(
        """<testsuite name="com.example.SampleTest" tests="1" failures="1">
  <testcase name="brokenTest" classname="com.example.SampleTest">
    <failure message="boom">java.lang.AssertionError: boom
\tat com.example.SampleTest.brokenTest(SampleTest.kt:15)
    </failure>
  </testcase>
</testsuite>""",
        encoding="utf-8",
    )

    failures = parse_fresh_junit_xml(tmp_path, time.time() - 5, ["com.example"])
    assert len(failures) == 1
    assert failures[0]["test"] == "SampleTest.brokenTest"
    assert failures[0]["message"] == "boom"


def test_gradle_missing_wrapper_returns_1_without_crash(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("shutil.which", lambda _name, path=None: None)
    assert main([]) == 1
    assert "не найдены" in capsys.readouterr().err
````

## File: tests/test_test.py
````python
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
````

## File: .gitignore
````
# --- Virtual environments ---
.venv/
venv/
env/
ENV/
.python-version

# --- Python bytecode / caches ---
__pycache__/
*.py[cod]
*$py.class
*.so
*.pyd

# --- Packaging / build ---
build/
dist/
develop-eggs/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
*.egg
MANIFEST

# --- Linters / type checkers / test caches ---
.ruff_cache/
.mypy_cache/
.dmypy.json
dmypy.json
.pytest_cache/
.pyre/
.pytype/
.hypothesis/
.tox/
.nox/
.coverage
.coverage.*
htmlcov/
coverage.xml
*.cover

# --- Jupyter ---
.ipynb_checkpoints/

# --- IDEs / editors ---
.idea/
.vscode/
*.swp
*.swo
*~
.project
.pydevproject

# --- OS files ---
.DS_Store
Thumbs.db

# --- Env / secrets ---
.env
.env.*
!.env.example

# --- Logs / local data ---
*.log
local_settings.py
db.sqlite3
db.sqlite3-journal

# --- uv / poetry / pipenv (если используешь) ---
# uv.lock          # раскомментируй, если НЕ хочешь коммитить lock-файл
# poetry.lock
# Pipfile.lock

# --- Прочее ---
.cache/
.mongodb/
repomix-output.xml
````

## File: src/ai_kit/commands/apply.py
````python
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ai_kit.core.clipboard import notify_user, read_clipboard, write_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import is_outgoing_prompt, is_patch_payload
from ai_kit.core.git_repo import find_repo_root, norm_sha8

TOKEN_RE = re.compile(
    r"(?:^|\n)(?:(FILE|WRITE|NEW_FILE):\s*([^\n]+?)"
    r"|#{1,4}\s*`?([^\s`]+\.[a-zA-Z0-9]+)`?)[ \t]*(?=\n|$)"
    r"|(?:^|\n)<<<<<<< SEARCH\n(.*?)(?<=\n)=======\n(.*?)(?<=\n)>>>>>>> REPLACE(?=\n|$)"
    r"|(?:^|\n)<<<<<<< CONTENT\n(.*?)(?<=\n)>>>>>>> END(?=\n|$)",
    re.DOTALL,
)
SHA_SUFFIX_RE = re.compile(r"\s+\[sha:([0-9a-fA-F]{7,64})\]\s*$")


@dataclass(slots=True)
class PatchOp:
    op_type: str       # "PATCH" | "WRITE" | "ERROR"
    directive: str     # "FILE" | "WRITE" | "NEW_FILE"
    rel_path: str | None
    expected_sha: str | None
    search_block: str
    replace_block: str


@dataclass(slots=True)
class FileState:
    content: str
    orig: str | None
    eol: str
    existed: bool
    written: bool


@dataclass(slots=True)
class AppliedOp:
    idx: int
    kind: str          # "PATCH" | "CREATE" | "OVERWRITE"
    target: Path
    rel: str
    line: int
    tier: str


def parse_patch_ops(text: str) -> list[PatchOp]:
    ops: list[PatchOp] = []
    cur_kind: str | None = None
    cur_file: str | None = None
    cur_sha: str | None = None
    pending_directive = False

    for m in TOKEN_RE.finditer(text):
        if m.group(1):
            if pending_directive:
                ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))
            cur_kind = m.group(1)
            raw_path = m.group(2).strip()
            cur_sha = None
            sm = SHA_SUFFIX_RE.search(raw_path)
            if sm:
                cur_sha = sm.group(1).lower()
                raw_path = raw_path[: sm.start()].strip()
            cur_file = raw_path.strip("`").strip()
            pending_directive = True
        elif m.group(3):
            if pending_directive:
                ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))
            cur_kind = "FILE"
            cur_file = m.group(3).strip("`").strip()
            cur_sha = None
            pending_directive = False
        elif m.group(4) is not None:
            pending_directive = False
            search_block = m.group(4).removesuffix("\n")
            replace_block = m.group(5).removesuffix("\n")
            ops.append(
                PatchOp("PATCH", cur_kind or "FILE", cur_file, cur_sha, search_block, replace_block)
            )
        elif m.group(6) is not None:
            pending_directive = False
            content_block = m.group(6).removesuffix("\n")
            ops.append(
                PatchOp("WRITE", cur_kind or "", cur_file, cur_sha, "", content_block)
            )

    if pending_directive:
        ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))

    return ops


def _first_diff_offset(search_s: str, replace_s: str) -> int:
    s_lines = search_s.splitlines()
    r_lines = replace_s.splitlines()
    for idx in range(min(len(s_lines), len(r_lines))):
        if s_lines[idx] != r_lines[idx]:
            return idx
    return min(len(s_lines), len(r_lines))


def _format_link(target: Path, line_no: int, *, is_jetbrains: bool) -> str:
    label = f"{target.name}:{line_no}"
    if is_jetbrains or not sys.stdout.isatty():
        return label
    return f"\033]8;;{target.as_uri()}\033\\{label}\033]8;;\033\\"


def _leading_ws(s: str) -> str:
    return s[: len(s) - len(s.lstrip(" \t"))]


def find_indent_agnostic_match(
    content: str, search_block: str
) -> tuple[tuple[int, int, str, str] | None, int]:
    c_lines = content.splitlines(keepends=True)
    s_lines = search_block.splitlines()
    s_non_empty = [line for line in s_lines if line.strip()]
    if not s_non_empty or len(s_lines) > len(c_lines):
        return None, 0

    s_base_ws = min((_leading_ws(line) for line in s_non_empty), key=len)
    s_base_len = len(s_base_ws)
    s_norm = [("" if not line.strip() else line[s_base_len:].rstrip()) for line in s_lines]

    matches: list[tuple[int, str]] = []
    n = len(s_lines)
    for start in range(len(c_lines) - n + 1):
        window = c_lines[start : start + n]
        w_non_empty = [line.rstrip("\r\n") for line in window if line.strip()]
        if len(w_non_empty) != len(s_non_empty):
            continue
        w_base_ws = min((_leading_ws(line) for line in w_non_empty), key=len)
        w_base_len = len(w_base_ws)
        ok = True
        for wl, sn in zip(window, s_norm):
            w_stripped = wl.rstrip("\r\n")
            if not w_stripped.strip():
                if sn != "":
                    ok = False
                    break
            elif w_stripped[w_base_len:].rstrip() != sn:
                ok = False
                break
        if ok:
            matches.append((start, w_base_ws))
            if len(matches) > 1:
                break

    if len(matches) != 1:
        return None, len(matches)

    start, w_base_ws = matches[0]
    return (start, n, s_base_ws, w_base_ws), 1


def reindent_replace(replace_block: str, s_base_ws: str, w_base_ws: str) -> str:
    if replace_block == "":
        return ""
    s_len, w_len = len(s_base_ws), len(w_base_ws)
    out: list[str] = []
    for line in replace_block.splitlines():
        if not line.strip():
            out.append("")
        elif w_len >= s_len:
            delta_ws = w_base_ws[: w_len - s_len] if s_len > 0 else w_base_ws
            out.append(delta_ws + line)
        else:
            drop = min(s_len - w_len, len(_leading_ws(line)))
            out.append(line[drop:])
    return "\n".join(out)


def _load_target(file_states: dict[Path, FileState], target: Path) -> FileState:
    if target not in file_states:
        raw_str = target.read_bytes().decode("utf-8")
        eol = "\r\n" if "\r\n" in raw_str else "\n"
        norm = raw_str.replace("\r\n", "\n")
        file_states[target] = FileState(
            content=norm, orig=norm, eol=eol, existed=True, written=False
        )
    return file_states[target]


def apply_patch_text(
    patch_text: str,
    repo_root: Path,
    *,
    dry_run: bool = False,
    partial: bool = False,
    force_write: bool = False,
    ignore_sha: bool = False,
    mode: str = "once",
) -> int:
    text = patch_text.replace("\r\n", "\n")

    if is_outgoing_prompt(text):
        if mode == "once":
            print("ℹ️  В буфере сейчас промпт от ai-*, а не патч от AI.", file=sys.stderr)
        return 2

    ops = parse_patch_ops(text)
    if not ops:
        print("❌ Блоки FILE/SEARCH/REPLACE или WRITE/CONTENT не найдены.", file=sys.stderr)
        return 1

    file_states: dict[Path, FileState] = {}
    sha_checked: set[Path] = set()
    applied_ops: list[AppliedOp] = []
    applied, failed = 0, 0

    for i, op in enumerate(ops, 1):
        if op.op_type == "ERROR":
            print(
                f"❌ [{i}] После {op.directive}: {op.rel_path or ''} "
                "не найден блок SEARCH/REPLACE или CONTENT",
                file=sys.stderr,
            )
            failed += 1
            continue

        if not op.rel_path:
            print(f"❌ [{i}] Не указан FILE: / WRITE: перед блоком", file=sys.stderr)
            failed += 1
            continue

        target = (repo_root / op.rel_path).resolve()
        try:
            rel_norm = target.relative_to(repo_root)
        except ValueError:
            print(f"⚠️  [{i}] Путь вне репозитория: {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        if op.op_type == "WRITE":
            if op.directive not in ("WRITE", "NEW_FILE"):
                print(
                    f"❌ [{i}] Для блока CONTENT требуется явная директива WRITE: или NEW_FILE: ({op.rel_path})",
                    file=sys.stderr,
                )
                failed += 1
                continue

            is_ai_doc = len(rel_norm.parts) >= 1 and rel_norm.parts[0] == ".ai"
            existed_on_disk = target.exists()
            if existed_on_disk and not is_ai_doc and not force_write:
                print(
                    f"❌ [{i}] Файл уже существует: {op.rel_path} "
                    "(для перезаписи вне .ai/ используйте --force-write или SEARCH/REPLACE)",
                    file=sys.stderr,
                )
                failed += 1
                continue

            new_body = op.replace_block + ("\n" if op.replace_block else "")
            if target in file_states:
                file_states[target].content = new_body
            else:
                orig_norm: str | None = None
                eol = "\n"
                if existed_on_disk:
                    raw_str = target.read_bytes().decode("utf-8")
                    eol = "\r\n" if "\r\n" in raw_str else "\n"
                    orig_norm = raw_str.replace("\r\n", "\n")
                file_states[target] = FileState(
                    content=new_body, orig=orig_norm, eol=eol, existed=existed_on_disk, written=True
                )

            applied_ops.append(
                AppliedOp(
                    idx=i,
                    kind="OVERWRITE" if existed_on_disk else "CREATE",
                    target=target,
                    rel=str(rel_norm),
                    line=1,
                    tier="WRITE",
                )
            )
            applied += 1
            continue

        # PATCH
        if target not in file_states and not target.exists():
            print(f"❌ [{i}] Файл не найден: {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        st = _load_target(file_states, target)

        if op.expected_sha and not ignore_sha and target not in sha_checked and st.orig is not None:
            actual_sha = norm_sha8(st.orig)
            if not actual_sha.startswith(op.expected_sha):
                print(
                    f"❌ [{i}] Дрейф файла {op.rel_path}: ожидался sha:{op.expected_sha}, "
                    f"на диске sha:{actual_sha} (обход: --ignore-sha)",
                    file=sys.stderr,
                )
                failed += 1
                continue
            sha_checked.add(target)

        if not op.search_block:
            print(f"❌ [{i}] Пустой SEARCH-блок для {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        content = st.content
        tier = "T1"
        count = content.count(op.search_block)
        start_line = 1

        if count == 1:
            match_idx = content.index(op.search_block)
            start_line = content[:match_idx].count("\n") + 1
            if op.replace_block == "" and (op.search_block + "\n") in content:
                new_content = content.replace(op.search_block + "\n", "", 1)
            else:
                new_content = content.replace(op.search_block, op.replace_block, 1)
        elif count > 1:
            print(
                f"❌ [{i}] Найдено {count} совпадений в {op.rel_path} — нужен больший контекст",
                file=sys.stderr,
            )
            failed += 1
            continue
        else:
            norm_content = "\n".join(line.rstrip() for line in content.splitlines())
            norm_search = "\n".join(line.rstrip() for line in op.search_block.splitlines())
            t2_count = norm_content.count(norm_search)

            if t2_count == 1:
                tier = "T2"
                idx = norm_content.index(norm_search)
                line_start = norm_content[:idx].count("\n")
                start_line = line_start + 1
                line_count = norm_search.count("\n") + 1
                lines = content.splitlines(keepends=True)
                sep = "\n" if lines and lines[0].endswith("\n") else ""
                if op.replace_block == "":
                    new_content = "".join(lines[:line_start]) + "".join(lines[line_start + line_count :])
                else:
                    new_content = (
                        "".join(lines[:line_start])
                        + op.replace_block
                        + sep
                        + "".join(lines[line_start + line_count :])
                    )
            elif t2_count > 1:
                print(
                    f"❌ [{i}] Найдено {t2_count} совпадений (без trailing whitespace) в {op.rel_path}",
                    file=sys.stderr,
                )
                failed += 1
                continue
            else:
                match, t3_count = find_indent_agnostic_match(content, op.search_block)
                if t3_count == 1 and match is not None:
                    tier = "T3-indent"
                    line_start, line_count, s_base_ws, w_base_ws = match
                    start_line = line_start + 1
                    adj_replace = reindent_replace(op.replace_block, s_base_ws, w_base_ws)
                    lines = content.splitlines(keepends=True)
                    sep = "\n" if lines and lines[0].endswith("\n") else ""
                    if adj_replace == "":
                        new_content = "".join(lines[:line_start]) + "".join(lines[line_start + line_count :])
                    else:
                        new_content = (
                            "".join(lines[:line_start])
                            + adj_replace
                            + sep
                            + "".join(lines[line_start + line_count :])
                        )
                elif t3_count > 1:
                    print(
                        f"❌ [{i}] Найдено >1 совпадений (indent-agnostic) в {op.rel_path}",
                        file=sys.stderr,
                    )
                    failed += 1
                    continue
                else:
                    print(f"❌ [{i}] SEARCH-блок не найден в {op.rel_path}", file=sys.stderr)
                    failed += 1
                    continue

        target_line = start_line + _first_diff_offset(op.search_block, op.replace_block)
        line_delta = len(new_content.splitlines()) - len(content.splitlines())
        for prev in applied_ops:
            if prev.target == target and prev.line > start_line:
                prev.line += line_delta

        st.content = new_content
        applied_ops.append(
            AppliedOp(idx=i, kind="PATCH", target=target, rel=str(rel_norm), line=target_line, tier=tier)
        )
        applied += 1

    if failed > 0 and not partial:
        print(
            f"🛑 Атомарный откат: ошибок {failed}, ни один файл не изменён (для частичного применения: --partial).",
            file=sys.stderr,
        )
        return 1

    if applied == 0:
        print(f"Итого: применено 0, ошибок {failed}.", file=sys.stderr)
        return 1

    if dry_run:
        for h in applied_ops:
            tier_tag = f" ({h.tier})" if h.tier not in ("T1", "WRITE") else ""
            print(f"🔎 [{h.idx}] Dry-run OK [{h.kind}]: {h.rel}:{h.line}{tier_tag}")
        print(f"Итого (dry-run): валидно {applied}, ошибок {failed}.")
        return 0 if failed == 0 else 1

    for target, st in file_states.items():
        if st.orig is not None and st.content == st.orig:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        out_text = st.content.replace("\n", st.eol) if st.eol == "\r\n" else st.content
        target.write_bytes(out_text.encode("utf-8"))

    is_jetbrains = os.environ.get("TERMINAL_EMULATOR") == "JetBrains-JediTerm"
    grouped: OrderedDict[Path, list[AppliedOp]] = OrderedDict()
    for h in applied_ops:
        grouped.setdefault(h.target, []).append(h)

    for target, items in grouped.items():
        print(f"📄 {items[0].rel}")
        for h in items:
            link = _format_link(target, h.line, is_jetbrains=is_jetbrains)
            if h.kind == "CREATE":
                print(f"   🆕 [{h.idx}] создан {link}")
            elif h.kind == "OVERWRITE":
                print(f"   🔄 [{h.idx}] перезаписан {link}")
            else:
                note = f"  ({h.tier})" if h.tier != "T1" else ""
                print(f"   ✅ [{h.idx}] {link}{note}")

    print(f"Итого: применено {applied}, ошибок {failed}.")
    _print_diff_summary(repo_root, file_states)
    return 0 if failed == 0 else 1


def _print_diff_summary(repo_root: Path, file_states: dict[Path, FileState]) -> None:
    print("\n--- Конкретные правки AI ---")
    for target, st in file_states.items():
        rel = target.relative_to(repo_root)
        if st.orig is None:
            lines = st.content.splitlines()
            print(f"\033[1m+++ new/{rel} ({len(lines)} строк)\033[0m")
            for ln in lines[:40]:
                sys.stdout.write(f"\033[32m+{ln}\033[0m\n")
            if len(lines) > 40:
                print(f"\033[36m... ещё {len(lines) - 40} строк\033[0m")
            continue

        if st.content == st.orig:
            continue

        diff_lines = list(
            difflib.unified_diff(
                st.orig.splitlines(keepends=True),
                st.content.splitlines(keepends=True),
                fromfile=f"before/{rel}",
                tofile=f"after/{rel}",
                n=2,
            )
        )
        for line in diff_lines:
            if line.startswith(("+++", "---")):
                sys.stdout.write(f"\033[1m{line}\033[0m")
            elif line.startswith("@@"):
                sys.stdout.write(f"\033[36m{line}\033[0m")
            elif line.startswith("+"):
                sys.stdout.write(f"\033[32m{line}\033[0m")
            elif line.startswith("-"):
                sys.stdout.write(f"\033[31m{line}\033[0m")
            else:
                sys.stdout.write(line)
        if diff_lines and not diff_lines[-1].endswith("\n"):
            sys.stdout.write("\n")


def run_verify(repo_root: Path, verify_cmd: str | None) -> int:
    gradlew = repo_root / "gradlew"
    commands: list[tuple[str, list[str]]] = []

    if verify_cmd:
        commands.append((verify_cmd, ["bash", "-c", verify_cmd]))
    elif gradlew.is_file() and shutil.which("ai-gradle"):
        commands.append((
            "ai-gradle ktlintCheck detekt --continue",
            ["ai-gradle", "ktlintCheck", "detekt", "--continue"],
        ))
    elif gradlew.is_file():
        if shutil.which("rtk"):
            commands.append((
                "rtk ./gradlew --console=plain ktlintCheck detekt --continue",
                ["rtk", str(gradlew), "--console=plain", "ktlintCheck", "detekt", "--continue"],
            ))
        else:
            commands.append((
                "./gradlew --console=plain ktlintCheck detekt --continue",
                [str(gradlew), "--console=plain", "ktlintCheck", "detekt", "--continue"],
            ))
    elif (repo_root / "pyproject.toml").is_file():
        pytest_bin = repo_root / ".venv" / "bin" / "pytest"
        ruff_bin = repo_root / ".venv" / "bin" / "ruff"
        pytest_exe = str(pytest_bin) if pytest_bin.is_file() else shutil.which("pytest")
        ruff_exe = str(ruff_bin) if ruff_bin.is_file() else shutil.which("ruff")
        if pytest_exe:
            commands.append(("pytest -q", [pytest_exe, "-q"]))
        if ruff_exe:
            commands.append(("ruff check .", [ruff_exe, "check", "."]))

    if not commands:
        print("ℹ️  --verify: команды проверки не найдены (gradlew / pyproject.toml / --verify-cmd).")
        return 0

    for cmd_label, cmd in commands:
        print(f"🔍 Проверяю: {cmd_label}")
        res = subprocess.run(
            cmd,
            check=False,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if res.returncode != 0:
            short_err = "\n".join(res.stdout.splitlines()[-45:])
            print(f"❌ Verify упал (exit {res.returncode}):", file=sys.stderr)
            print(short_err, file=sys.stderr)

            feedback = (
                f"После применения патча проверка `{cmd_label}` упала (exit {res.returncode}).\n"
                f"Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE (или WRITE):\n"
                f"```text\n{short_err}\n```\n"
            )
            write_clipboard(feedback)
            print("📋 Сжатый лог ошибки скопирован в буфер — вставьте в чат (Ctrl+V).", file=sys.stderr)
            return res.returncode

    print("✅ Verify: OK")
    return 0


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _watch_loop(repo_root: Path, args: argparse.Namespace, verify_cmd: str | None) -> int:
    init_clip = read_clipboard()
    last_hash = _hash_text(init_clip)
    print(f"👀 [ai-apply --watch] Репозиторий: {repo_root}")
    if args.verify:
        print("   🔍 Автопроверка (--verify) включена.")
    if is_patch_payload(init_clip):
        print("ℹ️  В буфере уже есть патч! Нажмите Copy в браузере ещё раз или выполните 'ai-apply' разово.")
    print("   Жду новый патч/файл в буфере обмена (Ctrl+C для выхода)...")

    try:
        while True:
            clip = read_clipboard()
            cur_hash = _hash_text(clip)
            if cur_hash != last_hash:
                last_hash = cur_hash
                if is_patch_payload(clip):
                    print(f"\n📥 Патч обнаружен ({time.strftime('%H:%M:%S')}):")
                    rc = apply_patch_text(
                        clip,
                        repo_root,
                        dry_run=args.dry_run,
                        partial=args.partial,
                        force_write=args.force_write,
                        ignore_sha=args.ignore_sha,
                        mode="watch",
                    )
                    if rc == 0:
                        if not args.dry_run and args.verify:
                            if run_verify(repo_root, verify_cmd) == 0:
                                notify_user("ai-apply ✅", f"Фиксы применены и проверены ({repo_root.name})")
                            else:
                                last_hash = _hash_text(read_clipboard())
                                notify_user("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")
                        else:
                            notify_user("ai-apply ✅", f"Фиксы применены в {repo_root.name}")
                    else:
                        notify_user("ai-apply ⚠️", "Патч отклонён — проверь терминал")
                    print("\n👀 Жду следующий патч...")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n👋 Watch остановлен.")
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-apply", description="Apply AI SEARCH/REPLACE & WRITE patches")
    p.add_argument("-w", "--watch", action="store_true", help="Watch clipboard and apply patches automatically")
    p.add_argument("-n", "--dry-run", action="store_true", help="Validate and preview without writing files")
    p.add_argument("--partial", action="store_true", help="Apply valid hunks even if some hunks fail")
    p.add_argument("--force-write", action="store_true", help="Allow WRITE: to overwrite existing files outside .ai/")
    p.add_argument("--ignore-sha", action="store_true", help="Ignore [sha:...] drift checks on FILE: headers")
    p.add_argument("--verify", action="store_true", help="Run verification after applying (ai-gradle / gradlew / pytest)")
    p.add_argument("--verify-cmd", default="", help="Custom shell command for --verify")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_cmd:
        args.verify = True

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    verify_cmd = args.verify_cmd or cfg.verify_cmd

    if args.watch:
        return _watch_loop(repo_root, args, verify_cmd)

    payload = sys.stdin.read() if not sys.stdin.isatty() else read_clipboard()
    rc = apply_patch_text(
        payload,
        repo_root,
        dry_run=args.dry_run,
        partial=args.partial,
        force_write=args.force_write,
        ignore_sha=args.ignore_sha,
        mode="once",
    )
    if rc == 0 and not args.dry_run and args.verify:
        rc = run_verify(repo_root, verify_cmd)
    return rc


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/commands/ctx.py
````python
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output, pick_with_fzf
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import find_repo_root, format_sha_block, git_ls_files
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

MODES = ("map", "plan", "code", "test", "audit")
FZF_PREVIEW = 'bat --style=numbers --color=always --line-range :120 {} 2>/dev/null || sed -n "1,120p" {}'

PLAN_WRITE_EXAMPLE = "\n".join([
    "WRITE" + ": .ai/current-task.md",
    "<<<<<<< " + "CONTENT",
    "# Задача: ...",
    "",
    "## Цель",
    "...",
    "",
    "## Ограничения и edge-cases",
    "- ...",
    "",
    "## Шаги (вертикальные срезы)",
    "1. ...",
    "2. ...",
    ">>>>>>> " + "END",
])


def builtin_prompt(mode: str, stack: StackKind = "android") -> str:
    if stack == "python":
        architect = "Ты Senior Python-архитектор (Python 3.11+, CLI, stdlib, pytest, ruff)."
        developer = "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff)."
        plan_edges = "пустой ввод, кодировки, Windows/CRLF, пути вне корня, отсутствие внешних CLI-утилит"
        code_checks = "Учитывай обработку ошибок, кросс-платформенность путей/подпроцессов, типы и совместимость CLI-флагов."
        test_sample_path = "путь/от/корня/репозитория/tests/test_foo.py"
        lint_name = "ruff/mypy"
        audit_focus = [
            "  1. Логические баги, гонки, утечки ресурсов/файловых дескрипторов, зависания subprocess.",
            "  2. Граничные случаи: пустой stdin, невалидный UTF-8, пути с пробелами, traversal за пределы корня.",
            "  3. Безопасность: shell=True / инъекции в команды, утечки секретов, несоответствие контрактов CLI.",
        ]
    elif stack == "generic":
        architect = "Ты Senior software architect."
        developer = "Ты Senior software engineer."
        plan_edges = "граничные случаи, совместимость, обработка ошибок, производительность"
        code_checks = "Учитывай обработку ошибок, граничные случаи, читаемость и обратную совместимость."
        test_sample_path = "путь/от/корня/репозитория/tests/test_foo"
        lint_name = "линтер"
        audit_focus = [
            "  1. Логические баги, гонки, утечки ресурсов и граничные случаи.",
            "  2. Безопасность, обработка ошибок и несоответствие контрактов.",
            "  3. Архитектурные узкие места и регрессии.",
        ]
    else:
        architect = "Ты Senior Android-архитектор (Kotlin, Jetpack Compose, Coroutines)."
        developer = "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines)."
        plan_edges = "rotation / process death / offline / minSdk / ошибки сети"
        code_checks = "Учитывай Coroutines/Lifecycle (CancellationException, Main-safety, lifecycle-aware Flow), стабильность Compose-состояния и minSdk."
        test_sample_path = "путь/от/корня/репозитория/src/test/.../FooTest.kt"
        lint_name = "ktlint/detekt"
        audit_focus = [
            "  1. Утечки памяти / CoroutineScope / CancellationException / race conditions / process death.",
            "  2. Jetpack Compose: лишние рекомпозиции, нестабильные параметры/лямбды, сайд-эффекты вне *Effect.",
            "  3. Безопасность и конфиг: exported-компоненты, секреты, небезопасные WebView/Intent, ошибки Gradle / ProGuard / minSdk.",
        ]

    if mode == "map":
        return "\n".join([
            f"{architect} Проанализируй код ниже.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- КОД И ПАТЧИ НЕ ПИШИ.",
            "- Опиши кратко и по фактам (без воды):",
            "  1. Точки входа и основные компоненты / слои.",
            "  2. Поток данных и управление состоянием.",
            "  3. Ключевые контракты, связки и зависимости.",
            "  4. Ограничения, скрытые риски или неочевидные места («куда смотреть, если нужно поменять X»).",
            "- Ссылайся на конкретные пути файлов и имена классов/функций. Не додумывай то, чего нет в контексте (лучше явно отметь, какие файлы нужно добрать).",
        ])

    if mode == "plan":
        return "\n".join([
            f"{architect} Помоги спроектировать изменение/фичу на основе кода ниже.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- КОД И ПАТЧИ НА ЭТОМ ЭТАПЕ НЕ ПИШИ.",
            "- Сначала перечисли ключевые факты о текущем коде (только то, что реально видно в контексте).",
            f"- Затем задай до 5 конкретных уточняющих вопросов (архитектура, краевые случаи: {plan_edges}).",
            '- Когда пользователь ответит и напишет "save", выдай ТОЛЬКО компактное ТЗ и вертикальные шаги реализации внутри ОДНОГО блока ```text в формате:',
            PLAN_WRITE_EXAMPLE,
        ])

    if mode == "code":
        return "\n".join([
            f"{developer} Реализуй запрошенную задачу строго по контексту и блоку «Текущая задача» (если он приложен).",
            "",
            PROMPT_OUTPUT_MARKER,
            "- Не переписывай файлы целиком без необходимости; соблюдай существующий стиль и архитектуру проекта.",
            f"- {code_checks}",
            "- Выдай ТОЛЬКО правки (без длинных вступлений) строго внутри ОДНОГО markdown-блока ```text:",
            "  - Для изменения существующих файлов (поле [sha:...] копируй, только если оно указано в метаданных):",
            PATCH_BLOCK_INSTRUCTIONS,
            "  - Для создания НОВЫХ файлов:",
            WRITE_BLOCK_INSTRUCTIONS,
            "- Если для безопасной реализации не хватает файла или типа — не угадывай, а перечисли, какие именно файлы добавить в контекст.",
        ])

    if mode == "test":
        write_test_ex = WRITE_BLOCK_INSTRUCTIONS.replace("путь/от/корня/репозитория", test_sample_path).replace(
            "полное содержимое нового файла", "полное содержимое файла"
        )
        patch_test_ex = PATCH_BLOCK_INSTRUCTIONS.replace("путь/от/корня/репозитория", test_sample_path).replace(
            "точный уникальный фрагмент старого кода", "точный уникальный фрагмент"
        )
        return "\n".join([
            f"{developer} Напиши надёжные unit-тесты для целевого кода, строго повторяя стиль, фреймворки и конвенции соседних тестов из контекста.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- Проверяй реальное поведение: happy path, граничные случаи, ошибки и переходы состояния. Не пиши тавтологичные тесты ради покрытия.",
            "- Не меняй продакшен-код без явной просьбы.",
            "- Выдай ТОЛЬКО файлы тестов внутри ОДНОГО markdown-блока ```text:",
            "  - Для нового тестового файла:",
            write_test_ex,
            "  - Для дополнения существующего теста:",
            patch_test_ex,
        ])

    # audit
    return "\n".join([
        f"{developer} Проведи аудит безопасности, производительности и надёжности кода ниже.",
        "",
        PROMPT_OUTPUT_MARKER,
        f"- НЕ комментируй форматирование, отступы, порядок импортов и вкусовщину (это проверяет {lint_name}).",
        "- Confidence Gate: указывай проблему ТОЛЬКО если уверен (80%+) и есть конкретный сценарий отказа/утечки/просадки.",
        "- Фокус:",
        *audit_focus,
        "- Формат: #N [CRITICAL|HIGH|MEDIUM] path:symbol + сценарий отказа и краткое решение.",
        '- Патчи НЕ пиши до команды "fix ..." (по ней выдай только FILE:/SEARCH/REPLACE внутри одного блока ```text).',
    ])


def _extract_logs_count(raw_args: list[str]) -> tuple[list[str], bool, int]:
    """Handle optional integer argument after --logs without swallowing directory paths."""
    cleaned: list[str] = []
    include_logs = False
    logs_count = 15
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--logs":
            include_logs = True
            if i + 1 < len(raw_args) and raw_args[i + 1].isdigit():
                logs_count = int(raw_args[i + 1])
                i += 1
        elif a.startswith("--logs="):
            include_logs = True
            val = a.split("=", 1)[1]
            if not val.isdigit():
                raise ValueError(f"Некорректное значение --logs: {val}")
            logs_count = int(val)
        else:
            cleaned.append(a)
        i += 1
    return cleaned, include_logs, logs_count


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-ctx",
        description="Pack repository context via repomix with mode prompts and secret checks",
    )
    p.add_argument("-t", "--task", default="", help="Task/question appended at the end")
    p.add_argument("--compress", action="store_true", help="Force Tree-sitter compression (repomix --compress)")
    p.add_argument("--full", action="store_true", help="Disable compression (full file contents)")
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument("--diff", action="store_true", help="Include working tree git diff")
    p.add_argument("--line-numbers", action="store_true", help="Show line numbers in packed files")
    p.add_argument("--doc", action="append", default=[], dest="doc_libs", help="Fetch docs via ctx7 CLI (repeatable)")
    p.add_argument("--doc-query", default="", help="Custom query for --doc")
    p.add_argument("--tree", action="store_true", help="Show token count tree (threshold 100) and exit")
    p.add_argument("--init-prompts", action="store_true", help="Dump built-in prompts into ~/.ai/prompts/")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags packed code")
    p.add_argument("--no-prompt", action="store_true", help="Pack context without mode instructions")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("targets", nargs="*", help="[map|plan|code|test|audit] [paths...]")
    return p


def _collect_files_for_sha(repo_root: Path, paths: list[str], limit: int = 30) -> list[str]:
    collected: list[str] = []
    for raw in paths:
        p = Path(raw)
        cand = p if p.is_absolute() else (Path.cwd() / p)
        if cand.is_file():
            try:
                collected.append(cand.resolve().relative_to(repo_root).as_posix())
            except ValueError:
                pass
        elif cand.is_dir():
            try:
                rel_dir = cand.resolve().relative_to(repo_root).as_posix()
            except ValueError:
                continue
            tracked = git_ls_files(repo_root, ["--" if rel_dir == "." else rel_dir]) if rel_dir != "." else git_ls_files(repo_root)
            if tracked:
                for tf in tracked:
                    collected.append(tf)
                    if len(collected) > limit:
                        return collected
            else:
                for fp in cand.rglob("*"):
                    if fp.is_file() and ".git" not in fp.parts:
                        try:
                            collected.append(fp.resolve().relative_to(repo_root).as_posix())
                        except (ValueError, OSError):
                            continue
                        if len(collected) > limit:
                            return collected
        if len(collected) > limit:
            return collected
    return list(dict.fromkeys(collected))


def _walk_fallback_files(cwd: Path) -> list[str]:
    skip = {".git", "build", ".gradle", ".venv", "venv", "__pycache__", "node_modules"}
    items: list[str] = []
    for root_dir, dirnames, filenames in os.walk(cwd):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for fn in sorted(filenames):
            rel = (Path(root_dir) / fn).relative_to(cwd).as_posix()
            items.append(rel)
    return items


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not raw_args:
        parser.print_help()
        return 0

    try:
        cleaned_args, include_logs, logs_count = _extract_logs_count(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    args = parser.parse_intermixed_args(cleaned_args)
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    git_root = find_repo_root(require_git=True)
    repo_root = git_root or Path.cwd().resolve()
    stack = detect_stack(repo_root)

    if args.init_prompts:
        pdir = Path.home() / ".ai" / "prompts"
        pdir.mkdir(parents=True, exist_ok=True)
        for m in MODES:
            dest = pdir / f"{m}.md"
            if dest.exists():
                print(f"ℹ️  Пропускаю (уже существует): {dest}")
            else:
                dest.write_text(builtin_prompt(m, stack) + "\n", encoding="utf-8")
                print(f"✅ Создан: {dest}")
        return 0

    mode = ""
    paths = list(args.targets)
    if paths and paths[0] in MODES:
        mode = paths.pop(0)

    if not args.tree and not mode:
        print("❌ Укажите режим: map | plan | code | test | audit (или --tree / --init-prompts).", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return 1

    repomix_bin = shutil.which("repomix")
    if not repomix_bin:
        print("❌ repomix не найден. Установите: npm install -g repomix", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens_ctx

    use_stdin_mode = False
    stdin_file_list: list[str] = []

    if not paths:
        if not sys.stdin.isatty():
            cwd = Path.cwd()
            resolved_root = repo_root.resolve()
            raw_stdin = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
            if not raw_stdin:
                print("⚠️  Из stdin не передано ни одного пути.", file=sys.stderr)
                return 1
            for raw_p in raw_stdin:
                p = Path(raw_p)
                if p.is_absolute():
                    try:
                        rp = p.resolve()
                        stdin_file_list.append(
                            rp.relative_to(resolved_root).as_posix()
                            if rp.is_relative_to(resolved_root)
                            else str(rp)
                        )
                    except OSError:
                        stdin_file_list.append(raw_p)
                else:
                    chosen: str | None = None
                    for cand in (cwd / p, repo_root / p):
                        try:
                            rc = cand.resolve()
                            if rc.exists():
                                chosen = (
                                    rc.relative_to(resolved_root).as_posix()
                                    if rc.is_relative_to(resolved_root)
                                    else str(rc)
                                )
                                break
                        except OSError:
                            continue
                    stdin_file_list.append(chosen if chosen is not None else raw_p)
            stdin_file_list = list(dict.fromkeys(stdin_file_list))
            use_stdin_mode = True
        elif args.tree:
            paths = ["."]
        elif shutil.which("fzf") and sys.stdin.isatty():
            pool = git_ls_files(git_root) if git_root else _walk_fallback_files(repo_root)
            prev_cwd = Path.cwd()
            try:
                if prev_cwd != repo_root:
                    os.chdir(repo_root)
                picked = pick_with_fzf(
                    pool,
                    prompt=f"ai-ctx ({mode})> ",
                    multi=True,
                    preview_cmd=FZF_PREVIEW,
                    height="75%",
                )
            finally:
                if Path.cwd() != prev_cwd:
                    os.chdir(prev_cwd)
            if not picked:
                print("ℹ️  Выбор отменён.", file=sys.stderr)
                return 0
            stdin_file_list = picked
            use_stdin_mode = True
        else:
            print("❌ Не указаны пути (и fzf не установлен для интерактивного выбора).", file=sys.stderr)
            print(f"   Пример: ai-ctx {mode} src/   или   rg -l Foo | ai-ctx {mode}", file=sys.stderr)
            return 1

    ignore_pattern = get_repomix_ignores(stack, cfg.extra_excludes)
    repomix_args = ["--style", "markdown", "--ignore", ignore_pattern]

    if args.tree:
        if use_stdin_mode:
            res = subprocess.run(
                [repomix_bin, "--stdin", *repomix_args, "--token-count-tree", "100"],
                check=False,
                cwd=str(repo_root),
                input="\n".join(stdin_file_list) + "\n",
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        else:
            res = subprocess.run(
                [repomix_bin, *repomix_args, "--token-count-tree", "100", *paths],
                check=False,
            )
        return res.returncode

    do_compress = mode in ("map", "plan")
    if args.compress:
        do_compress = True
    if args.full:
        do_compress = False

    if do_compress:
        repomix_args.append("--compress")
    if args.diff:
        repomix_args.append("--include-diffs")
    if include_logs:
        repomix_args.extend(["--include-logs", "--include-logs-count", str(logs_count)])
    if args.line_numbers:
        repomix_args.append("--output-show-line-numbers")

    if not use_stdin_mode:
        for p in paths:
            if not Path(p).exists():
                print(f"❌ Путь не найден: {p}", file=sys.stderr)
                return 1

        # repomix принимает позиционно только директории.
        # Раскрываем смешанные пути (файлы + директории) в единый список файлов
        # и отдаём через --stdin.
        resolved_root = repo_root.resolve()
        expanded: list[str] = []
        for raw in paths:
            pp = Path(raw)
            cand = pp if pp.is_absolute() else (Path.cwd() / pp)
            try:
                rc = cand.resolve()
            except OSError:
                print(f"❌ Не удалось разрешить путь: {raw}", file=sys.stderr)
                return 1

            if rc.is_file():
                try:
                    expanded.append(rc.relative_to(resolved_root).as_posix())
                except ValueError:
                    expanded.append(str(rc))
            elif rc.is_dir():
                try:
                    rel_dir = rc.relative_to(resolved_root).as_posix()
                except ValueError:
                    rel_dir = "."
                tracked = (
                    git_ls_files(repo_root, ["--", rel_dir])
                    if rel_dir != "."
                    else git_ls_files(repo_root)
                )
                if tracked:
                    expanded.extend(tracked)
                else:
                    for fp in rc.rglob("*"):
                        if fp.is_file() and ".git" not in fp.parts:
                            try:
                                expanded.append(fp.resolve().relative_to(resolved_root).as_posix())
                            except (ValueError, OSError):
                                continue
            else:
                print(f"❌ Путь не найден: {raw}", file=sys.stderr)
                return 1

        stdin_file_list = list(dict.fromkeys(expanded))
        if not stdin_file_list:
            print("⚠️  Не найдено ни одного файла для упаковки.", file=sys.stderr)
            return 1
        use_stdin_mode = True

    if use_stdin_mode:
        rm_res = subprocess.run(
            [repomix_bin, "--stdin", "--stdout", *repomix_args],
            check=False,
            cwd=str(repo_root),
            input="\n".join(stdin_file_list) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    else:
        rm_res = subprocess.run(
            [repomix_bin, "--stdout", *repomix_args, *paths],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    packed = rm_res.stdout.rstrip("\n")
    if rm_res.returncode != 0 or not packed:
        err = rm_res.stderr.strip()
        if err:
            print(err, file=sys.stderr)
        print(f"❌ repomix завершился с ошибкой (код {rm_res.returncode}).", file=sys.stderr)
        return 1

    if not check_secrets(packed, allow_secrets=args.allow_secrets):
        return 2

    docs_block = ""
    if args.doc_libs:
        ctx7_bin = shutil.which("ctx7")
        if not ctx7_bin:
            print("⚠️  ctx7 не найден (npm install -g ctx7) — пропускаю --doc.", file=sys.stderr)
        else:
            q = args.doc_query or args.task or "API usage and examples"
            ctx_args = [ctx7_bin, "search", q]
            if stack == "python":
                ctx_args.extend(["--language", "Python"])
            elif stack == "android":
                ctx_args.extend(["--language", "Kotlin"])
            for lib in args.doc_libs:
                ctx_args.extend(["--library", lib])
            print(f"📚 Получаю доки через ctx7 ({' '.join(args.doc_libs)})...", file=sys.stderr)
            try:
                doc_res = subprocess.run(
                    ctx_args,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                doc_raw = doc_res.stdout.strip()
            except (subprocess.SubprocessError, OSError):
                doc_raw = ""
            if doc_raw:
                docs_block = (
                    f"### Актуальная документация (Context7: {' '.join(args.doc_libs)})\n"
                    f"{doc_raw[:6000]}"
                )
            else:
                print("⚠️  ctx7 не вернул документацию — продолжаю без неё.", file=sys.stderr)

    sha_block = ""
    if mode in ("code", "test") and not do_compress:
        if use_stdin_mode:
            sha_candidates = stdin_file_list
        else:
            sha_candidates = _collect_files_for_sha(repo_root, paths, limit=30)
        sha_block = format_sha_block(repo_root, sha_candidates, limit=30, skip_if_over_limit=True)

    prompt = ""
    if not args.no_prompt:
        proj_prompt = repo_root / ".ai" / "prompts" / f"{mode}.md"
        user_prompt = Path.home() / ".ai" / "prompts" / f"{mode}.md"
        if proj_prompt.is_file():
            prompt = proj_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        elif user_prompt.is_file():
            prompt = user_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        else:
            prompt = builtin_prompt(mode, stack)

    task_file_block = ""
    task_file = repo_root / ".ai" / "current-task.md"
    if not args.no_task and mode != "map" and task_file.is_file():
        tc = task_file.read_text(encoding="utf-8", errors="replace").strip()
        if tc:
            task_file_block = f"### Текущая задача (.ai/current-task.md)\n{tc}"

    sections: list[str] = []
    if prompt:
        sections.append(prompt)
    sections.append(packed)
    if docs_block:
        sections.append(docs_block)
    if sha_block:
        sections.append(sha_block)
    if task_file_block:
        sections.append(task_file_block)
    if args.task.strip():
        sections.append(f"### Запрос\n{args.task.strip()}")

    output = "\n\n".join(sections)

    flags = [mode, "compress" if do_compress else "full"]
    if use_stdin_mode:
        flags.append("stdin/fzf")
    if args.doc_libs:
        flags.append("docs")
    summary = f"✅ [{' | '.join(flags)}] Скопировано! Символов: {len(output)}"

    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint=f"Совет: 'ai-ctx {mode} --compress' или 'ai-ctx --tree <путь>'.",
    )


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/commands/diff.py
````python
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ai_kit.core.android import ANDROID_DIFF_EXCLUDES, PYTHON_DIFF_EXCLUDES
from ai_kit.core.cli_io import emit_output
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import file_sha8, find_module_root, find_repo_root, run_git
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

STD_COMPOSE_TYPES = frozenset({
    "Modifier", "String", "Int", "Long", "Float", "Double", "Boolean", "Unit", "Any",
    "Color", "Dp", "TextUnit", "TextStyle", "Shape", "Painter", "ImageVector",
    "PaddingValues", "Arrangement", "Alignment", "State", "MutableState", "Flow",
    "StateFlow", "SharedFlow", "List", "Set", "Map", "ImmutableList", "PersistentList",
    "Composable", "Function", "BoxScope", "RowScope", "ColumnScope", "Nothing",
    "Throwable", "Exception", "CoroutineScope", "SnackbarHostState", "LazyListState",
})


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 5) -> str:
    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def _detect_ast_grep(cwd: Path) -> str | None:
    if shutil.which("ast-grep"):
        return "ast-grep"
    if shutil.which("sg"):
        ver = _run_cmd(["sg", "--version"], cwd, timeout=2)
        if "ast-grep" in ver.lower():
            return "sg"
    return None


def safe_truncate_md(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, max(0, limit - 80))
    if cut <= 0:
        cut = max(0, limit - 80)
    chunk = text[:cut]
    if chunk.count("```") % 2 == 1:
        chunk += "\n```"
    return chunk + "\n... [обрезано по бюджету контекста]"


def build_intent_block(
    repo_root: Path,
    *,
    branch: str,
    explicit_intent: str,
    base_ref: str,
) -> str:
    intent_lines: list[str] = []
    if explicit_intent:
        intent_lines.append(f"- **Заявленная цель:** {explicit_intent}")

    ticket_m = re.search(r"([A-Z]{2,10}-\d+|#\d+)", branch)
    if ticket_m:
        intent_lines.append(f"- **Тикет из ветки:** {ticket_m.group(1)}")

    resolved_base = base_ref
    if not resolved_base:
        for cand in ("origin/main", "main", "origin/master", "master", "develop"):
            if run_git(repo_root, ["rev-parse", "--verify", "--quiet", cand]):
                resolved_base = cand
                break

    if resolved_base and branch != resolved_base:
        commits = run_git(repo_root, ["log", "-n", "5", "--oneline", f"{resolved_base}..HEAD"])
        if commits:
            formatted = " | ".join(commits.splitlines())
            intent_lines.append(f"- **Коммиты ветки ({resolved_base}..HEAD):** {formatted}")

    task_file = repo_root / ".ai" / "current-task.md"
    if task_file.is_file():
        txt = "\n".join(task_file.read_text(encoding="utf-8", errors="ignore").splitlines()[:15]).strip()
        if txt:
            intent_lines.append(f"- **Текущая задача (.ai/current-task.md):**\n{txt}")

    return ("### Намерение (Intent)\n" + "\n".join(intent_lines)) if intent_lines else ""


def extract_composable_param_types(diff_str: str) -> list[str]:
    lines: list[tuple[bool, str]] = []
    for raw in diff_str.splitlines():
        if raw.startswith(("---", "+++", "@@", "diff ", "index ", "-")):
            continue
        is_added = raw.startswith("+")
        lines.append((is_added, raw[1:] if raw[:1] in ("+", " ") else raw))

    cand: list[str] = []
    for i, (_, ln) in enumerate(lines):
        if "@Composable" not in ln:
            continue
        window = lines[i : min(len(lines), i + 25)]
        if not any(w[0] for w in window[:8]):
            continue
        joined = "\n".join(w[1] for w in window)
        fm = re.search(r"\bfun\s+(?:[A-Z]\w*\.)?([A-Z]\w*)\s*\(", joined)
        if not fm:
            continue
        pos = fm.end() - 1
        depth = 0
        end_pos = -1
        for j in range(pos, len(joined)):
            ch = joined[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_pos = j
                    break
        if end_pos <= pos:
            continue
        params_str = joined[pos + 1 : end_pos]
        clean_chars: list[str] = []
        b_depth = 0
        in_default = False
        for ch in params_str:
            if ch in "([{":
                b_depth += 1
            elif ch in ")]}":
                b_depth = max(0, b_depth - 1)
            elif ch == "=" and b_depth == 0:
                in_default = True
                continue
            elif ch == "," and b_depth == 0:
                in_default = False
            if not in_default:
                clean_chars.append(ch)
        clean_params = "".join(clean_chars)
        for tm in re.finditer(r"(?::|<|,|\(|->)\s*([A-Z][A-Za-z0-9_]+)", clean_params):
            t = tm.group(1)
            if t not in STD_COMPOSE_TYPES and t not in cand:
                cand.append(t)
    return cand[:4]


def _module_rel(repo_root: Path, rel_path: str) -> str:
    mr = find_module_root(repo_root, rel_path)
    return "." if mr == repo_root else str(mr.relative_to(repo_root))


def _find_kt_type_definition(
    repo_root: Path,
    type_name: str,
    touched_modules: set[str],
    sg_bin: str | None,
) -> tuple[str, int] | None:
    search_roots = [m for m in sorted(touched_modules) if m != "."]
    if "." not in search_roots:
        search_roots.append(".")

    if sg_bin:
        for kw in ("data class", "sealed interface", "sealed class", "enum class"):
            for sr in search_roots:
                out = _run_cmd(
                    [sg_bin, "run", "--lang", "kotlin", "--pattern", f"{kw} {type_name}", "--json", sr],
                    repo_root,
                    timeout=4,
                )
                if not out:
                    continue
                try:
                    hits = json.loads(out)
                    if hits:
                        h = hits[0]
                        return str(h["file"]), int(h["range"]["start"]["line"]) + 1
                except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
                    pass

    hits_raw = run_git(
        repo_root,
        [
            "grep", "-n", "-E", "-e",
            rf"\b(data class|sealed interface|sealed class|enum class)\s+{type_name}\b",
            "--", "*.kt",
        ],
    )
    if not hits_raw:
        return None
    hits = hits_raw.splitlines()
    same_mod = [h for h in hits if _module_rel(repo_root, h.split(":", 1)[0]) in touched_modules]
    chosen = same_mod[0] if same_mod else hits[0]
    fpath, lno_s = chosen.split(":", 2)[:2]
    return fpath, int(lno_s)


def _enrich_android(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> list[str]:
    changed_set = set(changed_files)
    touched_modules = {_module_rel(repo_root, f) for f in changed_files}
    sg_bin = _detect_ast_grep(repo_root) if not slim else None
    parts: list[str] = []

    needs_sdk = any(
        f.endswith((".kt", ".java", "AndroidManifest.xml", "build.gradle.kts", "build.gradle", "libs.versions.toml"))
        for f in changed_files
    )
    if needs_sdk:
        sdk_candidates = [repo_root / m / "build.gradle.kts" for m in sorted(touched_modules) if m != "."]
        sdk_candidates += [
            repo_root / "app" / "build.gradle.kts",
            repo_root / "build.gradle.kts",
            repo_root / "gradle" / "libs.versions.toml",
        ]
        seen: list[str] = []
        for gradle_cand in sdk_candidates:
            if gradle_cand.is_file():
                content = gradle_cand.read_text(encoding="utf-8", errors="ignore")
                for key in ("minSdk", "targetSdk", "compileSdk"):
                    m = re.search(rf"\b{key}\s*=?\s*(\d+|libs\.versions\.[A-Za-z0-9_.-]+)", content)
                    if m:
                        entry = f"{key}={m.group(1)}"
                        if entry not in seen:
                            seen.append(entry)
        if seen:
            parts.append("- **SDK конфиг:** " + ", ".join(seen[:6]))

    if slim:
        return parts

    if "@Composable" in diff_text:
        type_snippets: list[str] = []
        for t in extract_composable_param_types(diff_text):
            found = _find_kt_type_definition(repo_root, t, touched_modules, sg_bin)
            if not found:
                continue
            fpath, lno = found
            fp = repo_root / fpath
            if fp.is_file():
                flines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                idx = max(0, lno - 4)
                snippet = "\n".join(flines[idx : min(len(flines), lno + 12)])
                type_snippets.append(f"// {fpath}:{lno}\n{snippet}")
        if type_snippets:
            parts.append(
                "**Compose State-типы из параметров:**\n```kotlin\n"
                + "\n\n".join(type_snippets)
                + "\n```"
            )

    test_notes: list[str] = []
    for f in changed_files:
        if "/src/main/" in f and f.endswith(".kt"):
            stem = Path(f).stem
            mod_root = find_module_root(repo_root, f)
            candidates = (
                list(mod_root.glob(f"src/test/**/{stem}Test.kt"))
                + list(mod_root.glob(f"src/test/**/{stem}Tests.kt"))
            )
            if not candidates:
                candidates = (
                    list(repo_root.glob(f"**/src/test/**/{stem}Test.kt"))
                    + list(repo_root.glob(f"**/src/test/**/{stem}Tests.kt"))
                )
            if not candidates:
                test_notes.append(f"- `{f}`: нет `{stem}Test.kt`")
            else:
                rel_t = candidates[0].relative_to(repo_root).as_posix()
                status = "обновлён в diff" if rel_t in changed_set else "НЕ затронут в diff"
                test_notes.append(f"- `{f}` -> `{rel_t}` ({status})")
    if test_notes:
        parts.append("**Тесты:**\n" + "\n".join(test_notes[:8]))

    if mode == "review" and not no_callers:
        sig_names: list[str] = []
        sig_re = re.compile(
            r"^[+-]\s*(?:(?:override|suspend|inline|private|internal|public|protected|open)\s+)*"
            r"fun\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(",
            re.MULTILINE,
        )
        for m in sig_re.finditer(diff_text):
            name = m.group(1)
            if name not in sig_names and not name.startswith(("on", "get", "set")) and len(name) > 4:
                sig_names.append(name)
        caller_lines: list[str] = []
        for fn in sig_names[:3]:
            hits_raw = run_git(
                repo_root,
                ["grep", "-n", "-E", "-e", rf"\b{re.escape(fn)}\s*\(", "--", "*.kt", "*.java"],
            )
            filtered: list[str] = []
            for h in hits_raw.splitlines():
                split_h = h.split(":", 2)
                if len(split_h) < 3:
                    continue
                hf, _, code = split_h
                if hf in changed_set:
                    continue
                st = code.strip()
                if st.startswith(("//", "*", "/*", "import ")) or re.search(rf"\bfun\s+{re.escape(fn)}\b", st):
                    continue
                filtered.append(h)
            filtered.sort(
                key=lambda h: 0 if _module_rel(repo_root, h.split(":", 1)[0]) in touched_modules else 1
            )
            if filtered:
                caller_lines.append(f"`{fn}` callers:\n  " + "\n  ".join(filtered[:4]))
        if caller_lines:
            parts.append("**Callers изменённых функций:**\n```text\n" + "\n".join(caller_lines) + "\n```")

    lint_notes: list[str] = []
    if lint_cli_out:
        lint_notes.append(lint_cli_out[:1200])
    else:
        now = time.time()
        for rep in list(repo_root.glob("**/build/reports/detekt/*.xml"))[:5]:
            if now - rep.stat().st_mtime < 900:
                try:
                    tree = ET.parse(rep)
                    for fe in tree.findall(".//file"):
                        fname = fe.attrib.get("name", "").replace("\\", "/")
                        if any(fname == cf or fname.endswith("/" + cf) for cf in changed_files):
                            for err in fe.findall("error")[:4]:
                                lint_notes.append(
                                    f"[detekt] {Path(fname).name}:{err.attrib.get('line')} "
                                    f"{err.attrib.get('message')}"
                                )
                except (OSError, ET.ParseError):
                    pass
    if lint_notes:
        parts.append("**Статический анализ (hints):**\n```text\n" + "\n".join(lint_notes[:10]) + "\n```")

    return parts


def _enrich_python(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> list[str]:
    changed_set = set(changed_files)
    parts: list[str] = []

    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        txt = pyproject.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'requires-python\s*=\s*"([^"]+)"', txt)
        if m:
            parts.append(f"- **Python конфиг:** requires-python={m.group(1)}")

    if slim:
        return parts

    test_notes: list[str] = []
    for f in changed_files:
        if f.endswith(".py") and not f.startswith("tests/") and Path(f).name != "__init__.py":
            stem = Path(f).stem
            candidates = list(repo_root.glob(f"tests/**/test_{stem}.py"))
            if not candidates:
                test_notes.append(f"- `{f}`: нет `test_{stem}.py`")
            else:
                rel_t = candidates[0].relative_to(repo_root).as_posix()
                status = "обновлён в diff" if rel_t in changed_set else "НЕ затронут в diff"
                test_notes.append(f"- `{f}` -> `{rel_t}` ({status})")
    if test_notes:
        parts.append("**Тесты:**\n" + "\n".join(test_notes[:8]))

    if mode == "review" and not no_callers:
        sig_names: list[str] = []
        for m in re.finditer(r"^[+-]\s*(?:async\s+)?def\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(", diff_text, re.MULTILINE):
            name = m.group(1)
            if not name.startswith("_") and name not in sig_names and len(name) > 4:
                sig_names.append(name)
        caller_lines: list[str] = []
        for fn in sig_names[:3]:
            hits_raw = run_git(repo_root, ["grep", "-n", "-E", "-e", rf"\b{re.escape(fn)}\s*\(", "--", "*.py"])
            filtered: list[str] = []
            for h in hits_raw.splitlines():
                split_h = h.split(":", 2)
                if len(split_h) < 3:
                    continue
                hf, _, code = split_h
                if hf in changed_set:
                    continue
                st = code.strip()
                if st.startswith("#") or re.search(rf"\bdef\s+{re.escape(fn)}\b", st):
                    continue
                filtered.append(h)
            if filtered:
                caller_lines.append(f"`{fn}` callers:\n  " + "\n  ".join(filtered[:4]))
        if caller_lines:
            parts.append("**Callers изменённых функций:**\n```text\n" + "\n".join(caller_lines) + "\n```")

    if lint_cli_out:
        parts.append("**Статический анализ (hints):**\n```text\n" + lint_cli_out[:1200] + "\n```")

    return parts


def build_enrichment_block(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    stack: StackKind,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> str:
    budget = min(7000, max(2500, len(diff_text) // 2))
    if stack == "python":
        enrich_parts = _enrich_python(
            repo_root, diff_text, changed_files, slim=slim, no_callers=no_callers, mode=mode, lint_cli_out=lint_cli_out
        )
        header = "### Обогащение (Python Context)"
    else:
        enrich_parts = _enrich_android(
            repo_root, diff_text, changed_files, slim=slim, no_callers=no_callers, mode=mode, lint_cli_out=lint_cli_out
        )
        header = "### Обогащение (Android Context)"

    if not enrich_parts:
        return ""

    assembled: list[str] = []
    used = 0
    for part in enrich_parts:
        sep_len = 2 if assembled else 0
        if used + sep_len + len(part) <= budget:
            assembled.append(part)
            used += sep_len + len(part)
        else:
            remaining = budget - used - sep_len
            if remaining > 350:
                assembled.append(safe_truncate_md(part, remaining))
            break

    return (f"{header}\n" + "\n\n".join(assembled)) if assembled else ""


def _run_lint_hints(repo_root: Path, stack: StackKind) -> str:
    if stack == "python":
        ruff_bin = repo_root / ".venv" / "bin" / "ruff"
        ruff_exe = str(ruff_bin) if ruff_bin.is_file() else shutil.which("ruff")
        if not ruff_exe:
            return ""
        res = subprocess.run(
            [ruff_exe, "check", "."],
            check=False,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        return "\n".join(res.stdout.splitlines()[-30:]) if res.returncode != 0 else ""

    gradlew = repo_root / "gradlew"
    if not gradlew.is_file():
        return ""
    if shutil.which("ai-gradle"):
        cmd = ["ai-gradle", "detekt", "ktlintCheck", "--continue"]
    elif shutil.which("rtk"):
        cmd = ["rtk", str(gradlew), "--console=plain", "detekt", "ktlintCheck", "--continue"]
    else:
        cmd = [str(gradlew), "--console=plain", "detekt", "ktlintCheck", "--continue"]

    res = subprocess.run(
        cmd,
        check=False,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return "\n".join(res.stdout.splitlines()[-30:]) if res.returncode != 0 else ""


def _build_prompt(mode: str, stack: StackKind, has_intent: bool) -> str:
    if mode == "commit":
        return (
            "Напиши краткий commit message по стандарту Conventional Commits на основе этих изменений "
            "(только заголовок, и если нужно — 2-3 буллета в теле):"
        )

    if mode == "agent":
        if stack == "python":
            return (
                "Изучи текущие изменения (diff ниже — якорь; детали и определения добирай сам).\n"
                "1. Проверь всех потребителей изменённых функций/классов по репозиторию на регрессии.\n"
                "2. Проверь обработку ошибок, типы, граничные случаи и тесты.\n"
                "3. Запусти проверки через pytest / ruff и укажи конкретные file:line, если есть проблемы."
            )
        return (
            "Изучи текущие изменения (diff ниже — якорь; детали и определения добирай сам).\n"
            "1. Через android studio find-usages / поиск проверь всех потребителей изменённых символов на регрессии.\n"
            "2. Проверь зависимости, minSdk, Coroutines/Lifecycle и стабильность Compose-состояния.\n"
            "3. Запусти проверки через ai-gradle / android studio analyze-file и укажи конкретные file:line, если есть проблемы."
        )

    # review
    if stack == "python":
        intro = (
            "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff). Проведи код-ревью diff ниже.\n"
            "Фокус:\n"
            "1. Логические баги, граничные случаи (пустой ввод, кодировки, Windows/CRLF, пути вне корня).\n"
            "2. Работа с subprocess, файловой системой, регулярными выражениями и утечки ресурсов.\n"
            "3. Обратная совместимость CLI-флагов и покрытие тестами.\n"
        )
    else:
        intro = (
            "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines). Проведи код-ревью diff ниже.\n"
            "Фокус:\n"
            "1. Логические баги, гонки (race conditions, двойные клики), потеря состояния (rotation / process death).\n"
            "2. Coroutines & Lifecycle: проглатывание CancellationException, работа на Main-потоке, сбор Flow вне lifecycle.\n"
            "3. Jetpack Compose: лишние рекомпозиции (нестабильные типы/лямбды), сайд-эффекты вне *Effect, state hoisting.\n"
            "4. Совместимость с minSdk, устаревшие API, ошибки в build.gradle.kts / libs.versions.toml / ProGuard.\n"
        )

    rules = [
        f"\n{PROMPT_OUTPUT_MARKER}",
        "- НЕ комментируй форматирование, отступы, порядок импортов и вкусовщину (это проверяет линтер).",
    ]
    if has_intent:
        rules.append(
            "- Учитывай блок «Намерение» — не предлагай откатывать изменения, которые прямо соответствуют цели задачи."
        )
    rules.extend([
        (
            "- Confidence Gate: не выдумывай [MEDIUM] придирки ради галочки. "
            + "Указывай проблему только если уверен (80%+) и есть конкретный сценарий отказа."
        ),
        "- Формат проблемы: #N [CRITICAL|HIGH|MEDIUM] file:line + сценарий отказа и краткое решение.",
        "- Если критических проблем нет, напиши об этом кратко в 1-2 строках.",
        (
            '- Патчи на этапе ревью НЕ пиши. Но если пользователь ответит "fix ..." '
            + '(например "fix 1, 2" или "fix all"), выдай ТОЛЬКО исправления для указанных пунктов '
            + "без лишнего текста строго внутри ОДНОГО markdown-блока ```text в формате:"
        ),
        PATCH_BLOCK_INSTRUCTIONS,
        "Для создания нового файла используй формат:",
        WRITE_BLOCK_INSTRUCTIONS,
        "(Поле [sha:...] копируй только если оно указано в «Метаданных diff».)",
    ])
    return intro + "\n".join(rules)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-diff", description="Prepare git diff with context for AI review/commit")
    p.add_argument("-s", "--staged", action="store_true", help="Diff staged changes (--cached)")
    p.add_argument("-c", "--commit", action="store_true", help="Generate Conventional Commit prompt (implies -s)")
    p.add_argument("-a", "--agent", action="store_true", help="Agent anchor mode (-U2)")
    p.add_argument("-w", "--whole-fn", action="store_true", help="Include enclosing function context (-W)")
    p.add_argument("-u", "--unified", action="store_true", help="Default unified context (-U12)")
    p.add_argument("--compact", action="store_true", help="Compact mode (-U4 and excludes PROJECT_MAP.md)")
    p.add_argument("--slim", action="store_true", help="Minimal enrichment (Intent + SDK/runtime config only)")
    p.add_argument("--no-callers", action="store_true", help="Disable callers lookup in enrichment")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags the diff")
    p.add_argument("-i", "--intent", default="", help="Explicit developer intent (why this change is made)")
    p.add_argument("-b", "--base", default="", help="Base branch for commit intent log (auto-detected by default)")
    p.add_argument("--no-enrich", action="store_true", help="Disable context enrichment")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend prompt to diff")
    p.add_argument("--lint", action="store_true", help="Run linter check and attach hints")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("targets", nargs="*", help="Revisions/ranges and/or paths")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    mode = "review"
    use_cached = args.staged
    enrich = not args.no_enrich
    context_flag = "-U12"

    if args.commit:
        mode = "commit"
        use_cached = True
        enrich = False
    elif args.agent:
        mode = "agent"
        context_flag = "-U2"

    if args.whole_fn:
        context_flag = "-W"
    elif args.unified:
        context_flag = "-U12"
    elif args.compact:
        context_flag = "-U4"

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Текущая директория не является git-репозиторием.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)

    cwd = Path.cwd().resolve()
    revs: list[str] = []
    paths: list[str] = []
    for arg in args.targets:
        local_candidate = (cwd / arg).resolve()
        is_explicit_path = arg.startswith(("./", "../", ".\\", "..\\", "/")) or local_candidate.exists()
        if not is_explicit_path and (
            ".." in arg or run_git(repo_root, ["rev-parse", "--verify", "--quiet", f"{arg}^{{object}}"])
        ):
            revs.append(arg)
        else:
            if local_candidate.exists() or arg.startswith(("./", "../", ".\\", "..\\")):
                try:
                    paths.append(local_candidate.relative_to(repo_root).as_posix())
                    continue
                except ValueError:
                    pass
            paths.append(arg)
    if not paths:
        paths = [":/"]

    base_excludes = PYTHON_DIFF_EXCLUDES if stack == "python" else ANDROID_DIFF_EXCLUDES
    excludes = [*base_excludes, *(f":(top,exclude){pat}" for pat in cfg.extra_excludes)]
    if args.compact:
        excludes.append(":(top,exclude)PROJECT_MAP.md")

    common_diff_flags = ["-M", "-C", "--no-color", "--no-ext-diff", "--no-textconv"]
    if use_cached:
        common_diff_flags.append("--cached")

    git_diff_cmd = [
        "git", "-C", str(repo_root), "diff",
        context_flag, "--diff-algorithm=histogram",
        *common_diff_flags,
        "--src-prefix=a/", "--dst-prefix=b/",
        *revs, "--", *paths, *excludes,
    ]
    diff_res = subprocess.run(
        git_diff_cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if diff_res.returncode != 0:
        err_msg = diff_res.stderr.strip() or f"git diff завершился с кодом {diff_res.returncode}"
        print(f"❌ {err_msg}", file=sys.stderr)
        return diff_res.returncode
    diff_body = diff_res.stdout.rstrip("\n")

    untracked = run_git(
        repo_root,
        ["ls-files", "--others", "--exclude-standard", "--", *paths, *excludes],
        timeout=10,
    )

    if not diff_body:
        print("⚠️ Нет отслеживаемых изменений.", file=sys.stderr)
        if untracked:
            print("📄 Найдены untracked файлы — выполните 'git add -N .' чтобы включить их в diff:", file=sys.stderr)
            print(untracked, file=sys.stderr)
        return 1

    if not check_secrets(diff_body, allow_secrets=args.allow_secrets, git_diff=True):
        return 2

    diff_stat = run_git(repo_root, ["diff", "--stat", *common_diff_flags, *revs, "--", *paths, *excludes])
    changed_raw = run_git(repo_root, ["diff", "--name-only", *common_diff_flags, *revs, "--", *paths, *excludes])
    changed_files = [f for f in changed_raw.splitlines() if f.strip()]
    branch_name = run_git(repo_root, ["branch", "--show-current"]) or "detached"

    lint_hint = _run_lint_hints(repo_root, stack) if args.lint else ""

    intent_block = build_intent_block(
        repo_root,
        branch=branch_name,
        explicit_intent=args.intent.strip(),
        base_ref=args.base.strip(),
    )
    enrichment_block = ""
    if enrich:
        enrichment_block = build_enrichment_block(
            repo_root,
            diff_body,
            changed_files,
            stack=stack,
            slim=args.slim,
            no_callers=args.no_callers,
            mode=mode,
            lint_cli_out=lint_hint,
        )

    sha_lines: list[str] = []
    if mode in ("review", "agent") and changed_files:
        for f in changed_files[:30]:
            h = file_sha8(repo_root / f)
            if h:
                sha_lines.append(f"  - `{f}` `[sha:{h}]`")
    sha_block = ("- **Контрольные SHA (для ai-apply):**\n" + "\n".join(sha_lines)) if sha_lines else ""

    if mode != "commit" and not intent_block:
        print('ℹ️  Блок «Намерение» пуст (передайте -i "..." или создайте .ai/current-task.md).', file=sys.stderr)

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(mode, stack, bool(intent_block)))
    if enrichment_block:
        sections.append(enrichment_block)

    meta_lines = [
        "### Метаданные diff",
        f"- **Ветка:** {branch_name}",
    ]
    if revs:
        meta_lines.append(f"- **Диапазон:** {' '.join(revs)}")
    meta_lines.append(f"- **Статистика:**\n```text\n{diff_stat}\n```")
    if sha_block:
        meta_lines.append(sha_block)
    if untracked:
        meta_lines.append(f"- **Untracked файлы (не в diff):**\n```text\n{untracked}\n```")
    sections.append("\n".join(meta_lines))

    if intent_block:
        sections.append(intent_block)

    fence = "`" * 3
    sections.append(f"### Diff\n{fence}diff\n{diff_body}\n{fence}")

    if not args.no_prompt and mode == "review":
        if intent_block:
            sections.append(
                '> Напоминание: учитывай «Намерение», Confidence Gate 80%+, без вкусовщины. Патчи не пиши до команды "fix ...".'
            )
        else:
            sections.append(
                '> Напоминание: Confidence Gate 80%+, без вкусовщины. Патчи не пиши до команды "fix ...".'
            )

    output = "\n\n".join(sections)

    tags = [mode, context_flag]
    if args.slim:
        tags.append("slim")
    if args.compact:
        tags.append("compact")
    summary = f"✅ [{' | '.join(tags)}] Скопировано! Символов: {len(output)}"

    rc = emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint="Совет: 'ai-diff --compact' или '--slim', либо срез по модулю.",
    )
    if untracked and not args.stdout:
        print("ℹ️  Есть untracked-файлы (указаны в контексте). Для включения в diff: git add -N .")
    return rc


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/commands/fix.py
````python
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output
from ai_kit.core.clipboard import read_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
    is_outgoing_prompt,
)
from ai_kit.core.git_repo import find_repo_root, format_sha_block, git_ls_files, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

SYSTEM_DENY_PREFIXES = (
    "android.", "androidx.", "java.", "javax.", "kotlin.", "kotlinx.",
    "dalvik.", "com.android.", "com.google.", "sun.", "jdk.",
    "org.jetbrains.", "org.junit.", "junit.", "io.mockk.", "org.mockito.",
    "okhttp3.", "retrofit2.", "coil.", "dagger.", "hilt.", "org.koin.",
    "com.squareup.", "io.reactivex.", "org.gradle.", "com.sun.",
    "libcore.", "worker.org.gradle.", "_COROUTINE.",
)

COMMON_VENDOR_2SEG = frozenset({
    "com.google", "org.apache", "io.github", "com.facebook", "com.amazon", "org.eclipse",
})

NOISE_TAGS = frozenset({
    "EGL_emulation", "Choreographer", "InsetsController", "InputMethodManager",
    "OpenGLRenderer", "HWUI", "BLASTBufferQueue", "ViewRootImpl", "SurfaceComposerClient",
    "TrafficStats", "libEGL", "AudioTrack", "MediaCodec", "WifiService", "BatteryStats",
    "ProfileInstaller", "WindowOnBackDispatcher", "ImeTracker", "InsetsSourceConsumer",
})

LOGCAT_THREADTIME_RE = re.compile(
    r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\d+\s+([VDIWEFA])\s+([^:]+?)\s*:\s?(.*)$"
)
LOGCAT_TIME_RE = re.compile(
    r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+([VDIWEFA])/([^:(\s]+)(?:\(\s*\d+\))?:\s?(.*)$"
)
LOGCAT_BRIEF_RE = re.compile(r"^([VDIWEFA])/([^:(\s]+)(?:\(\s*\d+\))?:\s?(.*)$")

JVM_FRAME_RE = re.compile(r"^\s*at\s+([A-Za-z0-9_.$<>]+)\(([^):]+)(?::(\d+))?\)\s*$")
JVM_MORE_RE = re.compile(r"^\s*\.\.\.\s+\d+\s+more\s*$")
JVM_EXC_HEAD_RE = re.compile(
    r"^(?:Caused by:\s*|Suppressed:\s*)?"
    r"(?:[a-zA-Z_][a-zA-Z0-9_.]*(?:Exception|Error|Throwable|Failure)\b"
    r"|FATAL EXCEPTION:.*"
    r"|Process:\s+.*, PID:.*"
    r"|ANR in\s+\S.*"
    r"|Reason:\s+.*"
    r"|Verification failed:.*"
    r"|FAILURE:\s+Build failed.*"
    r"|>\s*Task\s+:\S+\s+FAILED.*)"
)
ANR_THREAD_RE = re.compile(r'^"([^"]+)"\s+(?:daemon\s+)?prio=\d+.*')
OBF_RE = re.compile(r"^[a-z](?:\.[a-z0-9]{1,2})+\.[A-Za-z0-9$]+$")

KOTLINC_URI_RE = re.compile(r"^e:\s*file:/{1,3}(.+?):(\d+)(?::(\d+))?\s+(.+)$")
KOTLINC_REL_RE = re.compile(r"^e:\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::(\d+))?\s+(.+)$")
JAVAC_ERR_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+):\s*error:\s*(.+)$")
LINT_ERR_RE = re.compile(r"^\[(?:detekt|ktlint|ERROR)\]\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::\d+)?\s*(.+)$")

PY_TB_HEAD_RE = re.compile(r"^Traceback \(most recent call last\):$")
PY_CHAIN_RE = re.compile(
    r"^(?:The above exception was the direct cause of the following exception:"
    r"|During handling of the above exception, another exception occurred:)$"
)
PY_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.+))?$')
PY_EXC_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Interrupt)"
    r"|SystemExit|KeyboardInterrupt|StopIteration)(?::.*)?$"
)
PYTEST_FAILED_RE = re.compile(r"^FAILED\s+((?:[A-Za-z]:)?[^\s:]+)(?:::([^\s]+))?(?:\s+-\s+(.*))?$")
PY_DIAG_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:]+\.py):(\d+)(?::(\d+))?:\s*(.+)$")
PY_IGNORE_SEGMENTS = ("/.venv/", "/venv/", "/site-packages/", "/dist-packages/")


@dataclass(slots=True)
class ParsedCrash:
    found: bool
    trace_kind: Literal["jvm", "python", "mixed", "build"]
    trace: str
    files: list[str]
    all_files_count: int
    hotspots: str
    project_frames: int
    system_frames_stripped: int
    obfuscated: bool


def read_adb_logcat(serial: str = "") -> str | None:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        return None
    base_cmd = [adb_bin]
    if serial:
        base_cmd.extend(["-s", serial])
    try:
        st_res = subprocess.run(
            [*base_cmd, "get-state"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if st_res.returncode != 0 or st_res.stdout.strip() != "device":
            return None

        crash_res = subprocess.run(
            [*base_cmd, "logcat", "-b", "crash", "-d", "-v", "threadtime"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        buf = crash_res.stdout
        if buf and re.search(r"FATAL EXCEPTION|Exception|Error|ANR in|Build failed", buf):
            return buf

        err_res = subprocess.run(
            [*base_cmd, "logcat", "-d", "-t", "500", "-v", "threadtime", "*:E"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if err_res.stdout.strip():
            return err_res.stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return None


def _strip_logcat(line: str) -> tuple[str | None, str | None, str]:
    for rx in (LOGCAT_THREADTIME_RE, LOGCAT_TIME_RE, LOGCAT_BRIEF_RE):
        m = rx.match(line)
        if m:
            return m.group(1), m.group(2).strip(), m.group(3)
    return None, None, line


def _to_repo_rel(path_str: str, repo_root: Path, all_repo_files_desc: list[str]) -> str | None:
    cleaned = path_str.strip()
    if not cleaned or "://" in cleaned or cleaned.startswith("<"):
        return None

    norm = cleaned.replace("\\", "/")
    if any(seg in norm for seg in PY_IGNORE_SEGMENTS):
        return None

    p = Path(cleaned)
    if not p.is_absolute():
        cand = (repo_root / p).resolve()
        if cand.is_file() and cand.is_relative_to(repo_root):
            rel = cand.relative_to(repo_root).as_posix()
            if not any(seg in f"/{rel}" for seg in PY_IGNORE_SEGMENTS):
                return rel
        p_abs = Path("/" + cleaned.lstrip("/"))
    else:
        p_abs = p

    try:
        resolved = p_abs.resolve()
        if resolved.is_relative_to(repo_root):
            rel = resolved.relative_to(repo_root).as_posix()
            if not any(seg in f"/{rel}" for seg in PY_IGNORE_SEGMENTS):
                return rel
    except OSError:
        pass

    for rf in all_repo_files_desc:
        if norm == rf or norm.endswith("/" + rf):
            return rf
    return None


def parse_crash_log(
    raw_text: str,
    repo_root: Path,
    *,
    all_crashes: bool = False,
    max_files: int = 8,
    extra_pkgs: list[str] | None = None,
) -> ParsedCrash:
    cleaned_text = ANSI_RE.sub("", raw_text).replace("\r\n", "\n").replace("\r", "\n")

    repo_files = git_ls_files(repo_root, ["*.kt", "*.java", "*.kts", "*.py"])
    if not repo_files:
        # Fallback if repo has untracked source files in tests/new projects
        repo_files = [
            p.relative_to(repo_root).as_posix()
            for p in repo_root.rglob("*")
            if p.is_file()
            and p.suffix in (".kt", ".java", ".kts", ".py")
            and not any(part in (".git", ".venv", "venv", "build", "__pycache__") for part in p.parts)
        ]
    all_repo_files_desc = sorted(repo_files, key=len, reverse=True)

    pkg_file_map: dict[tuple[str, str], list[str]] = {}
    stem_map: dict[str, list[str]] = {}
    known_pkgs: set[str] = set()
    clean_extra = [p.strip().rstrip(".") for p in (extra_pkgs or []) if p.strip()]
    pkg_prefixes: set[str] = set(clean_extra)

    srcset_re = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+\.(?:kt|java))$")
    for rel in repo_files:
        if not rel.endswith((".kt", ".java")):
            continue
        norm = "/" + rel.replace("\\", "/")
        fname = Path(rel).name
        stem_map.setdefault(fname, []).append(rel)
        m = srcset_re.search(norm)
        if m:
            pkg = m.group(1).replace("/", ".")
            known_pkgs.add(pkg)
            pkg_file_map.setdefault((pkg, fname), []).append(rel)

    for pat in ("**/build.gradle.kts", "**/build.gradle"):
        for gf in list(repo_root.glob(pat))[:25]:
            if "/build/" in gf.as_posix():
                continue
            try:
                gtxt = gf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for km in re.finditer(
                r'\b(?:namespace|applicationId)\s*=?\s*["\']([A-Za-z0-9_.]+)["\']', gtxt
            ):
                pkg_prefixes.add(km.group(1))

    seg_counts: dict[str, int] = {}
    for p in known_pkgs:
        parts = p.split(".")
        if len(parts) >= 2:
            two = ".".join(parts[:2])
            pref = ".".join(parts[:3]) if (two in COMMON_VENDOR_2SEG and len(parts) >= 3) else two
            seg_counts[pref] = seg_counts.get(pref, 0) + 1
    for pref, cnt in seg_counts.items():
        if cnt >= 2 or len(known_pkgs) <= 5:
            pkg_prefixes.add(pref)

    pkg_header_cache: dict[tuple[str, str], bool] = {}

    def file_declares_pkg(rel: str, pkg: str) -> bool:
        key = (rel, pkg)
        if key in pkg_header_cache:
            return pkg_header_cache[key]
        fp = repo_root / rel
        ok = False
        try:
            with fp.open("r", encoding="utf-8", errors="ignore") as fh:
                for idx, line in enumerate(fh):
                    if idx > 25:
                        break
                    st = line.strip()
                    if st.startswith("package "):
                        decl = st[8:].strip().rstrip(";").strip()
                        ok = decl == pkg
                        break
        except OSError:
            pass
        pkg_header_cache[key] = ok
        return ok

    def is_project_pkg(pkg: str) -> bool:
        if not pkg:
            return False
        if pkg in known_pkgs:
            return True
        for pref in clean_extra:
            if pkg == pref or pkg.startswith(pref + "."):
                return True
        for pref in pkg_prefixes:
            if pkg == pref or pkg.startswith(pref + "."):
                return True
        for deny in SYSTEM_DENY_PREFIXES:
            if pkg.startswith(deny):
                return False
        return False

    def resolve_jvm_frame(fqn: str, src_file: str, line_no: int | None) -> tuple[str, int | None, bool] | None:
        if src_file == "Native Method" or "." not in fqn:
            return None
        class_part, _ = fqn.rsplit(".", 1)
        pkg = class_part.rsplit(".", 1)[0] if "." in class_part else ""
        outer_class = class_part.split("$", 1)[0]
        outer_stem = outer_class.rsplit(".", 1)[-1]
        is_inlined_sym = "$$inlined$" in class_part

        if src_file not in ("Unknown Source", "SourceFile") and (pkg, src_file) in pkg_file_map:
            return pkg_file_map[(pkg, src_file)][0], line_no, False

        if is_inlined_sym:
            cands = [
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
                f"{outer_stem}.java",
            ]
            for cname in cands:
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], None, True

        if is_project_pkg(pkg) and src_file not in ("Unknown Source", "SourceFile"):
            cands = stem_map.get(src_file, [])
            for c in cands:
                if file_declares_pkg(c, pkg):
                    return c, line_no, False
            for cname in (
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
            ):
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], line_no, False

        if src_file == "Unknown Source" and is_project_pkg(pkg):
            for cname in (
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
                f"{outer_stem}.java",
            ):
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], None, False
        return None

    normalized: list[tuple[str | None, str | None, str]] = []
    for raw in cleaned_text.splitlines():
        lvl, tag, msg = _strip_logcat(raw)
        if tag and tag in NOISE_TAGS:
            continue
        normalized.append((lvl, tag, msg))

    # Separate Python traceback blocks and JVM/ANR blocks
    jvm_blocks: list[tuple[str, list[str]]] = []
    py_blocks: list[list[str]] = []

    cur_jvm: list[str] = []
    in_crash = False
    in_anr = False
    in_anr_main = False

    def flush_jvm() -> None:
        nonlocal cur_jvm, in_crash, in_anr, in_anr_main
        if cur_jvm:
            jvm_blocks.append(("anr" if in_anr else "crash", cur_jvm))
        cur_jvm = []
        in_crash = False
        in_anr = False
        in_anr_main = False

    cur_py: list[str] = []
    in_py_tb = False
    py_wait_chain = False

    def flush_py() -> None:
        nonlocal cur_py, in_py_tb, py_wait_chain
        if cur_py:
            py_blocks.append(cur_py)
        cur_py = []
        in_py_tb = False
        py_wait_chain = False

    idx = 0
    while idx < len(normalized):
        _, _, msg = normalized[idx]
        s = msg.strip()
        raw_msg = msg.rstrip()

        # Python traceback state machine
        if PY_TB_HEAD_RE.match(s):
            flush_jvm()
            if not py_wait_chain:
                flush_py()
            in_py_tb = True
            py_wait_chain = False
            cur_py.append(s)
            idx += 1
            continue

        if py_wait_chain:
            if s == "":
                idx += 1
                continue
            if PY_CHAIN_RE.match(s):
                cur_py.append(s)
                idx += 1
                continue
            flush_py()

        if in_py_tb:
            if PY_FRAME_RE.match(raw_msg):
                cur_py.append(raw_msg)
                # Attach indented code line (and optional Python 3.11+ caret line)
                if idx + 1 < len(normalized):
                    nxt = normalized[idx + 1][2].rstrip()
                    if nxt.startswith("    ") and not PY_FRAME_RE.match(nxt) and not PY_EXC_RE.match(nxt.strip()):
                        cur_py.append(nxt)
                        idx += 1
                        if idx + 1 < len(normalized):
                            caret = normalized[idx + 1][2].rstrip()
                            if caret.startswith("    ") and set(caret.strip()) <= {"^", "~"}:
                                cur_py.append(caret)
                                idx += 1
                idx += 1
                continue
            if PY_EXC_RE.match(s):
                cur_py.append(s)
                in_py_tb = False
                py_wait_chain = True
                idx += 1
                continue
            if s == "" or raw_msg.startswith("    "):
                if s:
                    cur_py.append(raw_msg)
                idx += 1
                continue
            flush_py()

        # ANR
        if s.startswith("ANR in "):
            flush_jvm()
            in_anr = True
            cur_jvm.append(s)
            idx += 1
            continue
        if in_anr:
            if s.startswith(("Reason:", "Load:", "CPU usage")):
                cur_jvm.append(s)
                idx += 1
                continue
            if s.startswith("FATAL EXCEPTION:") or (
                JVM_EXC_HEAD_RE.match(s) and not s.startswith(("FAILURE:", "> Task"))
            ):
                flush_jvm()
            else:
                tm = ANR_THREAD_RE.match(s)
                if tm:
                    in_anr_main = tm.group(1) == "main"
                    if in_anr_main:
                        cur_jvm.append(s)
                    idx += 1
                    continue
                if in_anr_main:
                    if JVM_FRAME_RE.match(s) or "waiting to lock" in s or "held by thread" in s:
                        cur_jvm.append(s)
                    elif s == "":
                        in_anr_main = False
                idx += 1
                continue

        # JVM Crash / Exception / Assertion
        if s.startswith("FATAL EXCEPTION:"):
            flush_jvm()
            in_crash = True
            cur_jvm.append(s)
            idx += 1
            continue

        if JVM_EXC_HEAD_RE.match(s) and not s.startswith(("FAILURE:", "> Task")):
            if not in_crash:
                in_crash = True
            elif s.startswith(("Caused by:", "Suppressed:", "Process:")):
                pass
            elif cur_jvm and (
                any(JVM_FRAME_RE.match(x.strip()) for x in cur_jvm[-5:])
                or any(x.startswith("... ") for x in cur_jvm[-2:])
            ):
                flush_jvm()
                in_crash = True
            cur_jvm.append(s)
            idx += 1
            continue

        if in_crash:
            if (
                JVM_FRAME_RE.match(s)
                or JVM_MORE_RE.match(s)
                or s.startswith(("expected:<", "but was:<", "Actually,", "at line "))
                or (
                    cur_jvm
                    and cur_jvm[-1]
                    and not JVM_FRAME_RE.match(cur_jvm[-1].strip())
                    and not cur_jvm[-1].startswith(("FATAL EXCEPTION:", "Process:", "... "))
                    and s
                    and len(s) < 220
                    and len(cur_jvm) < 40
                    and not s.startswith(("---", "===", "SELECT ", "I/", "D/"))
                )
            ):
                cur_jvm.append(s)
            else:
                flush_jvm()
        idx += 1

    flush_jvm()
    flush_py()

    selected_jvm = jvm_blocks if all_crashes else (jvm_blocks[-1:] if jvm_blocks else [])
    selected_py = py_blocks if all_crashes else (py_blocks[-1:] if py_blocks else [])

    # Compiler / build / pytest / ruff / mypy diagnostics
    compiler_items: list[tuple[str | None, int | None, str]] = []
    gradle_headers: list[str] = []
    i = 0
    while i < len(normalized):
        _, _, msg = normalized[i]
        s = msg.strip()
        if s.startswith(("FAILURE: Build failed", "> Task ")) and ("FAILED" in s or "Build failed" in s):
            if s not in gradle_headers:
                gradle_headers.append(s)
            i += 1
            continue

        pm = PYTEST_FAILED_RE.match(s)
        if pm:
            rel = _to_repo_rel(pm.group(1), repo_root, all_repo_files_desc)
            if rel or pm.group(1).endswith(".py"):
                compiler_items.append((rel, None, s))
                i += 1
                continue

        matched_err: tuple[str | None, int, str, str] | None = None
        for rx in (KOTLINC_URI_RE, KOTLINC_REL_RE, JAVAC_ERR_RE, LINT_ERR_RE):
            m = rx.match(s)
            if m:
                raw_path = m.group(1)
                lno = int(m.group(2))
                desc = m.group(4) if m.lastindex == 4 else m.group(3)
                rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)
                matched_err = (rel, lno, desc, raw_path)
                break

        if matched_err:
            rel, lno, desc, raw_path = matched_err
            disp = f"{rel}:{lno}" if rel else f"{raw_path}:{lno}"
            entry_lines = [f"e: {disp} {desc}"]
            j = i + 1
            while j < len(normalized) and j <= i + 4:
                ns = normalized[j][2].strip()
                if (
                    ns
                    and not ns.startswith(("e: ", "> Task ", "FAILURE:", "w: ", "at "))
                    and any(
                        k in ns
                        for k in ("Actual", "Expected", "Candidate", "found", "required", "Argument", "^")
                    )
                ):
                    entry_lines.append("   " + ns)
                    j += 1
                    continue
                break
            compiler_items.append((rel, lno, "\n".join(entry_lines)))
            i = j
            continue

        dm = PY_DIAG_RE.match(s)
        if dm:
            raw_path = dm.group(1)
            lno = int(dm.group(2))
            desc = dm.group(4)
            rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)
            if rel:
                compiler_items.append((rel, lno, f"{rel}:{lno}: {desc}"))
                i += 1
                continue

        i += 1

    if not selected_jvm and not selected_py and not compiler_items and not gradle_headers:
        return ParsedCrash(
            found=False,
            trace_kind="build",
            trace="",
            files=[],
            all_files_count=0,
            hotspots="",
            project_frames=0,
            system_frames_stripped=0,
            obfuscated=False,
        )

    out_trace_sections: list[str] = []
    ordered_root_cause_hits: list[tuple[str, int | None]] = []
    obfuscated_frames = 0
    total_project_frames = 0
    total_system_frames = 0

    def _flush_skipped(lines: list[str], count: int) -> int:
        if count > 0:
            lines.append(f"  ... [скрыто {count} системных фреймов]")
        return 0

    # 1. Process JVM blocks (Caused by: reversed -> deepest cause first)
    jvm_cause_hits: list[list[tuple[str, int | None]]] = []
    for btype, blines in selected_jvm:
        sec_lines: list[str] = []
        skipped = 0
        cur_cause: list[tuple[str, int | None]] = []

        for ln in blines:
            s = ln.strip()
            fm = JVM_FRAME_RE.match(s)
            if fm:
                fqn = fm.group(1)
                src = fm.group(2)
                lno = int(fm.group(3)) if fm.group(3) else None
                res = resolve_jvm_frame(fqn, src, lno)
                if res is not None:
                    skipped = _flush_skipped(sec_lines, skipped)
                    rel, eff_lno, is_inlined = res
                    total_project_frames += 1
                    cur_cause.append((rel, eff_lno))
                    if is_inlined:
                        sec_lines.append(f"  at {fqn} [inlined in {rel}]")
                    elif eff_lno is not None:
                        sec_lines.append(f"  at {fqn} ({rel}:{eff_lno})")
                    else:
                        sec_lines.append(f"  at {fqn} ({rel})")
                else:
                    skipped += 1
                    total_system_frames += 1
                    if src == "SourceFile" or OBF_RE.match(fqn.rsplit(".", 1)[0]):
                        obfuscated_frames += 1
                continue

            if JVM_MORE_RE.match(s):
                continue

            if s.startswith(("Caused by:", "Suppressed:")):
                skipped = _flush_skipped(sec_lines, skipped)
                if cur_cause:
                    jvm_cause_hits.append(cur_cause)
                    cur_cause = []
                sec_lines.append(s)
                continue

            skipped = _flush_skipped(sec_lines, skipped)
            sec_lines.append(s)

        skipped = _flush_skipped(sec_lines, skipped)
        if cur_cause:
            jvm_cause_hits.append(cur_cause)

        title = "ANR" if btype == "anr" else "Crash / Exception"
        out_trace_sections.append(f"[{title}]\n" + "\n".join(sec_lines))

    for hits in reversed(jvm_cause_hits):
        ordered_root_cause_hits.extend(hits)

    # 2. Process Python tracebacks (earliest chained cause first, deepest frame in each first)
    for blines in selected_py:
        sec_lines = []
        skipped = 0
        py_segments: list[list[tuple[str, int | None]]] = []
        cur_seg: list[tuple[str, int | None]] = []

        j = 0
        while j < len(blines):
            ln = blines[j]
            s = ln.strip()
            fm = PY_FRAME_RE.match(ln)
            if fm:
                raw_path = fm.group(1)
                lno = int(fm.group(2))
                func = fm.group(3)
                rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)

                # Consume optional indented code line + caret line attached to this frame
                extra_code: list[str] = []
                if j + 1 < len(blines) and blines[j + 1].startswith("    ") and not PY_FRAME_RE.match(blines[j + 1]):
                    extra_code.append(blines[j + 1])
                    j += 1
                    if j + 1 < len(blines) and blines[j + 1].startswith("    ") and set(blines[j + 1].strip()) <= {"^", "~"}:
                        extra_code.append(blines[j + 1])
                        j += 1

                if rel is not None:
                    skipped = _flush_skipped(sec_lines, skipped)
                    total_project_frames += 1
                    cur_seg.append((rel, lno))
                    in_part = f", in {func}" if func else ""
                    sec_lines.append(f'  File "{rel}", line {lno}{in_part}')
                    sec_lines.extend(extra_code)
                else:
                    skipped += 1
                    total_system_frames += 1
                j += 1
                continue

            if PY_CHAIN_RE.match(s):
                skipped = _flush_skipped(sec_lines, skipped)
                if cur_seg:
                    py_segments.append(cur_seg)
                    cur_seg = []
                sec_lines.append(s)
                j += 1
                continue

            skipped = _flush_skipped(sec_lines, skipped)
            sec_lines.append(ln)
            j += 1

        skipped = _flush_skipped(sec_lines, skipped)
        if cur_seg:
            py_segments.append(cur_seg)

        for seg in py_segments:
            ordered_root_cause_hits.extend(reversed(seg))

        out_trace_sections.append("[Python Traceback]\n" + "\n".join(sec_lines))

    # 3. Compiler / Build / Lint diagnostics
    if gradle_headers or compiler_items:
        glines = list(gradle_headers[:5])
        for rel, lno, text in compiler_items[:15]:
            glines.append(text)
            if rel:
                ordered_root_cause_hits.append((rel, lno))
        out_trace_sections.append("[Build / Compiler / Lint]\n" + "\n".join(glines))

    ordered_files: list[str] = []
    file_lines_map: dict[str, list[int]] = {}
    for rel, lno in ordered_root_cause_hits:
        if rel not in ordered_files:
            ordered_files.append(rel)
        if lno is not None:
            lst = file_lines_map.setdefault(rel, [])
            if lno not in lst and len(lst) < 5:
                lst.append(lno)

    suspect_files = ordered_files[:max_files]
    hotspot_lines: list[str] = []
    for rel in suspect_files:
        lns = file_lines_map.get(rel, [])
        if lns:
            hotspot_lines.append(f"- `{rel}` (строки: {', '.join(str(x) for x in lns)})")
        else:
            hotspot_lines.append(f"- `{rel}`")

    has_jvm = bool(selected_jvm or gradle_headers or any(f.endswith((".kt", ".java", ".kts")) for f in ordered_files))
    has_py = bool(selected_py or any(f.endswith(".py") for f in ordered_files))
    if has_py and not has_jvm:
        trace_kind: Literal["jvm", "python", "mixed", "build"] = "python"
    elif has_jvm and not has_py:
        trace_kind = "jvm"
    elif has_py and has_jvm:
        trace_kind = "mixed"
    else:
        trace_kind = "build"

    return ParsedCrash(
        found=True,
        trace_kind=trace_kind,
        trace="\n\n".join(out_trace_sections),
        files=suspect_files,
        all_files_count=len(ordered_files),
        hotspots="\n".join(hotspot_lines),
        project_frames=total_project_frames,
        system_frames_stripped=total_system_frames,
        obfuscated=(total_project_frames == 0 and obfuscated_frames >= 2),
    )


def _build_prompt(stack: StackKind, trace_kind: str) -> str:
    use_python = trace_kind == "python" or (stack == "python" and trace_kind != "jvm")
    if use_python:
        intro = (
            "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff). "
            "Найди корневую причину сбоя/ошибки ниже и предложи минимальный фикс."
        )
        env_rule = (
            "- Системные и библиотечные фреймы уже удалены. НЕ обвиняй Python/библиотеки, "
            "если код проекта нарушает их контракт (типы, кодировки, пути, ресурсы, edge-cases)."
        )
    else:
        intro = (
            "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines). "
            "Найди корневую причину сбоя/ошибки ниже и предложи минимальный фикс."
        )
        env_rule = (
            "- Системные фреймы уже удалены. НЕ обвиняй фреймворк/ОС, если код проекта нарушает "
            "его контракт (lifecycle, nullability, Main-thread, CancellationException, Compose stability, race condition)."
        )

    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        f"{env_rule}\n"
        "- Сначала кратко (1–3 строки) укажи корневую причину и точный сценарий сбоя.\n"
        "- Затем выдай ТОЛЬКО минимальное исправление строго внутри ОДНОГО markdown-блока ```text в формате:\n"
        f"{PATCH_BLOCK_INSTRUCTIONS}\n"
        "Для создания нового файла используй формат:\n"
        f"{WRITE_BLOCK_INSTRUCTIONS}\n"
        "(Поле [sha:...] копируй из метаданных.)\n"
        "- Если ключевого файла не хватает в контексте — не угадывай, явно укажи, какие файлы добрать."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-fix", description="Extract crash/traceback context and suspect files for AI")
    p.add_argument("--logcat", action="store_true", help="Pull latest crash/ANR directly from adb")
    p.add_argument("-s", "--serial", default="", help="ADB device serial")
    p.add_argument("--all", action="store_true", help="Include all crash blocks instead of only the latest")
    p.add_argument("--pkg", action="append", default=[], dest="extra_pkgs", help="Extra project package prefix (repeatable)")
    p.add_argument("--max-files", type=int, default=8, help="Max suspect files to pack (default: 8)")
    p.add_argument("--no-git", action="store_true", help="Skip recent git log hints for suspect files")
    p.add_argument("--trace-only", action="store_true", help="Print only cleaned trace & resolved files")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags log or code")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend debugging prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("source_file", nargs="?", default="", help="Optional crash log file path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_files < 1:
        print(f"❌ --max-files должно быть >= 1, получено: {args.max_files}", file=sys.stderr)
        return 2
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)
    merged_pkgs = list(dict.fromkeys([*cfg.extra_packages, *args.extra_pkgs]))

    raw_input = ""
    input_src = ""
    if args.source_file:
        src_path = Path(args.source_file)
        if not src_path.is_file():
            print(f"❌ Файл не найден: {args.source_file}", file=sys.stderr)
            return 1
        raw_input = src_path.read_text(encoding="utf-8", errors="replace")
        input_src = f"file:{args.source_file}"
    elif args.logcat:
        adb_buf = read_adb_logcat(args.serial)
        if not adb_buf:
            print(
                "❌ Не удалось получить краш из adb logcat (проверьте подключение устройства / -s SERIAL).",
                file=sys.stderr,
            )
            return 1
        raw_input = adb_buf
        input_src = "adb-logcat"
    elif not sys.stdin.isatty():
        raw_input = sys.stdin.read()
        input_src = "stdin"
    else:
        raw_input = read_clipboard()
        input_src = "clipboard"

    if input_src == "clipboard" and is_outgoing_prompt(raw_input):
        parsed = ParsedCrash(False, "build", "", [], 0, "", 0, 0, False)
    else:
        parsed = parse_crash_log(
            raw_input,
            repo_root,
            all_crashes=args.all,
            max_files=args.max_files,
            extra_pkgs=merged_pkgs,
        )

    if not parsed.found and input_src == "clipboard":
        adb_buf = read_adb_logcat(args.serial)
        if adb_buf:
            print("ℹ️  В буфере нет стектрейса — проверяю adb logcat...", file=sys.stderr)
            parsed = parse_crash_log(
                adb_buf,
                repo_root,
                all_crashes=args.all,
                max_files=args.max_files,
                extra_pkgs=merged_pkgs,
            )
            if parsed.found:
                input_src = "adb-logcat(auto)"

    if not parsed.found:
        print(f"❌ Стектрейс, ANR или ошибка сборки не найдены (источник: {input_src}).", file=sys.stderr)
        if stack == "android":
            print(
                "   Скопируйте лог из Logcat/Gradle или подключите устройство и выполните 'ai-fix --logcat'.",
                file=sys.stderr,
            )
        else:
            print("   Передайте лог в stdin, укажите файл или скопируйте traceback/pytest в буфер.", file=sys.stderr)
        return 1

    if parsed.obfuscated:
        print("⚠️  Похоже на R8/ProGuard-обфускацию (SourceFile / минифицированные пакеты).", file=sys.stderr)
        print("   Сначала деобфусцируйте лог через retrace с вашим mapping.txt, затем передайте в ai-fix.", file=sys.stderr)

    if args.trace_only:
        print(
            f"=== Источник: {input_src} | Проектных фреймов: {parsed.project_frames} "
            f"| Скрыто системных: {parsed.system_frames_stripped} ==="
        )
        print(parsed.trace)
        if parsed.hotspots:
            print(
                f"\n=== Точки падения (root cause first, показано до {args.max_files} из {parsed.all_files_count}) ==="
            )
            print(parsed.hotspots)
        return 0

    git_hints = ""
    if not args.no_git and parsed.files:
        hint_lines: list[str] = []
        for f in parsed.files[:4]:
            log_out = run_git(repo_root, ["log", "-n", "3", "--oneline", "--", f])
            if log_out:
                joined = " | ".join(log_out.splitlines())
                hint_lines.append(f"  - `{f}`: {joined}")
        if hint_lines:
            git_hints = "### Недавние коммиты по подозреваемым файлам\n" + "\n".join(hint_lines)

    sha_block = format_sha_block(repo_root, parsed.files, limit=30) if parsed.files else ""

    packed_code = ""
    if parsed.files:
        packed_code = pack_files_markdown(
            repo_root,
            parsed.files,
            line_numbers=True,
            ignore_pattern=get_repomix_ignores(stack, cfg.extra_excludes),
        )
    else:
        print(
            "⚠️  Проектные файлы в стектрейсе не найдены (попробуйте --pkg <ваш.пакет>). Отправляю очищенные заголовки ошибки.",
            file=sys.stderr,
        )

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(stack, parsed.trace_kind))
    if packed_code:
        sections.append(packed_code)
    if git_hints:
        sections.append(git_hints)
    if sha_block:
        sections.append(sha_block)
    if parsed.hotspots:
        sections.append(f"### Точки падения (root cause first)\n{parsed.hotspots}")
    fence = "`" * 3
    sections.append(f"### Очищенный лог ошибки (системные фреймы удалены)\n{fence}text\n{parsed.trace}\n{fence}")

    output = "\n\n".join(sections)

    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    summary = (
        f"✅ [{input_src} | файлов: {len(parsed.files)} | скрыто системных фреймов: "
        f"{parsed.system_frames_stripped}] Скопировано!"
    )
    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint="Совет: 'ai-fix --max-files 4'.",
    )


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/commands/gradle.py
````python
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ai_kit.core.android import infer_app_packages
from ai_kit.core.config import load_config

LOG_DIR = Path(tempfile.gettempdir()) / "ai-logs"
ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

NOISE_PATTERNS = (
    re.compile(r"^\s*$"),
    re.compile(r"^> Configuring project\b"),
    re.compile(r"^> Resolving dependencies\b"),
    re.compile(r"^> Transform\b"),
    re.compile(r"^Download(ing)?\s+https?://"),
    re.compile(r"^\s*<-+>\s*$"),
    re.compile(r"^> Task\s+:.*?\s+(UP-TO-DATE|NO-SOURCE|FROM-CACHE)$"),
    re.compile(r"^Starting a Gradle Daemon"),
    re.compile(r"^Daemon will be stopped"),
    re.compile(r"^Calculating task graph\b"),
    re.compile(r"^Reusing configuration cache"),
    re.compile(r"^Configuration cache entry\b"),
    re.compile(r"^Type-safe project accessors is an incubating feature"),
)


def _is_java_home(path: Path) -> bool:
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = path / "bin" / exe_name
    return java_bin.is_file() and os.access(java_bin, os.X_OK)


def _read_gradle_java_home(project_root: Path) -> Path | None:
    for props in (project_root / "gradle.properties", Path.home() / ".gradle" / "gradle.properties"):
        if not props.is_file():
            continue
        try:
            for raw_line in props.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if line.startswith("org.gradle.java.home="):
                    val = line.split("=", 1)[1].strip().replace("\\:", ":").replace("\\\\", "\\")
                    p = Path(val).expanduser()
                    if _is_java_home(p):
                        return p
        except OSError:
            pass
    return None


def build_java_env(project_root: Path) -> dict[str, str]:
    env = os.environ.copy()

    existing = env.get("JAVA_HOME")
    if existing and _is_java_home(Path(existing)):
        return env

    from_props = _read_gradle_java_home(project_root)
    if from_props:
        env["JAVA_HOME"] = str(from_props)
        env["PATH"] = f"{from_props / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        return env

    java_in_path = shutil.which("java", path=env.get("PATH"))
    if java_in_path and not (sys.platform == "darwin" and Path(java_in_path) == Path("/usr/bin/java")):
        return env

    home = Path.home()
    candidates: list[Path] = []

    if Path("/usr/libexec/java_home").is_file():
        try:
            res = subprocess.run(
                ["/usr/libexec/java_home"],
                check=False,
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                candidates.append(Path(res.stdout.strip()))
        except (subprocess.SubprocessError, OSError):
            pass

    for root, pattern in [
        (home / ".jdks", "*"),
        (Path("/usr/lib/jvm"), "*"),
        (Path("/Library/Java/JavaVirtualMachines"), "*/Contents/Home"),
        (Path("/opt/homebrew/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (Path("/usr/local/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (home / ".local/share/JetBrains/Toolbox/apps", "*/jbr"),
        (home / "Library/Application Support/JetBrains/Toolbox/apps", "*/Contents/jbr/Contents/Home"),
        (home / ".local/share/mise/installs/java", "*"),
        (home / ".asdf/installs/java", "*"),
    ]:
        if root.is_dir():
            candidates.extend(sorted(root.glob(pattern), reverse=True))

    candidates.extend([
        Path("/snap/android-studio/current/jbr"),
        Path("/opt/android-studio/jbr"),
        Path("/usr/local/android-studio/jbr"),
        home / "android-studio/jbr",
        Path("/Applications/Android Studio.app/Contents/jbr/Contents/Home"),
        home / "Applications/Android Studio.app/Contents/jbr/Contents/Home",
        home / ".sdkman/candidates/java/current",
    ])

    for cand in candidates:
        if _is_java_home(cand):
            env["JAVA_HOME"] = str(cand)
            env["PATH"] = f"{cand / 'bin'}{os.pathsep}{env.get('PATH', '')}"
            return env

    return env


def find_gradle_cmd(start_dir: Path) -> tuple[list[str], Path]:
    cur = start_dir.resolve()
    wrapper_name = "gradlew.bat" if os.name == "nt" else "gradlew"
    while True:
        wrapper = cur / wrapper_name
        if wrapper.is_file():
            return [str(wrapper)], cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return ["gradle"], start_dir.resolve()


def cleanup_old_logs() -> None:
    if not LOG_DIR.exists():
        return
    cutoff = time.time() - 86400
    for f in LOG_DIR.glob("gradle-*.log"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def normalize_path(text: str, project_root: Path) -> str:
    root_str = str(project_root).rstrip("/") + "/"
    text = text.replace(f"file://{root_str}", "")
    text = text.replace("file:///", "/")
    return text.replace(root_str, "")


def trim_stacktrace(trace: str, pkg_prefixes: list[str]) -> list[str]:
    lines = [ln.rstrip() for ln in trace.strip().splitlines() if ln.strip()]
    if not lines:
        return []
    out = [lines[0]]
    omitted = 0
    kept_app = 0
    noise_markers = (
        "org.junit.",
        "junit.framework.",
        "kotlinx.coroutines.test.",
        "java.lang.reflect.",
        "jdk.internal.",
        "io.mockk.",
        "org.mockito.",
        "com.sun.proxy.",
        "app.cash.turbine.",
    )
    for line in lines[1:]:
        is_frame = line.lstrip().startswith("at ")
        is_app = any(p in line for p in pkg_prefixes) if pkg_prefixes else False
        is_noise_frame = any(x in line for x in noise_markers)
        if not is_frame or is_app or (not is_noise_frame and kept_app == 0):
            if omitted > 0:
                out.append(f"    [... {omitted} framework frames omitted]")
                omitted = 0
            out.append("  " + line.strip())
            if is_app:
                kept_app += 1
            if len(out) >= 12:
                break
        else:
            omitted += 1
    if omitted > 0 and len(out) < 12:
        out.append(f"    [... {omitted} framework frames omitted]")
    return out


def parse_fresh_junit_xml(
    project_root: Path, start_time: float, pkg_prefixes: list[str]
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for xml_path in project_root.glob("**/build/test-results/**/TEST-*.xml"):
        try:
            if xml_path.stat().st_mtime < start_time - 2.0:
                continue
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for tc in root.findall("testcase"):
                fail_el = tc.find("failure")
                if fail_el is None:
                    fail_el = tc.find("error")
                if fail_el is None:
                    continue
                cls = tc.attrib.get("classname", "")
                name = tc.attrib.get("name", "")
                prefixes = list(pkg_prefixes)
                if "." in cls:
                    prefixes.append(".".join(cls.split(".")[:2]))
                msg = fail_el.attrib.get("message", "").strip()
                trace = fail_el.text or ""
                failures.append({
                    "test": f"{cls.split('.')[-1]}.{name}",
                    "message": msg or (trace.splitlines()[0] if trace else "Failed"),
                    "trace": trim_stacktrace(trace, prefixes),
                })
        except (OSError, ET.ParseError):
            continue
    return failures


def _parse_cli_args(raw_args: list[str]) -> tuple[bool, bool, int, list[str]]:
    raw_mode = False
    show_warnings = False
    max_lines = 120
    gradle_args: list[str] = []

    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--raw":
            raw_mode = True
        elif a == "--warnings":
            show_warnings = True
        elif a == "--max-lines" or a.startswith("--max-lines="):
            if a.startswith("--max-lines="):
                val_str = a.split("=", 1)[1]
            else:
                if i + 1 >= len(raw_args):
                    raise ValueError("--max-lines требует целочисленный аргумент >= 1")
                i += 1
                val_str = raw_args[i]
            try:
                max_lines = int(val_str)
            except ValueError as exc:
                raise ValueError(f"Некорректное значение --max-lines: {val_str}") from exc
            if max_lines < 1:
                raise ValueError(f"--max-lines должно быть >= 1, получено: {max_lines}")
        else:
            gradle_args.append(a)
        i += 1
    return raw_mode, show_warnings, max_lines, gradle_args


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    try:
        raw_mode, show_warnings, max_lines, gradle_args = _parse_cli_args(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    gradle_cmd, project_root = find_gradle_cmd(Path.cwd())
    if gradle_cmd == ["gradle"] and not shutil.which("gradle"):
        print("❌ Ни ./gradlew, ни глобальный gradle не найдены в текущем проекте.", file=sys.stderr)
        return 1

    java_env = build_java_env(project_root)

    if raw_mode:
        return subprocess.run(gradle_cmd + gradle_args, check=False, cwd=project_root, env=java_env).returncode

    if not any(arg.startswith("--console") for arg in gradle_args):
        gradle_args.append("--console=plain")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_old_logs()
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = LOG_DIR / f"gradle-{ts}-{os.getpid()}.log"

    start_time = time.time()
    proc = subprocess.Popen(
        gradle_cmd + gradle_args,
        cwd=project_root,
        env=java_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    raw_lines: list[str] = []
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            if proc.stdout is not None:
                for line in proc.stdout:
                    lf.write(line)
                    raw_lines.append(ANSI_RE.sub("", line.rstrip("\r\n")))
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        rc = proc.wait()
    elapsed = time.time() - start_time

    executed_tasks = 0
    cached_tasks = 0
    failed_tasks: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []
    what_went_wrong: list[str] = []
    actionable_summary = ""
    test_summary = ""

    in_what_went_wrong = False
    in_overload_candidates = 0
    in_dagger_block = 0

    for line in raw_lines:
        if any(p.match(line) for p in NOISE_PATTERNS):
            if "UP-TO-DATE" in line or "FROM-CACHE" in line or "NO-SOURCE" in line:
                cached_tasks += 1
            continue

        m_task = re.match(r"^> Task\s+(:\S+)(?:\s+(FAILED))?$", line)
        if m_task:
            if m_task.group(2) == "FAILED":
                failed_tasks.append(m_task.group(1))
            else:
                executed_tasks += 1
            continue

        if line.startswith("* What went wrong:"):
            in_what_went_wrong = True
            continue
        if in_what_went_wrong:
            if line.startswith(("* Try:", "* Exception is:", "BUILD ")):
                in_what_went_wrong = False
            elif not line.strip().startswith("> Run with") and "See the report at:" not in line:
                what_went_wrong.append(normalize_path(line.strip(), project_root))
            continue

        m_act = re.match(r"^(\d+\s+actionable tasks:.*)$", line)
        if m_act:
            actionable_summary = m_act.group(1)
            continue

        m_ts = re.match(r"^(\d+\s+tests completed,\s+\d+\s+failed.*)$", line)
        if m_ts:
            test_summary = m_ts.group(1)
            continue

        if line.startswith("e: "):
            in_overload_candidates = 0
            err = normalize_path(line[3:].strip(), project_root)
            errors.append(err)
            if "None of the following candidates is applicable" in err:
                in_overload_candidates = 2
            elif "[Dagger/" in err:
                in_dagger_block = 6
            continue

        if in_overload_candidates > 0:
            errors.append("  " + line.strip())
            in_overload_candidates -= 1
            continue

        if in_dagger_block > 0:
            if line.startswith("  ") or "is injected at" in line or "is requested at" in line:
                errors.append("  " + normalize_path(line.strip(), project_root))
                in_dagger_block -= 1
                continue
            in_dagger_block = 0

        if re.match(r"^.+?\.(?:java|kt):\d+: error:", line) or "[ksp]" in line or "[Dagger/" in line:
            errors.append(normalize_path(line.strip(), project_root))
            continue

        if line.startswith("w: "):
            warnings.append(normalize_path(line[3:].strip(), project_root))
            continue

        if re.match(r"^.+?\.(?:kt|java):\d+:\d+:\s+.+\[.+\]$", line):
            errors.append(normalize_path(line.strip(), project_root))

    dedup_errors: dict[str, int] = {}
    for err in errors:
        dedup_errors[err] = dedup_errors.get(err, 0) + 1

    dedup_warnings = list(dict.fromkeys(warnings))

    if rc == 0:
        parts = [f"✅ gradle ok ({elapsed:.1f}s)"]
        if actionable_summary:
            parts.append(actionable_summary)
        else:
            parts.append(f"tasks: {executed_tasks} executed, {cached_tasks} up-to-date/cached")
        if test_summary:
            parts.append(test_summary)
        if dedup_warnings:
            parts.append(f"warnings: {len(dedup_warnings)}")
        print(" | ".join(parts))
        if show_warnings and dedup_warnings:
            print("Warnings:")
            for w in dedup_warnings[:10]:
                print(f"  - {w}")
            if len(dedup_warnings) > 10:
                print(f"  [+{len(dedup_warnings) - 10} more in {log_path}]")
        else:
            log_path.unlink(missing_ok=True)
        return 0

    out_lines = [
        f"❌ gradle FAILED (exit {rc}, {elapsed:.1f}s)"
        + (f" | failed tasks: {', '.join(failed_tasks)}" if failed_tasks else "")
    ]
    if test_summary:
        out_lines.append(f"Tests: {test_summary}")

    if dedup_errors:
        out_lines.append(f"\nErrors ({len(dedup_errors)} unique / {len(errors)} total):")
        for err, cnt in list(dedup_errors.items())[:25]:
            suffix = f" (+{cnt - 1} duplicate)" if cnt > 1 else ""
            out_lines.append(f"  - {err}{suffix}")
        if len(dedup_errors) > 25:
            out_lines.append(f"  [+{len(dedup_errors) - 25} more unique errors in raw log]")

    cfg = load_config(project_root)
    pkg_prefixes = infer_app_packages(project_root, cfg.extra_packages)
    xml_failures = parse_fresh_junit_xml(project_root, start_time, pkg_prefixes)
    if xml_failures:
        out_lines.append(f"\nFailed tests ({len(xml_failures)}):")
        for fail in xml_failures[:12]:
            msg_str = str(fail["message"])
            out_lines.append(f"  ✗ {fail['test']}: {msg_str[:220]}")
            trace_lines = fail["trace"]
            if isinstance(trace_lines, list):
                for tr in trace_lines[1:7]:
                    out_lines.append(f"  {tr}")

    if what_went_wrong and not dedup_errors and not xml_failures:
        out_lines.append("\nRoot cause:")
        for w in what_went_wrong[:12]:
            out_lines.append(f"  {w}")

    if not dedup_errors and not xml_failures and not what_went_wrong:
        tail = [normalize_path(ln, project_root) for ln in raw_lines[-25:] if ln.strip()]
        out_lines.append("\nLast log lines:")
        out_lines.extend(f"  {ln}" for ln in tail)

    out_lines.append(f"\n[Raw log ({len(raw_lines)} lines): {log_path}]")

    if len(out_lines) > max_lines:
        if max_lines == 1:
            out_lines = [f"[Raw log ({len(raw_lines)} lines): {log_path}]"]
        elif max_lines == 2:
            out_lines = [
                f"  [... truncated to {max_lines} lines]",
                f"[Raw log ({len(raw_lines)} lines): {log_path}]",
            ]
        else:
            out_lines = out_lines[: max_lines - 2] + [
                f"  [... truncated to {max_lines} lines]",
                f"[Raw log ({len(raw_lines)} lines): {log_path}]",
            ]

    print("\n".join(out_lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/commands/test.py
````python
from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output, pick_with_fzf
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import file_sha8, find_module_root, find_repo_root, git_ls_files, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

FZF_PREVIEW = 'bat --style=numbers --color=always --line-range :120 {} 2>/dev/null || sed -n "1,120p" {}'

ROLE_SUFFIXES = (
    "RepositoryImpl", "Repository", "Repo", "ViewModel", "UseCase", "Interactor",
    "Mapper", "Validator", "Reducer", "Store", "Manager", "Handler", "Controller",
    "Parser", "Serializer", "DataSource", "Service", "Client", "Factory", "Helper",
    "Screen", "Fragment", "Activity", "Adapter", "Delegate",
)

KT_STACK_MARKERS = (
    ("JUnit5", r"junit-jupiter|useJUnitPlatform"),
    ("JUnit4", r"junit:junit|libs\.junit\b|libs\.junit4"),
    ("MockK", r"mockk"),
    ("Mockito", r"mockito"),
    ("Turbine", r"turbine"),
    ("coroutines-test", r"kotlinx-coroutines-test|coroutines\.test"),
    ("Truth", r"com\.google\.truth|truth"),
    ("AssertJ", r"assertj"),
    ("Kotest", r"kotest"),
    ("Robolectric", r"robolectric"),
    ("Compose UI Test", r"ui-test-junit4"),
    ("kotlin.test", r"kotlin-test|kotlin\.test"),
)

PY_STACK_MARKERS = (
    ("pytest", r"\bpytest\b"),
    ("pytest-asyncio", r"pytest-asyncio"),
    ("pytest-mock", r"pytest-mock"),
    ("unittest", r"\bunittest\b"),
    ("hypothesis", r"\bhypothesis\b"),
    ("httpx", r"\bhttpx\b"),
    ("respx", r"\brespx\b"),
    ("ruff", r"\bruff\b"),
    ("mypy", r"\bmypy\b"),
)

KT_SYS_SKIP = (
    "android.", "androidx.", "java.", "javax.", "kotlin.", "kotlinx.",
    "dagger.", "hilt.", "org.koin.", "com.google.", "okhttp3.", "retrofit2.", "coil.",
)


@dataclass(slots=True)
class TestAnalysis:
    lang: Literal["python", "kotlin"]
    target: str
    module: str
    existing_test: str | None
    existing_test_sha: str
    expected_test_path: str
    sample_test: str | None
    role: str | None
    stack: list[str]
    helpers: list[str]
    dep_files: list[str]
    dep_snippets: str
    verify_cmd: str
    diff_note: str


def _is_python_test_path(rel: str) -> bool:
    p = Path(rel)
    parts = p.parts
    if any(part in ("tests", "test") for part in parts):
        return True
    name = p.name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _is_python_source_file(rel: str) -> bool:
    p = Path(rel)
    if p.suffix != ".py":
        return False
    if p.name in ("__init__.py", "setup.py", "conftest.py"):
        return False
    return not _is_python_test_path(rel)


def _is_kotlin_main_file(rel: str) -> bool:
    return rel.endswith((".kt", ".java")) and any(
        s in f"/{rel}" for s in ("/src/main/", "/src/commonMain/", "/src/androidMain/")
    )


def _all_repo_source_files(repo_root: Path, stack: StackKind) -> list[str]:
    if stack == "python":
        files = git_ls_files(repo_root, ["*.py"])
        if not files:
            files = [
                p.relative_to(repo_root).as_posix()
                for p in repo_root.rglob("*.py")
                if not any(part in (".git", ".venv", "venv", "__pycache__", "build", "dist") for part in p.parts)
            ]
        return sorted(files)

    files = git_ls_files(repo_root, ["*.kt", "*.java"])
    if not files:
        files = [
            p.relative_to(repo_root).as_posix()
            for p in repo_root.rglob("*")
            if p.suffix in (".kt", ".java") and not any(part in (".git", "build", ".gradle") for part in p.parts)
        ]
    return sorted(files)


def _pick_changed_target(repo_root: Path, stack: StackKind) -> str | None:
    diff_raw = run_git(repo_root, ["diff", "--name-only"])
    cached_raw = run_git(repo_root, ["diff", "--cached", "--name-only"])
    changed = list(dict.fromkeys([*diff_raw.splitlines(), *cached_raw.splitlines()]))

    if stack == "python":
        candidates = [f for f in changed if _is_python_source_file(f)]
        all_pool = [f for f in _all_repo_source_files(repo_root, "python") if _is_python_source_file(f)]
        hint = "ai-test apply"
    else:
        candidates = [f for f in changed if f.endswith(".kt") and _is_kotlin_main_file(f)]
        all_pool = [f for f in _all_repo_source_files(repo_root, "android") if f.endswith(".kt") and _is_kotlin_main_file(f)]
        hint = "ai-test AuthViewModel"

    if candidates:
        if len(candidates) == 1:
            print(f"ℹ️  Автовыбор изменённого файла: {candidates[0]}", file=sys.stderr)
            return candidates[0]
        picked = pick_with_fzf(candidates, prompt="ai-test (изменённые)> ", preview_cmd=FZF_PREVIEW, height="60%")
        if picked:
            return picked[0]
        if sys.stdin.isatty():
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return None
        print(f"ℹ️  Найдено {len(candidates)} изменённых файлов, беру первый: {candidates[0]}", file=sys.stderr)
        return candidates[0]

    if all_pool and sys.stdin.isatty():
        picked = pick_with_fzf(all_pool, prompt="ai-test> ", preview_cmd=FZF_PREVIEW, height="75%")
        if picked:
            return picked[0]
        print("ℹ️  Выбор отменён.", file=sys.stderr)
        return None

    print(f"❌ Укажите класс, модуль или путь: {hint}", file=sys.stderr)
    return None


def resolve_target(query: str, repo_root: Path, stack: StackKind) -> tuple[str | None, int]:
    """Return (relative_path, exit_code)."""
    q = query.strip()
    cand_path = Path(q)
    if cand_path.exists():
        p = cand_path.resolve()
        if p.is_file() and p.is_relative_to(repo_root):
            return p.relative_to(repo_root).as_posix(), 0

    lang_is_py = stack == "python" or q.endswith(".py")
    if q.endswith((".kt", ".java")):
        lang_is_py = False

    if lang_is_py:
        all_py = _all_repo_source_files(repo_root, "python")
        main_files = [f for f in all_py if _is_python_source_file(f)]
        q_stem = Path(q).stem if q.endswith(".py") else q
        stripped = False
        if q_stem.startswith("test_") and len(q_stem) > 5:
            q_stem = q_stem[5:]
            stripped = True
        elif q_stem.endswith("_test") and len(q_stem) > 5:
            q_stem = q_stem[:-5]
            stripped = True
    else:
        all_jvm = _all_repo_source_files(repo_root, "android")
        main_files = [f for f in all_jvm if _is_kotlin_main_file(f)]
        q_stem = Path(q).stem if q.endswith((".kt", ".java")) else q
        stripped = False
        for suf in ("Tests", "Test"):
            if q_stem.endswith(suf) and len(q_stem) > len(suf) + 1:
                q_stem = q_stem[: -len(suf)]
                stripped = True
                break

    exact = [f for f in main_files if Path(f).stem.lower() == q_stem.lower()]
    matches = exact
    if not matches:
        matches = [
            f for f in main_files
            if q.lower().replace("\\", "/") in f.lower() or Path(f).stem.lower().endswith(q_stem.lower())
        ]
    if not matches:
        matches = [f for f in main_files if q_stem.lower() in Path(f).stem.lower()]

    if len(matches) == 1:
        if stripped:
            print(f"ℹ️  Распознал имя теста — беру исходник: {matches[0]}", file=sys.stderr)
        return matches[0], 0

    if len(matches) > 1:
        picked = pick_with_fzf(matches[:25], prompt="Уточните файл> ", preview_cmd=FZF_PREVIEW, height="60%")
        if picked:
            return picked[0], 0
        if sys.stdin.isatty():
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return None, 0
        print("⚠️  Найдено несколько совпадений — укажите точный путь:", file=sys.stderr)
        for m in matches[:20]:
            print(f"  {m}", file=sys.stderr)
        return None, 1

    scope = "проекте" if lang_is_py else "src/(main|commonMain|androidMain)"
    print(f"❌ Не удалось найти исходный файл для '{query}' в {scope}.", file=sys.stderr)
    return None, 1


def extract_kotlin_signatures(file_path: Path, max_lines: int = 38) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[str] = []
    in_multiline_comment = False
    in_header_params = False
    paren_depth = 0
    brace_depth = 0

    for ln in raw:
        st = ln.strip()
        if in_multiline_comment:
            if "*/" in st:
                in_multiline_comment = False
            continue
        if st.startswith("/*"):
            if "*/" not in st:
                in_multiline_comment = True
            continue
        if not st or st.startswith(("//", "import ")):
            continue
        if st.startswith("package "):
            out.append(st)
            continue

        is_type_decl = bool(re.match(
            r"^(?:(?:public|internal|open|abstract|sealed|data|value|enum|annotation|fun)\s+)*"
            r"(?:class|interface|object)\s+[A-Z]",
            st,
        ))
        is_member = (brace_depth <= 1) and not re.match(r"^(?:private|protected)\b", st) and bool(re.match(
            r"^(?:(?:override|suspend|inline|operator|infix|open|abstract|internal|public|const)\s+)*"
            r"(?:fun|val|var)\s+",
            st,
        ))
        is_enum_entry = (
            brace_depth == 1
            and bool(re.match(r"^[A-Z][A-Z0-9_]*\s*[,(;]?", st))
            and any("enum class" in x for x in out)
        )

        if in_header_params:
            out.append(ln.rstrip())
            paren_depth += st.count("(") - st.count(")")
            brace_depth += st.count("{") - st.count("}")
            if paren_depth <= 0:
                in_header_params = False
        elif is_type_decl or is_member or is_enum_entry:
            clean_ln = ln.rstrip()
            if re.search(r"\bfun\s+", st) and "{" in clean_ln:
                clean_ln = clean_ln[: clean_ln.index("{")].rstrip() + " { ... }"
            elif re.search(r"\bfun\s+", st) and "=" in clean_ln and "->" not in clean_ln.split("=", 1)[1][:10]:
                clean_ln = clean_ln[: clean_ln.index("=")].rstrip() + " = ..."
            out.append(clean_ln)
            if "(" in st and st.count("(") > st.count(")"):
                in_header_params = True
                paren_depth = st.count("(") - st.count(")")
            brace_depth += st.count("{") - st.count("}")
        else:
            brace_depth += st.count("{") - st.count("}")
            brace_depth = max(brace_depth, 0)

        if len(out) >= max_lines:
            out.append("// ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_parts: list[str] = []
    posonly = list(node.args.posonlyargs)
    regular = list(node.args.args)
    all_pos = posonly + regular
    defaults_offset = len(all_pos) - len(node.args.defaults)

    for idx, arg in enumerate(all_pos):
        s = arg.arg
        if arg.annotation is not None:
            s += f": {ast.unparse(arg.annotation)}"
        d_idx = idx - defaults_offset
        if d_idx >= 0:
            s += f" = {ast.unparse(node.args.defaults[d_idx])}"
        args_parts.append(s)
        if posonly and idx == len(posonly) - 1:
            args_parts.append("/")

    if node.args.vararg is not None:
        va = "*" + node.args.vararg.arg
        if node.args.vararg.annotation is not None:
            va += f": {ast.unparse(node.args.vararg.annotation)}"
        args_parts.append(va)
    elif node.args.kwonlyargs:
        args_parts.append("*")

    for kw, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
        ks = kw.arg
        if kw.annotation is not None:
            ks += f": {ast.unparse(kw.annotation)}"
        if kw_def is not None:
            ks += f" = {ast.unparse(kw_def)}"
        args_parts.append(ks)

    if node.args.kwarg is not None:
        ka = "**" + node.args.kwarg.arg
        if node.args.kwarg.annotation is not None:
            ka += f": {ast.unparse(node.args.kwarg.annotation)}"
        args_parts.append(ka)

    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    decs = [f"{indent}@{ast.unparse(d)}" for d in node.decorator_list]
    sig = f"{indent}{prefix}{node.name}({', '.join(args_parts)}){ret}: ..."
    return "\n".join([*decs, sig]) if decs else sig


def extract_python_signatures(file_path: Path, max_lines: int = 45) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return "\n".join(raw.splitlines()[:max_lines])

    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                out.append(_format_py_func_sig(node))
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                out.append(f"@{ast.unparse(dec)}")
            bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
            out.append(f"class {node.name}{bases}:")
            body_added = False
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    ann = ast.unparse(item.annotation)
                    val = f" = {ast.unparse(item.value)}" if item.value is not None else ""
                    out.append(f"    {item.target.id}: {ann}{val}")
                    body_added = True
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name in ("__init__", "__call__")
                ):
                    out.append(_format_py_func_sig(item, indent="    "))
                    body_added = True
            if not body_added:
                out.append("    ...")
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and not node.target.id.startswith("_")
        ):
            out.append(f"{node.target.id}: {ast.unparse(node.annotation)} = ...")

        if len(out) >= max_lines:
            out = out[:max_lines]
            out.append("# ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


def _analyze_python(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str,
    no_deps: bool,
    max_deps: int,
) -> TestAnalysis:
    target_path = repo_root / target_rel
    target_text = target_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    target_stem = target_path.stem

    all_py = _all_repo_source_files(repo_root, "python")
    all_tests = [f for f in all_py if _is_python_test_path(f) and Path(f).name != "conftest.py"]

    prefix_count = sum(1 for f in all_tests if Path(f).name.startswith("test_"))
    suffix_count = sum(1 for f in all_tests if Path(f).name.endswith("_test.py"))
    use_suffix = suffix_count > prefix_count

    existing_test: str | None = None
    for cand_name in (f"test_{target_stem}.py", f"{target_stem}_test.py"):
        hits = [f for f in all_tests if Path(f).name == cand_name]
        if hits:
            existing_test = hits[0]
            break

    test_fname = f"{target_stem}_test.py" if use_suffix else f"test_{target_stem}.py"
    expected_test_path = f"tests/{test_fname}"

    sample_test: str | None = None
    if sample_override:
        sp = Path(sample_override).resolve()
        if sp.is_file() and sp.is_relative_to(repo_root):
            sample_test = sp.relative_to(repo_root).as_posix()
    elif not existing_test and all_tests:
        def score_py_test(rel: str) -> tuple[int, int]:
            try:
                n_lines = sum(1 for _ in (repo_root / rel).open("r", encoding="utf-8", errors="ignore"))
            except OSError:
                n_lines = 0
            size_score = 0 if 25 <= n_lines <= 250 else (1 if 15 <= n_lines <= 380 else 3)
            return (size_score, abs(n_lines - 90))

        pool = sorted(all_tests, key=score_py_test)
        sample_test = pool[0]

    cfg_texts: list[str] = []
    for cfg_name in ("pyproject.toml", "setup.cfg", "requirements.txt", "requirements-dev.txt"):
        cp = repo_root / cfg_name
        if cp.is_file():
            cfg_texts.append(cp.read_text(encoding="utf-8", errors="ignore"))
    combined_cfg = "\n".join(cfg_texts)
    detected_stack = [name for name, rx in PY_STACK_MARKERS if re.search(rx, combined_cfg, re.IGNORECASE)]
    if not detected_stack:
        detected_stack = ["pytest"]

    helpers = [f for f in all_py if Path(f).name == "conftest.py"][:2]

    dep_files: list[str] = []
    dep_snippets_list: list[str] = []
    if not no_deps and max_deps > 0:
        mod_map: dict[str, str] = {}
        for f in all_py:
            if f == target_rel:
                continue
            p = Path(f)
            parts = list(p.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            mod_map[".".join(parts)] = f
            if parts[0] == "src" and len(parts) > 1:
                mod_map[".".join(parts[1:])] = f

        cand_deps: list[str] = []

        def add_py_dep(rel_f: str | None) -> None:
            if rel_f and rel_f != target_rel and rel_f not in cand_deps:
                cand_deps.append(rel_f)

        try:
            tree = ast.parse(target_text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        add_py_dep(mod_map.get(alias.name))
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        base_dir = Path(target_rel).parent
                        for _ in range(node.level - 1):
                            base_dir = base_dir.parent
                        if node.module:
                            mod_base = base_dir / node.module.replace(".", "/")
                            for rel_cand in (
                                mod_base.with_suffix(".py").as_posix(),
                                (mod_base / "__init__.py").as_posix(),
                            ):
                                if rel_cand in all_py:
                                    add_py_dep(rel_cand)
                            for alias in node.names:
                                sub_cand = (mod_base / f"{alias.name}.py").as_posix()
                                if sub_cand in all_py:
                                    add_py_dep(sub_cand)
                        else:
                            for alias in node.names:
                                for rel_cand in (
                                    (base_dir / f"{alias.name}.py").as_posix(),
                                    (base_dir / alias.name / "__init__.py").as_posix(),
                                ):
                                    if rel_cand in all_py:
                                        add_py_dep(rel_cand)
                    elif node.module:
                        add_py_dep(mod_map.get(node.module))
                        for alias in node.names:
                            add_py_dep(mod_map.get(f"{node.module}.{alias.name}"))
        except SyntaxError:
            pass

        dep_files = cand_deps[:max_deps]
        total_chars = 0
        for df in dep_files:
            sig = extract_python_signatures(repo_root / df)
            if not sig:
                continue
            block = f"# {df}\n{sig}"
            if total_chars + len(block) > 4500:
                break
            dep_snippets_list.append(block)
            total_chars += len(block)

    existing_sha = ""
    if existing_test:
        existing_sha = file_sha8(repo_root / existing_test) or ""

    test_target_path = existing_test or expected_test_path
    verify_cmd = f"pytest -q {test_target_path}"
    diff_out = run_git(repo_root, ["diff", "--stat", "--", target_rel])
    diff_note = diff_out.splitlines()[0].strip() if diff_out else ""

    return TestAnalysis(
        lang="python",
        target=target_rel,
        module=".",
        existing_test=existing_test,
        existing_test_sha=existing_sha,
        expected_test_path=expected_test_path,
        sample_test=sample_test,
        role=None,
        stack=detected_stack,
        helpers=helpers,
        dep_files=dep_files,
        dep_snippets="\n\n".join(dep_snippets_list),
        verify_cmd=verify_cmd,
        diff_note=diff_note,
    )


def _analyze_kotlin(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str,
    android_test: bool,
    no_deps: bool,
    max_deps: int,
) -> TestAnalysis:
    target_path = repo_root / target_rel
    target_text = target_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    target_stem = target_path.stem

    all_files = _all_repo_source_files(repo_root, "android")
    mod_root = find_module_root(repo_root, target_rel)
    mod_rel = "." if mod_root == repo_root else mod_root.relative_to(repo_root).as_posix()

    def gradle_module_path(m_rel: str) -> str:
        return "" if m_rel == "." else ":" + m_rel.replace("/", ":")

    srcset_m = re.search(
        r"/src/(main|commonMain|androidMain)/(kotlin|java)/(.+)/[^/]+\.(?:kt|java)$",
        "/" + target_rel,
    )
    src_set = srcset_m.group(1) if srcset_m else "main"
    lang_dir = srcset_m.group(2) if srcset_m else "kotlin"
    pkg_dir = srcset_m.group(3) if srcset_m else ""
    pkg_name = pkg_dir.replace("/", ".")

    pm = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", target_text, re.MULTILINE)
    if pm:
        pkg_name = pm.group(1)

    if android_test:
        test_src_set = "androidTest"
    elif src_set == "commonMain":
        test_src_set = "commonTest"
    elif src_set == "androidMain":
        test_src_set = "androidUnitTest" if (mod_root / "src" / "androidUnitTest").exists() else "test"
    else:
        test_src_set = "test"

    test_marker = f"/src/{test_src_set}/"
    all_tests = [
        f for f in all_files
        if test_marker in f and f.endswith(".kt") and Path(f).stem.endswith(("Test", "Tests"))
    ]
    mod_tests = [f for f in all_tests if (mod_rel == "." or f.startswith(mod_rel + "/"))]

    tests_plural = sum(1 for f in mod_tests if Path(f).stem.endswith("Tests"))
    tests_single = sum(
        1 for f in mod_tests if Path(f).stem.endswith("Test") and not Path(f).stem.endswith("Tests")
    )
    suffix = "Tests" if tests_plural > tests_single else "Test"

    existing_test: str | None = None
    for cand_stem in (f"{target_stem}Test", f"{target_stem}Tests"):
        hits = [f for f in mod_tests if Path(f).stem == cand_stem] or [
            f for f in all_tests if Path(f).stem == cand_stem
        ]
        if hits:
            existing_test = hits[0]
            break

    prefix_part = (
        target_rel.split(f"/src/{src_set}/", 1)[0]
        if f"/src/{src_set}/" in target_rel
        else (mod_rel if mod_rel != "." else "")
    )
    if pkg_dir:
        expected_test_path = f"{prefix_part}/src/{test_src_set}/{lang_dir}/{pkg_dir}/{target_stem}{suffix}.kt".lstrip("/")
    else:
        expected_test_path = f"{prefix_part}/src/{test_src_set}/{lang_dir}/{target_stem}{suffix}.kt".lstrip("/")

    target_role: str | None = None
    for r in ROLE_SUFFIXES:
        if target_stem.endswith(r):
            target_role = "Repository" if r == "RepositoryImpl" else r
            break

    sample_test: str | None = None
    if sample_override:
        sp = Path(sample_override).resolve()
        if sp.is_file() and sp.is_relative_to(repo_root):
            sample_test = sp.relative_to(repo_root).as_posix()
    elif not existing_test:
        def score_kt_test(rel: str) -> tuple[int, int, int, int, int]:
            try:
                n_lines = sum(1 for _ in (repo_root / rel).open("r", encoding="utf-8", errors="ignore"))
            except OSError:
                n_lines = 0
            size_score = 0 if 35 <= n_lines <= 240 else (1 if 20 <= n_lines <= 380 else 3)
            same_mod = 0 if (mod_rel == "." or rel.startswith(mod_rel + "/")) else 1
            same_pkg = 0 if (pkg_dir and f"/{pkg_dir}/" in ("/" + rel)) else 1
            stem = Path(rel).stem
            base = stem[:-5] if stem.endswith("Tests") else stem[:-4]
            same_role = 0 if (target_role and target_role.lower() in base.lower()) else 1
            return (same_pkg, same_role, same_mod, size_score, abs(n_lines - 110))

        pool = [
            f for f in all_tests
            if "Rule" not in Path(f).stem and "Fake" not in Path(f).stem and "Mock" not in Path(f).stem
        ]
        if pool:
            pool.sort(key=score_kt_test)
            sample_test = pool[0]

    gradle_texts: list[str] = []
    for gf in (
        mod_root / "build.gradle.kts",
        mod_root / "build.gradle",
        repo_root / "gradle" / "libs.versions.toml",
        repo_root / "build.gradle.kts",
    ):
        if gf.is_file():
            gradle_texts.append(gf.read_text(encoding="utf-8", errors="ignore"))
    combined_gradle = "\n".join(gradle_texts)
    detected_stack = [name for name, rx in KT_STACK_MARKERS if re.search(rx, combined_gradle, re.IGNORECASE)]

    helper_hints: list[str] = []
    uses_coroutines = bool(
        re.search(
            r"\b(suspend\s+fun|viewModelScope|CoroutineScope|Flow|StateFlow|SharedFlow|Dispatchers)\b",
            target_text,
        )
    )
    if uses_coroutines:
        rule_hits = [
            f for f in all_files
            if re.search(r"(MainDispatcher|TestDispatcher|CoroutineRule|DispatcherRule).*\.(kt|java)$", f)
        ]
        rule_hits.sort(key=lambda f: 0 if (mod_rel != "." and f.startswith(mod_rel + "/")) else 1)
        helper_hints = rule_hits[:2]

    dep_files: list[str] = []
    dep_snippets_list: list[str] = []
    if not no_deps and max_deps > 0:
        src_files = [f for f in all_files if f != target_rel and _is_kotlin_main_file(f)]
        fqn_to_file: dict[str, str] = {}
        pkg_stem_to_file: dict[tuple[str, str], str] = {}
        srcset_re = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+)\.(?:kt|java)$")
        for f in src_files:
            m = srcset_re.search("/" + f)
            if m:
                fp = m.group(1).replace("/", ".")
                fs = m.group(2)
                fqn_to_file[f"{fp}.{fs}"] = f
                pkg_stem_to_file[(fp, fs)] = f

        imported_fqns = re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)(?:\s+as\s+\w+)?\s*$", target_text, re.MULTILINE)
        cand_files: list[str] = []

        def add_dep(rel_f: str | None) -> None:
            if rel_f and rel_f != target_rel and rel_f not in cand_files:
                cand_files.append(rel_f)

        # Find class/interface declaration block without arbitrary 2500-char cutoff
        decl_m = re.search(r"\b(?:class|interface|object)\s+[A-Z]", target_text)
        header_slice = target_text[decl_m.start() : decl_m.start() + 2500] if decl_m else target_text[:2500]

        for fqn in imported_fqns:
            if fqn.startswith(KT_SYS_SKIP):
                continue
            f_rel = fqn_to_file.get(fqn)
            if f_rel:
                cls_name = fqn.rsplit(".", 1)[-1]
                if re.search(rf"\b{re.escape(cls_name)}\b", header_slice):
                    add_dep(f_rel)

        for t_name in re.findall(r":\s*(?:List<|Set<|Flow<|StateFlow<)?([A-Z][A-Za-z0-9_]+)", header_slice):
            if (pkg_name, t_name) in pkg_stem_to_file:
                add_dep(pkg_stem_to_file[(pkg_name, t_name)])

        for fqn in imported_fqns:
            if len(cand_files) >= max_deps:
                break
            if fqn.startswith(KT_SYS_SKIP):
                continue
            add_dep(fqn_to_file.get(fqn))

        dep_files = cand_files[:max_deps]
        total_chars = 0
        for df in dep_files:
            sig = extract_kotlin_signatures(repo_root / df)
            if not sig:
                continue
            block = f"// {df}\n{sig}"
            if total_chars + len(block) > 4500:
                break
            dep_snippets_list.append(block)
            total_chars += len(block)

    existing_sha = ""
    if existing_test:
        existing_sha = file_sha8(repo_root / existing_test) or ""

    g_mod = gradle_module_path(mod_rel)
    if android_test:
        test_task = "connectedDebugAndroidTest"
    elif src_set == "commonMain":
        test_task = "allTests"
    else:
        test_task = "testDebugUnitTest"

    test_fqn = f"{pkg_name}.{target_stem}{suffix}" if pkg_name else f"{target_stem}{suffix}"
    if test_task == "allTests":
        verify_cmd = f"ai-gradle {g_mod}:allTests" if g_mod else "ai-gradle allTests"
    else:
        verify_cmd = (
            f'ai-gradle {g_mod}:{test_task} --tests "{test_fqn}"'
            if g_mod
            else f'ai-gradle {test_task} --tests "{test_fqn}"'
        )

    diff_out = run_git(repo_root, ["diff", "--stat", "--", target_rel])
    diff_note = diff_out.splitlines()[0].strip() if diff_out else ""

    return TestAnalysis(
        lang="kotlin",
        target=target_rel,
        module=mod_rel,
        existing_test=existing_test,
        existing_test_sha=existing_sha,
        expected_test_path=expected_test_path,
        sample_test=sample_test,
        role=target_role,
        stack=detected_stack,
        helpers=helper_hints,
        dep_files=dep_files,
        dep_snippets="\n\n".join(dep_snippets_list),
        verify_cmd=verify_cmd,
        diff_note=diff_note,
    )


def analyze_target(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str = "",
    android_test: bool = False,
    no_deps: bool = False,
    max_deps: int = 5,
) -> TestAnalysis:
    if target_rel.endswith(".py"):
        return _analyze_python(
            repo_root,
            target_rel,
            sample_override=sample_override,
            no_deps=no_deps,
            max_deps=max_deps,
        )
    return _analyze_kotlin(
        repo_root,
        target_rel,
        sample_override=sample_override,
        android_test=android_test,
        no_deps=no_deps,
        max_deps=max_deps,
    )


def _build_prompt(meta: TestAnalysis) -> str:
    if meta.existing_test:
        patch_block = PATCH_BLOCK_INSTRUCTIONS.replace(
            "путь/от/корня/репозитория [sha:xxxxxxxx]",
            f"{meta.existing_test} [sha:{meta.existing_test_sha}]",
        )
        action_rules = "\n".join([
            f"- Существующий тест уже приложен: `{meta.existing_test}` [sha:{meta.existing_test_sha}].",
            "- Дополни или обнови его без удаления актуальных проверок.",
            "- Выдай ТОЛЬКО правки строго внутри ОДНОГО markdown-блока ```text:",
            patch_block,
        ])
    else:
        write_block = WRITE_BLOCK_INSTRUCTIONS.replace(
            "путь/от/корня/репозитория",
            meta.expected_test_path,
        ).replace(
            "полное содержимое нового файла",
            "полное содержимое файла",
        )
        lines = [f"- Создай новый тестовый файл строго по пути `{meta.expected_test_path}`."]
        if meta.sample_test:
            lines.append(
                f"- Повторяй стиль, именование, импорты и структуру эталонного теста `{meta.sample_test}`."
            )
        lines.extend([
            "- Выдай ТОЛЬКО файл теста строго внутри ОДНОГО markdown-блока ```text:",
            write_block,
        ])
        action_rules = "\n".join(lines)

    if meta.lang == "python":
        intro = (
            f"Ты Senior Python-разработчик (pytest, stdlib, typing). "
            f"Напиши надёжные unit-тесты для модуля `{meta.target}`."
        )
        behavior_rule = (
            "- Проверяй реальное поведение: happy path, граничные случаи (пустой ввод, ошибки ОС/subprocess, "
            "CRLF/кодировки, пути вне корня). Используй tmp_path и monkeypatch вместо лишних моков."
        )
    else:
        intro = (
            f"Ты Senior Android-developer (Kotlin, Coroutines, Jetpack Compose). "
            f"Напиши надёжные unit-тесты для целевого класса `{meta.target}`."
        )
        behavior_rule = (
            "- Проверяй реальное поведение: happy path, граничные случаи, ошибки, гонки / отмену корутин "
            "(CancellationException) и переходы состояния. Избегай тавтологичных тестов и лишних моков."
        )

    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        "- Используй ТОЛЬКО библиотеки из обнаруженного стека (не выдумывай отсутствующие зависимости).\n"
        f"{behavior_rule}\n"
        "- Продакшен-код НЕ меняй (если в исходнике обнаружен явный баг, кратко укажи его отдельной строкой ДО блока кода).\n"
        f"{action_rules}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-test", description="Prepare context for writing unit tests")
    p.add_argument("-f", "--focus", default="", help="Extra focus / scenarios to cover")
    p.add_argument("--sample", default="", help="Explicit sibling test file as style reference")
    p.add_argument("--android-test", action="store_true", help="Target src/androidTest/ instead of src/test/")
    p.add_argument("--no-deps", action="store_true", help="Do not attach dependency signatures")
    p.add_argument("--max-deps", type=int, default=5, help="Max direct project dependencies (default: 5)")
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument("--dry-list", action="store_true", help="Show resolved metadata without packing or copying")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags code")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend test-writing prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("target", nargs="?", default="", help="Class/module name or path to source file")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_deps < 0:
        print(f"❌ --max-deps должно быть >= 0, получено: {args.max_deps}", file=sys.stderr)
        return 2
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    repo_stack = detect_stack(repo_root)

    if not args.target:
        target_file = _pick_changed_target(repo_root, repo_stack)
        if not target_file:
            return 0 if sys.stdin.isatty() else 1
    else:
        target_file, rc = resolve_target(args.target, repo_root, repo_stack)
        if target_file is None:
            return rc

    meta = analyze_target(
        repo_root,
        target_file,
        sample_override=args.sample,
        android_test=args.android_test,
        no_deps=args.no_deps,
        max_deps=args.max_deps,
    )

    if args.dry_list:
        role_note = f" (роль: {meta.role})" if meta.role else ""
        print(f"🎯 Исходник:        {meta.target}{role_note}")
        if meta.existing_test:
            print(f"🧪 Тест (обновить): {meta.existing_test} [sha:{meta.existing_test_sha}]")
        else:
            print(f"🆕 Тест (создать):  {meta.expected_test_path}")
            print(f"📎 Эталон стиля:    {meta.sample_test or '<не найден>'}")
        print(f"🧰 Стек тестов:     {', '.join(meta.stack) if meta.stack else '<не определён>'}")
        if meta.helpers:
            print(f"🛠  Хелперы/Rules:   {' '.join(meta.helpers)}")
        if meta.dep_files:
            print("🔗 Сигнатуры deps:")
            for df in meta.dep_files:
                print(f"   - {df}")
        print(f"▶️  Проверка:        {meta.verify_cmd}")
        return 0

    pack_list = [meta.target]
    if meta.existing_test:
        pack_list.append(meta.existing_test)
    elif meta.sample_test:
        pack_list.append(meta.sample_test)

    packed = pack_files_markdown(
        repo_root,
        pack_list,
        ignore_pattern=get_repomix_ignores(repo_stack, cfg.extra_excludes),
    )
    if not packed:
        print("❌ Не удалось упаковать целевой файл.", file=sys.stderr)
        return 1

    task_block = ""
    task_file = repo_root / ".ai" / "current-task.md"
    if not args.no_task and task_file.is_file():
        tc = "\n".join(task_file.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]).strip()
        if tc:
            task_block = f"### Контекст текущей задачи (.ai/current-task.md)\n{tc}"

    meta_lines = [f"- **Целевой файл:** `{meta.target}`"]
    if meta.stack:
        meta_lines.append(f"- **Стек тестов проекта:** {', '.join(meta.stack)}")
    if meta.helpers:
        meta_lines.append(f"- **Найденные test helpers/rules (используй при необходимости):** {' '.join(meta.helpers)}")
    if meta.diff_note:
        meta_lines.append(f"- **Есть локальные изменения:** {meta.diff_note}")

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(meta))
    sections.append(packed)
    if meta.dep_snippets:
        fence = "`" * 3
        lang_tag = "python" if meta.lang == "python" else "kotlin"
        sections.append(
            f"### Сигнатуры прямых зависимостей (без тел)\n{fence}{lang_tag}\n{meta.dep_snippets}\n{fence}"
        )
    sections.append("### Метаданные тестов\n" + "\n".join(meta_lines))
    if task_block:
        sections.append(task_block)
    if args.focus.strip():
        sections.append(f"### Особый фокус\n{args.focus.strip()}")

    output = "\n\n".join(sections)

    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    mode_label = f"обновить: {meta.existing_test}" if meta.existing_test else f"новый: {meta.expected_test_path}"
    rc = emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=f"✅ [{mode_label}] Скопировано!",
        large_hint=f"Совет: 'ai-test --no-deps {meta.target}'.",
    )
    if rc == 0 and not args.stdout:
        if meta.sample_test and not meta.existing_test:
            print(f"   Эталон стиля: {meta.sample_test}")
        print(f"   Проверка после Copy: {meta.verify_cmd}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
````

## File: src/ai_kit/core/android.py
````python
from __future__ import annotations

import re
from pathlib import Path

ANDROID_DIFF_EXCLUDES: tuple[str, ...] = (
    ":(top,exclude)*.lock",
    ":(top,exclude)*lockfile*",
    ":(top,exclude)package-lock.json",
    ":(top,exclude)*.jar",
    ":(top,exclude)*.aar",
    ":(top,exclude)*.apk",
    ":(top,exclude)*.aab",
    ":(top,exclude)*.klib",
    ":(top,exclude)*.keystore",
    ":(top,exclude)*.jks",
    ":(top,exclude)*.p12",
    ":(top,exclude)*.pem",
    ":(top,exclude)local.properties",
    ":(top,exclude)keystore.properties",
    ":(top,exclude)google-services.json",
    ":(top,exclude).env*",
    ":(top,exclude)*.webp",
    ":(top,exclude)*.png",
    ":(top,exclude)*.jpg",
    ":(top,exclude)*.svg",
    ":(top,exclude)*.ttf",
    ":(top,exclude)*.otf",
    ":(top,exclude)*/drawable*/*.xml",
    ":(top,exclude)*/mipmap*/*",
    ":(top,exclude)*/values-*/strings.xml",
    ":(top,exclude)*/snapshots/*",
    ":(top,exclude)*paparazzi*",
    ":(top,exclude)*roborazzi*",
    ":(top,exclude)baseline-prof.txt",
    ":(top,exclude)*.prof",
    ":(top,exclude)*.profm",
    ":(top,exclude)build/*",
    ":(top,exclude)*/build/*",
    ":(top,exclude)*/build/generated/*",
    ":(top,exclude)*/ksp/*",
    ":(top,exclude)*/kapt/*",
    ":(top,exclude)*.pb.kt",
    ":(top,exclude)*.pb.java",
    ":(top,exclude)*compose_metrics*",
    ":(top,exclude).gradle/*",
    ":(top,exclude).idea/*",
    ":(top,exclude).cxx/*",
    ":(top,exclude)schemas/*",
    ":(top,exclude)*/schemas/*",
)

PYTHON_DIFF_EXCLUDES: tuple[str, ...] = (
    ":(top,exclude)*.lock",
    ":(top,exclude)uv.lock",
    ":(top,exclude)poetry.lock",
    ":(top,exclude)__pycache__/*",
    ":(top,exclude)*/__pycache__/*",
    ":(top,exclude)*.pyc",
    ":(top,exclude).pytest_cache/*",
    ":(top,exclude).ruff_cache/*",
    ":(top,exclude).mypy_cache/*",
    ":(top,exclude).venv/*",
    ":(top,exclude)venv/*",
    ":(top,exclude)dist/*",
    ":(top,exclude)build/*",
    ":(top,exclude)*.egg-info/*",
    ":(top,exclude).env*",
)

ANDROID_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/build/**",
    "**/.gradle/**",
    "**/.idea/**",
    "**/.cxx/**",
    "**/ksp/**",
    "**/kapt/**",
    "**/schemas/**",
    "**/snapshots/**",
    "**/*paparazzi*",
    "**/*roborazzi*",
    "**/*compose_metrics*",
    "**/drawable*/*.xml",
    "**/mipmap*/*",
    "**/values-*/strings.xml",
    "**/*.lock",
    "**/*lockfile*",
    "**/*.jar",
    "**/*.aar",
    "**/*.apk",
    "**/*.aab",
    "**/*.klib",
    "**/*.keystore",
    "**/*.jks",
    "**/*.p12",
    "**/*.pem",
    "**/local.properties",
    "**/keystore.properties",
    "**/google-services.json",
    "**/.env*",
    "**/*.webp",
    "**/*.png",
    "**/*.jpg",
    "**/*.svg",
    "**/*.ttf",
    "**/*.otf",
    "**/*.pb.kt",
    "**/*.pb.java",
    "baseline-prof.txt",
    "**/*.prof",
    "**/*.profm",
)

PYTHON_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/*.lock",
    "**/uv.lock",
    "**/poetry.lock",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.pytest_cache/**",
    "**/.ruff_cache/**",
    "**/.mypy_cache/**",
    "**/.venv/**",
    "**/venv/**",
    "**/dist/**",
    "**/build/**",
    "**/*.egg-info/**",
    "**/.env*",
    "**/htmlcov/**",
    "**/.coverage*",
)

GENERIC_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/*.lock",
    "**/*lockfile*",
    "**/.env*",
    "**/dist/**",
    "**/build/**",
    "**/*.png",
    "**/*.jpg",
    "**/*.webp",
)


def get_repomix_ignores(stack: str, extra_excludes: list[str] | None = None) -> str:
    if stack == "python":
        base = PYTHON_REPOMIX_IGNORES
    elif stack == "android":
        base = ANDROID_REPOMIX_IGNORES
    else:
        base = GENERIC_REPOMIX_IGNORES
    items = list(base)
    if extra_excludes:
        items.extend(extra_excludes)
    return ",".join(dict.fromkeys(items))


def infer_app_packages(project_root: Path, extra_packages: list[str] | None = None) -> list[str]:
    pkgs: list[str] = list(extra_packages or [])
    for cand in (project_root / "app" / "build.gradle.kts", project_root / "app" / "build.gradle"):
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(
                r'(?:namespace|applicationId)\s*=?\s*["\']([a-zA-Z0-9_.]+)["\']',
                txt,
            ):
                parts = m.group(1).split(".")
                if len(parts) >= 2:
                    pkgs.append(".".join(parts[:2]))
    return list(dict.fromkeys(pkgs))
````

## File: src/ai_kit/core/cli_io.py
````python
from __future__ import annotations

import os
import shutil
import subprocess
import sys

from ai_kit.core.clipboard import write_clipboard


def should_use_stdout(flag_stdout: bool) -> bool:
    return flag_stdout or (not sys.stdout.isatty()) or (os.environ.get("AI_AGENT") == "1")


def estimate_tokens(text: str) -> int:
    return len(text) // 3


def emit_output(
    output: str,
    *,
    to_stdout: bool,
    max_tokens: int,
    summary_line: str = "",
    large_hint: str = "",
) -> int:
    tokens = estimate_tokens(output)
    if tokens > max_tokens:
        hint = f" {large_hint}" if large_hint else ""
        print(
            f"⚠️  Большой контекст: ~{tokens} токенов (лимит {max_tokens}).{hint}",
            file=sys.stderr,
        )

    if should_use_stdout(to_stdout):
        sys.stdout.write(output if output.endswith("\n") else output + "\n")
        return 0

    if write_clipboard(output):
        if summary_line:
            print(f"{summary_line} (~{tokens} токенов)")
        else:
            print(f"✅ Скопировано! (~{tokens} токенов)")
        return 0

    print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
    sys.stdout.write(output if output.endswith("\n") else output + "\n")
    return 0


def pick_with_fzf(
    items: list[str],
    *,
    prompt: str,
    multi: bool = False,
    preview_cmd: str | None = None,
    height: str = "75%",
    extra_args: list[str] | None = None,
) -> list[str]:
    if not items or not shutil.which("fzf") or not sys.stdin.isatty():
        return []
    cmd = ["fzf", "--prompt", prompt, f"--height={height}", "--layout=reverse"]
    if multi:
        cmd.append("-m")
    if preview_cmd:
        cmd.extend(["--preview", preview_cmd])
    if extra_args:
        cmd.extend(extra_args)

    res = subprocess.run(
        cmd,
        check=False,
        input="\n".join(items),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return []
    return [line for line in res.stdout.splitlines() if line.strip()]
````

## File: src/ai_kit/core/git_repo.py
````python
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def run_git(repo_root: Path, args: list[str], timeout: int = 5) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def find_repo_root(start: Path | None = None, *, require_git: bool = True) -> Path | None:
    cwd = (start or Path.cwd()).resolve()
    try:
        res = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    except (subprocess.SubprocessError, OSError):
        pass
    return None if require_git else cwd


def norm_sha8(text: str) -> str:
    normalized = text.replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]


def file_sha8(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return norm_sha8(raw)
    except OSError:
        return None


def find_module_root(repo_root: Path, rel_path: str) -> Path:
    p = (repo_root / rel_path).resolve().parent
    while p != repo_root and p.is_relative_to(repo_root):
        if (p / "build.gradle.kts").exists() or (p / "build.gradle").exists():
            return p
        p = p.parent
    return repo_root


def git_ls_files(repo_root: Path, patterns: list[str] | None = None) -> list[str]:
    args = ["ls-files", *(patterns or [])]
    out = run_git(repo_root, args, timeout=10)
    return [line.strip() for line in out.splitlines() if line.strip()]


def format_sha_block(
    repo_root: Path,
    rel_paths: list[str],
    *,
    limit: int = 30,
    skip_if_over_limit: bool = False,
) -> str:
    if not rel_paths:
        return ""
    if skip_if_over_limit and len(rel_paths) > limit:
        return ""
    lines: list[str] = []
    for rel in rel_paths[:limit]:
        h = file_sha8(repo_root / rel)
        if h:
            lines.append(f"- `{rel}` `[sha:{h}]`")
    if not lines:
        return ""
    return "### Контрольные SHA (для ai-apply)\n" + "\n".join(lines)
````

## File: src/ai_kit/core/packer.py
````python
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_LANG_BY_EXT: dict[str, str] = {
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".java": "java",
    ".py": "python",
    ".toml": "toml",
    ".xml": "xml",
    ".json": "json",
    ".md": "markdown",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".sh": "bash",
}


def pack_files_markdown(
    repo_root: Path,
    rel_paths: list[str],
    *,
    line_numbers: bool = False,
    ignore_pattern: str = "",
) -> str:
    """Pack explicit repo-relative files via repomix, with pure-Python markdown fallback."""
    clean_paths = [p.strip() for p in rel_paths if p.strip()]
    if not clean_paths:
        return ""

    repomix_bin = shutil.which("repomix")
    if repomix_bin:
        cmd = [repomix_bin, "--stdin", "--stdout", "--style", "markdown"]
        if line_numbers:
            cmd.append("--output-show-line-numbers")
        if ignore_pattern:
            cmd.extend(["--ignore", ignore_pattern])
        try:
            res = subprocess.run(
                cmd,
                check=False,
                cwd=str(repo_root),
                input="\n".join(clean_paths) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.rstrip("\n")
            print(
                f"⚠️  repomix вернул код {res.returncode} — использую встроенный markdown-форматер.",
                file=sys.stderr,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(
                f"⚠️  Ошибка запуска repomix ({exc}) — использую встроенный markdown-форматер.",
                file=sys.stderr,
            )

    resolved_root = repo_root.resolve()
    sections: list[str] = ["# Files"]
    for rel in clean_paths:
        try:
            fp = (resolved_root / rel).resolve()
        except OSError:
            continue
        if not fp.is_relative_to(resolved_root) or not fp.is_file():
            continue
        raw = fp.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        if line_numbers:
            lines = raw.splitlines()
            body = "\n".join(f"{idx:4d}: {ln}" for idx, ln in enumerate(lines, 1))
        else:
            body = raw.rstrip("\n")
        lang = _LANG_BY_EXT.get(fp.suffix.lower(), "")
        fence = "`" * 4 if "```" in body else "`" * 3
        sections.append(f"## File: {rel}\n{fence}{lang}\n{body}\n{fence}")
    return "\n\n".join(sections) if len(sections) > 1 else ""
````

## File: tests/test_ctx.py
````python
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
````

## File: tests/test_fix.py
````python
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
````

## File: pyproject.toml
````toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "ai-kit"
version = "0.1.0"
description = "Personal AI developer CLI toolkit for Android/Kotlin workflows"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.6"]

[project.scripts]
ai-apply = "ai_kit.commands.apply:main"
# Раскомментируйте по мере переноса остальных скриптов:
ai-gradle = "ai_kit.commands.gradle:main"
ai-diff = "ai_kit.commands.diff:main"
ai-ctx = "ai_kit.commands.ctx:main"
ai-fix = "ai_kit.commands.fix:main"
ai-test = "ai_kit.commands.test:main"
# ai-lint = "ai_kit.commands.lint.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
````
