from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

from ai_kit.core.foundation.clipboard import write_clipboard

__all__ = [
    "emit_output",
    "estimate_tokens",
    "pick_with_fzf",
    "positive_int",
    "should_use_stdout",
]


def should_use_stdout(flag_stdout: bool) -> bool:
    return flag_stdout or (not sys.stdout.isatty()) or (os.environ.get("AI_AGENT") == "1")


def estimate_tokens(text: str) -> int:
    return len(text) // 3


def positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer (> 0)")
    return value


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
