from __future__ import annotations

import argparse
import subprocess
from unittest.mock import MagicMock

import pytest

from ai_kit.core.foundation import cli_io


def test_estimate_tokens() -> None:
    assert cli_io.estimate_tokens("") == 0
    assert cli_io.estimate_tokens("abcdef") == 2


def test_positive_int() -> None:
    assert cli_io.positive_int("1") == 1
    assert cli_io.positive_int(" 42\r\n") == 42

    for raw in ("", "abc"):
        with pytest.raises(argparse.ArgumentTypeError, match=r"^must be a positive integer$"):
            cli_io.positive_int(raw)

    for raw in ("0", "-3"):
        with pytest.raises(
            argparse.ArgumentTypeError, match=r"^must be a positive integer \(> 0\)$"
        ):
            cli_io.positive_int(raw)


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
