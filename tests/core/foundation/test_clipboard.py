from __future__ import annotations

import base64
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ai_kit.core.foundation import clipboard


def _which_only(*available: str) -> Callable[[str], str | None]:
    allowed = set(available)
    return lambda name: f"/usr/bin/{name}" if name in allowed else None


def _fail_if_called(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
    pytest.fail("subprocess.run не должен вызываться")


def test_powershell_bin_by_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.os, "name", "nt")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("powershell"))
    assert clipboard._powershell_bin() == "powershell"

    monkeypatch.setattr(clipboard.shutil, "which", _which_only("powershell.exe"))
    assert clipboard._powershell_bin() is None

    monkeypatch.setattr(clipboard.os, "name", "posix")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("powershell.exe"))
    assert clipboard._powershell_bin() == "powershell.exe"

    monkeypatch.setattr(clipboard.shutil, "which", _which_only("powershell"))
    assert clipboard._powershell_bin() is None


def test_read_clipboard_no_tool_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only())
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.read_clipboard() == ""


@pytest.mark.parametrize("wayland_value", [None, ""])
def test_read_clipboard_wl_paste_requires_wayland_display(
    monkeypatch: pytest.MonkeyPatch,
    wayland_value: str | None,
) -> None:
    if wayland_value is None:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    else:
        monkeypatch.setenv("WAYLAND_DISPLAY", wayland_value)
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("wl-paste"))
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.read_clipboard() == ""


_PS_READ_CMD = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw"


@pytest.mark.parametrize(
    ("available", "wayland_value", "os_name", "expected_cmd"),
    [
        (
            ("wl-paste", "pbpaste", "xclip", "xsel", "powershell.exe"),
            "wayland-0",
            "posix",
            ["wl-paste", "--no-newline"],
        ),
        (
            ("wl-paste", "pbpaste", "xclip", "xsel", "powershell.exe"),
            None,
            "posix",
            ["pbpaste"],
        ),
        (
            ("wl-paste", "pbpaste"),
            "",
            "posix",
            ["pbpaste"],
        ),
        (
            ("pbpaste", "xclip", "xsel", "powershell.exe"),
            "wayland-0",
            "posix",
            ["pbpaste"],
        ),
        (
            ("xclip", "xsel", "powershell.exe"),
            "wayland-0",
            "posix",
            ["xclip", "-o", "-selection", "clipboard"],
        ),
        (
            ("xsel", "powershell.exe"),
            None,
            "posix",
            ["xsel", "--clipboard", "--output"],
        ),
        (
            ("powershell.exe",),
            None,
            "posix",
            ["powershell.exe", "-NoProfile", "-Command", _PS_READ_CMD],
        ),
        (
            ("powershell",),
            None,
            "nt",
            ["powershell", "-NoProfile", "-Command", _PS_READ_CMD],
        ),
    ],
)
def test_read_clipboard_priority_and_commands(
    monkeypatch: pytest.MonkeyPatch,
    available: tuple[str, ...],
    wayland_value: str | None,
    os_name: str,
    expected_cmd: list[str],
) -> None:
    if wayland_value is None:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    else:
        monkeypatch.setenv("WAYLAND_DISPLAY", wayland_value)
    monkeypatch.setattr(clipboard.os, "name", os_name)
    monkeypatch.setattr(clipboard.shutil, "which", _which_only(*available))

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="привет\nмир"
        )

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.read_clipboard() == "привет\nмир"
    assert calls == [
        (
            expected_cmd,
            {
                "check": False,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 3,
            },
        )
    ]


def test_read_clipboard_nonzero_exit_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("pbpaste"))
    monkeypatch.setattr(
        clipboard.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout="stale"
        ),
    )
    assert clipboard.read_clipboard() == ""


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["pbpaste"], timeout=3),
        subprocess.SubprocessError("boom"),
        OSError("permission denied"),
    ],
)
def test_read_clipboard_suppresses_errors(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("pbpaste"))

    def fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise exc

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    assert clipboard.read_clipboard() == ""


def test_write_clipboard_no_tool_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only())
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.write_clipboard("hello") is False


@pytest.mark.parametrize("wayland_value", [None, ""])
def test_write_clipboard_wl_copy_requires_wayland_display(
    monkeypatch: pytest.MonkeyPatch,
    wayland_value: str | None,
) -> None:
    if wayland_value is None:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    else:
        monkeypatch.setenv("WAYLAND_DISPLAY", wayland_value)
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("wl-copy"))
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.write_clipboard("hello") is False


_PS_WRITE_CMD = (
    "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
    "Set-Clipboard -Value ([Console]::In.ReadToEnd())"
)


@pytest.mark.parametrize(
    ("available", "wayland_value", "os_name", "expected_cmd"),
    [
        (
            ("wl-copy", "pbcopy", "xclip", "xsel", "powershell.exe"),
            "wayland-1",
            "posix",
            ["wl-copy"],
        ),
        (
            ("wl-copy", "pbcopy", "xclip", "xsel", "powershell.exe"),
            None,
            "posix",
            ["pbcopy"],
        ),
        (
            ("wl-copy", "pbcopy"),
            "",
            "posix",
            ["pbcopy"],
        ),
        (
            ("pbcopy", "xclip", "xsel", "powershell.exe"),
            "wayland-1",
            "posix",
            ["pbcopy"],
        ),
        (
            ("xclip", "xsel", "powershell.exe"),
            "wayland-1",
            "posix",
            ["xclip", "-selection", "clipboard"],
        ),
        (
            ("xsel", "powershell.exe"),
            None,
            "posix",
            ["xsel", "--clipboard", "--input"],
        ),
        (
            ("powershell.exe",),
            None,
            "posix",
            ["powershell.exe", "-NoProfile", "-Command", _PS_WRITE_CMD],
        ),
        (
            ("powershell",),
            None,
            "nt",
            ["powershell", "-NoProfile", "-Command", _PS_WRITE_CMD],
        ),
    ],
)
def test_write_clipboard_priority_and_commands(
    monkeypatch: pytest.MonkeyPatch,
    available: tuple[str, ...],
    wayland_value: str | None,
    os_name: str,
    expected_cmd: list[str],
) -> None:
    if wayland_value is None:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    else:
        monkeypatch.setenv("WAYLAND_DISPLAY", wayland_value)
    monkeypatch.setattr(clipboard.os, "name", os_name)
    monkeypatch.setattr(clipboard.shutil, "which", _which_only(*available))

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.write_clipboard("текст") is True
    assert calls == [
        (
            expected_cmd,
            {
                "check": False,
                "input": "текст",
                "text": True,
                "encoding": "utf-8",
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "timeout": 3,
            },
        )
    ]


@pytest.mark.parametrize(
    "content",
    ["", "привет 🚀\nвторая строка", "line1\r\nline2\r\n"],
)
def test_write_clipboard_empty_unicode_and_crlf(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("pbcopy"))
    received: list[str] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        received.append(kwargs["input"])
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    assert clipboard.write_clipboard(content) is True
    assert received == [content]


def test_write_clipboard_nonzero_exit_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("xclip"))
    monkeypatch.setattr(
        clipboard.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(args=cmd, returncode=1),
    )
    assert clipboard.write_clipboard("data") is False


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["xclip"], timeout=3),
        subprocess.SubprocessError("boom"),
        OSError("no exec"),
    ],
)
def test_write_clipboard_suppresses_errors(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("xclip"))

    def fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise exc

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    assert clipboard.write_clipboard("data") is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell shim")
def test_read_clipboard_real_subprocess_utf8_crlf_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = tmp_path / "pbpaste_impl.py"
    helper.write_text(
        "import sys\nsys.stdout.buffer.write(b'hi\\r\\n\\xd0\\xbf\\xd1\\x80\\xff')\n",
        encoding="utf-8",
    )
    tool = tmp_path / "pbpaste"
    tool.write_text(
        f"#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} {shlex.quote(str(helper))}\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    assert clipboard.read_clipboard() == "hi\nпр\ufffd"


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell shim")
def test_write_clipboard_real_subprocess_utf8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = tmp_path / "captured.bin"
    helper = tmp_path / "pbcopy_impl.py"
    helper.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    tool = tmp_path / "pbcopy"
    tool.write_text(
        f"#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} "
        f"{shlex.quote(str(helper))} {shlex.quote(str(captured))}\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    assert clipboard.write_clipboard("текст\nстрока 2") is True
    assert captured.read_bytes().decode("utf-8") == "текст\nстрока 2"


def test_notify_user_no_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only())
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.notify_user("Title", "Message") is None


def test_notify_user_prefers_notify_send(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        clipboard.shutil, "which", _which_only("notify-send", "osascript")
    )
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    clipboard.notify_user("Заголовок", "Сообщение")
    assert calls == [
        (
            ["notify-send", "Заголовок", "Сообщение"],
            {
                "check": False,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "timeout": 3,
            },
        )
    ]


def test_notify_user_osascript_escapes_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("osascript"))
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    clipboard.notify_user('Say "Hi"', 'He said "ok"')
    assert calls == [
        (
            [
                "osascript",
                "-e",
                'display notification "He said \\"ok\\"" with title "Say \\"Hi\\""',
            ],
            {
                "check": False,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "timeout": 3,
            },
        )
    ]


def test_notify_user_osascript_escapes_backslashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("osascript"))
    calls: list[list[str]] = []

    def fake_run(
        cmd: list[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    clipboard.notify_user("dir\\", 'a\\"b')
    assert calls == [
        [
            "osascript",
            "-e",
            'display notification "a\\\\\\"b" with title "dir\\\\"',
        ]
    ]


@pytest.mark.parametrize("tool", ["notify-send", "osascript"])
@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["cmd"], timeout=3),
        subprocess.SubprocessError("boom"),
        OSError("fail"),
    ],
)
def test_notify_user_suppresses_errors(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    exc: Exception,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only(tool))

    def fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise exc

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    assert clipboard.notify_user("Title", "Message") is None


def test_confirm_step_notification_no_tool_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only())
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert clipboard.confirm_step_notification("Title", "Message") is None


@pytest.mark.parametrize("timeout_sec", [0, -5])
def test_confirm_step_notification_non_positive_timeout_returns_none(
    monkeypatch: pytest.MonkeyPatch,
    timeout_sec: int,
) -> None:
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("notify-send"))
    monkeypatch.setattr(clipboard.subprocess, "run", _fail_if_called)
    assert (
        clipboard.confirm_step_notification("Title", "Message", timeout_sec=timeout_sec)
        is None
    )


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("yes\n", 0, True),
        ("no\n", 0, False),
        ("", 0, None),
        ("dismissed\n", 0, None),
        ("yes\n", 1, None),
    ],
)
def test_confirm_step_notification_notify_send(
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    returncode: int,
    expected: bool | None,
) -> None:
    monkeypatch.setattr(
        clipboard.shutil,
        "which",
        _which_only("notify-send", "osascript", "powershell.exe"),
    )
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            args=cmd, returncode=returncode, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    result = clipboard.confirm_step_notification(
        "Шаг 3", "Подтвердить шаг?", timeout_sec=5
    )
    assert result is expected
    assert calls == [
        (
            [
                "notify-send",
                "-t",
                "5000",
                "--wait",
                "--action=yes=Yes",
                "--action=no=No",
                "Шаг 3",
                "Подтвердить шаг?",
            ],
            {
                "check": False,
                "stdin": subprocess.DEVNULL,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 8,
            },
        )
    ]


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("button returned:Yes, gave up:false\n", 0, True),
        ("button returned:No, gave up:false\n", 0, False),
        ("button returned:, gave up:true\n", 0, None),
        ("", 1, None),
    ],
)
def test_confirm_step_notification_osascript(
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    returncode: int,
    expected: bool | None,
) -> None:
    monkeypatch.setattr(
        clipboard.shutil, "which", _which_only("osascript", "powershell.exe")
    )
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            args=cmd, returncode=returncode, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    result = clipboard.confirm_step_notification(
        'Say "Hi"\\', 'Confirm "step"?', timeout_sec=10
    )
    assert result is expected
    assert calls == [
        (
            [
                "osascript",
                "-e",
                (
                    'display dialog "Confirm \\"step\\"?" with title "Say \\"Hi\\"\\\\" '
                    'buttons {"No", "Yes"} default button "Yes" giving up after 10'
                ),
            ],
            {
                "check": False,
                "stdin": subprocess.DEVNULL,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 13,
            },
        )
    ]


@pytest.mark.parametrize(
    ("os_name", "ps_bin"),
    [
        ("nt", "powershell"),
        ("posix", "powershell.exe"),
    ],
)
@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("6\r\n", 0, True),
        ("7\r\n", 0, False),
        ("-1\r\n", 0, None),
        ("", 1, None),
    ],
)
def test_confirm_step_notification_powershell(
    monkeypatch: pytest.MonkeyPatch,
    os_name: str,
    ps_bin: str,
    stdout: str,
    returncode: int,
    expected: bool | None,
) -> None:
    monkeypatch.setattr(clipboard.os, "name", os_name)
    monkeypatch.setattr(clipboard.shutil, "which", _which_only(ps_bin))
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            args=cmd, returncode=returncode, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    title = "Заголовок"
    message = 'Подтвердить "шаг"?'
    result = clipboard.confirm_step_notification(title, message, timeout_sec=12)
    assert result is expected

    title_b64 = base64.b64encode(title.encode("utf-8")).decode("ascii")
    msg_b64 = base64.b64encode(message.encode("utf-8")).decode("ascii")
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd[:3] == [ps_bin, "-NoProfile", "-Command"]
    assert "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8" in cmd[3]
    assert title_b64 in cmd[3]
    assert msg_b64 in cmd[3]
    assert "$ws.Popup($m, 12, $t, 36)" in cmd[3]
    assert kwargs == {
        "check": False,
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 15,
    }


@pytest.mark.parametrize("tool", ["notify-send", "osascript", "powershell.exe"])
@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["cmd"], timeout=18),
        subprocess.SubprocessError("boom"),
        OSError("fail"),
    ],
)
def test_confirm_step_notification_suppresses_errors(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    exc: Exception,
) -> None:
    monkeypatch.setattr(clipboard.os, "name", "posix")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only(tool))

    def fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise exc

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    assert clipboard.confirm_step_notification("Title", "Message") is None
