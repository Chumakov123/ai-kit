from __future__ import annotations

import os
import shutil
import subprocess


def _powershell_bin() -> str | None:
    cand = "powershell" if os.name == "nt" else "powershell.exe"
    return cand if shutil.which(cand) else None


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
    elif ps := _powershell_bin():
        cmd = [
            ps,
            "-NoProfile",
            "-Command",
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw",
        ]

    if not cmd:
        return ""
    try:
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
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
    elif ps := _powershell_bin():
        cmd = [
            ps,
            "-NoProfile",
            "-Command",
            (
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                "Set-Clipboard -Value ([Console]::In.ReadToEnd())"
            ),
        ]

    if not cmd:
        return False
    try:
        # DEVNULL не даёт xclip/wl-copy заблокировать stdout после fork
        res = subprocess.run(
            cmd,
            check=False,
            input=content,
            text=True,
            encoding="utf-8",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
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
            safe_title = title.replace("\\", "\\\\").replace('"', '\\"')
            safe_msg = message.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                ["osascript", "-e", f'display notification "{safe_msg}" with title "{safe_title}"'],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
    except (subprocess.SubprocessError, OSError):
        pass