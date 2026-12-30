from __future__ import annotations

import base64
import contextlib
import os
import shutil
import subprocess

_CLIPBOARD_TIMEOUT_SEC = 3


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _powershell_bin() -> str | None:
    cand = "powershell" if os.name == "nt" else "powershell.exe"
    return cand if shutil.which(cand) else None


def _resolve_clipboard_cmd(
    *,
    wayland: tuple[str, list[str]],
    macos: str,
    xclip_args: list[str],
    xsel_args: list[str],
    ps_command: str,
) -> list[str] | None:
    wl_bin, wl_args = wayland
    if shutil.which(wl_bin) and os.environ.get("WAYLAND_DISPLAY"):
        return [wl_bin, *wl_args]
    if shutil.which(macos):
        return [macos]
    if shutil.which("xclip"):
        return ["xclip", *xclip_args]
    if shutil.which("xsel"):
        return ["xsel", *xsel_args]
    if ps := _powershell_bin():
        return [ps, "-NoProfile", "-Command", ps_command]
    return None


def _run_clipboard(
    cmd: list[str],
    *,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str] | None:
    try:
        if input_text is None:
            res = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_CLIPBOARD_TIMEOUT_SEC,
            )
        else:
            # DEVNULL не даёт xclip/wl-copy заблокировать stdout после fork
            res = subprocess.run(
                cmd,
                check=False,
                input=input_text,
                text=True,
                encoding="utf-8",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_CLIPBOARD_TIMEOUT_SEC,
            )
    except (subprocess.SubprocessError, OSError):
        return None
    else:
        return res


def read_clipboard() -> str:
    cmd = _resolve_clipboard_cmd(
        wayland=("wl-paste", ["--no-newline"]),
        macos="pbpaste",
        xclip_args=["-o", "-selection", "clipboard"],
        xsel_args=["--clipboard", "--output"],
        ps_command="[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw",
    )
    if not cmd:
        return ""
    res = _run_clipboard(cmd)
    return res.stdout if res is not None and res.returncode == 0 else ""


def write_clipboard(content: str) -> bool:
    cmd = _resolve_clipboard_cmd(
        wayland=("wl-copy", []),
        macos="pbcopy",
        xclip_args=["-selection", "clipboard"],
        xsel_args=["--clipboard", "--input"],
        ps_command=(
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Set-Clipboard -Value ([Console]::In.ReadToEnd())"
        ),
    )
    if not cmd:
        return False
    res = _run_clipboard(cmd, input_text=content)
    return res is not None and res.returncode == 0


def notify_user(title: str, message: str) -> None:
    cmd: list[str] | None = None
    if shutil.which("notify-send"):
        cmd = ["notify-send", title, message]
    elif shutil.which("osascript"):
        safe_title = _escape_applescript(title)
        safe_msg = _escape_applescript(message)
        cmd = [
            "osascript",
            "-e",
            f'display notification "{safe_msg}" with title "{safe_title}"',
        ]
    if not cmd:
        return
    with contextlib.suppress(subprocess.SubprocessError, OSError):
        subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_CLIPBOARD_TIMEOUT_SEC,
        )


def _build_confirm_cmd(
    title: str,
    message: str,
    timeout_sec: int,
) -> tuple[str, list[str]] | None:
    if shutil.which("notify-send"):
        return (
            "notify-send",
            [
                "notify-send",
                "-t",
                str(timeout_sec * 1000),
                "--wait",
                "--action=yes=Yes",
                "--action=no=No",
                title,
                message,
            ],
        )
    if shutil.which("osascript"):
        safe_title = _escape_applescript(title)
        safe_msg = _escape_applescript(message)
        script = (
            f'display dialog "{safe_msg}" with title "{safe_title}" '
            'buttons {"No", "Yes"} default button "Yes" '
            f"giving up after {timeout_sec}"
        )
        return ("osascript", ["osascript", "-e", script])
    if ps := _powershell_bin():
        title_b64 = base64.b64encode(title.encode("utf-8")).decode("ascii")
        msg_b64 = base64.b64encode(message.encode("utf-8")).decode("ascii")
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "$t = [System.Text.Encoding]::UTF8.GetString("
            f"[Convert]::FromBase64String('{title_b64}')); "
            "$m = [System.Text.Encoding]::UTF8.GetString("
            f"[Convert]::FromBase64String('{msg_b64}')); "
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$ws.Popup($m, {timeout_sec}, $t, 36)"
        )
        return ("powershell", [ps, "-NoProfile", "-Command", ps_script])
    return None


def _parse_confirm_result(
    backend: str,
    res: subprocess.CompletedProcess[str],
) -> bool | None:
    if res.returncode != 0:
        return None
    out = res.stdout.strip()
    if backend == "osascript":
        if "gave up:true" in out:
            return None
        if "button returned:Yes" in out:
            return True
        if "button returned:No" in out:
            return False
        return None
    mapping = {
        ("notify-send", "yes"): True,
        ("notify-send", "no"): False,
        ("powershell", "6"): True,
        ("powershell", "7"): False,
    }
    return mapping.get((backend, out))


def confirm_step_notification(
    title: str,
    message: str,
    *,
    timeout_sec: int = 15,
) -> bool | None:
    if timeout_sec <= 0:
        return None
    resolved = _build_confirm_cmd(title, message, timeout_sec)
    if resolved is None:
        return None
    backend, cmd = resolved
    try:
        res = subprocess.run(
            cmd,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec + _CLIPBOARD_TIMEOUT_SEC,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return _parse_confirm_result(backend, res)
