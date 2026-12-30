from __future__ import annotations

import os
import shutil
from pathlib import Path


def gradle_wrapper_name() -> str:
    return "gradlew.bat" if os.name == "nt" else "gradlew"


def resolve_venv_bin(repo_root: Path, tool: str) -> str | None:
    is_win = os.name == "nt"
    venv_dir = repo_root / ".venv" / ("Scripts" if is_win else "bin")
    candidate = venv_dir / (f"{tool}.exe" if is_win else tool)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(tool)


def find_gradle_runner(
    repo_root: Path,
    tasks: list[str],
    *,
    use_rtk: bool = False,
    require_wrapper: bool = True,
) -> tuple[str, list[str]] | None:
    gradlew = repo_root / gradle_wrapper_name()
    has_wrapper = gradlew.is_file()
    if require_wrapper and not has_wrapper:
        return None

    task_args = " ".join(tasks)
    ai_gradle_exe = shutil.which("ai-gradle")
    if ai_gradle_exe:
        return (f"ai-gradle {task_args}", [ai_gradle_exe, *tasks])

    if not has_wrapper:
        return None

    if use_rtk and shutil.which("rtk"):
        return (
            f"rtk ./gradlew --console=plain {task_args}",
            ["rtk", str(gradlew), "--console=plain", *tasks],
        )
    return (
        f"./gradlew --console=plain {task_args}",
        [str(gradlew), "--console=plain", *tasks],
    )
