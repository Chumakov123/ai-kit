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
