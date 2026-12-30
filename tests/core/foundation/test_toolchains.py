from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from ai_kit.core.foundation.toolchains import (
    find_gradle_runner,
    gradle_wrapper_name,
    resolve_venv_bin,
)


def test_gradle_wrapper_name_by_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "name", "posix")
    assert gradle_wrapper_name() == "gradlew"

    monkeypatch.setattr(os, "name", "nt")
    assert gradle_wrapper_name() == "gradlew.bat"


def test_resolve_venv_bin_posix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")

    assert resolve_venv_bin(tmp_path, "ruff") == "/usr/bin/ruff"

    venv_tool = tmp_path / ".venv" / "bin" / "ruff"
    venv_tool.parent.mkdir(parents=True)
    venv_tool.write_text("", encoding="utf-8")
    assert resolve_venv_bin(tmp_path, "ruff") == str(venv_tool)


def test_resolve_venv_bin_windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(shutil, "which", lambda tool: None)

    assert resolve_venv_bin(tmp_path, "pytest") is None

    venv_tool = tmp_path / ".venv" / "Scripts" / "pytest.exe"
    venv_tool.parent.mkdir(parents=True)
    venv_tool.write_text("", encoding="utf-8")
    assert resolve_venv_bin(tmp_path, "pytest") == str(venv_tool)


def test_find_gradle_runner_without_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(shutil, "which", lambda tool: "/usr/local/bin/ai-gradle")

    assert find_gradle_runner(tmp_path, ["test"], require_wrapper=True) is None
    assert find_gradle_runner(tmp_path, ["test"], require_wrapper=False) == (
        "ai-gradle test",
        ["/usr/local/bin/ai-gradle", "test"],
    )

    monkeypatch.setattr(shutil, "which", lambda tool: None)
    assert find_gradle_runner(tmp_path, ["test"], require_wrapper=False) is None


def test_find_gradle_runner_with_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(os, "name", "posix")
    gradlew = tmp_path / "gradlew"
    gradlew.write_text("", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda tool: None)
    assert find_gradle_runner(tmp_path, ["check", "--info"], use_rtk=True) == (
        "./gradlew --console=plain check --info",
        [str(gradlew), "--console=plain", "check", "--info"],
    )

    monkeypatch.setattr(
        shutil,
        "which",
        lambda tool: "/usr/bin/rtk" if tool == "rtk" else None,
    )
    assert find_gradle_runner(tmp_path, ["test"], use_rtk=False) == (
        "./gradlew --console=plain test",
        [str(gradlew), "--console=plain", "test"],
    )
    assert find_gradle_runner(tmp_path, ["test"], use_rtk=True) == (
        "rtk ./gradlew --console=plain test",
        ["rtk", str(gradlew), "--console=plain", "test"],
    )

    monkeypatch.setattr(
        shutil,
        "which",
        lambda tool: f"/bin/{tool}" if tool in {"ai-gradle", "rtk"} else None,
    )
    assert find_gradle_runner(tmp_path, ["build"], use_rtk=True) == (
        "ai-gradle build",
        ["/bin/ai-gradle", "build"],
    )


def test_find_gradle_runner_windows_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(shutil, "which", lambda tool: None)
    gradlew_bat = tmp_path / "gradlew.bat"
    gradlew_bat.write_text("", encoding="utf-8")

    assert find_gradle_runner(tmp_path, ["test"]) == (
        "./gradlew --console=plain test",
        [str(gradlew_bat), "--console=plain", "test"],
    )
