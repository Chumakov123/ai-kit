from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ai_kit.commands.ctx import main
from ai_kit.core.cli_io import estimate_tokens
from ai_kit.core.telemetry import (
    TELEMETRY_FILE_REL,
    load_telemetry_events,
)


def _setup_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ai_kit.commands.ctx.find_repo_root", lambda require_git=True: None)
    monkeypatch.setattr("ai_kit.commands.ctx.shutil.which", lambda _name: None)
    return tmp_path


def test_ctx_records_event_on_stdout_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    ai_dir = repo / ".ai"
    ai_dir.mkdir()
    (ai_dir / "current-task.md").write_text("Implement telemetry\n", encoding="utf-8")

    rc = main(["--stdout", "code", "app.py", "helper.py"])
    assert rc == 0
    out = capsys.readouterr().out

    events, corrupt = load_telemetry_events(repo)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "ctx"
    assert ev["mode"] == "code"
    assert ev["compress"] == "full"
    assert ev["target_count"] == 2
    assert ev["has_task"] is True
    assert ev["has_map"] is False
    assert ev["max_tokens"] == 28000
    assert isinstance(ev["ts"], str) and ev["ts"].endswith("Z")
    tokens = ev["tokens"]
    assert isinstance(tokens, int)
    assert abs(tokens - estimate_tokens(out)) <= 1


def test_ctx_records_event_on_clipboard_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    ai_dir = repo / ".ai"
    ai_dir.mkdir()
    (ai_dir / "current-map.md").write_text("# Map\n- `app.py`\n", encoding="utf-8")
    (ai_dir / "current-task.md").write_text("Track ctx\n", encoding="utf-8")

    captured: list[str] = []

    def fake_write(content: str) -> bool:
        captured.append(content)
        return True

    monkeypatch.setattr("ai_kit.commands.ctx.write_clipboard", fake_write)

    rc = main(["--clipboard", "plan", "app.py"])
    assert rc == 0
    capsys.readouterr()
    assert len(captured) == 1

    events, corrupt = load_telemetry_events(repo)
    assert corrupt == 0
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "ctx"
    assert ev["mode"] == "plan"
    assert ev["compress"] == "compress"
    assert ev["target_count"] == 1
    assert ev["has_task"] is True
    assert ev["has_map"] is True
    assert ev["tokens"] == estimate_tokens(captured[0])


def test_ctx_does_not_record_event_on_secret_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    (repo / "app.py").write_text('KEY = "AKIA1234567890ABCDEF"\n', encoding="utf-8")

    rc = main(["--stdout", "code", "app.py"])
    assert rc == 2
    assert not (repo / TELEMETRY_FILE_REL).exists()
    assert load_telemetry_events(repo) == ([], 0)

    rc_allowed = main(["--stdout", "--allow-secrets", "code", "app.py"])
    assert rc_allowed == 0
    events, corrupt = load_telemetry_events(repo)
    assert corrupt == 0
    assert len(events) == 1
    assert events[0]["mode"] == "code"


def test_ctx_does_not_record_event_on_pack_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "ai_kit.commands.ctx.shutil.which",
        lambda name: "/usr/bin/repomix" if name == "repomix" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr("ai_kit.commands.ctx.subprocess.run", fake_run)

    rc = main(["--stdout", "code", "app.py"])
    assert rc == 1
    assert not (repo / TELEMETRY_FILE_REL).exists()
    assert load_telemetry_events(repo) == ([], 0)


def test_ctx_does_not_record_event_on_dispatch_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    monkeypatch.setattr("ai_kit.commands.ctx._dispatch_context_output", lambda *_a, **_kw: 1)

    rc = main(["--stdout", "code", "app.py"])
    assert rc == 1
    assert not (repo / TELEMETRY_FILE_REL).exists()
    assert load_telemetry_events(repo) == ([], 0)


def test_ctx_telemetry_fail_open_on_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)
    outside = tmp_path.parent / f"{tmp_path.name}_outside_telemetry.jsonl"
    outside.write_text("", encoding="utf-8")
    ai_dir = repo / ".ai"
    ai_dir.mkdir()
    link_path = repo / TELEMETRY_FILE_REL
    try:
        link_path.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available in this environment")

    rc = main(["--stdout", "code", "app.py"])
    assert rc == 0
    capsys.readouterr()
    assert outside.read_text(encoding="utf-8") == ""
