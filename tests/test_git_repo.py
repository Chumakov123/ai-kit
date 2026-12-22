from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_kit.core import git_repo


def test_run_git_returns_stripped_stdout_on_success(monkeypatch, tmp_path: Path) -> None:
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout="  line1\nline2  \n",
        )
    )
    monkeypatch.setattr(git_repo.subprocess, "run", mock_run)

    result = git_repo.run_git(tmp_path, ["status", "--short"], timeout=7)

    assert result == "line1\nline2"
    mock_run.assert_called_once_with(
        ["git", "-C", str(tmp_path), "status", "--short"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=7,
    )


def test_run_git_returns_empty_on_nonzero_and_errors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        git_repo.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["git"], returncode=128, stdout="ignored output"
        ),
    )
    assert git_repo.run_git(tmp_path, ["status"]) == ""

    for exc in (
        subprocess.TimeoutExpired(cmd="git", timeout=5),
        FileNotFoundError("git"),
        OSError("exec failed"),
    ):
        def _raise(*_args, _exc: Exception = exc, **_kwargs):
            raise _exc

        monkeypatch.setattr(git_repo.subprocess, "run", _raise)
        assert git_repo.run_git(tmp_path, ["status"]) == ""


def test_find_repo_root_success_and_default_cwd(monkeypatch, tmp_path: Path) -> None:
    subdir = tmp_path / "a" / "b"
    subdir.mkdir(parents=True)

    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout=f"  {tmp_path}\n",
        )
    )
    monkeypatch.setattr(git_repo.subprocess, "run", mock_run)

    assert git_repo.find_repo_root(subdir) == tmp_path.resolve()
    mock_run.assert_called_once_with(
        ["git", "-C", str(subdir.resolve()), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3,
    )

    mock_run.reset_mock()
    monkeypatch.chdir(subdir)
    assert git_repo.find_repo_root() == tmp_path.resolve()
    mock_run.assert_called_once_with(
        ["git", "-C", str(subdir.resolve()), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3,
    )


def test_find_repo_root_failures_respect_require_git(monkeypatch, tmp_path: Path) -> None:
    for res in (
        subprocess.CompletedProcess(args=["git"], returncode=128, stdout=""),
        subprocess.CompletedProcess(args=["git"], returncode=0, stdout="   \n"),
    ):
        monkeypatch.setattr(
            git_repo.subprocess,
            "run",
            lambda *_args, _res=res, **_kwargs: _res,
        )
        assert git_repo.find_repo_root(tmp_path, require_git=True) is None
        assert git_repo.find_repo_root(tmp_path, require_git=False) == tmp_path.resolve()

    for exc in (
        subprocess.TimeoutExpired(cmd="git", timeout=3),
        OSError("git unavailable"),
    ):
        def _raise(*_args, _exc: Exception = exc, **_kwargs):
            raise _exc

        monkeypatch.setattr(git_repo.subprocess, "run", _raise)
        assert git_repo.find_repo_root(tmp_path, require_git=True) is None
        assert git_repo.find_repo_root(tmp_path, require_git=False) == tmp_path.resolve()


def test_norm_sha8_empty_unicode_and_crlf() -> None:
    assert git_repo.norm_sha8("") == hashlib.sha256(b"").hexdigest()[:8]

    text = "Привет\nмир"
    assert git_repo.norm_sha8(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    assert len(git_repo.norm_sha8(text)) == 8

    assert git_repo.norm_sha8("a\r\nb\r\n") == git_repo.norm_sha8("a\nb\n")
    assert git_repo.norm_sha8("a\nb") != git_repo.norm_sha8("a\nc")


def test_file_sha8_reads_normalizes_crlf_and_handles_invalid_utf8(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")
    assert git_repo.file_sha8(empty_file) == git_repo.norm_sha8("")

    lf_file = tmp_path / "lf.txt"
    crlf_file = tmp_path / "crlf.txt"
    lf_file.write_bytes(b"line1\nline2\n")
    crlf_file.write_bytes(b"line1\r\nline2\r\n")
    assert git_repo.file_sha8(lf_file) == git_repo.norm_sha8("line1\nline2\n")
    assert git_repo.file_sha8(crlf_file) == git_repo.file_sha8(lf_file)

    bad_utf8 = tmp_path / "bad_utf8.txt"
    bad_utf8.write_bytes(b"ok\xff\xfe\n")
    assert git_repo.file_sha8(bad_utf8) == git_repo.norm_sha8("ok\n")


def test_file_sha8_missing_dir_and_os_error(monkeypatch, tmp_path: Path) -> None:
    assert git_repo.file_sha8(tmp_path / "missing.txt") is None
    assert git_repo.file_sha8(tmp_path) is None

    target = tmp_path / "secret.txt"
    target.write_text("data", encoding="utf-8")

    def _raise_os_error(self: Path, *_args, **_kwargs) -> str:
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "read_text", _raise_os_error)
    assert git_repo.file_sha8(target) is None


def test_find_module_root_gradle_kts_and_gradle(tmp_path: Path) -> None:
    repo = tmp_path.resolve()
    (repo / "build.gradle.kts").write_text("", encoding="utf-8")

    app_src = repo / "app" / "src" / "main"
    app_src.mkdir(parents=True)
    (repo / "app" / "build.gradle.kts").write_text("", encoding="utf-8")

    nested_src = repo / "app" / "feature" / "src"
    nested_src.mkdir(parents=True)
    (repo / "app" / "feature" / "build.gradle").write_text("", encoding="utf-8")

    plain_src = repo / "docs"
    plain_src.mkdir()

    assert git_repo.find_module_root(repo, "app/src/main/Main.kt") == repo / "app"
    assert git_repo.find_module_root(repo, "app/build.gradle.kts") == repo / "app"
    assert git_repo.find_module_root(repo, "app/feature/src/View.kt") == repo / "app" / "feature"
    assert git_repo.find_module_root(repo, "docs/readme.md") == repo


def test_find_module_root_path_outside_repo_returns_repo_root(tmp_path: Path) -> None:
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    outside = (tmp_path / "outside").resolve()
    (outside / "src").mkdir(parents=True)
    (outside / "build.gradle.kts").write_text("", encoding="utf-8")

    assert git_repo.find_module_root(repo, "../outside/src/Main.kt") == repo
    assert git_repo.find_module_root(repo, str(outside / "src/Main.kt")) == repo


def test_find_module_root_with_symlinked_repo_root(tmp_path: Path) -> None:
    real_repo = tmp_path / "real_repo"
    (real_repo / "app" / "src").mkdir(parents=True)
    (real_repo / "app" / "build.gradle.kts").write_text("", encoding="utf-8")

    link_repo = tmp_path / "link_repo"
    try:
        link_repo.symlink_to(real_repo, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    assert git_repo.find_module_root(link_repo, "app/src/Main.kt") == (
        real_repo / "app"
    ).resolve()
    assert git_repo.find_module_root(link_repo, "docs/readme.md") == real_repo.resolve()


def test_git_ls_files_parses_output_and_passes_patterns(monkeypatch, tmp_path: Path) -> None:
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout="  a.py \r\n\n  src/b.py\n   \n",
        )
    )
    monkeypatch.setattr(git_repo.subprocess, "run", mock_run)

    assert git_repo.git_ls_files(tmp_path) == ["a.py", "src/b.py"]
    mock_run.assert_called_once_with(
        ["git", "-C", str(tmp_path), "ls-files"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )

    mock_run.reset_mock()
    assert git_repo.git_ls_files(tmp_path, ["*.py", "src/"]) == ["a.py", "src/b.py"]
    mock_run.assert_called_once_with(
        ["git", "-C", str(tmp_path), "ls-files", "*.py", "src/"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )

    mock_run.return_value = subprocess.CompletedProcess(args=["git"], returncode=1, stdout="err")
    assert git_repo.git_ls_files(tmp_path, []) == []


def test_format_sha_block_formats_existing_files_and_skips_missing(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    (tmp_path / "a.txt").write_bytes(b"alpha\n")
    (tmp_path / "b" / "c.txt").write_bytes(b"beta\r\ngamma\r\n")

    block = git_repo.format_sha_block(tmp_path, ["a.txt", "missing.txt", "b", "b/c.txt"])
    sha_a = git_repo.norm_sha8("alpha\n")
    sha_c = git_repo.norm_sha8("beta\ngamma\n")

    assert block == (
        "### Контрольные SHA (для ai-apply)\n"
        f"- `a.txt` `[sha:{sha_a}]`\n"
        f"- `b/c.txt` `[sha:{sha_c}]`"
    )


def test_format_sha_block_empty_and_missing_only(tmp_path: Path) -> None:
    (tmp_path / "subdir").mkdir()

    assert git_repo.format_sha_block(tmp_path, []) == ""
    assert git_repo.format_sha_block(tmp_path, ["nope.txt", "subdir"]) == ""


def test_format_sha_block_limit_and_skip_if_over_limit(tmp_path: Path) -> None:
    names = ["f1.txt", "f2.txt", "f3.txt"]
    for name in names:
        (tmp_path / name).write_text(name, encoding="utf-8")

    truncated = git_repo.format_sha_block(tmp_path, names, limit=2, skip_if_over_limit=False)
    assert "f1.txt" in truncated
    assert "f2.txt" in truncated
    assert "f3.txt" not in truncated

    assert git_repo.format_sha_block(tmp_path, names, limit=2, skip_if_over_limit=True) == ""
    assert git_repo.format_sha_block(tmp_path, names, limit=0, skip_if_over_limit=False) == ""

    exact = git_repo.format_sha_block(tmp_path, names, limit=3, skip_if_over_limit=True)
    for name in names:
        assert f"- `{name}`" in exact


def test_format_sha_block_ignores_paths_outside_repo_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    assert git_repo.format_sha_block(repo, ["../outside.txt", str(outside)]) == ""
