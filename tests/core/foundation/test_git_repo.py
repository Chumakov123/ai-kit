from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_kit.core.foundation import git_repo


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
        "### Control SHAs (for ai-apply)\n"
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


def test_format_sha_block_skips_ignored_sensitive_paths(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "local.properties").write_text("sdk.dir=/x\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")

    block = git_repo.format_sha_block(tmp_path, [".env", "local.properties", "ok.py"])

    assert "ok.py" in block
    assert ".env" not in block
    assert "local.properties" not in block


def test_walk_repo_files_skips_default_and_custom_dirs(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "b.py").write_text("", encoding="utf-8")
    (tmp_path / "a.py").write_text("", encoding="utf-8")

    assert git_repo.walk_repo_files(tmp_path) == ["a.py", "pkg/b.py"]
    assert git_repo.walk_repo_files(tmp_path, skip_dirs={"pkg"}) == [
        "a.py",
        ".git/config",
        "__pycache__/a.pyc",
    ]


@pytest.mark.parametrize(
    "raw_rel",
    [
        None,
        "",
        "   ",
        "a\x00b.py",
        "C:\\Windows\\win.ini",
        "d:relative.txt",
        "/etc/passwd",
        "\\abs\\path.py",
        ".",
        "./",
        "../outside.py",
        "a/../b.py",
        ".git",
        ".GIT/config",
        ".ai/undo/backup.py",
        ".AI/Undo/backup.py",
    ],
)
def test_safe_resolve_repo_path_rejects_invalid_and_forbidden(
    tmp_path: Path, raw_rel: object
) -> None:
    assert git_repo.safe_resolve_repo_path(tmp_path, raw_rel) is None  # type: ignore[arg-type]


def test_safe_resolve_repo_path_allow_undo_and_windows_separators(tmp_path: Path) -> None:
    undo_file = tmp_path / ".ai" / "undo" / "snap.txt"
    undo_file.parent.mkdir(parents=True)
    undo_file.write_text("ok", encoding="utf-8")

    assert git_repo.safe_resolve_repo_path(tmp_path, ".ai/undo/snap.txt") is None
    allowed = git_repo.safe_resolve_repo_path(
        tmp_path, r".ai\undo\snap.txt", allow_undo_dir=True
    )
    assert allowed is not None
    target, posix_rel = allowed
    assert target == undo_file.resolve()
    assert posix_rel.as_posix() == ".ai/undo/snap.txt"


def test_safe_resolve_repo_path_symlink_policies_and_resolved_checks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    target = repo / "real.txt"
    target.write_text("ok", encoding="utf-8")
    git_dir = repo / ".git"
    git_dir.mkdir()
    git_cfg = git_dir / "config"
    git_cfg.write_text("", encoding="utf-8")
    undo_dir = repo / ".ai" / "undo"
    undo_dir.mkdir(parents=True)
    undo_file = undo_dir / "snap.txt"
    undo_file.write_text("snap", encoding="utf-8")

    links = {
        "to_real": target,
        "to_outside": outside,
        "to_root": repo,
        "to_git": git_cfg,
        "to_undo": undo_file,
    }
    try:
        for name, dest in links.items():
            (repo / name).symlink_to(dest)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    assert git_repo.safe_resolve_repo_path(repo, "to_real", reject_symlinks=True) is None
    assert git_repo.safe_resolve_repo_path(repo, "to_real", reject_symlinks=False) is not None
    assert git_repo.safe_resolve_repo_path(repo, "to_outside", reject_symlinks=False) is None
    assert git_repo.safe_resolve_repo_path(repo, "to_root", reject_symlinks=False) is None
    assert git_repo.safe_resolve_repo_path(repo, "to_git", reject_symlinks=False) is None
    assert (
        git_repo.safe_resolve_repo_path(
            repo, "to_undo", reject_symlinks=False, allow_undo_dir=False
        )
        is None
    )
    assert (
        git_repo.safe_resolve_repo_path(
            repo, "to_undo", reject_symlinks=False, allow_undo_dir=True
        )
        is not None
    )


def test_safe_resolve_repo_path_handles_resolve_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "boom.py":
            raise OSError("broken path")
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    assert git_repo.safe_resolve_repo_path(tmp_path, "boom.py") is None


@pytest.mark.parametrize(
    "raw_path",
    [
        "",
        "   ",
        "file:///tmp/app/Foo.kt",
        "https://example.com/a.py",
        "<stdin>",
        "<frozen importlib._bootstrap>",
        "/repo/.venv/lib/python3.11/site-packages/pkg/mod.py",
        "/opt/venv/lib/mod.py",
        "/usr/lib/dist-packages/pkg.py",
    ],
)
def test_to_repo_rel_rejects_empty_uris_and_ignored_segments(
    tmp_path: Path, raw_path: str
) -> None:
    assert git_repo._to_repo_rel(raw_path, tmp_path, ["src/app.py"]) is None


def test_to_repo_rel_resolves_relative_and_absolute_paths_inside_repo(tmp_path: Path) -> None:
    mod = tmp_path / "src" / "pkg" / "core.py"
    mod.parent.mkdir(parents=True)
    mod.write_text("x = 1\n", encoding="utf-8")

    venv_mod = tmp_path / ".venv" / "lib" / "site.py"
    venv_mod.parent.mkdir(parents=True)
    venv_mod.write_text("y = 2\n", encoding="utf-8")

    assert git_repo._to_repo_rel("src/pkg/core.py", tmp_path, []) == "src/pkg/core.py"
    assert git_repo._to_repo_rel(str(mod), tmp_path, []) == "src/pkg/core.py"
    # Absolute path inside repo resolves even if the file does not exist on disk
    assert (
        git_repo._to_repo_rel(str(tmp_path / "src" / "pkg" / "missing.py"), tmp_path, [])
        == "src/pkg/missing.py"
    )
    assert git_repo._to_repo_rel(".venv/lib/site.py", tmp_path, []) is None


def test_to_repo_rel_outside_repo_and_suffix_fallback(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside" / "other.py"
    outside.parent.mkdir()
    outside.write_text("z = 3\n", encoding="utf-8")

    known = ["app/src/main/kotlin/Main.kt", "src/pkg/core.py"]
    assert git_repo._to_repo_rel("../outside/other.py", repo, known) is None
    assert git_repo._to_repo_rel(str(outside), repo, known) is None
    assert (
        git_repo._to_repo_rel(r"C:\ci\work\src\pkg\core.py", repo, known) == "src/pkg/core.py"
    )
    assert git_repo._to_repo_rel("src/pkg/core.py", repo, known) == "src/pkg/core.py"


def test_to_repo_rel_handles_oserror_and_symlinked_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_repo = tmp_path / "real_repo"
    target = real_repo / "pkg" / "mod.py"
    target.parent.mkdir(parents=True)
    target.write_text("a = 1\n", encoding="utf-8")

    link_repo = tmp_path / "link_repo"
    try:
        link_repo.symlink_to(real_repo, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    assert git_repo._to_repo_rel("pkg/mod.py", link_repo, []) == "pkg/mod.py"
    assert git_repo._to_repo_rel(str(target), link_repo, []) == "pkg/mod.py"

    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "boom.py":
            raise OSError("broken")
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    assert git_repo._to_repo_rel("pkg/boom.py", real_repo, []) is None
    assert git_repo._to_repo_rel("/other/pkg/boom.py", real_repo, ["pkg/boom.py"]) == "pkg/boom.py"


def test_run_cmd_and_run_cmd_stdout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["echo"], returncode=0, stdout="  ok \n", stderr=""
        )
    )
    monkeypatch.setattr(git_repo.subprocess, "run", mock_run)

    res = git_repo.run_cmd(["echo", "ok"], cwd=tmp_path, timeout=4, merge_stderr=True)
    assert res is not None
    assert res.returncode == 0
    mock_run.assert_called_once_with(
        ["echo", "ok"],
        check=False,
        cwd=str(tmp_path),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=4,
    )
    assert git_repo.run_cmd_stdout(["echo", "ok"], tmp_path) == "ok"

    monkeypatch.setattr(
        git_repo.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["echo"], returncode=2, stdout="nope"),
    )
    assert git_repo.run_cmd_stdout(["echo", "ok"], tmp_path) == ""

    def _boom(*_a, **_k):
        raise OSError("failed")

    monkeypatch.setattr(git_repo.subprocess, "run", _boom)
    assert git_repo.run_cmd(["echo", "ok"]) is None


def test_format_sha_block_custom_header_and_prefix(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"alpha\n")
    block = git_repo.format_sha_block(
        tmp_path,
        ["a.txt"],
        header="- **SHA:**",
        item_prefix="  ",
    )
    sha_a = git_repo.norm_sha8("alpha\n")
    assert block == f"- **SHA:**\n  - `a.txt` `[sha:{sha_a}]`"
