from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_kit.core import packer
from ai_kit.core.py_compress import compress_python_markdown_sections
from ai_kit.core.signatures import format_python_skeleton


def test_pack_files_markdown_empty_and_whitespace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    which_mock = MagicMock(return_value="/usr/bin/repomix")
    monkeypatch.setattr(packer.shutil, "which", which_mock)

    assert packer.pack_files_markdown(tmp_path, []) == ""
    assert packer.pack_files_markdown(tmp_path, ["", "   ", "\t\n"]) == ""
    which_mock.assert_not_called()


def test_pack_files_markdown_uses_repomix_with_all_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: "/usr/bin/repomix")
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["/usr/bin/repomix"],
            returncode=0,
            stdout="# Files\n\n## File: a.py\n\n",
            stderr="",
        )
    )
    monkeypatch.setattr(packer.subprocess, "run", mock_run)

    result = packer.pack_files_markdown(
        tmp_path,
        [" a.py ", "", "b/c.md\n"],
        line_numbers=True,
        ignore_pattern="*.log",
    )

    captured = capsys.readouterr()
    assert result == "# Files\n\n## File: a.py"
    assert captured.err == ""
    mock_run.assert_called_once_with(
        [
            "/usr/bin/repomix",
            "--stdin",
            "--stdout",
            "--style",
            "markdown",
            "--output-show-line-numbers",
            "--ignore",
            "*.log",
        ],
        check=False,
        cwd=str(tmp_path),
        input="a.py\nb/c.md\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def test_pack_files_markdown_uses_repomix_default_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: "/usr/bin/repomix")
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=["/usr/bin/repomix"],
            returncode=0,
            stdout="packed\n",
            stderr="",
        )
    )
    monkeypatch.setattr(packer.subprocess, "run", mock_run)

    result = packer.pack_files_markdown(tmp_path, ["src.py"])

    assert result == "packed"
    cmd = mock_run.call_args.args[0]
    assert "--output-show-line-numbers" not in cmd
    assert "--ignore" not in cmd


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (1, "error output"),
        (0, "   \n\t"),
    ],
)
def test_pack_files_markdown_repomix_bad_result_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    returncode: int,
    stdout: str,
) -> None:
    (tmp_path / "src.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(packer.shutil, "which", lambda _name: "/usr/bin/repomix")
    monkeypatch.setattr(
        packer.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["/usr/bin/repomix"],
            returncode=returncode,
            stdout=stdout,
            stderr="",
        ),
    )

    result = packer.pack_files_markdown(tmp_path, ["src.py"])

    captured = capsys.readouterr()
    assert result == "# Files\n\n## File: src.py\n```python\nx = 1\n```"
    assert f"repomix вернул код {returncode}" in captured.err


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["/usr/bin/repomix"], timeout=60),
        OSError("exec failed"),
    ],
)
def test_pack_files_markdown_repomix_exception_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc: Exception,
) -> None:
    (tmp_path / "note.md").write_text("hello\n", encoding="utf-8")
    monkeypatch.setattr(packer.shutil, "which", lambda _name: "/usr/bin/repomix")

    def raise_exc(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(packer.subprocess, "run", raise_exc)

    result = packer.pack_files_markdown(tmp_path, ["note.md"])

    captured = capsys.readouterr()
    assert result == "# Files\n\n## File: note.md\n```markdown\nhello\n```"
    assert "Ошибка запуска repomix" in captured.err
    assert "использую встроенный markdown-форматер" in captured.err


@pytest.mark.parametrize(
    ("filename", "lang"),
    [
        ("Main.kt", "kotlin"),
        ("build.gradle.kts", "kotlin"),
        ("App.java", "java"),
        ("script.py", "python"),
        ("UPPER.PY", "python"),
        ("pyproject.toml", "toml"),
        ("layout.xml", "xml"),
        ("config.json", "json"),
        ("README.md", "markdown"),
        ("ci.yml", "yaml"),
        ("compose.yaml", "yaml"),
        ("run.sh", "bash"),
        ("notes.txt", ""),
        ("Makefile", ""),
    ],
)
def test_pack_files_markdown_fallback_detects_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    lang: str,
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / filename).write_text("content\n", encoding="utf-8")

    result = packer.pack_files_markdown(tmp_path, [filename])

    assert result == f"# Files\n\n## File: {filename}\n```{lang}\ncontent\n```"


def test_pack_files_markdown_fallback_multiple_files_and_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    sub = tmp_path / "pkg"
    sub.mkdir()
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    (sub / "b.json").write_text('{"b": 2}\n', encoding="utf-8")

    result = packer.pack_files_markdown(tmp_path, [" a.py ", "", "  pkg/b.json\t"])

    assert result == (
        "# Files\n\n"
        "## File: a.py\n```python\na = 1\n```\n\n"
        '## File: pkg/b.json\n```json\n{"b": 2}\n```'
    )


def test_pack_files_markdown_fallback_line_numbers_and_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "trailing.py").write_text("a = 1\n\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")

    numbered = packer.pack_files_markdown(
        tmp_path,
        ["app.py", "trailing.py", "empty.txt"],
        line_numbers=True,
    )
    assert numbered == (
        "# Files\n\n"
        "## File: app.py\n```python\n   1: def f():\n   2:     return 1\n```\n\n"
        "## File: trailing.py\n```python\n   1: a = 1\n   2: \n```\n\n"
        "## File: empty.txt\n```\n\n```"
    )

    plain = packer.pack_files_markdown(
        tmp_path,
        ["trailing.py", "empty.txt"],
        line_numbers=False,
    )
    assert plain == (
        "# Files\n\n"
        "## File: trailing.py\n```python\na = 1\n```\n\n"
        "## File: empty.txt\n```\n\n```"
    )


def test_pack_files_markdown_fallback_crlf_utf8_and_invalid_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "data.txt").write_bytes(b"line1\r\nline2 \xff\r\n")
    (tmp_path / "ru.md").write_bytes("Привет\r\nмир\r\n".encode())

    result = packer.pack_files_markdown(tmp_path, ["data.txt", "ru.md"])

    assert "\r" not in result
    assert result == (
        "# Files\n\n"
        "## File: data.txt\n```\nline1\nline2 \ufffd\n```\n\n"
        "## File: ru.md\n```markdown\nПривет\nмир\n```"
    )


def test_pack_files_markdown_fallback_uses_four_backticks_for_triple_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "README.md").write_text(
        "Example:\n```py\nx = 1\n```\n",
        encoding="utf-8",
    )

    result = packer.pack_files_markdown(tmp_path, ["README.md"])

    assert result == (
        "# Files\n\n"
        "## File: README.md\n````markdown\nExample:\n```py\nx = 1\n```\n````"
    )


def test_pack_files_markdown_fallback_skips_outside_missing_dirs_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")
    (repo / "subdir").mkdir()
    (repo / "ok.py").write_text("ok = True\n", encoding="utf-8")

    rel_paths = ["../secret.txt", str(outside), "missing.py", "subdir", "ok.py"]
    link = repo / "link_out.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    else:
        rel_paths.insert(0, "link_out.txt")

    result = packer.pack_files_markdown(repo, rel_paths)
    assert result == "# Files\n\n## File: ok.py\n```python\nok = True\n```"
    assert "TOP SECRET" not in result

    assert (
        packer.pack_files_markdown(
            repo, ["../secret.txt", str(outside), "missing.py", "subdir"]
        )
        == ""
    )


def test_pack_files_markdown_fallback_skips_resolve_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "good.py").write_text("v = 1\n", encoding="utf-8")

    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "bad.py":
            raise OSError("broken path")
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    result = packer.pack_files_markdown(tmp_path, ["bad.py", "good.py"])

    assert result == "# Files\n\n## File: good.py\n```python\nv = 1\n```"


def test_pack_files_markdown_fallback_escapes_four_backticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "nested.md").write_text(
        "````text\nhello\n````\n",
        encoding="utf-8",
    )

    result = packer.pack_files_markdown(tmp_path, ["nested.md"])

    assert result == (
        "# Files\n\n"
        "## File: nested.md\n`````markdown\n````text\nhello\n````\n`````"
    )


def test_pack_files_markdown_skips_ignored_and_sensitive_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("log\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")

    result = packer.pack_files_markdown(
        tmp_path,
        [".env", "debug.log", "ok.py"],
        ignore_pattern="*.log",
    )

    assert result == "# Files\n\n## File: ok.py\n```python\nx = 1\n```"


def test_pack_files_markdown_fallback_skips_read_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    unreadable = tmp_path / "unreadable.py"
    unreadable.write_text("secret\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("x = 2\n", encoding="utf-8")

    original_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self.name == "unreadable.py":
            raise OSError("permission denied")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    result = packer.pack_files_markdown(tmp_path, ["unreadable.py", "ok.py"])

    assert result == "# Files\n\n## File: ok.py\n```python\nx = 2\n```"


def test_pack_files_markdown_fallback_normalizes_lone_cr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packer.shutil, "which", lambda _name: None)
    (tmp_path / "cr.py").write_text("placeholder", encoding="utf-8")

    original_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self.name == "cr.py":
            return "a = 1\rb = 2\r\nc = 3\r"
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    result = packer.pack_files_markdown(tmp_path, ["cr.py"])
    assert "\r" not in result
    assert result == "# Files\n\n## File: cr.py\n```python\na = 1\nb = 2\nc = 3\n```"

    numbered = packer.pack_files_markdown(tmp_path, ["cr.py"], line_numbers=True)
    assert "\r" not in numbered
    assert numbered == (
        "# Files\n\n## File: cr.py\n```python\n   1: a = 1\n   2: b = 2\n   3: c = 3\n```"
    )


def test_compress_python_markdown_sections_empty_input(tmp_path: Path) -> None:
    assert compress_python_markdown_sections("", tmp_path) == ("", 0, 0, 0)


def test_compress_python_markdown_sections_replaces_repomix_fragments_and_keeps_others(
    tmp_path: Path,
) -> None:
    src = "import os\n\ndef compute(x: int) -> int:\n    y = x + 1\n    return y\n"
    (tmp_path / "mod.py").write_text(src, encoding="utf-8")
    (tmp_path / "README.md").write_text("# Title\n", encoding="utf-8")

    packed = (
        "# Files\n\n"
        "## File: mod.py\n"
        "```python\n"
        "def compute(x: int) -> int:\n"
        "⋮----\n"
        "    return y\n"
        "```\n\n"
        "## File: README.md\n"
        "```markdown\n"
        "# Title\n"
        "```"
    )
    expected_skeleton = format_python_skeleton(src, max_lines=None)

    updated, py_total, py_compressed, other_total = compress_python_markdown_sections(
        packed, tmp_path
    )

    assert (py_total, py_compressed, other_total) == (1, 1, 1)
    assert "⋮----" not in updated
    assert updated == (
        "# Files\n\n"
        f"## File: mod.py\n```python\n{expected_skeleton}\n```\n\n"
        "## File: README.md\n```markdown\n# Title\n```"
    )

    # Second pass is idempotent and reports zero newly compressed sections.
    repacked, py_total2, py_compressed2, other_total2 = compress_python_markdown_sections(
        updated, tmp_path
    )
    assert repacked == updated
    assert (py_total2, py_compressed2, other_total2) == (1, 0, 1)


def test_compress_python_markdown_sections_crlf_and_cr(tmp_path: Path) -> None:
    src_bytes = b"def f():\r\n    return 1\rdef g():\r    return 2\r\n"
    (tmp_path / "mixed.py").write_bytes(src_bytes)

    packed = "# Files\r\n\r\n## File: mixed.py\r```python\r⋮----\r```"
    expected_skeleton = format_python_skeleton(
        "def f():\n    return 1\ndef g():\n    return 2\n",
        max_lines=None,
    )

    updated, py_total, py_compressed, other_total = compress_python_markdown_sections(
        packed, tmp_path
    )

    assert "\r" not in updated
    assert "⋮----" not in updated
    assert (py_total, py_compressed, other_total) == (1, 1, 0)
    assert updated == f"# Files\n\n## File: mixed.py\n```python\n{expected_skeleton}\n```"


def test_compress_python_markdown_sections_rejects_unsafe_and_ignored(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 'outside'\ndef leak():\n    return SECRET\n", encoding="utf-8")
    (repo / "ignored.py").write_text(
        "SECRET = 'ignored'\ndef hidden():\n    return SECRET\n",
        encoding="utf-8",
    )
    (repo / "pkg.py").mkdir()

    sections = [
        "## File: ../outside.py\n```python\n# outside\n```",
        f"## File: {outside}\n```python\n# abs\n```",
        "## File: ignored.py\n```python\n# ignored\n```",
        "## File: missing.py\n```python\n# missing\n```",
        "## File: pkg.py\n```python\n# dir\n```",
    ]
    link = repo / "link.py"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    else:
        sections.insert(0, "## File: link.py\n```python\n# link\n```")

    packed = "# Files\n\n" + "\n\n".join(sections)

    updated, py_total, py_compressed, other_total = compress_python_markdown_sections(
        packed, repo, ignore_pattern="ignored.py"
    )

    assert updated == packed
    assert (py_total, py_compressed, other_total) == (0, 0, 0)
    assert "leak" not in updated
    assert "hidden" not in updated


def test_compress_python_markdown_sections_empty_comment_and_syntax_error(tmp_path: Path) -> None:
    (tmp_path / "empty.py").write_text("", encoding="utf-8")
    (tmp_path / "comments.py").write_text("# only a comment\n", encoding="utf-8")
    broken_src = "def broken(:\n    return 1\n"
    (tmp_path / "broken.py").write_text(broken_src, encoding="utf-8")

    packed = (
        "# Files\n\n"
        "## File: empty.py\n```python\n\n```\n\n"
        "## File: comments.py\n```python\n# only a comment\n```\n\n"
        "## File: broken.py\n```python\ndef broken(:\n⋮----\n    return 1\n```"
    )

    updated, py_total, py_compressed, other_total = compress_python_markdown_sections(
        packed, tmp_path
    )

    assert (py_total, py_compressed, other_total) == (1, 1, 0)
    assert "⋮----" not in updated
    assert updated == (
        "# Files\n\n"
        "## File: empty.py\n```python\n\n```\n\n"
        "## File: comments.py\n```python\n# only a comment\n```\n\n"
        "## File: broken.py\n```python\ndef broken(:\n    return 1\n```"
    )

    repacked, py_total2, py_compressed2, other_total2 = compress_python_markdown_sections(
        updated, tmp_path
    )
    assert repacked == updated
    assert (py_total2, py_compressed2, other_total2) == (1, 0, 0)


def test_compress_python_markdown_sections_unclosed_fence(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    packed = "## File: a.py\n```python\nx = 1"

    updated, py_total, py_compressed, other_total = compress_python_markdown_sections(
        packed, tmp_path
    )

    assert updated == packed
    assert (py_total, py_compressed, other_total) == (0, 0, 0)
