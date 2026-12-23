from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ai_kit.commands import apply as apply_mod
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.verify_output import (
    check_python_syntax,
    compact_verify_error,
    format_search_miss_hint,
)


def test_run_verify_syntax_error_skips_pytest_and_reports_exact_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pytest_bin = bin_dir / ("pytest.exe" if os.name == "nt" else "pytest")
    ruff_bin = bin_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    pytest_bin.write_text("", encoding="utf-8")
    ruff_bin.write_text("", encoding="utf-8")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    broken = src_dir / "broken.py"
    broken_text = "def ok():\n    return 1\n\ndef bad(:\n    pass\n"
    broken.write_text(broken_text, encoding="utf-8")

    snap_dir = tmp_path / ".ai" / "undo" / "snap1"
    snap_dir.mkdir(parents=True)
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "rel_path": "src/broken.py",
                        "existed": False,
                        "blob": None,
                        "after_sha8": norm_sha8(broken_text),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    captured_clip: list[str] = []
    monkeypatch.setattr(apply_mod, "write_clipboard", lambda text: captured_clip.append(text) or True)

    called_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        called_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    rc = apply_mod.run_verify(tmp_path, None, undo_snapshot=snap_dir)
    assert rc == 1
    assert called_cmds == []
    err = capsys.readouterr().err
    assert "src/broken.py:4:" in err
    assert len(captured_clip) == 1
    assert "src/broken.py:4:" in captured_clip[0]
    assert f"[sha:{norm_sha8(broken_text)}]" in captured_clip[0]


def test_check_python_syntax_ignores_valid_and_non_py_files(tmp_path: Path):
    (tmp_path / "good.py").write_text("x = 1 + 2\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("x = (1 + 2\n", encoding="utf-8")

    errors = check_python_syntax(tmp_path, ["good.py", "notes.txt", "bad.py", "missing.py"])
    assert len(errors) == 1
    assert errors[0].startswith("bad.py:1:")


def test_check_python_syntax_handles_utf8_bom_and_pep263_encoding(tmp_path: Path):
    (tmp_path / "bom.py").write_bytes(b"\xef\xbb\xbfx = 1 + 2\n")
    (tmp_path / "cp1251_bad.py").write_bytes(
        b"# -*- coding: cp1251 -*-\nmsg = '\xef\xf0\xe8\xe2\xe5\xf2'\ndef bad(:\n    pass\n"
    )

    errors = check_python_syntax(tmp_path, ["bom.py", "cp1251_bad.py"])
    assert len(errors) == 1
    assert errors[0].startswith("cp1251_bad.py:3:")


def test_compact_verify_error_filters_noise_preserves_error_writes_log_and_attaches_window(
    tmp_path: Path,
):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    mod_file = src_dir / "mod.py"
    mod_lines = [f"line_{i} = {i}" for i in range(1, 51)]
    mod_lines[24] = "    raise ValueError('boom')"
    mod_text = "\n".join(mod_lines) + "\n"
    mod_file.write_text(mod_text, encoding="utf-8")

    stdlib_sample = str(Path(os.__file__).resolve().parent / "json" / "__init__.py")
    tb_noise = [
        '  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load',
        "    return _gcd_import(name)",
        f'  File "{stdlib_sample}", line 346, in loads',
        "    return _default_decoder.decode(s)",
        f"{tmp_path / '.venv' / 'lib' / 'python3.11' / 'site-packages' / 'pluggy.py'}:120: in call",
        "    res = hook()",
    ]
    long_local = [f"    step_{i}()" for i in range(30)]
    pytest_out = "\n".join(
        [
            "=================================== ERRORS ====================================",
            "____________________ ERROR collecting tests/test_mod.py _____________________",
            *tb_noise,
            '  File "src/mod.py", line 25, in compute',
            *long_local,
            "E   ValueError: boom",
            "=========================== short test summary info ===========================",
            "ERROR tests/test_mod.py - ValueError: boom",
            "1 error in 0.12s",
        ]
    )

    compact = compact_verify_error(
        pytest_out,
        max_lines_per_test=10,
        max_total_lines=35,
        repo_root=tmp_path,
    )
    assert "<frozen importlib._bootstrap>" not in compact
    assert "site-packages" not in compact
    assert stdlib_sample not in compact
    assert "=== ERRORS ===" in compact
    assert 'File "src/mod.py", line 25, in compute' in compact
    assert "E   ValueError: boom" in compact
    assert "short test summary info" in compact
    assert ".ai/last-test.log" in compact

    log_file = tmp_path / ".ai" / "last-test.log"
    assert log_file.is_file()
    assert "<frozen importlib._bootstrap>" in log_file.read_text(encoding="utf-8")

    # Local error window +-15 lines around line 25 (lines 10..40) and [sha:...]
    assert f"[sha:{norm_sha8(mod_text)}]" in compact
    assert "  10 | line_10 = 10" in compact
    assert ">  25 |     raise ValueError('boom')" in compact
    assert "  40 | line_40 = 40" in compact
    assert "   9 | line_9 = 9" not in compact
    assert "  41 | line_41 = 41" not in compact


def test_format_search_miss_hint_and_strict_apply_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / "src" / "calc.py"
    target.parent.mkdir(parents=True)
    orig = (
        "def greet():\n"
        "    return 'hi'\n"
        "\n"
        "def compute(alpha, beta, gamma):\n"
        "    total = alpha + beta + gamma\n"
        "    return total\n"
    )
    target.write_text(orig, encoding="utf-8")

    patch = (
        "FILE: src/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def compute(alpha, beta, gamma):\n"
        "    total = alpha + gamma\n"
        "    return total\n"
        "=======\n"
        "def compute(alpha, beta, gamma):\n"
        "    return alpha * beta * gamma\n"
        ">>>>>>> REPLACE"
    )

    rc = apply_mod.apply_patch_text(patch, tmp_path)
    assert rc == 1
    assert target.read_text(encoding="utf-8") == orig

    err = capsys.readouterr().err
    assert "SEARCH-блок не найден в src/calc.py" in err
    assert "строки 4–6" in err
    assert "-    total = alpha + gamma" in err
    assert "+    total = alpha + beta + gamma" in err

    unrelated_hint = format_search_miss_hint(orig, "completely unrelated xyz\nabc 123", "src/calc.py")
    assert unrelated_hint == ""
