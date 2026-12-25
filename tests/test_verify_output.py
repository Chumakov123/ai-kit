from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from ai_kit.core import watcher as watcher_mod
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.patcher import apply_patch_text
from ai_kit.core.verify_output import (
    _extract_wrapped_title,
    check_python_syntax,
    collect_snapshot_py_files,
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
    monkeypatch.setattr(watcher_mod, "write_clipboard", lambda text: captured_clip.append(text) or True)

    called_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        called_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    rc = watcher_mod.run_verify(tmp_path, None, undo_snapshot=snap_dir)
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

    rc = apply_patch_text(patch, tmp_path)
    assert rc == 1
    assert target.read_text(encoding="utf-8") == orig

    err = capsys.readouterr().err
    assert "SEARCH-блок не найден в src/calc.py" in err
    assert "строки 4–6" in err
    assert "-    total = alpha + gamma" in err
    assert "+    total = alpha + beta + gamma" in err

    unrelated_hint = format_search_miss_hint(orig, "completely unrelated xyz\nabc 123", "src/calc.py")
    assert unrelated_hint == ""


def test_collect_snapshot_py_files_edge_cases(tmp_path: Path):
    assert collect_snapshot_py_files(tmp_path, None) == []

    snap = tmp_path / ".ai" / "undo" / "s1"
    snap.mkdir(parents=True)
    assert collect_snapshot_py_files(tmp_path, snap) == []

    manifest = snap / "manifest.json"
    manifest.write_text("{bad json", encoding="utf-8")
    assert collect_snapshot_py_files(tmp_path, snap) == []

    manifest.write_text(json.dumps({"entries": "not-a-list"}), encoding="utf-8")
    assert collect_snapshot_py_files(tmp_path, snap) == []

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "notes.txt").write_text("text\n", encoding="utf-8")
    manifest.write_text(
        json.dumps(
            {
                "entries": [
                    "not-a-dict",
                    {"rel_path": "pkg/notes.txt"},
                    {"rel_path": "../escape.py"},
                    {"rel_path": "pkg/missing.py"},
                    {"rel_path": "pkg/mod.py"},
                    {"rel_path": "pkg/mod.py"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert collect_snapshot_py_files(tmp_path, snap) == ["pkg/mod.py"]


def test_check_python_syntax_caret_and_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bad = tmp_path / "caret.py"
    bad.write_text("x = 1 +\n", encoding="utf-8")
    unreadable = tmp_path / "unreadable.py"
    unreadable.write_text("y = 2\n", encoding="utf-8")

    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        if self == unreadable:
            raise OSError("permission denied")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)

    errors = check_python_syntax(tmp_path, ["../escape.py", "unreadable.py", "caret.py"])
    assert len(errors) == 1
    assert "caret.py:1:" in errors[0]
    assert "^" in errors[0]


def test_compact_verify_error_non_pytest_branches(tmp_path: Path):
    assert compact_verify_error("", repo_root=tmp_path) == ""

    app_py = tmp_path / "app.py"
    app_py.write_text("def run():\n    raise RuntimeError('fail')\n", encoding="utf-8")

    short_log = "app.py:2: boom\nplain error"
    short_out = compact_verify_error(short_log, fallback_tail=10, repo_root=tmp_path)
    assert "plain error" in short_out
    assert "--- app.py:2" in short_out
    assert not (tmp_path / ".ai" / "last-test.log").exists()

    long_plain = "\n".join(f"line {i}" for i in range(25))
    long_out = compact_verify_error(long_plain, fallback_tail=5, repo_root=tmp_path)
    assert "line 24" in long_out
    assert "line 0" not in long_out
    assert ".ai/last-test.log" in long_out

    tb_text = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/usr/lib/python3.11/runpy.py", line 88, in _run_code',
            "    exec(code, run_globals)",
            '  File "app.py", line 2, in run',
            *[f"    step_{i}()" for i in range(20)],
            "E   RuntimeError: fail",
        ]
    )
    tb_out = compact_verify_error(
        tb_text, max_total_lines=10, fallback_tail=8, repo_root=tmp_path
    )
    assert "/usr/lib/python3.11/runpy.py" not in tb_out
    assert "E   RuntimeError: fail" in tb_out
    assert "--- app.py:2" in tb_out
    assert ".ai/last-test.log" in tb_out


def test_compact_verify_error_multi_failure_priority_clip_and_summary_cap(tmp_path: Path):
    files: list[Path] = []
    for idx in range(4):
        f = tmp_path / f"m{idx}.py"
        f.write_text("\n".join(f"v{idx}_{ln} = {ln}" for ln in range(1, 10)), encoding="utf-8")
        files.append(f)

    # First test triggers priority clipping (len(keep) >= limit); 4 tests overflow details budget.
    blocks = []
    for idx, f in enumerate(files):
        blocks.extend(
            [
                f"_______________________________ test_case_{idx} ________________________________",
                f'  File "{f.name}", line 5, in test_case_{idx}',
                "    ctx_a()",
                "    ctx_b()",
                *[f"E   assert {idx} == {k}" for k in range(10)],
            ]
        )

    summary_entries = [f"FAILED tests/test_m.py::test_case_{i}" for i in range(35)]
    pytest_out = "\n".join(
        [
            "=================================== FAILURES ===================================",
            *blocks,
            "=========================== short test summary info ===========================",
            *summary_entries,
            "============================== warnings summary ===============================",
            "  UserWarning: ignored",
            "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
            "4 failed, 1 warning in 0.30s",
        ]
    )

    out = compact_verify_error(
        pytest_out,
        max_lines_per_test=8,
        max_total_lines=40,
        repo_root=tmp_path,
    )
    assert "не поместились; см. summary ниже" in out
    assert "4 failed, 1 warning in 0.30s" in out
    assert "FAILED tests/test_m.py::test_case_34" in out
    assert "FAILED tests/test_m.py::test_case_0\n" not in out
    assert "FAILED tests/test_m.py::test_case_1\n" not in out
    # max_windows=3 caps source windows at 3 even though 4 files failed.
    assert "--- m0.py:5" in out
    assert "--- m1.py:5" in out
    assert "--- m2.py:5" in out
    assert "--- m3.py:5" not in out
    assert ".ai/last-test.log" in out


def test_compact_verify_error_pulls_final_line_and_skips_noise_continuations(tmp_path: Path):
    src = tmp_path / "ok.py"
    src.write_text("x = 1\n", encoding="utf-8")
    noise_file = tmp_path / ".venv" / "lib" / "site-packages" / "noise.py"

    pytest_out = "\n".join(
        [
            "=================================== FAILURES ===================================",
            "__________________________________ test_one ____________________________________",
            f'  File "{noise_file}", line 99, in external',
            "    indented_noise()",
            "",
            "non_indented_context_line",
            f"{src.resolve()}:1: in test_one",
            "E   AssertionError: bad",
            "1 failed in 0.05s",
        ]
    )

    out = compact_verify_error(pytest_out, repo_root=tmp_path)
    assert "indented_noise()" not in out
    assert "non_indented_context_line" in out
    assert "AssertionError: bad" in out
    assert "1 failed in 0.05s" in out
    assert "--- ok.py:1" in out

    # Without repo_root, no windows or log file are written.
    out_no_root = compact_verify_error(pytest_out, repo_root=None)
    assert "--- ok.py" not in out_no_root


def test_format_search_miss_hint_quick_ratio_and_diff_truncation():
    assert format_search_miss_hint("", "abc", "f.py") == ""
    assert format_search_miss_hint("abc", "", "f.py") == ""

    content = "\n".join(
        [
            "def unrelated():",
            "    return 0",
            "",
            *[f"    value_{i} = {i} + offset_val" for i in range(12)],
        ]
    )
    search_no_exact_line = "\n".join(
        [f"    value_{i} = {i} + offset_value" for i in range(12)]
    )
    hint = format_search_miss_hint(
        content, search_no_exact_line, "src/mod.py", min_ratio=0.35, max_diff_lines=6
    )
    assert "Ближайший фрагмент в src/mod.py" in hint
    assert "... (+" in hint


def test_wrapped_title_parsing_edge_cases_and_custom_final_section(tmp_path: Path):
    assert _extract_wrapped_title("", "=", 4) is None
    assert _extract_wrapped_title("   ", "=", 4) is None
    assert _extract_wrapped_title("=== ERRORS ===", "=", 4) is None
    assert _extract_wrapped_title("====ERRORS====", "=", 4) is None
    assert _extract_wrapped_title("====    ====", "=", 4) is None
    assert _extract_wrapped_title("==========", "=", 4) is None
    assert _extract_wrapped_title("==== ERRORS ====", "=", 4) == "ERRORS"
    assert _extract_wrapped_title("__ test_item __", "_", 2) == "test_item"
    assert _extract_wrapped_title("=" * 4000 + " " * 4000 + "!", "=", 4) is None
    assert _extract_wrapped_title("_" * 4000 + " " * 4000 + "!", "_", 2) is None

    src = tmp_path / "m.py"
    src.write_text("x = 1\n", encoding="utf-8")
    pytest_out = (
        "=================================== FAILURES ===================================\n"
        "__________________________________ test_one ____________________________________\n"
        '  File "m.py", line 1, in test_one\n'
        "E   AssertionError: bad\n"
        "============================== warnings summary ===============================\n"
        "  UserWarning: skipped non-last warning\n"
        "============================== custom final info ==============================\n"
        "1 failed in 0.05s"
    )
    out = compact_verify_error(pytest_out, repo_root=tmp_path)
    assert "skipped non-last warning" not in out
    assert "custom final info" in out
    assert "1 failed in 0.05s" in out
