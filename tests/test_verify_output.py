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
    _extract_complexipy_failures,
    _extract_wrapped_title,
    _filter_complexipy_noise,
    _find_function_lineno_ast,
    _is_complexipy_output,
    check_python_syntax,
    collect_snapshot_files,
    collect_snapshot_py_files,
    collect_snapshot_removed_files,
    compact_verify_error,
    format_search_miss_hint,
    should_skip_verify_for_snapshot,
    write_last_test_log,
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
    assert "Actual lines on disk in src/calc.py (lines 4-6," in err
    assert "copy into SEARCH:" in err
    assert "   def compute(alpha, beta, gamma):" in err
    assert "       total = alpha + beta + gamma" in err
    assert "       return total" in err
    assert "-    total = alpha + gamma" not in err
    assert "+    total = alpha + beta + gamma" not in err
    assert "--- SEARCH" not in err
    assert "+++ " not in err
    assert "@@ " not in err

    crlf_hint = format_search_miss_hint(
        orig.replace("\n", "\r\n"),
        "def compute(alpha, beta, gamma):\r\n    total = alpha + gamma\r\n    return total\r\n",
        "src/calc.py",
    )
    assert "\r" not in crlf_hint
    assert "   def compute(alpha, beta, gamma):\n" in crlf_hint
    assert "       total = alpha + beta + gamma\n" in crlf_hint
    assert crlf_hint.endswith("       return total")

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
    assert collect_snapshot_files(tmp_path, snap) == ["pkg/notes.txt", "pkg/mod.py"]


def test_should_skip_verify_for_snapshot_allowlist_and_exclusions(tmp_path: Path):
    assert not should_skip_verify_for_snapshot(tmp_path, None)

    snap = tmp_path / ".ai" / "undo" / "s_allow"
    snap.mkdir(parents=True)
    manifest = snap / "manifest.json"
    manifest.write_text(json.dumps({"entries": []}), encoding="utf-8")
    assert not should_skip_verify_for_snapshot(tmp_path, snap)

    def _write_entries(rels: list[str]) -> None:
        for rel in rels:
            p = tmp_path / rel.replace("\\", "/")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x\n", encoding="utf-8")
        manifest.write_text(
            json.dumps({"entries": [{"rel_path": rel} for rel in rels]}),
            encoding="utf-8",
        )

    _write_entries(
        [
            "README.md",
            "docs\\Guide.RST",
            ".ai/current-task.md",
            ".AI\\Current-Map.MD",
            ".ai/archive/2026-12-27-plan.txt",
        ]
    )
    assert collect_snapshot_files(tmp_path, snap) == [
        "README.md",
        "docs/Guide.RST",
        ".ai/current-task.md",
        ".AI/Current-Map.MD",
        ".ai/archive/2026-12-27-plan.txt",
    ]
    assert should_skip_verify_for_snapshot(tmp_path, snap)

    for excluded in (
        "config.toml",
        "nested\\Config.TOML",
        "pyproject.toml",
        "pkg/pyproject.toml",
        "requirements.txt",
        "deps\\Requirements-Dev.TXT",
        ".ai/archive/pyproject.toml",
        "src/app.py",
        ".ai/notes.txt",
    ):
        _write_entries(["README.md", excluded])
        assert not should_skip_verify_for_snapshot(tmp_path, snap), excluded


def test_collect_snapshot_removed_files_and_existing_filtering(tmp_path: Path):
    assert collect_snapshot_removed_files(tmp_path, None) == []

    snap = tmp_path / ".ai" / "undo" / "s_removed"
    snap.mkdir(parents=True)
    assert collect_snapshot_removed_files(tmp_path, snap) == []

    manifest = snap / "manifest.json"
    manifest.write_text("{bad json", encoding="utf-8")
    assert collect_snapshot_removed_files(tmp_path, snap) == []

    manifest.write_text(json.dumps(["not-a-dict"]), encoding="utf-8")
    assert collect_snapshot_removed_files(tmp_path, snap) == []
    assert collect_snapshot_files(tmp_path, snap) == []

    manifest.write_text(json.dumps({"entries": "not-a-list"}), encoding="utf-8")
    assert collect_snapshot_removed_files(tmp_path, snap) == []

    existing = tmp_path / "README.md"
    existing.write_text("# readme\n", encoding="utf-8")

    entries = [
        "not-a-dict",
        {"rel_path": "README.md", "existed": True, "blob": "blobs/0001.bin"},
        {"rel_path": "legacy_missing.py", "existed": True, "blob": "blobs/0002.bin"},
        {"rel_path": "truthy_int.py", "deleted": 1},
        {"rel_path": "truthy_str.py", "deleted": "true"},
        {"rel_path": 123, "deleted": True},
        {"rel_path": "../escape.py", "deleted": True},
        {"rel_path": ".ai/undo/snap/manifest.json", "deleted": True},
        {"rel_path": "a.py", "existed": True, "blob": "blobs/0003.bin", "deleted": True},
        {"rel_path": "docs\\old.md", "existed": True, "blob": "blobs/0004.bin", "deleted": True},
        {"rel_path": "docs/old.md", "existed": True, "blob": "blobs/0004.bin", "deleted": True},
    ]
    manifest.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")

    assert collect_snapshot_files(tmp_path, snap) == ["README.md"]
    assert collect_snapshot_removed_files(tmp_path, snap) == ["a.py", "docs/old.md"]

    # Custom manifest name support
    custom = snap / "custom.json"
    custom.write_text(
        json.dumps({"version": 1, "entries": [{"rel_path": "docs/old.md", "deleted": True}]}),
        encoding="utf-8",
    )
    assert collect_snapshot_removed_files(tmp_path, snap, manifest_name="custom.json") == [
        "docs/old.md"
    ]

    # Symlinked path must be ignored
    outside = tmp_path.parent / f"{tmp_path.name}_outside.py"
    link_path = tmp_path / "linked.py"
    try:
        link_path.symlink_to(outside)
    except OSError:
        return
    manifest.write_text(
        json.dumps({"version": 1, "entries": [{"rel_path": "linked.py", "deleted": True}]}),
        encoding="utf-8",
    )
    assert collect_snapshot_removed_files(tmp_path, snap) == []


def test_should_skip_verify_for_snapshot_handles_removed_files(tmp_path: Path):
    snap = tmp_path / ".ai" / "undo" / "s_skip_removed"
    snap.mkdir(parents=True)
    manifest = snap / "manifest.json"
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")

    # DELETE: a.py + WRITE: README.md -> must NOT skip verify
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {"rel_path": "README.md", "existed": True, "blob": "blobs/0001.bin"},
                    {"rel_path": "a.py", "existed": True, "blob": "blobs/0002.bin", "deleted": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert not should_skip_verify_for_snapshot(tmp_path, snap)

    # DELETE: a.py alone -> must NOT skip verify
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {"rel_path": "a.py", "existed": True, "blob": "blobs/0002.bin", "deleted": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert not should_skip_verify_for_snapshot(tmp_path, snap)

    # DELETE: docs/old.md alone -> may skip verify
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "rel_path": "docs/old.md",
                        "existed": True,
                        "blob": "blobs/0003.bin",
                        "deleted": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_verify_for_snapshot(tmp_path, snap)

    # DELETE: docs/old.md + WRITE: README.md -> may skip verify
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {"rel_path": "README.md", "existed": True, "blob": "blobs/0001.bin"},
                    {
                        "rel_path": "docs/old.md",
                        "existed": True,
                        "blob": "blobs/0003.bin",
                        "deleted": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_verify_for_snapshot(tmp_path, snap)

    # DELETE: pyproject.toml -> must NOT skip verify
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "rel_path": "pyproject.toml",
                        "existed": True,
                        "blob": "blobs/0004.bin",
                        "deleted": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert not should_skip_verify_for_snapshot(tmp_path, snap)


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

    no_log_out = compact_verify_error(
        "app.py:2: boom\nplain error", fallback_tail=10, repo_root=tmp_path, write_log=False
    )
    assert "plain error" in no_log_out
    assert not (tmp_path / ".ai" / "last-test.log").exists()

    short_log = "app.py:2: boom\nplain error"
    short_out = compact_verify_error(short_log, fallback_tail=10, repo_root=tmp_path)
    assert "plain error" in short_out
    assert "--- app.py:2" in short_out
    log_path = tmp_path / ".ai" / "last-test.log"
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8") == short_log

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
    assert "Actual lines on disk in src/mod.py" in hint
    assert "copy into SEARCH:" in hint
    assert hint.endswith("   ... (+5 lines)")
    assert "Ближайший" not in hint
    assert "строк" not in hint
    assert "--- SEARCH" not in hint
    assert "+++ " not in hint
    assert "@@ " not in hint
    body_lines = hint.splitlines()[1:-1]
    assert len(body_lines) == 6
    assert all(ln.startswith("       value_") for ln in body_lines)


def test_format_search_miss_hint_source_label_default_empty_and_crlf():
    content = (
        "def compute(alpha, beta, gamma):\n"
        "    total = alpha + beta + gamma\n"
        "    return total\n"
    )
    search = (
        "def compute(alpha, beta, gamma):\n"
        "    total = alpha + gamma\n"
        "    return total\n"
    )

    default_prefix = "   Actual lines on disk in src/calc.py (lines 1-3, match "
    default_hint = format_search_miss_hint(content, search, "src/calc.py")
    assert default_hint.startswith(default_prefix)
    assert "— copy into SEARCH:" in default_hint
    assert "   def compute(alpha, beta, gamma):" in default_hint
    assert "       total = alpha + beta + gamma" in default_hint
    assert "       return total" in default_hint

    assert (
        format_search_miss_hint(content, search, "src/calc.py", source_label=None) == default_hint
    )
    assert format_search_miss_hint(content, search, "src/calc.py", source_label="") == default_hint

    custom_label = "Current in-memory buffer for src/calc.py"
    custom_hint = format_search_miss_hint(
        content,
        search,
        "src/calc.py",
        source_label=custom_label,
    )
    assert custom_hint.startswith(f"   {custom_label} (lines 1-3, match ")
    assert "Actual lines on disk" not in custom_hint
    assert "— copy into SEARCH:" in custom_hint
    assert "   def compute(alpha, beta, gamma):" in custom_hint
    assert "       total = alpha + beta + gamma" in custom_hint
    assert custom_hint.endswith("       return total")

    crlf_hint = format_search_miss_hint(
        content.replace("\n", "\r\n"),
        search.replace("\n", "\r\n"),
        "src/calc.py",
        source_label=custom_label,
    )
    assert "\r" not in crlf_hint
    assert crlf_hint == custom_hint

    assert format_search_miss_hint("", search, "src/calc.py", source_label=custom_label) == ""
    assert format_search_miss_hint(content, "", "src/calc.py", source_label=custom_label) == ""
    assert format_search_miss_hint("", "", "src/calc.py", source_label=custom_label) == ""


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


def test_compact_verify_error_filters_noise_statuses_passes_and_warnings(tmp_path: Path):
    warn_src = tmp_path / "src" / "warn_mod.py"
    err_src = tmp_path / "src" / "err_mod.py"
    warn_src.parent.mkdir(parents=True)
    warn_src.write_text("x = 1\n", encoding="utf-8")
    err_src.write_text("def run():\n    return 1 / 0\n", encoding="utf-8")

    pytest_out = (
        "=================================== FAILURES ===================================\n"
        "__________________________________ test_fail ___________________________________\n"
        '  File "src/err_mod.py", line 2, in run\n'
        "E   ZeroDivisionError: division by zero\n"
        "==================================== PASSES ====================================\n"
        "___________________________________ test_ok ____________________________________\n"
        "---------------------------- Captured stdout call ------------------------------\n"
        "noisy passed stdout\n"
        "=========================== short test summary info ============================\n"
        "PASSED tests/test_a.py::test_ok\n"
        "SKIPPED [1] tests/test_a.py:3: skip me\n"
        "XFAIL tests/test_a.py::test_xf\n"
        "FAILED tests/test_a.py::test_fail - ZeroDivisionError: division by zero\n"
        "============================== warnings summary ================================\n"
        "tests/test_a.py::test_ok\n"
        "  src/warn_mod.py:1: DeprecationWarning: legacy\n"
        "    x = 1\n"
        "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n"
        "1 failed, 1 passed, 1 skipped, 1 xfailed, 1 warning in 0.25s"
    )

    out = compact_verify_error(pytest_out, repo_root=tmp_path)
    assert "noisy passed stdout" not in out
    assert "PASSED tests/test_a.py" not in out
    assert "SKIPPED [1]" not in out
    assert "XFAIL tests/test_a.py" not in out
    assert "DeprecationWarning" not in out
    assert "capture-warnings.html" not in out
    assert "FAILED tests/test_a.py::test_fail" in out
    assert "1 failed, 1 passed, 1 skipped, 1 xfailed, 1 warning in 0.25s" in out
    assert "--- src/err_mod.py:2" in out
    assert (tmp_path / ".ai" / "last-test.log").is_file()

    # Non-pytest combined output filters status tokens, warning lines, and passed sections.
    combined = (
        "tests/test_a.py::test_1 PASSED [ 50%]\n"
        "tests/test_a.py::test_2 SKIPPED (win) [ 75%]\n"
        "tests/test_a.py::test_3 XFAIL [100%]\n"
        "src/warn_mod.py: UP-TO-DATE\n"
        "src/warn_mod.py: FROM-CACHE\n"
        "src/warn_mod.py: NO-SOURCE\n"
        "============================== warnings summary ================================\n"
        "  src/warn_mod.py:1: UserWarning: noisy\n"
        "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n"
        "1 passed, 1 warning in 0.05s\n"
        "src/warn_mod.py:1: Warning: ignore me\n"
        "  indented_warning_code()\n"
        "src/err_mod.py:2: error: division by zero\n"
        "FAILED tests/test_a.py::test_PASSED - DeprecationWarning: strict failure\n"
        "1 failed, 1 passed in 0.10s"
    )
    non_pytest_out = compact_verify_error(combined, repo_root=tmp_path)
    for unwanted in (
        "PASSED [ 50%]",
        "SKIPPED (win)",
        "XFAIL [100%]",
        "UP-TO-DATE",
        "FROM-CACHE",
        "NO-SOURCE",
        "UserWarning",
        "Warning: ignore me",
        "indented_warning_code()",
        "1 passed, 1 warning in 0.05s",
        "--- src/warn_mod.py",
    ):
        assert unwanted not in non_pytest_out
    assert "src/err_mod.py:2: error: division by zero" in non_pytest_out
    assert "FAILED tests/test_a.py::test_PASSED - DeprecationWarning: strict failure" in (
        non_pytest_out
    )
    assert "1 failed, 1 passed in 0.10s" in non_pytest_out
    assert "--- src/err_mod.py:2" in non_pytest_out


def test_write_last_test_log_and_write_log_flag(tmp_path: Path):
    assert write_last_test_log(None, "abc") is None
    rel = write_last_test_log(tmp_path, "first\r\nsecond\r\n")
    assert rel == ".ai/last-test.log"
    log_file = tmp_path / ".ai" / "last-test.log"
    assert log_file.read_text(encoding="utf-8") == "first\nsecond\n"

    # write_log=False leaves existing log untouched; write_log=True overwrites stale log.
    compact_verify_error("new failure", repo_root=tmp_path, write_log=False)
    assert log_file.read_text(encoding="utf-8") == "first\nsecond\n"

    compact_verify_error("new failure", repo_root=tmp_path, write_log=True)
    assert log_file.read_text(encoding="utf-8") == "new failure"

    # Reject symlinked .ai/last-test.log
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    log_file.unlink()
    try:
        log_file.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    assert write_last_test_log(tmp_path, "blocked") is None
    assert outside.read_text(encoding="utf-8") == "keep"


def test_compact_verify_error_edge_cases_gradle_tb_warnings_passes_and_all_noise(tmp_path: Path):
    app_py = tmp_path / "src" / "app.py"
    app_py.parent.mkdir(parents=True)
    app_py.write_text("import warnings\ndef run():\n    warnings.warn('boom')\n", encoding="utf-8")

    # Gradle > Task UP-TO-DATE/FROM-CACHE/NO-SOURCE are filtered while > Task ... FAILED stays.
    gradle_out = (
        "> Task :app:compileKotlin UP-TO-DATE\n"
        "> Task :app:compileTestKotlin FROM-CACHE\n"
        "> Task :app:processResources NO-SOURCE\n"
        "> Task :app:test FAILED\n"
        "FAILURE: Build failed with an exception.\n"
    )
    compacted_gradle = compact_verify_error(gradle_out, repo_root=tmp_path)
    assert "UP-TO-DATE" not in compacted_gradle
    assert "FROM-CACHE" not in compacted_gradle
    assert "NO-SOURCE" not in compacted_gradle
    assert "> Task :app:test FAILED" in compacted_gradle

    # Traceback ending in a Warning subclass + compiler error mentioning Warning: are preserved.
    tb_warning = (
        "Traceback (most recent call last):\n"
        '  File "src/app.py", line 3, in run\n'
        "    warnings.warn('boom')\n"
        "DeprecationWarning: boom\n"
        "src/app.py:3: error: Unhandled DeprecationWarning: boom\n"
    )
    compacted_tb = compact_verify_error(tb_warning, repo_root=tmp_path)
    assert "DeprecationWarning: boom" in compacted_tb
    assert "src/app.py:3: error: Unhandled DeprecationWarning: boom" in compacted_tb

    # ERROR: inside PASSES stdout must not disable skip_section for remaining PASSES lines.
    passes_leak = (
        "==================================== PASSES ====================================\n"
        "___________________________________ test_ok ____________________________________\n"
        "ERROR: expected log from passing test\n"
        "leaked passing stdout line\n"
        "1 failed, 1 passed in 0.05s\n"
    )
    compacted_passes = compact_verify_error(passes_leak, repo_root=tmp_path)
    assert "leaked passing stdout line" not in compacted_passes
    assert "1 failed, 1 passed in 0.05s" in compacted_passes

    # Non-pytest output where every line looks like noise still falls back to tail lines.
    all_noise = "\n".join(f"WARNING: noisy line {i}" for i in range(10))
    compacted_noise = compact_verify_error(all_noise, fallback_tail=3, repo_root=tmp_path)
    assert "WARNING: noisy line 9" in compacted_noise
    assert "WARNING: noisy line 0" not in compacted_noise
    assert ".ai/last-test.log" in compacted_noise


def test_compact_verify_error_pyscn_collapses_clones_and_prioritizes_errors(tmp_path: Path):
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    long_fn = src / "long_fn.py"
    long_fn.write_text("\n".join(f"x_{i} = {i}" for i in range(1, 20)) + "\n", encoding="utf-8")
    dup_py = src / "dup.py"
    dup_py.write_text("def dup():\n    return 1\n", encoding="utf-8")
    note_py = src / "note.py"
    note_py.write_text("val = 42\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("def ext():\n    return 0\n", encoding="utf-8")

    # Mixed pyscn output: prioritize real error over later note and clone of lines;
    # keep preserved failure lines containing "clone of".
    mixed = (
        "src/long_fn.py:5: function big is too long (120 lines)\n"
        "src/note.py:1: style notice\n"
        "src/dup.py:1: clone of src/note.py:1 (similarity 0.95)\n"
        "src/dup.py:2: clone of src/long_fn.py:1 (similarity 0.91)\n"
        "src/dup.py:1: Clone of src/other.py:3\n"
        "FAILED tests/test_dup.py::test_clone - clone of helper"
    )
    out = compact_verify_error(mixed, repo_root=repo)
    assert "src/long_fn.py:5: function big is too long (120 lines)" in out
    assert "src/dup.py:1: clone of" not in out
    assert "src/dup.py:2: clone of" not in out
    assert "Clone of src/other.py:3" not in out
    assert "... (3 'clone of ...' lines collapsed)" in out
    assert "FAILED tests/test_dup.py::test_clone - clone of helper" in out
    assert "--- src/long_fn.py:5" in out
    assert "--- src/dup.py" not in out
    assert "--- src/note.py" not in out
    assert ".ai/last-test.log" in out
    saved_log = (repo / ".ai" / "last-test.log").read_text(encoding="utf-8")
    assert "src/dup.py:1: clone of" in saved_log

    # Output consisting only of clone of lines stays non-empty and attaches no source window.
    only_clones = "\n".join(f"src/dup.py:{i}: clone of src/note.py:1" for i in range(1, 6))
    out_clones = compact_verify_error(only_clones, repo_root=repo)
    assert out_clones.startswith("... (5 'clone of ...' lines collapsed)")
    assert "--- " not in out_clones
    assert ".ai/last-test.log" in out_clones

    # Path outside repo root is handled safely without window attachment.
    outside_only = "\n".join(
        [
            f"{outside}:1: function ext is too long (90 lines)",
            "src/dup.py:1: clone of src/note.py:1",
        ]
    )
    out_outside = compact_verify_error(outside_only, repo_root=repo)
    assert f"{outside}:1: function ext is too long (90 lines)" in out_outside
    assert "... (1 'clone of ...' lines collapsed)" in out_outside
    assert "--- " not in out_outside

    # Without priority matches, fallback selects the last non-clone local frame.
    fallback_out = (
        "src/long_fn.py:2: minor hint\n"
        "src/note.py:1: another hint\n"
        "src/dup.py:1: clone of src/long_fn.py:2"
    )
    out_fallback = compact_verify_error(fallback_out, repo_root=repo)
    assert "--- src/note.py:1" in out_fallback
    assert "--- src/dup.py" not in out_fallback

    # complexity and Error keywords also take priority over later non-priority frames.
    for msg in ("cyclomatic complexity is 20", "Error: bad config"):
        prio_out = f"src/long_fn.py:3: {msg}\nsrc/note.py:1: minor hint\n"
        compacted_prio = compact_verify_error(prio_out, repo_root=repo)
        assert "--- src/long_fn.py:3" in compacted_prio
        assert "--- src/note.py" not in compacted_prio

    # Paths/frames containing "error" must not falsely take priority over the last local frame.
    err_dir = src / "error"
    err_dir.mkdir()
    err_handler = err_dir / "handler.py"
    err_handler.write_text("def handle():\n    return 1\n", encoding="utf-8")
    for frame_out in (
        "src/error/handler.py:1: in handle\nsrc/note.py:1: in caller\n",
        "src/error/handler.py:1: minor hint\nsrc/note.py:1: another hint\n",
        (
            '  File "src/error/handler.py", line 1, in handle\n'
            '  File "src/note.py", line 1, in caller\n'
        ),
    ):
        compacted_frame = compact_verify_error(frame_out, repo_root=repo)
        assert "--- src/note.py:1" in compacted_frame
        assert "--- src/error/handler.py" not in compacted_frame
    real_err = "src/error/handler.py:1: Error: real error\nsrc/note.py:1: minor hint\n"
    compacted_real_err = compact_verify_error(real_err, repo_root=repo)
    assert "--- src/error/handler.py:1" in compacted_real_err
    assert "--- src/note.py" not in compacted_real_err


def test_is_complexipy_output_detection():
    assert _is_complexipy_output(["──────── Analysis completed! ────────"])
    assert _is_complexipy_output(["──────── complexipy ────────"])
    assert _is_complexipy_output(["Failed functions:"])
    assert _is_complexipy_output(["  route_event 20 FAILED"])
    assert _is_complexipy_output(["  add 0 PASSED"])
    assert _is_complexipy_output(["  current_state 58 (last: 52, Δ = +6) ❌ FAILED"])
    assert _is_complexipy_output(["  MyClass::run 18 (new, Δ = +18) ❌ FAILED"])
    assert _is_complexipy_output(["  _ok 12 ✓ PASSED"])

    assert not _is_complexipy_output([])
    assert not _is_complexipy_output(["tests/test_a.py::test_ok PASSED [100%]"])
    assert not _is_complexipy_output(["src/app.py:10: error: bad type"])
    assert not _is_complexipy_output(["src/dup.py:1: clone of src/note.py:1"])
    assert not _is_complexipy_output(['  File "complexipy/cli.py", line 1, in main'])


def test_compact_verify_error_filters_complexipy_empty_headers_and_banner(tmp_path: Path):
    raw_output = (
        "──────────────────────────────── complexipy ─────────────────────────────────\n"
        "./src/good.py\n"
        "  helper_a 2 PASSED\n"
        "  helper_b 5 (last: 6, Δ = -1) ✓ PASSED\n"
        "\n"
        ".\\src\\win_good.py\n"
        "  simple 0 PASSED\n"
        "C:\\repo\\src\\empty.py\n"
        "  noop 1 PASSED\n"
        "./src/bad.py\n"
        "  ok_fn 1 PASSED\n"
        "  current_state 58 (last: 52, Δ = +6) ❌ FAILED\n"
        "  MyClass::method_name 18 FAILED\n"
        "src/colon_good.py:\n"
        "  clean 3 PASSED\n"
        "Failed functions:\n"
        "- ./src/bad.py: current_state, MyClass::method_name\n"
        "────────────────────────── Analysis completed! ───────────────────────────"
    )

    out = compact_verify_error(raw_output, repo_root=tmp_path)
    for unwanted in (
        "./src/good.py",
        ".\\src\\win_good.py",
        "C:\\repo\\src\\empty.py",
        "src/colon_good.py:",
        "PASSED",
        "Analysis completed!",
    ):
        assert unwanted not in out
    assert "./src/bad.py" in out
    assert "current_state 58 (last: 52, Δ = +6) ❌ FAILED" in out
    assert "MyClass::method_name 18 FAILED" in out
    assert "Failed functions:" in out
    assert "- ./src/bad.py: current_state, MyClass::method_name" in out

    saved_log = (tmp_path / ".ai" / "last-test.log").read_text(encoding="utf-8")
    assert "Analysis completed!" in saved_log
    assert "./src/good.py" in saved_log


def test_compact_verify_error_complexipy_without_failed_section_crlf_and_all_passed(
    tmp_path: Path,
):
    no_section_crlf = (
        "./src/a.py\r\n"
        "  ok_1 2 PASSED\r\n"
        "C:\\repo\\src\\b.py\r\n"
        "  ok_2 1 PASSED\r\n"
        "  Outer::Inner::run 20 (new, Δ = +20) ❌ FAILED\r\n"
        "./src/c.py\r\n"
        "  ok_3 0 PASSED\r\n"
        "\r\n"
        "──────── Analysis completed! ────────"
    )
    out = compact_verify_error(no_section_crlf, repo_root=tmp_path)
    assert "\r" not in out
    assert "./src/a.py" not in out
    assert "./src/c.py" not in out
    assert "PASSED" not in out
    assert "Analysis completed!" not in out
    assert out == "C:\\repo\\src\\b.py\n  Outer::Inner::run 20 (new, Δ = +20) ❌ FAILED"

    all_passed = (
        "./src/only_good.py\n"
        "  ok_fn 0 PASSED\n"
        "──────── Analysis completed! ────────"
    )
    assert compact_verify_error(all_passed, repo_root=tmp_path) == ""
    assert _filter_complexipy_noise(all_passed.splitlines()) == []

    direct_lines = [
        "./src/empty.py",
        "  ok 1 PASSED",
        "src/fail.py:",
        "  ok2 0 PASSED",
        "  big 19 FAILED",
        "──────── Analysis completed! ────────",
    ]
    assert _filter_complexipy_noise(direct_lines) == ["src/fail.py:", "  big 19 FAILED"]


def test_extract_complexipy_failures_headers_section_and_edge_cases():
    assert _extract_complexipy_failures([]) == []

    lines = [
        "  orphan_fn 30 FAILED",
        "──────────────────────────────── complexipy ─────────────────────────────────",
        "./src/bad.py",
        "  ok_fn 2 PASSED",
        "  current_state 58 (last: 52, Δ = +6) ❌ FAILED",
        "  MyClass::run 18 FAILED",
        "src/other.py:",
        "  fetch 22 (new, Δ = +22) ✗ FAILED",
        "Failed functions:",
        "- ./src/bad.py: current_state, MyClass::run, extra_fn",
        "* C:\\repo\\src\\win.py: Outer::Inner::run",
        "• ./src/colon.py: handler (19)",
        "────────────────────────── Analysis completed! ───────────────────────────",
        "  after_done 99 FAILED",
    ]
    assert _extract_complexipy_failures(lines) == [
        ("./src/bad.py", "current_state"),
        ("./src/bad.py", "MyClass::run"),
        ("src/other.py", "fetch"),
        ("./src/bad.py", "extra_fn"),
        ("C:\\repo\\src\\win.py", "Outer::Inner::run"),
        ("./src/colon.py", "handler"),
    ]

    crlf_lines = (
        "Failed functions:\r\n"
        "- .\\src\\a.py: fn_a, fn_b\r\n"
        "src/b.py:\r\n"
        "  fn_c 20 FAILED\r\n"
    ).splitlines()
    assert _extract_complexipy_failures(crlf_lines) == [
        (".\\src\\a.py", "fn_a"),
        (".\\src\\a.py", "fn_b"),
        ("src/b.py", "fn_c"),
    ]


def test_find_function_lineno_ast_defs_methods_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = tmp_path / "mod.py"
    mod.write_text(
        "def top_fn():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
        "\n"
        "async def async_top():\n"
        "    return 2\n"
        "\n"
        "class Outer:\n"
        "    def method(self):\n"
        "        return 3\n"
        "\n"
        "    class Inner:\n"
        "        async def run(self):\n"
        "            return 4\n"
        "\n"
        "class Other:\n"
        "    def top_fn(self):\n"
        "        return 5\n",
        encoding="utf-8",
    )

    assert _find_function_lineno_ast(mod, "top_fn") == 1
    assert _find_function_lineno_ast(mod, "top_fn::inner") == 2
    assert _find_function_lineno_ast(mod, "async_top") == 6
    assert _find_function_lineno_ast(mod, "Outer::method") == 10
    assert _find_function_lineno_ast(mod, "Outer::Inner::run") == 14
    assert _find_function_lineno_ast(mod, "Other::top_fn") == 18
    assert _find_function_lineno_ast(mod, "method") == 10
    assert _find_function_lineno_ast(mod, "run") == 14
    assert _find_function_lineno_ast(mod, "Outer::missing") is None
    assert _find_function_lineno_ast(mod, "Outer::async_top") is None
    assert _find_function_lineno_ast(mod, "") is None
    assert _find_function_lineno_ast(mod, "::") is None
    assert _find_function_lineno_ast(mod, "Outer::") is None
    assert _find_function_lineno_ast(mod, "::method") is None

    cp1251_file = tmp_path / "cp1251_ok.py"
    cp1251_file.write_bytes(
        b"# -*- coding: cp1251 -*-\n"
        b"msg = '\xef\xf0\xe8\xe2\xe5\xf2'\n"
        b"def greet():\n"
        b"    return msg\n"
    )
    assert _find_function_lineno_ast(cp1251_file, "greet") == 3

    syntax_bad = tmp_path / "syntax_bad.py"
    syntax_bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    assert _find_function_lineno_ast(syntax_bad, "broken") is None

    null_bytes = tmp_path / "null_bytes.py"
    null_bytes.write_bytes(b"def f():\n    pass\n\x00")
    assert _find_function_lineno_ast(null_bytes, "f") is None

    unreadable = tmp_path / "unreadable.py"
    unreadable.write_text("def nope():\n    return 0\n", encoding="utf-8")
    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        if self == unreadable:
            raise OSError("permission denied")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    assert _find_function_lineno_ast(unreadable, "nope") is None


def test_compact_verify_error_attaches_complexipy_source_windows(tmp_path: Path):
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text("def secret():\n    return 42\n", encoding="utf-8")

    bad_text = (
        "def ok():\n"
        "    return 0\n"
        "\n"
        "def heavy_fn(x):\n"
        "    return x + 1\n"
        "\n"
        "class Worker:\n"
        "    async def process(self, data):\n"
        "        return data\n"
        "\n"
        "def third_fn():\n"
        "    return 3\n"
        "\n"
        "def fourth_fn():\n"
        "    return 4\n"
    )
    (src / "bad.py").write_text(bad_text, encoding="utf-8")
    (src / "syntax_bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (src / "binary.py").write_bytes(b"\xff\xfe\x00\x01")
    link_path = src / "linked.py"
    try:
        link_path.symlink_to(outside)
    except OSError:
        link_path = None

    raw_output = "\n".join(
        [
            "──────────────────────────────── complexipy ─────────────────────────────────",
            "./src/bad.py",
            "  ok 1 PASSED",
            "  heavy_fn 25 (last: 20, Δ = +5) ❌ FAILED",
            "  Worker::process 19 FAILED",
            "./src/syntax_bad.py",
            "  broken 16 FAILED",
            "./src/binary.py",
            "  bad_bytes 16 FAILED",
            "../outside.py",
            "  secret 16 FAILED",
            *(["./src/linked.py", "  secret 16 FAILED"] if link_path is not None else []),
            "Failed functions:",
            "- ./src/bad.py: heavy_fn, Worker::process, third_fn, fourth_fn",
            "────────────────────────── Analysis completed! ───────────────────────────",
        ]
    )

    out = compact_verify_error(raw_output, fallback_tail=4, repo_root=repo)
    sha8 = norm_sha8(bad_text)
    assert out.count("--- src/bad.py:4 ") == 1
    assert f"--- src/bad.py:4 (строки 1–15) [sha:{sha8}] ---" in out
    assert ">   4 | def heavy_fn(x):" in out
    assert f"--- src/bad.py:8 (строки 1–15) [sha:{sha8}] ---" in out
    assert ">   8 |     async def process(self, data):" in out
    assert f"--- src/bad.py:11 (строки 1–15) [sha:{sha8}] ---" in out
    assert ">  11 | def third_fn():" in out
    # Capped at _DEFAULT_MAX_WINDOWS == 3.
    assert "--- src/bad.py:14" not in out
    assert "outside.py" not in out.split("--- src/bad.py:4")[1]
    assert "linked.py" not in out.split("--- src/bad.py:4")[1]
    assert "syntax_bad.py:" not in out
    assert "binary.py:" not in out
    assert ".ai/last-test.log" in out
    assert "Analysis completed!" in (repo / ".ai" / "last-test.log").read_text(encoding="utf-8")

    # Failed functions:-only output without file headers also attaches windows.
    section_only = (
        "Failed functions:\n"
        "- .\\src\\bad.py: Worker::process\n"
    )
    out_section = compact_verify_error(section_only, repo_root=repo)
    assert f"--- src/bad.py:8 (строки 1–15) [sha:{sha8}] ---" in out_section
    assert ">   8 |     async def process(self, data):" in out_section
