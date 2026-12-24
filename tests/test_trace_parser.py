from __future__ import annotations

import subprocess
import time
from pathlib import Path

from ai_kit.core.trace_parser import (
    LOGCAT_THREADTIME_RE,
    build_project_index,
    classify_trace_kind,
    normalize_log_lines,
    parse_crash_log,
    rank_suspect_files,
    resolve_jvm_frame,
    strip_logcat,
)


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True)


def test_logcat_threadtime_regex_is_redos_safe() -> None:
    evil = "04-12 10:15:22.100 1234 1234 E " + " " * 20000 + "a " * 2000
    t0 = time.perf_counter()
    assert LOGCAT_THREADTIME_RE.match(evil) is None
    assert time.perf_counter() - t0 < 0.2


def test_strip_logcat_and_normalize_filters_noise_and_ansi() -> None:
    assert strip_logcat("04-12 10:15:22.100 1 2 E MyTag  : boom") == ("E", "MyTag", "boom")
    assert strip_logcat("04-12 10:15:22.100 W/OtherTag( 42): warn") == ("W", "OtherTag", "warn")
    assert strip_logcat("I/BriefTag(7): info") == ("I", "BriefTag", "info")
    assert strip_logcat("plain line") == (None, None, "plain line")

    raw = (
        "\x1b[31m04-12 10:15:22.100 1 2 E Choreographer: skip\x1b[0m\r\n"
        "04-12 10:15:22.200 1 2 E AppTag: real error\r\n"
    )
    assert normalize_log_lines(raw) == [("E", "AppTag", "real error")]


def test_parse_crash_log_returns_not_found_for_plain_text(tmp_path: Path) -> None:
    parsed = parse_crash_log("hello world\nno errors here\n", tmp_path)
    assert parsed.found is False
    assert parsed.trace_kind == "build"
    assert parsed.files == []


def test_parse_anr_keeps_main_thread_and_ignores_other_threads(tmp_path: Path) -> None:
    _init_git(tmp_path)
    main_kt = tmp_path / "app/src/main/kotlin/com/example/app/MainActivity.kt"
    main_kt.parent.mkdir(parents=True)
    main_kt.write_text("package com.example.app\nclass MainActivity\n", encoding="utf-8")

    log = (
        "ANR in com.example.app (.MainActivity)\n"
        "Reason: Input dispatching timed out\n"
        "Load: 1.5 / 1.2 / 1.0\n"
        '"Signal Catcher" daemon prio=10 tid=2 Runnable\n'
        "  at com.example.app.Worker.run(Worker.kt:10)\n"
        '"main" prio=5 tid=1 Blocked\n'
        "  - waiting to lock <0x1234> (a java.lang.Object)\n"
        "  at com.example.app.MainActivity.onCreate(MainActivity.kt:25)\n"
        "\n"
    )

    parsed = parse_crash_log(log, tmp_path)
    assert parsed.found is True
    assert parsed.trace_kind == "jvm"
    assert "[ANR]" in parsed.trace
    assert "Reason: Input dispatching timed out" in parsed.trace
    assert "waiting to lock" in parsed.trace
    assert "Signal Catcher" not in parsed.trace
    assert "Worker.kt:10" not in parsed.trace
    assert parsed.files == ["app/src/main/kotlin/com/example/app/MainActivity.kt"]


def test_parse_obfuscated_crash_and_all_crashes_flag(tmp_path: Path) -> None:
    _init_git(tmp_path)
    a_kt = tmp_path / "app/src/main/kotlin/com/example/app/A.kt"
    b_kt = tmp_path / "app/src/main/kotlin/com/example/app/B.kt"
    a_kt.parent.mkdir(parents=True)
    a_kt.write_text("package com.example.app\nclass A\n", encoding="utf-8")
    b_kt.write_text("package com.example.app\nclass B\n", encoding="utf-8")

    obf_log = (
        "FATAL EXCEPTION: main\n"
        "java.lang.NullPointerException: boom\n"
        "    at a.b.c.d(SourceFile:1)\n"
        "    at x.y.z.w(SourceFile:2)\n"
    )
    obf = parse_crash_log(obf_log, tmp_path)
    assert obf.found is True
    assert obf.obfuscated is True
    assert obf.project_frames == 0

    multi_log = (
        "FATAL EXCEPTION: main\n"
        "java.lang.IllegalStateException: first\n"
        "    at com.example.app.A.run(A.kt:10)\n"
        "    ... 2 more\n"
        "java.lang.RuntimeException: second\n"
        "    at com.example.app.B.run(B.kt:20)\n"
    )
    latest = parse_crash_log(multi_log, tmp_path, all_crashes=False)
    assert latest.files == ["app/src/main/kotlin/com/example/app/B.kt"]
    all_parsed = parse_crash_log(multi_log, tmp_path, all_crashes=True)
    assert all_parsed.files == [
        "app/src/main/kotlin/com/example/app/B.kt",
        "app/src/main/kotlin/com/example/app/A.kt",
    ]


def test_parse_gradle_kotlinc_pytest_and_mixed_diagnostics(tmp_path: Path) -> None:
    kt_file = tmp_path / "app/src/main/kotlin/com/example/app/Util.kt"
    py_file = tmp_path / "tests/test_sample.py"
    kt_file.parent.mkdir(parents=True)
    py_file.parent.mkdir(parents=True)
    kt_file.write_text("package com.example.app\n", encoding="utf-8")
    py_file.write_text("def test_x():\n    assert 1 == 2\n", encoding="utf-8")

    mixed_log = "\n".join(
        [
            "> Task :app:compileKotlin FAILED",
            f"e: file://{kt_file}:12:5 Type mismatch",
            "   Actual: String",
            "   Expected: Int",
            f"FAILED {py_file.relative_to(tmp_path)}::test_x - AssertionError",
            f"{py_file}:2: AssertionError",
            "E   assert 1 == 2",
        ]
    )
    parsed = parse_crash_log(mixed_log, tmp_path)
    assert parsed.found is True
    assert parsed.trace_kind == "mixed"
    assert "[Build / Compiler / Lint]" in parsed.trace
    assert "Actual: String" in parsed.trace
    assert "E   assert 1 == 2" in parsed.trace
    assert "app/src/main/kotlin/com/example/app/Util.kt" in parsed.files
    assert "tests/test_sample.py" in parsed.files


def test_parse_python_caret_and_second_chain_marker(tmp_path: Path) -> None:
    mod = tmp_path / "pkg/mod.py"
    mod.parent.mkdir()
    mod.write_text("def f():\n    return 1 / 0\n", encoding="utf-8")

    log = "\n".join(
        [
            "Traceback (most recent call last):",
            f'  File "{mod}", line 2, in f',
            "    return 1 / 0",
            "           ~~^~~",
            "ZeroDivisionError: division by zero",
            "",
            "During handling of the above exception, another exception occurred:",
            "",
            "Traceback (most recent call last):",
            f'  File "{mod}", line 10, in g',
            "    f()",
            "ValueError: wrapped",
        ]
    )
    parsed = parse_crash_log(log, tmp_path)
    assert parsed.found is True
    assert parsed.trace_kind == "python"
    assert "~~^~~" in parsed.trace
    assert "During handling of the above exception" in parsed.trace
    assert parsed.files == ["pkg/mod.py"]


def test_resolve_jvm_frame_variants_and_extra_pkgs(tmp_path: Path) -> None:
    kt_top = tmp_path / "feature/src/main/kotlin/org/acme/foo/Helpers.kt"
    custom_dir = tmp_path / "legacy/Bar.kt"
    kt_top.parent.mkdir(parents=True)
    custom_dir.parent.mkdir(parents=True)
    kt_top.write_text("package org.acme.foo\nfun help() {}\n", encoding="utf-8")
    custom_dir.write_text("package org.acme.legacy\nclass Bar\n", encoding="utf-8")

    index = build_project_index(tmp_path, extra_pkgs=["org.acme.legacy"])
    assert resolve_jvm_frame(index, "org.acme.foo.HelpersKt.help", "Native Method", 1) is None
    assert resolve_jvm_frame(index, "android.view.View.draw", "View.java", 10) is None
    assert resolve_jvm_frame(index, "org.acme.foo.HelpersKt.help", "Unknown Source", None) == (
        "feature/src/main/kotlin/org/acme/foo/Helpers.kt",
        None,
        False,
    )
    assert resolve_jvm_frame(index, "org.acme.legacy.Bar.run", "Bar.kt", 7) == (
        "legacy/Bar.kt",
        7,
        False,
    )


def test_rank_suspect_files_and_classify_trace_kind() -> None:
    hits = [
        ("a.py", 1),
        ("a.py", 2),
        ("a.py", 3),
        ("a.py", 4),
        ("a.py", 5),
        ("a.py", 6),
        ("b.py", None),
        ("c.py", 9),
    ]
    files, total, hotspots = rank_suspect_files(hits, max_files=2)
    assert files == ["a.py", "b.py"]
    assert total == 3
    assert hotspots == "- `a.py` (строки: 1, 2, 3, 4, 5)\n- `b.py`"

    assert classify_trace_kind(False, False, False, []) == "build"
    assert classify_trace_kind(False, False, False, ["a.py"]) == "python"
    assert classify_trace_kind(False, False, True, []) == "jvm"
    assert classify_trace_kind(True, True, False, []) == "mixed"
