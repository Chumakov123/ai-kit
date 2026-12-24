from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from ai_kit.core import gradle_runner
from ai_kit.core.gradle_runner import (
    GradleCliOptions,
    GradleRunContext,
    MaxLinesError,
    ParsedGradleOutput,
    build_java_env,
    cleanup_old_logs,
    deduplicate_errors,
    deduplicate_warnings,
    discard_log,
    find_gradle_cmd,
    format_failure_output,
    format_success_output,
    normalize_path,
    parse_cli_args,
    parse_fresh_junit_xml,
    parse_gradle_output,
    prepare_log_path,
    read_gradle_java_home,
    run_gradle_stream,
    trim_stacktrace,
    truncate_output_lines,
    wait_for_process,
)


def _make_fake_jdk(jdk_dir: Path) -> Path:
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = jdk_dir / "bin" / exe_name
    java_bin.parent.mkdir(parents=True, exist_ok=True)
    java_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    java_bin.chmod(0o755)
    return jdk_dir


def test_parse_cli_args_and_max_lines_errors():
    opts = parse_cli_args(["--raw", "--warnings", "--max-lines=20", "check"])
    assert isinstance(opts, GradleCliOptions)
    assert opts == (True, True, 20, ["check"])
    assert parse_cli_args(["--max-lines", "5", "test"]) == (False, False, 5, ["test"])

    with pytest.raises(MaxLinesError, match="требует"):
        parse_cli_args(["--max-lines"])
    with pytest.raises(MaxLinesError, match="Некорректное"):
        parse_cli_args(["--max-lines", "nope"])
    with pytest.raises(MaxLinesError, match=">= 1"):
        parse_cli_args(["--max-lines=0"])


def test_prepare_discard_and_cleanup_logs(tmp_path: Path):
    log_path, created_temp = prepare_log_path(None)
    try:
        assert created_temp is True
        assert log_path.parent.name.startswith("ai-logs-")
        log_path.write_text("ok", encoding="utf-8")
    finally:
        discard_log(log_path, remove_parent_dir=created_temp)
    assert not log_path.exists()
    assert not log_path.parent.exists()

    custom_dir = tmp_path / "custom-logs"
    custom_log, custom_temp = prepare_log_path(custom_dir)
    assert custom_temp is False
    assert custom_dir.is_dir()
    custom_log.write_text("x", encoding="utf-8")
    discard_log(custom_log, remove_parent_dir=False)
    assert custom_dir.is_dir()

    cleanup_old_logs(None)
    cleanup_old_logs(tmp_path / "does-not-exist")

    old_log = custom_dir / "gradle-old.log"
    fresh_log = custom_dir / "gradle-fresh.log"
    other = custom_dir / "other.txt"
    for f in (old_log, fresh_log, other):
        f.write_text("x", encoding="utf-8")
    old_mtime = time.time() - 90000
    os.utime(old_log, (old_mtime, old_mtime))
    os.utime(other, (old_mtime, old_mtime))

    cleanup_old_logs(custom_dir)
    assert not old_log.exists()
    assert fresh_log.exists()
    assert other.exists()


def test_discard_log_ignores_non_empty_parent_dir(tmp_path: Path):
    parent = tmp_path / "non-empty"
    parent.mkdir()
    log_file = parent / "gradle-1.log"
    keep_file = parent / "keep.log"
    log_file.write_text("a", encoding="utf-8")
    keep_file.write_text("b", encoding="utf-8")
    discard_log(log_file, remove_parent_dir=True)
    assert not log_file.exists()
    assert parent.exists()
    assert keep_file.exists()


def test_cleanup_old_logs_sweeps_stale_temp_dirs(tmp_path: Path, monkeypatch):
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    old_dir = fake_tmp / "ai-logs-old"
    old_dir.mkdir()
    old_log = old_dir / "gradle-old.log"
    old_log.write_text("old", encoding="utf-8")
    old_mtime = time.time() - 90000
    os.utime(old_log, (old_mtime, old_mtime))
    os.utime(old_dir, (old_mtime, old_mtime))

    fresh_dir = fake_tmp / "ai-logs-fresh"
    fresh_dir.mkdir()
    fresh_log = fresh_dir / "gradle-fresh.log"
    fresh_log.write_text("fresh", encoding="utf-8")

    monkeypatch.setattr(gradle_runner.tempfile, "gettempdir", lambda: str(fake_tmp))
    cleanup_old_logs(None)

    assert not old_dir.exists()
    assert fresh_dir.exists()
    assert fresh_log.exists()


def test_build_java_env_branches(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    jdk = _make_fake_jdk(tmp_path / "jdk")
    mac_jdk = _make_fake_jdk(tmp_path / "mac_jdk")
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    # Found in PATH on non-darwin
    env = build_java_env(
        tmp_path,
        which_fn=lambda _n, path=None: "/opt/java/bin/java",
        platform="linux",
    )
    assert "JAVA_HOME" not in env

    # macOS java_home tool succeeds
    orig_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if self == Path("/usr/libexec/java_home"):
            return True
        return orig_is_file(self)

    def fake_run_ok(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["/usr/libexec/java_home"],
            returncode=0,
            stdout=f"{mac_jdk}\n",
        )

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    env = build_java_env(
        tmp_path,
        which_fn=lambda _n, path=None: "/usr/bin/java",
        run_fn=fake_run_ok,
        platform="darwin",
    )
    assert env["JAVA_HOME"] == str(mac_jdk)

    # No candidate available -> returns env copy unchanged
    def fake_run_empty(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=["/usr/libexec/java_home"], returncode=1, stdout="")

    with monkeypatch.context() as mp:
        mp.setattr(gradle_runner, "is_java_home", lambda _p: False)
        env = build_java_env(
            tmp_path,
            which_fn=lambda _n, path=None: None,
            run_fn=fake_run_empty,
            platform="linux",
        )
    assert "JAVA_HOME" not in env

    # gradle.properties takes precedence over PATH
    (tmp_path / "gradle.properties").write_text(f"org.gradle.java.home={jdk}\n", encoding="utf-8")
    env = build_java_env(
        tmp_path,
        which_fn=lambda _n, path=None: "/opt/java/bin/java",
        platform="linux",
    )
    assert env["JAVA_HOME"] == str(jdk)


def test_read_gradle_java_home_returns_none_when_absent(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty-home")
    assert read_gradle_java_home(tmp_path) is None


def test_find_gradle_cmd_and_normalize_path(tmp_path: Path):
    nested = tmp_path / "sub"
    nested.mkdir()
    assert find_gradle_cmd(nested) == (["gradle"], nested.resolve())
    assert normalize_path(f"file://{tmp_path}/a/B.kt", tmp_path) == "a/B.kt"


def test_trim_stacktrace_and_parse_junit_xml(tmp_path: Path):
    assert trim_stacktrace("", []) == []
    xml_dir = tmp_path / "app" / "build" / "test-results" / "unit"
    xml_dir.mkdir(parents=True)
    (xml_dir / "TEST-Bad.xml").write_text("<broken", encoding="utf-8")
    (xml_dir / "TEST-Ok.xml").write_text(
        '<testsuite><testcase name="ok" classname="c.d.Ok"/></testsuite>',
        encoding="utf-8",
    )
    (xml_dir / "TEST-Fail.xml").write_text(
        '<testsuite><testcase name="bad" classname="com.app.Fail">'
        "<error>Boom\n\tat com.app.Fail.bad(Fail.kt:3)</error></testcase></testsuite>",
        encoding="utf-8",
    )
    failures = parse_fresh_junit_xml(tmp_path, time.time() - 5, ["com.app"])
    assert len(failures) == 1
    assert failures[0]["test"] == "Fail.bad"
    assert failures[0]["message"] == "Boom"


def test_parse_gradle_output_covers_all_constructs(tmp_path: Path):
    raw_lines = [
        "> Task :app:check UP-TO-DATE",
        "> Task :app:compileKotlin",
        "> Task :app:test FAILED",
        "* What went wrong:",
        "Execution failed for task ':app:test'.",
        "> Run with --stacktrace",
        "See the report at: file:///tmp/r.html",
        "* Try:",
        "ignored after try",
        "2 actionable tasks: 1 executed, 1 up-to-date",
        "4 tests completed, 1 failed",
        "e: None of the following candidates is applicable:",
        "fun a(x: Int)",
        "fun a(x: String)",
        "e: [Dagger/MissingBinding] Foo missing",
        "  Foo is injected at Bar",
        "plain line ends dagger",
        "w: unused var",
        "app/A.kt:1:2: Type mismatch [TYPE_MISMATCH]",
        "app/B.java:5: error: cannot find symbol",
    ]
    parsed = parse_gradle_output(raw_lines, tmp_path)
    assert parsed.cached_tasks == 1
    assert parsed.executed_tasks == 1
    assert parsed.failed_tasks == [":app:test"]
    assert parsed.actionable_summary == "2 actionable tasks: 1 executed, 1 up-to-date"
    assert parsed.test_summary == "4 tests completed, 1 failed"
    assert parsed.what_went_wrong == ["Execution failed for task ':app:test'."]
    assert parsed.warnings == ["unused var"]
    assert "  fun a(x: Int)" in parsed.errors
    assert "  fun a(x: String)" in parsed.errors
    assert "  Foo is injected at Bar" in parsed.errors
    assert "app/A.kt:1:2: Type mismatch [TYPE_MISMATCH]" in parsed.errors
    assert "app/B.java:5: error: cannot find symbol" in parsed.errors
    assert "plain line ends dagger" not in parsed.errors


def test_deduplicate_and_format_outputs(tmp_path: Path):
    assert deduplicate_errors(["a", "b", "a"]) == {"a": 2, "b": 1}
    assert deduplicate_warnings(["w1", "w2", "w1"]) == ["w1", "w2"]

    log_path = tmp_path / "run.log"
    ok_parsed = ParsedGradleOutput(
        executed_tasks=2,
        cached_tasks=3,
        test_summary="2 tests completed, 0 failed",
        warnings=[f"w{i}" for i in range(12)],
    )
    lines, keep = format_success_output(ok_parsed, 1.25, show_warnings=True, log_path=log_path)
    assert keep is True
    assert "tasks: 2 executed, 3 up-to-date/cached" in lines[0]
    assert "warnings: 12" in lines[0]
    assert any("[+2 more in " in ln for ln in lines)

    ok_no_warn, keep_no_warn = format_success_output(
        ParsedGradleOutput(actionable_summary="1 actionable task: 1 executed"),
        0.5,
        show_warnings=True,
        log_path=log_path,
    )
    assert keep_no_warn is False
    assert "1 actionable task: 1 executed" in ok_no_warn[0]

    many_errors = [f"err-{i}" for i in range(27)] + ["err-0"]
    fail_parsed = ParsedGradleOutput(
        failed_tasks=[":app:test"],
        test_summary="10 tests completed, 1 failed",
        errors=many_errors,
    )
    ctx = GradleRunContext(
        project_root=tmp_path,
        rc=1,
        elapsed=2.0,
        raw_lines=many_errors,
        log_path=log_path,
    )
    xml_failures = [
        {"test": "Sample.fail", "message": "boom", "trace": ["head", "  at a.b(C.kt:1)"]}
    ]
    out = format_failure_output(fail_parsed, ctx, xml_failures, max_lines=120)
    assert any("(+1 duplicate)" in ln for ln in out)
    assert any("[+2 more unique errors in raw log]" in ln for ln in out)
    assert any("✗ Sample.fail: boom" in ln for ln in out)
    assert any("at a.b(C.kt:1)" in ln for ln in out)

    assert truncate_output_lines(["a", "b", "c"], 1, 10, log_path) == [
        f"[Raw log (10 lines): {log_path}]"
    ]
    assert truncate_output_lines(["a", "b", "c"], 2, 10, log_path) == [
        "  [... truncated to 2 lines]",
        f"[Raw log (10 lines): {log_path}]",
    ]
    assert truncate_output_lines(["a", "b"], 5, 10, log_path) == ["a", "b"]


def test_wait_for_process_timeout_and_stream_without_stdout(tmp_path: Path):
    events: list[str] = []

    class TimeoutProc:
        stdout = None

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd="gradle", timeout=timeout)
            events.append("wait")
            return -9

        def kill(self) -> None:
            events.append("kill")

    assert wait_for_process(TimeoutProc()) == -9  # type: ignore[arg-type]
    assert events == ["kill", "wait"]

    log_path = tmp_path / "stream.log"

    class SilentProc:
        stdout = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    lines, rc = run_gradle_stream(
        ["gradle"],
        cwd=tmp_path,
        env={},
        log_path=log_path,
        popen_fn=lambda *_a, **_kw: SilentProc(),  # type: ignore[arg-type, return-value]
    )
    assert lines == []
    assert rc == 0
    assert log_path.exists()
