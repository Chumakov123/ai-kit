from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ai_kit.commands import gradle as gradle_mod
from ai_kit.commands.gradle import (
    _parse_cli_args,
    _read_gradle_java_home,
    build_java_env,
    cleanup_old_logs,
    find_gradle_cmd,
    main,
    normalize_path,
    parse_fresh_junit_xml,
    trim_stacktrace,
)
from ai_kit.core.android import infer_app_packages


def _make_fake_jdk(jdk_dir: Path) -> Path:
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = jdk_dir / "bin" / exe_name
    java_bin.parent.mkdir(parents=True, exist_ok=True)
    java_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    java_bin.chmod(0o755)
    return jdk_dir


def _write_fake_gradlew(project_root: Path, script_body: str) -> Path:
    impl = project_root / "_fake_gradle_impl.py"
    impl.write_text(script_body, encoding="utf-8")
    wrapper = project_root / ("gradlew.bat" if os.name == "nt" else "gradlew")
    if os.name == "nt":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{impl}" %*\r\n', encoding="utf-8")
    else:
        wrapper.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl))} "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    return wrapper


def test_normalize_path_strips_root_and_file_scheme(tmp_path: Path):
    sample = f"e: file://{tmp_path}/app/src/Main.kt:12:5 Unresolved reference"
    assert normalize_path(sample, tmp_path) == "e: app/src/Main.kt:12:5 Unresolved reference"


def test_infer_app_packages_reads_namespace_and_extra(tmp_path: Path):
    app_gradle = tmp_path / "app" / "build.gradle.kts"
    app_gradle.parent.mkdir(parents=True)
    app_gradle.write_text('android { namespace = "com.example.shop.ui" }\n', encoding="utf-8")

    pkgs = infer_app_packages(tmp_path, extra_packages=["org.shared"])
    assert pkgs == ["org.shared", "com.example"]


def test_trim_stacktrace_keeps_app_frames_and_collapses_noise():
    trace = (
        "java.lang.AssertionError: expected 1 but was 2\n"
        + "\tat org.junit.Assert.fail(Assert.java:89)\n"
        + "\tat io.mockk.impl.InternalPlatform.foo(Internal.kt:10)\n"
        + "\tat com.example.MyViewModelTest.load(MyViewModelTest.kt:42)"
    )
    trimmed = trim_stacktrace(trace, ["com.example"])
    assert trimmed[0].startswith("java.lang.AssertionError")
    assert any("framework frames omitted" in line for line in trimmed)
    assert any("MyViewModelTest.kt:42" in line for line in trimmed)


def test_parse_fresh_junit_xml_finds_failures(tmp_path: Path):
    xml_dir = tmp_path / "app" / "build" / "test-results" / "testDebugUnitTest"
    xml_dir.mkdir(parents=True)
    xml_file = xml_dir / "TEST-SampleTest.xml"
    xml_file.write_text(
        """<testsuite name="com.example.SampleTest" tests="1" failures="1">
  <testcase name="brokenTest" classname="com.example.SampleTest">
    <failure message="boom">java.lang.AssertionError: boom
\tat com.example.SampleTest.brokenTest(SampleTest.kt:15)
    </failure>
  </testcase>
</testsuite>""",
        encoding="utf-8",
    )

    failures = parse_fresh_junit_xml(tmp_path, time.time() - 5, ["com.example"])
    assert len(failures) == 1
    assert failures[0]["test"] == "SampleTest.brokenTest"
    assert failures[0]["message"] == "boom"


def test_gradle_missing_wrapper_returns_1_without_crash(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("shutil.which", lambda _name, path=None: None)
    assert main([]) == 1
    assert "не найдены" in capsys.readouterr().err


def test_parse_cli_args_defaults_flags_and_passthrough():
    assert _parse_cli_args([]) == (False, False, 120, [])
    assert _parse_cli_args(["--raw", "--warnings", "--max-lines", "40", "test", "--info"]) == (
        True,
        True,
        40,
        ["test", "--info"],
    )
    assert _parse_cli_args(["--max-lines=15", "assembleDebug"]) == (False, False, 15, ["assembleDebug"])


@pytest.mark.parametrize(
    "args",
    [
        ["--max-lines"],
        ["--max-lines", "abc"],
        ["--max-lines=0"],
        ["--max-lines=-5"],
    ],
)
def test_parse_cli_args_invalid_max_lines_raises(args: list[str]):
    with pytest.raises(ValueError):
        _parse_cli_args(args)


def test_normalize_path_outside_root_and_prefix_collision(tmp_path: Path):
    other = "file:///other/project/Foo.kt:3:1 error"
    assert normalize_path(other, tmp_path) == "/other/project/Foo.kt:3:1 error"

    sibling = f"{tmp_path}-other/src/Bar.kt:1:1"
    assert normalize_path(sibling, tmp_path) == sibling
    assert normalize_path("", tmp_path) == ""


def test_read_gradle_java_home_fallback_and_oserror(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_jdk = _make_fake_jdk(tmp_path / "jdk21")
    project_props = tmp_path / "gradle.properties"
    project_props.write_text("org.gradle.java.home=/nonexistent/jdk\r\n", encoding="utf-8")

    user_props = fake_home / ".gradle" / "gradle.properties"
    user_props.parent.mkdir(parents=True)
    user_props.write_text(f"org.gradle.java.home={fake_jdk}\r\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    assert _read_gradle_java_home(tmp_path) == fake_jdk

    orig_read_text = Path.read_text

    def failing_read_text(self: Path, *args, **kwargs):
        if self == project_props:
            raise OSError("permission denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    assert _read_gradle_java_home(tmp_path) == fake_jdk


@pytest.mark.skipif(os.name == "nt", reason="colons are invalid in Windows paths")
def test_read_gradle_java_home_unescapes_colon(tmp_path: Path):
    fake_jdk = _make_fake_jdk(tmp_path / "dir:with:colon" / "jdk")
    escaped = str(fake_jdk).replace("\\", "\\\\").replace(":", "\\:")
    (tmp_path / "gradle.properties").write_text(f"org.gradle.java.home={escaped}\n", encoding="utf-8")
    assert _read_gradle_java_home(tmp_path) == fake_jdk


def test_build_java_env_prefers_valid_java_home_then_props(tmp_path: Path, monkeypatch):
    existing_jdk = _make_fake_jdk(tmp_path / "env_jdk")
    props_jdk = _make_fake_jdk(tmp_path / "props_jdk")
    (tmp_path / "gradle.properties").write_text(f"org.gradle.java.home={props_jdk}\r\n", encoding="utf-8")

    monkeypatch.setenv("JAVA_HOME", str(existing_jdk))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    env = build_java_env(tmp_path)
    assert env["JAVA_HOME"] == str(existing_jdk)
    assert env["PATH"] == str(tmp_path / "empty-bin")

    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "broken_jdk"))
    env = build_java_env(tmp_path)
    assert env["JAVA_HOME"] == str(props_jdk)
    assert env["PATH"].startswith(f"{props_jdk / 'bin'}{os.pathsep}")


def test_build_java_env_skips_macos_stub_and_survives_java_home_timeout(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    candidate_jdk = _make_fake_jdk(fake_home / ".jdks" / "jdk-21")

    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setattr(gradle_mod.sys, "platform", "darwin")
    monkeypatch.setattr(gradle_mod.shutil, "which", lambda _name, path=None: "/usr/bin/java")

    orig_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if self == Path("/usr/libexec/java_home"):
            return True
        return orig_is_file(self)

    def fake_run(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=3)

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    monkeypatch.setattr(gradle_mod.subprocess, "run", fake_run)

    env = build_java_env(tmp_path)
    assert env["JAVA_HOME"] == str(candidate_jdk)
    assert env["PATH"].startswith(f"{candidate_jdk / 'bin'}{os.pathsep}")


def test_find_gradle_cmd_walks_parents_and_falls_back(tmp_path: Path):
    nested = tmp_path / "app" / "src" / "main"
    nested.mkdir(parents=True)
    cmd, root = find_gradle_cmd(nested)
    assert cmd == ["gradle"]
    assert root == nested.resolve()

    wrapper = tmp_path / ("gradlew.bat" if os.name == "nt" else "gradlew")
    wrapper.write_text("", encoding="utf-8")
    cmd, root = find_gradle_cmd(nested)
    assert cmd == [str(wrapper)]
    assert root == tmp_path.resolve()


def test_cleanup_old_logs_deletes_only_expired_gradle_logs(tmp_path: Path, monkeypatch):
    log_dir = tmp_path / "ai-logs"
    monkeypatch.setattr(gradle_mod, "LOG_DIR", log_dir)
    cleanup_old_logs()  # no-op when directory does not exist

    log_dir.mkdir()
    old_log = log_dir / "gradle-old.log"
    fresh_log = log_dir / "gradle-fresh.log"
    other_file = log_dir / "notes.log"
    for p in (old_log, fresh_log, other_file):
        p.write_text("x", encoding="utf-8")

    old_mtime = time.time() - 90000
    os.utime(old_log, (old_mtime, old_mtime))
    os.utime(other_file, (old_mtime, old_mtime))

    cleanup_old_logs()
    assert not old_log.exists()
    assert fresh_log.exists()
    assert other_file.exists()


def test_trim_stacktrace_edge_cases():
    assert trim_stacktrace("", ["com.example"]) == []
    assert trim_stacktrace("   \n\t  ", ["com.example"]) == []

    trace = (
        "java.lang.RuntimeException: fail\n"
        "\tat com.thirdparty.Helper.run(Helper.java:1)\n"
        "\tat com.example.App.main(App.kt:2)\n"
        "\tat org.junit.Assert.fail(Assert.java:3)\n"
        "\tat io.mockk.Mock.call(Mock.kt:4)"
    )
    trimmed = trim_stacktrace(trace, ["com.example"])
    assert trimmed[1].strip().startswith("at com.thirdparty.Helper.run")
    assert trimmed[2].strip().startswith("at com.example.App.main")
    assert trimmed[-1].strip() == "[... 2 framework frames omitted]"

    long_trace = "\n".join(["Boom"] + [f"\tat com.example.F{i}.m(F.kt:{i})" for i in range(20)])
    assert len(trim_stacktrace(long_trace, ["com.example"])) == 12


def test_parse_fresh_junit_xml_filters_stale_corrupt_and_handles_error_tag(tmp_path: Path):
    xml_dir = tmp_path / "app" / "build" / "test-results" / "testDebugUnitTest"
    xml_dir.mkdir(parents=True)

    stale = xml_dir / "TEST-Stale.xml"
    stale.write_text(
        '<testsuite><testcase name="t" classname="a.b.Stale"><failure message="old"/></testcase></testsuite>',
        encoding="utf-8",
    )
    old_mtime = time.time() - 60
    os.utime(stale, (old_mtime, old_mtime))

    (xml_dir / "TEST-Corrupt.xml").write_text("<testsuite><unclosed", encoding="utf-8")
    (xml_dir / "TEST-Pass.xml").write_text(
        '<testsuite><testcase name="ok" classname="a.b.Pass"/></testsuite>',
        encoding="utf-8",
    )
    (xml_dir / "TEST-Errors.xml").write_text(
        """<testsuite>
  <testcase name="withText" classname="com.acme.Errors">
    <error>RuntimeException: oops
\tat org.junit.Assert.fail(Assert.java:1)
\tat com.acme.Errors.withText(Errors.kt:10)</error>
  </testcase>
  <testcase name="emptyErr" classname="com.acme.Errors">
    <error></error>
  </testcase>
</testsuite>""",
        encoding="utf-8",
    )

    failures = parse_fresh_junit_xml(tmp_path, time.time(), [])
    by_test = {f["test"]: f for f in failures}
    assert set(by_test) == {"Errors.withText", "Errors.emptyErr"}
    assert by_test["Errors.withText"]["message"] == "RuntimeException: oops"
    assert any("Errors.kt:10" in ln for ln in by_test["Errors.withText"]["trace"])
    assert by_test["Errors.emptyErr"]["message"] == "Failed"


def test_parse_fresh_junit_xml_leading_newline_without_message(tmp_path: Path):
    xml_dir = tmp_path / "app" / "build" / "test-results" / "testDebugUnitTest"
    xml_dir.mkdir(parents=True)
    (xml_dir / "TEST-Newline.xml").write_text(
        """<testsuite>
  <testcase name="boom" classname="com.example.Newline">
    <failure>
java.lang.AssertionError: boom
\tat com.example.Newline.boom(Newline.kt:9)
    </failure>
  </testcase>
</testsuite>""",
        encoding="utf-8",
    )

    failures = parse_fresh_junit_xml(tmp_path, time.time() - 5, ["com.example"])
    assert failures[0]["message"] == "java.lang.AssertionError: boom"


def test_main_invalid_max_lines_returns_2(capsys):
    assert main(["--max-lines", "0"]) == 2
    assert ">= 1" in capsys.readouterr().err


def test_main_raw_mode_runs_from_project_root_without_console_plain(tmp_path: Path, monkeypatch, capfd):
    _write_fake_gradlew(
        tmp_path,
        "import os, sys\nprint(os.getcwd())\nprint(' '.join(sys.argv[1:]))\nsys.exit(7)\n",
    )
    sub = tmp_path / "app" / "src"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", tmp_path / "ai-logs")

    assert main(["--raw", "tasks", "--all"]) == 7
    out = capfd.readouterr().out
    assert str(tmp_path.resolve()) in out
    assert "tasks --all" in out
    assert "--console=plain" not in out


def test_main_success_handles_crlf_ansi_invalid_utf8_and_deletes_log(tmp_path: Path, monkeypatch, capsys):
    _write_fake_gradlew(
        tmp_path,
        "import sys\n"
        "assert '--console=plain' in sys.argv[1:]\n"
        "sys.stdout.buffer.write(\n"
        "    b'\\x1b[32m> Task :app:compileDebugKotlin\\x1b[0m\\r\\n'\n"
        "    b'> Task :app:check UP-TO-DATE\\r\\n'\n"
        "    b'> Task :app:bundle FROM-CACHE\\r\\n'\n"
        "    b'> Task :app:noop NO-SOURCE\\r\\n'\n"
        "    b'Starting a Gradle Daemon\\r\\n'\n"
        "    b'w: app/src/Main.kt:1:1 Warn \\xff\\xfe\\r\\n'\n"
        "    b'w: app/src/Main.kt:1:1 Warn \\xff\\xfe\\r\\n'\n"
        "    b'3 actionable tasks: 1 executed, 2 up-to-date\\r\\n'\n"
        "    b'5 tests completed, 0 failed\\r\\n'\n"
        ")\n",
    )
    log_dir = tmp_path / "ai-logs"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", log_dir)

    assert main(["test"]) == 0
    out = capsys.readouterr().out
    assert "✅ gradle ok" in out
    assert "3 actionable tasks: 1 executed, 2 up-to-date" in out
    assert "5 tests completed, 0 failed" in out
    assert "warnings: 1" in out
    assert list(log_dir.glob("gradle-*.log")) == []


def test_main_success_with_warnings_caps_output_and_keeps_log(tmp_path: Path, monkeypatch, capsys):
    _write_fake_gradlew(
        tmp_path,
        "import sys\n"
        "assert '--console=plain' not in sys.argv[1:]\n"
        "for i in range(12):\n"
        "    print(f'w: app/W{i}.kt:1:1 unused')\n",
    )
    log_dir = tmp_path / "ai-logs"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", log_dir)

    assert main(["--warnings", "--console=rich"]) == 0
    out = capsys.readouterr().out
    assert "Warnings:" in out
    assert "app/W9.kt" in out
    assert "app/W10.kt" not in out
    assert "[+2 more in " in out
    assert len(list(log_dir.glob("gradle-*.log"))) == 1


def test_main_failure_extracts_errors_tasks_and_junit_xml(tmp_path: Path, monkeypatch, capsys):
    root_uri = f"file://{tmp_path}"
    _write_fake_gradlew(
        tmp_path,
        "import pathlib, sys\n"
        f"root = pathlib.Path({str(tmp_path)!r})\n"
        "xml_dir = root / 'app' / 'build' / 'test-results' / 'testDebugUnitTest'\n"
        "xml_dir.mkdir(parents=True, exist_ok=True)\n"
        "(xml_dir / 'TEST-Sample.xml').write_text(\n"
        "    '<testsuite><testcase name=\"boom\" classname=\"com.example.Sample\">'\n"
        "    '<failure message=\"expected 1\">java.lang.AssertionError: expected 1\\n'\n"
        "    '\\tat com.example.Sample.boom(Sample.kt:12)</failure></testcase></testsuite>',\n"
        "    encoding='utf-8',\n"
        ")\n"
        "lines = [\n"
        "    '> Task :app:testDebugUnitTest FAILED',\n"
        f"    'e: {root_uri}/app/src/A.kt:5:1 Unresolved reference: foo',\n"
        f"    'e: {root_uri}/app/src/A.kt:5:1 Unresolved reference: foo',\n"
        "    'e: None of the following candidates is applicable:',\n"
        "    'public fun f(a: Int): Unit',\n"
        "    'public fun f(a: String): Unit',\n"
        "    'app/src/B.java:10: error: cannot find symbol',\n"
        "    '[ksp] missing annotation',\n"
        "    'app/src/C.kt:4:2: Type mismatch [TYPE_MISMATCH]',\n"
        "    'e: [Dagger/MissingBinding] Foo cannot be provided',\n"
        "    '  Foo is injected at com.example.Bar',\n"
        "]\n"
        "print('\\n'.join(lines))\n"
        "sys.exit(1)\n",
    )
    log_dir = tmp_path / "ai-logs"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", log_dir)

    assert main(["testDebugUnitTest"]) == 1
    out = capsys.readouterr().out
    assert "failed tasks: :app:testDebugUnitTest" in out
    assert "app/src/A.kt:5:1 Unresolved reference: foo (+1 duplicate)" in out
    assert f"file://{tmp_path}" not in out
    assert "public fun f(a: Int): Unit" in out
    assert "public fun f(a: String): Unit" in out
    assert "app/src/B.java:10: error: cannot find symbol" in out
    assert "[ksp] missing annotation" in out
    assert "Type mismatch [TYPE_MISMATCH]" in out
    assert "Foo is injected at com.example.Bar" in out
    assert "Failed tests (1):" in out
    assert "✗ Sample.boom: expected 1" in out
    assert len(list(log_dir.glob("gradle-*.log"))) == 1


def test_main_resets_dagger_block_on_new_error(tmp_path: Path, monkeypatch, capsys):
    _write_fake_gradlew(
        tmp_path,
        "import sys\n"
        "print('e: [Dagger/MissingBinding] Foo cannot be provided')\n"
        "print('  Foo is injected at com.example.Bar')\n"
        "print('e: app/src/Main.kt:12:5 Unresolved reference: bar')\n"
        "print('  unrelated indented diagnostic line')\n"
        "sys.exit(1)\n",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", tmp_path / "ai-logs")

    assert main(["compileDebugKotlin"]) == 1
    assert "unrelated indented diagnostic line" not in capsys.readouterr().out


def test_main_failure_what_went_wrong_and_fallback_tail(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", tmp_path / "ai-logs")

    _write_fake_gradlew(
        tmp_path,
        "import sys\n"
        "print('* What went wrong:')\n"
        "print(\"Execution failed for task ':app:bad'.\")\n"
        "print('> Run with --stacktrace')\n"
        "print('See the report at: file:///tmp/report.html')\n"
        "print('* Try:')\n"
        "print('should be ignored')\n"
        "sys.exit(1)\n",
    )
    assert main(["bad"]) == 1
    out = capsys.readouterr().out
    assert "Root cause:" in out
    assert "Execution failed for task ':app:bad'." in out
    assert "Run with --stacktrace" not in out
    assert "See the report at:" not in out
    assert "should be ignored" not in out

    _write_fake_gradlew(
        tmp_path,
        "import sys\nprint('unexpected fatal line')\nsys.exit(3)\n",
    )
    assert main(["bad"]) == 3
    out = capsys.readouterr().out
    assert "Last log lines:" in out
    assert "unexpected fatal line" in out


def test_main_failure_truncates_with_max_lines(tmp_path: Path, monkeypatch, capsys):
    _write_fake_gradlew(
        tmp_path,
        "import sys\n"
        "for i in range(10):\n"
        "    print(f'e: err-{i}')\n"
        "sys.exit(1)\n",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", tmp_path / "ai-logs")

    assert main(["--max-lines", "1"]) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[Raw log (")

    assert main(["--max-lines", "2"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "[... truncated to 2 lines]" in lines[0]
    assert lines[1].startswith("[Raw log (")

    assert main(["--max-lines", "4"]) == 1
    out = capsys.readouterr().out
    assert "[... truncated to 4 lines]" in out
    assert "[Raw log (" in out
    assert "err-9" not in out


def test_main_terminates_process_on_interrupt(tmp_path: Path, monkeypatch):
    _write_fake_gradlew(tmp_path, "import sys\nsys.exit(0)\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gradle_mod, "LOG_DIR", tmp_path / "ai-logs")

    events: list[str] = []

    class FakeStdout:
        def __iter__(self):
            raise KeyboardInterrupt()

        def close(self) -> None:
            events.append("close")

    class FakeProc:
        def __init__(self, *_args, **_kwargs) -> None:
            self.stdout = FakeStdout()

        def poll(self):
            return None

        def terminate(self) -> None:
            events.append("terminate")

        def wait(self) -> int:
            events.append("wait")
            return -15

    monkeypatch.setattr(gradle_mod.subprocess, "Popen", FakeProc)
    with pytest.raises(KeyboardInterrupt):
        main([])

    assert events == ["terminate", "close", "wait"]
