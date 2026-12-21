from __future__ import annotations

import time
from pathlib import Path

from ai_kit.commands.gradle import main, normalize_path, parse_fresh_junit_xml, trim_stacktrace
from ai_kit.core.android import infer_app_packages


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
