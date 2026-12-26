from __future__ import annotations

import contextlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
TASK_RE = re.compile(r"^> Task\s+(:\S+)(?:\s+(FAILED))?$")
ACTIONABLE_RE = re.compile(r"^(\d+\s+actionable tasks:.*)$")
TEST_SUMMARY_RE = re.compile(r"^(\d+\s+tests completed,\s+\d+\s+failed.*)$")
ERROR_LINE_RE = re.compile(r"^.+?\.(?:java|kt):\d+: error:")
DIAGNOSTIC_ERROR_RE = re.compile(r"^.+?\.(?:kt|java):\d+:\d+:\s+.+\[.+\]$")

NOISE_PATTERNS = (
    re.compile(r"^\s*$"),
    re.compile(r"^> Configuring project\b"),
    re.compile(r"^> Resolving dependencies\b"),
    re.compile(r"^> Transform\b"),
    re.compile(r"^Download(ing)?\s+https?://"),
    re.compile(r"^\s*<-+>\s*$"),
    re.compile(r"^> Task\s+:.*?\s+(UP-TO-DATE|NO-SOURCE|FROM-CACHE)$"),
    re.compile(r"^Starting a Gradle Daemon"),
    re.compile(r"^Daemon will be stopped"),
    re.compile(r"^Calculating task graph\b"),
    re.compile(r"^Reusing configuration cache"),
    re.compile(r"^Configuration cache entry\b"),
    re.compile(r"^Type-safe project accessors is an incubating feature"),
)

_CACHED_MARKERS = ("UP-TO-DATE", "FROM-CACHE", "NO-SOURCE")
_STOP_WHAT_WENT_WRONG = ("* Try:", "* Exception is:", "BUILD ")
_NOISE_FRAMES = (
    "org.junit.",
    "junit.framework.",
    "kotlinx.coroutines.test.",
    "java.lang.reflect.",
    "jdk.internal.",
    "io.mockk.",
    "org.mockito.",
    "com.sun.proxy.",
    "app.cash.turbine.",
)
_LOG_RETENTION_SECONDS = 86400
_MAX_TRACE_LINES = 12
_MAX_WARNINGS_SHOWN = 10
_MAX_ERRORS_SHOWN = 25
_MAX_TESTS_SHOWN = 12
_MAX_ROOT_CAUSE_LINES = 12
_TAIL_LINES = 25


class MaxLinesError(ValueError):
    """Raised when --max-lines CLI option is missing or invalid."""

    @classmethod
    def missing_value(cls) -> MaxLinesError:
        return cls("--max-lines требует целочисленный аргумент >= 1")

    @classmethod
    def invalid_value(cls, raw: str) -> MaxLinesError:
        return cls(f"Некорректное значение --max-lines: {raw}")

    @classmethod
    def must_be_positive(cls, value: int) -> MaxLinesError:
        return cls(f"--max-lines должно быть >= 1, получено: {value}")


class GradleCliOptions(NamedTuple):
    raw_mode: bool
    show_warnings: bool
    max_lines: int
    gradle_args: list[str]


@dataclass(slots=True)
class ParsedGradleOutput:
    executed_tasks: int = 0
    cached_tasks: int = 0
    failed_tasks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    what_went_wrong: list[str] = field(default_factory=list)
    actionable_summary: str = ""
    test_summary: str = ""


@dataclass(slots=True)
class GradleRunContext:
    project_root: Path
    rc: int
    elapsed: float
    raw_lines: list[str]
    log_path: Path


@dataclass(slots=True)
class _ParserState:
    in_what_went_wrong: bool = False
    in_overload_candidates: int = 0
    in_dagger_block: int = 0


def is_java_home(path: Path) -> bool:
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = path / "bin" / exe_name
    return java_bin.is_file() and os.access(java_bin, os.X_OK)


def _parse_java_home_from_props(props: Path) -> Path | None:
    try:
        content = props.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line.startswith("org.gradle.java.home="):
            val = line.split("=", 1)[1].strip().replace("\\:", ":").replace("\\\\", "\\")
            candidate = Path(val).expanduser()
            if is_java_home(candidate):
                return candidate
    return None


def read_gradle_java_home(project_root: Path) -> Path | None:
    for props in (
        project_root / "gradle.properties",
        Path.home() / ".gradle" / "gradle.properties",
    ):
        if not props.is_file():
            continue
        found = _parse_java_home_from_props(props)
        if found is not None:
            return found
    return None


def _query_macos_java_home(
    run_fn: Callable[..., subprocess.CompletedProcess[str]],
) -> list[Path]:
    if not Path("/usr/libexec/java_home").is_file():
        return []
    try:
        res = run_fn(
            ["/usr/libexec/java_home"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
    except (subprocess.SubprocessError, OSError):
        return []
    out = res.stdout.strip()
    return [Path(out)] if res.returncode == 0 and out else []


def _iter_java_home_candidates(
    run_fn: Callable[..., subprocess.CompletedProcess[str]],
) -> list[Path]:
    home = Path.home()
    candidates = _query_macos_java_home(run_fn)
    toolbox_mac = home / "Library/Application Support/JetBrains/Toolbox/apps"
    glob_roots = [
        (home / ".jdks", "*"),
        (Path("/usr/lib/jvm"), "*"),
        (Path("/Library/Java/JavaVirtualMachines"), "*/Contents/Home"),
        (Path("/opt/homebrew/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (Path("/usr/local/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (home / ".local/share/JetBrains/Toolbox/apps", "*/jbr"),
        (toolbox_mac, "*/Contents/jbr/Contents/Home"),
        (home / ".local/share/mise/installs/java", "*"),
        (home / ".asdf/installs/java", "*"),
    ]
    for root, pattern in glob_roots:
        if root.is_dir():
            candidates.extend(sorted(root.glob(pattern), reverse=True))

    candidates.extend([
        Path("/snap/android-studio/current/jbr"),
        Path("/opt/android-studio/jbr"),
        Path("/usr/local/android-studio/jbr"),
        home / "android-studio/jbr",
        Path("/Applications/Android Studio.app/Contents/jbr/Contents/Home"),
        home / "Applications/Android Studio.app/Contents/jbr/Contents/Home",
        home / ".sdkman/candidates/java/current",
    ])
    return candidates


def _prepend_java_to_env(env: dict[str, str], java_home: Path) -> dict[str, str]:
    env["JAVA_HOME"] = str(java_home)
    env["PATH"] = f"{java_home / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    return env


def _is_macos_java_stub(java_in_path: str | None, platform: str) -> bool:
    return (
        java_in_path is not None
        and platform == "darwin"
        and Path(java_in_path) == Path("/usr/bin/java")
    )


def build_java_env(
    project_root: Path,
    *,
    which_fn: Callable[..., str | None] = shutil.which,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    platform: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()

    existing = env.get("JAVA_HOME")
    if existing and is_java_home(Path(existing)):
        return env

    from_props = read_gradle_java_home(project_root)
    if from_props:
        return _prepend_java_to_env(env, from_props)

    active_platform = sys.platform if platform is None else platform
    java_in_path = which_fn("java", path=env.get("PATH"))
    if java_in_path and not _is_macos_java_stub(java_in_path, active_platform):
        return env

    for cand in _iter_java_home_candidates(run_fn):
        if is_java_home(cand):
            return _prepend_java_to_env(env, cand)
    return env


def find_gradle_cmd(start_dir: Path) -> tuple[list[str], Path]:
    cur = start_dir.resolve()
    wrapper_name = "gradlew.bat" if os.name == "nt" else "gradlew"
    while True:
        wrapper = cur / wrapper_name
        if wrapper.is_file():
            return [str(wrapper)], cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return ["gradle"], start_dir.resolve()


def prepare_log_path(log_dir: Path | None = None) -> tuple[Path, bool]:
    if log_dir is None:
        target_dir = Path(tempfile.mkdtemp(prefix="ai-logs-"))
        created_temp_dir = True
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        target_dir = log_dir
        created_temp_dir = False
    ts = time.strftime("%Y%m%d-%H%M%S")
    return target_dir / f"gradle-{ts}-{os.getpid()}.log", created_temp_dir


def discard_log(log_path: Path, *, remove_parent_dir: bool) -> None:
    log_path.unlink(missing_ok=True)
    if remove_parent_dir:
        with contextlib.suppress(OSError):
            log_path.parent.rmdir()


def _cleanup_single_temp_log_dir(
    temp_dir: Path, cutoff: float, current_uid: int | None
) -> None:
    try:
        st = temp_dir.lstat()
    except OSError:
        return
    if not stat.S_ISDIR(st.st_mode):
        return
    if current_uid is not None and st.st_uid != current_uid:
        return
    if st.st_mtime >= cutoff:
        return
    for log_file in temp_dir.glob("gradle-*.log"):
        with contextlib.suppress(OSError):
            if log_file.lstat().st_mtime < cutoff:
                log_file.unlink()
    with contextlib.suppress(OSError):
        temp_dir.rmdir()


def cleanup_old_logs(log_dir: Path | None = None) -> None:
    cutoff = time.time() - _LOG_RETENTION_SECONDS
    if log_dir is None:
        temp_root = Path(tempfile.gettempdir())
        current_uid = os.getuid() if hasattr(os, "getuid") else None
        for temp_dir in temp_root.glob("ai-logs-*"):
            _cleanup_single_temp_log_dir(temp_dir, cutoff, current_uid)
        return
    if not log_dir.exists():
        return
    for log_file in log_dir.glob("gradle-*.log"):
        with contextlib.suppress(OSError):
            if log_file.stat().st_mtime < cutoff:
                log_file.unlink()


def normalize_path(text: str, project_root: Path) -> str:
    root_str = str(project_root).rstrip("/") + "/"
    text = text.replace(f"file://{root_str}", "")
    text = text.replace("file:///", "/")
    return text.replace(root_str, "")


def _should_keep_frame(line: str, pkg_prefixes: list[str], kept_app: int) -> tuple[bool, bool]:
    is_frame = line.lstrip().startswith("at ")
    is_app = any(p in line for p in pkg_prefixes) if pkg_prefixes else False
    is_noise = any(marker in line for marker in _NOISE_FRAMES)
    keep = not is_frame or is_app or (not is_noise and kept_app == 0)
    return keep, is_app


def trim_stacktrace(trace: str, pkg_prefixes: list[str]) -> list[str]:
    lines = [ln.rstrip() for ln in trace.strip().splitlines() if ln.strip()]
    if not lines:
        return []
    out = [lines[0]]
    omitted = 0
    kept_app = 0
    for line in lines[1:]:
        keep, is_app = _should_keep_frame(line, pkg_prefixes, kept_app)
        if not keep:
            omitted += 1
            continue
        if omitted > 0:
            out.append(f"    [... {omitted} framework frames omitted]")
            omitted = 0
        out.append("  " + line.strip())
        if is_app:
            kept_app += 1
        if len(out) >= _MAX_TRACE_LINES:
            break
    if omitted > 0 and len(out) < _MAX_TRACE_LINES:
        out.append(f"    [... {omitted} framework frames omitted]")
    return out


def _load_fresh_junit_root(xml_path: Path, start_time: float) -> ET.Element | None:
    try:
        if xml_path.stat().st_mtime < start_time - 2.0:
            return None
        return ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return None


def _extract_testcase_failure(
    tc: ET.Element,
    pkg_prefixes: list[str],
) -> dict[str, object] | None:
    fail_el = tc.find("failure")
    if fail_el is None:
        fail_el = tc.find("error")
    if fail_el is None:
        return None

    cls = tc.attrib.get("classname", "")
    name = tc.attrib.get("name", "")
    prefixes = list(pkg_prefixes)
    if "." in cls:
        prefixes.append(".".join(cls.split(".")[:2]))
    msg = fail_el.attrib.get("message", "").strip()
    trace = (fail_el.text or "").strip()
    fallback_msg = trace.splitlines()[0].strip() if trace else "Failed"
    return {
        "test": f"{cls.split('.')[-1]}.{name}",
        "message": msg or fallback_msg,
        "trace": trim_stacktrace(trace, prefixes),
    }


def parse_fresh_junit_xml(
    project_root: Path,
    start_time: float,
    pkg_prefixes: list[str],
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for xml_path in project_root.glob("**/build/test-results/**/TEST-*.xml"):
        root = _load_fresh_junit_root(xml_path, start_time)
        if root is None:
            continue
        for tc in root.findall("testcase"):
            item = _extract_testcase_failure(tc, pkg_prefixes)
            if item is not None:
                failures.append(item)
    return failures


def _parse_max_lines(raw_args: list[str], index: int) -> tuple[int, int]:
    arg = raw_args[index]
    if arg.startswith("--max-lines="):
        val_str = arg.split("=", 1)[1]
    else:
        if index + 1 >= len(raw_args):
            raise MaxLinesError.missing_value()
        index += 1
        val_str = raw_args[index]
    try:
        value = int(val_str)
    except ValueError as exc:
        raise MaxLinesError.invalid_value(val_str) from exc
    if value < 1:
        raise MaxLinesError.must_be_positive(value)
    return value, index


def parse_cli_args(raw_args: list[str]) -> GradleCliOptions:
    raw_mode = False
    show_warnings = False
    max_lines = 120
    gradle_args: list[str] = []

    i = 0
    while i < len(raw_args):
        arg = raw_args[i]
        if arg == "--raw":
            raw_mode = True
        elif arg == "--warnings":
            show_warnings = True
        elif arg == "--max-lines" or arg.startswith("--max-lines="):
            max_lines, i = _parse_max_lines(raw_args, i)
        else:
            gradle_args.append(arg)
        i += 1
    return GradleCliOptions(raw_mode, show_warnings, max_lines, gradle_args)


def _consume_what_went_wrong(
    line: str,
    project_root: Path,
    out: ParsedGradleOutput,
    state: _ParserState,
) -> None:
    if line.startswith(_STOP_WHAT_WENT_WRONG):
        state.in_what_went_wrong = False
        return
    if not line.strip().startswith("> Run with") and "See the report at:" not in line:
        out.what_went_wrong.append(normalize_path(line.strip(), project_root))


def _consume_error_continuation(
    line: str,
    project_root: Path,
    out: ParsedGradleOutput,
    state: _ParserState,
) -> bool:
    if state.in_overload_candidates > 0:
        out.errors.append("  " + line.strip())
        state.in_overload_candidates -= 1
        return True
    if state.in_dagger_block > 0:
        if line.startswith("  ") or "is injected at" in line or "is requested at" in line:
            out.errors.append("  " + normalize_path(line.strip(), project_root))
            state.in_dagger_block -= 1
            return True
        state.in_dagger_block = 0
    return False


def _parse_task_line(line: str, out: ParsedGradleOutput) -> bool:
    match = TASK_RE.match(line)
    if not match:
        return False
    if match.group(2) == "FAILED":
        out.failed_tasks.append(match.group(1))
    else:
        out.executed_tasks += 1
    return True


def _parse_summary_line(line: str, out: ParsedGradleOutput) -> bool:
    match_act = ACTIONABLE_RE.match(line)
    if match_act:
        out.actionable_summary = match_act.group(1)
        return True
    match_ts = TEST_SUMMARY_RE.match(line)
    if match_ts:
        out.test_summary = match_ts.group(1)
        return True
    return False


def _parse_diagnostic_line(
    line: str,
    project_root: Path,
    out: ParsedGradleOutput,
    state: _ParserState,
) -> None:
    if line.startswith("e: "):
        state.in_overload_candidates = 0
        state.in_dagger_block = 0
        err = normalize_path(line[3:].strip(), project_root)
        out.errors.append(err)
        if "None of the following candidates is applicable" in err:
            state.in_overload_candidates = 2
        elif "[Dagger/" in err:
            state.in_dagger_block = 6
        return

    if _consume_error_continuation(line, project_root, out, state):
        return

    if ERROR_LINE_RE.match(line) or "[ksp]" in line or "[Dagger/" in line:
        out.errors.append(normalize_path(line.strip(), project_root))
        return

    if line.startswith("w: "):
        out.warnings.append(normalize_path(line[3:].strip(), project_root))
        return

    if DIAGNOSTIC_ERROR_RE.match(line):
        out.errors.append(normalize_path(line.strip(), project_root))


def _process_output_line(
    line: str,
    project_root: Path,
    out: ParsedGradleOutput,
    state: _ParserState,
) -> None:
    if any(p.match(line) for p in NOISE_PATTERNS):
        if any(marker in line for marker in _CACHED_MARKERS):
            out.cached_tasks += 1
        return
    if _parse_task_line(line, out):
        return
    if line.startswith("* What went wrong:"):
        state.in_what_went_wrong = True
        return
    if state.in_what_went_wrong:
        _consume_what_went_wrong(line, project_root, out, state)
        return
    if _parse_summary_line(line, out):
        return
    _parse_diagnostic_line(line, project_root, out, state)


def parse_gradle_output(raw_lines: list[str], project_root: Path) -> ParsedGradleOutput:
    out = ParsedGradleOutput()
    state = _ParserState()
    for line in raw_lines:
        _process_output_line(line, project_root, out, state)
    return out


def deduplicate_errors(errors: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for err in errors:
        counts[err] = counts.get(err, 0) + 1
    return counts


def deduplicate_warnings(warnings: list[str]) -> list[str]:
    return list(dict.fromkeys(warnings))


def format_success_output(
    parsed: ParsedGradleOutput,
    elapsed: float,
    *,
    show_warnings: bool,
    log_path: Path,
) -> tuple[list[str], bool]:
    parts = [f"✅ gradle ok ({elapsed:.1f}s)"]
    if parsed.actionable_summary:
        parts.append(parsed.actionable_summary)
    else:
        parts.append(
            f"tasks: {parsed.executed_tasks} executed, {parsed.cached_tasks} up-to-date/cached"
        )
    if parsed.test_summary:
        parts.append(parsed.test_summary)
    dedup_warnings = deduplicate_warnings(parsed.warnings)
    if dedup_warnings:
        parts.append(f"warnings: {len(dedup_warnings)}")

    lines = [" | ".join(parts)]
    keep_log = show_warnings and bool(dedup_warnings)
    if keep_log:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in dedup_warnings[:_MAX_WARNINGS_SHOWN])
        if len(dedup_warnings) > _MAX_WARNINGS_SHOWN:
            lines.append(f"  [+{len(dedup_warnings) - _MAX_WARNINGS_SHOWN} more in {log_path}]")
    return lines, keep_log


def _format_errors_section(dedup_errors: dict[str, int], total_count: int) -> list[str]:
    lines = [f"\nErrors ({len(dedup_errors)} unique / {total_count} total):"]
    for err, cnt in list(dedup_errors.items())[:_MAX_ERRORS_SHOWN]:
        suffix = f" (+{cnt - 1} duplicate)" if cnt > 1 else ""
        lines.append(f"  - {err}{suffix}")
    if len(dedup_errors) > _MAX_ERRORS_SHOWN:
        lines.append(f"  [+{len(dedup_errors) - _MAX_ERRORS_SHOWN} more unique errors in raw log]")
    return lines


def _format_failed_tests_section(xml_failures: list[dict[str, object]]) -> list[str]:
    lines = [f"\nFailed tests ({len(xml_failures)}):"]
    for fail in xml_failures[:_MAX_TESTS_SHOWN]:
        msg_str = str(fail["message"])
        lines.append(f"  ✗ {fail['test']}: {msg_str[:220]}")
        trace_lines = fail["trace"]
        if isinstance(trace_lines, list):
            lines.extend(f"  {tr}" for tr in trace_lines[1:7])
    return lines


def truncate_output_lines(
    out_lines: list[str],
    max_lines: int,
    raw_line_count: int,
    log_path: Path,
) -> list[str]:
    if len(out_lines) <= max_lines:
        return out_lines
    footer = f"[Raw log ({raw_line_count} lines): {log_path}]"
    if max_lines == 1:
        return [footer]
    marker = f"  [... truncated to {max_lines} lines]"
    if max_lines == 2:
        return [marker, footer]
    return [*out_lines[: max_lines - 2], marker, footer]


def format_failure_output(
    parsed: ParsedGradleOutput,
    run_ctx: GradleRunContext,
    xml_failures: list[dict[str, object]],
    max_lines: int,
) -> list[str]:
    failed_suffix = (
        f" | failed tasks: {', '.join(parsed.failed_tasks)}" if parsed.failed_tasks else ""
    )
    out_lines = [f"❌ gradle FAILED (exit {run_ctx.rc}, {run_ctx.elapsed:.1f}s){failed_suffix}"]
    if parsed.test_summary:
        out_lines.append(f"Tests: {parsed.test_summary}")

    dedup_errors = deduplicate_errors(parsed.errors)
    if dedup_errors:
        out_lines.extend(_format_errors_section(dedup_errors, len(parsed.errors)))
    if xml_failures:
        out_lines.extend(_format_failed_tests_section(xml_failures))

    has_details = bool(dedup_errors or xml_failures)
    if parsed.what_went_wrong and not has_details:
        out_lines.append("\nRoot cause:")
        out_lines.extend(f"  {w}" for w in parsed.what_went_wrong[:_MAX_ROOT_CAUSE_LINES])
    elif not has_details:
        tail = [
            normalize_path(ln, run_ctx.project_root)
            for ln in run_ctx.raw_lines[-_TAIL_LINES:]
            if ln.strip()
        ]
        out_lines.append("\nLast log lines:")
        out_lines.extend(f"  {ln}" for ln in tail)

    out_lines.append(f"\n[Raw log ({len(run_ctx.raw_lines)} lines): {run_ctx.log_path}]")
    return truncate_output_lines(out_lines, max_lines, len(run_ctx.raw_lines), run_ctx.log_path)


def wait_for_process(proc: subprocess.Popen[str]) -> int:
    if proc.stdout is not None:
        proc.stdout.close()
    try:
        return proc.wait(timeout=5)
    except TypeError:
        return proc.wait()
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def run_gradle_stream(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    popen_fn: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
) -> tuple[list[str], int]:
    proc = popen_fn(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    raw_lines: list[str] = []
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            if proc.stdout is not None:
                for line in proc.stdout:
                    log_file.write(line)
                    raw_lines.append(ANSI_RE.sub("", line.rstrip("\r\n")))
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        raise
    finally:
        rc = wait_for_process(proc)
    return raw_lines, rc
