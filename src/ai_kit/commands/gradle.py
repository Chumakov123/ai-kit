from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ai_kit.core.android import infer_app_packages
from ai_kit.core.config import load_config

LOG_DIR = Path(tempfile.gettempdir()) / "ai-logs"
ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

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


def _is_java_home(path: Path) -> bool:
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = path / "bin" / exe_name
    return java_bin.is_file() and os.access(java_bin, os.X_OK)


def _read_gradle_java_home(project_root: Path) -> Path | None:
    for props in (project_root / "gradle.properties", Path.home() / ".gradle" / "gradle.properties"):
        if not props.is_file():
            continue
        try:
            for raw_line in props.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if line.startswith("org.gradle.java.home="):
                    val = line.split("=", 1)[1].strip().replace("\\:", ":").replace("\\\\", "\\")
                    p = Path(val).expanduser()
                    if _is_java_home(p):
                        return p
        except OSError:
            pass
    return None


def build_java_env(project_root: Path) -> dict[str, str]:
    env = os.environ.copy()

    existing = env.get("JAVA_HOME")
    if existing and _is_java_home(Path(existing)):
        return env

    from_props = _read_gradle_java_home(project_root)
    if from_props:
        env["JAVA_HOME"] = str(from_props)
        env["PATH"] = f"{from_props / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        return env

    java_in_path = shutil.which("java", path=env.get("PATH"))
    if java_in_path and not (sys.platform == "darwin" and Path(java_in_path) == Path("/usr/bin/java")):
        return env

    home = Path.home()
    candidates: list[Path] = []

    if Path("/usr/libexec/java_home").is_file():
        try:
            res = subprocess.run(
                ["/usr/libexec/java_home"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                candidates.append(Path(res.stdout.strip()))
        except (subprocess.SubprocessError, OSError):
            pass

    for root, pattern in [
        (home / ".jdks", "*"),
        (Path("/usr/lib/jvm"), "*"),
        (Path("/Library/Java/JavaVirtualMachines"), "*/Contents/Home"),
        (Path("/opt/homebrew/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (Path("/usr/local/opt"), "openjdk*/libexec/openjdk.jdk/Contents/Home"),
        (home / ".local/share/JetBrains/Toolbox/apps", "*/jbr"),
        (home / "Library/Application Support/JetBrains/Toolbox/apps", "*/Contents/jbr/Contents/Home"),
        (home / ".local/share/mise/installs/java", "*"),
        (home / ".asdf/installs/java", "*"),
    ]:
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

    for cand in candidates:
        if _is_java_home(cand):
            env["JAVA_HOME"] = str(cand)
            env["PATH"] = f"{cand / 'bin'}{os.pathsep}{env.get('PATH', '')}"
            return env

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


def cleanup_old_logs() -> None:
    if not LOG_DIR.exists():
        return
    cutoff = time.time() - 86400
    for f in LOG_DIR.glob("gradle-*.log"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def normalize_path(text: str, project_root: Path) -> str:
    root_str = str(project_root).rstrip("/") + "/"
    text = text.replace(f"file://{root_str}", "")
    text = text.replace("file:///", "/")
    return text.replace(root_str, "")


def trim_stacktrace(trace: str, pkg_prefixes: list[str]) -> list[str]:
    lines = [ln.rstrip() for ln in trace.strip().splitlines() if ln.strip()]
    if not lines:
        return []
    out = [lines[0]]
    omitted = 0
    kept_app = 0
    noise_markers = (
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
    for line in lines[1:]:
        is_frame = line.lstrip().startswith("at ")
        is_app = any(p in line for p in pkg_prefixes) if pkg_prefixes else False
        is_noise_frame = any(x in line for x in noise_markers)
        if not is_frame or is_app or (not is_noise_frame and kept_app == 0):
            if omitted > 0:
                out.append(f"    [... {omitted} framework frames omitted]")
                omitted = 0
            out.append("  " + line.strip())
            if is_app:
                kept_app += 1
            if len(out) >= 12:
                break
        else:
            omitted += 1
    if omitted > 0 and len(out) < 12:
        out.append(f"    [... {omitted} framework frames omitted]")
    return out


def parse_fresh_junit_xml(
    project_root: Path, start_time: float, pkg_prefixes: list[str]
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for xml_path in project_root.glob("**/build/test-results/**/TEST-*.xml"):
        try:
            if xml_path.stat().st_mtime < start_time - 2.0:
                continue
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for tc in root.findall("testcase"):
                fail_el = tc.find("failure")
                if fail_el is None:
                    fail_el = tc.find("error")
                if fail_el is None:
                    continue
                cls = tc.attrib.get("classname", "")
                name = tc.attrib.get("name", "")
                prefixes = list(pkg_prefixes)
                if "." in cls:
                    prefixes.append(".".join(cls.split(".")[:2]))
                msg = fail_el.attrib.get("message", "").strip()
                trace = (fail_el.text or "").strip()
                failures.append({
                    "test": f"{cls.split('.')[-1]}.{name}",
                    "message": msg or (trace.splitlines()[0].strip() if trace else "Failed"),
                    "trace": trim_stacktrace(trace, prefixes),
                })
        except (OSError, ET.ParseError):
            continue
    return failures


def _parse_cli_args(raw_args: list[str]) -> tuple[bool, bool, int, list[str]]:
    raw_mode = False
    show_warnings = False
    max_lines = 120
    gradle_args: list[str] = []

    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--raw":
            raw_mode = True
        elif a == "--warnings":
            show_warnings = True
        elif a == "--max-lines" or a.startswith("--max-lines="):
            if a.startswith("--max-lines="):
                val_str = a.split("=", 1)[1]
            else:
                if i + 1 >= len(raw_args):
                    raise ValueError("--max-lines требует целочисленный аргумент >= 1")
                i += 1
                val_str = raw_args[i]
            try:
                max_lines = int(val_str)
            except ValueError as exc:
                raise ValueError(f"Некорректное значение --max-lines: {val_str}") from exc
            if max_lines < 1:
                raise ValueError(f"--max-lines должно быть >= 1, получено: {max_lines}")
        else:
            gradle_args.append(a)
        i += 1
    return raw_mode, show_warnings, max_lines, gradle_args


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    try:
        raw_mode, show_warnings, max_lines, gradle_args = _parse_cli_args(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    gradle_cmd, project_root = find_gradle_cmd(Path.cwd())
    if gradle_cmd == ["gradle"] and not shutil.which("gradle"):
        print("❌ Ни ./gradlew, ни глобальный gradle не найдены в текущем проекте.", file=sys.stderr)
        return 1

    java_env = build_java_env(project_root)

    if raw_mode:
        return subprocess.run(gradle_cmd + gradle_args, check=False, cwd=project_root, env=java_env).returncode

    if not any(arg.startswith("--console") for arg in gradle_args):
        gradle_args.append("--console=plain")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_old_logs()
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = LOG_DIR / f"gradle-{ts}-{os.getpid()}.log"

    start_time = time.time()
    proc = subprocess.Popen(
        gradle_cmd + gradle_args,
        cwd=project_root,
        env=java_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    raw_lines: list[str] = []
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            if proc.stdout is not None:
                for line in proc.stdout:
                    lf.write(line)
                    raw_lines.append(ANSI_RE.sub("", line.rstrip("\r\n")))
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        try:
            rc = proc.wait(timeout=5)
        except TypeError:
            rc = proc.wait()
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
    elapsed = time.time() - start_time

    executed_tasks = 0
    cached_tasks = 0
    failed_tasks: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []
    what_went_wrong: list[str] = []
    actionable_summary = ""
    test_summary = ""

    in_what_went_wrong = False
    in_overload_candidates = 0
    in_dagger_block = 0

    for line in raw_lines:
        if any(p.match(line) for p in NOISE_PATTERNS):
            if "UP-TO-DATE" in line or "FROM-CACHE" in line or "NO-SOURCE" in line:
                cached_tasks += 1
            continue

        m_task = re.match(r"^> Task\s+(:\S+)(?:\s+(FAILED))?$", line)
        if m_task:
            if m_task.group(2) == "FAILED":
                failed_tasks.append(m_task.group(1))
            else:
                executed_tasks += 1
            continue

        if line.startswith("* What went wrong:"):
            in_what_went_wrong = True
            continue
        if in_what_went_wrong:
            if line.startswith(("* Try:", "* Exception is:", "BUILD ")):
                in_what_went_wrong = False
            elif not line.strip().startswith("> Run with") and "See the report at:" not in line:
                what_went_wrong.append(normalize_path(line.strip(), project_root))
            continue

        m_act = re.match(r"^(\d+\s+actionable tasks:.*)$", line)
        if m_act:
            actionable_summary = m_act.group(1)
            continue

        m_ts = re.match(r"^(\d+\s+tests completed,\s+\d+\s+failed.*)$", line)
        if m_ts:
            test_summary = m_ts.group(1)
            continue

        if line.startswith("e: "):
            in_overload_candidates = 0
            in_dagger_block = 0
            err = normalize_path(line[3:].strip(), project_root)
            errors.append(err)
            if "None of the following candidates is applicable" in err:
                in_overload_candidates = 2
            elif "[Dagger/" in err:
                in_dagger_block = 6
            continue

        if in_overload_candidates > 0:
            errors.append("  " + line.strip())
            in_overload_candidates -= 1
            continue

        if in_dagger_block > 0:
            if line.startswith("  ") or "is injected at" in line or "is requested at" in line:
                errors.append("  " + normalize_path(line.strip(), project_root))
                in_dagger_block -= 1
                continue
            in_dagger_block = 0

        if re.match(r"^.+?\.(?:java|kt):\d+: error:", line) or "[ksp]" in line or "[Dagger/" in line:
            errors.append(normalize_path(line.strip(), project_root))
            continue

        if line.startswith("w: "):
            warnings.append(normalize_path(line[3:].strip(), project_root))
            continue

        if re.match(r"^.+?\.(?:kt|java):\d+:\d+:\s+.+\[.+\]$", line):
            errors.append(normalize_path(line.strip(), project_root))

    dedup_errors: dict[str, int] = {}
    for err in errors:
        dedup_errors[err] = dedup_errors.get(err, 0) + 1

    dedup_warnings = list(dict.fromkeys(warnings))

    if rc == 0:
        parts = [f"✅ gradle ok ({elapsed:.1f}s)"]
        if actionable_summary:
            parts.append(actionable_summary)
        else:
            parts.append(f"tasks: {executed_tasks} executed, {cached_tasks} up-to-date/cached")
        if test_summary:
            parts.append(test_summary)
        if dedup_warnings:
            parts.append(f"warnings: {len(dedup_warnings)}")
        print(" | ".join(parts))
        if show_warnings and dedup_warnings:
            print("Warnings:")
            for w in dedup_warnings[:10]:
                print(f"  - {w}")
            if len(dedup_warnings) > 10:
                print(f"  [+{len(dedup_warnings) - 10} more in {log_path}]")
        else:
            log_path.unlink(missing_ok=True)
        return 0

    out_lines = [
        f"❌ gradle FAILED (exit {rc}, {elapsed:.1f}s)"
        + (f" | failed tasks: {', '.join(failed_tasks)}" if failed_tasks else "")
    ]
    if test_summary:
        out_lines.append(f"Tests: {test_summary}")

    if dedup_errors:
        out_lines.append(f"\nErrors ({len(dedup_errors)} unique / {len(errors)} total):")
        for err, cnt in list(dedup_errors.items())[:25]:
            suffix = f" (+{cnt - 1} duplicate)" if cnt > 1 else ""
            out_lines.append(f"  - {err}{suffix}")
        if len(dedup_errors) > 25:
            out_lines.append(f"  [+{len(dedup_errors) - 25} more unique errors in raw log]")

    cfg = load_config(project_root)
    pkg_prefixes = infer_app_packages(project_root, cfg.extra_packages)
    xml_failures = parse_fresh_junit_xml(project_root, start_time, pkg_prefixes)
    if xml_failures:
        out_lines.append(f"\nFailed tests ({len(xml_failures)}):")
        for fail in xml_failures[:12]:
            msg_str = str(fail["message"])
            out_lines.append(f"  ✗ {fail['test']}: {msg_str[:220]}")
            trace_lines = fail["trace"]
            if isinstance(trace_lines, list):
                for tr in trace_lines[1:7]:
                    out_lines.append(f"  {tr}")

    if what_went_wrong and not dedup_errors and not xml_failures:
        out_lines.append("\nRoot cause:")
        for w in what_went_wrong[:12]:
            out_lines.append(f"  {w}")

    if not dedup_errors and not xml_failures and not what_went_wrong:
        tail = [normalize_path(ln, project_root) for ln in raw_lines[-25:] if ln.strip()]
        out_lines.append("\nLast log lines:")
        out_lines.extend(f"  {ln}" for ln in tail)

    out_lines.append(f"\n[Raw log ({len(raw_lines)} lines): {log_path}]")

    if len(out_lines) > max_lines:
        if max_lines == 1:
            out_lines = [f"[Raw log ({len(raw_lines)} lines): {log_path}]"]
        elif max_lines == 2:
            out_lines = [
                f"  [... truncated to {max_lines} lines]",
                f"[Raw log ({len(raw_lines)} lines): {log_path}]",
            ]
        else:
            out_lines = out_lines[: max_lines - 2] + [
                f"  [... truncated to {max_lines} lines]",
                f"[Raw log ({len(raw_lines)} lines): {log_path}]",
            ]

    print("\n".join(out_lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())
