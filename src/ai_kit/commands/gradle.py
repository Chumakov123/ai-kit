from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

from ai_kit.core.android import infer_app_packages
from ai_kit.core.config import load_config
from ai_kit.core.gradle_runner import (
    GradleRunContext,
    discard_log,
    find_gradle_cmd,
    format_failure_output,
    format_success_output,
    normalize_path,
    parse_fresh_junit_xml,
    parse_gradle_output,
    prepare_log_path,
    run_gradle_stream,
    trim_stacktrace,
)
from ai_kit.core.gradle_runner import build_java_env as _build_java_env
from ai_kit.core.gradle_runner import cleanup_old_logs as _cleanup_old_logs
from ai_kit.core.gradle_runner import parse_cli_args as _parse_cli_args
from ai_kit.core.gradle_runner import read_gradle_java_home as _read_gradle_java_home

LOG_DIR: Path | None = None

__all__ = [
    "LOG_DIR",
    "_parse_cli_args",
    "_read_gradle_java_home",
    "build_java_env",
    "cleanup_old_logs",
    "find_gradle_cmd",
    "main",
    "normalize_path",
    "parse_fresh_junit_xml",
    "trim_stacktrace",
]


def build_java_env(project_root: Path) -> dict[str, str]:
    return _build_java_env(
        project_root,
        which_fn=shutil.which,
        run_fn=subprocess.run,
        platform=sys.platform,
    )


def cleanup_old_logs(log_dir: Path | None = None) -> None:
    _cleanup_old_logs(LOG_DIR if log_dir is None else log_dir)


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    try:
        opts = _parse_cli_args(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    gradle_cmd, project_root = find_gradle_cmd(Path.cwd())
    if gradle_cmd == ["gradle"] and not shutil.which("gradle"):
        print("❌ Ни ./gradlew, ни глобальный gradle не найдены в текущем проекте.", file=sys.stderr)
        return 1

    java_env = build_java_env(project_root)
    gradle_args = list(opts.gradle_args)

    if opts.raw_mode:
        return subprocess.run(
            gradle_cmd + gradle_args,
            check=False,
            cwd=project_root,
            env=java_env,
        ).returncode

    if not any(arg.startswith("--console") for arg in gradle_args):
        gradle_args.append("--console=plain")

    cleanup_old_logs()
    log_path, created_temp_dir = prepare_log_path(LOG_DIR)

    start_time = time.time()
    try:
        raw_lines, rc = run_gradle_stream(
            gradle_cmd + gradle_args,
            cwd=project_root,
            env=java_env,
            log_path=log_path,
            popen_fn=subprocess.Popen,
        )
    except BaseException:
        discard_log(log_path, remove_parent_dir=created_temp_dir)
        raise
    elapsed = time.time() - start_time
    parsed = parse_gradle_output(raw_lines, project_root)

    if rc == 0:
        lines, keep_log = format_success_output(
            parsed,
            elapsed,
            show_warnings=opts.show_warnings,
            log_path=log_path,
        )
        print("\n".join(lines))
        if not keep_log:
            discard_log(log_path, remove_parent_dir=created_temp_dir)
        return 0

    cfg = load_config(project_root)
    pkg_prefixes = infer_app_packages(project_root, cfg.extra_packages)
    xml_failures = parse_fresh_junit_xml(project_root, start_time, pkg_prefixes)
    run_ctx = GradleRunContext(
        project_root=project_root,
        rc=rc,
        elapsed=elapsed,
        raw_lines=raw_lines,
        log_path=log_path,
    )
    out_lines = format_failure_output(parsed, run_ctx, xml_failures, opts.max_lines)
    print("\n".join(out_lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())
