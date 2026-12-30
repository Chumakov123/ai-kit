from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output
from ai_kit.core.clipboard import read_clipboard
from ai_kit.core.config import AiKitConfig, load_config
from ai_kit.core.contracts import (
    FILE_OPS_INSTRUCTIONS,
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    is_outgoing_prompt,
)
from ai_kit.core.git_repo import find_repo_root, format_sha_block, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack
from ai_kit.core.trace_parser import ParsedCrash, parse_crash_log

ADB_CRASH_MARKER_RE = re.compile(r"FATAL EXCEPTION|Exception|Error|ANR in|Build failed")


def _run_adb(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def read_adb_logcat(serial: str = "") -> str | None:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        return None
    base_cmd = [adb_bin, "-s", serial] if serial else [adb_bin]
    try:
        st_res = _run_adb([*base_cmd, "get-state"], timeout=5)
        if st_res.returncode != 0 or st_res.stdout.strip() != "device":
            return None

        crash_res = _run_adb(
            [*base_cmd, "logcat", "-b", "crash", "-d", "-v", "threadtime"],
            timeout=8,
        )
        buf = crash_res.stdout
        if buf and ADB_CRASH_MARKER_RE.search(buf):
            return buf

        err_res = _run_adb(
            [*base_cmd, "logcat", "-d", "-t", "500", "-v", "threadtime", "*:E"],
            timeout=8,
        )
        return err_res.stdout if err_res.stdout.strip() else None
    except (subprocess.SubprocessError, OSError):
        return None


def _build_prompt(stack: StackKind, trace_kind: str) -> str:
    use_python = trace_kind == "python" or (stack == "python" and trace_kind != "jvm")
    if use_python:
        intro = (
            "You are a senior Python developer (CLI, stdlib, pytest, ruff). "
            "Find the root cause of the crash or error below and propose a minimal fix."
        )
        env_rule = (
            "- System and library frames have been stripped. Do not blame Python or libraries "
            "when project code violates their contract "
            "(types, encodings, paths, resources, edge cases)."
        )
    elif stack == "generic" and trace_kind != "jvm":
        intro = (
            "You are a senior software engineer. "
            "Find the root cause of the crash or error below and propose a minimal fix."
        )
        env_rule = (
            "- System frames have been stripped. Focus on project code contracts, "
            "error handling, and edge cases."
        )
    else:
        intro = (
            "You are a senior Android developer (Kotlin, Jetpack Compose, Coroutines). "
            "Find the root cause of the crash or error below and propose a minimal fix."
        )
        env_rule = (
            "- System frames have been stripped. Do not blame the framework or OS "
            "when project code violates its contract (lifecycle, nullability, Main-thread, "
            "CancellationException, Compose stability, race condition)."
        )

    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        f"{env_rule}\n"
        "- Respond to the user in Russian (explanations, questions, summaries); "
        "keep code, paths, identifiers, and protocol blocks unchanged.\n"
        "- First, briefly (1-3 lines) state the root cause and exact failure scenario.\n"
        "- Then output only the minimal fix strictly inside one ```text markdown block:\n"
        f"{PATCH_BLOCK_INSTRUCTIONS}\n"
        "To create a new file, use:\n"
        f"{WRITE_BLOCK_INSTRUCTIONS}\n"
        "For moving or deleting files, use:\n"
        f"{FILE_OPS_INSTRUCTIONS}\n"
        "(Copy `[sha:...]` from metadata.)\n"
        f"{PROTOCOL_REQUEST_INSTRUCTIONS}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-fix",
        description="Extract crash/traceback context and suspect files for AI",
    )
    p.add_argument("--logcat", action="store_true", help="Pull latest crash/ANR directly from adb")
    p.add_argument("-s", "--serial", default="", help="ADB device serial")
    p.add_argument(
        "--all", action="store_true", help="Include all crash blocks instead of only the latest"
    )
    p.add_argument(
        "--pkg",
        action="append",
        default=[],
        dest="extra_pkgs",
        help="Extra project package prefix (repeatable)",
    )
    p.add_argument("--max-files", type=int, default=8, help="Max suspect files to pack (default: 8)")
    p.add_argument("--no-git", action="store_true", help="Skip recent git log hints for suspect files")
    p.add_argument("--trace-only", action="store_true", help="Print only cleaned trace & resolved files")
    p.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Do not abort if secret scanner flags log or code",
    )
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend debugging prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("source_file", nargs="?", default="", help="Optional crash log file path")
    return p


def _validate_args(args: argparse.Namespace) -> bool:
    if args.max_files < 1:
        print(f"❌ --max-files должно быть >= 1, получено: {args.max_files}", file=sys.stderr)
        return False
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return False
    return True


def _resolve_input_source(args: argparse.Namespace) -> tuple[str, str] | None:
    if args.source_file:
        src_path = Path(args.source_file)
        if not src_path.is_file():
            print(f"❌ Файл не найден: {args.source_file}", file=sys.stderr)
            return None
        return src_path.read_text(encoding="utf-8", errors="replace"), f"file:{args.source_file}"
    if args.logcat:
        adb_buf = read_adb_logcat(args.serial)
        if not adb_buf:
            print(
                "❌ Не удалось получить краш из adb logcat "
                "(проверьте подключение устройства / -s SERIAL).",
                file=sys.stderr,
            )
            return None
        return adb_buf, "adb-logcat"
    if not sys.stdin.isatty():
        return sys.stdin.read(), "stdin"
    return read_clipboard(), "clipboard"


def _parse_with_adb_fallback(
    raw_input: str,
    input_src: str,
    repo_root: Path,
    args: argparse.Namespace,
    merged_pkgs: list[str],
) -> tuple[ParsedCrash, str]:
    if input_src == "clipboard" and is_outgoing_prompt(raw_input):
        parsed = ParsedCrash(False, "build", "", [], 0, "", 0, 0, False)
    else:
        parsed = parse_crash_log(
            raw_input,
            repo_root,
            all_crashes=args.all,
            max_files=args.max_files,
            extra_pkgs=merged_pkgs,
        )

    if not parsed.found and input_src == "clipboard":
        adb_buf = read_adb_logcat(args.serial)
        if adb_buf:
            print("ℹ️  В буфере нет стектрейса — проверяю adb logcat...", file=sys.stderr)
            parsed = parse_crash_log(
                adb_buf,
                repo_root,
                all_crashes=args.all,
                max_files=args.max_files,
                extra_pkgs=merged_pkgs,
            )
            if parsed.found:
                return parsed, "adb-logcat(auto)"
    return parsed, input_src


def _print_not_found(input_src: str, stack: StackKind) -> None:
    print(f"❌ Стектрейс, ANR или ошибка сборки не найдены (источник: {input_src}).", file=sys.stderr)
    if stack == "android":
        print(
            "   Скопируйте лог из Logcat/Gradle или подключите устройство и выполните 'ai-fix --logcat'.",
            file=sys.stderr,
        )
    else:
        print(
            "   Передайте лог в stdin, укажите файл или скопируйте traceback/pytest в буфер.",
            file=sys.stderr,
        )


def _print_trace_only(args: argparse.Namespace, parsed: ParsedCrash, input_src: str) -> int:
    print(
        f"=== Источник: {input_src} | Проектных фреймов: {parsed.project_frames} "
        f"| Скрыто системных: {parsed.system_frames_stripped} ==="
    )
    print(parsed.trace)
    if parsed.hotspots:
        print(
            f"\n=== Точки падения (root cause first, "
            f"показано до {args.max_files} из {parsed.all_files_count}) ==="
        )
        print(parsed.hotspots)
    return 0


def _collect_git_hints(repo_root: Path, files: list[str]) -> str:
    hint_lines: list[str] = []
    for rel in files[:4]:
        log_out = run_git(repo_root, ["log", "-n", "3", "--oneline", "--", rel])
        if log_out:
            hint_lines.append(f"  - `{rel}`: {' | '.join(log_out.splitlines())}")
    if not hint_lines:
        return ""
    return "### Recent commits for suspect files\n" + "\n".join(hint_lines)


def _build_output(
    args: argparse.Namespace,
    parsed: ParsedCrash,
    stack: StackKind,
    repo_root: Path,
    cfg: AiKitConfig,
) -> str:
    git_hints = _collect_git_hints(repo_root, parsed.files) if (not args.no_git and parsed.files) else ""
    sha_block = format_sha_block(repo_root, parsed.files, limit=30) if parsed.files else ""
    packed_code = ""
    if parsed.files:
        packed_code = pack_files_markdown(
            repo_root,
            parsed.files,
            line_numbers=True,
            ignore_pattern=get_repomix_ignores(stack, cfg.extra_excludes),
        )
    else:
        print(
            "⚠️  Проектные файлы в стектрейсе не найдены (попробуйте --pkg <ваш.пакет>). "
            "Отправляю очищенные заголовки ошибки.",
            file=sys.stderr,
        )

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(stack, parsed.trace_kind))
    for block in (packed_code, git_hints, sha_block):
        if block:
            sections.append(block)
    if parsed.hotspots:
        sections.append(f"### Crash sites (root cause first)\n{parsed.hotspots}")
    fence = "`" * 3
    sections.append(
        f"### Cleaned error log (system frames removed)\n{fence}text\n{parsed.trace}\n{fence}"
    )
    return "\n\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not _validate_args(args):
        return 2

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)
    merged_pkgs = list(dict.fromkeys([*cfg.extra_packages, *args.extra_pkgs]))

    src = _resolve_input_source(args)
    if src is None:
        return 1
    parsed, input_src = _parse_with_adb_fallback(src[0], src[1], repo_root, args, merged_pkgs)
    if not parsed.found:
        _print_not_found(input_src, stack)
        return 1

    if parsed.obfuscated:
        print(
            "⚠️  Похоже на R8/ProGuard-обфускацию (SourceFile / минифицированные пакеты).",
            file=sys.stderr,
        )
        print(
            "   Сначала деобфусцируйте лог через retrace с вашим mapping.txt, "
            "затем передайте в ai-fix.",
            file=sys.stderr,
        )

    if args.trace_only:
        return _print_trace_only(args, parsed, input_src)

    output = _build_output(args, parsed, stack, repo_root, cfg)
    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    summary = (
        f"✅ [{input_src} | файлов: {len(parsed.files)} | скрыто системных фреймов: "
        f"{parsed.system_frames_stripped}] Скопировано!"
    )
    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint="Совет: 'ai-fix --max-files 4'.",
    )


if __name__ == "__main__":
    sys.exit(main())
