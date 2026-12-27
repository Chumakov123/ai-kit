from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output, pick_with_fzf
from ai_kit.core.config import load_config, read_current_task
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import find_repo_root, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack
from ai_kit.core.test_context import (
    TestAnalysis,
    all_repo_source_files,
    analyze_target,
    is_kotlin_main_file,
    is_python_source_file,
)
from ai_kit.core.test_context import resolve_target as _resolve_target

FZF_PREVIEW = (
    'bat --style=numbers --color=always --line-range :120 {} '
    '2>/dev/null || sed -n "1,120p" {}'
)

__all__ = ["TestAnalysis", "analyze_target", "build_parser", "main", "resolve_target"]


def _pick_with_fzf_in_repo(
    repo_root: Path,
    items: list[str],
    *,
    prompt: str,
    preview_cmd: str,
    height: str,
) -> list[str]:
    prev_cwd = Path.cwd()
    try:
        if prev_cwd != repo_root:
            os.chdir(repo_root)
        return pick_with_fzf(items, prompt=prompt, preview_cmd=preview_cmd, height=height)
    finally:
        if Path.cwd() != prev_cwd:
            os.chdir(prev_cwd)


def _collect_target_pools(repo_root: Path, stack: StackKind) -> tuple[list[str], list[str], str]:
    diff_raw = run_git(repo_root, ["diff", "--name-only"])
    cached_raw = run_git(repo_root, ["diff", "--cached", "--name-only"])
    changed = list(dict.fromkeys([*diff_raw.splitlines(), *cached_raw.splitlines()]))

    if stack == "python":
        candidates = [f for f in changed if is_python_source_file(f)]
        all_pool = [
            f for f in all_repo_source_files(repo_root, "python") if is_python_source_file(f)
        ]
        return candidates, all_pool, "ai-test apply"

    candidates = [f for f in changed if f.endswith(".kt") and is_kotlin_main_file(f)]
    all_pool = [
        f
        for f in all_repo_source_files(repo_root, "android")
        if f.endswith(".kt") and is_kotlin_main_file(f)
    ]
    return candidates, all_pool, "ai-test AuthViewModel"


def _pick_changed_target(repo_root: Path, stack: StackKind) -> str | None:
    candidates, all_pool, hint = _collect_target_pools(repo_root, stack)

    if candidates:
        if len(candidates) == 1:
            print(f"ℹ️  Автовыбор изменённого файла: {candidates[0]}", file=sys.stderr)
            return candidates[0]
        picked = _pick_with_fzf_in_repo(
            repo_root, candidates, prompt="ai-test (изменённые)> ", preview_cmd=FZF_PREVIEW, height="60%"
        )
        if picked:
            return picked[0]
        if sys.stdin.isatty():
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return None
        print(f"ℹ️  Найдено {len(candidates)} изменённых файлов, беру первый: {candidates[0]}", file=sys.stderr)
        return candidates[0]

    if all_pool and sys.stdin.isatty():
        picked = _pick_with_fzf_in_repo(
            repo_root, all_pool, prompt="ai-test> ", preview_cmd=FZF_PREVIEW, height="75%"
        )
        if picked:
            return picked[0]
        print("ℹ️  Выбор отменён.", file=sys.stderr)
        return None

    print(f"❌ Укажите класс, модуль или путь: {hint}", file=sys.stderr)
    return None


def resolve_target(query: str, repo_root: Path, stack: StackKind) -> tuple[str | None, int]:
    """Return (relative_path, exit_code)."""
    return _resolve_target(
        query,
        repo_root,
        stack,
        picker=lambda items: _pick_with_fzf_in_repo(
            repo_root, items, prompt="Уточните файл> ", preview_cmd=FZF_PREVIEW, height="60%"
        ),
    )


def _build_action_rules(meta: TestAnalysis) -> str:
    if meta.existing_test:
        patch_block = PATCH_BLOCK_INSTRUCTIONS.replace(
            "path/from/repo/root [sha:xxxxxxxx]",
            f"{meta.existing_test} [sha:{meta.existing_test_sha}]",
        )
        return "\n".join([
            (
                f"- Existing test is already attached: `{meta.existing_test}` "
                f"[sha:{meta.existing_test_sha}]."
            ),
            "- Extend or update it without removing relevant assertions.",
            "- Output only edits strictly inside one ```text markdown block:",
            patch_block,
        ])

    write_block = WRITE_BLOCK_INSTRUCTIONS.replace(
        "path/from/repo/root",
        meta.expected_test_path,
    ).replace(
        "full contents of the new file",
        "full contents of the file",
    )
    lines = [f"- Create a new test file strictly at `{meta.expected_test_path}`."]
    if meta.sample_test:
        lines.append(
            "- Follow the style, naming, imports, and structure of reference test "
            f"`{meta.sample_test}`."
        )
    lines.extend([
        "- Output only the test file strictly inside one ```text markdown block:",
        write_block,
    ])
    return "\n".join(lines)


def _prompt_copy(meta: TestAnalysis) -> tuple[str, str, str]:
    if meta.lang == "python":
        intro = (
            "You are a senior Python developer (pytest, stdlib, typing). "
            f"Write reliable unit tests for module `{meta.target}`."
        )
        behavior_rule = (
            "- Test real behavior: happy path, edge cases "
            "(empty input, OS/subprocess errors, CRLF/encoding, paths outside root). "
            "Prefer tmp_path and monkeypatch over unnecessary mocks."
        )
        bug_rule = (
            "- Do not modify production code. Never lock in a bug as expected behavior: "
            "if a bug is found, write a test for the correct behavior with "
            '`@pytest.mark.xfail(reason="BUG: ...", strict=True)` '
            "and briefly describe the bug before the code block."
        )
        return intro, behavior_rule, bug_rule

    intro = (
        "You are a senior Android developer (Kotlin, Coroutines, Jetpack Compose). "
        f"Write reliable unit tests for target class `{meta.target}`."
    )
    behavior_rule = (
        "- Test real behavior: happy path, edge cases, errors, races / coroutine cancellation "
        "(CancellationException), and state transitions. "
        "Avoid tautological tests and unnecessary mocks."
    )
    bug_rule = (
        "- Do not modify production code. Never lock in a bug as expected behavior: "
        "if a bug is found, describe it on a separate line before the code block and mark "
        'the test for the correct behavior with `@Ignore("BUG: ...")`.'
    )
    return intro, behavior_rule, bug_rule


def _build_prompt(meta: TestAnalysis) -> str:
    intro, behavior_rule, bug_rule = _prompt_copy(meta)
    action_rules = _build_action_rules(meta)
    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        "- Use only libraries from the detected stack "
        "(do not invent missing dependencies).\n"
        "- Respond to the user in Russian (explanations, questions, summaries); "
        "keep code, paths, identifiers, and protocol blocks unchanged.\n"
        f"{behavior_rule}\n"
        f"{bug_rule}\n"
        f"{action_rules}\n"
        f"{PROTOCOL_REQUEST_INSTRUCTIONS}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-test", description="Prepare context for writing unit tests"
    )
    p.add_argument("-f", "--focus", default="", help="Extra focus / scenarios to cover")
    p.add_argument("--sample", default="", help="Explicit sibling test file as style reference")
    p.add_argument(
        "--android-test",
        action="store_true",
        help="Target src/androidTest/ instead of src/test/",
    )
    p.add_argument("--no-deps", action="store_true", help="Do not attach dependency signatures")
    p.add_argument(
        "--max-deps",
        type=int,
        default=5,
        help="Max direct project dependencies (default: 5)",
    )
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument(
        "--dry-list",
        action="store_true",
        help="Show resolved metadata without packing or copying",
    )
    p.add_argument(
        "--allow-secrets",
        action="store_true",
        help="Do not abort if secret scanner flags code",
    )
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend test-writing prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Warn if output exceeds N estimated tokens",
    )
    p.add_argument("target", nargs="?", default="", help="Class/module name or path to source file")
    return p


def _validate_args(args: argparse.Namespace) -> bool:
    if args.max_deps < 0:
        print(f"❌ --max-deps должно быть >= 0, получено: {args.max_deps}", file=sys.stderr)
        return False
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return False
    return True


def _resolve_cli_target(
    args: argparse.Namespace,
    repo_root: Path,
    repo_stack: StackKind,
) -> tuple[str | None, int]:
    if not args.target:
        target_file = _pick_changed_target(repo_root, repo_stack)
        if not target_file:
            return None, 0 if sys.stdin.isatty() else 1
        return target_file, 0
    return resolve_target(args.target, repo_root, repo_stack)


def _print_dry_list(meta: TestAnalysis) -> None:
    role_note = f" (роль: {meta.role})" if meta.role else ""
    print(f"🎯 Исходник:        {meta.target}{role_note}")
    if meta.existing_test:
        print(f"🧪 Тест (обновить): {meta.existing_test} [sha:{meta.existing_test_sha}]")
    else:
        print(f"🆕 Тест (создать):  {meta.expected_test_path}")
        print(f"📎 Эталон стиля:    {meta.sample_test or '<не найден>'}")
    print(f"🧰 Стек тестов:     {', '.join(meta.stack) if meta.stack else '<не определён>'}")
    if meta.helpers:
        print(f"🛠  Хелперы/Rules:   {' '.join(meta.helpers)}")
    if meta.dep_files:
        print("🔗 Сигнатуры deps:")
        for df in meta.dep_files:
            print(f"   - {df}")
    print(f"▶️  Проверка:        {meta.verify_cmd}")


def _build_meta_lines(meta: TestAnalysis) -> list[str]:
    lines = [f"- **Target file:** `{meta.target}`"]
    if meta.stack:
        lines.append(f"- **Project test stack:** {', '.join(meta.stack)}")
    if meta.helpers:
        lines.append(
            "- **Detected test helpers/rules (use if needed):** "
            + " ".join(meta.helpers)
        )
    if meta.diff_note:
        lines.append(f"- **Local changes:** {meta.diff_note}")
    return lines


def _build_output(
    repo_root: Path,
    meta: TestAnalysis,
    args: argparse.Namespace,
    repo_stack: StackKind,
    extra_excludes: list[str],
) -> str | None:
    pack_list = [meta.target]
    if meta.existing_test:
        pack_list.append(meta.existing_test)
    elif meta.sample_test:
        pack_list.append(meta.sample_test)

    packed = pack_files_markdown(
        repo_root,
        pack_list,
        ignore_pattern=get_repomix_ignores(repo_stack, extra_excludes),
    )
    if not packed:
        print("❌ Не удалось упаковать целевой файл.", file=sys.stderr)
        return None

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(meta))
    sections.append(packed)
    if meta.dep_snippets:
        fence = "`" * 3
        lang_tag = "python" if meta.lang == "python" else "kotlin"
        sections.append(
            "### Direct dependency signatures (no bodies)\n"
            f"{fence}{lang_tag}\n{meta.dep_snippets}\n{fence}"
        )
    sections.append("### Test metadata\n" + "\n".join(_build_meta_lines(meta)))
    if not args.no_task:
        tc = read_current_task(repo_root, max_lines=40)
        if tc:
            sections.append(f"### Current task context (.ai/current-task.md)\n{tc}")
    if args.focus.strip():
        sections.append(f"### Specific focus\n{args.focus.strip()}")
    return "\n\n".join(sections)


def _print_post_copy_hint(meta: TestAnalysis) -> None:
    if meta.sample_test and not meta.existing_test:
        print(f"   Эталон стиля: {meta.sample_test}")
    print(f"   Проверка после Copy: {meta.verify_cmd}")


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
    repo_stack = detect_stack(repo_root)

    target_file, rc = _resolve_cli_target(args, repo_root, repo_stack)
    if target_file is None:
        return rc

    meta = analyze_target(
        repo_root,
        target_file,
        sample_override=args.sample,
        android_test=args.android_test,
        no_deps=args.no_deps,
        max_deps=args.max_deps,
    )
    if args.dry_list:
        _print_dry_list(meta)
        return 0

    output = _build_output(repo_root, meta, args, repo_stack, cfg.extra_excludes)
    if output is None:
        return 1
    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    mode_label = (
        f"обновить: {meta.existing_test}"
        if meta.existing_test
        else f"новый: {meta.expected_test_path}"
    )
    rc = emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=f"✅ [{mode_label}] Скопировано!",
        large_hint=f"Совет: 'ai-test --no-deps {meta.target}'.",
    )
    if rc == 0 and not args.stdout:
        _print_post_copy_hint(meta)
    return rc


if __name__ == "__main__":
    sys.exit(main())
