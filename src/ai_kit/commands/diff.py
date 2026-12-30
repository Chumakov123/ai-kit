from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from ai_kit.core.android import ANDROID_DIFF_EXCLUDES, PYTHON_DIFF_EXCLUDES
from ai_kit.core.cli_io import emit_output
from ai_kit.core.clipboard import write_clipboard
from ai_kit.core.config import load_config, read_current_task
from ai_kit.core.contracts import (
    FILE_OPS_INSTRUCTIONS,
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    fence_for_text,
)
from ai_kit.core.diff_enrich import (
    MAX_UNTRACKED_FILE_BYTES,
    _build_untracked_diff,
    _run_lint_hints,
    build_enrichment_block,
    extract_composable_param_types,
    safe_truncate_md,
)
from ai_kit.core.git_repo import find_repo_root, format_sha_block, run_cmd, run_git
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

__all__ = [
    "MAX_UNTRACKED_FILE_BYTES",
    "build_enrichment_block",
    "build_intent_block",
    "build_parser",
    "extract_composable_param_types",
    "main",
    "safe_truncate_md",
    "write_clipboard",
]


def build_intent_block(
    repo_root: Path,
    *,
    branch: str,
    explicit_intent: str,
    base_ref: str,
) -> str:
    intent_lines: list[str] = []
    if explicit_intent:
        intent_lines.append(f"- **Goal:** {explicit_intent}")

    ticket_m = re.search(r"([A-Z]{2,10}-\d+|#\d+)", branch)
    if ticket_m:
        intent_lines.append(f"- **Branch ticket:** {ticket_m.group(1)}")

    resolved_base = base_ref
    if not resolved_base:
        for cand in ("origin/main", "main", "origin/master", "master", "develop"):
            if run_git(repo_root, ["rev-parse", "--verify", "--quiet", cand]):
                resolved_base = cand
                break

    if resolved_base and branch != resolved_base:
        commits = run_git(repo_root, ["log", "-n", "5", "--oneline", f"{resolved_base}..HEAD"])
        if commits:
            formatted = " | ".join(commits.splitlines())
            intent_lines.append(f"- **Branch commits ({resolved_base}..HEAD):** {formatted}")

    txt = read_current_task(repo_root, max_lines=15, include_completed=True)
    if txt:
        intent_lines.append(f"- **Current task (.ai/current-task.md):**\n{txt}")

    return ("### Intent\n" + "\n".join(intent_lines)) if intent_lines else ""


_RU_RESPONSE_RULE = (
    "Respond to the user in Russian (explanations, questions, summaries); "
    "keep code, paths, identifiers, and protocol blocks unchanged."
)


def _build_agent_prompt(stack: StackKind) -> str:
    if stack == "python":
        body = (
            "Inspect the current changes (the diff below is an anchor; "
            "fetch details and definitions yourself).\n"
            "1. Check all consumers of modified functions and classes across the repository "
            "for regressions.\n"
            "2. Verify error handling, typing, edge cases, and tests.\n"
            "3. Run checks via pytest / ruff and report concrete file:line references "
            "for any issues.\n"
        )
    elif stack == "generic":
        body = (
            "Inspect the current changes (the diff below is an anchor; "
            "fetch details and definitions yourself).\n"
            "1. Check all consumers of modified symbols across the repository "
            "for regressions.\n"
            "2. Verify error handling, edge cases, compatibility, and tests.\n"
            "3. Report concrete file:line references for any issues found.\n"
        )
    else:
        body = (
            "Inspect the current changes (the diff below is an anchor; "
            "fetch details and definitions yourself).\n"
            "1. Use android studio find-usages or search to check all consumers "
            "of modified symbols for regressions.\n"
            "2. Verify dependencies, minSdk, coroutines/lifecycle, and Compose state stability.\n"
            "3. Run checks via ai-gradle / android studio analyze-file and report concrete "
            "file:line references for any issues.\n"
        )
    return body + _RU_RESPONSE_RULE


def _build_review_intro(stack: StackKind) -> str:
    if stack == "python":
        return (
            "You are a senior Python developer (CLI, stdlib, pytest, ruff). "
            "Review the diff below.\n"
            "Focus:\n"
            "1. Logic bugs and edge cases (empty input, encodings, Windows/CRLF, "
            "paths outside root).\n"
            "2. Subprocess usage, filesystem handling, regular expressions, and resource leaks.\n"
            "3. Backward compatibility of CLI flags and test coverage.\n"
        )
    if stack == "generic":
        return (
            "You are a senior software engineer. Review the diff below.\n"
            "Focus:\n"
            "1. Logic bugs, race conditions, resource leaks, and edge cases.\n"
            "2. Error handling, security, and backward compatibility of contracts.\n"
            "3. Test coverage and potential regressions.\n"
        )
    return (
        "You are a senior Android developer (Kotlin, Jetpack Compose, Coroutines). "
        "Review the diff below.\n"
        "Focus:\n"
        "1. Logic bugs, race conditions (double clicks), and state loss "
        "(rotation / process death).\n"
        "2. Coroutines and lifecycle: swallowing CancellationException, work on the Main "
        "thread, collecting Flow outside lifecycle.\n"
        "3. Jetpack Compose: unnecessary recompositions (unstable types/lambdas), side effects "
        "outside *Effect, state hoisting.\n"
        "4. Compatibility with minSdk, deprecated APIs, and issues in "
        "build.gradle.kts / libs.versions.toml / ProGuard.\n"
    )


def _build_prompt(mode: str, stack: StackKind, has_intent: bool) -> str:
    if mode == "commit":
        return (
            "Write a concise commit message following Conventional Commits based on these changes "
            "(subject line only, plus 2-3 bullet points in the body if needed). "
            + _RU_RESPONSE_RULE
        )
    if mode == "agent":
        return _build_agent_prompt(stack)

    rules = [
        f"\n{PROMPT_OUTPUT_MARKER}",
        f"- {_RU_RESPONSE_RULE}",
        (
            "- Do not comment on formatting, indentation, import order, or style preferences "
            "(the linter handles those)."
        ),
    ]
    if has_intent:
        rules.append(
            "- Account for the `Intent` section and do not suggest reverting changes "
            "that directly match the task goal."
        )
    rules.extend([
        (
            "- Confidence gate: do not invent [MEDIUM] nitpicks just to fill space. "
            "Report an issue only if confident (80%+) with a concrete failure scenario."
        ),
        "- Issue format: #N [CRITICAL|HIGH|MEDIUM] file:line + failure scenario and brief fix.",
        "- If there are no critical issues, state that briefly in 1-2 lines.",
        (
            "- Reminder: confidence gate 80%+, no style nitpicks. Do not write patches during "
            'review; wait for a "fix ..." command (for example "fix 1, 2" or "fix all").'
        ),
        (
            'When the user replies with "fix ...", output only fixes for the requested items '
            "without extra preamble strictly inside one ```text markdown block "
            "(or ````text if the patch contains ```) in the format:"
        ),
        PATCH_BLOCK_INSTRUCTIONS,
        "To create a new file, use:",
        WRITE_BLOCK_INSTRUCTIONS,
        "To move/delete files, use:",
        FILE_OPS_INSTRUCTIONS,
        "(Copy [sha:...] only if shown in the diff metadata section.)",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])
    return _build_review_intro(stack) + "\n".join(rules)


def _parse_context_lines(context_flag: str) -> int:
    if context_flag == "-W":
        return 0
    m = re.fullmatch(r"-U(\d+)", context_flag)
    return int(m.group(1)) if m else 12


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-diff", description="Prepare git diff with context for AI review/commit")
    p.add_argument("-s", "--staged", action="store_true", help="Diff staged changes (--cached)")
    p.add_argument("-c", "--commit", action="store_true", help="Generate Conventional Commit prompt (implies -s)")
    p.add_argument("-a", "--agent", action="store_true", help="Agent anchor mode (-U2)")
    p.add_argument("-w", "--whole-fn", action="store_true", help="Include enclosing function context (-W)")
    p.add_argument("-u", "--unified", action="store_true", help="Default unified context (-U12)")
    p.add_argument("-N", "--untracked", action="store_true", help="Include untracked files in diff without staging")
    p.add_argument("--compact", action="store_true", help="Compact mode (-U4 and excludes PROJECT_MAP.md)")
    p.add_argument("--slim", action="store_true", help="Minimal enrichment (Intent + SDK/runtime config only)")
    p.add_argument("--no-callers", action="store_true", help="Disable callers lookup in enrichment")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags the diff")
    p.add_argument("-i", "--intent", default="", help="Explicit developer intent (why this change is made)")
    p.add_argument("-b", "--base", default="", help="Base branch for commit intent log (auto-detected by default)")
    p.add_argument("--no-enrich", action="store_true", help="Disable context enrichment")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend prompt to diff")
    p.add_argument("--lint", action="store_true", help="Run linter check and attach hints")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("targets", nargs="*", help="Revisions/ranges and/or paths")
    return p


def _resolve_mode_and_context(args: argparse.Namespace) -> tuple[str, bool, bool, str]:
    mode = "review"
    use_cached = args.staged
    enrich = not args.no_enrich
    context_flag = "-U12"

    if args.commit:
        mode = "commit"
        use_cached = True
        enrich = False
    elif args.agent:
        mode = "agent"
        context_flag = "-U2"

    if args.whole_fn:
        context_flag = "-W"
    elif args.unified:
        context_flag = "-U12"
    elif args.compact:
        context_flag = "-U4"
    return mode, use_cached, enrich, context_flag


def _partition_targets(targets: list[str], cwd: Path, repo_root: Path) -> tuple[list[str], list[str]]:
    revs: list[str] = []
    paths: list[str] = []
    for arg in targets:
        local_candidate = (cwd / arg).resolve()
        is_explicit_path = arg.startswith(("./", "../", ".\\", "..\\", "/")) or local_candidate.exists()
        if not is_explicit_path and (
            ".." in arg or run_git(repo_root, ["rev-parse", "--verify", "--quiet", f"{arg}^{{object}}"])
        ):
            revs.append(arg)
            continue
        if local_candidate.exists() or arg.startswith(("./", "../", ".\\", "..\\")):
            try:
                paths.append(local_candidate.relative_to(repo_root).as_posix())
                continue
            except ValueError:
                pass
        paths.append(arg)
    return revs, paths or [":/"]


def _build_excludes(stack: StackKind, extra_excludes: list[str], *, compact: bool) -> list[str]:
    base_excludes = PYTHON_DIFF_EXCLUDES if stack == "python" else ANDROID_DIFF_EXCLUDES
    excludes = [*base_excludes, *(f":(top,exclude){pat}" for pat in extra_excludes)]
    if compact:
        excludes.append(":(top,exclude)PROJECT_MAP.md")
    return excludes


def _run_git_diff(
    repo_root: Path,
    *,
    context_flag: str,
    common_diff_flags: list[str],
    revs: list[str],
    paths: list[str],
    excludes: list[str],
) -> tuple[str | None, int]:
    git_diff_cmd = [
        "git", "-C", str(repo_root), "diff",
        context_flag, "--diff-algorithm=histogram",
        *common_diff_flags,
        "--src-prefix=a/", "--dst-prefix=b/",
        *revs, "--", *paths, *excludes,
    ]
    diff_res = run_cmd(git_diff_cmd, timeout=30)
    if diff_res is None:
        print("❌ Ошибка запуска git diff.", file=sys.stderr)
        return None, 1
    if diff_res.returncode != 0:
        err_msg = diff_res.stderr.strip() or f"git diff завершился с кодом {diff_res.returncode}"
        print(f"❌ {err_msg}", file=sys.stderr)
        return None, diff_res.returncode
    return diff_res.stdout.rstrip("\n"), 0


def _collect_untracked(
    repo_root: Path,
    *,
    args: argparse.Namespace,
    include_untracked: bool | None,
    revs: list[str],
    paths: list[str],
    excludes: list[str],
    context_flag: str,
) -> tuple[bool, str, str, list[str], list[tuple[str, int]]]:
    use_untracked = args.untracked if include_untracked is None else include_untracked
    has_rev_range = len(revs) >= 2 or any(".." in r for r in revs)
    if use_untracked and has_rev_range:
        print("ℹ️  Флаг -N/--untracked проигнорирован при сравнении диапазона коммитов.", file=sys.stderr)
        use_untracked = False
    untracked = run_git(
        repo_root,
        ["-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "--", *paths, *excludes],
        timeout=10,
    )
    untracked_list = [u for u in untracked.splitlines() if u.strip()]
    if not (use_untracked and untracked_list):
        return use_untracked, untracked, "", [], []
    diff_body, included, stats = _build_untracked_diff(
        repo_root,
        untracked_list,
        context_lines=_parse_context_lines(context_flag),
    )
    return use_untracked, untracked, diff_body, included, stats


def _append_untracked_stat(diff_stat: str, untracked_stats: list[tuple[str, int]]) -> str:
    if not untracked_stats:
        return diff_stat
    stat_entries = [
        f" {rel} | {added}" + (f" {'+' * min(added, 20)}" if added else "")
        for rel, added in untracked_stats
    ]
    untracked_files_n = len(untracked_stats)
    untracked_ins = sum(a for _, a in untracked_stats)
    u_label = "file" if untracked_files_n == 1 else "files"
    u_ins_label = "insertion(+)" if untracked_ins == 1 else "insertions(+)"
    block = "\n".join(stat_entries) + f"\n {untracked_files_n} new {u_label}, {untracked_ins} {u_ins_label}"
    return f"{diff_stat}\n{block}" if diff_stat else block


def _build_meta_section(
    branch_name: str,
    revs: list[str],
    diff_stat: str,
    sha_block: str,
    untracked: str,
    *,
    use_untracked: bool,
) -> str:
    meta_lines = [
        "### Diff metadata",
        f"- **Branch:** {branch_name}",
    ]
    if revs:
        meta_lines.append(f"- **Range:** {' '.join(revs)}")
    stat_fence = fence_for_text(diff_stat)
    meta_lines.append(f"- **Stats:**\n{stat_fence}text\n{diff_stat}\n{stat_fence}")
    if sha_block:
        meta_lines.append(sha_block)
    if untracked and not use_untracked:
        untracked_fence = fence_for_text(untracked)
        meta_lines.append(
            f"- **Untracked files (not in diff):**\n{untracked_fence}text\n{untracked}\n{untracked_fence}"
        )
    return "\n".join(meta_lines)


def _build_summary_line(
    mode: str,
    context_flag: str,
    args: argparse.Namespace,
    *,
    has_untracked_included: bool,
    output_len: int,
) -> str:
    tags = [mode, context_flag]
    if args.slim:
        tags.append("slim")
    if args.compact:
        tags.append("compact")
    if has_untracked_included:
        tags.append("untracked")
    return f"✅ [{' | '.join(tags)}] Скопировано! Символов: {output_len}"


def _emit_diff_output(
    output: str,
    summary: str,
    args: argparse.Namespace,
    max_tokens: int,
    *,
    force_clipboard: bool,
    untracked: str,
    use_untracked: bool,
) -> int:
    if force_clipboard:
        if write_clipboard(output):
            print(summary)
        else:
            print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
            sys.stdout.write(output if output.endswith("\n") else output + "\n")
        return 0

    rc = emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint="Совет: 'ai-diff --compact' или '--slim', либо срез по модулю.",
    )
    if untracked and not use_untracked and not args.stdout:
        print("ℹ️  Есть untracked-файлы (указаны в контексте). Для включения в diff: ai-diff -N")
    return rc


def _assemble_output(
    *,
    args: argparse.Namespace,
    mode: str,
    stack: StackKind,
    branch_name: str,
    revs: list[str],
    diff_stat: str,
    sha_block: str,
    untracked: str,
    use_untracked: bool,
    intent_block: str,
    enrichment_block: str,
    diff_body: str,
) -> str:
    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(mode, stack, bool(intent_block)))
    if intent_block:
        sections.append(intent_block)
    sections.append(
        _build_meta_section(
            branch_name,
            revs,
            diff_stat,
            sha_block,
            untracked,
            use_untracked=use_untracked,
        )
    )
    if enrichment_block:
        sections.append(enrichment_block)
    fence = fence_for_text(diff_body)
    sections.append(f"### Diff\n{fence}diff\n{diff_body}\n{fence}")
    return "\n\n".join(sections)


def _print_empty_diff(untracked: str, *, use_untracked: bool) -> int:
    print("⚠️ Нет отслеживаемых изменений.", file=sys.stderr)
    if untracked and not use_untracked:
        print(
            "📄 Найдены untracked файлы — используйте '-N/--untracked' или 'git add -N .' "
            "чтобы включить их в diff:",
            file=sys.stderr,
        )
        print(untracked, file=sys.stderr)
    return 1


def _build_diff_context_blocks(
    repo_root: Path,
    *,
    diff_body: str,
    changed_files: list[str],
    branch_name: str,
    stack: StackKind,
    mode: str,
    enrich: bool,
    args: argparse.Namespace,
) -> tuple[str, str, str]:
    lint_hint = _run_lint_hints(repo_root, stack, changed_files) if args.lint else ""
    intent_block = build_intent_block(
        repo_root,
        branch=branch_name,
        explicit_intent=args.intent.strip(),
        base_ref=args.base.strip(),
    )
    enrichment_block = (
        build_enrichment_block(
            repo_root,
            diff_body,
            changed_files,
            stack=stack,
            slim=args.slim,
            no_callers=args.no_callers,
            mode=mode,
            lint_cli_out=lint_hint,
        )
        if enrich
        else ""
    )
    sha_block = (
        format_sha_block(
            repo_root,
            changed_files,
            limit=30,
            header="- **Control SHAs (for ai-apply):**",
            item_prefix="  ",
        )
        if mode in ("review", "agent") and changed_files
        else ""
    )
    if mode != "commit" and not intent_block:
        print(
            'ℹ️  Блок «Намерение» пуст (передайте -i "..." или создайте .ai/current-task.md).',
            file=sys.stderr,
        )
    return intent_block, enrichment_block, sha_block


def main(
    argv: list[str] | None = None,
    *,
    include_untracked: bool | None = None,
    force_clipboard: bool = False,
    repo_root: Path | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    mode, use_cached, enrich, context_flag = _resolve_mode_and_context(args)

    resolved_repo = repo_root.resolve() if repo_root is not None else find_repo_root(require_git=True)
    if resolved_repo is None:
        print("❌ Текущая директория не является git-репозиторием.", file=sys.stderr)
        return 1
    repo_root = resolved_repo

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)
    revs, paths = _partition_targets(args.targets, Path.cwd().resolve(), repo_root)
    excludes = _build_excludes(stack, cfg.extra_excludes, compact=args.compact)

    common_diff_flags = ["-M", "-C", "--no-color", "--no-ext-diff", "--no-textconv"]
    if use_cached:
        common_diff_flags.append("--cached")

    diff_body, diff_rc = _run_git_diff(
        repo_root,
        context_flag=context_flag,
        common_diff_flags=common_diff_flags,
        revs=revs,
        paths=paths,
        excludes=excludes,
    )
    if diff_body is None:
        return diff_rc

    use_untracked, untracked, untracked_diff, untracked_included, untracked_stats = (
        _collect_untracked(
            repo_root,
            args=args,
            include_untracked=include_untracked,
            revs=revs,
            paths=paths,
            excludes=excludes,
            context_flag=context_flag,
        )
    )
    diff_body = "\n".join(filter(None, (diff_body, untracked_diff)))
    if not diff_body:
        return _print_empty_diff(untracked, use_untracked=use_untracked)
    if not check_secrets(diff_body, allow_secrets=args.allow_secrets, git_diff=True):
        return 2

    diff_stat = _append_untracked_stat(
        run_git(repo_root, ["diff", "--stat", *common_diff_flags, *revs, "--", *paths, *excludes]),
        untracked_stats,
    )
    changed_raw = run_git(repo_root, ["diff", "--name-only", *common_diff_flags, *revs, "--", *paths, *excludes])
    changed_files = list(dict.fromkeys([*(f for f in changed_raw.splitlines() if f.strip()), *untracked_included]))
    branch_name = run_git(repo_root, ["branch", "--show-current"]) or "detached"

    intent_block, enrichment_block, sha_block = _build_diff_context_blocks(
        repo_root,
        diff_body=diff_body,
        changed_files=changed_files,
        branch_name=branch_name,
        stack=stack,
        mode=mode,
        enrich=enrich,
        args=args,
    )

    output = _assemble_output(
        args=args,
        mode=mode,
        stack=stack,
        branch_name=branch_name,
        revs=revs,
        diff_stat=diff_stat,
        sha_block=sha_block,
        untracked=untracked,
        use_untracked=use_untracked,
        intent_block=intent_block,
        enrichment_block=enrichment_block,
        diff_body=diff_body,
    )
    summary = _build_summary_line(
        mode,
        context_flag,
        args,
        has_untracked_included=bool(use_untracked and untracked_included),
        output_len=len(output),
    )
    return _emit_diff_output(
        output,
        summary,
        args,
        max_tokens,
        force_clipboard=force_clipboard,
        untracked=untracked,
        use_untracked=use_untracked,
    )


if __name__ == "__main__":
    sys.exit(main())
