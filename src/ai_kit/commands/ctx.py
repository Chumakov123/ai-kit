from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from ai_kit.core.android import get_repomix_ignores, is_ignored_repo_path
from ai_kit.core.cli_io import emit_output, pick_with_fzf
from ai_kit.core.config import load_config, read_current_task
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import (
    find_module_root,
    find_repo_root,
    format_sha_block,
    git_ls_files,
    run_git,
    safe_resolve_repo_path,
    walk_repo_files,
)
from ai_kit.core.packer import code_fence, lang_for_path, pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.signatures import extract_signatures
from ai_kit.core.stack import StackKind, detect_stack
from ai_kit.core.task_plan import (
    TaskPlan,
    extract_step_paths,
    load_task_plan,
    render_active_step,
)

MODES = ("map", "plan", "code", "test", "audit")
FZF_PREVIEW = 'bat --style=numbers --color=always --line-range :120 {} 2>/dev/null || sed -n "1,120p" {}'

PLAN_WRITE_EXAMPLE = "\n".join([
    "WRITE" + ": .ai/current-task.md",
    "<<<<<<< " + "CONTENT",
    "# Задача: ...",
    "",
    "## Цель",
    "...",
    "",
    "## Ограничения и edge-cases",
    "- ...",
    "",
    "## Шаги (вертикальные срезы)",
    "- [ ] Шаг 1: <атомарное изменение, 1–3 файла> (`путь/к/файлу`, `key_symbol`)",
    "  - Что изменить и как проверить (тест/критерий готовности).",
    "- [ ] Шаг 2: <следующий срез, 1–3 файла> (`путь/к/другому_файлу`, `other_symbol`)",
    "  - Что изменить и как проверить.",
    ">>>>>>> " + "END",
])


def builtin_prompt(mode: str, stack: StackKind = "android", *, fast: bool = False) -> str:
    if stack == "python":
        architect = "Ты Senior Python-архитектор (Python 3.11+, CLI, stdlib, pytest, ruff)."
        developer = "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff)."
        plan_edges = "пустой ввод, кодировки, Windows/CRLF, пути вне корня, отсутствие внешних CLI-утилит"
        code_checks = "Учитывай обработку ошибок, кросс-платформенность путей/подпроцессов, типы и совместимость CLI-флагов."
        test_sample_path = "путь/от/корня/репозитория/tests/test_foo.py"
        lint_name = "ruff/mypy"
        audit_focus = [
            "  1. Логические баги, гонки, утечки ресурсов/файловых дескрипторов, зависания subprocess.",
            "  2. Граничные случаи: пустой stdin, невалидный UTF-8, пути с пробелами, traversal за пределы корня.",
            "  3. Безопасность: shell=True / инъекции в команды, утечки секретов, несоответствие контрактов CLI.",
        ]
    elif stack == "generic":
        architect = "Ты Senior software architect."
        developer = "Ты Senior software engineer."
        plan_edges = "граничные случаи, совместимость, обработка ошибок, производительность"
        code_checks = "Учитывай обработку ошибок, граничные случаи, читаемость и обратную совместимость."
        test_sample_path = "путь/от/корня/репозитория/tests/test_foo"
        lint_name = "линтер"
        audit_focus = [
            "  1. Логические баги, гонки, утечки ресурсов и граничные случаи.",
            "  2. Безопасность, обработка ошибок и несоответствие контрактов.",
            "  3. Архитектурные узкие места и регрессии.",
        ]
    else:
        architect = "Ты Senior Android-архитектор (Kotlin, Jetpack Compose, Coroutines)."
        developer = "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines)."
        plan_edges = "rotation / process death / offline / minSdk / ошибки сети"
        code_checks = "Учитывай Coroutines/Lifecycle (CancellationException, Main-safety, lifecycle-aware Flow), стабильность Compose-состояния и minSdk."
        test_sample_path = "путь/от/корня/репозитория/src/test/.../FooTest.kt"
        lint_name = "ktlint/detekt"
        audit_focus = [
            "  1. Утечки памяти / CoroutineScope / CancellationException / race conditions / process death.",
            "  2. Jetpack Compose: лишние рекомпозиции, нестабильные параметры/лямбды, сайд-эффекты вне *Effect.",
            "  3. Безопасность и конфиг: exported-компоненты, секреты, небезопасные WebView/Intent, ошибки Gradle / ProGuard / minSdk.",
        ]

    if mode == "map":
        return "\n".join([
            f"{architect} Проанализируй код ниже.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- КОД И ПАТЧИ НЕ ПИШИ.",
            "- Опиши кратко и по фактам (без воды):",
            "  1. Точки входа и основные компоненты / слои.",
            "  2. Поток данных и управление состоянием.",
            "  3. Ключевые контракты, связки и зависимости.",
            "  4. Ограничения, скрытые риски или неочевидные места («куда смотреть, если нужно поменять X»).",
            "- Ссылайся на конкретные пути файлов и имена классов/функций. Не додумывай то, чего нет в контексте.",
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])

    if mode == "plan":
        if fast:
            return "\n".join([
                f"{architect} Помоги спроектировать изменение/фичу на основе кода ниже.",
                "",
                PROMPT_OUTPUT_MARKER,
                "- КОД И ПАТЧИ НА ЭТОМ ЭТАПЕ НЕ ПИШИ.",
                "- Не задавай вопросов — прими разумные дефолты для очевидных деталей.",
                "- Сразу выдай ТОЛЬКО компактное ТЗ и атомарные шаги-чеклист (1–3 файла на шаг, явные пути файлов и ключевые символы в заголовке/теле шага) внутри ОДНОГО блока ```text (или ````text, если внутри есть ```) в формате:",
                PLAN_WRITE_EXAMPLE,
                "",
                PROTOCOL_REQUEST_INSTRUCTIONS,
            ])
        return "\n".join([
            f"{architect} Помоги спроектировать изменение/фичу на основе кода ниже.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- КОД И ПАТЧИ НА ЭТОМ ЭТАПЕ НЕ ПИШИ.",
            "- Кратко перечисли ключевые факты о текущем коде (только то, что видно в контексте).",
            f"- Предложи разумные дефолты (учитывая: {plan_edges}). Задавай до 3 вопросов ТОЛЬКО при реальной неоднозначности; если всё очевидно — напиши «Если дефолты ок — ответь save».",
            '- Когда пользователь ответит и напишет "save", выдай ТОЛЬКО компактное ТЗ и атомарные шаги-чеклист (1–3 файла на шаг, явные пути файлов и ключевые символы в заголовке/теле шага) внутри ОДНОГО блока ```text (или ````text, если внутри есть ```) в формате:',
            PLAN_WRITE_EXAMPLE,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])

    if mode == "code":
        return "\n".join([
            f"{developer} Реализуй ТОЛЬКО один активный шаг из блока «Текущая задача» (если он приложен) либо запрошенную задачу строго по контексту.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- Строгий скоуп: не читай и не правь посторонние файлы вне текущего шага; не забегай на будущие шаги.",
            "- Переиспользуй существующие хелперы, контракты и утилиты из контекста вместо дублирования логики.",
            "- Не переписывай файлы целиком без необходимости; соблюдай существующий стиль и архитектуру проекта.",
            f"- {code_checks}",
            "- Выдай ТОЛЬКО правки (без длинных вступлений) строго внутри ОДНОГО markdown-блока ```text (или ````text, если внутри патча есть ```):",
            "  - Для изменения существующих файлов (поле [sha:...] копируй, только если оно указано в метаданных):",
            PATCH_BLOCK_INSTRUCTIONS,
            "  - Для создания НОВЫХ файлов:",
            WRITE_BLOCK_INSTRUCTIONS,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
            "",
            "Ключевые ограничения: строго один активный шаг, без чтения и правок посторонних файлов, переиспользуй существующие хелперы из контекста, ответ — только один блок правок или REQUEST.",
        ])

    if mode == "test":
        write_test_ex = WRITE_BLOCK_INSTRUCTIONS.replace("путь/от/корня/репозитория", test_sample_path).replace(
            "полное содержимое нового файла", "полное содержимое файла"
        )
        patch_test_ex = PATCH_BLOCK_INSTRUCTIONS.replace("путь/от/корня/репозитория", test_sample_path).replace(
            "точный уникальный фрагмент старого кода", "точный уникальный фрагмент"
        )
        return "\n".join([
            f"{developer} Напиши надёжные unit-тесты для целевого кода, строго повторяя стиль, фреймворки и конвенции соседних тестов из контекста.",
            "",
            PROMPT_OUTPUT_MARKER,
            "- Проверяй реальное поведение: happy path, граничные случаи, ошибки и переходы состояния. Не пиши тавтологичные тесты ради покрытия.",
            "- Не меняй продакшен-код без явной просьбы.",
            "- Выдай ТОЛЬКО файлы тестов внутри ОДНОГО markdown-блока ```text (или ````text, если внутри кода есть ```):",
            "  - Для нового тестового файла:",
            write_test_ex,
            "  - Для дополнения существующего теста:",
            patch_test_ex,
            "",
            PROTOCOL_REQUEST_INSTRUCTIONS,
        ])

    # audit
    return "\n".join([
        f"{developer} Проведи аудит безопасности, производительности и надёжности кода ниже.",
        "",
        PROMPT_OUTPUT_MARKER,
        f"- НЕ комментируй форматирование, отступы, порядок импортов и вкусовщину (это проверяет {lint_name}).",
        "- Confidence Gate: указывай проблему ТОЛЬКО если уверен (80%+) и есть конкретный сценарий отказа/утечки/просадки.",
        "- Фокус:",
        *audit_focus,
        "- Формат: #N [CRITICAL|HIGH|MEDIUM] path:symbol + сценарий отказа и краткое решение.",
        '- Патчи НЕ пиши до команды "fix ..." (по ней выдай только FILE:/SEARCH/REPLACE внутри одного блока ```text или ````text, если внутри есть ```).',
        "",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])


def _extract_logs_count(raw_args: list[str]) -> tuple[list[str], bool, int]:
    """Handle optional integer argument after --logs without swallowing directory paths."""
    cleaned: list[str] = []
    include_logs = False
    logs_count = 15
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--logs":
            include_logs = True
            if i + 1 < len(raw_args) and raw_args[i + 1].isdigit():
                logs_count = int(raw_args[i + 1])
                i += 1
        elif a.startswith("--logs="):
            include_logs = True
            val = a.split("=", 1)[1]
            if not val.isdigit():
                raise ValueError(f"Некорректное значение --logs: {val}")
            logs_count = int(val)
        else:
            cleaned.append(a)
        i += 1
    return cleaned, include_logs, logs_count


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-ctx",
        description="Pack repository context via repomix with mode prompts and secret checks",
    )
    p.add_argument("-t", "--task", default="", help="Task/question appended at the end")
    p.add_argument("--compress", action="store_true", help="Force Tree-sitter compression (repomix --compress)")
    p.add_argument("--full", action="store_true", help="Disable compression (full file contents)")
    p.add_argument(
        "--fast",
        action="store_true",
        help="For plan mode: generate .ai/current-task.md immediately without Q&A",
    )
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument(
        "--last",
        action="store_true",
        help="Select files from the last commit (HEAD) plus paired tests",
    )
    p.add_argument("--diff", action="store_true", help="Include working tree git diff")
    p.add_argument("--line-numbers", action="store_true", help="Show line numbers in packed files")
    p.add_argument("--doc", action="append", default=[], dest="doc_libs", help="Fetch docs via ctx7 CLI (repeatable)")
    p.add_argument("--doc-query", default="", help="Custom query for --doc")
    p.add_argument("--tree", action="store_true", help="Show token count tree (threshold 100) and exit")
    p.add_argument("--init-prompts", action="store_true", help="Dump built-in prompts into ~/.ai/prompts/")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags packed code")
    p.add_argument("--no-prompt", action="store_true", help="Pack context without mode instructions")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("targets", nargs="*", help="[map|plan|code|test|audit] [paths...]")
    return p


def _collect_files_for_sha(
    repo_root: Path, paths: list[str], limit: int = 30, ignore_pattern: str = ""
) -> list[str]:
    resolved_root = repo_root.resolve()
    collected: list[str] = []
    for raw in paths:
        p = Path(raw)
        cand = p if p.is_absolute() else (Path.cwd() / p)
        if cand.is_file():
            try:
                collected.append(cand.resolve().relative_to(resolved_root).as_posix())
            except ValueError:
                pass
        elif cand.is_dir():
            try:
                cand_resolved = cand.resolve()
                rel_dir = cand_resolved.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            tracked = (
                git_ls_files(repo_root, ["--" if rel_dir == "." else rel_dir])
                if rel_dir != "."
                else git_ls_files(repo_root)
            )
            if tracked:
                for tf in tracked:
                    if not is_ignored_repo_path(tf, ignore_pattern):
                        collected.append(tf)
                        if len(collected) > limit:
                            return collected
            else:
                for sub_rel in walk_repo_files(cand_resolved):
                    full_rel = sub_rel if rel_dir == "." else f"{rel_dir}/{sub_rel}"
                    if not is_ignored_repo_path(full_rel, ignore_pattern):
                        collected.append(full_rel)
                        if len(collected) > limit:
                            return collected
        if len(collected) > limit:
            return collected
    return list(dict.fromkeys(collected))


def _strip_repomix_preamble(packed: str, *, compressed: bool = False) -> str:
    """Drop verbose repomix summary/notes boilerplate and single-file directory trees."""
    dir_m = re.search(r"(?m)^# Directory Structure[ \t]*$", packed)
    files_m = re.search(r"(?m)^# Files[ \t]*$", packed)

    cleaned = packed
    if dir_m and (not files_m or dir_m.start() < files_m.start()):
        cleaned = packed[dir_m.start():]
    elif files_m:
        cleaned = packed[files_m.start():]

    ds_re = re.compile(
        r"^# Directory Structure[ \t]*\n(`{3,})[^\n]*\n(.*?)\n\1[ \t]*\n+",
        re.DOTALL,
    )
    ds_m = ds_re.match(cleaned)
    if ds_m:
        entries = [ln for ln in ds_m.group(2).splitlines() if ln.strip()]
        if len(entries) <= 1:
            cleaned = cleaned[ds_m.end():]

    cleaned = cleaned.strip("\n")
    if compressed and "⋮----" in cleaned:
        cleaned = "> Код сжат (⋮---- = скрытое тело). Для полного файла: READ: путь\n\n" + cleaned
    return cleaned


def _add_candidate(
    resolved_root: Path,
    raw_rel: str,
    candidates: list[str],
    ignore_pattern: str,
) -> bool:
    resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return False
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if not target.is_file() or is_ignored_repo_path(rel, ignore_pattern) or rel in candidates:
        return False
    candidates.append(rel)
    return True


def _find_paired_tests(
    repo_root: Path,
    rel_path: str,
    ignore_pattern: str = "",
) -> list[str]:
    resolved_root = repo_root.resolve()
    norm = rel_path.replace("\\", "/")
    p_rel = Path(norm)
    paired: list[Path] = []

    if norm.endswith(".py"):
        if (
            p_rel.name == "__init__.py"
            or p_rel.name.startswith("test_")
            or norm.startswith("tests/")
            or "/tests/" in norm
        ):
            return []
        tests_dir = resolved_root / "tests"
        if not tests_dir.is_dir() or tests_dir.is_symlink():
            return []
        stem = p_rel.stem
        paired = sorted(tests_dir.glob(f"**/test_{stem}.py"))
    elif norm.endswith(".kt"):
        if (
            norm.startswith(("src/test/", "src/androidTest/"))
            or "/src/test/" in norm
            or "/src/androidTest/" in norm
            or p_rel.stem.endswith(("Test", "Tests"))
        ):
            return []
        stem = p_rel.stem
        mod_root = find_module_root(resolved_root, norm)
        paired = list(mod_root.glob(f"src/test/**/{stem}Test*.kt"))
        if not paired:
            paired = list(resolved_root.glob(f"**/src/test/**/{stem}Test*.kt"))
        paired.sort(
            key=lambda p: (
                0 if p.name == f"{stem}Test.kt" else (1 if p.name == f"{stem}Tests.kt" else 2),
                p.as_posix(),
            )
        )

    result: list[str] = []
    for cand in paired:
        try:
            raw_rel = cand.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        cand_rel = posix_rel.as_posix()
        if not target.is_file() or is_ignored_repo_path(cand_rel, ignore_pattern):
            continue
        if cand_rel not in result:
            result.append(cand_rel)
    return result


_MAX_SCAN_FILE_BYTES = 512_000
_CODE_SUFFIXES = frozenset({".py", ".kt", ".kts", ".java"})
_BACKTICK_SPAN_RE = re.compile(r"`([^`\r\n]+)`")
_FENCED_BLOCK_RE = re.compile(r"(?ms)^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\1[ \t]*$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,}$")
_DOTTED_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_NON_SYMBOL_EXTS = frozenset({
    ".cfg",
    ".css",
    ".csv",
    ".go",
    ".gradle",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".kt",
    ".kts",
    ".log",
    ".md",
    ".properties",
    ".py",
    ".pyi",
    ".rs",
    ".rst",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
})
_IDENT_STOPWORDS = frozenset({
    "android",
    "audit",
    "code",
    "content",
    "crlf",
    "end",
    "eof",
    "false",
    "file",
    "fzf",
    "generic",
    "git",
    "glob",
    "grep",
    "head",
    "json",
    "kotlin",
    "map",
    "none",
    "null",
    "plan",
    "pytest",
    "python",
    "read",
    "replace",
    "repomix",
    "request",
    "ruff",
    "search",
    "sig",
    "stdlib",
    "test",
    "true",
    "tty",
    "utf",
    "write",
})
_KT_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)(?:\s+as\s+\w+)?\s*;?\s*$")
_GRADLE_SDK_PATTERNS = {
    "minSdk": re.compile(r"\bminSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
    "compileSdk": re.compile(r"\bcompileSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
    "targetSdk": re.compile(r"\btargetSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
}
_GRADLE_KOTLIN_PATTERNS = (
    re.compile(r'kotlin\(\s*"[^"]+"\s*\)\s*version\s*"([^"]+)"'),
    re.compile(r'id\(\s*"org\.jetbrains\.kotlin\.[^"]+"\s*\)\s*version\s*"([^"]+)"'),
    re.compile(r'org\.jetbrains\.kotlin:[^:\s"\']+:([0-9][0-9A-Za-z.+-]*)'),
)
_DEP_NAME_SPLIT_RE = re.compile(r"[\s\[<>=!~;@]")


def _collect_paired_tests(
    repo_root: Path,
    rel_paths: list[str] | tuple[str, ...],
    ignore_pattern: str = "",
) -> list[str]:
    result: list[str] = []
    seen = set(rel_paths)
    for rel in rel_paths:
        for test_rel in _find_paired_tests(repo_root, rel, ignore_pattern):
            if test_rel not in seen:
                seen.add(test_rel)
                result.append(test_rel)
    return result


def _extract_backtick_identifiers(text: str, *, limit: int = 15) -> list[str]:
    if not text:
        return []
    stripped_text = _FENCED_BLOCK_RE.sub("", text)
    found: dict[str, None] = {}

    def add_ident(raw: str) -> None:
        if len(found) >= limit:
            return
        if not _IDENT_RE.match(raw):
            return
        if raw.lower() in _IDENT_STOPWORDS:
            return
        found[raw] = None

    for m in _BACKTICK_SPAN_RE.finditer(stripped_text):
        token = m.group(1).strip()
        if not token or any(ch.isspace() for ch in token):
            continue
        if token.startswith("-") or "/" in token or "\\" in token or ":" in token:
            continue
        token = token.removesuffix("()")
        if not token:
            continue
        if _DOTTED_IDENT_RE.match(token):
            if Path(token).suffix.lower() in _NON_SYMBOL_EXTS:
                continue
            parts = token.split(".")
            for part in parts[-2:]:
                add_ident(part)
        else:
            add_ident(token)
        if len(found) >= limit:
            break
    return list(found)


def _read_code_file_safe(repo_root: Path, raw_rel: str, ignore_pattern: str) -> tuple[Path, str, str] | None:
    resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return None
    try:
        if not target.is_file() or target.stat().st_size > _MAX_SCAN_FILE_BYTES:
            return None
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return target, rel, content


def _resolve_py_module_path(resolved_root: Path, base_dir: Path, parts: list[str]) -> str | None:
    if not parts:
        return None
    candidates: list[Path] = [
        base_dir.joinpath(*parts).with_suffix(".py"),
        base_dir.joinpath(*parts, "__init__.py"),
    ]
    for cand in candidates:
        try:
            rel = cand.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if res is not None and res[0].is_file():
            return res[1].as_posix()
    return None


def _resolve_1hop_dependencies(
    repo_root: Path,
    source_rels: list[str],
    ignore_pattern: str = "",
    *,
    max_deps: int = 8,
) -> list[str]:
    resolved_root = repo_root.resolve()
    source_set = set(source_rels)
    deps: dict[str, None] = {}
    py_bases = [resolved_root / "src", resolved_root]

    def add_dep(rel: str | None) -> None:
        if not rel or rel in source_set or rel in deps or len(deps) >= max_deps:
            return
        if is_ignored_repo_path(rel, ignore_pattern):
            return
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if res is not None and res[0].is_file():
            deps[res[1].as_posix()] = None

    for src_rel in source_rels:
        if len(deps) >= max_deps:
            break
        loaded = _read_code_file_safe(resolved_root, src_rel, ignore_pattern)
        if loaded is None:
            continue
        target, norm_rel, content = loaded
        suffix = target.suffix.lower()

        if suffix == ".py":
            try:
                tree = ast.parse(content)
            except (SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if len(deps) >= max_deps:
                    break
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = [p for p in alias.name.split(".") if p]
                        for base in py_bases:
                            hit = _resolve_py_module_path(resolved_root, base, parts)
                            if hit:
                                add_dep(hit)
                                break
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = [p for p in node.module.split(".") if p] if node.module else []
                    if node.level > 0:
                        rel_base = target.parent
                        for _ in range(node.level - 1):
                            rel_base = rel_base.parent
                        if not rel_base.is_relative_to(resolved_root):
                            continue
                        bases = [rel_base]
                    else:
                        bases = py_bases
                    for base in bases:
                        found_sub = False
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            sub_hit = _resolve_py_module_path(
                                resolved_root, base, [*mod_parts, alias.name]
                            )
                            if sub_hit:
                                add_dep(sub_hit)
                                found_sub = True
                        if mod_parts and not found_sub:
                            mod_hit = _resolve_py_module_path(resolved_root, base, mod_parts)
                            if mod_hit:
                                add_dep(mod_hit)
                        if found_sub or (mod_parts and _resolve_py_module_path(resolved_root, base, mod_parts)):
                            break
        elif suffix in (".kt", ".java"):
            mod_root = find_module_root(resolved_root, norm_rel)
            search_roots = [
                mod_root / "src" / "main" / "kotlin",
                mod_root / "src" / "main" / "java",
                resolved_root / "src" / "main" / "kotlin",
                resolved_root / "src" / "main" / "java",
            ]
            for line in content.splitlines():
                if len(deps) >= max_deps:
                    break
                im = _KT_IMPORT_RE.match(line)
                if not im:
                    continue
                parts = im.group(1).split(".")
                if len(parts) < 2 or parts[-1] == "*":
                    continue
                for sroot in search_roots:
                    for ext in (".kt", ".java"):
                        cand = sroot.joinpath(*parts).with_suffix(ext)
                        try:
                            cand_rel = cand.relative_to(resolved_root).as_posix()
                        except ValueError:
                            continue
                        if cand.is_file():
                            add_dep(cand_rel)
                            break
    return list(deps)


def _format_py_node_sig(lines: list[str], node: ast.stmt) -> str:
    start = max(0, node.lineno - 1)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        end = (node.body[0].lineno - 1) if node.body else node.lineno
        if end > start:
            header = [ln.strip() for ln in lines[start : min(end, start + 8)] if ln.strip()]
            joined = " ".join(header)
            if not joined.endswith(":"):
                joined += ":"
            sig = f"{joined} ..."
        else:
            sig = lines[start].strip() if start < len(lines) else ""
    else:
        sig = lines[start].strip() if start < len(lines) else ""
    return sig[:160] + "..." if len(sig) > 160 else sig


def _collect_py_defs(content: str) -> dict[str, tuple[int, str]]:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return {}
    lines = content.splitlines()
    defs: dict[str, tuple[int, str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.setdefault(node.name, (node.lineno, _format_py_node_sig(lines, node)))
        elif isinstance(node, ast.ClassDef):
            defs.setdefault(node.name, (node.lineno, _format_py_node_sig(lines, node)))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.setdefault(item.name, (item.lineno, _format_py_node_sig(lines, item)))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defs.setdefault(node.target.id, (node.lineno, _format_py_node_sig(lines, node)))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    defs.setdefault(tgt.id, (node.lineno, _format_py_node_sig(lines, node)))
    return defs


def _collect_kt_defs(content: str, wanted: set[str]) -> dict[str, tuple[int, str]]:
    defs: dict[str, tuple[int, str]] = {}
    decl_re = re.compile(
        r"^\s*(?:(?:public|internal|private|protected|open|abstract|sealed|data|value|enum|"
        r"annotation|override|suspend|inline|operator|infix|const|static|final)\s+)*"
        r"(?:class|interface|object|fun|val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    )
    for lineno, line in enumerate(content.splitlines(), start=1):
        m = decl_re.match(line)
        if not m:
            continue
        name = m.group(1)
        if name not in wanted or name in defs:
            continue
        sig = line.strip()
        if "{" in sig:
            sig = sig[: sig.index("{")].rstrip() + " { ... }"
        defs[name] = (lineno, sig[:160] + "..." if len(sig) > 160 else sig)
    return defs


def _is_test_rel_path(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    name = Path(norm).name
    return (
        norm.startswith(("tests/", "src/test/", "src/androidTest/"))
        or "/tests/" in norm
        or "/src/test/" in norm
        or "/src/androidTest/" in norm
        or name.startswith("test_")
        or Path(norm).stem.endswith(("Test", "Tests"))
    )


def _sig_contains_symbol(sig_text: str, symbol: str) -> bool:
    return bool(
        re.search(rf"(?m)\b(?:def|class|fun|interface|object|val|var)\s+{re.escape(symbol)}\b", sig_text)
        or re.search(rf"(?m)^{re.escape(symbol)}\s*:", sig_text)
    )


def _build_step_context_block(
    repo_root: Path,
    source_rels: list[str],
    step_text: str,
    *,
    ignore_pattern: str = "",
    git_root: Path | None = None,
    max_deps: int = 8,
    max_symbol_hits: int = 12,
) -> str:
    resolved_root = repo_root.resolve()
    deps = _resolve_1hop_dependencies(
        resolved_root,
        source_rels,
        ignore_pattern=ignore_pattern,
        max_deps=max_deps,
    )

    dep_sections: list[str] = []
    dep_sigs: dict[str, str] = {}
    for dep_rel in deps:
        res = safe_resolve_repo_path(resolved_root, dep_rel, reject_symlinks=True)
        if res is None:
            continue
        dep_path, posix_rel = res
        norm_dep = posix_rel.as_posix()
        sig = extract_signatures(dep_path, max_lines=35)
        if not sig:
            continue
        dep_sigs[norm_dep] = sig
        lang = lang_for_path(dep_path)
        dep_sections.append(f"#### `{norm_dep}` (1-hop)\n{code_fence(sig, lang)}")

    identifiers = _extract_backtick_identifiers(step_text)
    symbol_lines: list[str] = []
    if identifiers:
        defined_in_sources: set[str] = set()
        id_set = set(identifiers)
        for src_rel in source_rels:
            loaded = _read_code_file_safe(resolved_root, src_rel, ignore_pattern)
            if loaded is None:
                continue
            src_path, _, src_content = loaded
            if src_path.suffix.lower() == ".py":
                defined_in_sources.update(_collect_py_defs(src_content).keys() & id_set)
            elif src_path.suffix.lower() in (".kt", ".kts", ".java"):
                defined_in_sources.update(_collect_kt_defs(src_content, id_set).keys())

        remaining = [
            sym
            for sym in identifiers
            if sym not in defined_in_sources
            and not any(_sig_contains_symbol(sig, sym) for sig in dep_sigs.values())
        ]
        if remaining:
            pool = git_ls_files(git_root) if git_root else walk_repo_files(resolved_root)
            source_set = set(source_rels)
            dep_set = set(deps)
            ordered_files: list[str] = []
            for cand in deps:
                if cand not in source_set and Path(cand).suffix.lower() in _CODE_SUFFIXES:
                    ordered_files.append(cand)
            prod_files: list[str] = []
            test_files: list[str] = []
            for rel in pool:
                if rel in source_set or rel in dep_set:
                    continue
                if Path(rel).suffix.lower() not in _CODE_SUFFIXES:
                    continue
                if is_ignored_repo_path(rel, ignore_pattern):
                    continue
                if _is_test_rel_path(rel):
                    test_files.append(rel)
                else:
                    prod_files.append(rel)
            ordered_files.extend(prod_files)
            ordered_files.extend(test_files)

            remaining_set = set(remaining)
            hits_by_sym: dict[str, list[tuple[str, int, str]]] = {}
            scanned = 0
            for rel in ordered_files:
                if scanned >= 150 or not remaining_set:
                    break
                loaded = _read_code_file_safe(resolved_root, rel, ignore_pattern)
                if loaded is None:
                    continue
                scanned += 1
                fpath, norm_rel, content = loaded
                if not any(sym in content for sym in remaining_set):
                    continue
                suffix = fpath.suffix.lower()
                if suffix == ".py":
                    file_defs = _collect_py_defs(content)
                elif suffix in (".kt", ".kts", ".java"):
                    file_defs = _collect_kt_defs(content, remaining_set)
                else:
                    continue
                for sym in list(remaining_set):
                    if sym not in file_defs:
                        continue
                    lineno, sig = file_defs[sym]
                    hits_by_sym.setdefault(sym, []).append((norm_rel, lineno, sig))
                    if len(hits_by_sym[sym]) >= 2:
                        remaining_set.discard(sym)

            for sym in remaining:
                for norm_rel, lineno, sig in hits_by_sym.get(sym, []):
                    symbol_lines.append(f"- `{sym}` (`{norm_rel}:{lineno}`): `{sig}`")
                    if len(symbol_lines) >= max_symbol_hits:
                        break
                if len(symbol_lines) >= max_symbol_hits:
                    break

    if not dep_sections and not symbol_lines:
        return ""
    parts = ["### Зависимости и символы активного шага"]
    parts.extend(dep_sections)
    if symbol_lines:
        parts.append("#### Символы из активного шага\n" + "\n".join(symbol_lines))
    return "\n\n".join(parts)


def _dep_pkg_name(raw_dep: str) -> str:
    return _DEP_NAME_SPLIT_RE.split(raw_dep.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _build_python_meta(repo_root: Path) -> str:
    resolved = safe_resolve_repo_path(repo_root, "pyproject.toml", reject_symlinks=True)
    if resolved is None or not resolved[0].is_file():
        return ""
    try:
        data = tomllib.loads(resolved[0].read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return ""

    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
    parts: list[str] = []

    req_py = project.get("requires-python")
    if isinstance(req_py, str) and req_py.strip():
        parts.append(f"requires-python {req_py.strip()}")

    if "dependencies" in project and isinstance(project["dependencies"], list):
        deps = [str(d).strip() for d in project["dependencies"] if str(d).strip()]
        if not deps:
            parts.append("deps: none")
        else:
            shown = ", ".join(deps[:6])
            extra = f", +{len(deps) - 6}" if len(deps) > 6 else ""
            parts.append(f"deps: {shown}{extra}")

    all_dep_names: set[str] = set()
    if isinstance(project.get("dependencies"), list):
        all_dep_names.update(_dep_pkg_name(str(d)) for d in project["dependencies"])
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group in opt_deps.values():
            if isinstance(group, list):
                all_dep_names.update(_dep_pkg_name(str(d)) for d in group)

    tools: list[str] = []
    if isinstance(tool.get("pytest"), dict) or "pytest" in all_dep_names:
        tools.append("pytest")
    ruff_cfg = tool.get("ruff")
    if isinstance(ruff_cfg, dict):
        opts: list[str] = []
        if isinstance(ruff_cfg.get("line-length"), int) and not isinstance(ruff_cfg.get("line-length"), bool):
            opts.append(f"line-length={ruff_cfg['line-length']}")
        if isinstance(ruff_cfg.get("target-version"), str) and ruff_cfg["target-version"].strip():
            opts.append(f"target-version={ruff_cfg['target-version'].strip()}")
        tools.append(f"ruff ({', '.join(opts)})" if opts else "ruff")
    elif "ruff" in all_dep_names:
        tools.append("ruff")
    if tools:
        parts.append(f"tools: {', '.join(tools)}")

    return f"Проект (python): {' | '.join(parts)}" if parts else ""


def _build_android_meta(repo_root: Path, ignore_pattern: str = "") -> str:
    resolved_root = repo_root.resolve()
    values: dict[str, str] = {}

    catalog_res = safe_resolve_repo_path(resolved_root, "gradle/libs.versions.toml", reject_symlinks=True)
    catalog_versions: dict[str, str] = {}
    if catalog_res is not None and catalog_res[0].is_file():
        try:
            cat_data = tomllib.loads(catalog_res[0].read_text(encoding="utf-8"))
            raw_versions = cat_data.get("versions")
            if isinstance(raw_versions, dict):
                for k, v in raw_versions.items():
                    if isinstance(v, (str, int)) and not isinstance(v, bool):
                        norm_k = str(k).lower().replace("-", "").replace("_", "")
                        catalog_versions[norm_k] = str(v).strip()
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            pass

    gradle_rels: list[str] = ["app/build.gradle.kts", "build.gradle.kts"]
    for child in sorted(resolved_root.iterdir()) if resolved_root.is_dir() else []:
        if len(gradle_rels) >= 7:
            break
        if child.is_dir() and not child.is_symlink() and child.name not in ("app", "build", ".gradle"):
            cand_rel = f"{child.name}/build.gradle.kts"
            if not is_ignored_repo_path(cand_rel, ignore_pattern):
                gradle_rels.append(cand_rel)

    for rel in gradle_rels:
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if res is None or not res[0].is_file():
            continue
        try:
            content = res[0].read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for key, pattern in _GRADLE_SDK_PATTERNS.items():
            if key not in values:
                m = pattern.search(content)
                if m:
                    values[key] = m.group(1)
        if "kotlin" not in values:
            for kpat in _GRADLE_KOTLIN_PATTERNS:
                km = kpat.search(content)
                if km:
                    values["kotlin"] = km.group(1)
                    break

    for key in ("minSdk", "compileSdk", "targetSdk", "kotlin"):
        norm_k = key.lower()
        if key not in values and catalog_versions.get(norm_k):
            values[key] = catalog_versions[norm_k]

    ordered = [f"{k}={values[k]}" for k in ("minSdk", "compileSdk", "targetSdk", "kotlin") if k in values]
    return f"Проект (android): {' | '.join(ordered)}" if ordered else ""


def _build_project_meta(repo_root: Path, stack: StackKind, ignore_pattern: str = "") -> str:
    if stack == "python":
        return _build_python_meta(repo_root)
    if stack == "android":
        return _build_android_meta(repo_root, ignore_pattern=ignore_pattern)
    return ""


def _infer_lazy_paths(
    repo_root: Path,
    ignore_pattern: str,
    limit: int = 12,
    *,
    use_git: bool = True,
    use_task: bool = True,
) -> tuple[list[str], str]:
    resolved_root = repo_root.resolve()
    candidates: list[str] = []
    sources: list[str] = []

    plan = load_task_plan(resolved_root) if use_task else None
    if plan is not None and not plan.is_completed:
        task_source_text = (
            plan.active_step.raw_text
            if plan.has_checklist and plan.active_step is not None
            else plan.raw_text
        )
        step_paths = extract_step_paths(
            task_source_text,
            resolved_root,
            ignore_pattern=ignore_pattern,
        )
        task_added = False
        for rel in step_paths.existing:
            if rel not in candidates:
                candidates.append(rel)
                task_added = True
                if len(candidates) >= limit:
                    break
        if task_added:
            sources.append("current-task.md")

    if use_git and len(candidates) < limit:
        dirty_raw = run_git(resolved_root, ["diff", "--relative", "--name-only"])
        cached_raw = run_git(resolved_root, ["diff", "--cached", "--relative", "--name-only"])
        dirty_added = False
        for raw_f in [*dirty_raw.splitlines(), *cached_raw.splitlines()]:
            if _add_candidate(resolved_root, raw_f, candidates, ignore_pattern):
                dirty_added = True
                if len(candidates) >= limit:
                    break
        if dirty_added:
            sources.append("git diff")

    if use_git and len(candidates) < limit:
        untracked_raw = run_git(
            resolved_root,
            ["ls-files", "--others", "--exclude-standard"],
            timeout=10,
        )
        untracked_added = False
        for raw_f in untracked_raw.splitlines():
            if _add_candidate(resolved_root, raw_f, candidates, ignore_pattern):
                untracked_added = True
                if len(candidates) >= limit:
                    break
        if untracked_added:
            sources.append("untracked")

    if use_git and not candidates:
        recent_raw = run_git(
            resolved_root,
            ["log", "-n", "10", "--relative", "--name-only", "--pretty=format:"],
        )
        for raw_f in recent_raw.splitlines():
            if _add_candidate(resolved_root, raw_f, candidates, ignore_pattern) and len(candidates) >= limit:
                break
        if candidates:
            sources.append("git log")

    if candidates and len(candidates) < limit:
        for test_rel in _collect_paired_tests(resolved_root, candidates, ignore_pattern):
            if test_rel not in candidates:
                candidates.append(test_rel)
                if len(candidates) >= limit:
                    break

    return candidates[:limit], "+".join(sources)


def _collect_last_commit_paths(repo_root: Path, ignore_pattern: str) -> list[str]:
    resolved_root = repo_root.resolve()
    raw = run_git(
        resolved_root,
        ["log", "-n", "1", "-m", "--first-parent", "--relative", "--name-only", "--pretty=format:", "HEAD"],
        timeout=10,
    )
    if not raw:
        return []
    files: list[str] = []
    for line in raw.splitlines():
        _add_candidate(resolved_root, line, files, ignore_pattern)
    for rel in list(files):
        for test_rel in _find_paired_tests(resolved_root, rel, ignore_pattern):
            if test_rel not in files:
                files.append(test_rel)
    return files


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not raw_args:
        parser.print_help()
        return 0

    try:
        cleaned_args, include_logs, logs_count = _extract_logs_count(raw_args)
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2

    args = parser.parse_intermixed_args(cleaned_args)
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    git_root = find_repo_root(require_git=True)
    repo_root = git_root or Path.cwd().resolve()
    stack = detect_stack(repo_root)

    if args.init_prompts:
        pdir = Path.home() / ".ai" / "prompts"
        pdir.mkdir(parents=True, exist_ok=True)
        for m in MODES:
            dest = pdir / f"{m}.md"
            if dest.exists():
                print(f"ℹ️  Пропускаю (уже существует): {dest}")
            else:
                dest.write_text(builtin_prompt(m, stack) + "\n", encoding="utf-8")
                print(f"✅ Создан: {dest}")
        return 0

    mode = ""
    paths = list(args.targets)
    if paths and paths[0] in MODES:
        mode = paths.pop(0)

    if not args.tree and not mode:
        print("❌ Укажите режим: map | plan | code | test | audit (или --tree / --init-prompts).", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return 1

    repomix_bin = shutil.which("repomix")
    if args.tree and not repomix_bin:
        print(
            "❌ repomix не найден (требуется для --tree). Установите: npm install -g repomix",
            file=sys.stderr,
        )
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens_ctx

    ignore_pattern = get_repomix_ignores(stack, cfg.extra_excludes)
    task_plan: TaskPlan | None = None
    if not args.no_task and mode != "map":
        task_plan = load_task_plan(repo_root)
    active_checklist_step = (
        task_plan.active_step
        if task_plan is not None and task_plan.has_checklist and not task_plan.is_completed
        else None
    )
    auto_focused_step = False
    step_new_files: list[str] = []
    use_stdin_mode = False
    stdin_file_list: list[str] = []

    if args.last:
        if not git_root:
            print("❌ Флаг --last требует git-репозиторий.", file=sys.stderr)
            return 1
        if paths:
            print("❌ Нельзя использовать --last вместе с явными путями.", file=sys.stderr)
            return 2
        last_files = _collect_last_commit_paths(repo_root, ignore_pattern)
        if not last_files:
            print("❌ В последнем коммите (HEAD) не найдено подходящих файлов.", file=sys.stderr)
            return 1
        print(
            f"ℹ️  Файлы последнего коммита (HEAD): {', '.join(last_files)}",
            file=sys.stderr,
        )
        stdin_file_list = last_files
        use_stdin_mode = True
    elif not paths:
        if not sys.stdin.isatty():
            cwd = Path.cwd()
            resolved_root = repo_root.resolve()
            raw_stdin = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
            if not raw_stdin:
                print("⚠️  Из stdin не передано ни одного пути.", file=sys.stderr)
                return 1
            for raw_p in raw_stdin:
                p = Path(raw_p)
                if p.is_absolute():
                    try:
                        rp = p.resolve()
                        stdin_file_list.append(
                            rp.relative_to(resolved_root).as_posix()
                            if rp.is_relative_to(resolved_root)
                            else str(rp)
                        )
                    except OSError:
                        stdin_file_list.append(raw_p)
                else:
                    chosen: str | None = None
                    for cand in (cwd / p, repo_root / p):
                        try:
                            rc = cand.resolve()
                            if rc.exists():
                                chosen = (
                                    rc.relative_to(resolved_root).as_posix()
                                    if rc.is_relative_to(resolved_root)
                                    else str(rc)
                                )
                                break
                        except OSError:
                            continue
                    stdin_file_list.append(chosen if chosen is not None else raw_p)
            stdin_file_list = list(dict.fromkeys(stdin_file_list))
            use_stdin_mode = True
        elif args.tree:
            paths = ["."]
        else:
            if mode == "code" and active_checklist_step is not None and task_plan is not None:
                step_paths = extract_step_paths(
                    active_checklist_step.raw_text,
                    repo_root,
                    ignore_pattern=ignore_pattern,
                )
                step_existing = list(step_paths.existing)
                paired_tests = _collect_paired_tests(repo_root, step_existing, ignore_pattern)
                focused_files = list(dict.fromkeys([*step_existing, *paired_tests]))
                step_new_files = [p for p in step_paths.missing if p not in focused_files]
                if focused_files or step_new_files:
                    auto_focused_step = True
                    stdin_file_list = focused_files
                    use_stdin_mode = True
                    if focused_files:
                        print(
                            f"ℹ️  Автофокус шага {active_checklist_step.index}/"
                            f"{task_plan.total_steps} (current-task.md): "
                            f"{', '.join(focused_files)}",
                            file=sys.stderr,
                        )
                    if step_new_files:
                        print(
                            f"ℹ️  Новые файлы шага (WRITE): {', '.join(step_new_files)}",
                            file=sys.stderr,
                        )
            if not auto_focused_step:
                lazy_files, lazy_src = _infer_lazy_paths(
                    repo_root,
                    ignore_pattern,
                    use_git=bool(git_root),
                    use_task=not args.no_task,
                )
                if lazy_files and lazy_src and lazy_src != "git log":
                    print(
                        f"ℹ️  Автовыбор файлов ({lazy_src}): {', '.join(lazy_files)}",
                        file=sys.stderr,
                    )
                    stdin_file_list = lazy_files
                    use_stdin_mode = True
                elif shutil.which("fzf") and sys.stdin.isatty():
                    pool = git_ls_files(git_root) if git_root else walk_repo_files(repo_root)
                    prev_cwd = Path.cwd()
                    try:
                        if prev_cwd != repo_root:
                            os.chdir(repo_root)
                        picked = pick_with_fzf(
                            pool,
                            prompt=f"ai-ctx ({mode})> ",
                            multi=True,
                            preview_cmd=FZF_PREVIEW,
                            height="75%",
                        )
                    finally:
                        if Path.cwd() != prev_cwd:
                            os.chdir(prev_cwd)
                    if not picked:
                        print("ℹ️  Выбор отменён.", file=sys.stderr)
                        return 0
                    stdin_file_list = picked
                    use_stdin_mode = True
                elif lazy_files:
                    print(
                        f"ℹ️  Автовыбор файлов ({lazy_src}): {', '.join(lazy_files)}",
                        file=sys.stderr,
                    )
                    stdin_file_list = lazy_files
                    use_stdin_mode = True
                else:
                    print("❌ Не указаны пути (и fzf не установлен для интерактивного выбора).", file=sys.stderr)
                    print(f"   Пример: ai-ctx {mode} src/   или   rg -l Foo | ai-ctx {mode}", file=sys.stderr)
                    return 1

    repomix_args = ["--style", "markdown", "--ignore", ignore_pattern]

    if args.tree:
        try:
            if use_stdin_mode:
                res = subprocess.run(
                    [repomix_bin, "--stdin", *repomix_args, "--token-count-tree", "100"],
                    check=False,
                    cwd=str(repo_root),
                    input="\n".join(stdin_file_list) + "\n",
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            else:
                res = subprocess.run(
                    [repomix_bin, *repomix_args, "--token-count-tree", "100", *paths],
                    check=False,
                    stdin=subprocess.DEVNULL,
                    timeout=60,
                )
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"❌ Ошибка запуска repomix ({exc}).", file=sys.stderr)
            return 1
        return res.returncode

    do_compress = mode in ("map", "plan")
    if args.compress:
        do_compress = True
    if args.full:
        do_compress = False

    if do_compress:
        repomix_args.append("--compress")
    if args.diff:
        repomix_args.append("--include-diffs")
    if include_logs:
        repomix_args.extend(["--include-logs", "--include-logs-count", str(logs_count)])
    if args.line_numbers:
        repomix_args.append("--output-show-line-numbers")

    if not use_stdin_mode:
        for p in paths:
            if not Path(p).exists():
                print(f"❌ Путь не найден: {p}", file=sys.stderr)
                return 1

        # repomix принимает позиционно только директории.
        # Раскрываем смешанные пути (файлы + директории) в единый список файлов
        # и отдаём через --stdin.
        resolved_root = repo_root.resolve()
        expanded: list[str] = []
        for raw in paths:
            pp = Path(raw)
            cand = pp if pp.is_absolute() else (Path.cwd() / pp)
            try:
                rc = cand.resolve()
            except OSError:
                print(f"❌ Не удалось разрешить путь: {raw}", file=sys.stderr)
                return 1

            if rc.is_file():
                try:
                    expanded.append(rc.relative_to(resolved_root).as_posix())
                except ValueError:
                    expanded.append(str(rc))
            elif rc.is_dir():
                try:
                    rel_dir = rc.relative_to(resolved_root).as_posix()
                except ValueError:
                    for sub_rel in walk_repo_files(rc):
                        if not is_ignored_repo_path(sub_rel, ignore_pattern):
                            expanded.append(str(rc / sub_rel))
                    continue
                tracked = (
                    git_ls_files(repo_root, ["--", rel_dir])
                    if rel_dir != "."
                    else git_ls_files(repo_root)
                )
                if tracked:
                    expanded.extend(f for f in tracked if not is_ignored_repo_path(f, ignore_pattern))
                else:
                    for sub_rel in walk_repo_files(rc):
                        full_rel = sub_rel if rel_dir == "." else f"{rel_dir}/{sub_rel}"
                        if not is_ignored_repo_path(full_rel, ignore_pattern):
                            expanded.append(full_rel)
            else:
                print(f"❌ Путь не найден: {raw}", file=sys.stderr)
                return 1

        stdin_file_list = list(dict.fromkeys(expanded))
        if not stdin_file_list:
            print("⚠️  Не найдено ни одного файла для упаковки.", file=sys.stderr)
            return 1
        use_stdin_mode = True

    packed = ""
    if not use_stdin_mode or stdin_file_list:
        if repomix_bin:
            try:
                if use_stdin_mode:
                    rm_res = subprocess.run(
                        [repomix_bin, "--stdin", "--stdout", *repomix_args],
                        check=False,
                        cwd=str(repo_root),
                        input="\n".join(stdin_file_list) + "\n",
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=60,
                    )
                else:
                    rm_res = subprocess.run(
                        [repomix_bin, "--stdout", *repomix_args, *paths],
                        check=False,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=60,
                    )
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"❌ Ошибка запуска repomix ({exc}).", file=sys.stderr)
                return 1

            packed = rm_res.stdout.rstrip("\n")
            if rm_res.returncode != 0 or not packed:
                err = rm_res.stderr.strip()
                if err:
                    print(err, file=sys.stderr)
                print(f"❌ repomix завершился с ошибкой (код {rm_res.returncode}).", file=sys.stderr)
                return 1
            packed = _strip_repomix_preamble(packed, compressed=do_compress)
        else:
            if do_compress or args.diff or include_logs:
                print(
                    "⚠️  repomix не найден — использую встроенный форматер (без --compress/--diff/--logs).",
                    file=sys.stderr,
                )
                do_compress = False
            packed = pack_files_markdown(
                repo_root,
                stdin_file_list,
                line_numbers=args.line_numbers,
                ignore_pattern=ignore_pattern,
            )
            if not packed:
                print("❌ Не удалось упаковать файлы.", file=sys.stderr)
                return 1

    deps_block = ""
    new_files_block = ""
    if auto_focused_step and active_checklist_step is not None:
        deps_block = _build_step_context_block(
            repo_root,
            stdin_file_list,
            active_checklist_step.raw_text,
            ignore_pattern=ignore_pattern,
            git_root=git_root,
        )
        if step_new_files:
            new_lines = "\n".join(f"- `{p}`" for p in step_new_files)
            new_files_block = f"### Новые файлы шага (WRITE)\n{new_lines}"

    secret_target = "\n\n".join(part for part in (packed, deps_block) if part)
    if secret_target and not check_secrets(secret_target, allow_secrets=args.allow_secrets):
        return 2

    docs_block = ""
    if args.doc_libs:
        ctx7_bin = shutil.which("ctx7")
        if not ctx7_bin:
            print("⚠️  ctx7 не найден (npm install -g ctx7) — пропускаю --doc.", file=sys.stderr)
        else:
            q = args.doc_query or args.task or "API usage and examples"
            ctx_args = [ctx7_bin, "search", q]
            if stack == "python":
                ctx_args.extend(["--language", "Python"])
            elif stack == "android":
                ctx_args.extend(["--language", "Kotlin"])
            for lib in args.doc_libs:
                ctx_args.extend(["--library", lib])
            print(f"📚 Получаю доки через ctx7 ({' '.join(args.doc_libs)})...", file=sys.stderr)
            try:
                doc_res = subprocess.run(
                    ctx_args,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                doc_raw = doc_res.stdout.strip()
            except (subprocess.SubprocessError, OSError):
                doc_raw = ""
            if doc_raw:
                docs_block = (
                    f"### Актуальная документация (Context7: {' '.join(args.doc_libs)})\n"
                    f"{doc_raw[:6000]}"
                )
            else:
                print("⚠️  ctx7 не вернул документацию — продолжаю без неё.", file=sys.stderr)

    sha_block = ""
    if mode in ("code", "test", "audit") and not do_compress:
        if use_stdin_mode:
            sha_candidates = stdin_file_list
        else:
            sha_candidates = _collect_files_for_sha(
                repo_root, paths, limit=30, ignore_pattern=ignore_pattern
            )
        if sha_candidates:
            sha_block = format_sha_block(
                repo_root, sha_candidates, limit=30, skip_if_over_limit=True
            )

    project_meta_block = ""
    if mode == "code":
        meta_line = _build_project_meta(repo_root, stack, ignore_pattern=ignore_pattern)
        if meta_line:
            project_meta_block = f"### Метаданные проекта\n{meta_line}"

    prompt = ""
    if not args.no_prompt:
        proj_prompt = repo_root / ".ai" / "prompts" / f"{mode}.md"
        user_prompt = Path.home() / ".ai" / "prompts" / f"{mode}.md"
        if proj_prompt.is_file():
            prompt = proj_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        elif user_prompt.is_file():
            prompt = user_prompt.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        else:
            prompt = builtin_prompt(mode, stack, fast=args.fast)

    task_file_block = ""
    if not args.no_task and mode != "map":
        if mode == "code" and task_plan is not None and task_plan.has_checklist:
            rendered = render_active_step(
                task_plan,
                max_goal_chars=400,
                max_constraints_chars=600,
            )
            if rendered:
                task_file_block = f"### Текущая задача (.ai/current-task.md)\n{rendered}"
        else:
            tc = read_current_task(repo_root, errors="replace")
            if tc:
                task_file_block = f"### Текущая задача (.ai/current-task.md)\n{tc}"

    sections: list[str] = []
    if prompt:
        sections.append(prompt)
    if packed:
        sections.append(packed)
    if deps_block:
        sections.append(deps_block)
    if docs_block:
        sections.append(docs_block)
    if sha_block:
        sections.append(sha_block)
    if project_meta_block:
        sections.append(project_meta_block)
    if new_files_block:
        sections.append(new_files_block)
    if task_file_block:
        sections.append(task_file_block)
    if args.task.strip():
        sections.append(f"### Запрос\n{args.task.strip()}")

    output = "\n\n".join(sections)

    flags = [mode, "compress" if do_compress else "full"]
    if args.last:
        flags.append("last")
    elif auto_focused_step:
        flags.append("task-focus")
    elif use_stdin_mode:
        flags.append("stdin/fzf")
    if args.doc_libs:
        flags.append("docs")
    summary = f"✅ [{' | '.join(flags)}] Скопировано! Символов: {len(output)}"

    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint=f"Совет: 'ai-ctx {mode} --compress' или 'ai-ctx --tree <путь>'.",
    )


if __name__ == "__main__":
    sys.exit(main())
