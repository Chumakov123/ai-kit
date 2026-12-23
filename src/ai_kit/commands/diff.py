from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ai_kit.core.android import (
    ANDROID_DIFF_EXCLUDES,
    PYTHON_DIFF_EXCLUDES,
    is_ignored_repo_path,
)
from ai_kit.core.cli_io import emit_output
from ai_kit.core.clipboard import write_clipboard
from ai_kit.core.config import load_config, read_current_task
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    fence_for_text,
    normalize_newlines,
)
from ai_kit.core.git_repo import (
    file_sha8,
    find_module_root,
    find_repo_root,
    run_git,
    safe_resolve_repo_path,
)
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin

STD_COMPOSE_TYPES = frozenset({
    "Modifier", "String", "Int", "Long", "Float", "Double", "Boolean", "Unit", "Any",
    "Color", "Dp", "TextUnit", "TextStyle", "Shape", "Painter", "ImageVector",
    "PaddingValues", "Arrangement", "Alignment", "State", "MutableState", "Flow",
    "StateFlow", "SharedFlow", "List", "Set", "Map", "ImmutableList", "PersistentList",
    "Composable", "Function", "BoxScope", "RowScope", "ColumnScope", "Nothing",
    "Throwable", "Exception", "CoroutineScope", "SnackbarHostState", "LazyListState",
})


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 5) -> str:
    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def _detect_ast_grep(cwd: Path) -> str | None:
    if shutil.which("ast-grep"):
        return "ast-grep"
    if shutil.which("sg"):
        ver = _run_cmd(["sg", "--version"], cwd, timeout=2)
        if "ast-grep" in ver.lower():
            return "sg"
    return None


def safe_truncate_md(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, max(0, limit - 80))
    if cut <= 0:
        cut = max(0, limit - 80)
    chunk = text[:cut]
    open_fence = ""
    for ln in chunk.splitlines():
        stripped_ln = ln.strip()
        if not open_fence:
            m_fence = re.match(r"^(`{3,})([^`]*)$", stripped_ln)
            if m_fence:
                open_fence = m_fence.group(1)
        elif (
            stripped_ln.startswith(open_fence)
            and set(stripped_ln) == {"`"}
            and len(stripped_ln) >= len(open_fence)
        ):
            open_fence = ""
    if open_fence:
        chunk += f"\n{open_fence}"
    return chunk + "\n... [обрезано по бюджету контекста]"


def build_intent_block(
    repo_root: Path,
    *,
    branch: str,
    explicit_intent: str,
    base_ref: str,
) -> str:
    intent_lines: list[str] = []
    if explicit_intent:
        intent_lines.append(f"- **Заявленная цель:** {explicit_intent}")

    ticket_m = re.search(r"([A-Z]{2,10}-\d+|#\d+)", branch)
    if ticket_m:
        intent_lines.append(f"- **Тикет из ветки:** {ticket_m.group(1)}")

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
            intent_lines.append(f"- **Коммиты ветки ({resolved_base}..HEAD):** {formatted}")

    txt = read_current_task(repo_root, max_lines=15)
    if txt:
        intent_lines.append(f"- **Текущая задача (.ai/current-task.md):**\n{txt}")

    return ("### Намерение (Intent)\n" + "\n".join(intent_lines)) if intent_lines else ""


def extract_composable_param_types(diff_str: str) -> list[str]:
    lines: list[tuple[bool, str]] = []
    for raw in diff_str.splitlines():
        if raw.startswith(("---", "+++", "@@", "diff ", "index ", "-")):
            continue
        is_added = raw.startswith("+")
        lines.append((is_added, raw[1:] if raw[:1] in ("+", " ") else raw))

    cand: list[str] = []
    for i, (_, ln) in enumerate(lines):
        if "@Composable" not in ln:
            continue
        window = lines[i : min(len(lines), i + 25)]
        if not any(w[0] for w in window[:8]):
            continue
        joined = "\n".join(w[1] for w in window)
        fm = re.search(r"\bfun\s+(?:[A-Z]\w*\.)?([A-Z]\w*)\s*\(", joined)
        if not fm:
            continue
        pos = fm.end() - 1
        depth = 0
        end_pos = -1
        for j in range(pos, len(joined)):
            ch = joined[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_pos = j
                    break
        if end_pos <= pos:
            continue
        params_str = joined[pos + 1 : end_pos]
        clean_chars: list[str] = []
        b_depth = 0
        in_default = False
        for ch in params_str:
            if ch in "([{":
                b_depth += 1
            elif ch in ")]}":
                b_depth = max(0, b_depth - 1)
            elif ch == "=" and b_depth == 0:
                in_default = True
                continue
            elif ch == "," and b_depth == 0:
                in_default = False
            if not in_default:
                clean_chars.append(ch)
        clean_params = "".join(clean_chars)
        for tm in re.finditer(r"(?::|<|,|\(|->)\s*([A-Z][A-Za-z0-9_]+)", clean_params):
            t = tm.group(1)
            if t not in STD_COMPOSE_TYPES and t not in cand:
                cand.append(t)
    return cand[:4]


def _module_rel(repo_root: Path, rel_path: str) -> str:
    mr = find_module_root(repo_root, rel_path)
    return "." if mr == repo_root else str(mr.relative_to(repo_root))


def _find_kt_type_definition(
    repo_root: Path,
    type_name: str,
    touched_modules: set[str],
    sg_bin: str | None,
) -> tuple[str, int] | None:
    search_roots = [m for m in sorted(touched_modules) if m != "."]
    if "." not in search_roots:
        search_roots.append(".")

    if sg_bin:
        for kw in ("data class", "sealed interface", "sealed class", "enum class"):
            for sr in search_roots:
                out = _run_cmd(
                    [sg_bin, "run", "--lang", "kotlin", "--pattern", f"{kw} {type_name}", "--json", sr],
                    repo_root,
                    timeout=4,
                )
                if not out:
                    continue
                try:
                    hits = json.loads(out)
                    if hits:
                        h = hits[0]
                        return str(h["file"]), int(h["range"]["start"]["line"]) + 1
                except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
                    pass

    hits_raw = run_git(
        repo_root,
        [
            "grep", "-n", "-E", "-e",
            rf"\b(data class|sealed interface|sealed class|enum class)\s+{type_name}\b",
            "--", "*.kt",
        ],
    )
    if not hits_raw:
        return None
    hits = hits_raw.splitlines()
    same_mod = [h for h in hits if _module_rel(repo_root, h.split(":", 1)[0]) in touched_modules]
    chosen = same_mod[0] if same_mod else hits[0]
    fpath, lno_s = chosen.split(":", 2)[:2]
    return fpath, int(lno_s)


def _enrich_android(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> list[str]:
    changed_set = set(changed_files)
    touched_modules = {_module_rel(repo_root, f) for f in changed_files}
    sg_bin = _detect_ast_grep(repo_root) if not slim else None
    parts: list[str] = []

    needs_sdk = any(
        f.endswith((".kt", ".java", "AndroidManifest.xml", "build.gradle.kts", "build.gradle", "libs.versions.toml"))
        for f in changed_files
    )
    if needs_sdk:
        sdk_candidates = [repo_root / m / "build.gradle.kts" for m in sorted(touched_modules) if m != "."]
        sdk_candidates += [
            repo_root / "app" / "build.gradle.kts",
            repo_root / "build.gradle.kts",
            repo_root / "gradle" / "libs.versions.toml",
        ]
        seen: list[str] = []
        for gradle_cand in sdk_candidates:
            if gradle_cand.is_file():
                content = gradle_cand.read_text(encoding="utf-8", errors="ignore")
                for key in ("minSdk", "targetSdk", "compileSdk"):
                    m = re.search(rf"\b{key}\s*=?\s*(\d+|libs\.versions\.[A-Za-z0-9_.-]+)", content)
                    if m:
                        entry = f"{key}={m.group(1)}"
                        if entry not in seen:
                            seen.append(entry)
        if seen:
            parts.append("- **SDK конфиг:** " + ", ".join(seen[:6]))

    if slim:
        return parts

    if "@Composable" in diff_text:
        type_snippets: list[str] = []
        for t in extract_composable_param_types(diff_text):
            found = _find_kt_type_definition(repo_root, t, touched_modules, sg_bin)
            if not found:
                continue
            fpath, lno = found
            fp = repo_root / fpath
            if fp.is_file():
                flines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                idx = max(0, lno - 4)
                snippet = "\n".join(flines[idx : min(len(flines), lno + 12)])
                type_snippets.append(f"// {fpath}:{lno}\n{snippet}")
        if type_snippets:
            joined_snippets = "\n\n".join(type_snippets)
            fence = fence_for_text(joined_snippets)
            parts.append(
                f"**Compose State-типы из параметров:**\n{fence}kotlin\n"
                + joined_snippets
                + f"\n{fence}"
            )

    resolved_root = repo_root.resolve()
    test_notes: list[str] = []
    for f in changed_files:
        if (f.startswith("src/main/") or "/src/main/" in f) and f.endswith(".kt"):
            stem = Path(f).stem
            mod_root = find_module_root(resolved_root, f)
            candidates = [
                p for p in mod_root.glob(f"src/test/**/{stem}Test*.kt") if p.is_file() and not p.is_symlink()
            ]
            if not candidates:
                candidates = [
                    p for p in resolved_root.glob(f"**/src/test/**/{stem}Test*.kt") if p.is_file() and not p.is_symlink()
                ]
            candidates.sort(
                key=lambda p: (
                    0 if p.name == f"{stem}Test.kt" else (1 if p.name == f"{stem}Tests.kt" else 2),
                    p.as_posix(),
                )
            )
            if not candidates:
                test_notes.append(f"- `{f}`: нет `{stem}Test.kt`")
            else:
                rel_t = candidates[0].relative_to(resolved_root).as_posix()
                status = "обновлён в diff" if rel_t in changed_set else "НЕ затронут в diff"
                test_notes.append(f"- `{f}` -> `{rel_t}` ({status})")
    if test_notes:
        parts.append("**Тесты:**\n" + "\n".join(test_notes[:8]))

    if mode == "review" and not no_callers:
        sig_names: list[str] = []
        sig_re = re.compile(
            r"^[+-]\s*(?:(?:override|suspend|inline|private|internal|public|protected|open)\s+)*"
            r"fun\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(",
            re.MULTILINE,
        )
        for m in sig_re.finditer(diff_text):
            name = m.group(1)
            if name not in sig_names and not name.startswith(("on", "get", "set")) and len(name) > 4:
                sig_names.append(name)
        caller_lines: list[str] = []
        for fn in sig_names[:3]:
            hits_raw = run_git(
                repo_root,
                ["grep", "-n", "-E", "-e", rf"\b{re.escape(fn)}\s*\(", "--", "*.kt", "*.java"],
            )
            filtered: list[str] = []
            for h in hits_raw.splitlines():
                split_h = h.split(":", 2)
                if len(split_h) < 3:
                    continue
                hf, _, code = split_h
                if hf in changed_set:
                    continue
                st = code.strip()
                if st.startswith(("//", "*", "/*", "import ")) or re.search(rf"\bfun\s+{re.escape(fn)}\b", st):
                    continue
                filtered.append(h)
            filtered.sort(
                key=lambda h: 0 if _module_rel(repo_root, h.split(":", 1)[0]) in touched_modules else 1
            )
            if filtered:
                caller_lines.append(f"`{fn}` callers:\n  " + "\n  ".join(filtered[:4]))
        if caller_lines:
            joined_callers = "\n".join(caller_lines)
            fence = fence_for_text(joined_callers)
            parts.append(f"**Callers изменённых функций:**\n{fence}text\n{joined_callers}\n{fence}")

    lint_notes: list[str] = []
    if lint_cli_out:
        lint_notes.append(lint_cli_out[:1200])
    else:
        now = time.time()
        for rep in list(repo_root.glob("**/build/reports/detekt/*.xml"))[:5]:
            if now - rep.stat().st_mtime < 900:
                try:
                    tree = ET.parse(rep)
                    for fe in tree.findall(".//file"):
                        fname = fe.attrib.get("name", "").replace("\\", "/")
                        if any(fname == cf or fname.endswith("/" + cf) for cf in changed_files):
                            for err in fe.findall("error")[:4]:
                                lint_notes.append(
                                    f"[detekt] {Path(fname).name}:{err.attrib.get('line')} "
                                    f"{err.attrib.get('message')}"
                                )
                except (OSError, ET.ParseError):
                    pass
    if lint_notes:
        joined_lint = "\n".join(lint_notes[:10])
        fence = fence_for_text(joined_lint)
        parts.append(f"**Статический анализ (hints):**\n{fence}text\n{joined_lint}\n{fence}")

    return parts


def _enrich_python(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> list[str]:
    changed_set = set(changed_files)
    parts: list[str] = []

    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        txt = pyproject.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'requires-python\s*=\s*"([^"]+)"', txt)
        if m:
            parts.append(f"- **Python конфиг:** requires-python={m.group(1)}")

    if slim:
        return parts

    resolved_root = repo_root.resolve()
    tests_dir = resolved_root / "tests"
    safe_tests_dir = tests_dir.is_dir() and not tests_dir.is_symlink()
    test_notes: list[str] = []
    for f in changed_files:
        if f.endswith(".py") and not f.startswith("tests/") and Path(f).name != "__init__.py":
            stem = Path(f).stem
            candidates = (
                [
                    p for p in sorted(tests_dir.glob(f"**/test_{stem}.py")) if p.is_file() and not p.is_symlink()
                ]
                if safe_tests_dir
                else []
            )
            if not candidates:
                test_notes.append(f"- `{f}`: нет `test_{stem}.py`")
            else:
                rel_t = candidates[0].relative_to(resolved_root).as_posix()
                status = "обновлён в diff" if rel_t in changed_set else "НЕ затронут в diff"
                test_notes.append(f"- `{f}` -> `{rel_t}` ({status})")
    if test_notes:
        parts.append("**Тесты:**\n" + "\n".join(test_notes[:8]))

    if safe_tests_dir:
        test_files: list[str] = []
        for p in sorted(tests_dir.rglob("*.py")):
            if not p.is_file() or p.is_symlink() or p.name == "__init__.py" or "__pycache__" in p.parts:
                continue
            try:
                raw_rel = p.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True) is None:
                continue
            if not is_ignored_repo_path(raw_rel):
                test_files.append(raw_rel)
        if test_files:
            shown = test_files[:30]
            suffix = f" (+{len(test_files) - 30})" if len(test_files) > 30 else ""
            parts.append("**Список `tests/`:** " + ", ".join(f"`{tf}`" for tf in shown) + suffix)

    if mode == "review" and not no_callers:
        sig_names: list[str] = []
        for m in re.finditer(r"^[+-]\s*(?:async\s+)?def\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(", diff_text, re.MULTILINE):
            name = m.group(1)
            if not name.startswith("_") and name not in sig_names and len(name) > 4:
                sig_names.append(name)
        caller_lines: list[str] = []
        for fn in sig_names[:3]:
            hits_raw = run_git(repo_root, ["grep", "-n", "-E", "-e", rf"\b{re.escape(fn)}\s*\(", "--", "*.py"])
            filtered: list[str] = []
            for h in hits_raw.splitlines():
                split_h = h.split(":", 2)
                if len(split_h) < 3:
                    continue
                hf, _, code = split_h
                if hf in changed_set:
                    continue
                st = code.strip()
                if st.startswith("#") or re.search(rf"\bdef\s+{re.escape(fn)}\b", st):
                    continue
                filtered.append(h)
            if filtered:
                caller_lines.append(f"`{fn}` callers:\n  " + "\n  ".join(filtered[:4]))
        if caller_lines:
            joined_callers = "\n".join(caller_lines)
            fence = fence_for_text(joined_callers)
            parts.append(f"**Callers изменённых функций:**\n{fence}text\n{joined_callers}\n{fence}")

    if lint_cli_out:
        lint_chunk = lint_cli_out[:1200]
        fence = fence_for_text(lint_chunk)
        parts.append(f"**Статический анализ (hints):**\n{fence}text\n{lint_chunk}\n{fence}")

    return parts


def build_enrichment_block(
    repo_root: Path,
    diff_text: str,
    changed_files: list[str],
    *,
    stack: StackKind,
    slim: bool,
    no_callers: bool,
    mode: str,
    lint_cli_out: str,
) -> str:
    budget = min(7000, max(2500, len(diff_text) // 2))
    if stack == "python":
        enrich_parts = _enrich_python(
            repo_root, diff_text, changed_files, slim=slim, no_callers=no_callers, mode=mode, lint_cli_out=lint_cli_out
        )
        header = "### Обогащение (Python Context)"
    elif stack == "android":
        enrich_parts = _enrich_android(
            repo_root, diff_text, changed_files, slim=slim, no_callers=no_callers, mode=mode, lint_cli_out=lint_cli_out
        )
        header = "### Обогащение (Android Context)"
    else:
        if lint_cli_out:
            lint_chunk = lint_cli_out[:1200]
            fence = fence_for_text(lint_chunk)
            enrich_parts = [f"**Статический анализ (hints):**\n{fence}text\n{lint_chunk}\n{fence}"]
        else:
            enrich_parts = []
        header = "### Обогащение (Context)"

    if not enrich_parts:
        return ""

    assembled: list[str] = []
    used = 0
    for part in enrich_parts:
        sep_len = 2 if assembled else 0
        if used + sep_len + len(part) <= budget:
            assembled.append(part)
            used += sep_len + len(part)
        else:
            remaining = budget - used - sep_len
            if remaining > 350:
                assembled.append(safe_truncate_md(part, remaining))
            break

    return (f"{header}\n" + "\n\n".join(assembled)) if assembled else ""


def _run_lint_hints(
    repo_root: Path, stack: StackKind, changed_files: list[str] | None = None
) -> str:
    if stack == "generic":
        return ""
    if stack == "python":
        ruff_exe = resolve_venv_bin(repo_root, "ruff")
        if not ruff_exe:
            return ""
        py_targets = [
            f for f in (changed_files or []) if f.endswith(".py") and (repo_root / f).is_file()
        ]
        if changed_files is not None and not py_targets:
            return ""
        try:
            res = subprocess.run(
                [ruff_exe, "check", *(py_targets if py_targets else ["."])],
                check=False,
                cwd=repo_root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except (subprocess.SubprocessError, OSError):
            return ""
        return "\n".join(res.stdout.splitlines()[-30:]) if res.returncode != 0 else ""

    runner = find_gradle_runner(
        repo_root,
        ["detekt", "ktlintCheck", "--continue"],
        use_rtk=True,
    )
    if runner is None:
        return ""
    _, cmd = runner

    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    return "\n".join(res.stdout.splitlines()[-30:]) if res.returncode != 0 else ""


def _build_prompt(mode: str, stack: StackKind, has_intent: bool) -> str:
    if mode == "commit":
        return (
            "Напиши краткий commit message по стандарту Conventional Commits на основе этих изменений "
            "(только заголовок, и если нужно — 2-3 буллета в теле):"
        )

    if mode == "agent":
        if stack == "python":
            return (
                "Изучи текущие изменения (diff ниже — якорь; детали и определения добирай сам).\n"
                "1. Проверь всех потребителей изменённых функций/классов по репозиторию на регрессии.\n"
                "2. Проверь обработку ошибок, типы, граничные случаи и тесты.\n"
                "3. Запусти проверки через pytest / ruff и укажи конкретные file:line, если есть проблемы."
            )
        if stack == "generic":
            return (
                "Изучи текущие изменения (diff ниже — якорь; детали и определения добирай сам).\n"
                "1. Проверь всех потребителей изменённых символов по репозиторию на регрессии.\n"
                "2. Проверь обработку ошибок, граничные случаи, совместимость и тесты.\n"
                "3. Укажи конкретные file:line, если обнаружены проблемы."
            )
        return (
            "Изучи текущие изменения (diff ниже — якорь; детали и определения добирай сам).\n"
            "1. Через android studio find-usages / поиск проверь всех потребителей изменённых символов на регрессии.\n"
            "2. Проверь зависимости, minSdk, Coroutines/Lifecycle и стабильность Compose-состояния.\n"
            "3. Запусти проверки через ai-gradle / android studio analyze-file и укажи конкретные file:line, если есть проблемы."
        )

    # review
    if stack == "python":
        intro = (
            "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff). Проведи код-ревью diff ниже.\n"
            "Фокус:\n"
            "1. Логические баги, граничные случаи (пустой ввод, кодировки, Windows/CRLF, пути вне корня).\n"
            "2. Работа с subprocess, файловой системой, регулярными выражениями и утечки ресурсов.\n"
            "3. Обратная совместимость CLI-флагов и покрытие тестами.\n"
        )
    elif stack == "generic":
        intro = (
            "Ты Senior software engineer. Проведи код-ревью diff ниже.\n"
            "Фокус:\n"
            "1. Логические баги, гонки, утечки ресурсов и граничные случаи.\n"
            "2. Обработка ошибок, безопасность и обратная совместимость контрактов.\n"
            "3. Покрытие тестами и потенциальные регрессии.\n"
        )
    else:
        intro = (
            "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines). Проведи код-ревью diff ниже.\n"
            "Фокус:\n"
            "1. Логические баги, гонки (race conditions, двойные клики), потеря состояния (rotation / process death).\n"
            "2. Coroutines & Lifecycle: проглатывание CancellationException, работа на Main-потоке, сбор Flow вне lifecycle.\n"
            "3. Jetpack Compose: лишние рекомпозиции (нестабильные типы/лямбды), сайд-эффекты вне *Effect, state hoisting.\n"
            "4. Совместимость с minSdk, устаревшие API, ошибки в build.gradle.kts / libs.versions.toml / ProGuard.\n"
        )

    rules = [
        f"\n{PROMPT_OUTPUT_MARKER}",
        "- НЕ комментируй форматирование, отступы, порядок импортов и вкусовщину (это проверяет линтер).",
    ]
    if has_intent:
        rules.append(
            "- Учитывай блок «Намерение» — не предлагай откатывать изменения, которые прямо соответствуют цели задачи."
        )
    rules.extend([
        (
            "- Confidence Gate: не выдумывай [MEDIUM] придирки ради галочки. "
            + "Указывай проблему только если уверен (80%+) и есть конкретный сценарий отказа."
        ),
        "- Формат проблемы: #N [CRITICAL|HIGH|MEDIUM] file:line + сценарий отказа и краткое решение.",
        "- Если критических проблем нет, напиши об этом кратко в 1-2 строках.",
        (
            '- Патчи на этапе ревью НЕ пиши. Но если пользователь ответит "fix ..." '
            + '(например "fix 1, 2" или "fix all"), выдай ТОЛЬКО исправления для указанных пунктов '
            + "без лишнего текста строго внутри ОДНОГО markdown-блока ```text "
            + "(или ````text, если внутри патча есть ```) в формате:"
        ),
        PATCH_BLOCK_INSTRUCTIONS,
        "Для создания нового файла используй формат:",
        WRITE_BLOCK_INSTRUCTIONS,
        "(Поле [sha:...] копируй только если оно указано в «Метаданных diff».)",
        PROTOCOL_REQUEST_INSTRUCTIONS,
    ])
    return intro + "\n".join(rules)


def _parse_context_lines(context_flag: str) -> int:
    if context_flag == "-W":
        return 0
    m = re.fullmatch(r"-U(\d+)", context_flag)
    return int(m.group(1)) if m else 12


MAX_UNTRACKED_FILE_BYTES = 1 * 1024 * 1024


def _build_untracked_diff(
    repo_root: Path,
    untracked_paths: list[str],
    *,
    context_lines: int = 12,
    max_file_bytes: int = MAX_UNTRACKED_FILE_BYTES,
) -> tuple[str, list[str], list[tuple[str, int]]]:
    """Build git-compatible unified diff sections for untracked UTF-8 files without touching git index."""
    resolved_root = repo_root.resolve()
    sections: list[str] = []
    included_files: list[str] = []
    stat_items: list[tuple[str, int]] = []

    for rel in untracked_paths:
        resolved = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        posix_str = posix_rel.as_posix()
        if not target.is_file():
            continue
        try:
            if target.stat().st_size > max_file_bytes:
                continue
            with target.open("rb") as fh:
                head = fh.read(8192)
                if b"\x00" in head:
                    continue
                raw = head + fh.read(max_file_bytes - len(head) + 1)
        except OSError:
            continue
        if len(raw) > max_file_bytes:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        norm = normalize_newlines(text)
        lines = norm.splitlines(keepends=True)
        added = len(lines)

        header = [
            f"diff --git a/{posix_str} b/{posix_str}\n",
            "new file mode 100644\n",
        ]
        if not lines:
            sections.append("".join(header).rstrip("\n"))
        else:
            udiff = list(
                difflib.unified_diff(
                    [],
                    lines,
                    fromfile="/dev/null",
                    tofile=f"b/{posix_str}",
                    n=context_lines,
                )
            )
            if udiff and not udiff[-1].endswith("\n"):
                udiff[-1] += "\n\\ No newline at end of file\n"
            sections.append("".join(header + udiff).rstrip("\n"))

        included_files.append(posix_str)
        stat_items.append((posix_str, added))

    return "\n".join(sections), included_files, stat_items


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


def main(
    argv: list[str] | None = None,
    *,
    include_untracked: bool | None = None,
    force_clipboard: bool = False,
    repo_root: Path | None = None,
) -> int:
    args = build_parser().parse_args(argv)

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

    resolved_repo = repo_root.resolve() if repo_root is not None else find_repo_root(require_git=True)
    if resolved_repo is None:
        print("❌ Текущая директория не является git-репозиторием.", file=sys.stderr)
        return 1
    repo_root = resolved_repo

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)

    cwd = Path.cwd().resolve()
    revs: list[str] = []
    paths: list[str] = []
    for arg in args.targets:
        local_candidate = (cwd / arg).resolve()
        is_explicit_path = arg.startswith(("./", "../", ".\\", "..\\", "/")) or local_candidate.exists()
        if not is_explicit_path and (
            ".." in arg or run_git(repo_root, ["rev-parse", "--verify", "--quiet", f"{arg}^{{object}}"])
        ):
            revs.append(arg)
        else:
            if local_candidate.exists() or arg.startswith(("./", "../", ".\\", "..\\")):
                try:
                    paths.append(local_candidate.relative_to(repo_root).as_posix())
                    continue
                except ValueError:
                    pass
            paths.append(arg)
    if not paths:
        paths = [":/"]

    base_excludes = PYTHON_DIFF_EXCLUDES if stack == "python" else ANDROID_DIFF_EXCLUDES
    excludes = [*base_excludes, *(f":(top,exclude){pat}" for pat in cfg.extra_excludes)]
    if args.compact:
        excludes.append(":(top,exclude)PROJECT_MAP.md")

    common_diff_flags = ["-M", "-C", "--no-color", "--no-ext-diff", "--no-textconv"]
    if use_cached:
        common_diff_flags.append("--cached")

    git_diff_cmd = [
        "git", "-C", str(repo_root), "diff",
        context_flag, "--diff-algorithm=histogram",
        *common_diff_flags,
        "--src-prefix=a/", "--dst-prefix=b/",
        *revs, "--", *paths, *excludes,
    ]
    try:
        diff_res = subprocess.run(
            git_diff_cmd,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"❌ Ошибка запуска git diff: {exc}", file=sys.stderr)
        return 1
    if diff_res.returncode != 0:
        err_msg = diff_res.stderr.strip() or f"git diff завершился с кодом {diff_res.returncode}"
        print(f"❌ {err_msg}", file=sys.stderr)
        return diff_res.returncode
    diff_body = diff_res.stdout.rstrip("\n")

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
    untracked_diff_body = ""
    untracked_included: list[str] = []
    untracked_stats: list[tuple[str, int]] = []
    if use_untracked and untracked_list:
        untracked_diff_body, untracked_included, untracked_stats = _build_untracked_diff(
            repo_root,
            untracked_list,
            context_lines=_parse_context_lines(context_flag),
        )
        if untracked_diff_body:
            diff_body = f"{diff_body}\n{untracked_diff_body}" if diff_body else untracked_diff_body

    if not diff_body:
        print("⚠️ Нет отслеживаемых изменений.", file=sys.stderr)
        if untracked and not use_untracked:
            print(
                "📄 Найдены untracked файлы — используйте '-N/--untracked' или 'git add -N .' чтобы включить их в diff:",
                file=sys.stderr,
            )
            print(untracked, file=sys.stderr)
        return 1

    if not check_secrets(diff_body, allow_secrets=args.allow_secrets, git_diff=True):
        return 2

    diff_stat = run_git(repo_root, ["diff", "--stat", *common_diff_flags, *revs, "--", *paths, *excludes])
    if untracked_stats:
        stat_entries: list[str] = []
        for rel, added in untracked_stats:
            bars = "+" * min(added, 20)
            stat_entries.append(f" {rel} | {added}" + (f" {bars}" if bars else ""))
        untracked_files_n = len(untracked_stats)
        untracked_ins = sum(a for _, a in untracked_stats)
        u_label = "file" if untracked_files_n == 1 else "files"
        u_ins_label = "insertion(+)" if untracked_ins == 1 else "insertions(+)"
        u_summary = f" {untracked_files_n} new {u_label}, {untracked_ins} {u_ins_label}"
        untracked_stat_block = "\n".join(stat_entries)
        diff_stat = (
            f"{diff_stat}\n{untracked_stat_block}\n{u_summary}"
            if diff_stat
            else f"{untracked_stat_block}\n{u_summary}"
        )

    changed_raw = run_git(repo_root, ["diff", "--name-only", *common_diff_flags, *revs, "--", *paths, *excludes])
    changed_files = [f for f in changed_raw.splitlines() if f.strip()]
    for uf in untracked_included:
        if uf not in changed_files:
            changed_files.append(uf)
    branch_name = run_git(repo_root, ["branch", "--show-current"]) or "detached"

    lint_hint = _run_lint_hints(repo_root, stack, changed_files) if args.lint else ""

    intent_block = build_intent_block(
        repo_root,
        branch=branch_name,
        explicit_intent=args.intent.strip(),
        base_ref=args.base.strip(),
    )
    enrichment_block = ""
    if enrich:
        enrichment_block = build_enrichment_block(
            repo_root,
            diff_body,
            changed_files,
            stack=stack,
            slim=args.slim,
            no_callers=args.no_callers,
            mode=mode,
            lint_cli_out=lint_hint,
        )

    sha_lines: list[str] = []
    if mode in ("review", "agent") and changed_files:
        for f in changed_files[:30]:
            h = file_sha8(repo_root / f)
            if h:
                sha_lines.append(f"  - `{f}` `[sha:{h}]`")
    sha_block = ("- **Контрольные SHA (для ai-apply):**\n" + "\n".join(sha_lines)) if sha_lines else ""

    if mode != "commit" and not intent_block:
        print('ℹ️  Блок «Намерение» пуст (передайте -i "..." или создайте .ai/current-task.md).', file=sys.stderr)

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(mode, stack, bool(intent_block)))
    if enrichment_block:
        sections.append(enrichment_block)

    meta_lines = [
        "### Метаданные diff",
        f"- **Ветка:** {branch_name}",
    ]
    if revs:
        meta_lines.append(f"- **Диапазон:** {' '.join(revs)}")
    stat_fence = fence_for_text(diff_stat)
    meta_lines.append(f"- **Статистика:**\n{stat_fence}text\n{diff_stat}\n{stat_fence}")
    if sha_block:
        meta_lines.append(sha_block)
    if untracked and not use_untracked:
        untracked_fence = fence_for_text(untracked)
        meta_lines.append(f"- **Untracked файлы (не в diff):**\n{untracked_fence}text\n{untracked}\n{untracked_fence}")
    sections.append("\n".join(meta_lines))

    if intent_block:
        sections.append(intent_block)

    fence = fence_for_text(diff_body)
    sections.append(f"### Diff\n{fence}diff\n{diff_body}\n{fence}")

    if not args.no_prompt and mode == "review":
        if intent_block:
            sections.append(
                '> Напоминание: учитывай «Намерение», Confidence Gate 80%+, без вкусовщины. Патчи не пиши до команды "fix ...".'
            )
        else:
            sections.append(
                '> Напоминание: Confidence Gate 80%+, без вкусовщины. Патчи не пиши до команды "fix ...".'
            )

    output = "\n\n".join(sections)

    tags = [mode, context_flag]
    if args.slim:
        tags.append("slim")
    if args.compact:
        tags.append("compact")
    if use_untracked and untracked_included:
        tags.append("untracked")
    summary = f"✅ [{' | '.join(tags)}] Скопировано! Символов: {len(output)}"

    if force_clipboard:
        if write_clipboard(output):
            print(summary)
            rc = 0
        else:
            print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
            sys.stdout.write(output if output.endswith("\n") else output + "\n")
            rc = 0
    else:
        rc = emit_output(
            output,
            to_stdout=args.stdout,
            max_tokens=max_tokens,
            summary_line=summary,
            large_hint="Совет: 'ai-diff --compact' или '--slim', либо срез по модулю.",
        )
    if untracked and not use_untracked and not args.stdout and not force_clipboard:
        print("ℹ️  Есть untracked-файлы (указаны в контексте). Для включения в diff: ai-diff -N")
    return rc


if __name__ == "__main__":
    sys.exit(main())
