from __future__ import annotations

import difflib
import json
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.contracts import fence_for_text, normalize_newlines
from ai_kit.core.git_repo import (
    find_module_root,
    run_cmd,
    run_cmd_stdout,
    run_git,
    safe_resolve_repo_path,
)
from ai_kit.core.stack import StackKind
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin

MAX_UNTRACKED_FILE_BYTES = 1 * 1024 * 1024

STD_COMPOSE_TYPES = frozenset({
    "Modifier", "String", "Int", "Long", "Float", "Double", "Boolean", "Unit", "Any",
    "Color", "Dp", "TextUnit", "TextStyle", "Shape", "Painter", "ImageVector",
    "PaddingValues", "Arrangement", "Alignment", "State", "MutableState", "Flow",
    "StateFlow", "SharedFlow", "List", "Set", "Map", "ImmutableList", "PersistentList",
    "Composable", "Function", "BoxScope", "RowScope", "ColumnScope", "Nothing",
    "Throwable", "Exception", "CoroutineScope", "SnackbarHostState", "LazyListState",
})

_ANDROID_SDK_EXTS = (
    ".kt",
    ".java",
    "AndroidManifest.xml",
    "build.gradle.kts",
    "build.gradle",
    "libs.versions.toml",
)
_KT_TYPE_KEYWORDS = ("data class", "sealed interface", "sealed class", "enum class")
_FENCE_OPEN_RE = re.compile(r"^(`{3,})([^`]*)$")
_KT_FUN_RE = re.compile(r"\bfun\s+(?:[A-Z]\w*\.)?([A-Z]\w*)\s*\(")
_PARAM_TYPE_RE = re.compile(r"(?::|<|,|\(|->)\s*([A-Z][A-Za-z0-9_]+)")
_KT_SIG_RE = re.compile(
    r"^[+-]\s*(?:(?:override|suspend|inline|private|internal|public|protected|open)\s+)*"
    r"fun\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(",
    re.MULTILINE,
)
_PY_SIG_RE = re.compile(
    r"^[+-]\s*(?:async\s+)?def\s+([a-zA-Z_][A-Za-z0-9_]{2,})\s*\(",
    re.MULTILINE,
)
_SDK_VALUE_RE = {
    key: re.compile(rf"\b{key}\s*=?\s*(\d+|libs\.versions\.[A-Za-z0-9_.-]+)")
    for key in ("minSdk", "targetSdk", "compileSdk")
}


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
            m_fence = _FENCE_OPEN_RE.match(stripped_ln)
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
    return chunk + "\n... [truncated to fit context budget]"


def _format_fenced_section(title: str, lang: str, body: str) -> str:
    fence = fence_for_text(body)
    return f"{title}\n{fence}{lang}\n{body}\n{fence}"


def _format_lint_section(lint_notes: list[str] | str) -> str:
    if isinstance(lint_notes, str):
        chunk = lint_notes[:1200]
        return _format_fenced_section("**Static analysis (hints):**", "text", chunk) if chunk else ""
    if not lint_notes:
        return ""
    return _format_fenced_section(
        "**Static analysis (hints):**",
        "text",
        "\n".join(lint_notes[:10]),
    )


def _detect_ast_grep(cwd: Path) -> str | None:
    if shutil.which("ast-grep"):
        return "ast-grep"
    if shutil.which("sg"):
        ver = run_cmd_stdout(["sg", "--version"], cwd, timeout=2)
        if "ast-grep" in ver.lower():
            return "sg"
    return None


def _module_rel(repo_root: Path, rel_path: str) -> str:
    mr = find_module_root(repo_root, rel_path)
    return "." if mr == repo_root else str(mr.relative_to(repo_root))


def _collect_diff_context_lines(diff_str: str) -> list[tuple[bool, str]]:
    lines: list[tuple[bool, str]] = []
    for raw in diff_str.splitlines():
        if raw.startswith(("---", "+++", "@@", "diff ", "index ", "-")):
            continue
        is_added = raw.startswith("+")
        lines.append((is_added, raw[1:] if raw[:1] in ("+", " ") else raw))
    return lines


def _extract_fun_params(joined: str) -> str | None:
    fm = _KT_FUN_RE.search(joined)
    if not fm:
        return None
    pos = fm.end() - 1
    depth = 0
    for j in range(pos, len(joined)):
        ch = joined[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return joined[pos + 1 : j]
    return None


def _strip_param_defaults(params_str: str) -> str:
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
    return "".join(clean_chars)


def _extract_window_param_types(window: list[tuple[bool, str]], cand: list[str]) -> None:
    if not any(added for added, _ in window[:8]):
        return
    params_str = _extract_fun_params("\n".join(text for _, text in window))
    if params_str is None:
        return
    clean_params = _strip_param_defaults(params_str)
    for tm in _PARAM_TYPE_RE.finditer(clean_params):
        type_name = tm.group(1)
        if type_name not in STD_COMPOSE_TYPES and type_name not in cand:
            cand.append(type_name)


def extract_composable_param_types(diff_str: str) -> list[str]:
    lines = _collect_diff_context_lines(diff_str)
    cand: list[str] = []
    for i, (_, ln) in enumerate(lines):
        if "@Composable" not in ln:
            continue
        _extract_window_param_types(lines[i : min(len(lines), i + 25)], cand)
    return cand[:4]


def _run_ast_grep_type(
    repo_root: Path,
    sg_bin: str,
    kw: str,
    type_name: str,
    search_root: str,
) -> tuple[str, int] | None:
    out = run_cmd_stdout(
        [sg_bin, "run", "--lang", "kotlin", "--pattern", f"{kw} {type_name}", "--json", search_root],
        repo_root,
        timeout=4,
    )
    if not out:
        return None
    try:
        hits = json.loads(out)
        if hits:
            hit = hits[0]
            return str(hit["file"]), int(hit["range"]["start"]["line"]) + 1
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
        return None
    return None


def _find_kt_type_with_ast_grep(
    repo_root: Path,
    type_name: str,
    search_roots: list[str],
    sg_bin: str,
) -> tuple[str, int] | None:
    for kw in _KT_TYPE_KEYWORDS:
        for sr in search_roots:
            found = _run_ast_grep_type(repo_root, sg_bin, kw, type_name, sr)
            if found is not None:
                return found
    return None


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
        found = _find_kt_type_with_ast_grep(repo_root, type_name, search_roots, sg_bin)
        if found is not None:
            return found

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


def _format_paired_test_note(
    rel_file: str,
    candidates: list[Path],
    resolved_root: Path,
    changed_set: set[str],
    missing_name: str,
) -> str:
    if not candidates:
        return f"- `{rel_file}`: missing `{missing_name}`"
    rel_t = candidates[0].relative_to(resolved_root).as_posix()
    status = "updated in diff" if rel_t in changed_set else "not touched in diff"
    return f"- `{rel_file}` -> `{rel_t}` ({status})"


def _extract_sig_names(
    diff_text: str,
    pattern: re.Pattern[str],
    *,
    skip_private: bool = False,
    skip_prefixes: tuple[str, ...] = (),
) -> list[str]:
    sig_names: list[str] = []
    for m in pattern.finditer(diff_text):
        name = m.group(1)
        if len(name) <= 4 or name in sig_names:
            continue
        if skip_private and name.startswith("_"):
            continue
        if skip_prefixes and name.startswith(skip_prefixes):
            continue
        sig_names.append(name)
    return sig_names[:3]


def _filter_caller_hits(
    hits_raw: str,
    changed_set: set[str],
    *,
    skip_prefixes: tuple[str, ...],
    decl_pattern: re.Pattern[str],
    sort_key: Callable[[str], int] | None = None,
) -> list[str]:
    filtered: list[str] = []
    for hit in hits_raw.splitlines():
        split_h = hit.split(":", 2)
        if len(split_h) < 3:
            continue
        hf, _, code = split_h
        if hf in changed_set:
            continue
        st = code.strip()
        if st.startswith(skip_prefixes) or decl_pattern.search(st):
            continue
        filtered.append(hit)
    if sort_key is not None:
        filtered.sort(key=sort_key)
    return filtered[:4]


def _collect_callers_section(
    repo_root: Path,
    diff_text: str,
    changed_set: set[str],
    *,
    sig_pattern: re.Pattern[str],
    globs: tuple[str, ...],
    skip_prefixes: tuple[str, ...],
    decl_tmpl: str,
    skip_private: bool = False,
    skip_sig_prefixes: tuple[str, ...] = (),
    sort_key: Callable[[str], int] | None = None,
) -> str:
    sig_names = _extract_sig_names(
        diff_text,
        sig_pattern,
        skip_private=skip_private,
        skip_prefixes=skip_sig_prefixes,
    )
    caller_lines: list[str] = []
    for fn in sig_names:
        hits_raw = run_git(
            repo_root,
            ["grep", "-n", "-E", "-e", rf"\b{re.escape(fn)}\s*\(", "--", *globs],
        )
        filtered = _filter_caller_hits(
            hits_raw,
            changed_set,
            skip_prefixes=skip_prefixes,
            decl_pattern=re.compile(decl_tmpl.format(fn=re.escape(fn))),
            sort_key=sort_key,
        )
        if filtered:
            caller_lines.append(f"`{fn}` callers:\n  " + "\n  ".join(filtered))
    if not caller_lines:
        return ""
    return _format_fenced_section(
        "**Callers of modified functions:**",
        "text",
        "\n".join(caller_lines),
    )


def _read_sdk_entries(content: str, seen: list[str]) -> None:
    for key, pattern in _SDK_VALUE_RE.items():
        m = pattern.search(content)
        if not m:
            continue
        entry = f"{key}={m.group(1)}"
        if entry not in seen:
            seen.append(entry)


def _collect_android_sdk_config(
    repo_root: Path,
    changed_files: list[str],
    touched_modules: set[str],
) -> str:
    if not any(f.endswith(_ANDROID_SDK_EXTS) for f in changed_files):
        return ""
    sdk_candidates = [repo_root / m / "build.gradle.kts" for m in sorted(touched_modules) if m != "."]
    sdk_candidates += [
        repo_root / "app" / "build.gradle.kts",
        repo_root / "build.gradle.kts",
        repo_root / "gradle" / "libs.versions.toml",
    ]
    seen: list[str] = []
    for gradle_cand in sdk_candidates:
        if gradle_cand.is_file():
            _read_sdk_entries(gradle_cand.read_text(encoding="utf-8", errors="ignore"), seen)
    return ("- **SDK config:** " + ", ".join(seen[:6])) if seen else ""


def _collect_compose_state_section(
    repo_root: Path,
    diff_text: str,
    touched_modules: set[str],
    sg_bin: str | None,
) -> str:
    if "@Composable" not in diff_text:
        return ""
    type_snippets: list[str] = []
    for type_name in extract_composable_param_types(diff_text):
        found = _find_kt_type_definition(repo_root, type_name, touched_modules, sg_bin)
        if not found:
            continue
        fpath, lno = found
        fp = repo_root / fpath
        if not fp.is_file():
            continue
        flines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        idx = max(0, lno - 4)
        snippet = "\n".join(flines[idx : min(len(flines), lno + 12)])
        type_snippets.append(f"// {fpath}:{lno}\n{snippet}")
    if not type_snippets:
        return ""
    return _format_fenced_section(
        "**Compose state types from parameters:**",
        "kotlin",
        "\n\n".join(type_snippets),
    )


def _find_android_test_candidates(resolved_root: Path, rel_file: str) -> list[Path]:
    stem = Path(rel_file).stem
    mod_root = find_module_root(resolved_root, rel_file)
    candidates = [
        p for p in mod_root.glob(f"src/test/**/{stem}Test*.kt") if p.is_file() and not p.is_symlink()
    ]
    if not candidates:
        candidates = [
            p
            for p in resolved_root.glob(f"**/src/test/**/{stem}Test*.kt")
            if p.is_file() and not p.is_symlink()
        ]
    candidates.sort(
        key=lambda p: (
            0 if p.name == f"{stem}Test.kt" else (1 if p.name == f"{stem}Tests.kt" else 2),
            p.as_posix(),
        )
    )
    return candidates


def _collect_android_test_notes(
    resolved_root: Path,
    changed_files: list[str],
    changed_set: set[str],
) -> str:
    test_notes: list[str] = []
    for rel_file in changed_files:
        if not ((rel_file.startswith("src/main/") or "/src/main/" in rel_file) and rel_file.endswith(".kt")):
            continue
        stem = Path(rel_file).stem
        candidates = _find_android_test_candidates(resolved_root, rel_file)
        test_notes.append(
            _format_paired_test_note(rel_file, candidates, resolved_root, changed_set, f"{stem}Test.kt")
        )
    return ("**Tests:**\n" + "\n".join(test_notes[:8])) if test_notes else ""


def _parse_detekt_report(rep: Path, changed_files: list[str]) -> list[str]:
    notes: list[str] = []
    try:
        tree = ET.parse(rep)
    except (OSError, ET.ParseError):
        return notes
    for fe in tree.findall(".//file"):
        fname = fe.attrib.get("name", "").replace("\\", "/")
        if not any(fname == cf or fname.endswith("/" + cf) for cf in changed_files):
            continue
        for err in fe.findall("error")[:4]:
            notes.append(
                f"[detekt] {Path(fname).name}:{err.attrib.get('line')} {err.attrib.get('message')}"
            )
    return notes


def _collect_detekt_hints(repo_root: Path, changed_files: list[str]) -> list[str]:
    now = time.time()
    lint_notes: list[str] = []
    for rep in list(repo_root.glob("**/build/reports/detekt/*.xml"))[:5]:
        try:
            is_fresh = now - rep.stat().st_mtime < 900
        except OSError:
            continue
        if is_fresh:
            lint_notes.extend(_parse_detekt_report(rep, changed_files))
    return lint_notes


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
    parts: list[str] = []

    sdk_entry = _collect_android_sdk_config(repo_root, changed_files, touched_modules)
    if sdk_entry:
        parts.append(sdk_entry)
    if slim:
        return parts

    sg_bin = _detect_ast_grep(repo_root)
    compose_sec = _collect_compose_state_section(repo_root, diff_text, touched_modules, sg_bin)
    if compose_sec:
        parts.append(compose_sec)

    test_sec = _collect_android_test_notes(repo_root.resolve(), changed_files, changed_set)
    if test_sec:
        parts.append(test_sec)

    if mode == "review" and not no_callers:
        callers_sec = _collect_callers_section(
            repo_root,
            diff_text,
            changed_set,
            sig_pattern=_KT_SIG_RE,
            globs=("*.kt", "*.java"),
            skip_prefixes=("//", "*", "/*", "import "),
            decl_tmpl=r"\bfun\s+{fn}\b",
            skip_sig_prefixes=("on", "get", "set"),
            sort_key=lambda h: 0 if _module_rel(repo_root, h.split(":", 1)[0]) in touched_modules else 1,
        )
        if callers_sec:
            parts.append(callers_sec)

    lint_notes: list[str] | str = lint_cli_out[:1200] if lint_cli_out else _collect_detekt_hints(repo_root, changed_files)
    lint_sec = _format_lint_section(lint_notes)
    if lint_sec:
        parts.append(lint_sec)
    return parts


def _collect_python_test_notes(
    resolved_root: Path,
    tests_dir: Path,
    safe_tests_dir: bool,
    changed_files: list[str],
    changed_set: set[str],
) -> str:
    test_notes: list[str] = []
    for rel_file in changed_files:
        if not (rel_file.endswith(".py") and not rel_file.startswith("tests/") and Path(rel_file).name != "__init__.py"):
            continue
        stem = Path(rel_file).stem
        candidates = (
            [p for p in sorted(tests_dir.glob(f"**/test_{stem}.py")) if p.is_file() and not p.is_symlink()]
            if safe_tests_dir
            else []
        )
        test_notes.append(
            _format_paired_test_note(rel_file, candidates, resolved_root, changed_set, f"test_{stem}.py")
        )
    return ("**Tests:**\n" + "\n".join(test_notes[:8])) if test_notes else ""


def _collect_python_tests_list(resolved_root: Path, tests_dir: Path) -> str:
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
    if not test_files:
        return ""
    shown = test_files[:30]
    suffix = f" (+{len(test_files) - 30})" if len(test_files) > 30 else ""
    return "**Tests list (`tests/`):** " + ", ".join(f"`{tf}`" for tf in shown) + suffix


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
            parts.append(f"- **Python config:** requires-python={m.group(1)}")
    if slim:
        return parts

    resolved_root = repo_root.resolve()
    tests_dir = resolved_root / "tests"
    safe_tests_dir = tests_dir.is_dir() and not tests_dir.is_symlink()

    test_sec = _collect_python_test_notes(
        resolved_root, tests_dir, safe_tests_dir, changed_files, changed_set
    )
    if test_sec:
        parts.append(test_sec)

    if safe_tests_dir:
        tests_list = _collect_python_tests_list(resolved_root, tests_dir)
        if tests_list:
            parts.append(tests_list)

    if mode == "review" and not no_callers:
        callers_sec = _collect_callers_section(
            repo_root,
            diff_text,
            changed_set,
            sig_pattern=_PY_SIG_RE,
            globs=("*.py",),
            skip_prefixes=("#",),
            decl_tmpl=r"\bdef\s+{fn}\b",
            skip_private=True,
        )
        if callers_sec:
            parts.append(callers_sec)

    lint_sec = _format_lint_section(lint_cli_out)
    if lint_sec:
        parts.append(lint_sec)
    return parts


def _assemble_budget_parts(header: str, enrich_parts: list[str], budget: int) -> str:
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
            repo_root,
            diff_text,
            changed_files,
            slim=slim,
            no_callers=no_callers,
            mode=mode,
            lint_cli_out=lint_cli_out,
        )
        header = "### Enrichment (Python Context)"
    elif stack == "android":
        enrich_parts = _enrich_android(
            repo_root,
            diff_text,
            changed_files,
            slim=slim,
            no_callers=no_callers,
            mode=mode,
            lint_cli_out=lint_cli_out,
        )
        header = "### Enrichment (Android Context)"
    else:
        lint_sec = _format_lint_section(lint_cli_out)
        enrich_parts = [lint_sec] if lint_sec else []
        header = "### Enrichment (Context)"

    if not enrich_parts:
        return ""
    return _assemble_budget_parts(header, enrich_parts, budget)


def _run_python_lint_hints(repo_root: Path, changed_files: list[str] | None) -> str:
    ruff_exe = resolve_venv_bin(repo_root, "ruff")
    if not ruff_exe:
        return ""
    py_targets = [f for f in (changed_files or []) if f.endswith(".py") and (repo_root / f).is_file()]
    if changed_files is not None and not py_targets:
        return ""
    res = run_cmd(
        [ruff_exe, "check", *(py_targets if py_targets else ["."])],
        cwd=repo_root,
        timeout=60,
        merge_stderr=True,
    )
    if res is None or res.returncode == 0:
        return ""
    return "\n".join(res.stdout.splitlines()[-30:])


def _run_android_lint_hints(repo_root: Path) -> str:
    runner = find_gradle_runner(
        repo_root,
        ["detekt", "ktlintCheck", "--continue"],
        use_rtk=True,
    )
    if runner is None:
        return ""
    _, cmd = runner
    res = run_cmd(cmd, cwd=repo_root, timeout=120, merge_stderr=True)
    if res is None or res.returncode == 0:
        return ""
    return "\n".join(res.stdout.splitlines()[-30:])


def _run_lint_hints(
    repo_root: Path,
    stack: StackKind,
    changed_files: list[str] | None = None,
) -> str:
    if stack == "generic":
        return ""
    if stack == "python":
        return _run_python_lint_hints(repo_root, changed_files)
    return _run_android_lint_hints(repo_root)


def _read_untracked_text(
    resolved_root: Path,
    rel: str,
    max_file_bytes: int,
) -> tuple[str, str] | None:
    resolved = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    if not target.is_file():
        return None
    try:
        if target.stat().st_size > max_file_bytes:
            return None
        with target.open("rb") as fh:
            head = fh.read(8192)
            if b"\x00" in head:
                return None
            raw = head + fh.read(max_file_bytes - len(head) + 1)
    except OSError:
        return None
    if len(raw) > max_file_bytes:
        return None
    try:
        return posix_rel.as_posix(), raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _format_untracked_section(posix_str: str, text: str, context_lines: int) -> tuple[str, int]:
    norm = normalize_newlines(text)
    lines = norm.splitlines(keepends=True)
    header = [
        f"diff --git a/{posix_str} b/{posix_str}\n",
        "new file mode 100644\n",
    ]
    if not lines:
        return "".join(header).rstrip("\n"), 0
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
    return "".join(header + udiff).rstrip("\n"), len(lines)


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
        item = _read_untracked_text(resolved_root, rel, max_file_bytes)
        if item is None:
            continue
        posix_str, text = item
        section, added = _format_untracked_section(posix_str, text, context_lines)
        sections.append(section)
        included_files.append(posix_str)
        stat_items.append((posix_str, added))

    return "\n".join(sections), included_files, stat_items
