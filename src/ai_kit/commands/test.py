from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output, pick_with_fzf
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    WRITE_BLOCK_INSTRUCTIONS,
)
from ai_kit.core.git_repo import file_sha8, find_module_root, find_repo_root, git_ls_files, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

FZF_PREVIEW = 'bat --style=numbers --color=always --line-range :120 {} 2>/dev/null || sed -n "1,120p" {}'

ROLE_SUFFIXES = (
    "RepositoryImpl", "Repository", "Repo", "ViewModel", "UseCase", "Interactor",
    "Mapper", "Validator", "Reducer", "Store", "Manager", "Handler", "Controller",
    "Parser", "Serializer", "DataSource", "Service", "Client", "Factory", "Helper",
    "Screen", "Fragment", "Activity", "Adapter", "Delegate",
)

KT_STACK_MARKERS = (
    ("JUnit5", r"junit-jupiter|useJUnitPlatform"),
    ("JUnit4", r"junit:junit|libs\.junit\b|libs\.junit4"),
    ("MockK", r"mockk"),
    ("Mockito", r"mockito"),
    ("Turbine", r"turbine"),
    ("coroutines-test", r"kotlinx-coroutines-test|coroutines\.test"),
    ("Truth", r"com\.google\.truth|truth"),
    ("AssertJ", r"assertj"),
    ("Kotest", r"kotest"),
    ("Robolectric", r"robolectric"),
    ("Compose UI Test", r"ui-test-junit4"),
    ("kotlin.test", r"kotlin-test|kotlin\.test"),
)

PY_STACK_MARKERS = (
    ("pytest", r"\bpytest\b"),
    ("pytest-asyncio", r"pytest-asyncio"),
    ("pytest-mock", r"pytest-mock"),
    ("unittest", r"\bunittest\b"),
    ("hypothesis", r"\bhypothesis\b"),
    ("httpx", r"\bhttpx\b"),
    ("respx", r"\brespx\b"),
    ("ruff", r"\bruff\b"),
    ("mypy", r"\bmypy\b"),
)

KT_SYS_SKIP = (
    "android.", "androidx.", "java.", "javax.", "kotlin.", "kotlinx.",
    "dagger.", "hilt.", "org.koin.", "com.google.", "okhttp3.", "retrofit2.", "coil.",
)


@dataclass(slots=True)
class TestAnalysis:
    lang: Literal["python", "kotlin"]
    target: str
    module: str
    existing_test: str | None
    existing_test_sha: str
    expected_test_path: str
    sample_test: str | None
    role: str | None
    stack: list[str]
    helpers: list[str]
    dep_files: list[str]
    dep_snippets: str
    verify_cmd: str
    diff_note: str


def _is_python_test_path(rel: str) -> bool:
    p = Path(rel)
    parts = p.parts
    if any(part in ("tests", "test") for part in parts):
        return True
    name = p.name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _is_python_source_file(rel: str) -> bool:
    p = Path(rel)
    if p.suffix != ".py":
        return False
    if p.name in ("__init__.py", "setup.py", "conftest.py"):
        return False
    return not _is_python_test_path(rel)


def _is_kotlin_main_file(rel: str) -> bool:
    return rel.endswith((".kt", ".java")) and any(
        s in f"/{rel}" for s in ("/src/main/", "/src/commonMain/", "/src/androidMain/")
    )


def _all_repo_source_files(repo_root: Path, stack: StackKind) -> list[str]:
    if stack == "python":
        files = git_ls_files(repo_root, ["*.py"])
        if not files:
            files = [
                p.relative_to(repo_root).as_posix()
                for p in repo_root.rglob("*.py")
                if not any(part in (".git", ".venv", "venv", "__pycache__", "build", "dist") for part in p.parts)
            ]
        return sorted(files)

    files = git_ls_files(repo_root, ["*.kt", "*.java"])
    if not files:
        files = [
            p.relative_to(repo_root).as_posix()
            for p in repo_root.rglob("*")
            if p.suffix in (".kt", ".java") and not any(part in (".git", "build", ".gradle") for part in p.parts)
        ]
    return sorted(files)


def _pick_changed_target(repo_root: Path, stack: StackKind) -> str | None:
    diff_raw = run_git(repo_root, ["diff", "--name-only"])
    cached_raw = run_git(repo_root, ["diff", "--cached", "--name-only"])
    changed = list(dict.fromkeys([*diff_raw.splitlines(), *cached_raw.splitlines()]))

    if stack == "python":
        candidates = [f for f in changed if _is_python_source_file(f)]
        all_pool = [f for f in _all_repo_source_files(repo_root, "python") if _is_python_source_file(f)]
        hint = "ai-test apply"
    else:
        candidates = [f for f in changed if f.endswith(".kt") and _is_kotlin_main_file(f)]
        all_pool = [f for f in _all_repo_source_files(repo_root, "android") if f.endswith(".kt") and _is_kotlin_main_file(f)]
        hint = "ai-test AuthViewModel"

    if candidates:
        if len(candidates) == 1:
            print(f"ℹ️  Автовыбор изменённого файла: {candidates[0]}", file=sys.stderr)
            return candidates[0]
        picked = pick_with_fzf(candidates, prompt="ai-test (изменённые)> ", preview_cmd=FZF_PREVIEW, height="60%")
        if picked:
            return picked[0]
        if sys.stdin.isatty():
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return None
        print(f"ℹ️  Найдено {len(candidates)} изменённых файлов, беру первый: {candidates[0]}", file=sys.stderr)
        return candidates[0]

    if all_pool and sys.stdin.isatty():
        picked = pick_with_fzf(all_pool, prompt="ai-test> ", preview_cmd=FZF_PREVIEW, height="75%")
        if picked:
            return picked[0]
        print("ℹ️  Выбор отменён.", file=sys.stderr)
        return None

    print(f"❌ Укажите класс, модуль или путь: {hint}", file=sys.stderr)
    return None


def resolve_target(query: str, repo_root: Path, stack: StackKind) -> tuple[str | None, int]:
    """Return (relative_path, exit_code)."""
    q = query.strip()
    cand_path = Path(q)
    if cand_path.exists():
        p = cand_path.resolve()
        if p.is_file() and p.is_relative_to(repo_root):
            return p.relative_to(repo_root).as_posix(), 0

    lang_is_py = stack == "python" or q.endswith(".py")
    if q.endswith((".kt", ".java")):
        lang_is_py = False

    if lang_is_py:
        all_py = _all_repo_source_files(repo_root, "python")
        main_files = [f for f in all_py if _is_python_source_file(f)]
        q_stem = Path(q).stem if q.endswith(".py") else q
        stripped = False
        if q_stem.startswith("test_") and len(q_stem) > 5:
            q_stem = q_stem[5:]
            stripped = True
        elif q_stem.endswith("_test") and len(q_stem) > 5:
            q_stem = q_stem[:-5]
            stripped = True
    else:
        all_jvm = _all_repo_source_files(repo_root, "android")
        main_files = [f for f in all_jvm if _is_kotlin_main_file(f)]
        q_stem = Path(q).stem if q.endswith((".kt", ".java")) else q
        stripped = False
        for suf in ("Tests", "Test"):
            if q_stem.endswith(suf) and len(q_stem) > len(suf) + 1:
                q_stem = q_stem[: -len(suf)]
                stripped = True
                break

    exact = [f for f in main_files if Path(f).stem.lower() == q_stem.lower()]
    matches = exact
    if not matches:
        matches = [
            f for f in main_files
            if q.lower().replace("\\", "/") in f.lower() or Path(f).stem.lower().endswith(q_stem.lower())
        ]
    if not matches:
        matches = [f for f in main_files if q_stem.lower() in Path(f).stem.lower()]

    if len(matches) == 1:
        if stripped:
            print(f"ℹ️  Распознал имя теста — беру исходник: {matches[0]}", file=sys.stderr)
        return matches[0], 0

    if len(matches) > 1:
        picked = pick_with_fzf(matches[:25], prompt="Уточните файл> ", preview_cmd=FZF_PREVIEW, height="60%")
        if picked:
            return picked[0], 0
        if sys.stdin.isatty():
            print("ℹ️  Выбор отменён.", file=sys.stderr)
            return None, 0
        print("⚠️  Найдено несколько совпадений — укажите точный путь:", file=sys.stderr)
        for m in matches[:20]:
            print(f"  {m}", file=sys.stderr)
        return None, 1

    scope = "проекте" if lang_is_py else "src/(main|commonMain|androidMain)"
    print(f"❌ Не удалось найти исходный файл для '{query}' в {scope}.", file=sys.stderr)
    return None, 1


def extract_kotlin_signatures(file_path: Path, max_lines: int = 38) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[str] = []
    in_multiline_comment = False
    in_header_params = False
    paren_depth = 0
    brace_depth = 0

    for ln in raw:
        st = ln.strip()
        if in_multiline_comment:
            if "*/" in st:
                in_multiline_comment = False
            continue
        if st.startswith("/*"):
            if "*/" not in st:
                in_multiline_comment = True
            continue
        if not st or st.startswith(("//", "import ")):
            continue
        if st.startswith("package "):
            out.append(st)
            continue

        is_type_decl = bool(re.match(
            r"^(?:(?:public|internal|open|abstract|sealed|data|value|enum|annotation|fun)\s+)*"
            r"(?:class|interface|object)\s+[A-Z]",
            st,
        ))
        is_member = (brace_depth <= 1) and not re.match(r"^(?:private|protected)\b", st) and bool(re.match(
            r"^(?:(?:override|suspend|inline|operator|infix|open|abstract|internal|public|const)\s+)*"
            r"(?:fun|val|var)\s+",
            st,
        ))
        is_enum_entry = (
            brace_depth == 1
            and bool(re.match(r"^[A-Z][A-Z0-9_]*\s*[,(;]?", st))
            and any("enum class" in x for x in out)
        )

        if in_header_params:
            out.append(ln.rstrip())
            paren_depth += st.count("(") - st.count(")")
            brace_depth += st.count("{") - st.count("}")
            if paren_depth <= 0:
                in_header_params = False
        elif is_type_decl or is_member or is_enum_entry:
            clean_ln = ln.rstrip()
            if re.search(r"\bfun\s+", st) and "{" in clean_ln:
                clean_ln = clean_ln[: clean_ln.index("{")].rstrip() + " { ... }"
            elif re.search(r"\bfun\s+", st) and "=" in clean_ln and "->" not in clean_ln.split("=", 1)[1][:10]:
                clean_ln = clean_ln[: clean_ln.index("=")].rstrip() + " = ..."
            out.append(clean_ln)
            if "(" in st and st.count("(") > st.count(")"):
                in_header_params = True
                paren_depth = st.count("(") - st.count(")")
            brace_depth += st.count("{") - st.count("}")
        else:
            brace_depth += st.count("{") - st.count("}")
            brace_depth = max(brace_depth, 0)

        if len(out) >= max_lines:
            out.append("// ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_parts: list[str] = []
    posonly = list(node.args.posonlyargs)
    regular = list(node.args.args)
    all_pos = posonly + regular
    defaults_offset = len(all_pos) - len(node.args.defaults)

    for idx, arg in enumerate(all_pos):
        s = arg.arg
        if arg.annotation is not None:
            s += f": {ast.unparse(arg.annotation)}"
        d_idx = idx - defaults_offset
        if d_idx >= 0:
            s += f" = {ast.unparse(node.args.defaults[d_idx])}"
        args_parts.append(s)
        if posonly and idx == len(posonly) - 1:
            args_parts.append("/")

    if node.args.vararg is not None:
        va = "*" + node.args.vararg.arg
        if node.args.vararg.annotation is not None:
            va += f": {ast.unparse(node.args.vararg.annotation)}"
        args_parts.append(va)
    elif node.args.kwonlyargs:
        args_parts.append("*")

    for kw, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
        ks = kw.arg
        if kw.annotation is not None:
            ks += f": {ast.unparse(kw.annotation)}"
        if kw_def is not None:
            ks += f" = {ast.unparse(kw_def)}"
        args_parts.append(ks)

    if node.args.kwarg is not None:
        ka = "**" + node.args.kwarg.arg
        if node.args.kwarg.annotation is not None:
            ka += f": {ast.unparse(node.args.kwarg.annotation)}"
        args_parts.append(ka)

    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    decs = [f"{indent}@{ast.unparse(d)}" for d in node.decorator_list]
    sig = f"{indent}{prefix}{node.name}({', '.join(args_parts)}){ret}: ..."
    return "\n".join([*decs, sig]) if decs else sig


def extract_python_signatures(file_path: Path, max_lines: int = 45) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return "\n".join(raw.splitlines()[:max_lines])

    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                out.append(_format_py_func_sig(node))
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                out.append(f"@{ast.unparse(dec)}")
            bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
            out.append(f"class {node.name}{bases}:")
            body_added = False
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    ann = ast.unparse(item.annotation)
                    val = f" = {ast.unparse(item.value)}" if item.value is not None else ""
                    out.append(f"    {item.target.id}: {ann}{val}")
                    body_added = True
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name in ("__init__", "__call__")
                ):
                    out.append(_format_py_func_sig(item, indent="    "))
                    body_added = True
            if not body_added:
                out.append("    ...")
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and not node.target.id.startswith("_")
        ):
            out.append(f"{node.target.id}: {ast.unparse(node.annotation)} = ...")

        if len(out) >= max_lines:
            out = out[:max_lines]
            out.append("# ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


def _analyze_python(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str,
    no_deps: bool,
    max_deps: int,
) -> TestAnalysis:
    target_path = repo_root / target_rel
    target_text = target_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    target_stem = target_path.stem

    all_py = _all_repo_source_files(repo_root, "python")
    all_tests = [f for f in all_py if _is_python_test_path(f) and Path(f).name != "conftest.py"]

    prefix_count = sum(1 for f in all_tests if Path(f).name.startswith("test_"))
    suffix_count = sum(1 for f in all_tests if Path(f).name.endswith("_test.py"))
    use_suffix = suffix_count > prefix_count

    existing_test: str | None = None
    for cand_name in (f"test_{target_stem}.py", f"{target_stem}_test.py"):
        hits = [f for f in all_tests if Path(f).name == cand_name]
        if hits:
            existing_test = hits[0]
            break

    test_fname = f"{target_stem}_test.py" if use_suffix else f"test_{target_stem}.py"
    expected_test_path = f"tests/{test_fname}"

    sample_test: str | None = None
    if sample_override:
        sp = Path(sample_override).resolve()
        if sp.is_file() and sp.is_relative_to(repo_root):
            sample_test = sp.relative_to(repo_root).as_posix()
    elif not existing_test and all_tests:
        def score_py_test(rel: str) -> tuple[int, int]:
            try:
                n_lines = sum(1 for _ in (repo_root / rel).open("r", encoding="utf-8", errors="ignore"))
            except OSError:
                n_lines = 0
            size_score = 0 if 25 <= n_lines <= 250 else (1 if 15 <= n_lines <= 380 else 3)
            return (size_score, abs(n_lines - 90))

        pool = sorted(all_tests, key=score_py_test)
        sample_test = pool[0]

    cfg_texts: list[str] = []
    for cfg_name in ("pyproject.toml", "setup.cfg", "requirements.txt", "requirements-dev.txt"):
        cp = repo_root / cfg_name
        if cp.is_file():
            cfg_texts.append(cp.read_text(encoding="utf-8", errors="ignore"))
    combined_cfg = "\n".join(cfg_texts)
    detected_stack = [name for name, rx in PY_STACK_MARKERS if re.search(rx, combined_cfg, re.IGNORECASE)]
    if not detected_stack:
        detected_stack = ["pytest"]

    helpers = [f for f in all_py if Path(f).name == "conftest.py"][:2]

    dep_files: list[str] = []
    dep_snippets_list: list[str] = []
    if not no_deps and max_deps > 0:
        mod_map: dict[str, str] = {}
        for f in all_py:
            if f == target_rel:
                continue
            p = Path(f)
            parts = list(p.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            mod_map[".".join(parts)] = f
            if parts[0] == "src" and len(parts) > 1:
                mod_map[".".join(parts[1:])] = f

        cand_deps: list[str] = []

        def add_py_dep(rel_f: str | None) -> None:
            if rel_f and rel_f != target_rel and rel_f not in cand_deps:
                cand_deps.append(rel_f)

        try:
            tree = ast.parse(target_text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        add_py_dep(mod_map.get(alias.name))
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        base_dir = Path(target_rel).parent
                        for _ in range(node.level - 1):
                            base_dir = base_dir.parent
                        if node.module:
                            mod_base = base_dir / node.module.replace(".", "/")
                            for rel_cand in (
                                mod_base.with_suffix(".py").as_posix(),
                                (mod_base / "__init__.py").as_posix(),
                            ):
                                if rel_cand in all_py:
                                    add_py_dep(rel_cand)
                            for alias in node.names:
                                sub_cand = (mod_base / f"{alias.name}.py").as_posix()
                                if sub_cand in all_py:
                                    add_py_dep(sub_cand)
                        else:
                            for alias in node.names:
                                for rel_cand in (
                                    (base_dir / f"{alias.name}.py").as_posix(),
                                    (base_dir / alias.name / "__init__.py").as_posix(),
                                ):
                                    if rel_cand in all_py:
                                        add_py_dep(rel_cand)
                    elif node.module:
                        add_py_dep(mod_map.get(node.module))
                        for alias in node.names:
                            add_py_dep(mod_map.get(f"{node.module}.{alias.name}"))
        except SyntaxError:
            pass

        dep_files = cand_deps[:max_deps]
        total_chars = 0
        for df in dep_files:
            sig = extract_python_signatures(repo_root / df)
            if not sig:
                continue
            block = f"# {df}\n{sig}"
            if total_chars + len(block) > 4500:
                break
            dep_snippets_list.append(block)
            total_chars += len(block)

    existing_sha = ""
    if existing_test:
        existing_sha = file_sha8(repo_root / existing_test) or ""

    test_target_path = existing_test or expected_test_path
    verify_cmd = f"pytest -q {test_target_path}"
    diff_out = run_git(repo_root, ["diff", "--stat", "--", target_rel])
    diff_note = diff_out.splitlines()[0].strip() if diff_out else ""

    return TestAnalysis(
        lang="python",
        target=target_rel,
        module=".",
        existing_test=existing_test,
        existing_test_sha=existing_sha,
        expected_test_path=expected_test_path,
        sample_test=sample_test,
        role=None,
        stack=detected_stack,
        helpers=helpers,
        dep_files=dep_files,
        dep_snippets="\n\n".join(dep_snippets_list),
        verify_cmd=verify_cmd,
        diff_note=diff_note,
    )


def _analyze_kotlin(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str,
    android_test: bool,
    no_deps: bool,
    max_deps: int,
) -> TestAnalysis:
    target_path = repo_root / target_rel
    target_text = target_path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    target_stem = target_path.stem

    all_files = _all_repo_source_files(repo_root, "android")
    mod_root = find_module_root(repo_root, target_rel)
    mod_rel = "." if mod_root == repo_root else mod_root.relative_to(repo_root).as_posix()

    def gradle_module_path(m_rel: str) -> str:
        return "" if m_rel == "." else ":" + m_rel.replace("/", ":")

    srcset_m = re.search(
        r"/src/(main|commonMain|androidMain)/(kotlin|java)/(.+)/[^/]+\.(?:kt|java)$",
        "/" + target_rel,
    )
    src_set = srcset_m.group(1) if srcset_m else "main"
    lang_dir = srcset_m.group(2) if srcset_m else "kotlin"
    pkg_dir = srcset_m.group(3) if srcset_m else ""
    pkg_name = pkg_dir.replace("/", ".")

    pm = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", target_text, re.MULTILINE)
    if pm:
        pkg_name = pm.group(1)

    if android_test:
        test_src_set = "androidTest"
    elif src_set == "commonMain":
        test_src_set = "commonTest"
    elif src_set == "androidMain":
        test_src_set = "androidUnitTest" if (mod_root / "src" / "androidUnitTest").exists() else "test"
    else:
        test_src_set = "test"

    test_marker = f"/src/{test_src_set}/"
    all_tests = [
        f for f in all_files
        if test_marker in f and f.endswith(".kt") and Path(f).stem.endswith(("Test", "Tests"))
    ]
    mod_tests = [f for f in all_tests if (mod_rel == "." or f.startswith(mod_rel + "/"))]

    tests_plural = sum(1 for f in mod_tests if Path(f).stem.endswith("Tests"))
    tests_single = sum(
        1 for f in mod_tests if Path(f).stem.endswith("Test") and not Path(f).stem.endswith("Tests")
    )
    suffix = "Tests" if tests_plural > tests_single else "Test"

    existing_test: str | None = None
    for cand_stem in (f"{target_stem}Test", f"{target_stem}Tests"):
        hits = [f for f in mod_tests if Path(f).stem == cand_stem] or [
            f for f in all_tests if Path(f).stem == cand_stem
        ]
        if hits:
            existing_test = hits[0]
            break

    prefix_part = (
        target_rel.split(f"/src/{src_set}/", 1)[0]
        if f"/src/{src_set}/" in target_rel
        else (mod_rel if mod_rel != "." else "")
    )
    if pkg_dir:
        expected_test_path = f"{prefix_part}/src/{test_src_set}/{lang_dir}/{pkg_dir}/{target_stem}{suffix}.kt".lstrip("/")
    else:
        expected_test_path = f"{prefix_part}/src/{test_src_set}/{lang_dir}/{target_stem}{suffix}.kt".lstrip("/")

    target_role: str | None = None
    for r in ROLE_SUFFIXES:
        if target_stem.endswith(r):
            target_role = "Repository" if r == "RepositoryImpl" else r
            break

    sample_test: str | None = None
    if sample_override:
        sp = Path(sample_override).resolve()
        if sp.is_file() and sp.is_relative_to(repo_root):
            sample_test = sp.relative_to(repo_root).as_posix()
    elif not existing_test:
        def score_kt_test(rel: str) -> tuple[int, int, int, int, int]:
            try:
                n_lines = sum(1 for _ in (repo_root / rel).open("r", encoding="utf-8", errors="ignore"))
            except OSError:
                n_lines = 0
            size_score = 0 if 35 <= n_lines <= 240 else (1 if 20 <= n_lines <= 380 else 3)
            same_mod = 0 if (mod_rel == "." or rel.startswith(mod_rel + "/")) else 1
            same_pkg = 0 if (pkg_dir and f"/{pkg_dir}/" in ("/" + rel)) else 1
            stem = Path(rel).stem
            base = stem[:-5] if stem.endswith("Tests") else stem[:-4]
            same_role = 0 if (target_role and target_role.lower() in base.lower()) else 1
            return (same_pkg, same_role, same_mod, size_score, abs(n_lines - 110))

        pool = [
            f for f in all_tests
            if "Rule" not in Path(f).stem and "Fake" not in Path(f).stem and "Mock" not in Path(f).stem
        ]
        if pool:
            pool.sort(key=score_kt_test)
            sample_test = pool[0]

    gradle_texts: list[str] = []
    for gf in (
        mod_root / "build.gradle.kts",
        mod_root / "build.gradle",
        repo_root / "gradle" / "libs.versions.toml",
        repo_root / "build.gradle.kts",
    ):
        if gf.is_file():
            gradle_texts.append(gf.read_text(encoding="utf-8", errors="ignore"))
    combined_gradle = "\n".join(gradle_texts)
    detected_stack = [name for name, rx in KT_STACK_MARKERS if re.search(rx, combined_gradle, re.IGNORECASE)]

    helper_hints: list[str] = []
    uses_coroutines = bool(
        re.search(
            r"\b(suspend\s+fun|viewModelScope|CoroutineScope|Flow|StateFlow|SharedFlow|Dispatchers)\b",
            target_text,
        )
    )
    if uses_coroutines:
        rule_hits = [
            f for f in all_files
            if re.search(r"(MainDispatcher|TestDispatcher|CoroutineRule|DispatcherRule).*\.(kt|java)$", f)
        ]
        rule_hits.sort(key=lambda f: 0 if (mod_rel != "." and f.startswith(mod_rel + "/")) else 1)
        helper_hints = rule_hits[:2]

    dep_files: list[str] = []
    dep_snippets_list: list[str] = []
    if not no_deps and max_deps > 0:
        src_files = [f for f in all_files if f != target_rel and _is_kotlin_main_file(f)]
        fqn_to_file: dict[str, str] = {}
        pkg_stem_to_file: dict[tuple[str, str], str] = {}
        srcset_re = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+)\.(?:kt|java)$")
        for f in src_files:
            m = srcset_re.search("/" + f)
            if m:
                fp = m.group(1).replace("/", ".")
                fs = m.group(2)
                fqn_to_file[f"{fp}.{fs}"] = f
                pkg_stem_to_file[(fp, fs)] = f

        imported_fqns = re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)(?:\s+as\s+\w+)?\s*$", target_text, re.MULTILINE)
        cand_files: list[str] = []

        def add_dep(rel_f: str | None) -> None:
            if rel_f and rel_f != target_rel and rel_f not in cand_files:
                cand_files.append(rel_f)

        # Find class/interface declaration block without arbitrary 2500-char cutoff
        decl_m = re.search(r"\b(?:class|interface|object)\s+[A-Z]", target_text)
        header_slice = target_text[decl_m.start() : decl_m.start() + 2500] if decl_m else target_text[:2500]

        for fqn in imported_fqns:
            if fqn.startswith(KT_SYS_SKIP):
                continue
            f_rel = fqn_to_file.get(fqn)
            if f_rel:
                cls_name = fqn.rsplit(".", 1)[-1]
                if re.search(rf"\b{re.escape(cls_name)}\b", header_slice):
                    add_dep(f_rel)

        for t_name in re.findall(r":\s*(?:List<|Set<|Flow<|StateFlow<)?([A-Z][A-Za-z0-9_]+)", header_slice):
            if (pkg_name, t_name) in pkg_stem_to_file:
                add_dep(pkg_stem_to_file[(pkg_name, t_name)])

        for fqn in imported_fqns:
            if len(cand_files) >= max_deps:
                break
            if fqn.startswith(KT_SYS_SKIP):
                continue
            add_dep(fqn_to_file.get(fqn))

        dep_files = cand_files[:max_deps]
        total_chars = 0
        for df in dep_files:
            sig = extract_kotlin_signatures(repo_root / df)
            if not sig:
                continue
            block = f"// {df}\n{sig}"
            if total_chars + len(block) > 4500:
                break
            dep_snippets_list.append(block)
            total_chars += len(block)

    existing_sha = ""
    if existing_test:
        existing_sha = file_sha8(repo_root / existing_test) or ""

    g_mod = gradle_module_path(mod_rel)
    if android_test:
        test_task = "connectedDebugAndroidTest"
    elif src_set == "commonMain":
        test_task = "allTests"
    else:
        test_task = "testDebugUnitTest"

    test_fqn = f"{pkg_name}.{target_stem}{suffix}" if pkg_name else f"{target_stem}{suffix}"
    if test_task == "allTests":
        verify_cmd = f"ai-gradle {g_mod}:allTests" if g_mod else "ai-gradle allTests"
    else:
        verify_cmd = (
            f'ai-gradle {g_mod}:{test_task} --tests "{test_fqn}"'
            if g_mod
            else f'ai-gradle {test_task} --tests "{test_fqn}"'
        )

    diff_out = run_git(repo_root, ["diff", "--stat", "--", target_rel])
    diff_note = diff_out.splitlines()[0].strip() if diff_out else ""

    return TestAnalysis(
        lang="kotlin",
        target=target_rel,
        module=mod_rel,
        existing_test=existing_test,
        existing_test_sha=existing_sha,
        expected_test_path=expected_test_path,
        sample_test=sample_test,
        role=target_role,
        stack=detected_stack,
        helpers=helper_hints,
        dep_files=dep_files,
        dep_snippets="\n\n".join(dep_snippets_list),
        verify_cmd=verify_cmd,
        diff_note=diff_note,
    )


def analyze_target(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str = "",
    android_test: bool = False,
    no_deps: bool = False,
    max_deps: int = 5,
) -> TestAnalysis:
    if target_rel.endswith(".py"):
        return _analyze_python(
            repo_root,
            target_rel,
            sample_override=sample_override,
            no_deps=no_deps,
            max_deps=max_deps,
        )
    return _analyze_kotlin(
        repo_root,
        target_rel,
        sample_override=sample_override,
        android_test=android_test,
        no_deps=no_deps,
        max_deps=max_deps,
    )


def _build_prompt(meta: TestAnalysis) -> str:
    if meta.existing_test:
        patch_block = PATCH_BLOCK_INSTRUCTIONS.replace(
            "путь/от/корня/репозитория [sha:xxxxxxxx]",
            f"{meta.existing_test} [sha:{meta.existing_test_sha}]",
        )
        action_rules = "\n".join([
            f"- Существующий тест уже приложен: `{meta.existing_test}` [sha:{meta.existing_test_sha}].",
            "- Дополни или обнови его без удаления актуальных проверок.",
            "- Выдай ТОЛЬКО правки строго внутри ОДНОГО markdown-блока ```text:",
            patch_block,
        ])
    else:
        write_block = WRITE_BLOCK_INSTRUCTIONS.replace(
            "путь/от/корня/репозитория",
            meta.expected_test_path,
        ).replace(
            "полное содержимое нового файла",
            "полное содержимое файла",
        )
        lines = [f"- Создай новый тестовый файл строго по пути `{meta.expected_test_path}`."]
        if meta.sample_test:
            lines.append(
                f"- Повторяй стиль, именование, импорты и структуру эталонного теста `{meta.sample_test}`."
            )
        lines.extend([
            "- Выдай ТОЛЬКО файл теста строго внутри ОДНОГО markdown-блока ```text:",
            write_block,
        ])
        action_rules = "\n".join(lines)

    if meta.lang == "python":
        intro = (
            f"Ты Senior Python-разработчик (pytest, stdlib, typing). "
            f"Напиши надёжные unit-тесты для модуля `{meta.target}`."
        )
        behavior_rule = (
            "- Проверяй реальное поведение: happy path, граничные случаи (пустой ввод, ошибки ОС/subprocess, "
            "CRLF/кодировки, пути вне корня). Используй tmp_path и monkeypatch вместо лишних моков."
        )
        bug_rule = (
            '- Продакшен-код НЕ меняй. НИКОГДА не закрепляй баг тестом как норму: если найден баг, '
            'пиши тест на правильное поведение с `@pytest.mark.xfail(reason="BUG: ...", strict=True)` '
            "и кратко опиши баг ДО блока кода."
        )
    else:
        intro = (
            f"Ты Senior Android-developer (Kotlin, Coroutines, Jetpack Compose). "
            f"Напиши надёжные unit-тесты для целевого класса `{meta.target}`."
        )
        behavior_rule = (
            "- Проверяй реальное поведение: happy path, граничные случаи, ошибки, гонки / отмену корутин "
            "(CancellationException) и переходы состояния. Избегай тавтологичных тестов и лишних моков."
        )
        bug_rule = (
            "- Продакшен-код НЕ меняй. НИКОГДА не закрепляй баг тестом как норму: если найден баг, "
            'опиши его отдельной строкой ДО блока кода и пометь тест на правильное поведение `@Ignore("BUG: ...")`.'
        )

    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        "- Используй ТОЛЬКО библиотеки из обнаруженного стека (не выдумывай отсутствующие зависимости).\n"
        f"{behavior_rule}\n"
        f"{bug_rule}\n"
        f"{action_rules}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-test", description="Prepare context for writing unit tests")
    p.add_argument("-f", "--focus", default="", help="Extra focus / scenarios to cover")
    p.add_argument("--sample", default="", help="Explicit sibling test file as style reference")
    p.add_argument("--android-test", action="store_true", help="Target src/androidTest/ instead of src/test/")
    p.add_argument("--no-deps", action="store_true", help="Do not attach dependency signatures")
    p.add_argument("--max-deps", type=int, default=5, help="Max direct project dependencies (default: 5)")
    p.add_argument("--no-task", action="store_true", help="Do not attach .ai/current-task.md")
    p.add_argument("--dry-list", action="store_true", help="Show resolved metadata without packing or copying")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags code")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend test-writing prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("target", nargs="?", default="", help="Class/module name or path to source file")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_deps < 0:
        print(f"❌ --max-deps должно быть >= 0, получено: {args.max_deps}", file=sys.stderr)
        return 2
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    repo_stack = detect_stack(repo_root)

    if not args.target:
        target_file = _pick_changed_target(repo_root, repo_stack)
        if not target_file:
            return 0 if sys.stdin.isatty() else 1
    else:
        target_file, rc = resolve_target(args.target, repo_root, repo_stack)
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
        return 0

    pack_list = [meta.target]
    if meta.existing_test:
        pack_list.append(meta.existing_test)
    elif meta.sample_test:
        pack_list.append(meta.sample_test)

    packed = pack_files_markdown(
        repo_root,
        pack_list,
        ignore_pattern=get_repomix_ignores(repo_stack, cfg.extra_excludes),
    )
    if not packed:
        print("❌ Не удалось упаковать целевой файл.", file=sys.stderr)
        return 1

    task_block = ""
    task_file = repo_root / ".ai" / "current-task.md"
    if not args.no_task and task_file.is_file():
        tc = "\n".join(task_file.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]).strip()
        if tc:
            task_block = f"### Контекст текущей задачи (.ai/current-task.md)\n{tc}"

    meta_lines = [f"- **Целевой файл:** `{meta.target}`"]
    if meta.stack:
        meta_lines.append(f"- **Стек тестов проекта:** {', '.join(meta.stack)}")
    if meta.helpers:
        meta_lines.append(f"- **Найденные test helpers/rules (используй при необходимости):** {' '.join(meta.helpers)}")
    if meta.diff_note:
        meta_lines.append(f"- **Есть локальные изменения:** {meta.diff_note}")

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(meta))
    sections.append(packed)
    if meta.dep_snippets:
        fence = "`" * 3
        lang_tag = "python" if meta.lang == "python" else "kotlin"
        sections.append(
            f"### Сигнатуры прямых зависимостей (без тел)\n{fence}{lang_tag}\n{meta.dep_snippets}\n{fence}"
        )
    sections.append("### Метаданные тестов\n" + "\n".join(meta_lines))
    if task_block:
        sections.append(task_block)
    if args.focus.strip():
        sections.append(f"### Особый фокус\n{args.focus.strip()}")

    output = "\n\n".join(sections)

    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    mode_label = f"обновить: {meta.existing_test}" if meta.existing_test else f"новый: {meta.expected_test_path}"
    rc = emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=f"✅ [{mode_label}] Скопировано!",
        large_hint=f"Совет: 'ai-test --no-deps {meta.target}'.",
    )
    if rc == 0 and not args.stdout:
        if meta.sample_test and not meta.existing_test:
            print(f"   Эталон стиля: {meta.sample_test}")
        print(f"   Проверка после Copy: {meta.verify_cmd}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
