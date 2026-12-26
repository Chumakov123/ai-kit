from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from ai_kit.core.contracts import normalize_newlines
from ai_kit.core.git_repo import file_sha8, find_module_root, git_ls_files, run_git
from ai_kit.core.signatures import extract_kotlin_signatures, extract_python_signatures
from ai_kit.core.stack import StackKind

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

MAX_DEP_SNIPPET_CHARS = 4500

_PY_FALLBACK_SKIP = (".git", ".venv", "venv", "__pycache__", "build", "dist")
_KT_FALLBACK_SKIP = (".git", "build", ".gradle")

_KT_SRCSET_RE = re.compile(
    r"/src/(main|commonMain|androidMain)/(kotlin|java)/(.+)/[^/]+\.(?:kt|java)$"
)
_KT_DEP_SRCSET_RE = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+)\.(?:kt|java)$")
_KT_PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z0-9_.]+)", re.MULTILINE)
_KT_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)(?:\s+as\s+\w+)?\s*$", re.MULTILINE)
_KT_DECL_RE = re.compile(r"\b(?:class|interface|object)\s+[A-Z]")
_KT_TYPE_RE = re.compile(r":\s*(?:List<|Set<|Flow<|StateFlow<)?([A-Z][A-Za-z0-9_]+)")
_KT_COROUTINE_RE = re.compile(
    r"\b(suspend\s+fun|viewModelScope|CoroutineScope|Flow|StateFlow|SharedFlow|Dispatchers)\b"
)
_KT_HELPER_NAME_RE = re.compile(r"MainDispatcher|TestDispatcher|CoroutineRule|DispatcherRule")
_KT_SKIP_SAMPLE_TOKENS = ("Rule", "Fake", "Mock")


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


@dataclass(frozen=True, slots=True)
class TargetResolution:
    status: Literal["resolved", "ambiguous", "not_found"]
    path: str | None = None
    candidates: tuple[str, ...] = ()
    stripped_test_name: bool = False
    lang_is_py: bool = False


@dataclass(frozen=True, slots=True)
class _AnalysisPlan:
    lang: Literal["python", "kotlin"]
    module: str
    existing_test: str | None
    expected_test_path: str
    sample_pool: list[str]
    sample_score: Callable[[str], tuple[int, ...]]
    role: str | None
    config_files: tuple[Path, ...]
    stack_markers: Sequence[tuple[str, str]]
    default_stack: list[str] | None
    helpers: list[str]
    dep_files: list[str]
    dep_extractor: Callable[[Path], str]
    dep_comment_prefix: str
    verify_cmd: str


def is_python_test_path(rel: str) -> bool:
    p = Path(rel)
    if any(part in ("tests", "test") for part in p.parts):
        return True
    name = p.name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def is_python_source_file(rel: str) -> bool:
    p = Path(rel)
    if p.suffix != ".py" or p.name in ("__init__.py", "setup.py", "conftest.py"):
        return False
    return not is_python_test_path(rel)


def is_kotlin_main_file(rel: str) -> bool:
    return rel.endswith((".kt", ".java")) and any(
        s in f"/{rel}" for s in ("/src/main/", "/src/commonMain/", "/src/androidMain/")
    )


def all_repo_source_files(repo_root: Path, stack: StackKind) -> list[str]:
    exts: tuple[str, ...]
    skip: tuple[str, ...]
    if stack == "python":
        patterns, exts, skip = ["*.py"], (".py",), _PY_FALLBACK_SKIP
    else:
        patterns, exts, skip = ["*.kt", "*.java"], (".kt", ".java"), _KT_FALLBACK_SKIP
    files = git_ls_files(repo_root, patterns)
    if not files:
        files = [
            p.relative_to(repo_root).as_posix()
            for p in repo_root.rglob("*")
            if p.suffix in exts and not any(part in skip for part in p.parts)
        ]
    return sorted(files)


def _is_query_python(query: str, stack: StackKind) -> bool:
    if query.endswith((".kt", ".java")):
        return False
    return stack == "python" or query.endswith(".py")


def _strip_test_stem(query: str, *, lang_is_py: bool) -> tuple[str, bool]:
    if lang_is_py:
        q_stem = Path(query).stem if query.endswith(".py") else query
        if q_stem.startswith("test_") and len(q_stem) > 5:
            return q_stem[5:], True
        if q_stem.endswith("_test") and len(q_stem) > 5:
            return q_stem[:-5], True
        return q_stem, False

    q_stem = Path(query).stem if query.endswith((".kt", ".java")) else query
    for suf in ("Tests", "Test"):
        if q_stem.endswith(suf) and len(q_stem) > len(suf) + 1:
            return q_stem[: -len(suf)], True
    return q_stem, False


def _match_source_files(main_files: list[str], query: str, q_stem: str) -> list[str]:
    q_stem_lower = q_stem.lower()
    exact = [f for f in main_files if Path(f).stem.lower() == q_stem_lower]
    if exact:
        return exact
    q_norm = query.lower().replace("\\", "/")
    partial = [
        f for f in main_files if q_norm in f.lower() or Path(f).stem.lower().endswith(q_stem_lower)
    ]
    if partial:
        return partial
    return [f for f in main_files if q_stem_lower in Path(f).stem.lower()]


def resolve_target_candidates(query: str, repo_root: Path, stack: StackKind) -> TargetResolution:
    """Resolve a query against repository source files without UI side effects."""
    q = query.strip()
    cand_path = Path(q)
    if cand_path.exists():
        p = cand_path.resolve()
        if p.is_file() and p.is_relative_to(repo_root):
            return TargetResolution(status="resolved", path=p.relative_to(repo_root).as_posix())

    lang_is_py = _is_query_python(q, stack)
    if lang_is_py:
        all_files = all_repo_source_files(repo_root, "python")
        main_files = [f for f in all_files if is_python_source_file(f)]
    else:
        all_files = all_repo_source_files(repo_root, "android")
        main_files = [f for f in all_files if is_kotlin_main_file(f)]

    q_stem, stripped = _strip_test_stem(q, lang_is_py=lang_is_py)
    matches = _match_source_files(main_files, q, q_stem)
    if len(matches) == 1:
        return TargetResolution(
            status="resolved",
            path=matches[0],
            stripped_test_name=stripped,
            lang_is_py=lang_is_py,
        )
    if len(matches) > 1:
        return TargetResolution(
            status="ambiguous",
            candidates=tuple(matches),
            stripped_test_name=stripped,
            lang_is_py=lang_is_py,
        )
    return TargetResolution(status="not_found", lang_is_py=lang_is_py)


def _handle_ambiguous_target(
    candidates: tuple[str, ...],
    *,
    picker: Callable[[list[str]], list[str]] | None,
    is_tty: bool | None,
) -> tuple[str | None, int]:
    picked = picker(list(candidates[:25])) if picker is not None else []
    if picked:
        return picked[0], 0
    tty = sys.stdin.isatty() if is_tty is None else is_tty
    if tty:
        print("ℹ️  Выбор отменён.", file=sys.stderr)
        return None, 0
    print("⚠️  Найдено несколько совпадений — укажите точный путь:", file=sys.stderr)
    for m in candidates[:20]:
        print(f"  {m}", file=sys.stderr)
    return None, 1


def resolve_target(
    query: str,
    repo_root: Path,
    stack: StackKind,
    *,
    picker: Callable[[list[str]], list[str]] | None = None,
    is_tty: bool | None = None,
) -> tuple[str | None, int]:
    """Return (relative_path, exit_code)."""
    res = resolve_target_candidates(query, repo_root, stack)
    if res.status == "resolved" and res.path is not None:
        if res.stripped_test_name:
            print(f"ℹ️  Распознал имя теста — беру исходник: {res.path}", file=sys.stderr)
        return res.path, 0

    if res.status == "ambiguous":
        return _handle_ambiguous_target(res.candidates, picker=picker, is_tty=is_tty)

    scope = "проекте" if res.lang_is_py else "src/(main|commonMain|androidMain)"
    print(f"❌ Не удалось найти исходный файл для '{query}' в {scope}.", file=sys.stderr)
    return None, 1


def _read_normalized_text(path: Path) -> str:
    return normalize_newlines(path.read_text(encoding="utf-8", errors="ignore"))


def _count_file_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _line_size_bucket(
    n_lines: int,
    ideal_min: int,
    ok_min: int,
    ideal_max: int,
    ok_max: int,
) -> int:
    if ideal_min <= n_lines <= ideal_max:
        return 0
    return 1 if ok_min <= n_lines <= ok_max else 3


def _find_existing_test(
    tests_by_priority: Sequence[Sequence[str]],
    candidates: Sequence[str],
    key_fn: Callable[[str], str],
) -> str | None:
    for cand in candidates:
        for pool in tests_by_priority:
            for rel in pool:
                if key_fn(rel) == cand:
                    return rel
    return None


def _resolve_sample_override(repo_root: Path, sample_override: str) -> str | None:
    sp = Path(sample_override).resolve()
    if sp.is_file() and sp.is_relative_to(repo_root):
        return sp.relative_to(repo_root).as_posix()
    return None


def _pick_sample_test(
    repo_root: Path,
    existing_test: str | None,
    pool: list[str],
    sample_override: str,
    score_fn: Callable[[str], tuple[int, ...]],
) -> str | None:
    if sample_override:
        return _resolve_sample_override(repo_root, sample_override)
    if existing_test or not pool:
        return None
    return min(pool, key=score_fn)


def _detect_stack_markers(
    paths: Sequence[Path],
    markers: Sequence[tuple[str, str]],
    *,
    default: list[str] | None = None,
) -> list[str]:
    combined = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in paths if p.is_file()
    )
    detected = [name for name, rx in markers if re.search(rx, combined, re.IGNORECASE)]
    return detected if detected else list(default or [])


def _collect_dep_snippets(
    repo_root: Path,
    dep_files: list[str],
    extractor: Callable[[Path], str],
    comment_prefix: str,
    *,
    max_chars: int = MAX_DEP_SNIPPET_CHARS,
) -> str:
    snippets: list[str] = []
    total_chars = 0
    for df in dep_files:
        sig = extractor(repo_root / df)
        if not sig:
            continue
        block = f"{comment_prefix} {df}\n{sig}"
        if total_chars + len(block) > max_chars:
            break
        snippets.append(block)
        total_chars += len(block)
    return "\n\n".join(snippets)


def _first_diff_stat(repo_root: Path, target_rel: str) -> str:
    diff_out = run_git(repo_root, ["diff", "--stat", "--", target_rel])
    return diff_out.splitlines()[0].strip() if diff_out else ""


def _existing_test_sha(repo_root: Path, existing_test: str | None) -> str:
    return (file_sha8(repo_root / existing_test) or "") if existing_test else ""


def _execute_analysis_plan(
    repo_root: Path,
    target_rel: str,
    plan: _AnalysisPlan,
    *,
    sample_override: str,
) -> TestAnalysis:
    sample_test = _pick_sample_test(
        repo_root, plan.existing_test, plan.sample_pool, sample_override, plan.sample_score
    )
    stack = _detect_stack_markers(
        plan.config_files, plan.stack_markers, default=plan.default_stack
    )
    dep_snippets = _collect_dep_snippets(
        repo_root, plan.dep_files, plan.dep_extractor, plan.dep_comment_prefix
    )
    return TestAnalysis(
        lang=plan.lang,
        target=target_rel,
        module=plan.module,
        existing_test=plan.existing_test,
        existing_test_sha=_existing_test_sha(repo_root, plan.existing_test),
        expected_test_path=plan.expected_test_path,
        sample_test=sample_test,
        role=plan.role,
        stack=stack,
        helpers=plan.helpers,
        dep_files=plan.dep_files,
        dep_snippets=dep_snippets,
        verify_cmd=plan.verify_cmd,
        diff_note=_first_diff_stat(repo_root, target_rel),
    )


def _parse_python_ast(text: str) -> ast.Module | None:
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


def _build_python_module_map(all_py: Sequence[str], target_rel: str) -> dict[str, str]:
    mod_map: dict[str, str] = {}
    for f in all_py:
        if f == target_rel:
            continue
        parts = list(PurePosixPath(f).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        mod_map[".".join(parts)] = f
        if parts[0] == "src" and len(parts) > 1:
            mod_map[".".join(parts[1:])] = f
    return mod_map


def _resolve_relative_import(
    node: ast.ImportFrom,
    target_rel: str,
    all_py_set: set[str],
) -> list[str]:
    base_dir = PurePosixPath(target_rel).parent
    for _ in range(node.level - 1):
        base_dir = base_dir.parent
    cands: list[str] = []
    if node.module:
        mod_base = base_dir / node.module.replace(".", "/")
        cands.extend((
            mod_base.with_suffix(".py").as_posix(),
            (mod_base / "__init__.py").as_posix(),
        ))
        cands.extend((mod_base / f"{alias.name}.py").as_posix() for alias in node.names)
    else:
        for alias in node.names:
            cands.extend((
                (base_dir / f"{alias.name}.py").as_posix(),
                (base_dir / alias.name / "__init__.py").as_posix(),
            ))
    return [c for c in cands if c in all_py_set]


def _resolve_import_from(
    node: ast.ImportFrom,
    target_rel: str,
    mod_map: dict[str, str],
    all_py_set: set[str],
) -> list[str]:
    if node.level > 0:
        return _resolve_relative_import(node, target_rel, all_py_set)
    if not node.module:
        return []
    hits = [mod_map.get(node.module)]
    hits.extend(mod_map.get(f"{node.module}.{alias.name}") for alias in node.names)
    return [h for h in hits if h]


def _iter_python_dep_candidates(
    tree: ast.Module,
    target_rel: str,
    mod_map: dict[str, str],
    all_py_set: set[str],
) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(m for alias in node.names if (m := mod_map.get(alias.name)))
        elif isinstance(node, ast.ImportFrom):
            hits.extend(_resolve_import_from(node, target_rel, mod_map, all_py_set))
    return hits


def _find_python_deps(
    target_text: str,
    target_rel: str,
    all_py: list[str],
    max_deps: int,
) -> list[str]:
    tree = _parse_python_ast(target_text)
    if tree is None:
        return []
    mod_map = _build_python_module_map(all_py, target_rel)
    raw_hits = _iter_python_dep_candidates(tree, target_rel, mod_map, set(all_py))
    deduped = dict.fromkeys(h for h in raw_hits if h != target_rel)
    return list(deduped)[:max_deps]


def _analyze_python(
    repo_root: Path,
    target_rel: str,
    *,
    sample_override: str,
    no_deps: bool,
    max_deps: int,
) -> TestAnalysis:
    target_path = repo_root / target_rel
    target_text = _read_normalized_text(target_path)
    target_stem = target_path.stem

    all_py = all_repo_source_files(repo_root, "python")
    all_tests = [f for f in all_py if is_python_test_path(f) and Path(f).name != "conftest.py"]

    prefix_count = sum(1 for f in all_tests if Path(f).name.startswith("test_"))
    suffix_count = sum(1 for f in all_tests if Path(f).name.endswith("_test.py"))
    test_fname = (
        f"{target_stem}_test.py" if suffix_count > prefix_count else f"test_{target_stem}.py"
    )
    expected_test_path = f"tests/{test_fname}"
    existing_test = _find_existing_test(
        (all_tests,),
        (f"test_{target_stem}.py", f"{target_stem}_test.py"),
        lambda f: Path(f).name,
    )

    def score_py_test(rel: str) -> tuple[int, int]:
        n_lines = _count_file_lines(repo_root / rel)
        return (_line_size_bucket(n_lines, 25, 15, 250, 380), abs(n_lines - 90))

    dep_files = (
        []
        if no_deps or max_deps <= 0
        else _find_python_deps(target_text, target_rel, all_py, max_deps)
    )
    plan = _AnalysisPlan(
        lang="python",
        module=".",
        existing_test=existing_test,
        expected_test_path=expected_test_path,
        sample_pool=all_tests,
        sample_score=score_py_test,
        role=None,
        config_files=(
            repo_root / "pyproject.toml",
            repo_root / "setup.cfg",
            repo_root / "requirements.txt",
            repo_root / "requirements-dev.txt",
        ),
        stack_markers=PY_STACK_MARKERS,
        default_stack=["pytest"],
        helpers=[f for f in all_py if Path(f).name == "conftest.py"][:2],
        dep_files=dep_files,
        dep_extractor=extract_python_signatures,
        dep_comment_prefix="#",
        verify_cmd=f"pytest -q {existing_test or expected_test_path}",
    )
    return _execute_analysis_plan(repo_root, target_rel, plan, sample_override=sample_override)


def _detect_kotlin_package_and_srcset(
    target_rel: str,
    target_text: str,
) -> tuple[str, str, str, str]:
    srcset_m = _KT_SRCSET_RE.search("/" + target_rel)
    src_set = srcset_m.group(1) if srcset_m else "main"
    lang_dir = srcset_m.group(2) if srcset_m else "kotlin"
    pkg_dir = srcset_m.group(3) if srcset_m else ""
    pkg_name = pkg_dir.replace("/", ".")
    pm = _KT_PACKAGE_RE.search(target_text)
    if pm:
        pkg_name = pm.group(1)
    return src_set, lang_dir, pkg_dir, pkg_name


def _kotlin_test_src_set(src_set: str, mod_root: Path, android_test: bool) -> str:
    if android_test:
        return "androidTest"
    if src_set == "commonMain":
        return "commonTest"
    if src_set == "androidMain":
        return "androidUnitTest" if (mod_root / "src" / "androidUnitTest").exists() else "test"
    return "test"


def _detect_kotlin_role(target_stem: str) -> str | None:
    for role in ROLE_SUFFIXES:
        if target_stem.endswith(role):
            return "Repository" if role == "RepositoryImpl" else role
    return None


def _detect_kotlin_helpers(target_text: str, all_files: list[str], mod_rel: str) -> list[str]:
    if not _KT_COROUTINE_RE.search(target_text):
        return []
    rule_hits = [
        f for f in all_files if f.endswith((".kt", ".java")) and _KT_HELPER_NAME_RE.search(f)
    ]
    rule_hits.sort(key=lambda f: 0 if (mod_rel != "." and f.startswith(mod_rel + "/")) else 1)
    return rule_hits[:2]


def _build_kotlin_index(
    all_files: Sequence[str],
    target_rel: str,
) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    fqn_to_file: dict[str, str] = {}
    pkg_stem_to_file: dict[tuple[str, str], str] = {}
    for f in all_files:
        if f == target_rel or not is_kotlin_main_file(f):
            continue
        m = _KT_DEP_SRCSET_RE.search("/" + f)
        if not m:
            continue
        fp = m.group(1).replace("/", ".")
        fs = m.group(2)
        fqn_to_file[f"{fp}.{fs}"] = f
        pkg_stem_to_file[(fp, fs)] = f
    return fqn_to_file, pkg_stem_to_file


def _find_kotlin_deps(
    target_text: str,
    target_rel: str,
    pkg_name: str,
    all_files: list[str],
    max_deps: int,
) -> list[str]:
    fqn_to_file, pkg_stem_to_file = _build_kotlin_index(all_files, target_rel)
    imported_fqns = [
        fqn for fqn in _KT_IMPORT_RE.findall(target_text) if not fqn.startswith(KT_SYS_SKIP)
    ]
    decl_m = _KT_DECL_RE.search(target_text)
    header_slice = (
        target_text[decl_m.start() : decl_m.start() + 2500] if decl_m else target_text[:2500]
    )
    header_imports = [
        fqn_to_file[fqn]
        for fqn in imported_fqns
        if fqn in fqn_to_file
        and re.search(rf"\b{re.escape(fqn.rsplit('.', 1)[-1])}\b", header_slice)
    ]
    same_pkg_types = [
        pkg_stem_to_file[(pkg_name, t_name)]
        for t_name in _KT_TYPE_RE.findall(header_slice)
        if (pkg_name, t_name) in pkg_stem_to_file
    ]
    fallback_imports = [fqn_to_file[fqn] for fqn in imported_fqns if fqn in fqn_to_file]
    deduped = dict.fromkeys(
        f for f in (*header_imports, *same_pkg_types, *fallback_imports) if f != target_rel
    )
    return list(deduped)[:max_deps]


def _kotlin_verify_cmd(
    mod_rel: str,
    *,
    src_set: str,
    pkg_name: str,
    target_stem: str,
    suffix: str,
    android_test: bool,
) -> str:
    g_mod = "" if mod_rel == "." else ":" + mod_rel.replace("/", ":")
    if android_test:
        test_task = "connectedDebugAndroidTest"
    elif src_set == "commonMain":
        test_task = "allTests"
    else:
        test_task = "testDebugUnitTest"

    if test_task == "allTests":
        return f"ai-gradle {g_mod}:allTests" if g_mod else "ai-gradle allTests"
    test_fqn = f"{pkg_name}.{target_stem}{suffix}" if pkg_name else f"{target_stem}{suffix}"
    task_path = f"{g_mod}:{test_task}" if g_mod else test_task
    return f'ai-gradle {task_path} --tests "{test_fqn}"'


def _collect_kotlin_tests(
    all_files: Sequence[str],
    test_src_set: str,
    mod_rel: str,
) -> tuple[list[str], list[str], str]:
    test_marker = f"/src/{test_src_set}/"
    all_tests = [
        f
        for f in all_files
        if test_marker in f and f.endswith(".kt") and Path(f).stem.endswith(("Test", "Tests"))
    ]
    mod_tests = [f for f in all_tests if mod_rel == "." or f.startswith(mod_rel + "/")]
    tests_plural = sum(1 for f in mod_tests if Path(f).stem.endswith("Tests"))
    tests_single = len(mod_tests) - tests_plural
    suffix = "Tests" if tests_plural > tests_single else "Test"
    return all_tests, mod_tests, suffix


def _expected_kotlin_test_path(
    target_rel: str,
    *,
    src_set: str,
    mod_rel: str,
    test_src_set: str,
    lang_dir: str,
    pkg_dir: str,
    target_stem: str,
    suffix: str,
) -> str:
    marker = f"/src/{src_set}/"
    if marker in target_rel:
        prefix_part = target_rel.split(marker, 1)[0]
    else:
        prefix_part = "" if mod_rel == "." else mod_rel
    pkg_segment = f"{pkg_dir}/" if pkg_dir else ""
    return (
        f"{prefix_part}/src/{test_src_set}/{lang_dir}/{pkg_segment}{target_stem}{suffix}.kt"
    ).lstrip("/")


def _kotlin_sample_score(
    repo_root: Path,
    rel: str,
    mod_rel: str,
    pkg_dir: str,
    target_role: str | None,
) -> tuple[int, int, int, int, int]:
    n_lines = _count_file_lines(repo_root / rel)
    size_score = _line_size_bucket(n_lines, 35, 20, 240, 380)
    same_mod = 0 if (mod_rel == "." or rel.startswith(mod_rel + "/")) else 1
    same_pkg = 0 if (pkg_dir and f"/{pkg_dir}/" in ("/" + rel)) else 1
    stem = Path(rel).stem
    base = stem[:-5] if stem.endswith("Tests") else stem[:-4]
    same_role = 0 if (target_role and target_role.lower() in base.lower()) else 1
    return (same_pkg, same_role, same_mod, size_score, abs(n_lines - 110))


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
    target_text = _read_normalized_text(target_path)
    target_stem = target_path.stem

    all_files = all_repo_source_files(repo_root, "android")
    mod_root = find_module_root(repo_root, target_rel)
    mod_rel = "." if mod_root == repo_root else mod_root.relative_to(repo_root).as_posix()

    src_set, lang_dir, pkg_dir, pkg_name = _detect_kotlin_package_and_srcset(
        target_rel, target_text
    )
    test_src_set = _kotlin_test_src_set(src_set, mod_root, android_test)
    all_tests, mod_tests, suffix = _collect_kotlin_tests(all_files, test_src_set, mod_rel)
    existing_test = _find_existing_test(
        (mod_tests, all_tests),
        (f"{target_stem}Test", f"{target_stem}Tests"),
        lambda f: Path(f).stem,
    )
    expected_test_path = _expected_kotlin_test_path(
        target_rel,
        src_set=src_set,
        mod_rel=mod_rel,
        test_src_set=test_src_set,
        lang_dir=lang_dir,
        pkg_dir=pkg_dir,
        target_stem=target_stem,
        suffix=suffix,
    )
    target_role = _detect_kotlin_role(target_stem)
    sample_pool = [
        f for f in all_tests if not any(tok in Path(f).stem for tok in _KT_SKIP_SAMPLE_TOKENS)
    ]
    dep_files = (
        []
        if no_deps or max_deps <= 0
        else _find_kotlin_deps(target_text, target_rel, pkg_name, all_files, max_deps)
    )
    plan = _AnalysisPlan(
        lang="kotlin",
        module=mod_rel,
        existing_test=existing_test,
        expected_test_path=expected_test_path,
        sample_pool=sample_pool,
        sample_score=lambda rel: _kotlin_sample_score(repo_root, rel, mod_rel, pkg_dir, target_role),
        role=target_role,
        config_files=(
            mod_root / "build.gradle.kts",
            mod_root / "build.gradle",
            repo_root / "gradle" / "libs.versions.toml",
            repo_root / "build.gradle.kts",
        ),
        stack_markers=KT_STACK_MARKERS,
        default_stack=None,
        helpers=_detect_kotlin_helpers(target_text, all_files, mod_rel),
        dep_files=dep_files,
        dep_extractor=extract_kotlin_signatures,
        dep_comment_prefix="//",
        verify_cmd=_kotlin_verify_cmd(
            mod_rel,
            src_set=src_set,
            pkg_name=pkg_name,
            target_stem=target_stem,
            suffix=suffix,
            android_test=android_test,
        ),
    )
    return _execute_analysis_plan(repo_root, target_rel, plan, sample_override=sample_override)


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
