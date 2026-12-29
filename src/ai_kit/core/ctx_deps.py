from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.git_repo import (
    find_module_root,
    git_ls_files,
    safe_resolve_repo_path,
    walk_repo_files,
)
from ai_kit.core.packer import code_fence, lang_for_path
from ai_kit.core.signatures import extract_signatures

if TYPE_CHECKING:
    from ai_kit.core.stack import StackKind

MAX_SCAN_FILE_BYTES = 512_000
_MAX_SYMBOL_SCAN_FILES = 150
_JVM_SUFFIXES = frozenset({".kt", ".kts", ".java"})
_CODE_SUFFIXES = frozenset({".py", *_JVM_SUFFIXES})
_BACKTICK_SPAN_RE = re.compile(r"`([^`\r\n]+)`")
_FENCED_BLOCK_RE = re.compile(r"(?ms)^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\1[ \t]*$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,}$")
_DOTTED_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_KT_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)(?:\s+as\s+\w+)?\s*;?\s*$")
_KT_DECL_RE = re.compile(
    r"^\s*(?:(?:public|internal|private|protected|open|abstract|sealed|data|value|enum|"
    r"annotation|override|suspend|inline|operator|infix|const|static|final)\s+)*"
    r"(?:class|interface|object|fun|val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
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


def _truncate_sig(sig: str, max_len: int = 160) -> str:
    return sig[:max_len] + "..." if len(sig) > max_len else sig


def _is_valid_ident(raw: str) -> bool:
    return bool(_IDENT_RE.match(raw)) and raw.lower() not in _IDENT_STOPWORDS


def _extract_idents_from_token(token: str) -> list[str]:
    if not token or any(ch.isspace() for ch in token):
        return []
    if token.startswith("-") or "/" in token or "\\" in token or ":" in token:
        return []
    cleaned = token.removesuffix("()")
    if not cleaned:
        return []
    if _DOTTED_IDENT_RE.match(cleaned):
        if Path(cleaned).suffix.lower() in _NON_SYMBOL_EXTS:
            return []
        return [part for part in cleaned.split(".")[-2:] if _is_valid_ident(part)]
    return [cleaned] if _is_valid_ident(cleaned) else []


def extract_backtick_identifiers(text: str, *, limit: int = 15) -> list[str]:
    if not text:
        return []
    stripped_text = _FENCED_BLOCK_RE.sub("", text)
    found: dict[str, None] = {}
    for match in _BACKTICK_SPAN_RE.finditer(stripped_text):
        for ident in _extract_idents_from_token(match.group(1).strip()):
            found.setdefault(ident, None)
            if len(found) >= limit:
                return list(found)
    return list(found)


def _is_readable_file(target: Path, max_bytes: int) -> bool:
    try:
        return target.is_file() and target.stat().st_size <= max_bytes
    except OSError:
        return False


def read_code_file_safe(
    repo_root: Path,
    raw_rel: str,
    ignore_pattern: str = "",
    *,
    max_bytes: int = MAX_SCAN_FILE_BYTES,
    errors: str = "replace",
) -> tuple[Path, str, str] | None:
    resolved = safe_resolve_repo_path(repo_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        return None
    if not _is_readable_file(target, max_bytes):
        return None
    try:
        content = target.read_text(encoding="utf-8", errors=errors)
    except (OSError, UnicodeDecodeError):
        return None
    return target, rel, content


def _resolve_py_module_path(resolved_root: Path, base_dir: Path, parts: list[str]) -> str | None:
    if not parts:
        return None
    candidates = (
        base_dir.joinpath(*parts).with_suffix(".py"),
        base_dir.joinpath(*parts, "__init__.py"),
    )
    for cand in candidates:
        try:
            rel = cand.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if res is not None and res[0].is_file():
            return res[1].as_posix()
    return None


def _resolve_py_import_node(
    node: ast.Import,
    resolved_root: Path,
    py_bases: list[Path],
) -> list[str]:
    hits: list[str] = []
    for alias in node.names:
        parts = [p for p in alias.name.split(".") if p]
        for base in py_bases:
            hit = _resolve_py_module_path(resolved_root, base, parts)
            if hit:
                hits.append(hit)
                break
    return hits


def _resolve_py_import_from_bases(
    node: ast.ImportFrom,
    target: Path,
    resolved_root: Path,
    py_bases: list[Path],
) -> list[Path]:
    if node.level <= 0:
        return py_bases
    rel_base = target.parent
    for _ in range(node.level - 1):
        rel_base = rel_base.parent
    return [rel_base] if rel_base.is_relative_to(resolved_root) else []


def _resolve_py_import_from_node(
    node: ast.ImportFrom,
    target: Path,
    resolved_root: Path,
    py_bases: list[Path],
) -> list[str]:
    mod_parts = [p for p in node.module.split(".") if p] if node.module else []
    bases = _resolve_py_import_from_bases(node, target, resolved_root, py_bases)
    names = [alias.name for alias in node.names if alias.name != "*"]
    for base in bases:
        sub_hits = [
            hit
            for name in names
            if (hit := _resolve_py_module_path(resolved_root, base, [*mod_parts, name]))
        ]
        if sub_hits:
            return sub_hits
        if mod_parts and (mod_hit := _resolve_py_module_path(resolved_root, base, mod_parts)):
            return [mod_hit]
    return []


def _collect_py_deps(
    content: str,
    target: Path,
    resolved_root: Path,
    py_bases: list[Path],
) -> list[str]:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(_resolve_py_import_node(node, resolved_root, py_bases))
        elif isinstance(node, ast.ImportFrom):
            found.extend(_resolve_py_import_from_node(node, target, resolved_root, py_bases))
    return found


def _find_jvm_import_in_root(sroot: Path, parts: list[str], resolved_root: Path) -> str | None:
    for ext in (".kt", ".java"):
        cand = sroot.joinpath(*parts).with_suffix(ext)
        if not cand.is_relative_to(resolved_root):
            continue
        rel = cand.relative_to(resolved_root).as_posix()
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if res is not None and res[0].is_file():
            return res[1].as_posix()
    return None


def _collect_jvm_deps(content: str, norm_rel: str, resolved_root: Path) -> list[str]:
    mod_root = find_module_root(resolved_root, norm_rel)
    search_roots = [
        mod_root / "src" / "main" / "kotlin",
        mod_root / "src" / "main" / "java",
        resolved_root / "src" / "main" / "kotlin",
        resolved_root / "src" / "main" / "java",
    ]
    hits: list[str] = []
    for line in content.splitlines():
        match = _KT_IMPORT_RE.match(line)
        if not match:
            continue
        parts = match.group(1).split(".")
        if len(parts) < 2 or parts[-1] == "*":
            continue
        for sroot in search_roots:
            hit = _find_jvm_import_in_root(sroot, parts, resolved_root)
            if hit:
                hits.append(hit)
    return hits


def _is_filtered_cross_stack_file(
    rel: str,
    stack: StackKind | None,
    source_set: set[str],
    step_text: str,
) -> bool:
    if stack != "python":
        return False
    norm_rel = rel.replace("\\", "/")
    if norm_rel in source_set or Path(norm_rel).suffix.lower() not in _JVM_SUFFIXES:
        return False
    if not step_text:
        return True
    basename = norm_rel.rsplit("/", 1)[-1]
    if basename not in step_text:
        return True
    return not re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(basename)}(?![A-Za-z0-9_])",
        step_text,
    )


def _append_valid_deps(
    deps: dict[str, None],
    candidates: list[str],
    resolved_root: Path,
    source_set: set[str],
    ignore_pattern: str,
    max_deps: int,
    *,
    stack: StackKind | None = None,
    step_text: str = "",
) -> None:
    for rel in candidates:
        if len(deps) >= max_deps:
            return
        norm_rel = _resolve_valid_dep(
            rel,
            resolved_root,
            source_set,
            deps,
            ignore_pattern,
            stack=stack,
            step_text=step_text,
        )
        if norm_rel is not None:
            deps[norm_rel] = None


def _resolve_valid_dep(
    rel: str,
    resolved_root: Path,
    source_set: set[str],
    deps: dict[str, None],
    ignore_pattern: str,
    *,
    stack: StackKind | None,
    step_text: str,
) -> str | None:
    if not rel or rel in source_set or rel in deps:
        return None
    res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
    if res is None or not res[0].is_file():
        return None
    norm_rel = res[1].as_posix()
    if norm_rel in source_set or norm_rel in deps:
        return None
    if is_ignored_repo_path(norm_rel, ignore_pattern):
        return None
    if _is_filtered_cross_stack_file(norm_rel, stack, source_set, step_text):
        return None
    return norm_rel


def resolve_1hop_dependencies(
    repo_root: Path,
    source_rels: list[str],
    ignore_pattern: str = "",
    *,
    max_deps: int = 8,
    stack: StackKind | None = None,
    step_text: str = "",
) -> list[str]:
    resolved_root = repo_root.resolve()
    source_set = {rel.replace("\\", "/") for rel in source_rels}
    deps: dict[str, None] = {}
    py_bases = [resolved_root / "src", resolved_root]

    for src_rel in source_rels:
        if len(deps) >= max_deps:
            break
        loaded = read_code_file_safe(resolved_root, src_rel, ignore_pattern)
        if loaded is None:
            continue
        target, norm_rel, content = loaded
        suffix = target.suffix.lower()
        if suffix == ".py":
            found = _collect_py_deps(content, target, resolved_root, py_bases)
        elif suffix in (".kt", ".java"):
            found = _collect_jvm_deps(content, norm_rel, resolved_root)
        else:
            continue
        _append_valid_deps(
            deps,
            found,
            resolved_root,
            source_set,
            ignore_pattern,
            max_deps,
            stack=stack,
            step_text=step_text,
        )
    return list(deps)


def format_py_node_sig(lines: list[str], node: ast.stmt) -> str:
    start = max(0, node.lineno - 1)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
        end = node.body[0].lineno - 1
        if end > start:
            header = [ln.strip() for ln in lines[start : min(end, start + 8)] if ln.strip()]
            joined = " ".join(header)
            suffix = " ..." if joined.endswith(":") else ": ..."
            return _truncate_sig(f"{joined}{suffix}")
    return _truncate_sig(lines[start].strip() if start < len(lines) else "")


def _register_py_top_node(
    defs: dict[str, tuple[int, str]],
    lines: list[str],
    node: ast.stmt,
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        defs.setdefault(node.name, (node.lineno, format_py_node_sig(lines, node)))
        return
    if isinstance(node, ast.ClassDef):
        defs.setdefault(node.name, (node.lineno, format_py_node_sig(lines, node)))
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(item.name, (item.lineno, format_py_node_sig(lines, item)))
        return
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        defs.setdefault(node.target.id, (node.lineno, format_py_node_sig(lines, node)))
        return
    if isinstance(node, ast.Assign):
        sig = format_py_node_sig(lines, node)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                defs.setdefault(tgt.id, (node.lineno, sig))


def collect_py_defs(content: str) -> dict[str, tuple[int, str]]:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return {}
    lines = content.splitlines()
    defs: dict[str, tuple[int, str]] = {}
    for node in tree.body:
        _register_py_top_node(defs, lines, node)
    return defs


def collect_kt_defs(content: str, wanted: set[str]) -> dict[str, tuple[int, str]]:
    defs: dict[str, tuple[int, str]] = {}
    for lineno, line in enumerate(content.splitlines(), start=1):
        match = _KT_DECL_RE.match(line)
        if not match:
            continue
        name = match.group(1)
        if name not in wanted or name in defs:
            continue
        sig = line.strip()
        if "{" in sig:
            sig = sig[: sig.index("{")].rstrip() + " { ... }"
        defs[name] = (lineno, _truncate_sig(sig))
    return defs


def is_test_rel_path(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    path_obj = Path(norm)
    return (
        norm.startswith(("tests/", "src/test/", "src/androidTest/"))
        or "/tests/" in norm
        or "/src/test/" in norm
        or "/src/androidTest/" in norm
        or path_obj.name.startswith("test_")
        or path_obj.stem.endswith(("Test", "Tests"))
    )


def sig_contains_symbol(sig_text: str, symbol: str) -> bool:
    escaped = re.escape(symbol)
    return bool(
        re.search(rf"(?m)\b(?:def|class|fun|interface|object|val|var)\s+{escaped}\b", sig_text)
        or re.search(rf"(?m)^{escaped}\s*:", sig_text)
    )


def _collect_dep_signatures(
    resolved_root: Path,
    deps: list[str],
    *,
    labels: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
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
        label = labels.get(norm_dep, "1-hop") if labels else "1-hop"
        dep_sections.append(
            f"#### `{norm_dep}` ({label})\n{code_fence(sig, lang_for_path(dep_path))}"
        )
    return dep_sections, dep_sigs


def _merge_fallback_deps(
    resolved_root: Path,
    source_rels: list[str],
    direct_deps: list[str],
    fallback_dep_rels: list[str] | None,
    *,
    ignore_pattern: str,
    max_deps: int,
    stack: StackKind | None,
    step_text: str,
) -> tuple[list[str], dict[str, str]]:
    if not fallback_dep_rels or len(direct_deps) >= max_deps:
        return direct_deps, {}
    source_set: set[str] = set()
    for rel in source_rels:
        res = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        source_set.add(res[1].as_posix() if res is not None else rel.replace("\\", "/"))
    merged: dict[str, None] = dict.fromkeys(direct_deps)
    direct_count = len(merged)
    _append_valid_deps(
        merged,
        fallback_dep_rels,
        resolved_root,
        source_set,
        ignore_pattern,
        max_deps,
        stack=stack,
        step_text=step_text,
    )
    all_deps = list(merged)
    labels = dict.fromkeys(all_deps[direct_count:], "seed")
    return all_deps, labels


def _collect_defs_for_file(
    fpath: Path,
    content: str,
    wanted: set[str],
) -> dict[str, tuple[int, str]]:
    suffix = fpath.suffix.lower()
    if suffix == ".py":
        return collect_py_defs(content)
    if suffix in (".kt", ".kts", ".java"):
        return collect_kt_defs(content, wanted)
    return {}


def _find_unresolved_identifiers(
    resolved_root: Path,
    source_rels: list[str],
    step_text: str,
    dep_sigs: dict[str, str],
    ignore_pattern: str,
) -> list[str]:
    identifiers = extract_backtick_identifiers(step_text)
    if not identifiers:
        return []
    id_set = set(identifiers)
    defined_in_sources: set[str] = set()
    for src_rel in source_rels:
        loaded = read_code_file_safe(resolved_root, src_rel, ignore_pattern)
        if loaded is None:
            continue
        src_path, _, src_content = loaded
        defined_in_sources.update(_collect_defs_for_file(src_path, src_content, id_set).keys() & id_set)
    return [
        sym
        for sym in identifiers
        if sym not in defined_in_sources
        and not any(sig_contains_symbol(sig, sym) for sig in dep_sigs.values())
    ]


def _order_symbol_search_files(
    pool: list[str],
    source_rels: list[str],
    deps: list[str],
    ignore_pattern: str,
    *,
    stack: StackKind | None = None,
    step_text: str = "",
) -> list[str]:
    source_set = {rel.replace("\\", "/") for rel in source_rels}
    dep_set = {rel.replace("\\", "/") for rel in deps}
    ordered = [
        cand
        for cand in deps
        if cand.replace("\\", "/") not in source_set
        and Path(cand).suffix.lower() in _CODE_SUFFIXES
        and not _is_filtered_cross_stack_file(cand, stack, source_set, step_text)
    ]
    prod_files: list[str] = []
    test_files: list[str] = []
    for rel in pool:
        norm_rel = rel.replace("\\", "/")
        if (
            norm_rel in source_set
            or norm_rel in dep_set
            or Path(norm_rel).suffix.lower() not in _CODE_SUFFIXES
        ):
            continue
        if is_ignored_repo_path(rel, ignore_pattern):
            continue
        if _is_filtered_cross_stack_file(norm_rel, stack, source_set, step_text):
            continue
        target_bucket = test_files if is_test_rel_path(rel) else prod_files
        target_bucket.append(rel)
    ordered.extend(prod_files)
    ordered.extend(test_files)
    return ordered


def _record_file_symbol_hits(
    file_defs: dict[str, tuple[int, str]],
    norm_rel: str,
    remaining_set: set[str],
    hits_by_sym: dict[str, list[tuple[str, int, str]]],
) -> None:
    for sym in list(remaining_set):
        if sym not in file_defs:
            continue
        lineno, sig = file_defs[sym]
        hits_by_sym.setdefault(sym, []).append((norm_rel, lineno, sig))
        if len(hits_by_sym[sym]) >= 2:
            remaining_set.discard(sym)


def _scan_symbol_hits(
    resolved_root: Path,
    ordered_files: list[str],
    remaining: list[str],
    ignore_pattern: str,
) -> dict[str, list[tuple[str, int, str]]]:
    remaining_set = set(remaining)
    hits_by_sym: dict[str, list[tuple[str, int, str]]] = {}
    scanned = 0
    for rel in ordered_files:
        if scanned >= _MAX_SYMBOL_SCAN_FILES or not remaining_set:
            break
        loaded = read_code_file_safe(resolved_root, rel, ignore_pattern)
        if loaded is None:
            continue
        scanned += 1
        fpath, norm_rel, content = loaded
        if not any(sym in content for sym in remaining_set):
            continue
        file_defs = _collect_defs_for_file(fpath, content, remaining_set)
        _record_file_symbol_hits(file_defs, norm_rel, remaining_set, hits_by_sym)
    return hits_by_sym


def _format_symbol_hit_lines(
    remaining: list[str],
    hits_by_sym: dict[str, list[tuple[str, int, str]]],
    max_symbol_hits: int,
) -> list[str]:
    lines: list[str] = []
    for sym in remaining:
        for norm_rel, lineno, sig in hits_by_sym.get(sym, []):
            lines.append(f"- `{sym}` (`{norm_rel}:{lineno}`): `{sig}`")
            if len(lines) >= max_symbol_hits:
                return lines
    return lines


def build_step_context_block(
    repo_root: Path,
    source_rels: list[str],
    step_text: str,
    *,
    ignore_pattern: str = "",
    git_root: Path | None = None,
    max_deps: int = 8,
    max_symbol_hits: int = 12,
    stack: StackKind | None = None,
    fallback_dep_rels: list[str] | None = None,
) -> str:
    resolved_root = repo_root.resolve()
    deps = resolve_1hop_dependencies(
        resolved_root,
        source_rels,
        ignore_pattern=ignore_pattern,
        max_deps=max_deps,
        stack=stack,
        step_text=step_text,
    )
    deps, dep_labels = _merge_fallback_deps(
        resolved_root,
        source_rels,
        deps,
        fallback_dep_rels,
        ignore_pattern=ignore_pattern,
        max_deps=max_deps,
        stack=stack,
        step_text=step_text,
    )
    dep_sections, dep_sigs = _collect_dep_signatures(resolved_root, deps, labels=dep_labels)
    remaining = _find_unresolved_identifiers(
        resolved_root,
        source_rels,
        step_text,
        dep_sigs,
        ignore_pattern,
    )
    symbol_lines: list[str] = []
    if remaining:
        pool = git_ls_files(git_root) if git_root else walk_repo_files(resolved_root)
        ordered = _order_symbol_search_files(
            pool,
            source_rels,
            deps,
            ignore_pattern,
            stack=stack,
            step_text=step_text,
        )
        hits_by_sym = _scan_symbol_hits(resolved_root, ordered, remaining, ignore_pattern)
        symbol_lines = _format_symbol_hit_lines(remaining, hits_by_sym, max_symbol_hits)

    if not dep_sections and not symbol_lines:
        return ""
    parts = ["### Active step dependencies and symbols"]
    parts.extend(dep_sections)
    if symbol_lines:
        parts.append("#### Symbols from active step\n" + "\n".join(symbol_lines))
    return "\n\n".join(parts)
