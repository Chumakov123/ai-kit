from __future__ import annotations

import ast
import difflib
from pathlib import Path

from ai_kit.core.kotlin_compress import compress_kotlin_source


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text_normalized(file_path: Path) -> str | None:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _normalize_newlines(raw)


def extract_kotlin_signatures(file_path: Path, max_lines: int = 38) -> str:
    raw = _read_text_normalized(file_path)
    if raw is None:
        return ""
    return compress_kotlin_source(raw, mode="api", max_lines=max_lines)


def _format_py_arg(arg: ast.arg, default: ast.expr | None = None, prefix: str = "") -> str:
    text = f"{prefix}{arg.arg}"
    if arg.annotation is not None:
        text += f": {ast.unparse(arg.annotation)}"
    if default is not None:
        text += f" = {ast.unparse(default)}"
    return text


def _collect_py_args(args: ast.arguments) -> list[str]:
    parts: list[str] = []
    posonly = list(args.posonlyargs)
    all_pos = posonly + list(args.args)
    defaults_offset = len(all_pos) - len(args.defaults)

    for idx, arg in enumerate(all_pos):
        d_idx = idx - defaults_offset
        default = args.defaults[d_idx] if d_idx >= 0 else None
        parts.append(_format_py_arg(arg, default=default))
        if posonly and idx == len(posonly) - 1:
            parts.append("/")

    if args.vararg is not None:
        parts.append(_format_py_arg(args.vararg, prefix="*"))
    elif args.kwonlyargs:
        parts.append("*")

    for kw, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        parts.append(_format_py_arg(kw, default=kw_def))

    if args.kwarg is not None:
        parts.append(_format_py_arg(args.kwarg, prefix="**"))
    return parts


def _node_span(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> tuple[int, int]:
    start = min((d.lineno for d in node.decorator_list), default=node.lineno)
    end = node.end_lineno if node.end_lineno is not None else node.lineno
    return start, end


def _format_py_func_sig(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    indent: str = "",
) -> list[str]:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_str = ", ".join(_collect_py_args(node.args))
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    start, end = _node_span(node)
    lines = [f"{indent}@{ast.unparse(d)}" for d in node.decorator_list]
    lines.append(f"{indent}{prefix}{node.name}({args_str}){ret}: ...  # [L{start}-L{end}]")
    return lines


def _format_py_class_member(item: ast.stmt, indent: str) -> list[str]:
    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
        ann = ast.unparse(item.annotation)
        val = f" = {ast.unparse(item.value)}" if item.value is not None else ""
        return [f"{indent}{item.target.id}: {ann}{val}"]
    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _format_py_func_sig(item, indent=indent)
    if isinstance(item, ast.ClassDef):
        return _format_py_class_sig(item, indent=indent)
    return []


def _format_py_class_sig(node: ast.ClassDef, indent: str = "") -> list[str]:
    lines = [f"{indent}@{ast.unparse(dec)}" for dec in node.decorator_list]
    base_parts = [ast.unparse(b) for b in node.bases]
    for kw in node.keywords:
        val = ast.unparse(kw.value)
        base_parts.append(f"{kw.arg}={val}" if kw.arg else f"**{val}")
    bases = f"({', '.join(base_parts)})" if base_parts else ""
    start, end = _node_span(node)
    lines.append(f"{indent}class {node.name}{bases}:  # [L{start}-L{end}]")
    member_indent = f"{indent}    "
    members: list[str] = []
    for item in node.body:
        members.extend(_format_py_class_member(item, indent=member_indent))
    lines.extend(members or [f"{member_indent}..."])
    return lines


def _format_py_top_node(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [ast.unparse(node)]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _format_py_func_sig(node)
    if isinstance(node, ast.ClassDef):
        return _format_py_class_sig(node)
    if isinstance(node, ast.AnnAssign):
        target = ast.unparse(node.target)
        ann = ast.unparse(node.annotation)
        suffix = " = ..." if node.value is not None else ""
        return [f"{target}: {ann}{suffix}"]
    if isinstance(node, ast.Assign):
        targets = " = ".join(ast.unparse(t) for t in node.targets)
        return [f"{targets} = ..."]
    return []


def _truncate_lines(lines: list[str], max_lines: int | None) -> str:
    if max_lines is not None and len(lines) > max_lines:
        return "\n".join([*lines[:max_lines], "# ... [truncated]"])
    return "\n".join(lines)


def _collect_skeleton_lines(body: list[ast.stmt], max_lines: int | None) -> list[str]:
    out: list[str] = []
    for node in body:
        node_lines = _format_py_top_node(node)
        if not node_lines:
            continue
        if max_lines is not None and len(out) + len(node_lines) > max_lines:
            remaining = max_lines - len(out)
            if remaining > 0:
                out.extend(node_lines[:remaining])
            out.append("# ... [truncated]")
            return out
        out.extend(node_lines)
    return out


def format_python_skeleton(source: str, max_lines: int | None = None) -> str:
    normalized = _normalize_newlines(source)
    if not normalized.strip() or (max_lines is not None and max_lines <= 0):
        return ""

    try:
        tree = ast.parse(normalized)
    except (SyntaxError, ValueError):
        return _truncate_lines(normalized.splitlines(), max_lines)

    return "\n".join(_collect_skeleton_lines(tree.body, max_lines))


def extract_python_signatures(file_path: Path, max_lines: int | None = 45) -> str:
    raw = _read_text_normalized(file_path)
    if raw is None:
        return ""
    return format_python_skeleton(raw, max_lines=max_lines)


def extract_signatures(file_path: Path, max_lines: int | None = 50) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".py":
        return extract_python_signatures(file_path, max_lines=max_lines)
    if suffix in (".kt", ".java", ".kts"):
        return extract_kotlin_signatures(
            file_path,
            max_lines=max_lines if max_lines is not None else 100_000,
        )
    return ""


def _iter_assign_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_iter_assign_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _iter_assign_names(target.value)
    return []


def _stmt_line_span(node: ast.stmt) -> tuple[int, int]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return _node_span(node)
    end = node.end_lineno if node.end_lineno is not None else node.lineno
    return node.lineno, end


def _collect_scope_symbols(
    body: list[ast.stmt],
) -> dict[str, list[tuple[ast.stmt, tuple[int, int]]]]:
    symbols: dict[str, list[tuple[ast.stmt, tuple[int, int]]]] = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.setdefault(node.name, []).append((node, _node_span(node)))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.setdefault(node.target.id, []).append((node, _stmt_line_span(node)))
        elif isinstance(node, ast.Assign):
            span = _stmt_line_span(node)
            names = dict.fromkeys(
                name for target in node.targets for name in _iter_assign_names(target)
            )
            for name in names:
                symbols.setdefault(name, []).append((node, span))
    return symbols


def _suggest_symbol_names(name: str, candidates: list[str], prefix: str = "") -> list[str]:
    if not candidates:
        return []
    by_lower: dict[str, list[str]] = {}
    for cand in candidates:
        by_lower.setdefault(cand.casefold(), []).append(cand)
    suggestions: list[str] = []
    for key in difflib.get_close_matches(name.casefold(), list(by_lower), n=3, cutoff=0.5):
        for orig in sorted(by_lower[key]):
            full = f"{prefix}.{orig}" if prefix else orig
            if full not in suggestions:
                suggestions.append(full)
                if len(suggestions) >= 3:
                    return suggestions
    return suggestions


def _format_missing_symbol(
    full_symbol: str,
    missing_part: str,
    available: list[str],
    prefix: str = "",
) -> str:
    suggestions = _suggest_symbol_names(missing_part, available, prefix=prefix)
    if suggestions:
        joined = ", ".join(suggestions)
        return f"Symbol '{full_symbol}' not found. Did you mean: {joined}?"
    return f"Symbol '{full_symbol}' not found."


def _format_ambiguous_symbol(
    label: str,
    matches: list[tuple[ast.stmt, tuple[int, int]]],
) -> str:
    ranges = ", ".join(f"L{start}-L{end}" for _, (start, end) in matches)
    return f"Ambiguous symbol '{label}': multiple definitions at lines {ranges}."


def _parse_symbol_parts(symbol: str) -> tuple[str, list[str] | None, str | None]:
    sym = symbol.strip()
    if not sym:
        return sym, None, "Symbol name is empty."
    parts = sym.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        return sym, None, f"Invalid symbol '{sym}'."
    return sym, parts, None


def _walk_symbol_parts(
    body: list[ast.stmt],
    sym: str,
    parts: list[str],
) -> tuple[tuple[int, int] | None, str | None]:
    for idx, part in enumerate(parts):
        prefix = ".".join(parts[:idx])
        label = f"{prefix}.{part}" if prefix else part
        symbols = _collect_scope_symbols(body)
        matches = symbols.get(part)
        if not matches:
            return None, _format_missing_symbol(sym, part, list(symbols), prefix=prefix)
        if len(matches) > 1:
            return None, _format_ambiguous_symbol(label, matches)
        node, span = matches[0]
        if idx == len(parts) - 1:
            return span, None
        if not isinstance(node, ast.ClassDef):
            return None, f"Symbol '{label}' is not a class; cannot resolve '{sym}'."
        body = node.body
    return None, f"Symbol '{sym}' not found."


def resolve_python_symbol_range(
    source: str,
    symbol: str,
) -> tuple[tuple[int, int] | None, str | None]:
    """Resolve a Python symbol (including dotted Class.method) to its (start, end) lines."""
    sym, parts, err = _parse_symbol_parts(symbol)
    if err is not None or parts is None:
        return None, err

    normalized = _normalize_newlines(source)
    try:
        tree = ast.parse(normalized)
    except SyntaxError as exc:
        line_info = f" (line {exc.lineno})" if exc.lineno is not None else ""
        return None, f"SyntaxError while parsing Python source: {exc.msg}{line_info}."
    except ValueError as exc:
        return None, f"ValueError while parsing Python source: {exc}."

    return _walk_symbol_parts(tree.body, sym, parts)
