from __future__ import annotations

import ast
from pathlib import Path

from ai_kit.core.kotlin_compress import compress_kotlin_source


def _read_text_normalized(file_path: Path) -> str | None:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return raw.replace("\r\n", "\n").replace("\r", "\n")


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


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_str = ", ".join(_collect_py_args(node.args))
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    decs = [f"{indent}@{ast.unparse(d)}" for d in node.decorator_list]
    sig = f"{indent}{prefix}{node.name}({args_str}){ret}: ..."
    return "\n".join([*decs, sig]) if decs else sig


def _format_py_class_member(item: ast.stmt) -> str | None:
    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
        ann = ast.unparse(item.annotation)
        val = f" = {ast.unparse(item.value)}" if item.value is not None else ""
        return f"    {item.target.id}: {ann}{val}"
    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
        not item.name.startswith("_") or item.name in ("__init__", "__call__")
    ):
        return _format_py_func_sig(item, indent="    ")
    return None


def _format_py_class_sig(node: ast.ClassDef) -> list[str]:
    lines = [f"@{ast.unparse(dec)}" for dec in node.decorator_list]
    bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
    lines.append(f"class {node.name}{bases}:")
    members = [m for item in node.body if (m := _format_py_class_member(item)) is not None]
    lines.extend(members or ["    ..."])
    return lines


def _format_py_top_node(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [] if node.name.startswith("_") else [_format_py_func_sig(node)]
    if isinstance(node, ast.ClassDef):
        return _format_py_class_sig(node)
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and not node.target.id.startswith("_")
    ):
        return [f"{node.target.id}: {ast.unparse(node.annotation)} = ..."]
    return []


def extract_python_signatures(file_path: Path, max_lines: int = 45) -> str:
    raw = _read_text_normalized(file_path)
    if raw is None:
        return ""
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return "\n".join(raw.splitlines()[:max_lines])

    out: list[str] = []
    for node in tree.body:
        out.extend(_format_py_top_node(node))
        if len(out) >= max_lines:
            out = out[:max_lines]
            out.append("# ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


def extract_signatures(file_path: Path, max_lines: int = 50) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".py":
        return extract_python_signatures(file_path, max_lines=max_lines)
    if suffix in (".kt", ".java", ".kts"):
        return extract_kotlin_signatures(file_path, max_lines=max_lines)
    return ""
