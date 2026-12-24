from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

_KT_TYPE_RE = re.compile(
    r"^(?:(?:public|internal|open|abstract|sealed|data|value|enum|annotation|fun)\s+)*"
    r"(?:class|interface|object)\s+[A-Z]"
)
_KT_VISIBILITY_RE = re.compile(r"^(?:private|protected)\b")
_KT_MEMBER_RE = re.compile(
    r"^(?:(?:override|suspend|inline|operator|infix|open|abstract|internal|public|const)\s+)*"
    r"(?:fun|val|var)\s+"
)
_KT_ENUM_ENTRY_RE = re.compile(r"^[A-Z][A-Z0-9_]*\s*[,(;]?")
_KT_FUN_RE = re.compile(r"\bfun\s+")


@dataclass
class _KotlinScanState:
    in_multiline_comment: bool = False
    in_header_params: bool = False
    paren_depth: int = 0
    brace_depth: int = 0


def _should_skip_kotlin_line(st: str, state: _KotlinScanState) -> bool:
    if state.in_multiline_comment:
        if "*/" in st:
            state.in_multiline_comment = False
        return True
    if st.startswith("/*"):
        state.in_multiline_comment = "*/" not in st
        return True
    return not st or st.startswith(("//", "import "))


def _clean_kotlin_decl(ln: str, st: str) -> str:
    clean_ln = ln.rstrip()
    if not _KT_FUN_RE.search(st):
        return clean_ln
    if "{" in clean_ln:
        return clean_ln[: clean_ln.index("{")].rstrip() + " { ... }"
    if "=" in clean_ln and "->" not in clean_ln.split("=", 1)[1][:10]:
        return clean_ln[: clean_ln.index("=")].rstrip() + " = ..."
    return clean_ln


def _is_kotlin_signature_line(st: str, brace_depth: int, out: list[str]) -> bool:
    if _KT_TYPE_RE.match(st):
        return True
    if (
        brace_depth <= 1
        and not _KT_VISIBILITY_RE.match(st)
        and _KT_MEMBER_RE.match(st)
    ):
        return True
    return (
        brace_depth == 1
        and bool(_KT_ENUM_ENTRY_RE.match(st))
        and any("enum class" in line for line in out)
    )


def _process_kotlin_line(
    ln: str,
    st: str,
    state: _KotlinScanState,
    out: list[str],
) -> None:
    if state.in_header_params:
        out.append(ln.rstrip())
        state.paren_depth += st.count("(") - st.count(")")
        state.brace_depth += st.count("{") - st.count("}")
        if state.paren_depth <= 0:
            state.in_header_params = False
        return

    brace_delta = st.count("{") - st.count("}")
    if _is_kotlin_signature_line(st, state.brace_depth, out):
        out.append(_clean_kotlin_decl(ln, st))
        paren_delta = st.count("(") - st.count(")")
        if "(" in st and paren_delta > 0:
            state.in_header_params = True
            state.paren_depth = paren_delta
        state.brace_depth += brace_delta
        return

    state.brace_depth = max(state.brace_depth + brace_delta, 0)


def extract_kotlin_signatures(file_path: Path, max_lines: int = 38) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[str] = []
    state = _KotlinScanState()

    for ln in raw:
        st = ln.strip()
        if _should_skip_kotlin_line(st, state):
            continue
        if st.startswith("package "):
            out.append(st)
            continue
        _process_kotlin_line(ln, st, state, out)
        if len(out) >= max_lines:
            out.append("// ... [сигнатуры обрезаны]")
            break
    return "\n".join(out)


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
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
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
