from __future__ import annotations

import ast
import re
from pathlib import Path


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
        is_member = (brace_depth <= 1) and not re.match(r"^(?:private|protected)\b", st) and bool(
            re.match(
                r"^(?:(?:override|suspend|inline|operator|infix|open|abstract|internal|public|const)\s+)*"
                r"(?:fun|val|var)\s+",
                st,
            )
        )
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
            elif (
                re.search(r"\bfun\s+", st)
                and "=" in clean_ln
                and "->" not in clean_ln.split("=", 1)[1][:10]
            ):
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


def extract_signatures(file_path: Path, max_lines: int = 50) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".py":
        return extract_python_signatures(file_path, max_lines=max_lines)
    if suffix in (".kt", ".java", ".kts"):
        return extract_kotlin_signatures(file_path, max_lines=max_lines)
    return ""
