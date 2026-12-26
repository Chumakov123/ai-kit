from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_TRUNCATED_MARKER = "// ... [сигнатуры обрезаны]"
_SEPARATOR_MARKER = "⋮----"

_VISIBILITY_MODIFIERS = frozenset({"public", "private", "protected", "internal"})

_MODIFIERS = frozenset(
    {
        "public",
        "private",
        "protected",
        "internal",
        "open",
        "abstract",
        "final",
        "override",
        "sealed",
        "data",
        "inner",
        "enum",
        "annotation",
        "value",
        "inline",
        "noinline",
        "crossinline",
        "reified",
        "tailrec",
        "operator",
        "infix",
        "suspend",
        "external",
        "expect",
        "actual",
        "lateinit",
        "const",
        "vararg",
        "companion",
    }
)

_TYPE_KEYWORDS = frozenset({"class", "interface", "object"})
_DECL_KEYWORDS = frozenset({"fun", "val", "var", "typealias", "constructor", "init"})

_TWO_CHAR_SYMBOLS = frozenset(
    {
        "->",
        "::",
        "==",
        "!=",
        "<=",
        ">=",
        "&&",
        "||",
        "?.",
        "!!",
        "?:",
        "..",
        "+=",
        "-=",
        "*=",
        "/=",
        "%=",
    }
)

_EXPR_PREV_CONTINUATION = frozenset(
    {
        "=",
        "->",
        "+",
        "-",
        "*",
        "/",
        "%",
        "&&",
        "||",
        "?:",
        "?.",
        ".",
        "::",
        ",",
        ":",
        "==",
        "!=",
        "<",
        ">",
        "<=",
        ">=",
        "..",
        "+=",
        "-=",
        "*=",
        "/=",
        "%=",
        "as",
        "is",
        "in",
        "!in",
        "!is",
        "by",
        "return",
        "throw",
        "else",
        "if",
        "when",
        "try",
        "catch",
        "finally",
        "while",
        "do",
        "for",
    }
)

_EXPR_NEXT_CONTINUATION = frozenset(
    {
        ".",
        "?.",
        "::",
        "else",
        "catch",
        "finally",
        "+",
        "-",
        "*",
        "/",
        "%",
        "&&",
        "||",
        "?:",
        "==",
        "!=",
        "<=",
        ">=",
        "<",
        ">",
        "..",
        "as",
        "is",
        "!is",
        "in",
        "!in",
    }
)

_TYPE_PREV_CONT = frozenset({"(", "[", "<", ",", ":", ".", "?.", "::", "where", "by", "->", "?"})
_TYPE_NEXT_CONT = frozenset({":", "where", "by", "{", ",", ".", "?.", "?", "->", "(", "<"})

_FUN_PREV_CONT = frozenset({"(", "[", "<", ",", ":", ".", "?.", "::", "where", "->", "?", "*"})
_FUN_NEXT_CONT = frozenset({":", "where", "->", ".", "?.", "?", "<", "=", "{"})

_PROP_PREV_CONT = frozenset({"(", "[", "<", ",", ":", ".", "?.", "::", "->", "?", "by"})
_PROP_NEXT_CONT = frozenset({":", "->", ".", "?.", "?", "=", "by", "{"})

_TYPEALIAS_PREV_CONT = frozenset({"=", ":", "->", "<", ",", ".", "?", "typealias"})
_TYPEALIAS_NEXT_CONT = frozenset({"=", ".", "?", "->", "<"})

_USE_SITE_TARGETS = frozenset(
    {"file", "get", "set", "field", "property", "param", "setparam", "delegate", "receiver"}
)

TokenKind = Literal["ident", "symbol", "string", "char", "number", "comment", "newline"]
ScopeKind = Literal["type", "enum"]


@dataclass(slots=True)
class _Token:
    kind: TokenKind
    text: str
    start: int
    end: int
    line: int
    end_line: int


@dataclass(slots=True)
class _Scope:
    kind: ScopeKind
    indent: str
    kept: bool
    enum_entries_done: bool = False
    last_was_property: bool = False
    last_property_kept: bool = False


def _scan_line_comment(source: str, i: int) -> int:
    end = source.find("\n", i + 2)
    return len(source) if end == -1 else end


def _scan_block_comment(source: str, i: int, line: int) -> tuple[int, int]:
    n = len(source)
    depth = 1
    i += 2
    while i < n and depth > 0:
        two = source[i : i + 2]
        if two == "/*":
            depth += 1
            i += 2
        elif two == "*/":
            depth -= 1
            i += 2
        else:
            if source[i] == "\n":
                line += 1
            i += 1
    return i, line


def _scan_char_literal(source: str, i: int, line: int) -> tuple[int, int]:
    n = len(source)
    i += 1
    while i < n:
        ch = source[i]
        if ch == "\\":
            if i + 1 < n and source[i + 1] == "\n":
                line += 1
            i += 2 if i + 1 < n else 1
        elif ch == "'":
            return i + 1, line
        elif ch == "\n":
            return i, line
        else:
            i += 1
    return n, line


def _scan_backtick_ident(source: str, i: int) -> int:
    n = len(source)
    i += 1
    while i < n:
        ch = source[i]
        if ch == "`":
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _step_normal_string(
    source: str, i: int, line: int, stack: list[tuple[str, int]]
) -> tuple[int, int]:
    ch = source[i]
    if ch == "\\":
        if i + 1 < len(source) and source[i + 1] == "\n":
            line += 1
        return i + (2 if i + 1 < len(source) else 1), line
    if ch == "$" and i + 1 < len(source) and source[i + 1] == "{":
        stack.append(("expr", 1))
        return i + 2, line
    if ch == '"':
        stack.pop()
        return i + 1, line
    if ch == "\n":
        # Unclosed normal string literal; stop before newline to avoid swallowing file.
        stack.pop()
        return i, line
    return i + 1, line


def _step_raw_string(
    source: str, i: int, line: int, stack: list[tuple[str, int]]
) -> tuple[int, int]:
    if source.startswith('"""', i):
        # In Kotlin, a run of >= 3 quotes closes the raw string;
        # the leading (run_len - 3) quotes belong to the string content.
        q_end = i + 3
        n = len(source)
        while q_end < n and source[q_end] == '"':
            q_end += 1
        stack.pop()
        return q_end, line
    if source.startswith("${", i):
        stack.append(("expr", 1))
        return i + 2, line
    if source[i] == "\n":
        line += 1
    return i + 1, line


def _step_template_brace(
    i: int, line: int, ch: str, stack: list[tuple[str, int]]
) -> tuple[int, int]:
    _, depth = stack[-1]
    if ch == "{":
        stack[-1] = ("expr", depth + 1)
    elif ch == "}":
        if depth <= 1:
            stack.pop()
        else:
            stack[-1] = ("expr", depth - 1)
    return i + 1, line


def _step_template_expr(
    source: str, i: int, line: int, stack: list[tuple[str, int]]
) -> tuple[int, int]:
    ch = source[i]
    if ch == "\n":
        return i + 1, line + 1
    if source.startswith("//", i):
        return _scan_line_comment(source, i), line
    if source.startswith("/*", i):
        return _scan_block_comment(source, i, line)
    if ch == "'":
        return _scan_char_literal(source, i, line)
    if ch == "`":
        return _scan_backtick_ident(source, i), line
    if source.startswith('"""', i):
        stack.append(("raw", 0))
        return i + 3, line
    if ch == '"':
        stack.append(("normal", 0))
        return i + 1, line
    return _step_template_brace(i, line, ch, stack)


def _scan_string_or_template(source: str, i: int, line: int) -> tuple[int, int]:
    """Scan a Kotlin normal or raw string including arbitrarily nested ${...} templates."""
    n = len(source)
    if source.startswith('"""', i):
        stack: list[tuple[str, int]] = [("raw", 0)]
        i += 3
    else:
        stack = [("normal", 0)]
        i += 1
    steppers = {
        "normal": _step_normal_string,
        "raw": _step_raw_string,
        "expr": _step_template_expr,
    }
    while i < n and stack:
        i, line = steppers[stack[-1][0]](source, i, line, stack)
    return i, line


def _read_comment_or_literal(
    source: str, i: int, line: int
) -> tuple[_Token, int, int] | None:
    ch = source[i]
    if source.startswith("//", i):
        end = _scan_line_comment(source, i)
        return _Token("comment", source[i:end], i, end, line, line), end, line
    if source.startswith("/*", i):
        end, end_line = _scan_block_comment(source, i, line)
        return _Token("comment", source[i:end], i, end, line, end_line), end, end_line
    if ch == "'":
        end, end_line = _scan_char_literal(source, i, line)
        return _Token("char", source[i:end], i, end, line, end_line), end, end_line
    if ch == '"':
        end, end_line = _scan_string_or_template(source, i, line)
        return _Token("string", source[i:end], i, end, line, end_line), end, end_line
    if ch == "`":
        end = _scan_backtick_ident(source, i)
        return _Token("ident", source[i:end], i, end, line, line), end, line
    return None


def _scan_word_end(source: str, i: int) -> int:
    n = len(source)
    end = i + 1
    while end < n and (source[end].isalnum() or source[end] == "_"):
        end += 1
    return end


def _read_word_or_symbol(source: str, i: int, line: int) -> tuple[_Token, int]:
    ch = source[i]
    if ch.isalpha() or ch == "_":
        end = _scan_word_end(source, i)
        return _Token("ident", source[i:end], i, end, line, line), end
    if ch.isdigit():
        end = _scan_word_end(source, i)
        return _Token("number", source[i:end], i, end, line, line), end
    two = source[i : i + 2]
    if two in _TWO_CHAR_SYMBOLS:
        return _Token("symbol", two, i, i + 2, line, line), i + 2
    return _Token("symbol", ch, i, i + 1, line, line), i + 1


def _tokenize_kotlin(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1

    while i < n:
        ch = source[i]
        if ch == "\n":
            tokens.append(_Token("newline", "\n", i, i + 1, line, line))
            line += 1
            i += 1
            continue
        if ch in (" ", "\t", "\f", "\v"):
            i += 1
            continue
        lit = _read_comment_or_literal(source, i, line)
        if lit is not None:
            tok, i, line = lit
            tokens.append(tok)
            continue
        tok, i = _read_word_or_symbol(source, i, line)
        tokens.append(tok)

    return tokens


def _is_keyword(tok: _Token, word: str | frozenset[str]) -> bool:
    if tok.kind != "ident" or tok.text.startswith("`"):
        return False
    return tok.text == word if isinstance(word, str) else tok.text in word


def _next_significant(tokens: list[_Token], idx: int) -> int | None:
    n = len(tokens)
    while idx < n and tokens[idx].kind in ("comment", "newline"):
        idx += 1
    return idx if idx < n else None


def _next_non_comment(tokens: list[_Token], idx: int) -> int | None:
    n = len(tokens)
    while idx < n and tokens[idx].kind == "comment":
        idx += 1
    return idx if idx < n else None


def _line_indent(source: str, offset: int) -> tuple[str, bool]:
    """Return (indent_str, is_at_line_start) for the token starting at offset."""
    line_start = source.rfind("\n", 0, offset) + 1
    prefix = source[line_start:offset]
    if all(c in (" ", "\t") for c in prefix):
        return prefix, True
    return "", False


def _format_slice(source: str, start: int, end: int, fallback_indent: str) -> str:
    raw = source[start:end]
    indent, at_line_start = _line_indent(source, start)
    lines = [ln.rstrip() for ln in raw.split("\n")]
    if at_line_start:
        lines[0] = f"{indent}{lines[0]}"
    else:
        lines[0] = f"{fallback_indent}{lines[0].lstrip()}"
    return "\n".join(lines)


def _skip_balanced(tokens: list[_Token], idx: int, open_sym: str, close_sym: str) -> int:
    n = len(tokens)
    if idx >= n or tokens[idx].kind != "symbol" or tokens[idx].text != open_sym:
        return idx
    depth = 1
    idx += 1
    while idx < n and depth > 0:
        tok = tokens[idx]
        if tok.kind == "symbol":
            if tok.text == open_sym:
                depth += 1
            elif tok.text == close_sym:
                depth -= 1
        idx += 1
    return idx


def _skip_braced_body(tokens: list[_Token], idx: int) -> int:
    return _skip_balanced(tokens, idx, "{", "}")


def _consume_use_site_target(tokens: list[_Token], idx: int) -> tuple[int, int, bool] | None:
    if tokens[idx].kind != "ident" or tokens[idx].text not in _USE_SITE_TARGETS:
        return None
    after_ident = _next_non_comment(tokens, idx + 1)
    if (
        after_ident is None
        or tokens[after_ident].kind != "symbol"
        or tokens[after_ident].text != ":"
    ):
        return None
    is_file = tokens[idx].text == "file"
    nxt = _next_non_comment(tokens, after_ident + 1)
    return after_ident, (len(tokens) if nxt is None else nxt), is_file


def _consume_qualified_name(tokens: list[_Token], idx: int) -> tuple[int, int]:
    last_idx = idx
    idx += 1
    while True:
        dot_i = _next_non_comment(tokens, idx)
        if dot_i is None or tokens[dot_i].kind != "symbol" or tokens[dot_i].text != ".":
            break
        name_i = _next_non_comment(tokens, dot_i + 1)
        if name_i is None or tokens[name_i].kind != "ident":
            break
        last_idx = name_i
        idx = name_i + 1
    return last_idx, idx


def _consume_optional_group(
    tokens: list[_Token],
    idx: int,
    last_idx: int,
    open_sym: str,
    close_sym: str,
) -> tuple[int, int]:
    nxt = _next_non_comment(tokens, idx)
    if nxt is not None and tokens[nxt].kind == "symbol" and tokens[nxt].text == open_sym:
        end_idx = _skip_balanced(tokens, nxt, open_sym, close_sym)
        return end_idx - 1, end_idx
    return last_idx, idx


def _consume_annotation(tokens: list[_Token], idx: int) -> tuple[int, int, bool]:
    """Consume one annotation starting at '@'.

    Returns (last_sig_idx, next_idx, is_file_target).
    """
    n = len(tokens)
    last_idx = idx
    nxt = _next_non_comment(tokens, idx + 1)
    if nxt is None:
        return last_idx, n, False
    idx = nxt
    is_file = False

    target = _consume_use_site_target(tokens, idx)
    if target is not None:
        last_idx, idx, is_file = target
        if idx >= n:
            return last_idx, n, is_file

    if tokens[idx].kind == "symbol" and tokens[idx].text == "[":
        end_idx = _skip_balanced(tokens, idx, "[", "]")
        return max(last_idx, end_idx - 1), end_idx, is_file

    if tokens[idx].kind == "ident":
        last_idx, idx = _consume_qualified_name(tokens, idx)

    last_idx, idx = _consume_optional_group(tokens, idx, last_idx, "<", ">")
    last_idx, idx = _consume_optional_group(tokens, idx, last_idx, "(", ")")
    return last_idx, idx, is_file


_INIT_DEPTH_DELTA: dict[str, tuple[int, int]] = {
    "(": (0, 1),
    ")": (0, -1),
    "[": (1, 1),
    "]": (1, -1),
}


def _is_continuation_at_newline(
    tokens: list[_Token],
    idx: int,
    prev_tok: _Token | None,
    prev_cont: frozenset[str],
    next_cont: frozenset[str],
) -> tuple[bool, int | None]:
    nxt_i = _next_significant(tokens, idx + 1)
    if nxt_i is None:
        return False, None
    nxt = tokens[nxt_i]
    if prev_tok is not None and prev_tok.text in prev_cont and prev_tok.kind in ("symbol", "ident"):
        return True, nxt_i
    if nxt.text in next_cont and nxt.kind in ("symbol", "ident"):
        return True, nxt_i
    return False, nxt_i


def _update_init_depth(text: str, depth: list[int]) -> int | None:
    delta = _INIT_DEPTH_DELTA.get(text)
    if delta is not None:
        slot, step = delta
        depth[slot] = max(0, depth[slot] + step)
        return None
    if text == "{":
        depth[2] += 1
        return None
    is_top = not any(depth)
    if text == "}":
        if is_top:
            return 0
        depth[2] -= 1
        return None
    if text == ";" and is_top:
        return 1
    return None


def _init_newline_action(tokens: list[_Token], idx: int, last_sig: _Token | None) -> int | None:
    cont, nxt_i = _is_continuation_at_newline(
        tokens, idx, last_sig, _EXPR_PREV_CONTINUATION, _EXPR_NEXT_CONTINUATION
    )
    if nxt_i is None:
        return len(tokens)
    nxt = tokens[nxt_i]
    if nxt.kind == "symbol" and nxt.text in ("}", ";"):
        return nxt_i
    return None if (last_sig is None or cont) else idx + 1


def _step_initializer(
    tokens: list[_Token], idx: int, depth: list[int], last_sig: _Token | None
) -> tuple[int | None, _Token | None]:
    tok = tokens[idx]
    if tok.kind == "symbol":
        stop_off = _update_init_depth(tok.text, depth)
        return (None if stop_off is None else idx + stop_off), tok
    if tok.kind == "newline" and not any(depth):
        return _init_newline_action(tokens, idx, last_sig), last_sig
    return None, (last_sig if tok.kind in ("comment", "newline") else tok)


def _skip_initializer(tokens: list[_Token], idx: int) -> int:
    """Skip an '= ...' expression body or initializer starting at '='."""
    n = len(tokens)
    if idx < n and tokens[idx].kind == "symbol" and tokens[idx].text == "=":
        idx += 1
    depth = [0, 0, 0]
    last_sig: _Token | None = None
    while idx < n:
        stop_idx, last_sig = _step_initializer(tokens, idx, depth, last_sig)
        if stop_idx is not None:
            return stop_idx
        idx += 1
    return idx


@dataclass(slots=True)
class _HeaderSpec:
    prev_cont: frozenset[str]
    next_cont: frozenset[str]
    stop_on_eq: bool
    stop_on_brace: bool


def _header_terminator(text: str, spec: _HeaderSpec, idx: int) -> tuple[int, str] | None:
    if text == "{" and spec.stop_on_brace:
        return idx, "{"
    if text == "=" and spec.stop_on_eq:
        return idx, "="
    if text == ";":
        return idx + 1, ";"
    if text == "}":
        return idx, "}"
    return None


def _update_header_depth(
    text: str, depth: list[int], spec: _HeaderSpec, idx: int
) -> tuple[int, str] | None:
    delta = _INIT_DEPTH_DELTA.get(text)
    if delta is not None:
        slot, step = delta
        depth[slot] = max(0, depth[slot] + step)
        return None
    if depth[0] != 0 or depth[1] != 0:
        return None
    if text == "<":
        depth[2] += 1
        return None
    if text == ">" and depth[2] > 0:
        depth[2] -= 1
        return None
    return _header_terminator(text, spec, idx) if depth[2] == 0 else None


def _header_newline_term(
    tokens: list[_Token], idx: int, last_sig_idx: int, spec: _HeaderSpec
) -> tuple[int, str] | None:
    cont, nxt_i = _is_continuation_at_newline(
        tokens, idx, tokens[last_sig_idx], spec.prev_cont, spec.next_cont
    )
    if nxt_i is None:
        return len(tokens), "eof"
    return None if cont else (idx + 1, "newline")


def _step_header(
    tokens: list[_Token],
    idx: int,
    last_sig_idx: int,
    depth: list[int],
    spec: _HeaderSpec,
) -> tuple[int, tuple[int, str] | None]:
    tok = tokens[idx]
    if tok.kind == "symbol":
        term = _update_header_depth(tok.text, depth, spec, idx)
        return (last_sig_idx if term is not None else idx), term
    if tok.kind == "newline" and not any(depth):
        return last_sig_idx, _header_newline_term(tokens, idx, last_sig_idx, spec)
    return (last_sig_idx if tok.kind in ("comment", "newline") else idx), None


def _scan_header(
    tokens: list[_Token],
    idx: int,
    *,
    last_sig_idx: int,
    prev_cont: frozenset[str],
    next_cont: frozenset[str],
    stop_on_eq: bool,
    stop_on_brace: bool,
) -> tuple[int, int, str]:
    """Scan a declaration header from idx until its terminator.

    Returns (last_header_sig_idx, next_idx, terminator).
    terminator is one of: "{", "=", ";", "}", "newline", "eof".
    """
    spec = _HeaderSpec(prev_cont, next_cont, stop_on_eq, stop_on_brace)
    n = len(tokens)
    depth = [0, 0, 0]  # paren, bracket, angle
    while idx < n:
        last_sig_idx, term = _step_header(tokens, idx, last_sig_idx, depth, spec)
        if term is not None:
            return last_sig_idx, term[0], term[1]
        idx += 1
    return last_sig_idx, n, "eof"


def _simple_newline_stop(tokens: list[_Token], idx: int, last_sig_idx: int) -> int | None:
    nxt_i = _next_significant(tokens, idx + 1)
    if nxt_i is None:
        return len(tokens)
    prev_tok = tokens[last_sig_idx]
    nxt = tokens[nxt_i]
    prev_cont = (prev_tok.kind == "symbol" and prev_tok.text == ".") or _is_keyword(prev_tok, "as")
    next_cont = nxt.kind == "symbol" and nxt.text == "."
    return None if (prev_cont or next_cont) else idx + 1


def _scan_simple_statement(tokens: list[_Token], idx: int, *, last_sig_idx: int) -> tuple[int, int]:
    """Scan package or import line."""
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok.kind == "symbol" and tok.text in (";", "}"):
            return last_sig_idx, idx + int(tok.text == ";")
        if tok.kind == "newline":
            stop_idx = _simple_newline_stop(tokens, idx, last_sig_idx)
            if stop_idx is not None:
                return last_sig_idx, stop_idx
        elif tok.kind != "comment":
            last_sig_idx = idx
        idx += 1
    return last_sig_idx, n


def _is_accessor_start(tokens: list[_Token], idx: int, prev_was_property: bool) -> bool:
    if not prev_was_property:
        return False
    tok = tokens[idx]
    if not (_is_keyword(tok, "get") or _is_keyword(tok, "set")):
        return False
    nxt = _next_non_comment(tokens, idx + 1)
    if nxt is None:
        return True
    nxt_tok = tokens[nxt]
    if nxt_tok.kind == "symbol" and nxt_tok.text in ("(", "{", "=", ";", "}"):
        return True
    return nxt_tok.kind == "newline"


def _apply_max_lines(text: str, max_lines: int | None) -> str:
    if max_lines is None or not text:
        return text
    if max_lines <= 0:
        return ""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    if max_lines == 1:
        return _TRUNCATED_MARKER
    return "\n".join([*lines[: max_lines - 1], _TRUNCATED_MARKER])


@dataclass(slots=True)
class _DeclPrefix:
    scan_idx: int
    decl_start_idx: int | None
    last_prefix_idx: int | None
    modifiers: list[str]
    is_hidden: bool


class _Compressor:
    def __init__(
        self,
        source: str,
        mode: Literal["api", "skeleton"],
        tokens: list[_Token],
    ) -> None:
        self.source = source
        self.mode = mode
        self.tokens = tokens
        self.n = len(tokens)
        self.idx = 0
        self.out: list[str] = []
        self.scopes: list[_Scope] = []
        self.top_last_was_property = False
        self.top_last_property_kept = False
        self.pending_sep = False

    def parent_kept(self) -> bool:
        return all(s.kept for s in self.scopes)

    def fallback_indent(self) -> str:
        return "    " * len(self.scopes)

    def set_last_was_property(self, value: bool, *, kept: bool = False) -> None:
        if self.scopes:
            self.scopes[-1].last_was_property = value
            self.scopes[-1].last_property_kept = kept if value else False
        else:
            self.top_last_was_property = value
            self.top_last_property_kept = kept if value else False

    def get_last_was_property(self) -> bool:
        return self.scopes[-1].last_was_property if self.scopes else self.top_last_was_property

    def get_last_property_kept(self) -> bool:
        return self.scopes[-1].last_property_kept if self.scopes else self.top_last_property_kept

    def emit_chunk(self, chunk: str) -> None:
        if (
            self.mode == "skeleton"
            and self.pending_sep
            and self.out
            and self.out[-1] != _SEPARATOR_MARKER
        ):
            self.out.append(_SEPARATOR_MARKER)
        self.pending_sep = False
        self.out.append(chunk)

    def emit_slice(self, start_idx: int, last_sig_idx: int, suffix: str = "") -> None:
        chunk = _format_slice(
            self.source,
            self.tokens[start_idx].start,
            self.tokens[last_sig_idx].end,
            self.fallback_indent(),
        )
        if suffix:
            chunk += suffix
        self.emit_chunk(chunk)

    def mark_omitted(self) -> None:
        if self.mode == "skeleton" and self.out:
            self.pending_sep = True

    def run(self) -> str:
        while self.idx < self.n:
            self._step()
        return "\n".join(self.out).strip("\n")

    def _in_enum_entries(self) -> bool:
        return bool(
            self.scopes
            and self.scopes[-1].kind == "enum"
            and not self.scopes[-1].enum_entries_done
        )

    def _step(self) -> None:
        tok = self.tokens[self.idx]
        if tok.kind in ("comment", "newline"):
            self.idx += 1
            return
        if tok.kind == "symbol" and tok.text == "}":
            self._handle_closing_brace()
            return
        if tok.kind == "symbol" and tok.text == ";":
            self._handle_semicolon()
            return
        if self._in_enum_entries():
            self._handle_enum_entry()
            return
        self._handle_declaration()

    def _handle_closing_brace(self) -> None:
        if self.scopes:
            closed = self.scopes.pop()
            if closed.kept:
                self.pending_sep = False
                self.out.append(f"{closed.indent}}}")
        self.idx += 1

    def _handle_semicolon(self) -> None:
        if self._in_enum_entries():
            self.scopes[-1].enum_entries_done = True
        self.idx += 1

    def _skip_enum_annotations(self, idx: int, last_idx: int) -> tuple[int, int]:
        while idx < self.n and self.tokens[idx].kind == "symbol" and self.tokens[idx].text == "@":
            last_idx, idx, _ = _consume_annotation(self.tokens, idx)
            nxt = _next_significant(self.tokens, idx)
            if nxt is None:
                return self.n, last_idx
            idx = nxt
        return idx, last_idx

    def _skip_optional_enum_body(self, idx: int) -> tuple[int, bool]:
        nxt = _next_significant(self.tokens, idx)
        if nxt is not None and self.tokens[nxt].kind == "symbol" and self.tokens[nxt].text == "{":
            return _skip_braced_body(self.tokens, nxt), True
        return idx, False

    def _consume_enum_trailing(self, idx: int, enum_scope: _Scope) -> tuple[int, bool]:
        nxt = _next_significant(self.tokens, idx)
        if nxt is None:
            return idx, False
        tok = self.tokens[nxt]
        if tok.kind == "symbol" and tok.text == ",":
            return nxt + 1, True
        if tok.kind == "symbol" and tok.text == ";":
            enum_scope.enum_entries_done = True
            return nxt + 1, False
        return nxt, False

    def _handle_enum_entry(self) -> None:
        enum_scope = self.scopes[-1]
        entry_start_idx = self.idx
        idx, entry_last_idx = self._skip_enum_annotations(self.idx, self.idx)
        if idx >= self.n or self.tokens[idx].kind != "ident":
            self.idx = idx + 1
            return
        entry_last_idx = idx
        idx += 1
        nxt = _next_significant(self.tokens, idx)
        if nxt is not None and self.tokens[nxt].kind == "symbol" and self.tokens[nxt].text == "(":
            end_args = _skip_balanced(self.tokens, nxt, "(", ")")
            entry_last_idx = end_args - 1
            idx = end_args
        idx, had_body = self._skip_optional_enum_body(idx)
        self.idx, has_comma = self._consume_enum_trailing(idx, enum_scope)
        if enum_scope.kept:
            self.emit_slice(entry_start_idx, entry_last_idx, "," if has_comma else "")
            if had_body:
                self.mark_omitted()

    def _consume_prefix_annotation(
        self,
        scan_idx: int,
        decl_start_idx: int | None,
        last_prefix_idx: int | None,
    ) -> tuple[int | None, int | None, int]:
        ann_last, next_after, is_file = _consume_annotation(self.tokens, scan_idx)
        if is_file:
            self.emit_chunk(
                _format_slice(
                    self.source,
                    self.tokens[scan_idx].start,
                    self.tokens[ann_last].end,
                    "",
                )
            )
            return decl_start_idx, last_prefix_idx, next_after
        return (scan_idx if decl_start_idx is None else decl_start_idx), ann_last, next_after

    def _collect_decl_prefix(self, idx: int) -> _DeclPrefix:
        decl_start_idx: int | None = None
        last_prefix_idx: int | None = None
        modifiers: list[str] = []
        is_hidden = False
        scan_idx = idx
        while scan_idx < self.n:
            cur = self.tokens[scan_idx]
            if cur.kind in ("comment", "newline"):
                scan_idx += 1
                continue
            if cur.kind == "symbol" and cur.text == "@":
                decl_start_idx, last_prefix_idx, scan_idx = self._consume_prefix_annotation(
                    scan_idx, decl_start_idx, last_prefix_idx
                )
                continue
            if not _is_keyword(cur, _MODIFIERS):
                break
            decl_start_idx = scan_idx if decl_start_idx is None else decl_start_idx
            last_prefix_idx = scan_idx
            modifiers.append(cur.text)
            is_hidden = is_hidden or cur.text in ("private", "protected")
            scan_idx += 1
        return _DeclPrefix(scan_idx, decl_start_idx, last_prefix_idx, modifiers, is_hidden)

    def _handle_declaration(self) -> None:
        prefix = self._collect_decl_prefix(self.idx)
        scan_idx = prefix.scan_idx
        if scan_idx >= self.n:
            self.idx = self.n
            return
        kw_tok = self.tokens[scan_idx]
        if kw_tok.kind == "symbol" and kw_tok.text in ("}", ";"):
            self.idx = scan_idx
            return
        start_idx = scan_idx if prefix.decl_start_idx is None else prefix.decl_start_idx
        is_kept = self.parent_kept() and not (self.mode == "api" and prefix.is_hidden)
        self._dispatch_declaration(kw_tok, scan_idx, start_idx, prefix, is_kept)

    def _is_fun_interface(self, kw_tok: _Token, scan_idx: int) -> int | None:
        if not _is_keyword(kw_tok, "fun"):
            return None
        after_fun = _next_significant(self.tokens, scan_idx + 1)
        if after_fun is not None and _is_keyword(self.tokens[after_fun], "interface"):
            return after_fun
        return None

    def _dispatch_declaration(
        self,
        kw_tok: _Token,
        scan_idx: int,
        start_idx: int,
        prefix: _DeclPrefix,
        is_kept: bool,
    ) -> None:
        if _is_keyword(kw_tok, "package"):
            self._handle_package(scan_idx, start_idx)
            return
        if _is_keyword(kw_tok, "import"):
            _, self.idx = _scan_simple_statement(self.tokens, scan_idx + 1, last_sig_idx=scan_idx)
            self.set_last_was_property(False)
            return
        fun_iface_idx = self._is_fun_interface(kw_tok, scan_idx)
        if fun_iface_idx is not None:
            self._handle_type_decl(fun_iface_idx, start_idx, prefix.modifiers, is_kept)
            return
        if _is_keyword(kw_tok, _TYPE_KEYWORDS):
            self._handle_type_decl(scan_idx, start_idx, prefix.modifiers, is_kept)
            return
        self._dispatch_member(kw_tok, scan_idx, start_idx, prefix.last_prefix_idx, is_kept)

    def _dispatch_member(
        self,
        kw_tok: _Token,
        scan_idx: int,
        start_idx: int,
        last_prefix_idx: int | None,
        is_kept: bool,
    ) -> None:
        if _is_keyword(kw_tok, "init"):
            self._handle_init(scan_idx)
        elif _is_keyword(kw_tok, "fun"):
            self._handle_callable(scan_idx, start_idx, is_kept, is_property=False)
        elif _is_keyword(kw_tok, "val") or _is_keyword(kw_tok, "var"):
            self._handle_callable(scan_idx, start_idx, is_kept, is_property=True)
        elif _is_keyword(kw_tok, "constructor"):
            self._handle_constructor(scan_idx, start_idx, is_kept)
        elif _is_accessor_start(self.tokens, scan_idx, self.get_last_was_property()):
            self._handle_accessor(scan_idx, start_idx, is_kept)
        elif _is_keyword(kw_tok, "typealias"):
            self._handle_typealias(scan_idx, start_idx, is_kept)
        else:
            self._handle_fallback(kw_tok, scan_idx, last_prefix_idx)

    def _handle_package(self, scan_idx: int, start_idx: int) -> None:
        last_sig, self.idx = _scan_simple_statement(
            self.tokens, scan_idx + 1, last_sig_idx=scan_idx
        )
        self.set_last_was_property(False)
        if self.parent_kept():
            self.emit_slice(start_idx, last_sig)

    def _handle_type_decl(
        self, scan_idx: int, start_idx: int, modifiers: list[str], is_kept: bool
    ) -> None:
        kw_tok = self.tokens[scan_idx]
        raw_indent, at_line_start = _line_indent(self.source, self.tokens[start_idx].start)
        scope_indent = raw_indent if at_line_start else self.fallback_indent()
        last_sig, next_idx, term = _scan_header(
            self.tokens,
            scan_idx + 1,
            last_sig_idx=scan_idx,
            prev_cont=_TYPE_PREV_CONT,
            next_cont=_TYPE_NEXT_CONT,
            stop_on_eq=False,
            stop_on_brace=True,
        )
        self.set_last_was_property(False)
        if term == "{":
            kind: ScopeKind = (
                "enum" if _is_keyword(kw_tok, "class") and "enum" in modifiers else "type"
            )
            if is_kept:
                self.emit_slice(start_idx, last_sig, " {")
            self.scopes.append(_Scope(kind=kind, indent=scope_indent, kept=is_kept))
            self.idx = next_idx + 1
            return
        if is_kept:
            self.emit_slice(start_idx, last_sig)
        self.idx = next_idx

    def _handle_init(self, scan_idx: int) -> None:
        self.set_last_was_property(False)
        nxt = _next_significant(self.tokens, scan_idx + 1)
        if nxt is not None and self.tokens[nxt].kind == "symbol" and self.tokens[nxt].text == "{":
            self.idx = _skip_braced_body(self.tokens, nxt)
            if self.parent_kept():
                self.mark_omitted()
            return
        self.idx = scan_idx + 1

    def _skip_decl_body(self, term: str, next_idx: int, emit_kept: bool) -> None:
        if term == "{":
            self.idx = _skip_braced_body(self.tokens, next_idx)
            if emit_kept:
                self.mark_omitted()
        elif term == "=":
            self.idx = _skip_initializer(self.tokens, next_idx)
            if emit_kept:
                self.mark_omitted()
        else:
            self.idx = next_idx

    def _handle_callable(
        self, scan_idx: int, start_idx: int, is_kept: bool, *, is_property: bool
    ) -> None:
        prev_cont = _PROP_PREV_CONT if is_property else _FUN_PREV_CONT
        next_cont = _PROP_NEXT_CONT if is_property else _FUN_NEXT_CONT
        last_sig, next_idx, term = _scan_header(
            self.tokens,
            scan_idx + 1,
            last_sig_idx=scan_idx,
            prev_cont=prev_cont,
            next_cont=next_cont,
            stop_on_eq=True,
            stop_on_brace=True,
        )
        self.set_last_was_property(is_property, kept=is_kept)
        if is_kept:
            self.emit_slice(start_idx, last_sig)
        self._skip_decl_body(term, next_idx, is_kept)

    def _handle_constructor(self, scan_idx: int, start_idx: int, is_kept: bool) -> None:
        last_sig, next_idx, term = _scan_header(
            self.tokens,
            scan_idx + 1,
            last_sig_idx=scan_idx,
            prev_cont=_FUN_PREV_CONT,
            next_cont=frozenset({":", "{", "->"}),
            stop_on_eq=False,
            stop_on_brace=True,
        )
        self.set_last_was_property(False)
        if is_kept:
            self.emit_slice(start_idx, last_sig)
        self._skip_decl_body(term, next_idx, is_kept)

    def _handle_accessor(self, scan_idx: int, start_idx: int, is_kept: bool) -> None:
        last_sig, next_idx, term = _scan_header(
            self.tokens,
            scan_idx + 1,
            last_sig_idx=scan_idx,
            prev_cont=_FUN_PREV_CONT,
            next_cont=_FUN_NEXT_CONT,
            stop_on_eq=True,
            stop_on_brace=True,
        )
        # Keep last_was_property=True so a following setter after getter is recognized.
        emit_kept = is_kept and self.get_last_property_kept()
        if emit_kept:
            self.emit_slice(start_idx, last_sig)
        self._skip_decl_body(term, next_idx, emit_kept)

    def _handle_typealias(self, scan_idx: int, start_idx: int, is_kept: bool) -> None:
        last_sig, self.idx, _ = _scan_header(
            self.tokens,
            scan_idx + 1,
            last_sig_idx=scan_idx,
            prev_cont=_TYPEALIAS_PREV_CONT,
            next_cont=_TYPEALIAS_NEXT_CONT,
            stop_on_eq=False,
            stop_on_brace=False,
        )
        self.set_last_was_property(False)
        if is_kept:
            self.emit_slice(start_idx, last_sig)

    def _handle_fallback(
        self, kw_tok: _Token, scan_idx: int, last_prefix_idx: int | None
    ) -> None:
        if kw_tok.kind == "symbol" and kw_tok.text == "{":
            self.idx = _skip_braced_body(self.tokens, scan_idx)
            self.set_last_was_property(False)
            if self.parent_kept():
                self.mark_omitted()
            return
        self.idx = scan_idx + 1 if last_prefix_idx is None else max(scan_idx + 1, last_prefix_idx + 1)


def compress_kotlin_source(
    source: str,
    *,
    mode: Literal["api", "skeleton"] = "skeleton",
    max_lines: int | None = None,
) -> str:
    """Compress Kotlin (.kt/.kts) source into an API surface or structural skeleton."""
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return ""

    tokens = _tokenize_kotlin(normalized)
    if not any(tok.kind not in ("comment", "newline") for tok in tokens):
        return ""

    result = _Compressor(source=normalized, mode=mode, tokens=tokens).run()
    return _apply_max_lines(result, max_lines)


_FILE_HEADER_RE = re.compile(r"^## File:[ \t]+(.+?)[ \t]*$")
_OPEN_FENCE_RE = re.compile(r"^(`{3,}|~{3,}).*$")


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.rstrip(" \t")
    return len(stripped) >= fence_len and stripped == fence_char * len(stripped)


def _collect_fenced_block(
    lines: list[str], start: int, fence_char: str, fence_len: int
) -> tuple[list[str], int | None]:
    i = start
    n = len(lines)
    while i < n:
        if _is_closing_fence(lines[i], fence_char, fence_len):
            return lines[start:i], i
        i += 1
    return lines[start:n], None


def _process_kotlin_section(body_lines: list[str]) -> tuple[list[str], int, int]:
    """Compress a single Kotlin section body.

    Returns (result_lines, kt_total_delta, kt_fallback_delta).
    """
    if any(ln.strip() == _SEPARATOR_MARKER for ln in body_lines):
        return body_lines, 1, 0
    body = "\n".join(body_lines)
    compressed = compress_kotlin_source(body, mode="skeleton")
    if not compressed:
        return body_lines, 0, 0
    if compressed != body.strip("\n"):
        return compressed.split("\n"), 1, 1
    return body_lines, 1, 0


def _handle_fenced_section(
    lines: list[str],
    open_idx: int,
    fence: str,
    pending_path: str | None,
    out: list[str],
) -> tuple[int, int, int, int]:
    """Append one fenced block to out. Returns (next_idx, dt_kt, df_kt, dt_other)."""
    body_lines, close_idx = _collect_fenced_block(lines, open_idx + 1, fence[0], len(fence))
    out.append(lines[open_idx])
    if close_idx is None:
        out.extend(body_lines)
        return len(lines), 0, 0, 0
    dt = df = other = 0
    if pending_path is not None:
        if pending_path.lower().endswith((".kt", ".kts")):
            body_lines, dt, df = _process_kotlin_section(body_lines)
        else:
            other = 1
    out.extend(body_lines)
    out.append(lines[close_idx])
    return close_idx + 1, dt, df, other


def compress_kotlin_markdown_sections(packed: str) -> tuple[str, int, int, int]:
    """Compress uncompressed .kt/.kts fenced markdown sections using skeleton mode.

    Returns (updated_packed, kt_total, kt_fallback, other_total).
    Empty or comment-only Kotlin files are skipped and not counted.
    """
    if not packed:
        return "", 0, 0, 0

    lines = packed.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    kt_total = kt_fallback = other_total = 0
    pending_path: str | None = None
    i = 0

    while i < len(lines):
        line = lines[i]
        fence_m = _OPEN_FENCE_RE.match(line)
        if fence_m is not None:
            i, dt, df, do = _handle_fenced_section(
                lines, i, fence_m.group(1), pending_path, out
            )
            kt_total += dt
            kt_fallback += df
            other_total += do
            pending_path = None
            continue
        header_m = _FILE_HEADER_RE.match(line)
        if header_m is not None:
            pending_path = header_m.group(1)
        elif line.strip():
            pending_path = None
        out.append(line)
        i += 1

    return "\n".join(out), kt_total, kt_fallback, other_total
