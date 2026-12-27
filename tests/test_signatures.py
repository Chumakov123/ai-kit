from __future__ import annotations

from pathlib import Path

from ai_kit.core.signatures import (
    extract_kotlin_signatures,
    extract_python_signatures,
    extract_signatures,
    format_python_skeleton,
    resolve_python_symbol_range,
)


def test_extract_signatures_dispatch(tmp_path: Path) -> None:
    py_file = tmp_path / "sample.py"
    py_file.write_text("def greet(name: str) -> str:\n    return name\n", encoding="utf-8")
    assert extract_signatures(py_file) == "def greet(name: str) -> str: ...  # [L1-L2]"

    kt_file = tmp_path / "Sample.KT"
    kt_file.write_text("class Sample {\n    fun run() {\n    }\n}\n", encoding="utf-8")
    assert extract_signatures(kt_file) == "class Sample {\n    fun run()\n}"

    java_file = tmp_path / "Sample.java"
    java_file.write_text("class JavaBox {}\n", encoding="utf-8")
    assert extract_signatures(java_file) == "class JavaBox {\n}"

    kts_file = tmp_path / "build.gradle.kts"
    kts_file.write_text("val versionName = \"1.0\"\n", encoding="utf-8")
    assert extract_signatures(kts_file) == "val versionName"

    md_file = tmp_path / "README.md"
    md_file.write_text("# Title\n", encoding="utf-8")
    assert extract_signatures(md_file) == ""


def test_extract_python_signatures_full_grammar(tmp_path: Path) -> None:
    src = """
from __future__ import annotations

import os
from pathlib import Path

API_VERSION: int = 1
_HIDDEN: str = "secret"
DECLARED_ONLY: str
plain_var = 42
__all__ = ["Box", "complex_fn"]

def _private() -> None:
    pass

@dec
async def complex_fn(
    pos: int,
    pos_def: str = "a",
    /,
    reg: float = 1.0,
    *args: str,
    kw_req: bool,
    kw_opt: int | None = None,
    **kwargs: object,
) -> list[str]:
    return []

def kwonly_no_vararg(a, *, b: int = 2, **kw):
    return a

@dataclass
class Box(BaseBox):
    x: int
    y: str = "ok"
    _internal: bool = False
    self_ignore = 1

    class Inner:
        z: int = 0

        def _inner_priv(self) -> None:
            pass

    def __init__(self, x: int) -> None:
        self.x = x

    def __call__(self) -> int:
        return self.x

    def _helper(self) -> None:
        pass

    async def fetch(self) -> str:
        return "hi"

class Empty:
    pass
""".lstrip()
    py_file = tmp_path / "mod.py"
    py_file.write_text(src, encoding="utf-8")

    result = extract_python_signatures(py_file, max_lines=None)
    assert result.splitlines() == [
        "from __future__ import annotations",
        "import os",
        "from pathlib import Path",
        "API_VERSION: int = ...",
        "_HIDDEN: str = ...",
        "DECLARED_ONLY: str",
        "plain_var = ...",
        "__all__ = ...",
        "def _private() -> None: ...  # [L12-L13]",
        "@dec",
        (
            "async def complex_fn(pos: int, pos_def: str = 'a', /, reg: float = 1.0, "
            "*args: str, kw_req: bool, kw_opt: int | None = None, "
            "**kwargs: object) -> list[str]: ...  # [L15-L26]"
        ),
        "def kwonly_no_vararg(a, *, b: int = 2, **kw): ...  # [L28-L29]",
        "@dataclass",
        "class Box(BaseBox):  # [L31-L54]",
        "    x: int",
        "    y: str = 'ok'",
        "    _internal: bool = False",
        "    class Inner:  # [L38-L42]",
        "        z: int = 0",
        "        def _inner_priv(self) -> None: ...  # [L41-L42]",
        "    def __init__(self, x: int) -> None: ...  # [L44-L45]",
        "    def __call__(self) -> int: ...  # [L47-L48]",
        "    def _helper(self) -> None: ...  # [L50-L51]",
        "    async def fetch(self) -> str: ...  # [L53-L54]",
        "class Empty:  # [L56-L57]",
        "    ...",
    ]
    assert "⋮----" not in result
    assert "return []" not in result


def test_format_python_skeleton_crlf_empty_and_unlimited() -> None:
    assert format_python_skeleton("") == ""
    assert format_python_skeleton("   \r\n\r") == ""
    assert format_python_skeleton("# only comment\n") == ""

    crlf_src = "@deco\r\ndef ping() -> int:\r\n    return 1\r"
    out = format_python_skeleton(crlf_src)
    assert "\r" not in out
    assert out == "@deco\ndef ping() -> int: ...  # [L1-L3]"

    many_src = "\n".join(f"def f{i}() -> None:\n    pass" for i in range(60))
    unlimited = format_python_skeleton(many_src, max_lines=None).splitlines()
    assert len(unlimited) == 60
    assert "# ... [truncated]" not in unlimited

    exact = format_python_skeleton(
        "def f0() -> None:\n    pass\ndef f1() -> None:\n    pass\n",
        max_lines=2,
    ).splitlines()
    assert exact == [
        "def f0() -> None: ...  # [L1-L2]",
        "def f1() -> None: ...  # [L3-L4]",
    ]


def test_extract_python_signatures_syntax_error_and_truncation(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.py"
    bad_file.write_text("def broken(:\nline2\nline3\n", encoding="utf-8")
    assert (
        extract_python_signatures(bad_file, max_lines=2)
        == "def broken(:\nline2\n# ... [truncated]"
    )
    assert extract_python_signatures(bad_file, max_lines=None) == "def broken(:\nline2\nline3"
    assert extract_python_signatures(bad_file, max_lines=0) == ""

    null_src = "def ok():\n    return 1\x00\n"
    assert format_python_skeleton(null_src, max_lines=1) == "def ok():\n# ... [truncated]"
    assert format_python_skeleton(null_src, max_lines=None) == "def ok():\n    return 1\x00"
    span, err = resolve_python_symbol_range(null_src, "ok")
    assert span is None and err is not None and ("SyntaxError" in err or "ValueError" in err)

    many_file = tmp_path / "many.py"
    many_file.write_text(
        "\n".join(f"def f{i}() -> None:\n    pass" for i in range(6)),
        encoding="utf-8",
    )
    out = extract_python_signatures(many_file, max_lines=3).splitlines()
    assert out == [
        "def f0() -> None: ...  # [L1-L2]",
        "def f1() -> None: ...  # [L3-L4]",
        "def f2() -> None: ...  # [L5-L6]",
        "# ... [truncated]",
    ]


def test_extract_kotlin_signatures_constructs_and_comments(tmp_path: Path) -> None:
    src = """
package com.example.app

import kotlin.collections.List
// single line comment
/* single line block comment */
/*
 * multi-line block comment
 * fun ignoredInComment() {}
 */

enum class Status {
    READY,
    FAILED,
    ;
}

sealed interface Event {
    data class Loaded(val items: List<String>) : Event
}

class Service {
    val publicVal: Int = 1
    private val secretVal: Int = 2
    protected fun hidden() {}

    suspend fun load(
        id: String,
        retry: Boolean = true,
    ) {
        val localInside = 10
        println(localInside)
    }

    fun exprBody(x: Int) = x * 2
    fun arrowAttr(x: Int = 1) /* -> */
    fun abstractSig(name: String): Unit
}
}
""".lstrip()
    kt_file = tmp_path / "Service.kt"
    kt_file.write_text(src, encoding="utf-8")

    result = extract_kotlin_signatures(kt_file)
    assert result.splitlines() == [
        "package com.example.app",
        "enum class Status {",
        "    READY,",
        "    FAILED,",
        "}",
        "sealed interface Event {",
        "    data class Loaded(val items: List<String>) : Event",
        "}",
        "class Service {",
        "    val publicVal: Int",
        "    suspend fun load(",
        "        id: String,",
        "        retry: Boolean = true,",
        "    )",
        "    fun exprBody(x: Int)",
        "    fun arrowAttr(x: Int = 1)",
        "    fun abstractSig(name: String): Unit",
        "}",
    ]


def test_extract_kotlin_signatures_truncation(tmp_path: Path) -> None:
    kt_file = tmp_path / "Many.kt"
    kt_file.write_text(
        "\n".join(f"fun f{i}() {{}}" for i in range(6)),
        encoding="utf-8",
    )
    out = extract_kotlin_signatures(kt_file, max_lines=3).splitlines()
    assert out == [
        "fun f0()",
        "fun f1()",
        "// ... [сигнатуры обрезаны]",
    ]


def test_extract_signatures_invalid_utf8_crlf_and_oserror(tmp_path: Path) -> None:
    kt_file = tmp_path / "Utf8.kt"
    kt_file.write_bytes(b'class Utf8 {\r\n    fun ok(label: String = "\xff"): Int = 1\r}\r\n')
    kt_out = extract_kotlin_signatures(kt_file)
    assert "\r" not in kt_out
    assert kt_out == 'class Utf8 {\n    fun ok(label: String = "\ufffd"): Int\n}'

    py_file = tmp_path / "utf8.py"
    py_file.write_bytes(b"def ok(x: str = '\xff') -> None:\r\n    pass\r")
    py_out = extract_python_signatures(py_file)
    assert "\r" not in py_out
    assert py_out == "def ok(x: str = '\ufffd') -> None: ...  # [L1-L2]"

    comments_only = tmp_path / "Comments.kt"
    comments_only.write_text("/* only comment */\n// line comment\n", encoding="utf-8")
    assert extract_kotlin_signatures(comments_only) == ""

    assert extract_kotlin_signatures(tmp_path / "missing.kt") == ""
    assert extract_python_signatures(tmp_path / "missing.py") == ""
    assert extract_signatures(tmp_path / "missing.kts") == ""
