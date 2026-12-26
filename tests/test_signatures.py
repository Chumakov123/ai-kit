from __future__ import annotations

from pathlib import Path

from ai_kit.core.signatures import (
    extract_kotlin_signatures,
    extract_python_signatures,
    extract_signatures,
)


def test_extract_signatures_dispatch(tmp_path: Path) -> None:
    py_file = tmp_path / "sample.py"
    py_file.write_text("def greet(name: str) -> str:\n    return name\n", encoding="utf-8")
    assert extract_signatures(py_file) == "def greet(name: str) -> str: ..."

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
API_VERSION: int = 1
_HIDDEN: str = "secret"
plain_var = 42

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
    self_ignore = 1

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

    result = extract_python_signatures(py_file)
    assert result.splitlines() == [
        "API_VERSION: int = ...",
        "@dec",
        (
            "async def complex_fn(pos: int, pos_def: str = 'a', /, reg: float = 1.0, "
            "*args: str, kw_req: bool, kw_opt: int | None = None, "
            "**kwargs: object) -> list[str]: ..."
        ),
        "def kwonly_no_vararg(a, *, b: int = 2, **kw): ...",
        "@dataclass",
        "class Box(BaseBox):",
        "    x: int",
        "    y: str = 'ok'",
        "    def __init__(self, x: int) -> None: ...",
        "    def __call__(self) -> int: ...",
        "    async def fetch(self) -> str: ...",
        "class Empty:",
        "    ...",
    ]


def test_extract_python_signatures_syntax_error_and_truncation(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.py"
    bad_file.write_text("def broken(:\nline2\nline3\n", encoding="utf-8")
    assert extract_python_signatures(bad_file, max_lines=2) == "def broken(:\nline2"

    many_file = tmp_path / "many.py"
    many_file.write_text(
        "\n".join(f"def f{i}() -> None:\n    pass" for i in range(6)),
        encoding="utf-8",
    )
    out = extract_python_signatures(many_file, max_lines=3).splitlines()
    assert out == [
        "def f0() -> None: ...",
        "def f1() -> None: ...",
        "def f2() -> None: ...",
        "# ... [сигнатуры обрезаны]",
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
    assert py_out == "def ok(x: str = '\ufffd') -> None: ..."

    comments_only = tmp_path / "Comments.kt"
    comments_only.write_text("/* only comment */\n// line comment\n", encoding="utf-8")
    assert extract_kotlin_signatures(comments_only) == ""

    assert extract_kotlin_signatures(tmp_path / "missing.kt") == ""
    assert extract_python_signatures(tmp_path / "missing.py") == ""
    assert extract_signatures(tmp_path / "missing.kts") == ""
