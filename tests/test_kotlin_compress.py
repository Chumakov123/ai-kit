from __future__ import annotations

import itertools

import pytest

from ai_kit.core.kotlin_compress import compress_kotlin_source

TRUNC_MARKER = "// ... [сигнатуры обрезаны]"
SEP_MARKER = "⋮----"


@pytest.mark.parametrize(
    "source",
    [
        "",
        "   \n\t\r\n  ",
        "// only line comment\n// second comment",
        "/* block comment */",
        "/* outer /* inner /* deep */ still inner */ still outer */",
        "/**\n * KDoc only\n */",
    ],
)
def test_empty_and_comments_only_return_empty(source: str) -> None:
    for mode in ("api", "skeleton"):
        assert compress_kotlin_source(source, mode=mode) == ""
        assert compress_kotlin_source(source, mode=mode, max_lines=5) == ""


def test_crlf_and_cr_are_normalized() -> None:
    source = "package com.example\r\n\r\nclass Foo {\r\n    fun bar(): Int = 1\r}\r\n"
    out = compress_kotlin_source(source, mode="skeleton")
    assert "\r" not in out
    assert "package com.example" in out
    assert "class Foo {" in out
    assert "fun bar(): Int" in out
    assert "= 1" not in out
    assert "}" in out


def test_nested_block_comments_ignored() -> None:
    source = """
    /* outer
       /* inner comment
          class FakeNested {
              fun shouldNotAppear(): Unit {}
          }
       */
       still inside outer comment
       class FakeOuter { fun nope() = 1 }
    */
    class RealClass {
        fun realMethod(): String = "ok"
    }
    """
    out = compress_kotlin_source(source, mode="api")
    assert "FakeNested" not in out
    assert "FakeOuter" not in out
    assert "shouldNotAppear" not in out
    assert "class RealClass {" in out
    assert "fun realMethod(): String" in out
    assert '"ok"' not in out


def test_braces_in_strings_templates_chars_and_line_comments() -> None:
    source = '''
    class Tricky {
        fun withStrings(): String {
            val a = "{ } } }"
            val b = "\\"}\\""
            val c = '}'
            val d = '{'
            val e = '\\''
            val f = '\\\\'
            // } } } fake closing braces
            val g = "prefix ${if (true) mapOf("k" to "}") else "{"} suffix"
            val h = "nested ${"inner ${mapOf(1 to "{}")}"}"
            return a + b + g + h
        }

        fun afterTricky(): Int {
            return 42
        }
    }
    '''
    out = compress_kotlin_source(source, mode="skeleton")
    assert "class Tricky {" in out
    assert "fun withStrings(): String" in out
    assert "fun afterTricky(): Int" in out
    assert "return 42" not in out
    assert "fake closing braces" not in out
    assert out.count("}") == 1


def test_raw_strings_with_extra_quotes_and_templates() -> None:
    source = '''
    class RawHolder {
        val json = """
            {
                "key": "value with \\"not escaped\\"",
                "nested": "${if (true) """{"a": 1}""" else "{}"}"
            }
        """.trimIndent()

        val extraQuotes = """hello""""
        val moreExtra = """world"""""

        fun nextFn(): Boolean {
            val local = """} } }"""
            return local.isNotEmpty()
        }
    }
    '''
    out = compress_kotlin_source(source, mode="api")
    assert "class RawHolder {" in out
    assert "val json" in out
    assert "val extraQuotes" in out
    assert "val moreExtra" in out
    assert "fun nextFn(): Boolean" in out
    assert "trimIndent" not in out
    assert "hello" not in out
    assert "world" not in out
    assert "isNotEmpty" not in out


def test_enum_does_not_leak_to_next_class() -> None:
    source = """
    enum class Status(val code: Int) {
        @Deprecated("legacy")
        OK(200) {
            override fun retryable(): Boolean = false
        },
        FAIL(500);

        open fun retryable(): Boolean = true
    }

    class AfterEnum {
        fun ping(): String = "pong"
        val alive: Boolean = true
    }

    enum class SimpleDir {
        NORTH,
        SOUTH,
    }

    class AfterSimpleEnum {
        fun move(): Int = 1
    }
    """
    out = compress_kotlin_source(source, mode="api")
    assert "enum class Status(val code: Int) {" in out
    assert "OK(200)" in out
    assert "FAIL(500)" in out
    assert "open fun retryable(): Boolean" in out
    assert "override fun retryable" not in out
    assert "class AfterEnum {" in out
    assert "fun ping(): String" in out
    assert "val alive: Boolean" in out
    assert "class AfterSimpleEnum {" in out
    assert "fun move(): Int" in out
    assert '"pong"' not in out
    assert "= true" not in out
    assert "= 1" not in out

    skel_lines = compress_kotlin_source(source, mode="skeleton").splitlines()
    ok_idx = next(i for i, ln in enumerate(skel_lines) if "OK(200)," in ln)
    assert skel_lines[ok_idx - 1] != SEP_MARKER
    assert skel_lines[ok_idx + 1] == SEP_MARKER


def test_modifiers_including_lateinit_expect_actual_external_tailrec_final() -> None:
    source = """
    expect class PlatformClock {
        fun now(): Long
    }

    actual class PlatformClock {
        lateinit var label: String
        private lateinit var secret: String
        protected final var count: Int = 0
        external fun nativeTick(): Long
        tailrec fun countdown(n: Int): Int = if (n <= 0) 0 else countdown(n - 1)
    }

    fun interface Validator {
        fun isValid(value: String): Boolean
    }
    """
    api_out = compress_kotlin_source(source, mode="api")
    assert "expect class PlatformClock {" in api_out
    assert "actual class PlatformClock {" in api_out
    assert "lateinit var label: String" in api_out
    assert "secret" not in api_out
    assert "protected" not in api_out
    assert "var count" not in api_out
    assert "= 0" not in api_out
    assert "external fun nativeTick(): Long" in api_out
    assert "tailrec fun countdown(n: Int): Int" in api_out
    assert "countdown(n - 1)" not in api_out
    assert "fun interface Validator {" in api_out

    skel_out = compress_kotlin_source(source, mode="skeleton")
    assert "private lateinit var secret: String" in skel_out
    assert "protected final var count: Int" in skel_out


def test_annotations_and_private_annotation_omission() -> None:
    source = """
    @file:JvmName("UserUtils")

    @Suppress("UNCHECKED_CAST")
    @Deprecated(
        message = "Use NewService",
        replaceWith = ReplaceWith("NewService()"),
    )
    class OldService {
        @Suppress("UNUSED")
        private fun hidden(): Int = 1

        @JvmStatic
        fun visible(x: Int): Int = x + 1
    }
    """
    api_out = compress_kotlin_source(source, mode="api")
    assert '@file:JvmName("UserUtils")' in api_out
    assert '@Suppress("UNCHECKED_CAST")' in api_out
    assert "@Deprecated(" in api_out
    assert "class OldService {" in api_out
    assert "hidden" not in api_out
    assert '"UNUSED"' not in api_out
    assert "@JvmStatic" in api_out
    assert "fun visible(x: Int): Int" in api_out
    assert "x + 1" not in api_out


def test_multiline_params_with_defaults_and_function_types() -> None:
    source = """
    class Processor {
        fun execute(
            name: String = "default",
            enabled: Boolean = 1 < 2,
            tags: List<String> = listOf("a", "b"),
            onDone: (Result<Int>) -> Unit = { result ->
                println("done: $result")
            },
        ): Map<String, (Int) -> Boolean> =
            mapOf(
                name to { v -> v > 0 },
            )

        val callback: (
            event: String,
            code: Int,
        ) -> Unit = { event, code ->
            println("$event:$code")
        }

        val items: List<String> =
            listOf(
                "one",
                "two",
            )
    }
    """
    out = compress_kotlin_source(source, mode="api")
    assert 'name: String = "default",' in out
    assert "enabled: Boolean = 1 < 2," in out
    assert "onDone: (Result<Int>) -> Unit = {" in out
    assert "): Map<String, (Int) -> Boolean>" in out
    assert "mapOf(" not in out
    assert "-> Unit" in out
    assert 'println("done: $result")' in out
    assert 'println("$event:$code")' not in out
    assert "val items: List<String>" in out
    assert '"one"' not in out


def test_property_accessors_and_delegates() -> None:
    source = """
    class Box {
        var count: Int = 0
            get() = field
            set(value) {
                field = value.coerceAtLeast(0)
            }

        var locked: String = "init"
            private set

        val lazyVal: String by lazy {
            "computed"
        }

        private var hiddenProp: Int = 1
            get() = field
            set(value) {
                field = value
            }

        protected var protectedProp: Int = 2
            get() = field
    }
    """
    api_out = compress_kotlin_source(source, mode="api")
    assert "var count: Int" in api_out
    assert "= 0" not in api_out
    assert "coerceAtLeast" not in api_out
    assert "private set" not in api_out
    assert "hiddenProp" not in api_out
    assert "protectedProp" not in api_out
    assert api_out.count("get()") == 1
    assert api_out.count("set(value)") == 1
    assert "val lazyVal: String by lazy" in api_out
    assert '"computed"' not in api_out

    skel_out = compress_kotlin_source(source, mode="skeleton")
    assert "private var hiddenProp: Int" in skel_out
    assert "protected var protectedProp: Int" in skel_out
    assert skel_out.count("get()") == 3


def test_api_vs_skeleton_modes_and_separator() -> None:
    source = """
    package com.example.demo

    import kotlin.math.max
    import kotlin.collections.emptyList

    class Service {
        private val token: String = "secret"

        private fun helper(): Int {
            return 7
        }

        protected fun hook(): Unit {
            println("hook")
        }

        fun run(x: Int): Int {
            return max(x, helper())
        }
    }
    """
    api_out = compress_kotlin_source(source, mode="api")
    assert "package com.example.demo" in api_out
    assert "import " not in api_out
    assert "private" not in api_out
    assert "token" not in api_out
    assert "helper" not in api_out
    assert "protected" not in api_out
    assert "hook" not in api_out
    assert "fun run(x: Int): Int" in api_out
    assert SEP_MARKER not in api_out

    skel_out = compress_kotlin_source(source, mode="skeleton")
    assert "package com.example.demo" in skel_out
    assert "import " not in skel_out
    assert "private val token: String" in skel_out
    assert "private fun helper(): Int" in skel_out
    assert "protected fun hook(): Unit" in skel_out
    assert "fun run(x: Int): Int" in skel_out
    assert "return max" not in skel_out
    assert SEP_MARKER in skel_out
    skel_lines = skel_out.splitlines()
    assert skel_lines[0] != SEP_MARKER
    assert skel_lines[-1] != SEP_MARKER
    for prev, curr in itertools.pairwise(skel_lines):
        assert not (prev == SEP_MARKER and curr == SEP_MARKER)


def test_max_lines_truncation() -> None:
    source = """
    package com.example

    class Alpha {
        fun a(): Int = 1
        fun b(): Int = 2
        fun c(): Int = 3
        fun d(): Int = 4
    }
    """
    full = compress_kotlin_source(source, mode="api")
    full_lines = full.splitlines()
    assert len(full_lines) > 4

    unchanged = compress_kotlin_source(source, mode="api", max_lines=len(full_lines))
    assert unchanged == full
    assert TRUNC_MARKER not in unchanged

    truncated = compress_kotlin_source(source, mode="api", max_lines=4)
    trunc_lines = truncated.splitlines()
    assert len(trunc_lines) == 4
    assert trunc_lines[-1] == TRUNC_MARKER

    assert compress_kotlin_source(source, mode="api", max_lines=1) == TRUNC_MARKER
    assert compress_kotlin_source(source, mode="api", max_lines=0) == ""


def test_nested_private_class_and_where_clause_and_typealias() -> None:
    source = """
    typealias Handler<T> = (T) -> Unit

    private class OuterPrivate {
        class InnerPublic {
            fun leak(): Int = 99
        }
    }

    class GenericService<T>
        where T : Comparable<T> {
        constructor(item: T) {
            println(item)
        }

        init {
            require(true)
        }

        fun <R> map(fn: (T) -> R): R
            where R : Any {
            error("stub")
        }
    }
    """
    api_out = compress_kotlin_source(source, mode="api")
    assert "typealias Handler<T> = (T) -> Unit" in api_out
    assert "OuterPrivate" not in api_out
    assert "InnerPublic" not in api_out
    assert "leak" not in api_out
    assert "class GenericService<T>" in api_out
    assert "where T : Comparable<T>" in api_out
    assert "constructor(item: T)" in api_out
    assert "init" not in api_out
    assert "fun <R> map(fn: (T) -> R): R" in api_out
    assert "where R : Any" in api_out
    assert 'error("stub")' not in api_out


def test_single_line_interface_and_backtick_identifiers() -> None:
    source = """
    interface Compact { fun a(): Int; fun b(): String }
    fun `class`(): Unit { return }
    fun `handles { braces }`(): Int = 5
    """
    out = compress_kotlin_source(source, mode="api")
    assert "interface Compact {" in out
    assert "fun a(): Int" in out
    assert "fun b(): String" in out
    assert "fun `class`(): Unit" in out
    assert "fun `handles { braces }`(): Int" in out
    assert "= 5" not in out


@pytest.mark.parametrize(
    "source",
    [
        "class Unclosed { fun a() {",
        "}}} class StillWorks { fun ok(): Int = 1 }",
        'fun broken() = "unclosed string\nclass After { fun ok() = 1 }',
        'fun brokenRaw() = """unclosed raw',
        "/* unclosed comment",
    ],
)
def test_malformed_inputs_do_not_crash(source: str) -> None:
    result = compress_kotlin_source(source, mode="skeleton")
    assert isinstance(result, str)
