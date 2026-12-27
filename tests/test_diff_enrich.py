from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ai_kit.core import diff_enrich
from ai_kit.core.diff_enrich import (
    MAX_UNTRACKED_FILE_BYTES,
    _build_untracked_diff,
    _detect_ast_grep,
    _find_kt_type_definition,
    _run_lint_hints,
    build_enrichment_block,
    extract_composable_param_types,
    safe_truncate_md,
)


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], check=True, cwd=repo, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], check=True, cwd=repo, capture_output=True
    )


def test_safe_truncate_md_short_no_newline_and_fence() -> None:
    assert safe_truncate_md("short", 100) == "short"

    long_single_line = "x" * 200
    truncated = safe_truncate_md(long_single_line, 120)
    assert "[truncated to fit context budget]" in truncated

    fenced = "```kotlin\n" + ("val a = 1\n" * 30) + "```"
    cut = safe_truncate_md(fenced, 120)
    assert cut.count("```") % 2 == 0

    closed = "```text\nline1\n```\n" + ("line2\n" * 30)
    cut_closed = safe_truncate_md(closed, 120)
    assert "[truncated to fit context budget]" in cut_closed


def test_detect_ast_grep_variants(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(diff_enrich.shutil, "which", lambda name: "/usr/bin/ast-grep" if name == "ast-grep" else None)
    assert _detect_ast_grep(tmp_path) == "ast-grep"

    monkeypatch.setattr(diff_enrich.shutil, "which", lambda name: "/usr/bin/sg" if name == "sg" else None)
    monkeypatch.setattr(diff_enrich, "run_cmd_stdout", lambda *_a, **_k: "ast-grep 0.25.0")
    assert _detect_ast_grep(tmp_path) == "sg"

    monkeypatch.setattr(diff_enrich, "run_cmd_stdout", lambda *_a, **_k: "shadow sg")
    assert _detect_ast_grep(tmp_path) is None

    monkeypatch.setattr(diff_enrich.shutil, "which", lambda _name: None)
    assert _detect_ast_grep(tmp_path) is None


def test_extract_composable_param_types_edge_cases() -> None:
    diff = """\
diff --git a/a.kt b/a.kt
index 111..222 100644
--- a/a.kt
+++ b/a.kt
@@ -1,3 +1,5 @@
-@Composable
-fun OldScreen(state: OldState) {}
+@Composable
+fun NewCard(
+    state: CardUiState,
+    onClick: (CardAction) -> Unit = { _ -> DefaultVal },
+    modifier: Modifier = Modifier,
+    extra: ExtraState,
+    items: List<ItemModel>,
+    fourth: FourthModel,
+) {
+@Composable
+fun Unclosed(state: IgnoredState
"""
    assert extract_composable_param_types(diff) == [
        "CardUiState",
        "CardAction",
        "ExtraState",
        "ItemModel",
    ]

    unchanged = " @Composable\n fun Kept(state: KeptState) {}\n"
    assert extract_composable_param_types(unchanged) == []

    no_fun = "+@Composable\n+val x = 1\n"
    assert extract_composable_param_types(no_fun) == []


def test_find_kt_type_definition_ast_grep_and_git_grep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path.resolve()
    _init_git_repo(repo)
    (repo / "app" / "build.gradle.kts").parent.mkdir(parents=True)
    (repo / "app" / "build.gradle.kts").write_text("", encoding="utf-8")
    target = repo / "app" / "State.kt"
    target.write_text("data class CardState(val id: Int)\n", encoding="utf-8")
    other = repo / "other" / "State.kt"
    other.parent.mkdir()
    other.write_text("data class CardState(val id: Int)\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    payload = json.dumps([{"file": "app/State.kt", "range": {"start": {"line": 0}}}])
    monkeypatch.setattr(diff_enrich, "run_cmd_stdout", lambda *_a, **_k: payload)
    assert _find_kt_type_definition(repo, "CardState", {"app"}, "ast-grep") == ("app/State.kt", 1)

    monkeypatch.setattr(diff_enrich, "run_cmd_stdout", lambda *_a, **_k: "{bad json")
    assert _find_kt_type_definition(repo, "CardState", {"app"}, "ast-grep") == ("app/State.kt", 1)

    monkeypatch.setattr(diff_enrich, "run_cmd_stdout", lambda *_a, **_k: "")
    assert _find_kt_type_definition(repo, "MissingType", {"app"}, "ast-grep") is None


def test_build_enrichment_block_android_full_and_slim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path.resolve()
    _init_git_repo(repo)
    (repo / "app" / "src" / "main" / "kotlin").mkdir(parents=True)
    (repo / "app" / "src" / "test" / "kotlin").mkdir(parents=True)
    (repo / "app" / "build.gradle.kts").write_text(
        "android {\n compileSdk = 35\n minSdk = 24\n targetSdk = 35\n}\n",
        encoding="utf-8",
    )
    (repo / "app" / "src" / "main" / "kotlin" / "State.kt").write_text(
        "data class UserUiState(val name: String)\n", encoding="utf-8"
    )
    vm = repo / "app" / "src" / "main" / "kotlin" / "UserVm.kt"
    vm.write_text("class UserVm { fun submitOrder() {} }\n", encoding="utf-8")
    caller = repo / "app" / "src" / "main" / "kotlin" / "Caller.kt"
    caller.write_text("// submitOrder()\nimport foo.submitOrder\nfun go() { submitOrder() }\n", encoding="utf-8")
    (repo / "app" / "src" / "test" / "kotlin" / "UserVmTest.kt").write_text("class UserVmTest\n", encoding="utf-8")
    detekt_rep = repo / "app" / "build" / "reports" / "detekt" / "detekt.xml"
    detekt_rep.parent.mkdir(parents=True)
    detekt_rep.write_text(
        f'<checkstyle><file name="{vm}"><error line="1" message="Boom"/></file>'
        '<file name="/other/Nope.kt"><error line="2" message="Skip"/></file></checkstyle>',
        encoding="utf-8",
    )
    bad_rep = repo / "app" / "build" / "reports" / "detekt" / "bad.xml"
    bad_rep.write_text("<broken", encoding="utf-8")

    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)
    monkeypatch.setattr(diff_enrich.shutil, "which", lambda _name: None)

    diff_text = (
        "+@Composable\n"
        "+fun UserCard(state: UserUiState) {}\n"
        "+fun submitOrder() {}\n"
        "+fun onClick() {}\n"
    )
    slim_block = build_enrichment_block(
        repo,
        diff_text,
        ["app/src/main/kotlin/UserVm.kt"],
        stack="android",
        slim=True,
        no_callers=False,
        mode="review",
        lint_cli_out="",
    )
    assert "compileSdk=35" in slim_block
    assert "Compose state types" not in slim_block

    full_block = build_enrichment_block(
        repo,
        diff_text,
        ["app/src/main/kotlin/UserVm.kt"],
        stack="android",
        slim=False,
        no_callers=False,
        mode="review",
        lint_cli_out="",
    )
    assert "Compose state types from parameters" in full_block
    assert "data class UserUiState" in full_block
    assert "`app/src/main/kotlin/UserVm.kt` -> `app/src/test/kotlin/UserVmTest.kt`" in full_block
    assert "`submitOrder` callers:" in full_block
    assert "[detekt] UserVm.kt:1 Boom" in full_block
    assert "Skip" not in full_block


def test_build_enrichment_block_python_callers_lint_slim_and_generic(tmp_path: Path) -> None:
    repo = tmp_path.resolve()
    _init_git_repo(repo)
    (repo / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.11"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "alpha.py").write_text("def process_item():\n    return 1\n", encoding="utf-8")
    (repo / "src" / "caller.py").write_text(
        "# process_item()\ndef process_item():\n    pass\nvalue = process_item()\n",
        encoding="utf-8",
    )
    for idx in range(32):
        (repo / "tests" / f"test_f{idx:02d}.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], check=True, cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    slim = build_enrichment_block(
        repo,
        "+def process_item():\n",
        ["src/alpha.py"],
        stack="python",
        slim=True,
        no_callers=False,
        mode="review",
        lint_cli_out="",
    )
    assert "requires-python=>=3.11" in slim
    assert "Tests list (`tests/`)" not in slim

    full = build_enrichment_block(
        repo,
        "+def process_item():\n+def _helper():\n",
        ["src/alpha.py"],
        stack="python",
        slim=False,
        no_callers=False,
        mode="review",
        lint_cli_out="src/alpha.py:1:1 F401 unused",
    )
    assert "(+2)" in full
    assert "`process_item` callers:" in full
    assert "_helper" not in full
    assert "F401 unused" in full

    generic_empty = build_enrichment_block(
        repo,
        "+x = 1\n",
        ["a.txt"],
        stack="generic",
        slim=False,
        no_callers=False,
        mode="review",
        lint_cli_out="",
    )
    assert generic_empty == ""

    generic_lint = build_enrichment_block(
        repo,
        "+x = 1\n",
        ["a.txt"],
        stack="generic",
        slim=False,
        no_callers=False,
        mode="review",
        lint_cli_out="lint warning",
    )
    assert "Enrichment (Context)" in generic_lint
    assert "lint warning" in generic_lint


def test_build_enrichment_block_truncates_when_over_budget(tmp_path: Path) -> None:
    repo = tmp_path.resolve()
    long_lint = "\n".join(f"warn {i}: {'x' * 60}" for i in range(60))
    block = build_enrichment_block(
        repo,
        "+x = 1\n",
        ["a.txt"],
        stack="generic",
        slim=False,
        no_callers=True,
        mode="review",
        lint_cli_out=long_lint,
    )
    assert len(block) <= 2600
    assert "Static analysis" in block


def test_run_lint_hints_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _run_lint_hints(tmp_path, "generic") == ""

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(diff_enrich, "resolve_venv_bin", lambda _r, _t: None)
    assert _run_lint_hints(tmp_path, "python", ["a.py"]) == ""

    monkeypatch.setattr(diff_enrich, "resolve_venv_bin", lambda _r, _t: "/usr/bin/ruff")
    assert _run_lint_hints(tmp_path, "python", ["README.md"]) == ""

    monkeypatch.setattr(
        diff_enrich,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["ruff"], returncode=1, stdout="err1\nerr2\n"),
    )
    assert _run_lint_hints(tmp_path, "python", ["a.py"]) == "err1\nerr2"

    monkeypatch.setattr(
        diff_enrich,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["ruff"], returncode=0, stdout=""),
    )
    assert _run_lint_hints(tmp_path, "python", ["a.py"]) == ""

    monkeypatch.setattr(diff_enrich, "find_gradle_runner", lambda *_a, **_k: None)
    assert _run_lint_hints(tmp_path, "android") == ""

    monkeypatch.setattr(diff_enrich, "find_gradle_runner", lambda *_a, **_k: ("gradlew", ["./gradlew", "detekt"]))
    monkeypatch.setattr(diff_enrich, "run_cmd", lambda *_a, **_k: None)
    assert _run_lint_hints(tmp_path, "android") == ""

    monkeypatch.setattr(
        diff_enrich,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(args=["gradlew"], returncode=1, stdout="detekt fail\n"),
    )
    assert _run_lint_hints(tmp_path, "android") == "detekt fail"


def test_build_untracked_diff_filters_and_formats(tmp_path: Path) -> None:
    repo = tmp_path.resolve()
    (repo / "dir").mkdir()
    (repo / "ok.txt").write_bytes(b"hello\r\nworld")
    (repo / "empty.txt").write_bytes(b"")
    (repo / "bin.dat").write_bytes(b"abc\x00def")
    (repo / "bad.txt").write_bytes(b"\xff\xfe")
    (repo / "big.txt").write_bytes(b"a" * (MAX_UNTRACKED_FILE_BYTES + 1))

    diff_body, included, stats = _build_untracked_diff(
        repo,
        ["dir", "../escape.txt", "ok.txt", "empty.txt", "bin.dat", "bad.txt", "big.txt"],
        context_lines=3,
    )
    assert included == ["ok.txt", "empty.txt"]
    assert stats == [("ok.txt", 2), ("empty.txt", 0)]
    assert "+hello\n+world\n\\ No newline at end of file" in diff_body
    assert "diff --git a/empty.txt b/empty.txt" in diff_body
