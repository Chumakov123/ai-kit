from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from ai_kit.commands.apply import apply_patch_text
from ai_kit.commands.ctx import _strip_repomix_preamble, builtin_prompt
from ai_kit.core.android import is_ignored_repo_path, match_repo_glob
from ai_kit.core.contracts import (
    PROMPT_OUTPUT_MARKER,
    REQUEST_END_MARKER,
    REQUEST_RESPONSE_MARKER,
    REQUEST_START_MARKER,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
)
from ai_kit.core.git_repo import norm_sha8, safe_resolve_repo_path
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.request import (
    EOF_MARKER,
    GLOB_COLLAPSE_THRESHOLD,
    MAX_AUTO_SIG_LINES,
    MAX_GLOB_RESULTS,
    MAX_GREP_LINE_LEN,
    MAX_GREP_PER_FILE,
    MAX_READ_CHARS,
    MAX_SIG_LINES,
    READ_EOF_EXTEND_LINES,
    TESTS_GREP_CONTEXT_MAX_LINES,
    TESTS_GREP_CONTEXT_MAX_MATCHES,
    TESTS_MAX_GREP_PER_FILE,
    RequestOp,
    _build_grep_context_lines,
    _clip_first_block_to_budget,
    _count_file_lines,
    _exec_grep,
    _format_read_range,
    _is_tests_scope,
    _normalize_glob_pattern,
    execute_request_text,
    parse_request_ops,
)
from ai_kit.core.signatures import resolve_python_symbol_range


def _init_git_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    return tmp_path


def _commit_all(repo: Path) -> None:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def test_is_request_payload_and_ignore_markers() -> None:
    req = "Немного текста\n<<<<<<< REQUEST\nREAD: foo.py\n>>>>>>> END\n"
    assert is_request_payload(req)
    assert not is_patch_payload(req)

    prompt = f"{PROMPT_OUTPUT_MARKER}\n{req}"
    assert is_outgoing_prompt(prompt)
    assert not is_request_payload(prompt)

    response = f"{REQUEST_RESPONSE_MARKER}\n## File: a.py\n"
    assert is_outgoing_prompt(response)
    assert not is_request_payload(response)
    assert not is_patch_payload(response)


def test_is_outgoing_prompt_ignores_markers_inside_patch_blocks() -> None:
    marker_line = "This file is a " + "merged representation"
    patch = (
        "FILE: src/ai_kit/core/contracts.py\n"
        "<<<<<<< SEARCH\n"
        f'    "{marker_line}",\n'
        "=======\n"
        f'    "{marker_line}",\n'
        ">>>>>>> REPLACE\n"
    )
    assert not is_outgoing_prompt(patch)
    assert is_patch_payload(patch)


def test_parse_request_ops_valid_and_errors() -> None:
    text = textwrap.dedent("""\
    <<<<<<< REQUEST
    # комментарий
    READ: src/a.py:10-20
    READ: src/b.py:5
    SIG: src/a.py
    GLOB: tests/test_*.py
    GREP: def foo bar | src/
    TEST: tests/test_a.py
    UNKNOWN: stuff
    READ: src/bad.py:20-10
    >>>>>>> END
    """)
    ops = parse_request_ops(text)
    assert ops[0].kind == "READ"
    assert (ops[0].arg, ops[0].start_line, ops[0].end_line) == ("src/a.py", 10, 20)
    assert ops[1].kind == "READ"
    assert (ops[1].arg, ops[1].start_line, ops[1].end_line) == ("src/b.py", 1, 30)
    assert ops[2].kind == "SIG" and ops[2].arg == "src/a.py"
    assert ops[3].kind == "GLOB" and ops[3].arg == "tests/test_*.py"
    assert ops[4].kind == "GREP" and ops[4].arg == "def foo bar" and ops[4].scope == "src/"
    assert ops[5].kind == "TEST" and ops[5].arg == "tests/test_a.py"
    assert ops[6].kind == "ERROR"
    assert ops[7].kind == "ERROR"


def test_glob_and_sensitive_ignores() -> None:
    assert match_repo_glob("tests/test_a.py", "tests/test_*.py")
    assert match_repo_glob("src/sub/mod.py", "src/**/*.py")
    assert is_ignored_repo_path(".env")
    assert is_ignored_repo_path("app/.env.local")
    assert is_ignored_repo_path("keys/release.keystore")
    assert is_ignored_repo_path(".git/config")
    assert not is_ignored_repo_path("src/env_helper.py")


def test_safe_resolve_and_packer_ignore(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (repo / ".ai" / "undo").mkdir(parents=True)
    (repo / ".ai" / "undo" / "snap.json").write_text("{}", encoding="utf-8")

    assert safe_resolve_repo_path(repo, "src/ok.py") is not None
    assert safe_resolve_repo_path(repo, "../outside.py") is None
    assert safe_resolve_repo_path(repo, ".git/HEAD") is None
    assert safe_resolve_repo_path(repo, ".ai/undo/snap.json") is None

    monkeypatch.setattr("shutil.which", lambda _name: None)
    packed = pack_files_markdown(repo, ["src/ok.py", ".env"])
    assert "src/ok.py" in packed
    assert ".env" not in packed


def test_execute_request_read_sig_glob_grep(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "src").mkdir()
    src_body = "def alpha(x: int) -> int:\n    return x + 1\n\ndef beta() -> str:\n    return 'ok'\n"
    (repo / "src" / "demo.py").write_text(src_body, encoding="utf-8")
    (repo / ".env").write_text("API_KEY=supersecretvalue12345\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_demo.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)

    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: src/demo.py:1-2
    SIG: src/demo.py
    GLOB: src/**/*.py
    GREP: def alpha | src/
    GREP: nonexistent_symbol_xyz
    READ: .env
    READ: ../escape.py
    TEST: tests/test_demo.py
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, allow_test=False)
    assert rc == 0
    assert resp.startswith(REQUEST_RESPONSE_MARKER)
    assert not is_patch_payload(resp)
    assert (
        "> For edits, output FILE:/SEARCH/REPLACE (using [sha:] from READ), "
        "WRITE:/CONTENT, MOVE:, or DELETE:." in resp
    )
    assert f"[sha:{norm_sha8(src_body)}]" in resp
    assert "1| def alpha(x: int) -> int:" in resp
    assert "def beta() -> str: ..." in resp
    assert "src/demo.py" in resp
    assert "No matches found." in resp
    assert "excluded by security/ignore policy" in resp
    assert "unsafe path" in resp
    assert "disabled" in resp


def test_execute_request_large_file_window_and_secret_block(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "big.py").write_text(
        "\n".join(f"def fn_{i}() -> int:\n    return {i}" for i in range(180)) + "\n",
        encoding="utf-8",
    )
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc_full, resp_full = execute_request_text("<<<<<<< REQUEST\nREAD: big.py\n>>>>>>> END\n", repo)
    assert rc_full == 0
    assert "(360 lines)" in resp_full
    assert "READ: big.py:" not in resp_full
    assert "### Manifest [COMPLETE]" in resp_full
    assert resp_full.endswith(EOF_MARKER)

    rc, resp = execute_request_text(
        "<<<<<<< REQUEST\nREAD: big.py\n>>>>>>> END\n",
        repo,
        max_tokens=900,
    )
    assert rc == 0
    assert "showing lines 1-" in resp
    assert "[TRUNCATED]" in resp
    assert "READ: big.py:" in resp
    assert "Signatures `big.py`" in resp
    assert "### Manifest [TRUNCATED]" in resp
    assert resp.endswith(EOF_MARKER)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: False)
    rc_blocked, resp_blocked = execute_request_text("<<<<<<< REQUEST\nREAD: big.py:1-5\n>>>>>>> END\n", repo)
    assert rc_blocked == 2
    assert resp_blocked == ""


def test_apply_patch_text_rejects_mixed_request_and_patch(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    target = repo / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    _commit_all(repo)

    mixed = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: app.py
    >>>>>>> END

    FILE: app.py
    <<<<<<< SEARCH
    value = 1
    =======
    value = 2
    >>>>>>> REPLACE
    """)
    rc = apply_patch_text(mixed, repo)
    assert rc == 1
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_strip_repomix_preamble_and_prompt_spacing() -> None:
    intro = "This file is a " + "merged representation"
    single = (
        f"{intro}\n\n# File Summary\n## Notes\n- lots of noise\n\n"
        "# Directory Structure\n````\nREADME.md\n````\n\n"
        "# Files\n\n## File: README.md\n```md\n# hi\n```"
    )
    cleaned_single = _strip_repomix_preamble(single)
    assert "File Summary" not in cleaned_single
    assert "Directory Structure" not in cleaned_single
    assert "⋮----" not in cleaned_single
    assert cleaned_single.startswith("# Files")

    multi_compressed = (
        f"{intro}\n\n# File Summary\nnoise\n\n"
        "# Directory Structure\n```\na.py\nb.py\n```\n\n"
        "# Files\n\n## File: a.py\n```py\ndef f()\n⋮----\n```"
    )
    cleaned_multi = _strip_repomix_preamble(multi_compressed, compressed=True)
    assert cleaned_multi.startswith("> Compressed code (⋮----")
    assert "# Directory Structure" in cleaned_multi
    assert "File Summary" not in cleaned_multi

    cleaned_uncompressed_literal = _strip_repomix_preamble(multi_compressed, compressed=False)
    assert not cleaned_uncompressed_literal.startswith("> Compressed code")
    assert "File Summary" not in cleaned_uncompressed_literal

    plan_prompt = builtin_prompt("plan", "python")
    assert ">>>>>>> END\n\nIf context is missing" in plan_prompt


def test_execute_request_char_limit_out_of_range_grep_and_allow_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "long_lines.py").write_text(
        "\n".join(f"x_{i} = '{'a' * 200}'" for i in range(120)) + "\n",
        encoding="utf-8",
    )
    (repo / "short.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    _commit_all(repo)

    (repo / "untracked.py").write_text("unique_untracked_marker = 42\n", encoding="utf-8")
    (repo / ".ai" / "undo").mkdir(parents=True)
    (repo / ".ai" / "undo" / "snap.json").write_text('{"k": "unique_untracked_marker"}\n', encoding="utf-8")
    (repo / "secret.py").write_text('KEY = "AKIA1234567890ABCDEF"\n', encoding="utf-8")

    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: long_lines.py
    READ: short.py:99-105
    GREP: unique_untracked_marker
    GREP: x | .ai/undo/*.json
    GREP: x | .git/config
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo)
    assert rc == 0
    assert "READ: long_lines.py:" in resp
    assert "line 99 out of range, file has 2 lines" in resp
    assert "untracked.py (1 match)" in resp
    assert "1: unique_untracked_marker = 42" in resp
    assert "Rejected: unsafe path." in resp

    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    secret_req = "<<<<<<< REQUEST\nREAD: secret.py\n>>>>>>> END\n"
    rc_blocked, _ = execute_request_text(secret_req, repo, allow_secrets=False)
    assert rc_blocked == 2
    rc_allowed, resp_allowed = execute_request_text(secret_req, repo, allow_secrets=True)
    assert rc_allowed == 0
    assert "AKIA1234567890ABCDEF" in resp_allowed


def test_execute_request_clips_first_block_preserving_4tick_fence(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    md_block = "```python\n" + ("print('hello world')\n" * 6) + "```\n"
    (repo / "guide.md").write_text(md_block * 12, encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text(
        "<<<<<<< REQUEST\nREAD: guide.md\n>>>>>>> END\n",
        repo,
        max_tokens=300,
    )
    assert rc == 0
    assert "````markdown\n" in resp
    assert "\n````" in resp
    assert "[TRUNCATED]" in resp
    assert "### Manifest [TRUNCATED]" in resp
    assert resp.endswith(EOF_MARKER)

    raw_block = "## File: guide.md [sha:0123abcd]\n````markdown\n" + (md_block * 6) + "````"
    clipped = _clip_first_block_to_budget(raw_block, 100, 10)
    assert "\n````\n\n> Обрезано по бюджету ~100 токенов." in clipped


def test_execute_request_grep_context_and_window_merge(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    lines = [f"line_{i} = {i}" for i in range(1, 26)]
    lines[1] = f"ctx_long = '{'z' * 240}'"
    lines[2] = "target_sym = 3"
    lines[5] = "target_sym = 6"
    lines[21] = "target_sym = 22"
    (repo / "merged.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text("<<<<<<< REQUEST\nGREP: target_sym\n>>>>>>> END\n", repo)
    assert rc == 0
    assert "(3 matches, context ±2)" in resp
    assert "merged.py (3 matches)" in resp
    assert "1- line_1 = 1" in resp
    assert "3: target_sym = 3" in resp
    assert "4- line_4 = 4" in resp
    assert "5- line_5 = 5" in resp
    assert "6: target_sym = 6" in resp
    assert "8- line_8 = 8" in resp
    assert "9- " not in resp
    assert "19- " not in resp
    assert "\n--\n20- line_20 = 20" in resp
    assert "22: target_sym = 22" in resp
    assert "24- line_24 = 24" in resp
    assert "25- " not in resp
    assert resp.count("4- line_4 = 4") == 1
    ctx_long_line = next(ln for ln in resp.splitlines() if ln.startswith("2- "))
    assert len(ctx_long_line) <= MAX_GREP_LINE_LEN
    assert ctx_long_line.endswith("...")


def test_execute_request_grep_no_context_when_many_matches_or_files(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    many_lines = []
    for i in range(22):
        many_lines.extend([f"before_{i} = {i}", f"hit_many = {i}", f"after_{i} = {i}"])
    (repo / "many.py").write_text("\n".join(many_lines) + "\n", encoding="utf-8")
    for i in range(11):
        (repo / f"f{i}.py").write_text(f"ctx_a = {i}\nhit_files = {i}\nctx_b = {i}\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GREP: hit_many
    GREP: hit_files
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo)
    assert rc == 0
    assert "context ±" not in resp
    assert "summary" not in resp
    assert "## GREP: hit_many (22 matches)" in resp
    assert "many.py (22 matches)" in resp
    assert "... (+14 more matches in many.py)" in resp
    assert "before_0" not in resp
    assert "after_0" not in resp
    assert "Showing 8 of 22 matches. Narrow scope: `GREP: hit_many | path/to/dir`." in resp
    assert "## GREP: hit_files (11 matches)" in resp
    assert "f0.py (1 match)" in resp
    assert "2: hit_files = 0" in resp
    assert "ctx_a" not in resp
    assert "ctx_b" not in resp


def test_execute_request_grep_context_filters_ignore_secrets_and_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "app.py").write_text(
        "top = 1\n"
        'SECRET_NEAR = "AKIA1234567890ABCDEF"\n'
        "needle_token = 42\n"
        "bottom = 2\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("needle_token=hidden\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.foundation.secrets.shutil.which", lambda _name: None)
    req = "<<<<<<< REQUEST\nGREP: needle_token\n>>>>>>> END\n"
    rc_blocked, resp_blocked = execute_request_text(req, repo, allow_secrets=False)
    assert rc_blocked == 2
    assert resp_blocked == ""

    rc_allowed, resp_allowed = execute_request_text(req, repo, allow_secrets=True)
    assert rc_allowed == 0
    assert "(1 match, context ±2)" in resp_allowed
    assert "app.py (1 match)" in resp_allowed
    assert "3: needle_token = 42" in resp_allowed
    assert "2- SECRET_NEAR" in resp_allowed
    assert ".env" not in resp_allowed
    assert "hidden" not in resp_allowed

    outside = tmp_path / "outside.py"
    outside.write_text("outside_secret_line = 999\n", encoding="utf-8")
    link = repo / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")

    ctx_lines, used_ctx, count = _build_grep_context_lines(
        repo,
        {"link.py": [1]},
        {"link.py": ["link.py:1:outside_secret_line = 999"]},
        "",
    )
    assert ctx_lines == []
    assert not used_ctx
    assert count == 0


def test_parse_request_ops_edge_cases() -> None:
    assert parse_request_ops("   \n\t ") == []

    bad_ops = parse_request_ops(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        READ:
        READ: :1-5
        READ: a.py:0-5
        READ: :5
        READ: a.py:0
        SIG:
        GLOB:
        GREP:
        <<<<<<< REQUEST
        READ: a.py
        <<<<<<< SEARCH
        READ: ignored.py
        """)
    )
    errors = [op.error for op in bad_ops]
    assert len(bad_ops) == 11
    assert all(op.kind == "ERROR" for op in bad_ops[:9])
    assert "empty path for READ" in errors[0]
    assert "empty path in range" in errors[1]
    assert "invalid line range '0-5'" in errors[2]
    assert "empty path in ':5'" in errors[3]
    assert "invalid line number '0'" in errors[4]
    assert "empty path for SIG" in errors[5]
    assert "empty pattern for GLOB" in errors[6]
    assert "empty pattern for GREP" in errors[7]
    assert "unclosed REQUEST block before new marker" in errors[8]
    assert bad_ops[9].kind == "READ" and bad_ops[9].arg == "a.py"
    assert bad_ops[10].kind == "ERROR"
    assert "unclosed REQUEST block before new marker" in errors[10]

    unclosed_ops = parse_request_ops("<<<<<<< REQUEST\nREAD: b.py\n")
    assert unclosed_ops[0].kind == "READ" and unclosed_ops[0].arg == "b.py"
    assert unclosed_ops[1].kind == "ERROR"
    assert "missing >>>>>>> END" in unclosed_ops[1].error


def test_parse_request_ops_sha_tags_and_empty_blocks() -> None:
    sha8 = "0123abcd"
    sha64 = "a" * 64
    text = textwrap.dedent(f"""\
    <<<<<<< REQUEST
    READ: src/a.py [sha:{sha8}]
    READ: src/b.py:10-20 [sha:{sha8.upper()}]
    READ: src/c.py:5 [sha:{sha64}]
    READ: `src/d.py` [sha:{sha8}]
    READ: `src/e.py [sha:{sha8}]`
    READ: app/users/[id]/page.tsx [sha:{sha8}]
    SIG: src/a.py [sha:{sha8.upper()}]
    SIG: `src/b.py` [sha:{sha8}]
    >>>>>>> END
    """)
    ops = parse_request_ops(text)
    assert len(ops) == 8
    assert ops[0].kind == "READ" and ops[0].arg == "src/a.py" and ops[0].expected_sha == sha8
    assert ops[0].describe() == f"READ: src/a.py [sha:{sha8}]"
    assert (ops[1].arg, ops[1].start_line, ops[1].end_line, ops[1].expected_sha) == (
        "src/b.py",
        10,
        20,
        sha8,
    )
    assert ops[1].describe() == f"READ: src/b.py:10-20 [sha:{sha8}]"
    assert (ops[2].arg, ops[2].start_line, ops[2].end_line, ops[2].expected_sha) == (
        "src/c.py",
        1,
        30,
        sha64,
    )
    assert ops[3].arg == "src/d.py" and ops[3].expected_sha == sha8
    assert ops[4].arg == "src/e.py" and ops[4].expected_sha == sha8
    assert ops[5].arg == "app/users/[id]/page.tsx" and ops[5].expected_sha == sha8
    assert ops[6].kind == "SIG" and ops[6].arg == "src/a.py" and ops[6].expected_sha == sha8
    assert ops[6].describe() == f"SIG: src/a.py [sha:{sha8}]"
    assert ops[7].kind == "SIG" and ops[7].arg == "src/b.py" and ops[7].expected_sha == sha8

    bad_sha = parse_request_ops(
        textwrap.dedent(f"""\
        <<<<<<< REQUEST
        READ: src/a.py [sha:]
        READ: src/a.py [sha:1234567]
        READ: src/a.py [sha:{"a" * 65}]
        READ: src/a.py [sha:zzzzzzzz]
        READ: src/a.py [sha:0123abcd
        READ: src/a.py [sha:0123abcd] extra
        READ: src/a.py [sha:0123abcd] [sha:deadbeef]
        SIG: src/a.py [sha:bad]
        READ: [sha:0123abcd]
        SIG: [sha:0123abcd]
        >>>>>>> END
        """)
    )
    assert len(bad_sha) == 10
    assert all(op.kind == "ERROR" for op in bad_sha)
    assert all("invalid sha tag" in op.error for op in bad_sha[:8])
    assert "empty path for READ" in bad_sha[8].error
    assert "empty path for SIG" in bad_sha[9].error

    empty_ops = parse_request_ops(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        >>>>>>> END
        <<<<<<< REQUEST

        >>>>>>> END
        <<<<<<< REQUEST
        # comment only
          # another comment
        >>>>>>> END
        <<<<<<< REQUEST
        READ: ok.py
        >>>>>>> END
        <<<<<<< REQUEST
        # empty after valid block
        >>>>>>> END
        """)
    )
    assert len(empty_ops) == 5
    assert [op.kind for op in empty_ops] == ["ERROR", "ERROR", "ERROR", "READ", "ERROR"]
    assert empty_ops[0].error == "empty REQUEST block"
    assert empty_ops[1].error == "empty REQUEST block"
    assert empty_ops[2].error == "empty REQUEST block"
    assert empty_ops[3].arg == "ok.py"
    assert empty_ops[4].error == "empty REQUEST block"

    unclosed_empty = parse_request_ops("<<<<<<< REQUEST\n# only comment\n")
    assert len(unclosed_empty) == 1
    assert unclosed_empty[0].kind == "ERROR"
    assert "missing >>>>>>> END" in unclosed_empty[0].error


def test_exec_read_sig_and_glob_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "notes.txt").write_text("just plain text\n", encoding="utf-8")
    (repo / "empty.txt").write_text("", encoding="utf-8")
    (repo / "one_huge.txt").write_text("x" * (MAX_READ_CHARS + 50) + "\n", encoding="utf-8")
    (repo / "big_plain.txt").write_text(
        "\n".join(f"plain line {i}" for i in range(310)) + "\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "many").mkdir()
    for i in range(75):
        (repo / "many" / f"f_{i:02d}.py").write_text(f"v = {i}\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: missing.py
    READ: empty.txt
    READ: one_huge.txt
    READ: big_plain.txt
    SIG: ../escape.py
    SIG: .env
    SIG: missing.py
    SIG: src/notes.txt
    GLOB: .
    GLOB: ./src/*.txt
    GLOB: src
    GLOB: ../escape/*
    GLOB: nonexistent/*.py
    GLOB: many/*.py
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=60000)
    assert rc == 0
    assert "File not found. Try `GLOB: *missing.py`." in resp
    assert "## File: empty.txt" in resp and "(empty file)" in resp
    assert "## File: one_huge.txt" in resp and "..." in resp
    assert "## File: big_plain.txt" in resp and "### Signatures" not in resp
    assert "Rejected: unsafe path or symlink outside repository." in resp
    assert "Rejected: file excluded by security/ignore policy." in resp
    assert "AST signatures are not supported" in resp
    assert "## GLOB: ." in resp and "src/notes.txt (1 lines)" in resp
    assert "empty.txt (0 lines)" in resp
    assert "big_plain.txt (310 lines)" in resp
    assert "## GLOB: ./src/*.txt" in resp
    assert "## GLOB: src (1 found)" in resp
    assert "## GLOB: ../escape/*\nRejected: path outside repository." in resp
    assert "## GLOB: nonexistent/*.py\nNo matches found." in resp
    assert "many/ (75 files)" in resp
    assert (
        "Collapsed 1 directory (75 files). Narrow: `GLOB: many/f_[0-3]*`, `GLOB: many/f_[4-7]*`."
        in resp
    )
    assert "GLOB: many/**" not in resp

    monkeypatch.setattr("ai_kit.core.request.git_ls_files", lambda *_a, **_kw: [])
    rc_walk, resp_walk = execute_request_text(
        "<<<<<<< REQUEST\nGLOB: ./\n>>>>>>> END\n",
        repo,
        max_tokens=30000,
    )
    assert rc_walk == 0
    assert "big_plain.txt (310 lines)" in resp_walk
    assert "many/ (75 files)" in resp_walk
    assert (
        "Collapsed 1 directory (75 files). Narrow: `GLOB: many/f_[0-3]*`, `GLOB: many/f_[4-7]*`."
        in resp_walk
    )
    assert "GLOB: many/**" not in resp_walk


def test_exec_grep_edge_cases_and_context_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("sym_dot = 1\n", encoding="utf-8")

    dense_lines: list[str] = []
    for i in range(15):
        dense_lines.extend([f"pad_{i}_{k} = {k}" for k in range(8)])
        dense_lines.append(f"tight_sym({i})")
    (repo / "src" / "tight.py").write_text("\n".join(dense_lines) + "\n", encoding="utf-8")

    many_lines = [f"bulk_sym_{i} = '{'z' * 210}'" for i in range(45)]
    (repo / "src" / "bulk.py").write_text("\n".join(many_lines) + "\n", encoding="utf-8")

    outside = tmp_path / "outside_dir"
    outside.mkdir()
    link = repo / "escape_dir"
    has_symlink = True
    try:
        link.symlink_to(outside)
    except OSError:
        has_symlink = False
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GREP: sym_dot | .
    GREP: sym_dot | ../outside
    GREP: sym_dot | :top
    GREP: [unclosed
    GREP: bulk_sym_
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=40000)
    assert rc == 0
    assert "## GREP: sym_dot | . (1 match, context ±2)" in resp
    assert "## GREP: sym_dot | ../outside\nRejected: path outside repository." in resp
    assert "## GREP: sym_dot | :top\nRejected: path outside repository." in resp
    assert "## GREP: [unclosed (literal fallback)\nNo matches found." in resp
    assert "(45 matches in 1 file, summary)" in resp
    assert "src/bulk.py (45 matches)" in resp
    assert "Narrow scope: `GREP: bulk_sym_ | path/to/dir`." in resp

    if has_symlink:
        rc_sym, resp_sym = execute_request_text(
            "<<<<<<< REQUEST\nGREP: sym_dot | escape_dir\n>>>>>>> END\n",
            repo,
        )
        assert rc_sym == 0
        assert "Rejected: unsafe path." in resp_sym

    rc_tight, resp_tight = execute_request_text(
        "<<<<<<< REQUEST\nGREP: tight_sym\n>>>>>>> END\n",
        repo,
        max_tokens=400,
    )
    assert rc_tight == 0
    assert "(15 matches)" in resp_tight
    assert "context ±" not in resp_tight
    assert "src/tight.py (15 matches)" in resp_tight
    assert "... (+7 more matches in src/tight.py)" in resp_tight

    # Test _build_grep_context_lines defensive fallbacks directly
    (repo / "src" / "bin.dat").write_bytes(b"sym\x00binary\n")
    (repo / "src" / "short_ctx.py").write_text("only_one = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    orig_read = Path.read_text

    def _flaky_read(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "oserr.py":
            raise OSError("disk fail")
        return orig_read(self, *args, **kwargs)  # type: ignore[arg-type]

    (repo / "src" / "oserr.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", _flaky_read)

    ctx_lines, used_ctx, count = _build_grep_context_lines(
        repo,
        {
            ".env": [1],
            "src/deleted.py": [1],
            "src/oserr.py": [1],
            "src/bin.dat": [1],
            "src/short_ctx.py": [99],
        },
        {
            ".env": [".env:1:SECRET=1"],
            "src/deleted.py": ["src/deleted.py:1:gone"],
            "src/oserr.py": ["src/oserr.py:1:oserr"],
            "src/bin.dat": ["src/bin.dat:1:bin"],
            "src/short_ctx.py": ["src/short_ctx.py:99:oob"],
        },
        "",
    )
    assert not used_ctx
    assert count == 4
    assert ctx_lines == [
        "src/deleted.py:1:gone",
        "--",
        "src/oserr.py:1:oserr",
        "--",
        "src/bin.dat:1:bin",
        "--",
        "src/short_ctx.py:99:oob",
    ]
    monkeypatch.setattr(Path, "read_text", orig_read)

    # Subprocess error & malformed/filtered git grep output
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("git missing")),
    )
    rc_err, resp_err = execute_request_text("<<<<<<< REQUEST\nGREP: sym_dot\n>>>>>>> END\n", repo)
    assert rc_err == 0
    assert "Error running git grep: git missing" in resp_err

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("git")),
    )
    rc_no_git, resp_no_git = execute_request_text(
        "<<<<<<< REQUEST\nGREP: sym_dot\n>>>>>>> END\n",
        repo,
    )
    assert rc_no_git == 0
    assert "`git` not found in environment." in resp_no_git

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout="no_colon\n.env:1:ignored\nsrc/a.py:notnum:bad\nsrc/a.py:0:zero\n",
        ),
    )
    rc_plain, resp_plain = execute_request_text(
        "<<<<<<< REQUEST\nGREP: sym_dot\n>>>>>>> END\n",
        repo,
    )
    assert rc_plain == 0
    assert "src/a.py:notnum:bad" in resp_plain
    assert "src/a.py:0:zero" in resp_plain

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout="no_colon\n.env:1:ignored\n",
        ),
    )
    rc_empty, resp_empty = execute_request_text(
        "<<<<<<< REQUEST\nGREP: sym_dot\n>>>>>>> END\n",
        repo,
    )
    assert rc_empty == 0
    assert "No matches found." in resp_empty


def test_exec_test_branches_python_android_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "python")
    monkeypatch.setattr("ai_kit.core.request.resolve_venv_bin", lambda _r, _name: None)

    rc_no_bin, resp_no_bin = execute_request_text(
        "<<<<<<< REQUEST\nTEST: ruff\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_no_bin == 0
    assert "`ruff` not found in environment." in resp_no_bin
    assert "`pytest` not found in environment." in resp_no_bin

    monkeypatch.setattr("ai_kit.core.request.resolve_venv_bin", lambda _r, name: name)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout=""),
    )
    rc_py, resp_py = execute_request_text(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        TEST: ruff
        TEST: all
        TEST: .
        TEST: -k bad
        TEST: tests/missing_test.py
        >>>>>>> END
        """),
        repo,
        allow_test=True,
    )
    assert rc_py == 0
    assert "## TEST: ruff — OK" in resp_py
    assert "## TEST: all — OK" in resp_py
    assert "(no output)" in resp_py
    assert "## TEST: . — OK" in resp_py
    assert "Rejected: CLI flags are not allowed." in resp_py
    assert "Test path not found in repository." in resp_py

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("spawn fail")),
    )
    rc_run_err, resp_run_err = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_run_err == 0
    assert "Launch error: failed to run command." in resp_run_err
    assert "spawn fail" not in resp_run_err

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd, 60)),
    )
    rc_timeout, resp_timeout = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_timeout == 0
    assert "Timed out after 60s." in resp_timeout

    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "android")
    monkeypatch.setattr("ai_kit.core.request.find_gradle_runner", lambda *_a, **_kw: None)
    rc_no_gradle, resp_no_gradle = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_no_gradle == 0
    assert "`ai-gradle` / `gradlew` not found in environment." in resp_no_gradle

    monkeypatch.setattr(
        "ai_kit.core.request.find_gradle_runner",
        lambda *_a, **_kw: ("./gradlew", ["./gradlew", "testDebugUnitTest"]),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0, stdout="BUILD SUCCESS\n"),
    )
    rc_and, resp_and = execute_request_text(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        TEST: all
        TEST: com.example.DemoTest
        TEST: bad;cmd
        >>>>>>> END
        """),
        repo,
        allow_test=True,
    )
    assert rc_and == 0
    assert "## TEST: all — OK" in resp_and
    assert "## TEST: com.example.DemoTest — OK" in resp_and
    assert "Rejected: invalid test filter." in resp_and

    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "generic")
    rc_gen, resp_gen = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_gen == 0
    assert "Automated tests are not configured for stack `generic`." in resp_gen


def test_execute_request_text_prompt_empty_error_and_multiop_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "a.txt").write_text("alpha\n", encoding="utf-8")
    (repo / "b.txt").write_text("\n".join(f"beta {i}" for i in range(60)) + "\n", encoding="utf-8")
    _commit_all(repo)

    rc_prompt, resp_prompt = execute_request_text(
        f"{PROMPT_OUTPUT_MARKER}\n<<<<<<< REQUEST\nREAD: a.txt\n>>>>>>> END\n",
        repo,
    )
    assert (rc_prompt, resp_prompt) == (2, "")

    rc_none, resp_none = execute_request_text("plain text without request", repo)
    assert rc_none == 1
    assert "Блоки REQUEST не найдены." in resp_none

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc_multi, resp_multi = execute_request_text(
        "<<<<<<< REQUEST\nUNKNOWN: bad\nREAD: a.txt\nREAD: b.txt\n>>>>>>> END\n",
        repo,
        max_tokens=90,
    )
    assert rc_multi == 0
    assert "## ERROR\nunknown directive: UNKNOWN: bad" in resp_multi
    assert "Оставшиеся запросы (начиная с `READ: b.txt`)" in resp_multi
    assert "### Manifest [TRUNCATED]" in resp_multi
    assert "- `OMITTED (budget)` — `READ: b.txt`" in resp_multi
    assert resp_multi.endswith(EOF_MARKER)

    monkeypatch.setattr(
        "ai_kit.core.request.parse_request_ops",
        lambda _t: [RequestOp("WEIRD", "x")],
    )
    rc_weird, resp_weird = execute_request_text("<<<<<<< REQUEST\nREAD: a.txt\n>>>>>>> END\n", repo)
    assert rc_weird == 0
    assert "## ERROR\nUnknown operation: WEIRD" in resp_weird


def test_exec_test_exception_does_not_leak_raw_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    _commit_all(repo)

    marker = "INTERNAL_EXC_MARKER_7f3a"
    exc_message = f"spawn failed: {marker} /secret/internal/path"
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "python")
    monkeypatch.setattr("ai_kit.core.request.resolve_venv_bin", lambda _r, name: name)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(exc_message)),
    )

    rc, resp = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc == 0
    assert "Launch error: failed to run command." in resp
    assert exc_message not in resp
    assert marker not in resp
    assert "/secret/internal/path" not in resp


def test_exec_read_eol_metadata_encoding_and_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "crlf.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (repo / "cr.txt").write_bytes(b"line1\rline2\r")
    (repo / "mixed.txt").write_bytes(b"one\r\ntwo\nthree")
    (repo / "no_nl.py").write_bytes(b"x = 1\ny = 2")
    (repo / "empty.txt").write_bytes(b"")
    (repo / "bad_utf8.txt").write_bytes(b"ok\xffline\n")
    (repo / "blob.bin").write_bytes(b"\x89PNG\r\n\x00\x01\x02")
    _commit_all(repo)

    expected_crlf_sha = norm_sha8("a = 1\nb = 2\n")
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: crlf.py
    READ: cr.txt
    READ: mixed.txt
    READ: no_nl.py
    READ: empty.txt
    READ: bad_utf8.txt
    READ: blob.bin
    SIG: blob.bin
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=20000)
    assert rc == 0
    assert f"## File: crlf.py [sha:{expected_crlf_sha}] (2 lines, crlf)" in resp
    assert "## File: cr.txt" in resp and "(2 lines, cr)" in resp
    assert "## File: mixed.txt" in resp and "(3 lines, mixed, no-trailing-newline)" in resp
    assert "## File: no_nl.py" in resp and "(2 lines, no-trailing-newline)" in resp
    assert "## File: empty.txt" in resp and "(empty file)" in resp
    assert "## File: bad_utf8.txt" in resp and "(1 lines, invalid-utf8)" in resp
    assert "ok\ufffdline" in resp
    assert "## READ: blob.bin\nRejected: binary file detected (contains NUL bytes)." in resp
    assert "## SIG: blob.bin\nRejected: binary file detected (contains NUL bytes)." in resp


def test_exec_read_sig_sha_unchanged_mismatch_and_security_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "src").mkdir()
    body = "def greet(name: str) -> str:\n    return name\n"
    crlf_body = body.replace("\n", "\r\n")
    (repo / "src" / "mod.py").write_bytes(crlf_body.encode("utf-8"))
    (repo / "empty.txt").write_bytes(b"")
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
    _commit_all(repo)

    sha8 = norm_sha8(body)
    sha64 = hashlib.sha256(body.encode("utf-8")).hexdigest()
    env_sha = norm_sha8("SECRET=123\n")
    empty_sha = norm_sha8("")

    outside = tmp_path / "outside.py"
    outside.write_text("ext = 1\n", encoding="utf-8")
    outside_sha = norm_sha8("ext = 1\n")
    link = repo / "link.py"
    has_symlink = True
    try:
        link.symlink_to(outside)
    except OSError:
        has_symlink = False

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req_lines = [
        "<<<<<<< REQUEST",
        f"READ: src/mod.py [sha:{sha8}]",
        f"READ: src/mod.py:1-1 [sha:{sha64}]",
        f"SIG: src/mod.py [sha:{sha8}]",
        f"READ: empty.txt [sha:{empty_sha}]",
        "READ: src/mod.py [sha:deadbeef]",
        "SIG: src/mod.py [sha:deadbeef]",
        f"READ: .env [sha:{env_sha}]",
        f"SIG: .env [sha:{env_sha}]",
        f"READ: ../outside.py [sha:{outside_sha}]",
    ]
    if has_symlink:
        req_lines.append(f"READ: link.py [sha:{outside_sha}]")
        req_lines.append(f"SIG: link.py [sha:{outside_sha}]")
    req_lines.append(">>>>>>> END")

    rc, resp = execute_request_text("\n".join(req_lines) + "\n", repo, max_tokens=20000)
    assert rc == 0
    assert f"## File: src/mod.py — UNCHANGED [sha:{sha8}]" in resp
    assert f"## File: src/mod.py:1-1 — UNCHANGED [sha:{sha8}]" in resp
    assert f"## SIG: src/mod.py — UNCHANGED [sha:{sha8}]" in resp
    assert f"## File: empty.txt — UNCHANGED [sha:{empty_sha}]" in resp
    assert f"## File: src/mod.py [sha:{sha8}] (2 lines, crlf)" in resp
    assert f"## SIG: src/mod.py [sha:{sha8}] (crlf)" in resp
    assert "def greet(name: str) -> str: ..." in resp
    assert "## READ: .env\nRejected: file excluded by security/ignore policy." in resp
    assert "## SIG: .env\nRejected: file excluded by security/ignore policy." in resp
    assert "## READ: ../outside.py\nRejected: unsafe path or symlink outside repository." in resp
    if has_symlink:
        assert "## READ: link.py\nRejected: unsafe path or symlink outside repository." in resp
        assert "## SIG: link.py\nRejected: unsafe path or symlink outside repository." in resp


def test_exec_read_sig_file_not_found_suggestions_and_ignore_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    for rel in (
        "src/a/config.py",
        "src/b/config.py",
        "lib/config.py",
        "extra/config.py",
        "src/request.py",
        "src/app/UserService.kt",
        "src/demo.kt",
        "src/deleted_item.py",
        ".env",
        "secret/config.py",
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("secret/\n", encoding="utf-8")
    _commit_all(repo)

    (repo / "src" / "deleted_item.py").unlink()
    outside = tmp_path / "outside_config.py"
    outside.write_text("ext = 1\n", encoding="utf-8")
    sym_path = repo / "src" / "sub_link" / "config.py"
    sym_path.parent.mkdir(parents=True, exist_ok=True)
    has_symlink = True
    try:
        sym_path.symlink_to(outside)
    except OSError:
        has_symlink = False

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req_lines = [
        "<<<<<<< REQUEST",
        "READ: wrong/a/config.py",
        "READ: src/sub/reqeust.py",
        "READ: src\\app\\userservice.kt",
        "SIG: src/demo.py",
        "READ: src/deleted_item.py",
        "READ: zzz_totally_unrelated_987654.xyz",
    ]
    if has_symlink:
        req_lines.append("READ: wrong/sub_link/config.py")
    req_lines.append(">>>>>>> END")
    rc, resp = execute_request_text("\n".join(req_lines) + "\n", repo, max_tokens=20000)
    assert rc == 0

    sections = resp.split("## ")
    cfg_sec = next(s for s in sections if s.startswith("READ: wrong/a/config.py"))
    assert "File not found. Did you mean:" in cfg_sec
    assert "- `src/a/config.py`" in cfg_sec
    assert "secret/config.py" not in cfg_sec
    assert ".env" not in cfg_sec
    assert cfg_sec.count("\n- `") == 3

    typo_sec = next(s for s in sections if s.startswith("READ: src/sub/reqeust.py"))
    assert "- `src/request.py`" in typo_sec

    win_sec = next(s for s in sections if "userservice.kt" in s.splitlines()[0].casefold())
    assert "- `src/app/UserService.kt`" in win_sec

    sig_sec = next(s for s in sections if s.startswith("SIG: src/demo.py"))
    assert "- `src/demo.kt`" in sig_sec

    deleted_sec = next(s for s in sections if s.startswith("READ: src/deleted_item.py"))
    assert "File not found." in deleted_sec
    assert "- `src/deleted_item.py`" not in deleted_sec

    fallback_sec = next(s for s in sections if s.startswith("READ: zzz_totally_unrelated"))
    assert "File not found. Try `GLOB: *zzz_totally_unrelated_987654.xyz`." in fallback_sec

    if has_symlink:
        sym_sec = next(s for s in sections if s.startswith("READ: wrong/sub_link/config.py"))
        assert "File not found. Did you mean:" in sym_sec
        assert "src/sub_link/config.py" not in sym_sec
        assert sym_sec.count("\n- `") == 3


def test_parse_read_symbolic_and_windows_drive_paths() -> None:
    sha8 = "0123abcd"
    ops = parse_request_ops(
        textwrap.dedent(f"""\
        <<<<<<< REQUEST
        READ: src/mod.py::greet
        READ: src/mod.py::Outer.Inner.run [sha:{sha8.upper()}]
        READ: `src/mod.py::Box.fetch` [sha:{sha8}]
        READ: C:\\repo\\src\\mod.py::func
        READ: C:\\repo\\src\\mod.py
        READ: ::missing_path
        READ: src/mod.py::
        READ: src/mod.py:: [sha:{sha8}]
        READ: src/mod.py::A::B
        >>>>>>> END
        """)
    )
    assert len(ops) == 9
    assert (ops[0].kind, ops[0].arg, ops[0].symbol, ops[0].expected_sha) == (
        "READ",
        "src/mod.py",
        "greet",
        "",
    )
    assert ops[0].describe() == "READ: src/mod.py::greet"
    assert (ops[1].arg, ops[1].symbol, ops[1].expected_sha) == (
        "src/mod.py",
        "Outer.Inner.run",
        sha8,
    )
    assert ops[1].describe() == f"READ: src/mod.py::Outer.Inner.run [sha:{sha8}]"
    assert (ops[2].arg, ops[2].symbol, ops[2].expected_sha) == ("src/mod.py", "Box.fetch", sha8)
    assert (ops[3].kind, ops[3].arg, ops[3].symbol) == ("READ", "C:\\repo\\src\\mod.py", "func")
    assert (ops[4].kind, ops[4].arg, ops[4].symbol) == ("READ", "C:\\repo\\src\\mod.py", "")
    assert [op.kind for op in ops[5:]] == ["ERROR", "ERROR", "ERROR", "ERROR"]
    assert "empty path for READ" in ops[5].error
    assert "empty symbol for READ" in ops[6].error
    assert "empty symbol for READ" in ops[7].error
    assert "invalid symbol" in ops[8].error


def test_resolve_python_symbol_range_full_coverage() -> None:
    src = textwrap.dedent("""\
    API_VERSION: int = 1
    plain_a = plain_b = (
        1,
        2,
    )
    x, y = 10, 20

    @dec1
    @dec2
    async def fetch_data(url: str) -> str:
        return url

    @dataclass
    class Outer:
        @property
        def label(self) -> str:
            return "outer"

        class Inner:
            count: int = 0

            def run(self) -> None:
                pass

    def dup_fn() -> int:
        return 1

    def dup_fn() -> int:
        return 2

    class DupCls:
        def go(self) -> None:
            pass

    class DupCls:
        def go(self) -> None:
            pass
    """)
    assert resolve_python_symbol_range(src, "API_VERSION") == ((1, 1), None)
    assert resolve_python_symbol_range(src, "plain_a") == ((2, 5), None)
    assert resolve_python_symbol_range(src, "plain_b") == ((2, 5), None)
    assert resolve_python_symbol_range(src, "x") == ((6, 6), None)
    assert resolve_python_symbol_range(src, "y") == ((6, 6), None)
    assert resolve_python_symbol_range(src, "fetch_data") == ((8, 11), None)
    assert resolve_python_symbol_range(src.replace("\n", "\r\n"), "fetch_data") == ((8, 11), None)
    assert resolve_python_symbol_range(src, "Outer") == ((13, 23), None)
    assert resolve_python_symbol_range(src, "Outer.label") == ((15, 17), None)
    assert resolve_python_symbol_range(src, "Outer.Inner") == ((19, 23), None)
    assert resolve_python_symbol_range(src, "Outer.Inner.count") == ((20, 20), None)
    assert resolve_python_symbol_range(src, "Outer.Inner.run") == ((22, 23), None)

    span, err = resolve_python_symbol_range(src, "fetc_data")
    assert span is None and err is not None
    assert "not found" in err and "fetch_data" in err

    span, err = resolve_python_symbol_range(src, "Outer.Inner.ru")
    assert span is None and err is not None
    assert "Outer.Inner.run" in err

    span, err = resolve_python_symbol_range(src, "zzz_unknown_symbol")
    assert span is None and err == "Symbol 'zzz_unknown_symbol' not found."

    span, err = resolve_python_symbol_range(src, "fetch_data.sub")
    assert span is None and err is not None
    assert "is not a class" in err

    span, err = resolve_python_symbol_range(src, "dup_fn")
    assert span is None and err is not None
    assert "Ambiguous symbol 'dup_fn'" in err and "L25-L26" in err and "L28-L29" in err

    span, err = resolve_python_symbol_range(src, "DupCls.go")
    assert span is None and err is not None
    assert "Ambiguous symbol 'DupCls'" in err and "L31-L33" in err and "L35-L37" in err

    span, err = resolve_python_symbol_range("def broken(:\n", "broken")
    assert span is None and err is not None
    assert "SyntaxError" in err

    assert resolve_python_symbol_range(src, "")[0] is None
    assert resolve_python_symbol_range(src, "Outer.")[0] is None
    assert resolve_python_symbol_range(src, ".Outer")[0] is None
    assert resolve_python_symbol_range(src, "Outer..Inner")[0] is None


def test_exec_read_symbolic_end_to_end_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "src").mkdir()
    mod_src = textwrap.dedent("""\
    CONST_VAL: int = 7

    @dec
    def greet(name: str) -> str:
        return f"hi {name}"

    class Service:
        @staticmethod
        def build(x: int) -> int:
            return x + 1

        class Nested:
            def run(self) -> str:
                return "ok"

    def dup() -> None:
        pass

    def dup() -> None:
        pass
    """)
    (repo / "src" / "mod.py").write_text(mod_src, encoding="utf-8")
    (repo / "src" / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (repo / "src" / "notes.txt").write_text("plain text\n", encoding="utf-8")
    _commit_all(repo)

    outside = tmp_path / "outside.py"
    outside.write_text("def ext() -> int:\n    return 1\n", encoding="utf-8")
    link = repo / "src" / "link.py"
    has_symlink = True
    try:
        link.symlink_to(outside)
    except OSError:
        has_symlink = False

    mod_sha = norm_sha8(mod_src)
    notes_sha = norm_sha8("plain text\n")

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req_lines = [
        "<<<<<<< REQUEST",
        "READ: src/mod.py::greet",
        "READ: src/mod.py::Service.build",
        "READ: src/mod.py::Service.Nested.run",
        f"READ: src/mod.py::Service.build [sha:{mod_sha}]",
        f"READ: src/notes.txt::anything [sha:{notes_sha}]",
        f"READ: src/mod.py::missing_sym [sha:{mod_sha}]",
        "READ: src/mod.py::gree",
        "READ: src/mod.py::dup",
        "READ: src/notes.txt::anything",
        "READ: src/bad.py::broken",
        "READ: ../outside.py::ext",
        "READ: C:\\repo\\src\\mod.py::greet",
    ]
    if has_symlink:
        req_lines.append("READ: src/link.py::ext")
    req_lines.append(">>>>>>> END")

    rc, resp = execute_request_text("\n".join(req_lines) + "\n", repo, max_tokens=20000)
    assert rc == 0

    sections = resp.split("## ")
    greet_sec = next(s for s in sections if "(lines 3-5 of 20)" in s)
    assert "3| @dec" in greet_sec
    assert "4| def greet(name: str) -> str:" in greet_sec
    assert "5|     return f\"hi {name}\"" in greet_sec

    build_sec = next(s for s in sections if "(lines 8-10 of 20)" in s)
    assert "8|     @staticmethod" in build_sec
    assert "9|     def build(x: int) -> int:" in build_sec
    assert "10|         return x + 1" in build_sec

    nested_sec = next(s for s in sections if "(lines 13-14 of 20)" in s)
    assert "13|         def run(self) -> str:" in nested_sec
    assert "14|             return \"ok\"" in nested_sec

    assert f"## File: src/mod.py::Service.build — UNCHANGED [sha:{mod_sha}]" in resp
    assert f"## File: src/notes.txt — UNCHANGED [sha:{notes_sha}]" not in resp
    assert resp.count("## READ: src/notes.txt::anything\nSymbolic READ is only supported") == 2

    missing_sha_sec = next(
        s for s in sections if s.startswith("READ: src/mod.py::missing_sym\n")
    )
    assert "Symbol 'missing_sym' not found." in missing_sha_sec

    miss_sec = next(s for s in sections if s.startswith("READ: src/mod.py::gree\n"))
    assert "Symbol 'gree' not found. Did you mean: greet?" in miss_sec

    dup_sec = next(s for s in sections if s.startswith("READ: src/mod.py::dup\n"))
    assert "Ambiguous symbol 'dup': multiple definitions at lines L16-L17, L19-L20." in dup_sec

    non_py_sec = next(s for s in sections if s.startswith("READ: src/notes.txt::anything\n"))
    assert "Symbolic READ is only supported for Python (.py) files." in non_py_sec

    syntax_sec = next(s for s in sections if s.startswith("READ: src/bad.py::broken\n"))
    assert "SyntaxError while parsing Python source" in syntax_sec

    out_sec = next(s for s in sections if s.startswith("READ: ../outside.py\n"))
    assert "Rejected: unsafe path or symlink outside repository." in out_sec

    win_sec = next(s for s in sections if s.startswith("READ: C:\\repo\\src\\mod.py\n"))
    assert "Rejected: unsafe path or symlink outside repository." in win_sec

    if has_symlink:
        sym_sec = next(s for s in sections if s.startswith("READ: src/link.py\n"))
        assert "Rejected: unsafe path or symlink outside repository." in sym_sec


def test_exec_grep_per_file_cap_summary_top30_and_literal_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    # 12 spaced matches in one file -> capped at MAX_GREP_PER_FILE (8) in grouped ±2 view
    capped_lines: list[str] = []
    for i in range(12):
        capped_lines.extend([f"pad_{i}a = 0", f"per_file_hit({i})", f"pad_{i}b = 0", "", ""])
    (repo / "capped.py").write_text("\n".join(capped_lines) + "\n", encoding="utf-8")

    # Literal regex-breaking pattern present in source
    (repo / "lit.py").write_text("before = 1\nexpr = 'a[b'\nafter = 2\n", encoding="utf-8")

    # 35 files (>40 total matches) -> top-30 summary sorted by count desc
    (repo / "many").mkdir()
    for i in range(35):
        hits = 5 if i == 34 else (4 if i == 0 else 1)
        body = "\n".join(f"sum_tok = {k}" for k in range(hits)) + "\n"
        (repo / "many" / f"m_{i:02d}.py").write_text(body, encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GREP: per_file_hit
    GREP: a[b
    GREP: sum_tok
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=20000)
    assert rc == 0
    assert MAX_GREP_PER_FILE == 8
    assert "(12 matches, context ±2)" in resp
    assert "capped.py (12 matches)" in resp
    assert "per_file_hit(7)" in resp
    assert "per_file_hit(8)" not in resp
    assert "... (+4 more matches in capped.py)" in resp
    assert "TRUNCATED" in resp

    assert "## GREP: a[b (literal fallback) (1 match, context ±2)" in resp
    assert "lit.py (1 match)" in resp
    assert "2: expr = 'a[b'" in resp

    assert "(42 matches in 35 files, summary)" in resp
    sum_sec = next(s for s in resp.split("## ") if s.startswith("GREP: sum_tok"))
    sum_lines = [ln for ln in sum_sec.splitlines() if ln.startswith("many/m_")]
    assert len(sum_lines) == 30
    assert sum_lines[0] == "many/m_34.py (5 matches)"
    assert sum_lines[1] == "many/m_00.py (4 matches)"
    assert "... (+5 more files)" in sum_sec
    assert "Narrow scope: `GREP: sum_tok | path/to/dir`." in sum_sec

    # Empty pattern error
    empty_res = _exec_grep(repo, RequestOp("GREP", ""), "")
    assert empty_res.status == "ERROR"
    assert "Empty pattern." in empty_res.text

    # Timeout and persistent invalid pattern (exit 2 on both -E and -F)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd, 10)),
    )
    timeout_res = _exec_grep(repo, RequestOp("GREP", "sum_tok"), "")
    assert timeout_res.status == "ERROR"
    assert "timed out" in timeout_res.text

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, returncode=2, stdout="", stderr="bad regex"
        ),
    )
    bad_res = _exec_grep(repo, RequestOp("GREP", "a[b"), "")
    assert bad_res.status == "ERROR"
    assert "(literal fallback)" in bad_res.text
    assert "Invalid pattern: bad regex" in bad_res.text


def test_exec_glob_line_counts_binary_unreadable_and_collapse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "empty.txt").write_bytes(b"")
    (repo / "crlf.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (repo / "cr.txt").write_bytes(b"x\ry\rz")
    (repo / "bad_utf8.txt").write_bytes(b"ok\xffline\n")
    (repo / "blob.bin").write_bytes(b"\x89PNG\r\n\x00\x01")
    (repo / "unreadable.txt").write_text("hidden\n", encoding="utf-8")

    assert GLOB_COLLAPSE_THRESHOLD == 70
    assert MAX_GLOB_RESULTS == 80

    # Directory right at threshold (70 files -> stays expanded)
    at_limit = repo / "at_limit"
    at_limit.mkdir()
    for i in range(GLOB_COLLAPSE_THRESHOLD):
        (at_limit / f"f_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")

    # Directory above threshold (71 files -> collapses)
    over_limit = repo / "over_limit"
    over_limit.mkdir()
    for i in range(GLOB_COLLAPSE_THRESHOLD + 1):
        (over_limit / f"f_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")

    # 9 directories x 10 files = 90 hits (> MAX_GLOB_RESULTS, each dir <= threshold)
    for d in range(9):
        sub = repo / f"grp_{d}"
        sub.mkdir()
        for i in range(10):
            (sub / f"m_{i}.py").write_text("v = 1\n", encoding="utf-8")

    # 85 single-file directories (> MAX_GLOB_RESULTS, collapsing saves 0 lines)
    for i in range(85):
        sub = repo / "singles" / f"d_{i:02d}"
        sub.mkdir(parents=True)
        (sub / "only.py").write_text("v = 1\n", encoding="utf-8")
    _commit_all(repo)

    orig_open = Path.open

    def _flaky_open(self: Path, *args: object, **kwargs: object) -> object:
        if self.name == "unreadable.txt":
            raise OSError("permission denied")
        return orig_open(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", _flaky_open)
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)

    assert _count_file_lines(repo / "empty.txt") == "(0 lines)"
    assert _count_file_lines(repo / "crlf.py") == "(2 lines)"
    assert _count_file_lines(repo / "cr.txt") == "(3 lines)"
    assert _count_file_lines(repo / "bad_utf8.txt") == "(1 lines)"
    assert _count_file_lines(repo / "blob.bin") == "(binary)"
    assert _count_file_lines(repo / "unreadable.txt") == "(unreadable)"

    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GLOB: *.txt
    GLOB: *.py
    GLOB: blob.bin
    GLOB: at_limit/*.py
    GLOB: over_limit/*.py
    GLOB: grp_*/*.py
    GLOB: singles/*/*.py
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=40000)
    assert rc == 0
    assert "empty.txt (0 lines)" in resp
    assert "cr.txt (3 lines)" in resp
    assert "bad_utf8.txt (1 lines)" in resp
    assert "unreadable.txt (unreadable)" in resp
    assert "crlf.py (2 lines)" in resp
    assert "blob.bin (binary)" in resp

    sections = resp.split("## ")
    at_limit_sec = next(s for s in sections if s.startswith("GLOB: at_limit/*.py"))
    over_limit_sec = next(s for s in sections if s.startswith("GLOB: over_limit/*.py"))
    grp_sec = next(s for s in sections if s.startswith("GLOB: grp_*/*.py"))
    singles_sec = next(s for s in sections if s.startswith("GLOB: singles/*/*.py"))

    assert "at_limit/f_00.py (1 lines)" in at_limit_sec
    assert f"at_limit/ ({GLOB_COLLAPSE_THRESHOLD} files)" not in at_limit_sec
    assert f"over_limit/ ({GLOB_COLLAPSE_THRESHOLD + 1} files)" in over_limit_sec
    assert (
        f"Collapsed 1 directory ({GLOB_COLLAPSE_THRESHOLD + 1} files). "
        "Narrow: `GLOB: over_limit/f_[0-3]*`, `GLOB: over_limit/f_[4-7]*`."
        in over_limit_sec
    )
    assert "GLOB: over_limit/**" not in over_limit_sec

    assert "grp_0/ (10 files)" in grp_sec
    assert "grp_1/ (10 files)" in grp_sec
    assert "grp_2/m_0.py (1 lines)" in grp_sec
    assert (
        "Collapsed 2 directories (20 files). "
        "Narrow: `GLOB: grp_0/m_[0-4]*`, `GLOB: grp_0/m_[5-9]*`, "
        "`GLOB: grp_1/m_[0-4]*`, `GLOB: grp_1/m_[5-9]*`."
        in grp_sec
    )
    assert "GLOB: grp_0/**" not in grp_sec

    assert "singles/d_00/only.py (1 lines)" in singles_sec
    assert "singles/d_79/only.py (1 lines)" in singles_sec
    assert "singles/d_80/only.py" not in singles_sec
    assert (
        "Showing 80 of 85 (5 entries hidden). Narrow the pattern: `GLOB: subdir/pattern`."
        in singles_sec
    )
    assert "### Manifest [TRUNCATED]" in resp


def test_exec_glob_root_collapse_hint_chunk_crlf_and_read_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    for i in range(GLOB_COLLAPSE_THRESHOLD + 1):
        (repo / f"root_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")
    for i in range(MAX_GLOB_RESULTS + 5):
        sub = repo / "cap" / f"d_{i:02d}"
        sub.mkdir(parents=True)
        (sub / "only.py").write_text("v = 1\n", encoding="utf-8")
    split_crlf = repo / "split_crlf.txt"
    split_crlf.write_bytes(b"a\r\nb\r\r\nc\r")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request._LINE_COUNT_CHUNK_SIZE", 1)
    assert _count_file_lines(split_crlf) == "(4 lines)"

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc_root, resp_root = execute_request_text(
        "<<<<<<< REQUEST\nGLOB: root_*.py\n>>>>>>> END\n",
        repo,
        max_tokens=20000,
    )
    assert rc_root == 0
    assert f"./ ({GLOB_COLLAPSE_THRESHOLD + 1} files)" in resp_root
    assert "Narrow: `GLOB: root_[0-3]*`, `GLOB: root_[4-7]*`." in resp_root
    assert "GLOB: ./**" not in resp_root
    assert "GLOB: *.ext" not in resp_root

    counted: list[str] = []
    orig_count = _count_file_lines

    def _spy_count(target: Path) -> str:
        counted.append(target.name)
        return orig_count(target)

    monkeypatch.setattr("ai_kit.core.request._count_file_lines", _spy_count)
    rc_cap, resp_cap = execute_request_text(
        "<<<<<<< REQUEST\nGLOB: cap/*/*.py\n>>>>>>> END\n",
        repo,
        max_tokens=20000,
    )
    assert rc_cap == 0
    assert len(counted) == MAX_GLOB_RESULTS
    assert f"Showing {MAX_GLOB_RESULTS} of {MAX_GLOB_RESULTS + 5} (5 entries hidden)." in resp_cap


def test_exec_unchanged_batch_selectors_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "src").mkdir()
    mod_src = textwrap.dedent("""\
    def greet(name: str) -> str:
        return f"hi {name}"

    def farewell(name: str) -> str:
        return f"bye {name}"
    """)
    (repo / "src" / "mod.py").write_text(mod_src, encoding="utf-8")
    _commit_all(repo)

    sha8 = norm_sha8(mod_src)
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)

    req_distinct = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: src/mod.py
    READ: src/mod.py:1-2
    READ: src/mod.py::greet
    READ: src/mod.py::farewell
    SIG: src/mod.py
    >>>>>>> END
    """)
    rc_dist, resp_dist = execute_request_text(req_distinct, repo, max_tokens=20000)
    assert rc_dist == 0
    assert "UNCHANGED" not in resp_dist
    assert f"## File: src/mod.py [sha:{sha8}] (5 lines)" in resp_dist
    assert (
        f"## File: src/mod.py [sha:{sha8}] "
        "(lines 1-5 of 5, auto-extended to EOF from line 2)" in resp_dist
    )
    assert f"## File: src/mod.py [sha:{sha8}] (lines 4-5 of 5)" in resp_dist
    assert f"## SIG: src/mod.py [sha:{sha8}]" in resp_dist

    req_dup = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: src/mod.py
    READ: src/mod.py
    READ: src/mod.py:1-2
    READ: src/mod.py:1-2
    READ: src/mod.py::greet
    READ: src/mod.py::greet
    SIG: src/mod.py
    SIG: src/mod.py
    READ: src/mod.py:99-105
    READ: src/mod.py:99-105
    >>>>>>> END
    """)
    rc_dup, resp_dup = execute_request_text(req_dup, repo, max_tokens=20000)
    assert rc_dup == 0
    assert f"## File: src/mod.py — UNCHANGED [sha:{sha8}]" in resp_dup
    assert f"## File: src/mod.py:1-2 — UNCHANGED [sha:{sha8}]" in resp_dup
    assert f"## File: src/mod.py::greet — UNCHANGED [sha:{sha8}]" in resp_dup
    assert f"## SIG: src/mod.py — UNCHANGED [sha:{sha8}]" in resp_dup
    assert resp_dup.count("line 99 out of range") == 2
    assert "- `UNCHANGED` — `READ: src/mod.py`" in resp_dup
    assert "- `UNCHANGED` — `READ: src/mod.py:1-2`" in resp_dup
    assert "- `UNCHANGED` — `READ: src/mod.py::greet`" in resp_dup
    assert "- `UNCHANGED` — `SIG: src/mod.py`" in resp_dup


def test_exec_grep_thresholds_15_16_40_41_and_pluralization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    # 15 matches across 5 files -> Tier 1 (context ±2)
    for f_idx in range(5):
        lines: list[str] = []
        for m_idx in range(3):
            lines.extend([f"p_{f_idx}_{m_idx}_{k} = {k}" for k in range(4)])
            lines.append(f"t15_hit({f_idx}, {m_idx})")
        lines.extend(["tail_a = 1", "tail_b = 2"])
        (repo / f"t15_{f_idx}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 16 matches across 4 files -> Tier 2 (grouped 1-line, no context, no summary)
    for f_idx in range(4):
        (repo / f"t16_{f_idx}.py").write_text(
            "\n".join(f"pad_{m} = {m}\nt16_hit({f_idx}, {m})" for m in range(4)) + "\n",
            encoding="utf-8",
        )

    # 40 matches across 5 files (8 each) -> Tier 2 (all 40 shown, no summary)
    for f_idx in range(5):
        (repo / f"t40_{f_idx}.py").write_text(
            "\n".join(f"t40_hit({f_idx}, {m})" for m in range(8)) + "\n",
            encoding="utf-8",
        )

    # 41 matches in 1 file -> Tier 3 (summary with "1 file")
    (repo / "t41_single.py").write_text(
        "\n".join(f"t41_one_hit({m})" for m in range(41)) + "\n",
        encoding="utf-8",
    )

    # 41 matches across 31 files -> Tier 3 (summary with "+1 more file" and "1 match")
    (repo / "s31_00.py").write_text(
        "\n".join(f"t41_many_hit({m})" for m in range(11)) + "\n",
        encoding="utf-8",
    )
    for f_idx in range(1, 31):
        (repo / f"s31_{f_idx:02d}.py").write_text(
            f"t41_many_hit({f_idx + 100})\n",
            encoding="utf-8",
        )

    # 9 spaced matches in 1 file -> capped at 8 with "+1 more match"
    omit_lines: list[str] = []
    for m_idx in range(9):
        omit_lines.extend([f"o_{m_idx}_a = 1", f"omit1_hit({m_idx})", f"o_{m_idx}_b = 2", "", ""])
    (repo / "omit1.py").write_text("\n".join(omit_lines) + "\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GREP: t15_hit
    GREP: t16_hit
    GREP: t40_hit
    GREP: t41_one_hit
    GREP: t41_many_hit
    GREP: omit1_hit
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=60000)
    assert rc == 0

    sections = resp.split("## ")
    sec_15 = next(s for s in sections if s.startswith("GREP: t15_hit"))
    sec_16 = next(s for s in sections if s.startswith("GREP: t16_hit"))
    sec_40 = next(s for s in sections if s.startswith("GREP: t40_hit"))
    sec_41_one = next(s for s in sections if s.startswith("GREP: t41_one_hit"))
    sec_41_many = next(s for s in sections if s.startswith("GREP: t41_many_hit"))
    sec_omit = next(s for s in sections if s.startswith("GREP: omit1_hit"))

    assert "GREP: t15_hit (15 matches, context ±2)" in sec_15
    assert "t15_0.py (3 matches)" in sec_15

    assert "GREP: t16_hit (16 matches)" in sec_16
    assert "context ±" not in sec_16
    assert "summary" not in sec_16
    assert "pad_0" not in sec_16
    assert "t16_0.py (4 matches)" in sec_16

    assert "GREP: t40_hit (40 matches)" in sec_40
    assert "summary" not in sec_40
    assert "t40_4.py (8 matches)" in sec_40
    assert "Showing " not in sec_40

    assert "GREP: t41_one_hit (41 matches in 1 file, summary)" in sec_41_one
    assert "t41_single.py (41 matches)" in sec_41_one

    assert "GREP: t41_many_hit (41 matches in 31 files, summary)" in sec_41_many
    assert "s31_00.py (11 matches)" in sec_41_many
    assert "s31_01.py (1 match)" in sec_41_many
    assert "... (+1 more file)" in sec_41_many

    assert "GREP: omit1_hit (9 matches, context ±2)" in sec_omit
    assert "... (+1 more match in omit1.py)" in sec_omit


def test_exec_sig_truncated_and_literal_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "big_sig.py").write_text(
        "\n".join(f"def fn_{i}() -> int:\n    return {i}" for i in range(130)) + "\n",
        encoding="utf-8",
    )
    (repo / "mid_sig.py").write_text(
        "\n".join(f"def fn_{i}() -> int:\n    return {i}" for i in range(70)) + "\n",
        encoding="utf-8",
    )
    (repo / "plain.txt").write_text("just plain text\n", encoding="utf-8")
    (repo / "marker_mid.py").write_text("def a() -> int:\n    return 1\n", encoding="utf-8")
    _commit_all(repo)

    assert MAX_SIG_LINES == 120
    assert MAX_AUTO_SIG_LINES == 40
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)

    rc_trunc, resp_trunc = execute_request_text(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        SIG: big_sig.py
        SIG: big_sig.py
        >>>>>>> END
        """),
        repo,
        max_tokens=20000,
    )
    assert rc_trunc == 0
    big_sha = norm_sha8((repo / "big_sig.py").read_text(encoding="utf-8"))
    assert f"## SIG: big_sig.py [sha:{big_sha}] [TRUNCATED]" in resp_trunc
    assert f"limited to {MAX_SIG_LINES} lines" in resp_trunc
    assert "READ: big_sig.py:start-end" in resp_trunc
    assert "### Manifest [TRUNCATED]" in resp_trunc
    assert "- `TRUNCATED (truncated)` — `SIG: big_sig.py`" in resp_trunc
    assert f"## SIG: big_sig.py — UNCHANGED [sha:{big_sha}]" in resp_trunc

    rc_ok, resp_ok = execute_request_text(
        textwrap.dedent("""\
        <<<<<<< REQUEST
        SIG: mid_sig.py
        SIG: plain.txt
        >>>>>>> END
        """),
        repo,
        max_tokens=20000,
    )
    assert rc_ok == 0
    mid_sha = norm_sha8((repo / "mid_sig.py").read_text(encoding="utf-8"))
    assert f"## SIG: mid_sig.py [sha:{mid_sha}]\n" in resp_ok
    assert "[TRUNCATED]" not in resp_ok
    assert "> For full implementation: `READ: mid_sig.py`" in resp_ok
    assert "### Manifest [COMPLETE]" in resp_ok
    assert "- `OK` — `SIG: mid_sig.py`" in resp_ok
    assert "- `OK` — `SIG: plain.txt`" in resp_ok

    monkeypatch.setattr(
        "ai_kit.core.request.extract_signatures",
        lambda _path, max_lines=None: (
            "def first() -> int: ...\n# ... [truncated]\ndef last() -> int: ..."
        ),
    )
    rc_mid, resp_mid = execute_request_text(
        "<<<<<<< REQUEST\nSIG: marker_mid.py\n>>>>>>> END\n",
        repo,
        max_tokens=20000,
    )
    assert rc_mid == 0
    assert "[TRUNCATED]" not in resp_mid
    assert "### Manifest [COMPLETE]" in resp_mid
    assert "- `OK` — `SIG: marker_mid.py`" in resp_mid


def test_exec_read_eof_auto_extend_and_budget_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert READ_EOF_EXTEND_LINES == 25

    lines_35 = [f"v_{i} = {i}" for i in range(1, 36)]
    ext_1, st_1 = _format_read_range(
        "a.py", "0123abcd", lines_35, "python", start_line=1, end_line=34
    )
    assert st_1 == "OK"
    assert "(lines 1-35 of 35, auto-extended to EOF from line 34)" in ext_1

    ext_25, st_25 = _format_read_range(
        "a.py", "0123abcd", lines_35, "python", start_line=1, end_line=10
    )
    assert st_25 == "OK"
    assert "(lines 1-35 of 35, auto-extended to EOF from line 10)" in ext_25

    no_ext_eof, st_eof = _format_read_range(
        "a.py", "0123abcd", lines_35, "python", start_line=1, end_line=35
    )
    assert st_eof == "OK"
    assert "(lines 1-35 of 35)" in no_ext_eof
    assert "auto-extended" not in no_ext_eof

    no_ext_flag, st_flag = _format_read_range(
        "a.py",
        "0123abcd",
        lines_35,
        "python",
        start_line=1,
        end_line=10,
        allow_eof_extend=False,
    )
    assert st_flag == "OK"
    assert "(lines 1-10 of 35)" in no_ext_flag
    assert "auto-extended" not in no_ext_flag

    lines_36 = [*lines_35, "v_36 = 36"]
    no_ext_26, st_26 = _format_read_range(
        "a.py", "0123abcd", lines_36, "python", start_line=1, end_line=10
    )
    assert st_26 == "OK"
    assert "(lines 1-10 of 36)" in no_ext_26
    assert "auto-extended" not in no_ext_26

    heavy_lines = [f"b_{i} = {i}" for i in range(1, 11)] + [
        f"tail_{i} = '{'x' * 80}'" for i in range(11, 26)
    ]
    tight_txt, st_tight = _format_read_range(
        "budget.py",
        "0123abcd",
        heavy_lines,
        "python",
        start_line=1,
        end_line=10,
        max_chars=300,
    )
    assert st_tight == "OK"
    assert "(lines 1-10 of 25)" in tight_txt
    assert "auto-extended" not in tight_txt
    assert "[TRUNCATED]" not in tight_txt

    repo = _init_git_repo(tmp_path)
    (repo / "ext.py").write_text("\n".join(lines_35) + "\n", encoding="utf-8")
    (repo / "over.py").write_text("\n".join(lines_36) + "\n", encoding="utf-8")
    (repo / "single.py").write_text(
        "\n".join(f"s_{i} = {i}" for i in range(1, 51)) + "\n", encoding="utf-8"
    )
    (repo / "budget.py").write_text("\n".join(heavy_lines) + "\n", encoding="utf-8")
    sym_tail = "\n".join(f"y_{i} = {i}" for i in range(18))
    sym_src = f"def head_fn() -> int:\n    return 1\n{sym_tail}\n"
    (repo / "sym.py").write_text(sym_src, encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    READ: ext.py:1-10
    READ: over.py:1-10
    READ: single.py:10
    READ: sym.py::head_fn
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=20000)
    assert rc == 0
    assert "(lines 1-35 of 35, auto-extended to EOF from line 10)" in resp
    assert "(lines 1-10 of 36)" in resp
    assert "(lines 1-50 of 50, auto-extended to EOF from line 35)" in resp
    assert "(lines 1-2 of 20)" in resp
    assert "### Manifest [COMPLETE]" in resp

    rc_budget, resp_budget = execute_request_text(
        "<<<<<<< REQUEST\nREAD: budget.py:1-10\n>>>>>>> END\n",
        repo,
        max_tokens=300,
    )
    assert rc_budget == 0
    assert "(lines 1-10 of 25)" in resp_budget
    assert "auto-extended" not in resp_budget
    assert "[TRUNCATED]" not in resp_budget
    assert "### Manifest [COMPLETE]" in resp_budget
    assert "- `OK` — `READ: budget.py:1-10`" in resp_budget


def test_exec_grep_grammar_and_tests_scope_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert TESTS_MAX_GREP_PER_FILE == 20
    assert TESTS_GREP_CONTEXT_MAX_MATCHES == 35
    assert TESTS_GREP_CONTEXT_MAX_LINES == 200
    assert _is_tests_scope("tests")
    assert _is_tests_scope("tests/sub")
    assert _is_tests_scope("tests/test_a.py")
    assert not _is_tests_scope("tests_extra")
    assert not _is_tests_scope("src/tests")
    assert not _is_tests_scope("src")
    assert not _is_tests_scope("")
    assert not _is_tests_scope(None)

    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "tests_extra").mkdir()

    (repo / "src" / "imp.py").write_text(
        "import unique_imp_only_tok\nimport other_a\nimport other_b\n",
        encoding="utf-8",
    )

    single_lines: list[str] = []
    for i in range(20):
        single_lines.append(f"single_hit_{i} = {i}")
        single_lines.append("")
    single_body = "\n".join(single_lines) + "\n"
    (repo / "tests" / "test_single.py").write_text(single_body, encoding="utf-8")
    (repo / "src" / "single.py").write_text(single_body, encoding="utf-8")
    (repo / "tests_extra" / "single.py").write_text(single_body, encoding="utf-8")

    def _spaced_body(prefix: str, count: int) -> str:
        out: list[str] = []
        for i in range(count):
            out.extend([f"p_{i}_0 = 0", f"p_{i}_1 = 1", f"{prefix}({i})", f"p_{i}_2 = 2", ""])
            out.append(f"sep_{i} = {i}")
        return "\n".join(out) + "\n"

    (repo / "tests" / "test_ctx_a.py").write_text(_spaced_body("ctx24_hit", 12), encoding="utf-8")
    (repo / "tests" / "test_ctx_b.py").write_text(_spaced_body("ctx24_hit", 12), encoding="utf-8")
    (repo / "src" / "ctx_a.py").write_text(_spaced_body("ctx24_hit", 12), encoding="utf-8")
    (repo / "src" / "ctx_b.py").write_text(_spaced_body("ctx24_hit", 12), encoding="utf-8")

    (repo / "tests" / "test_35_a.py").write_text(
        "\n".join(f"hit35_tok({i})" for i in range(18)) + "\n", encoding="utf-8"
    )
    (repo / "tests" / "test_35_b.py").write_text(
        "\n".join(f"hit35_tok({i})" for i in range(17)) + "\n", encoding="utf-8"
    )

    (repo / "tests" / "test_41.py").write_text(
        "\n".join(f"hit41_tok({i})" for i in range(41)) + "\n", encoding="utf-8"
    )
    _commit_all(repo)

    ctx_one, used_one, count_one = _build_grep_context_lines(
        repo,
        {"src/imp.py": [1, 2]},
        {
            "src/imp.py": [
                "src/imp.py:1:import unique_imp_only_tok",
                "src/imp.py:2:import other_a",
            ]
        },
        "",
        import_lines_by_file={"src/imp.py": {1, 2}},
        max_import_only_lines=1,
    )
    assert not used_one
    assert count_one == 2
    assert "... (+1 import line hidden)" in ctx_one
    assert "import lines hidden" not in "\n".join(ctx_one)

    ctx_two, _used_two, count_two = _build_grep_context_lines(
        repo,
        {"src/imp.py": [1, 2, 3]},
        {
            "src/imp.py": [
                "src/imp.py:1:import unique_imp_only_tok",
                "src/imp.py:2:import other_a",
                "src/imp.py:3:import other_b",
            ]
        },
        "",
        import_lines_by_file={"src/imp.py": {1, 2, 3}},
        max_import_only_lines=1,
    )
    assert count_two == 3
    assert "... (+2 import lines hidden)" in ctx_two

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req_lines = [
        REQUEST_START_MARKER,
        "GREP: unique_imp_only_tok",
        "GREP: single_hit_ | tests",
        "GREP: single_hit_ | src",
        "GREP: single_hit_ | tests_extra",
        "GREP: ctx24_hit | tests",
        "GREP: ctx24_hit | src",
        "GREP: hit35_tok | tests",
        "GREP: hit41_tok | tests",
        REQUEST_END_MARKER,
    ]
    rc, resp = execute_request_text("\n".join(req_lines) + "\n", repo, max_tokens=60000)
    assert rc == 0

    sections = resp.split("## ")
    sec_imp = next(s for s in sections if s.startswith("GREP: unique_imp_only_tok"))
    sec_t_single = next(s for s in sections if s.startswith("GREP: single_hit_ | tests "))
    sec_s_single = next(s for s in sections if s.startswith("GREP: single_hit_ | src "))
    sec_te_single = next(s for s in sections if s.startswith("GREP: single_hit_ | tests_extra "))
    sec_t_24 = next(s for s in sections if s.startswith("GREP: ctx24_hit | tests "))
    sec_s_24 = next(s for s in sections if s.startswith("GREP: ctx24_hit | src "))
    sec_t_35 = next(s for s in sections if s.startswith("GREP: hit35_tok | tests "))
    sec_t_41 = next(s for s in sections if s.startswith("GREP: hit41_tok | tests "))

    assert sec_imp.startswith("GREP: unique_imp_only_tok (1 match)\n")

    assert "GREP: single_hit_ | tests (20 matches, context ±2)" in sec_t_single
    assert "single_hit_19 = 19" in sec_t_single
    assert "... (+" not in sec_t_single

    assert "GREP: single_hit_ | src (20 matches)\n" in sec_s_single
    assert "... (+12 more matches in src/single.py)" in sec_s_single

    assert "GREP: single_hit_ | tests_extra (20 matches)\n" in sec_te_single
    assert "... (+12 more matches in tests_extra/single.py)" in sec_te_single

    assert "GREP: ctx24_hit | tests (24 matches, context ±2)" in sec_t_24
    assert "ctx24_hit(11)" in sec_t_24
    assert "... (+" not in sec_t_24

    assert "GREP: ctx24_hit | src (24 matches)\n" in sec_s_24
    assert "... (+4 more matches in src/ctx_a.py)" in sec_s_24
    assert "... (+4 more matches in src/ctx_b.py)" in sec_s_24

    assert "GREP: hit35_tok | tests (35 matches, context ±2)" in sec_t_35
    assert "hit35_tok(17)" in sec_t_35
    assert "... (+" not in sec_t_35

    assert "GREP: hit41_tok | tests (41 matches in 1 file, summary)" in sec_t_41


def test_exec_glob_char_classes_and_dynamic_narrow_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)

    # Uniform extension directory (78 files, a-z x 3) -> prefix + median half-ranges
    uniform = repo / "uniform"
    uniform.mkdir()
    for ch in "abcdefghijklmnopqrstuvwxyz":
        for n in range(3):
            (uniform / f"test_{ch}{n}.py").write_text("x = 1\n", encoding="utf-8")

    # Mixed extension directory (50 .py + 25 .md = 75 files) -> extension hints
    mixed = repo / "mixed"
    mixed.mkdir()
    for i in range(50):
        (mixed / f"mod_{i:02d}.py").write_text("x = 1\n", encoding="utf-8")
    for i in range(25):
        (mixed / f"doc_{i:02d}.md").write_text("# doc\n", encoding="utf-8")

    # Literal directory containing '[' must not get '/**' appended by normalization
    bracket_dir = repo / "bucket[a-l]"
    bracket_dir.mkdir()
    (bracket_dir / "item.py").write_text("x = 1\n", encoding="utf-8")
    _commit_all(repo)

    assert _normalize_glob_pattern(repo, "bucket[a-l]") == "bucket[a-l]"

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GLOB: uniform/**
    GLOB: uniform/test_[a-l]*
    GLOB: uniform/test_[!a-l]*
    GLOB: mixed/**
    GLOB: mixed/*.py
    GLOB: mixed/*.md
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=40000)
    assert rc == 0

    sections = resp.split("## ")
    sec_uniform = next(s for s in sections if s.startswith("GLOB: uniform/**"))
    sec_al = next(s for s in sections if s.startswith("GLOB: uniform/test_[a-l]*"))
    sec_not_al = next(s for s in sections if s.startswith("GLOB: uniform/test_[!a-l]*"))
    sec_mixed = next(s for s in sections if s.startswith("GLOB: mixed/**"))
    sec_mixed_py = next(s for s in sections if s.startswith("GLOB: mixed/*.py"))
    sec_mixed_md = next(s for s in sections if s.startswith("GLOB: mixed/*.md"))

    assert (
        "Collapsed 1 directory (78 files). "
        "Narrow: `GLOB: uniform/test_[a-m]*`, `GLOB: uniform/test_[n-z]*`."
        in sec_uniform
    )
    assert "GLOB: uniform/**" not in sec_uniform.split("\n", 1)[1]

    assert "(36 found)" in sec_al
    assert "uniform/test_a0.py (1 lines)" in sec_al
    assert "uniform/test_l2.py (1 lines)" in sec_al
    assert "uniform/test_m0.py" not in sec_al

    assert "(42 found)" in sec_not_al
    assert "uniform/test_m0.py (1 lines)" in sec_not_al
    assert "uniform/test_z2.py (1 lines)" in sec_not_al
    assert "uniform/test_l2.py" not in sec_not_al

    assert (
        "Collapsed 1 directory (75 files). Narrow: `GLOB: mixed/*.py`, `GLOB: mixed/*.md`."
        in sec_mixed
    )
    assert "GLOB: mixed/**" not in sec_mixed.split("\n", 1)[1]
    assert "(50 found)" in sec_mixed_py
    assert "(25 found)" in sec_mixed_md
