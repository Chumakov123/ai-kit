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
    REQUEST_RESPONSE_MARKER,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
)
from ai_kit.core.git_repo import norm_sha8, safe_resolve_repo_path
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.request import (
    EOF_MARKER,
    MAX_GREP_LINE_LEN,
    MAX_READ_CHARS,
    RequestOp,
    _build_grep_context_lines,
    _clip_first_block_to_budget,
    execute_request_text,
    parse_request_ops,
)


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
    assert cleaned_multi.startswith("> Код сжат (⋮----")
    assert "# Directory Structure" in cleaned_multi
    assert "File Summary" not in cleaned_multi

    cleaned_uncompressed_literal = _strip_repomix_preamble(multi_compressed, compressed=False)
    assert not cleaned_uncompressed_literal.startswith("> Код сжат")
    assert "File Summary" not in cleaned_uncompressed_literal

    plan_prompt = builtin_prompt("plan", "python")
    assert ">>>>>>> END\n\nЕсли не хватает контекста" in plan_prompt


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
    assert "untracked.py:1:" in resp
    assert "Rejected: unsafe path." in resp

    monkeypatch.setattr("ai_kit.core.secrets.shutil.which", lambda _name: None)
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
    assert "(3 matches, context ±6)" in resp
    assert "merged.py-1-line_1 = 1" in resp
    assert "merged.py:3:target_sym = 3" in resp
    assert "merged.py-4-line_4 = 4" in resp
    assert "merged.py-5-line_5 = 5" in resp
    assert "merged.py:6:target_sym = 6" in resp
    assert "merged.py-12-line_12 = 12" in resp
    assert "merged.py-13-" not in resp
    assert "merged.py-15-" not in resp
    assert "\n--\nmerged.py-16-line_16 = 16" in resp
    assert "merged.py:22:target_sym = 22" in resp
    assert "merged.py-25-line_25 = 25" in resp
    assert resp.count("merged.py-4-line_4 = 4") == 1
    ctx_long_line = next(ln for ln in resp.splitlines() if ln.startswith("merged.py-2-"))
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
    assert "(22 matches)" in resp
    assert "before_0" not in resp
    assert "after_0" not in resp
    assert "(11 matches)" in resp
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

    monkeypatch.setattr("ai_kit.core.secrets.shutil.which", lambda _name: None)
    req = "<<<<<<< REQUEST\nGREP: needle_token\n>>>>>>> END\n"
    rc_blocked, resp_blocked = execute_request_text(req, repo, allow_secrets=False)
    assert rc_blocked == 2
    assert resp_blocked == ""

    rc_allowed, resp_allowed = execute_request_text(req, repo, allow_secrets=True)
    assert rc_allowed == 0
    assert "(1 matches, context ±6)" in resp_allowed
    assert "app.py:3:needle_token = 42" in resp_allowed
    assert "app.py-2-SECRET_NEAR" in resp_allowed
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
    assert "пустой путь для READ" in errors[0]
    assert "пустой путь в диапазоне" in errors[1]
    assert "некорректный диапазон строк '0-5'" in errors[2]
    assert "пустой путь в ':5'" in errors[3]
    assert "некорректный номер строки '0'" in errors[4]
    assert "пустой путь для SIG" in errors[5]
    assert "пустая маска для GLOB" in errors[6]
    assert "пустой шаблон для GREP" in errors[7]
    assert "незакрытый блок REQUEST перед новым маркером" in errors[8]
    assert bad_ops[9].kind == "READ" and bad_ops[9].arg == "a.py"
    assert bad_ops[10].kind == "ERROR"
    assert "незакрытый блок REQUEST перед новым маркером" in errors[10]

    unclosed_ops = parse_request_ops("<<<<<<< REQUEST\nREAD: b.py\n")
    assert unclosed_ops[0].kind == "READ" and unclosed_ops[0].arg == "b.py"
    assert unclosed_ops[1].kind == "ERROR"
    assert "нет >>>>>>> END" in unclosed_ops[1].error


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
    assert "пустой путь для READ" in bad_sha[8].error
    assert "пустой путь для SIG" in bad_sha[9].error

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
    assert "нет >>>>>>> END" in unclosed_empty[0].error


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
    for i in range(65):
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
    assert "## GLOB: ." in resp and "src/notes.txt" in resp
    assert "## GLOB: ./src/*.txt" in resp
    assert "## GLOB: src (1 found)" in resp
    assert "## GLOB: ../escape/*\nRejected: path outside repository." in resp
    assert "## GLOB: nonexistent/*.py\nNo matches found." in resp
    assert "Showing 60 of 65." in resp

    monkeypatch.setattr("ai_kit.core.request.git_ls_files", lambda *_a, **_kw: [])
    rc_walk, resp_walk = execute_request_text(
        "<<<<<<< REQUEST\nGLOB: ./\n>>>>>>> END\n",
        repo,
        max_tokens=30000,
    )
    assert rc_walk == 0
    assert "big_plain.txt" in resp_walk
    assert "Showing 60 of 70." in resp_walk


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
    assert "## GREP: sym_dot | . (1 matches, context ±6)" in resp
    assert "## GREP: sym_dot | ../outside\nRejected: path outside repository." in resp
    assert "## GREP: sym_dot | :top\nRejected: path outside repository." in resp
    assert "## GREP: [unclosed\nInvalid pattern:" in resp
    assert "Showing 40 of 45 matches." in resp
    assert "..." in resp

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
    assert "## ERROR\nнеизвестная директива: UNKNOWN: bad" in resp_multi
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
