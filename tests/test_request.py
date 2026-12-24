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
    MAX_GREP_LINE_LEN,
    MAX_READ_CHARS,
    RequestOp,
    _build_grep_context_lines,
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
    assert "Совпадений не найдено." in resp
    assert "исключён политикой безопасности" in resp
    assert "небезопасный путь" in resp
    assert "выключен" in resp


def test_execute_request_large_file_window_and_secret_block(tmp_path: Path, monkeypatch) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "big.py").write_text(
        "\n".join(f"def fn_{i}() -> int:\n    return {i}" for i in range(180)) + "\n",
        encoding="utf-8",
    )
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text("<<<<<<< REQUEST\nREAD: big.py\n>>>>>>> END\n", repo)
    assert rc == 0
    assert "показаны строки 1-250 из 360" in resp
    assert "READ: big.py:251-360" in resp
    assert "Сигнатуры `big.py`" in resp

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
    assert "строка 99 вне диапазона, всего 2 строк" in resp
    assert "untracked.py:1:" in resp
    assert "Отклонено: небезопасный путь." in resp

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
    assert "\n````\n\n> Обрезано по бюджету ~300 токенов." in resp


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
    assert "(3 совпадений, контекст ±6)" in resp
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
    assert "контекст ±" not in resp
    assert "(22 совпадений)" in resp
    assert "before_0" not in resp
    assert "after_0" not in resp
    assert "(11 совпадений)" in resp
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
    assert "(1 совпадений, контекст ±6)" in resp_allowed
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
    assert "Файл не найден. Попробуйте `GLOB: *missing.py`." in resp
    assert "## File: empty.txt" in resp and "(пустой файл)" in resp
    assert "## File: one_huge.txt" in resp and "..." in resp
    assert "## File: big_plain.txt" in resp and "### Сигнатуры" not in resp
    assert "Отклонено: небезопасный путь или симлинк вне репозитория." in resp
    assert "Отклонено: файл исключён политикой безопасности/игнора." in resp
    assert "AST-сигнатуры не поддерживаются" in resp
    assert "## GLOB: ." in resp and "src/notes.txt" in resp
    assert "## GLOB: ./src/*.txt" in resp
    assert "## GLOB: src (1 найдено)" in resp
    assert "## GLOB: ../escape/*\nОтклонено: путь вне репозитория." in resp
    assert "## GLOB: nonexistent/*.py\nСовпадений не найдено." in resp
    assert "Показано 60 из 65." in resp

    monkeypatch.setattr("ai_kit.core.request.git_ls_files", lambda *_a, **_kw: [])
    rc_walk, resp_walk = execute_request_text(
        "<<<<<<< REQUEST\nGLOB: ./\n>>>>>>> END\n",
        repo,
        max_tokens=30000,
    )
    assert rc_walk == 0
    assert "big_plain.txt" in resp_walk
    assert "Показано 60 из 70." in resp_walk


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
    assert "## GREP: sym_dot | . (1 совпадений, контекст ±6)" in resp
    assert "## GREP: sym_dot | ../outside\nОтклонено: путь вне репозитория." in resp
    assert "## GREP: sym_dot | :top\nОтклонено: путь вне репозитория." in resp
    assert "## GREP: [unclosed\nОшибка шаблона:" in resp
    assert "Показано 40 из 45 совпадений." in resp
    assert "..." in resp

    if has_symlink:
        rc_sym, resp_sym = execute_request_text(
            "<<<<<<< REQUEST\nGREP: sym_dot | escape_dir\n>>>>>>> END\n",
            repo,
        )
        assert rc_sym == 0
        assert "Отклонено: небезопасный путь." in resp_sym

    rc_tight, resp_tight = execute_request_text(
        "<<<<<<< REQUEST\nGREP: tight_sym\n>>>>>>> END\n",
        repo,
        max_tokens=400,
    )
    assert rc_tight == 0
    assert "(15 совпадений)" in resp_tight
    assert "контекст ±" not in resp_tight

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
    assert "Ошибка запуска git grep: git missing" in resp_err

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
    assert "Совпадений не найдено." in resp_empty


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
    assert "`ruff` не найден в окружении." in resp_no_bin
    assert "`pytest` не найден в окружении." in resp_no_bin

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
    assert "(вывод пуст)" in resp_py
    assert "## TEST: . — OK" in resp_py
    assert "Отклонено: флаги запрещены." in resp_py
    assert "Тестовый путь не найден в репозитории." in resp_py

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
    assert "Ошибка запуска: не удалось выполнить команду." in resp_run_err
    assert "spawn fail" not in resp_run_err

    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "android")
    monkeypatch.setattr("ai_kit.core.request.find_gradle_runner", lambda *_a, **_kw: None)
    rc_no_gradle, resp_no_gradle = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_no_gradle == 0
    assert "Не найден ai-gradle / gradlew." in resp_no_gradle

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
    assert "Отклонено: недопустимый фильтр теста." in resp_and

    monkeypatch.setattr("ai_kit.core.request.detect_stack", lambda _r: "generic")
    rc_gen, resp_gen = execute_request_text(
        "<<<<<<< REQUEST\nTEST: all\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc_gen == 0
    assert "Автозапуск тестов для стека `generic` не настроен." in resp_gen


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

    monkeypatch.setattr(
        "ai_kit.core.request.parse_request_ops",
        lambda _t: [RequestOp("WEIRD", "x")],
    )
    rc_weird, resp_weird = execute_request_text("<<<<<<< REQUEST\nREAD: a.txt\n>>>>>>> END\n", repo)
    assert rc_weird == 0
    assert "## ERROR\nНеизвестная операция: WEIRD" in resp_weird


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
    assert "Ошибка запуска: не удалось выполнить команду." in resp
    assert exc_message not in resp
    assert marker not in resp
    assert "/secret/internal/path" not in resp
