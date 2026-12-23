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
