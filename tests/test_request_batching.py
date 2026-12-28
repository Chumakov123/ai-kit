from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest

from ai_kit.core.contracts import (
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    REQUEST_RESPONSE_MARKER,
    is_outgoing_prompt,
    is_request_payload,
)
from ai_kit.core.git_repo import norm_sha8
from ai_kit.core.request import execute_request_text


def _init_git_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    return tmp_path


def _commit_all(repo: Path) -> None:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def test_protocol_request_instructions_require_batching_sig_first_and_sha_skip() -> None:
    lowered = PROTOCOL_REQUEST_INSTRUCTIONS.lower()
    assert "batch" in lowered
    assert "one `request` block" in lowered
    assert "`sig`" in lowered
    assert "`sig`/`grep` first" in lowered
    assert "[sha:]" in lowered
    assert "do not re-read files" in lowered
    assert "newly written files" in lowered

    prompt = f"{PROMPT_OUTPUT_MARKER}\n\n{PROTOCOL_REQUEST_INSTRUCTIONS}\n"
    assert is_outgoing_prompt(prompt)
    assert not is_request_payload(prompt)


def test_exec_read_no_continuation_hint_for_explicit_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "big.py").write_text(
        "\n".join(f"def fn_{i}() -> int:\n    return {i}" for i in range(180)) + "\n",
        encoding="utf-8",
    )
    _commit_all(repo)
    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)

    rc_range, resp_range = execute_request_text(
        "<<<<<<< REQUEST\nREAD: big.py:10-20\nREAD: big.py:50\n>>>>>>> END\n",
        repo,
    )
    assert rc_range == 0
    assert "Продолжение:" not in resp_range
    assert "READ: big.py:21-" not in resp_range
    assert "(lines 10-20 of 360)" in resp_range

    rc_full, resp_full = execute_request_text(
        "<<<<<<< REQUEST\nREAD: big.py\n>>>>>>> END\n",
        repo,
    )
    assert rc_full == 0
    assert "(360 lines)" in resp_full
    assert "fetch the next range:" not in resp_full
    assert "### Manifest [COMPLETE]" in resp_full

    rc_auto, resp_auto = execute_request_text(
        "<<<<<<< REQUEST\nREAD: big.py\n>>>>>>> END\n",
        repo,
        max_tokens=900,
    )
    assert rc_auto == 0
    assert "[TRUNCATED]" in resp_auto
    assert "fetch the next range: `READ: big.py:" in resp_auto
    assert "### Manifest [TRUNCATED]" in resp_auto
    assert resp_auto.endswith("<!-- EOF -->")


def test_exec_grep_budget_higher_ceiling_imports_and_adaptive_radius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_git_repo(repo_dir)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "helpers.py").write_text("def helper_fn(v: int) -> int:\n    return v\n")

    # 8 trivial import-only files that should NOT consume context quota or radius
    for i in range(8):
        (repo / "pkg" / f"imp_{i}.py").write_text(
            "# header\n"
            "from pkg.helpers import helper_fn\n"
            "x = 1\n"
            "y = 2\n"
            "z = 3\n",
            encoding="utf-8",
        )

    # 6 call-site files (> old limit of 3 files / 5 matches)
    for i in range(6):
        body = [f"pad_{j} = {j}" for j in range(1, 14)]
        body[6] = f"res_{i} = helper_fn({i})"
        (repo / "pkg" / f"use_{i}.py").write_text("\n".join(body) + "\n", encoding="utf-8")

    # Sensitive & symlinked files must still be excluded
    (repo / ".env").write_text("helper_fn=secret\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("helper_fn(999)\n", encoding="utf-8")
    try:
        (repo / "pkg" / "escape_link.py").symlink_to(outside)
    except OSError:
        pass
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text("<<<<<<< REQUEST\nGREP: helper_fn\n>>>>>>> END\n", repo)
    assert rc == 0
    assert "context ±" in resp
    assert "### Signatures" not in resp
    assert ".env" not in resp
    assert "outside.py" not in resp
    assert "escape_link.py" not in resp

    # Trivial import lines stay single-line without ±2 expansion
    assert "pkg/imp_0.py (1 match)\n2: from pkg.helpers import helper_fn" in resp
    imp_block = next(b for b in resp.split("\n--\n") if "pkg/imp_0.py (1 match)" in b)
    assert "1- # header" not in imp_block
    assert "3- x = 1" not in imp_block

    # Call-site windows include fixed ±2 context
    assert "pkg/use_0.py (1 match)" in resp
    assert "5- pad_5 = 5" in resp
    assert "7: res_0 = helper_fn(0)" in resp
    assert "9- pad_9 = 9" in resp


def test_exec_grep_steps_down_radius_when_budget_is_tight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    # 12 non-import matches across 4 files -> grouped with fixed ±2 context within line budget
    for f_idx in range(4):
        lines: list[str] = []
        for m_idx in range(3):
            lines.extend([f"ctx_{f_idx}_{m_idx}_{k} = {k}" for k in range(1, 15)])
            lines.append(f"call_dense({f_idx}, {m_idx})")
        lines.extend([f"tail_{f_idx}_{k} = {k}" for k in range(1, 10)])
        (repo / f"dense_{f_idx}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text("<<<<<<< REQUEST\nGREP: call_dense\n>>>>>>> END\n", repo)
    assert rc == 0
    assert "(12 matches, context ±2)" in resp
    assert "dense_0.py (3 matches)" in resp


def test_exec_test_reuses_verify_output_formatter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    src_dir = repo / "src"
    src_dir.mkdir()
    mod_lines = [f"val_{i} = {i}" for i in range(1, 45)]
    mod_lines[19] = "    raise RuntimeError('boom')"
    mod_text = "\n".join(mod_lines) + "\n"
    (src_dir / "mod.py").write_text(mod_text, encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_fail():\n    assert False\n")
    _commit_all(repo)

    stdlib_sample = str(Path(os.__file__).resolve().parent / "json" / "__init__.py")
    noisy_tb = "\n".join(
        [
            "=================================== FAILURES ===================================",
            "__________________________________ test_fail ___________________________________",
            '  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load',
            "    return _gcd_import(name)",
            f'  File "{stdlib_sample}", line 346, in loads',
            "    return _default_decoder.decode(s)",
            f"{repo / '.venv' / 'lib' / 'python3.11' / 'site-packages' / 'pluggy.py'}:120: in call",
            "    res = hook()",
            '  File "src/mod.py", line 20, in run',
            *[f"    step_{i}()" for i in range(25)],
            "E   RuntimeError: boom",
            "=========================== short test summary info ============================",
            "FAILED tests/test_mod.py::test_fail - RuntimeError: boom",
            "1 failed in 0.10s",
        ]
    )

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    monkeypatch.setattr("ai_kit.core.request.resolve_venv_bin", lambda _r, name: name)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=1, stdout=noisy_tb),
    )

    rc, resp = execute_request_text(
        "<<<<<<< REQUEST\nTEST: tests/test_mod.py\n>>>>>>> END\n",
        repo,
        allow_test=True,
    )
    assert rc == 0
    assert "## TEST: tests/test_mod.py — FAILED (exit 1)" in resp
    assert "<frozen importlib._bootstrap>" not in resp
    assert "site-packages" not in resp
    assert "E   RuntimeError: boom" in resp
    assert f"[sha:{norm_sha8(mod_text)}]" in resp
    assert ".ai/last-test.log" in resp
    assert (repo / ".ai" / "last-test.log").is_file()


def test_batched_request_combines_all_ops_in_single_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "src").mkdir()
    lib_text = "def calc(a: int) -> int:\n    return a * 2\n\ndef extra() -> int:\n    return 1\n"
    (repo / "src" / "lib.py").write_text(lib_text, encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_lib.py").write_text("def test_calc():\n    assert True\n")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    monkeypatch.setattr("ai_kit.core.request.resolve_venv_bin", lambda _r, name: name)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: (
            subprocess.CompletedProcess(
                cmd, returncode=0, stdout="src/lib.py:1:def calc(a: int) -> int:\n"
            )
            if cmd[:2] == ["git", "-C"]
            else subprocess.CompletedProcess(cmd, returncode=0, stdout="1 passed in 0.02s\n")
        ),
    )

    batched = textwrap.dedent("""\
    <<<<<<< REQUEST
    GLOB: src/**/*.py
    SIG: src/lib.py
    GREP: def calc | src/
    READ: src/lib.py:1-2
    TEST: tests/test_lib.py
    >>>>>>> END
    """)
    rc, resp = execute_request_text(batched, repo, allow_test=True)
    assert rc == 0
    assert resp.startswith(REQUEST_RESPONSE_MARKER)
    assert "## GLOB: src/**/*.py" in resp
    assert "## SIG: src/lib.py" in resp
    assert "## GREP: def calc | src/" in resp
    assert (
        f"## File: src/lib.py [sha:{norm_sha8(lib_text)}] "
        "(lines 1-5 of 5, auto-extended to EOF from line 2)" in resp
    )
    assert "## TEST: tests/test_lib.py — OK" in resp
    assert "Продолжение:" not in resp
    assert "### Manifest [COMPLETE]" in resp
    assert resp.endswith("<!-- EOF -->")


def test_exec_grep_import_only_quota_limits_and_reports_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "imp_00.py").write_text(
        "\n".join(f"from pkg.mod_{i} import quota_fn" for i in range(18)) + "\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "imp_01.py").write_text(
        "\n".join(f"from pkg.mid_{i} import quota_fn" for i in range(8)) + "\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "imp_02.py").write_text(
        "\n".join(f"from pkg.extra_{i} import quota_fn" for i in range(6)) + "\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "imp_03.py").write_text(
        "from pkg.tail import quota_fn\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "use_0.py").write_text("res = quota_fn()\n", encoding="utf-8")
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    rc, resp = execute_request_text("<<<<<<< REQUEST\nGREP: quota_fn\n>>>>>>> END\n", repo)
    assert rc == 0
    assert "context ±2" in resp
    assert "pkg/imp_00.py (18 matches)" in resp
    assert "... (+10 more matches in pkg/imp_00.py)" in resp
    assert "pkg/imp_02.py (6 matches)" in resp
    assert "4: from pkg.extra_3 import quota_fn" in resp
    assert "5: from pkg.extra_4 import quota_fn" not in resp
    assert "pkg/imp_03.py" not in resp
    assert "... (+3 import lines hidden)" in resp
    assert "pkg/use_0.py (1 match)\n1: res = quota_fn()" in resp


def test_exec_grep_three_tier_boundaries_and_singular_grammar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    for f_idx in range(3):
        lines: list[str] = []
        for m_idx in range(5):
            lines.extend([f"b15_{f_idx}_{m_idx}_{k} = {k}" for k in range(3)])
            lines.append(f"tier15_fn({f_idx}, {m_idx})")
        (repo / f"b15_{f_idx}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for f_idx in range(4):
        (repo / f"b16_{f_idx}.py").write_text(
            "\n".join(f"tier16_fn({f_idx}, {m})" for m in range(4)) + "\n",
            encoding="utf-8",
        )

    for f_idx in range(5):
        (repo / f"b40_{f_idx}.py").write_text(
            "\n".join(f"tier40_fn({f_idx}, {m})" for m in range(8)) + "\n",
            encoding="utf-8",
        )

    (repo / "b41_only.py").write_text(
        "\n".join(f"tier41_fn({m})" for m in range(41)) + "\n",
        encoding="utf-8",
    )
    _commit_all(repo)

    monkeypatch.setattr("ai_kit.core.request.check_secrets", lambda _t, allow_secrets=False: True)
    req = textwrap.dedent("""\
    <<<<<<< REQUEST
    GREP: tier15_fn
    GREP: tier16_fn
    GREP: tier40_fn
    GREP: tier41_fn
    >>>>>>> END
    """)
    rc, resp = execute_request_text(req, repo, max_tokens=60000)
    assert rc == 0
    assert "## GREP: tier15_fn (15 matches, context ±2)" in resp
    assert "## GREP: tier16_fn (16 matches)" in resp
    assert "## GREP: tier40_fn (40 matches)" in resp
    assert "## GREP: tier41_fn (41 matches in 1 file, summary)" in resp
