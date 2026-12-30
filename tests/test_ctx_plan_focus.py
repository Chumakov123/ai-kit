from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

from ai_kit.commands import ctx
from ai_kit.commands.ctx import PLAN_WRITE_EXAMPLE, builtin_prompt
from ai_kit.core.cli_io import emit_output as real_emit_output
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
)
from ai_kit.core.ctx_builder import (
    build_project_meta,
    collect_paired_tests,
    infer_lazy_paths,
)
from ai_kit.core.task_plan import parse_task_plan


def _extract_write_content(example: str) -> str:
    start_marker = "<<<<<<< CONTENT\n"
    end_marker = "\n>>>>>>> END"
    assert example.startswith("WRITE: .ai/current-task.md\n" + start_marker)
    assert example.endswith(end_marker)
    start = example.index(start_marker) + len(start_marker)
    end = example.rindex(end_marker)
    return example[start:end]


def test_plan_write_example_is_valid_checklist_for_task_plan() -> None:
    assert not is_outgoing_prompt(PLAN_WRITE_EXAMPLE)
    assert is_patch_payload(PLAN_WRITE_EXAMPLE)
    assert not is_request_payload(PLAN_WRITE_EXAMPLE)
    assert len(PLAN_WRITE_EXAMPLE) <= 430

    content = _extract_write_content(PLAN_WRITE_EXAMPLE)
    assert "- [ ] Шаг 1:" in content
    assert "- Edit: `path/to/file`, `path/to/test`" in content
    assert "- Create: `path/to/new_file`" in content
    assert "- Read: `path/to/ref::Symbol`" in content
    assert "- Sig: `path/to/neighbor`" in content
    assert "- Проверка:" in content

    plan = parse_task_plan(content)
    assert plan.has_checklist is True
    assert plan.is_completed is False
    assert plan.total_steps == 1
    assert plan.completed_steps == 0
    assert plan.goal
    assert plan.constraints
    assert plan.active_step is not None
    assert plan.active_step.index == 1
    assert "Шаг 1:" in plan.active_step.title
    assert plan.active_step.body
    assert plan.active_step.has_explicit_context is True
    assert plan.active_step.edit_paths == ("path/to/file", "path/to/test")
    assert plan.active_step.create_paths == ("path/to/new_file",)
    assert len(plan.active_step.read_specs) == 1
    assert plan.active_step.sig_paths == ("path/to/neighbor",)


@pytest.mark.parametrize("stack", ["python", "android", "generic"])
@pytest.mark.parametrize("fast", [False, True])
def test_plan_prompt_requires_atomic_checklist_steps(stack: str, fast: bool) -> None:
    prompt = builtin_prompt("plan", stack, fast=fast)  # type: ignore[arg-type]
    assert PLAN_WRITE_EXAMPLE in prompt
    assert "checklist steps" in prompt
    assert "1–3 files per step total, including affected tests" in prompt
    assert "explicit file paths" in prompt
    assert "key symbols" in prompt
    assert "Respond to the user in Russian" in prompt
    assert "tests/" in prompt
    assert f"{PLAN_WRITE_EXAMPLE}\n\n{PROTOCOL_REQUEST_INSTRUCTIONS}" in prompt
    assert ("`" * 4) not in prompt
    assert "if it contains" not in prompt
    assert prompt.lower().count("do not guess") == 1
    if fast:
        assert "Do not ask questions" in prompt
    else:
        assert '"save"' in prompt


@pytest.mark.parametrize(
    ("stack", "marker"),
    [
        ("python", "Python"),
        ("android", "Jetpack Compose"),
        ("generic", "software engineer"),
    ],
)
def test_code_prompt_focuses_on_active_step_without_self_refine(
    stack: str,
    marker: str,
) -> None:
    prompt = builtin_prompt("code", stack)  # type: ignore[arg-type]
    assert marker in prompt
    assert PROMPT_OUTPUT_MARKER in prompt
    assert PATCH_BLOCK_INSTRUCTIONS in prompt
    assert WRITE_BLOCK_INSTRUCTIONS in prompt
    assert PROTOCOL_REQUEST_INSTRUCTIONS in prompt
    assert "Respond to the user in Russian" in prompt

    # Key constraints appear in head without a trailing Key constraints duplicate.
    lines = [ln for ln in prompt.splitlines() if ln.strip()]
    head = "\n".join(lines[:4]).lower()
    assert "one active step" in head
    assert "unrelated files" in head
    assert "reuse existing helpers" in head
    assert "key constraints:" not in prompt.lower()
    assert prompt.endswith(PROTOCOL_REQUEST_INSTRUCTIONS)
    assert ("`" * 4) not in prompt
    assert "if the patch contains" not in prompt
    assert prompt.lower().count("do not guess") == 1

    # No Self-Refine instructions without running tests.
    lower = prompt.lower()
    assert "self-refine" not in lower
    assert "re-read your patch" not in lower
    assert "review your answer" not in lower


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_py_repo(tmp_path: Path) -> Path:
    _write(
        tmp_path / "pyproject.toml",
        """\
[project]
name = "demo"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.6"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
""",
    )
    _write(
        tmp_path / "src/demo/done_mod.py",
        "def done_func() -> int:\n    return 0\n",
    )
    _write(
        tmp_path / "src/demo/dep_mod.py",
        "def public_helper(x: int) -> int:\n    return x + 1\n",
    )
    _write(
        tmp_path / "src/demo/extra_mod.py",
        "def _private_target(flag: bool) -> str:\n    return 'ok' if flag else 'no'\n",
    )
    _write(
        tmp_path / "src/demo/active_mod.py",
        "from demo.dep_mod import public_helper\n\n"
        "def run_active(x: int) -> int:\n"
        "    return public_helper(x)\n",
    )
    _write(
        tmp_path / "src/demo/future_mod.py",
        "def future_func() -> int:\n    return 99\n",
    )
    _write(
        tmp_path / "tests/test_active_mod.py",
        "from demo.active_mod import run_active\n\n"
        "def test_run_active() -> None:\n"
        "    assert run_active(1) == 2\n",
    )
    _write(
        tmp_path / "src/demo/explicit_mod.py",
        "def explicit_func() -> str:\n    return 'explicit'\n",
    )
    _write(
        tmp_path / ".ai/current-task.md",
        """\
# Задача: Демо

## Цель
Проверить автофокус шага.

## Ограничения
- Только stdlib.

## Шаги
- [x] Шаг 1: Готово (`src/demo/done_mod.py`)
- [ ] Шаг 2: Активный (`src/demo/active_mod.py`, `src/demo/new_mod.py`, `_private_target`)
  - Переиспользовать `public_helper` и создать `tests/test_new_mod.py`.
- [ ] Шаг 3: Будущий (`src/demo/future_mod.py`)
""",
    )
    return tmp_path


def _run_ctx(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo: Path,
    argv: list[str],
) -> tuple[int, str, str]:
    monkeypatch.chdir(repo)
    monkeypatch.setattr(ctx, "find_repo_root", lambda require_git=True: None)
    monkeypatch.setattr(ctx.shutil, "which", lambda _name: None)
    monkeypatch.setattr(ctx.sys.stdin, "isatty", lambda: True)
    rc = ctx.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def test_ctx_code_autofocuses_active_step_deps_symbols_and_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    # Add symlink & traversal inside active step to verify filtering.
    outside = _write(tmp_path.parent / "outside_secret.py", "SECRET = 1\n")
    link = repo / "src/demo/evil_link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        link = None
    task_path = repo / ".ai/current-task.md"
    task_path.write_text(
        task_path.read_text(encoding="utf-8")
        + "  - Игнорировать `../outside_secret.py` `https://example.com/a.py` `src/demo/evil_link.py`.\n",
        encoding="utf-8",
    )
    # Rewrite so bad paths belong to step 2 instead of step 3.
    task_path.write_text(
        """\
# Задача: Демо

## Цель
Проверить автофокус шага.

## Ограничения
- Только stdlib.

## Шаги
- [x] Шаг 1: Готово (`src/demo/done_mod.py`)
- [ ] Шаг 2: Активный (`src/demo/active_mod.py`, `src/demo/new_mod.py`, `_private_target`)
  - Переиспользовать `public_helper`, создать `tests/test_new_mod.py`.
  - Игнорировать `../outside_secret.py`, `https://example.com/a.py`, `src/demo/evil_link.py`.
- [ ] Шаг 3: Будущий (`src/demo/future_mod.py`)
""",
        encoding="utf-8",
    )

    rc, out, err = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout", "-t", "Сделай шаг"])
    assert rc == 0
    assert "Автофокус шага 2/3 (current-task.md)" in err

    # Packs active file and lists paired test path without embedding full test file.
    assert "## File: src/demo/active_mod.py" in out
    assert "## File: tests/test_active_mod.py" not in out
    assert "### Available paired tests (use SIG/READ)" in out
    assert "- `tests/test_active_mod.py`" in out
    assert "## File: src/demo/done_mod.py" not in out
    assert "## File: src/demo/future_mod.py" not in out
    assert "## File: src/demo/dep_mod.py" not in out
    before_task = out.split("### Current task (.ai/current-task.md)", 1)[0]
    assert "evil_link.py" not in before_task
    assert "outside_secret.py" not in before_task
    assert "example.com" not in before_task
    assert "SECRET = 1" not in out
    assert "evil_link.py" not in err
    assert "outside_secret.py" not in err
    assert "example.com" not in err

    # 1-hop dependency signature & explicit private backtick identifier lookup.
    assert "### Active step dependencies and symbols" in out
    assert "#### `src/demo/dep_mod.py` (1-hop)" in out
    assert "def public_helper(x: int) -> int: ..." in out
    assert "`_private_target` (`src/demo/extra_mod.py:1`)" in out
    # public_helper already shown in 1-hop dep signature -> not duplicated.
    assert "- `public_helper`" not in out

    # New files listed separately.
    assert "### New files for this step (WRITE)" in out
    assert "- `src/demo/new_mod.py`" in out
    assert "- `tests/test_new_mod.py`" in out

    # Compact Python metadata.
    assert "### Project metadata" in out
    assert (
        "Project (python): requires-python >=3.11 | deps: none "
        "| tools: pytest, ruff (line-length=100, target-version=py311)"
    ) in out

    # Only active step + progress in task block (no completed/future step text).
    assert "Step 2 of 3" in out
    assert "Шаг 1: Готово" not in out
    assert "Шаг 3: Будущий" not in out

    # Section ordering: prompt -> metadata -> code -> deps -> new -> paired -> active -> request.
    idx_prompt = out.index(PROMPT_OUTPUT_MARKER)
    idx_meta = out.index("### Project metadata")
    idx_code = out.index("## File: src/demo/active_mod.py")
    idx_deps = out.index("### Active step dependencies and symbols")
    idx_new = out.index("### New files for this step (WRITE)")
    idx_tests = out.index("### Available paired tests (use SIG/READ)")
    idx_task = out.index("### Current task (.ai/current-task.md)")
    idx_req = out.index("### User request\nСделай шаг")
    assert idx_prompt < idx_meta < idx_code < idx_deps < idx_new < idx_tests < idx_task < idx_req


def test_ctx_code_explicit_paths_keep_priority_and_include_active_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    rc, out, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--stdout", "src/demo/explicit_mod.py"],
    )
    assert rc == 0
    assert "## File: src/demo/explicit_mod.py" in out
    assert "## File: src/demo/active_mod.py" not in out
    assert "### Active step dependencies and symbols" not in out
    assert "### Project metadata" in out
    assert "Step 2 of 3" in out
    assert "Шаг 1: Готово" not in out
    assert "Шаг 3: Будущий" not in out


def test_ctx_code_preserves_long_goal_and_constraints_without_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    long_goal = "Цель: " + ("G" * 520) + "_GOAL_END"
    long_constraints = "- Ограничение: " + ("C" * 760) + "_CONSTRAINTS_END"
    _write(
        repo / ".ai/current-task.md",
        f"""\
# Задача: Длинное описание

## Цель
{long_goal}

## Ограничения
{long_constraints}

## Шаги
- [x] Шаг 1: Готово (`src/demo/done_mod.py`)
- [ ] Шаг 2: Активный (`src/demo/active_mod.py`)
- [ ] Шаг 3: Будущий (`src/demo/future_mod.py`)
""",
    )
    rc, out, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc == 0
    assert long_goal in out
    assert long_constraints in out
    assert "_GOAL_END" in out
    assert "_CONSTRAINTS_END" in out
    assert "Шаг 1: Готово" not in out
    assert "Шаг 3: Будущий" not in out


def test_ctx_code_only_new_files_in_active_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "src/demo/helpers.py",
        "def _seed_helper() -> int:\n    return 7\n",
    )
    _write(
        tmp_path / ".ai/current-task.md",
        "# Задача\n\n## Шаги\n- [ ] Шаг 1: Создать `src/demo/brand_new.py` с `_seed_helper`\n",
    )
    rc, out, err = _run_ctx(monkeypatch, capsys, tmp_path, ["code", "--stdout"])
    assert rc == 0
    assert "Новые файлы шага" in err
    assert "### New files for this step (WRITE)" in out
    assert "- `src/demo/brand_new.py`" in out
    assert "`_seed_helper` (`src/demo/helpers.py:1`)" in out
    assert "## File:" not in out


def test_ctx_code_no_task_ignores_active_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    rc, out, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--no-task", "--stdout", "src/demo/explicit_mod.py"],
    )
    assert rc == 0
    assert "## File: src/demo/explicit_mod.py" in out
    assert "### Current task (.ai/current-task.md)" not in out

    rc_no_paths, out_no_paths, err_no_paths = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--no-task", "--stdout"],
    )
    assert rc_no_paths == 1
    assert out_no_paths == ""
    assert "current-task.md" not in err_no_paths


def test_infer_lazy_paths_respects_active_and_completed_plans(tmp_path: Path) -> None:
    repo = _make_py_repo(tmp_path)
    paths, src = infer_lazy_paths(repo, "", use_git=False)
    assert src == "current-task.md"
    assert paths == ["src/demo/active_mod.py", "tests/test_active_mod.py"]

    # Mark all steps done -> ignored.
    task_file = repo / ".ai/current-task.md"
    task_file.write_text(
        task_file.read_text(encoding="utf-8").replace("[ ]", "[x]"),
        encoding="utf-8",
    )
    done_paths, done_src = infer_lazy_paths(repo, "", use_git=False)
    assert done_paths == []
    assert done_src == ""

    # Legacy plan without checkboxes -> still works.
    task_file.write_text("Обновить `src/demo/done_mod.py`\n", encoding="utf-8")
    legacy_paths, legacy_src = infer_lazy_paths(repo, "", use_git=False)
    assert legacy_src == "current-task.md"
    assert legacy_paths == ["src/demo/done_mod.py"]


def test_collect_paired_tests_deduplicates_and_excludes_existing(tmp_path: Path) -> None:
    repo = _make_py_repo(tmp_path)
    paired = collect_paired_tests(repo, ["src/demo/active_mod.py"])
    assert paired == ["tests/test_active_mod.py"]
    assert collect_paired_tests(repo, ["src/demo/active_mod.py", "tests/test_active_mod.py"]) == []


def test_build_project_meta_stacks_and_broken_configs(tmp_path: Path) -> None:
    # Generic -> empty.
    assert build_project_meta(tmp_path, "generic") == ""

    # Missing pyproject.toml -> empty.
    assert build_project_meta(tmp_path, "python") == ""

    # Broken pyproject.toml -> empty.
    py_toml = _write(tmp_path / "pyproject.toml", "[project\nbroken = true\n")
    assert build_project_meta(tmp_path, "python") == ""

    # Valid Python pyproject with deps.
    py_toml.write_text(
        """\
[project]
requires-python = ">=3.12"
dependencies = ["click>=8.1", "httpx>=0.27"]
[tool.ruff]
line-length = 88
""",
        encoding="utf-8",
    )
    assert build_project_meta(tmp_path, "python") == (
        "Project (python): requires-python >=3.12 | deps: click>=8.1, httpx>=0.27 | tools: ruff (line-length=88)"
    )

    # Android config with gradle + libs.versions.toml.
    android_dir = tmp_path / "android_app"
    _write(
        android_dir / "app/build.gradle.kts",
        """\
android {
    compileSdk = 35
    defaultConfig {
        minSdk = 26
        targetSdk = 35
    }
}
""",
    )
    _write(
        android_dir / "gradle/libs.versions.toml",
        '[versions]\nkotlin = "2.0.21"\n',
    )
    assert build_project_meta(android_dir, "android") == (
        "Project (android): minSdk=26 | compileSdk=35 | targetSdk=35 | kotlin=2.0.21"
    )

    # Android with broken catalog still skips error gracefully.
    _write(android_dir / "gradle/libs.versions.toml", "[versions\nbroken")
    assert build_project_meta(android_dir, "android") == (
        "Project (android): minSdk=26 | compileSdk=35 | targetSdk=35"
    )


def test_ctx_code_active_step_without_paths_falls_back_to_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(tmp_path / "src/demo/only.py", "X = 1\n")
    _write(
        tmp_path / ".ai/current-task.md",
        "# Задача\n\n## Шаги\n- [ ] Шаг 1: Без путей и новых файлов\n",
    )
    monkeypatch.setattr(ctx, "infer_lazy_paths", lambda *_a, **_kw: (["src/demo/only.py"], "git log"))
    rc, out, err = _run_ctx(monkeypatch, capsys, tmp_path, ["code", "--stdout"])
    assert rc == 0
    assert "Автовыбор файлов (git log)" in err
    assert "## File: src/demo/only.py" in out


def _capture_summaries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    summaries: list[str] = []

    def _capture_emit(
        output: str,
        *,
        to_stdout: bool,
        max_tokens: int,
        summary_line: str = "",
        large_hint: str = "",
    ) -> int:
        summaries.append(summary_line)
        return real_emit_output(
            output,
            to_stdout=to_stdout,
            max_tokens=max_tokens,
            summary_line=summary_line,
            large_hint=large_hint,
        )

    monkeypatch.setattr(ctx, "emit_output", _capture_emit)
    return summaries


def test_ctx_plan_autofocuses_map_with_crlf_ignores_and_no_paired_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(repo / "src/demo/second_mod.py", "def second_func() -> int:\n    return 2\n")
    _write(repo / "uv.lock", "LOCK_SECRET = 1\n")
    outside = _write(tmp_path.parent / "outside_map.py", "OUTSIDE_MAP_SECRET = 1\n")
    link = repo / "src/demo/map_link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        link = None

    raw_map = (
        "# Map: Demo\n\n"
        "## Candidates\n"
        "- `src/demo/second_mod.py` — `second_func`\n"
        "- `src/demo/active_mod.py` — `run_active`\n"
        "- `src/demo/second_mod.py` — duplicate\n"
        "- `src/demo/missing_map_mod.py` — absent\n"
        "- `uv.lock` — ignored\n"
        "- `../outside_map.py` — traversal\n"
        "- `src/demo/map_link.py` — symlink\n"
    )
    map_path = repo / ".ai/current-map.md"
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_bytes(b"\xef\xbb\xbf" + raw_map.replace("\n", "\r\n").encode("utf-8"))

    summaries = _capture_summaries(monkeypatch)
    rc, out, err = _run_ctx(monkeypatch, capsys, repo, ["plan", "--stdout", "-t", "Спланируй"])
    assert rc == 0
    assert (
        "Автофокус карты (current-map.md): src/demo/second_mod.py, src/demo/active_mod.py" in err
    )
    assert "map-focus" in summaries[-1]

    # Preserves order, omits paired tests, skips missing/ignored/traversal/symlink paths.
    before_map = out.split("### Exploration map (.ai/current-map.md)", 1)[0]
    idx_second = before_map.index("## File: src/demo/second_mod.py")
    idx_active = before_map.index("## File: src/demo/active_mod.py")
    assert idx_second < idx_active
    assert "test_active_mod.py" not in before_map
    assert "missing_map_mod.py" not in before_map
    assert "uv.lock" not in before_map
    assert "outside_map.py" not in before_map
    assert "map_link.py" not in before_map
    assert "OUTSIDE_MAP_SECRET" not in out
    assert "LOCK_SECRET" not in out
    assert "missing_map_mod.py" not in err
    assert "uv.lock" not in err
    assert "outside_map.py" not in err
    assert "map_link.py" not in err

    # Map block attached without leading BOM, before task block and user request.
    assert "### Exploration map (.ai/current-map.md)\n# Map: Demo" in out
    idx_map = out.index("### Exploration map (.ai/current-map.md)")
    idx_task = out.index("### Current task (.ai/current-task.md)")
    idx_req = out.index("### User request\nСпланируй")
    assert idx_active < idx_map < idx_task < idx_req


def test_ctx_plan_map_fallback_when_empty_or_no_valid_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(repo / "uv.lock", "LOCK = 1\n")
    monkeypatch.setattr(
        ctx,
        "infer_lazy_paths",
        lambda *_a, **_kw: (["src/demo/explicit_mod.py"], "git log"),
    )
    summaries = _capture_summaries(monkeypatch)

    map_path = repo / ".ai/current-map.md"
    map_path.write_bytes(b"\xef\xbb\xbf  \r\n\t\n")
    rc_empty, out_empty, err_empty = _run_ctx(monkeypatch, capsys, repo, ["plan", "--stdout"])
    assert rc_empty == 0
    assert "Автовыбор файлов (git log)" in err_empty
    assert "Автофокус карты" not in err_empty
    assert "map-focus" not in summaries[-1]
    assert "### Exploration map (.ai/current-map.md)" not in out_empty
    assert "## File: src/demo/explicit_mod.py" in out_empty

    map_path.write_text(
        "# Map\n- `src/demo/absent.py`\n- `../outside.py`\n- `uv.lock`\n",
        encoding="utf-8",
    )
    rc_inv, out_inv, err_inv = _run_ctx(monkeypatch, capsys, repo, ["plan", "--stdout"])
    assert rc_inv == 0
    assert "Автовыбор файлов (git log)" in err_inv
    assert "Автофокус карты" not in err_inv
    assert "map-focus" not in summaries[-1]
    assert "### Exploration map (.ai/current-map.md)" in out_inv
    assert "## File: src/demo/explicit_mod.py" in out_inv


def test_ctx_plan_map_priority_explicit_stdin_and_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(repo / ".ai/current-map.md", "# Map\n- `src/demo/active_mod.py`\n")
    summaries = _capture_summaries(monkeypatch)

    # Explicit path wins over map autofocus, map block still attached.
    rc_exp, out_exp, err_exp = _run_ctx(
        monkeypatch, capsys, repo, ["plan", "--stdout", "src/demo/explicit_mod.py"]
    )
    assert rc_exp == 0
    assert "Автофокус карты" not in err_exp
    assert "map-focus" not in summaries[-1]
    assert "## File: src/demo/explicit_mod.py" in out_exp
    assert "## File: src/demo/active_mod.py" not in out_exp
    assert "### Exploration map (.ai/current-map.md)" in out_exp

    # Stdin paths win over map autofocus, map block still attached.
    monkeypatch.chdir(repo)
    monkeypatch.setattr(ctx, "find_repo_root", lambda require_git=True: None)
    monkeypatch.setattr(ctx.shutil, "which", lambda _name: None)
    monkeypatch.setattr(ctx.sys, "stdin", io.StringIO("src/demo/explicit_mod.py\n"))
    rc_stdin = ctx.main(["plan", "--stdout"])
    cap_stdin = capsys.readouterr()
    assert rc_stdin == 0
    assert "Автофокус карты" not in cap_stdin.err
    assert "map-focus" not in summaries[-1]
    assert "## File: src/demo/explicit_mod.py" in cap_stdin.out
    assert "## File: src/demo/active_mod.py" not in cap_stdin.out
    assert "### Exploration map (.ai/current-map.md)" in cap_stdin.out

    # --last wins over map autofocus, map block still attached.
    subprocess.run(["git", "init"], check=True, cwd=repo, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"],
        check=True,
        cwd=repo,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        check=True,
        cwd=repo,
        capture_output=True,
    )
    subprocess.run(
        ["git", "add", "src/demo/explicit_mod.py"],
        check=True,
        cwd=repo,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "init"], check=True, cwd=repo, capture_output=True)

    monkeypatch.setattr(ctx, "find_repo_root", lambda require_git=True: repo)
    monkeypatch.setattr(ctx.sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(ctx.sys.stdin, "isatty", lambda: True)
    rc_last = ctx.main(["plan", "--last", "--stdout"])
    cap_last = capsys.readouterr()
    assert rc_last == 0
    assert "Автофокус карты" not in cap_last.err
    assert "last" in summaries[-1]
    assert "map-focus" not in summaries[-1]
    assert "## File: src/demo/explicit_mod.py" in cap_last.out
    assert "## File: src/demo/active_mod.py" not in cap_last.out
    assert "### Exploration map (.ai/current-map.md)" in cap_last.out


def test_ctx_plan_no_map_and_independence_from_no_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(repo / "src/demo/map_only_mod.py", "def map_only() -> int:\n    return 5\n")
    _write(repo / ".ai/current-map.md", "# Map\n- `src/demo/map_only_mod.py`\n")
    summaries = _capture_summaries(monkeypatch)

    # --no-map disables both autofocus and map attachment while keeping task block.
    rc_no_map, out_no_map, err_no_map = _run_ctx(
        monkeypatch, capsys, repo, ["plan", "--no-map", "--stdout"]
    )
    assert rc_no_map == 0
    assert "Автофокус карты" not in err_no_map
    assert "Автовыбор файлов (current-task.md)" in err_no_map
    assert "map-focus" not in summaries[-1]
    assert "### Exploration map (.ai/current-map.md)" not in out_no_map
    assert "### Current task (.ai/current-task.md)" in out_no_map
    assert "## File: src/demo/map_only_mod.py" not in out_no_map

    # --no-task keeps both map autofocus and map attachment while hiding task block.
    rc_no_task, out_no_task, err_no_task = _run_ctx(
        monkeypatch, capsys, repo, ["plan", "--no-task", "--stdout"]
    )
    assert rc_no_task == 0
    assert "Автофокус карты (current-map.md): src/demo/map_only_mod.py" in err_no_task
    assert "map-focus" in summaries[-1]
    assert "### Exploration map (.ai/current-map.md)" in out_no_task
    assert "### Current task (.ai/current-task.md)" not in out_no_task
    assert "## File: src/demo/map_only_mod.py" in out_no_task


@pytest.mark.parametrize("mode", ["code", "test", "audit", "map"])
def test_ctx_map_not_attached_in_other_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(repo / ".ai/current-map.md", "# Map\nMAP_ONLY_SENTINEL\n- `src/demo/active_mod.py`\n")
    rc, out, err = _run_ctx(
        monkeypatch, capsys, repo, [mode, "--stdout", "src/demo/explicit_mod.py"]
    )
    assert rc == 0
    assert "Автофокус карты" not in err
    assert "### Exploration map (.ai/current-map.md)" not in out
    assert "MAP_ONLY_SENTINEL" not in out


def test_ctx_code_autofocus_tests_and_full_tests_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    summaries = _capture_summaries(monkeypatch)

    # --tests: active source in full (with SHA), paired test compressed (without SHA).
    rc_tests, out_tests, err_tests = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--tests", "--stdout"]
    )
    assert rc_tests == 0
    assert "code | partial" in summaries[-1]
    assert "Доступные парные тесты" not in err_tests
    assert "### Available paired tests (use SIG/READ)" not in out_tests
    assert "## File: src/demo/active_mod.py" in out_tests
    assert "return public_helper(x)" in out_tests
    assert "## File: tests/test_active_mod.py" in out_tests
    assert "Python AST skeleton" in out_tests
    assert "def test_run_active() -> None:" in out_tests
    assert "assert run_active(1) == 2" not in out_tests
    sha_tests = out_tests.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_tests
    assert "tests/test_active_mod.py" not in sha_tests

    # --full-tests: both active source and paired test packed in full with SHAs.
    rc_full_tests, out_full_tests, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--full-tests", "--stdout"]
    )
    assert rc_full_tests == 0
    assert "code | full" in summaries[-1]
    assert "### Available paired tests (use SIG/READ)" not in out_full_tests
    assert "return public_helper(x)" in out_full_tests
    assert "assert run_active(1) == 2" in out_full_tests
    sha_full_tests = out_full_tests.split("### Control SHAs (for ai-apply)", 1)[1].split(
        "### ", 1
    )[0]
    assert "src/demo/active_mod.py" in sha_full_tests
    assert "tests/test_active_mod.py" in sha_full_tests

    # --tests --full-tests: --full-tests takes priority over --tests.
    rc_both, out_both, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--tests", "--full-tests", "--stdout"]
    )
    assert rc_both == 0
    assert "code | full" in summaries[-1]
    assert "assert run_active(1) == 2" in out_both

    # --tests --full: --full disables compression.
    rc_full, out_full, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--tests", "--full", "--stdout"]
    )
    assert rc_full == 0
    assert "code | full" in summaries[-1]
    assert "assert run_active(1) == 2" in out_full

    # --tests --compress-all: compresses both active source and paired test.
    rc_all, out_all, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--tests", "--compress-all", "--stdout"]
    )
    assert rc_all == 0
    assert "code | compress" in summaries[-1]
    assert "return public_helper(x)" not in out_all
    assert "assert run_active(1) == 2" not in out_all
    assert "### Control SHAs (for ai-apply)" not in out_all


def test_ctx_code_autofocus_explicit_test_stays_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(
        repo / ".ai/current-task.md",
        """\
# Задача: Демо

## Шаги
- [ ] Шаг 1: Изменить (`src/demo/active_mod.py`, `tests/test_active_mod.py`)
""",
    )
    summaries = _capture_summaries(monkeypatch)

    rc_default, out_default, err_default = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_default == 0
    assert "code | full" in summaries[-1]
    assert "Доступные парные тесты" not in err_default
    assert "### Available paired tests (use SIG/READ)" not in out_default
    assert "## File: src/demo/active_mod.py" in out_default
    assert "## File: tests/test_active_mod.py" in out_default
    assert "assert run_active(1) == 2" in out_default
    sha_default = out_default.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_default
    assert "tests/test_active_mod.py" in sha_default

    rc_tests, out_tests, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--tests", "--stdout"])
    assert rc_tests == 0
    assert "code | full" in summaries[-1]
    assert "assert run_active(1) == 2" in out_tests


def test_ctx_code_selective_compress_explicit_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    summaries = _capture_summaries(monkeypatch)

    # Explicit non-test + test with --compress -> partial, source full + SHA, test compressed.
    rc_mix, out_mix, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--compress", "--stdout", "src/demo/active_mod.py", "tests/test_active_mod.py"],
    )
    assert rc_mix == 0
    assert "code | partial" in summaries[-1]
    assert "return public_helper(x)" in out_mix
    assert "Python AST skeleton" in out_mix
    assert "assert run_active(1) == 2" not in out_mix
    sha_mix = out_mix.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_mix
    assert "tests/test_active_mod.py" not in sha_mix

    # Explicit non-test only with --compress -> stays full + SHA.
    rc_src, out_src, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--compress", "--stdout", "src/demo/active_mod.py"],
    )
    assert rc_src == 0
    assert "code | full" in summaries[-1]
    assert "return public_helper(x)" in out_src
    assert "### Control SHAs (for ai-apply)" in out_src
    assert "src/demo/active_mod.py" in out_src.split("### Control SHAs (for ai-apply)", 1)[1]

    # Explicit test only with --compress -> compressed, no SHA.
    rc_test, out_test, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        ["code", "--compress", "--stdout", "tests/test_active_mod.py"],
    )
    assert rc_test == 0
    assert "code | compress" in summaries[-1]
    assert "Python AST skeleton" in out_test
    assert "assert run_active(1) == 2" not in out_test
    assert "### Control SHAs (for ai-apply)" not in out_test

    # --compress-all compresses both source and test, no SHA.
    rc_all, out_all, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        [
            "code",
            "--compress-all",
            "--stdout",
            "src/demo/active_mod.py",
            "tests/test_active_mod.py",
        ],
    )
    assert rc_all == 0
    assert "code | compress" in summaries[-1]
    assert "return public_helper(x)" not in out_all
    assert "assert run_active(1) == 2" not in out_all
    assert "### Control SHAs (for ai-apply)" not in out_all

    # --full overrides --compress: both full + SHA.
    rc_full, out_full, _ = _run_ctx(
        monkeypatch,
        capsys,
        repo,
        [
            "code",
            "--compress",
            "--full",
            "--stdout",
            "src/demo/active_mod.py",
            "tests/test_active_mod.py",
        ],
    )
    assert rc_full == 0
    assert "code | full" in summaries[-1]
    assert "return public_helper(x)" in out_full
    assert "assert run_active(1) == 2" in out_full
    sha_full = out_full.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_full
    assert "tests/test_active_mod.py" in sha_full


def test_ctx_code_selective_compress_autofocus_and_explicit_step_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    summaries = _capture_summaries(monkeypatch)

    # Autofocus + --compress (without --tests): active source full + SHA, paired test listed.
    rc_only, out_only, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--compress", "--stdout"]
    )
    assert rc_only == 0
    assert "code | full" in summaries[-1]
    assert "return public_helper(x)" in out_only
    assert "### Available paired tests (use SIG/READ)" in out_only
    assert "### Control SHAs (for ai-apply)" in out_only

    # Autofocus + --compress --tests: active source full + SHA, paired test compressed.
    rc_ct, out_ct, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--compress", "--tests", "--stdout"]
    )
    assert rc_ct == 0
    assert "code | partial" in summaries[-1]
    assert "return public_helper(x)" in out_ct
    assert "Python AST skeleton" in out_ct
    assert "assert run_active(1) == 2" not in out_ct
    sha_ct = out_ct.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_ct
    assert "tests/test_active_mod.py" not in sha_ct

    # Autofocus + --compress --tests --full-tests: both full + SHA.
    rc_ft, out_ft, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--compress", "--tests", "--full-tests", "--stdout"]
    )
    assert rc_ft == 0
    assert "code | full" in summaries[-1]
    assert "return public_helper(x)" in out_ft
    assert "assert run_active(1) == 2" in out_ft
    sha_ft = out_ft.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_ft
    assert "tests/test_active_mod.py" in sha_ft

    # Autofocus + --compress --tests --compress-all: both compressed, no SHA.
    rc_ca, out_ca, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--compress", "--tests", "--compress-all", "--stdout"]
    )
    assert rc_ca == 0
    assert "code | compress" in summaries[-1]
    assert "return public_helper(x)" not in out_ca
    assert "assert run_active(1) == 2" not in out_ca
    assert "### Control SHAs (for ai-apply)" not in out_ca

    # Explicit test in step_existing stays full + SHA under --compress.
    _write(
        repo / ".ai/current-task.md",
        """\
# Задача: Демо

## Шаги
- [ ] Шаг 1: Изменить (`src/demo/active_mod.py`, `tests/test_active_mod.py`)
""",
    )
    rc_exp, out_exp, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--compress", "--stdout"])
    assert rc_exp == 0
    assert "code | full" in summaries[-1]
    assert "return public_helper(x)" in out_exp
    assert "assert run_active(1) == 2" in out_exp
    sha_exp = out_exp.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_exp
    assert "tests/test_active_mod.py" in sha_exp

    # --compress-all still compresses explicitly listed step test and drops SHA.
    rc_exp_all, out_exp_all, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--compress-all", "--stdout"]
    )
    assert rc_exp_all == 0
    assert "code | compress" in summaries[-1]
    assert "return public_helper(x)" not in out_exp_all
    assert "assert run_active(1) == 2" not in out_exp_all
    assert "### Control SHAs (for ai-apply)" not in out_exp_all


def _setup_seed_repo(tmp_path: Path) -> Path:
    repo = _make_py_repo(tmp_path)
    _write(repo / "src/demo/done_old_mod.py", "def done_old() -> int:\n    return 1\n")
    _write(repo / "src/demo/done_new_mod.py", "def done_new() -> int:\n    return 2\n")
    _write(repo / "src/demo/goal_mod.py", "def goal_fn() -> int:\n    return 3\n")
    _write(repo / "src/demo/constraint_mod.py", "def constraint_fn() -> int:\n    return 4\n")
    _write(repo / "src/demo/second_mod.py", "def second_fn() -> int:\n    return 5\n")
    _write(repo / "tests/test_done_old.py", "def test_done_old() -> None:\n    assert True\n")
    return repo


def test_ctx_code_write_step_seeds_zero_and_one_existing_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_seed_repo(tmp_path)
    task_file = repo / ".ai/current-task.md"

    # 0 existing files in active WRITE step.
    _write(
        task_file,
        """\
# Task: Seeds

## Goal
Reuse `src/demo/goal_mod.py`.

## Constraints
- Follow `src/demo/constraint_mod.py`.

## Steps
- [x] Шаг 1: Старый (`src/demo/done_old_mod.py`, `tests/test_done_old.py`)
- [x] Шаг 2: Новый (`src/demo/done_new_mod.py`)
- [ ] Шаг 3: Создать `src/demo/brand_new.py`
- [ ] Шаг 4: Будущий (`src/demo/future_mod.py`)
""",
    )
    rc_zero, out_zero, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_zero == 0
    assert "### Active step dependencies and symbols" in out_zero
    assert "def done_new() -> int: ..." in out_zero
    idx_done_new = out_zero.index("#### `src/demo/done_new_mod.py` (seed)")
    idx_done_old = out_zero.index("#### `src/demo/done_old_mod.py` (seed)")
    idx_goal = out_zero.index("#### `src/demo/goal_mod.py` (seed)")
    idx_constraint = out_zero.index("#### `src/demo/constraint_mod.py` (seed)")
    assert idx_done_new < idx_done_old < idx_goal < idx_constraint
    assert "tests/test_done_old.py" not in out_zero
    assert "future_mod.py" not in out_zero

    # 1 existing file in active WRITE step: direct 1-hop dep stays ahead of seeds.
    _write(
        task_file,
        """\
# Task: Seeds

## Goal
Reuse `src/demo/goal_mod.py`.

## Constraints
- Follow `src/demo/constraint_mod.py`.

## Steps
- [x] Шаг 1: Старый (`src/demo/done_old_mod.py`, `tests/test_done_old.py`)
- [x] Шаг 2: Новый (`src/demo/done_new_mod.py`)
- [ ] Шаг 3: Обновить `src/demo/active_mod.py` и создать `src/demo/brand_new.py`
- [ ] Шаг 4: Будущий (`src/demo/future_mod.py`)
""",
    )
    rc_one, out_one, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_one == 0
    idx_direct = out_one.index("#### `src/demo/dep_mod.py` (1-hop)")
    idx_done_new = out_one.index("#### `src/demo/done_new_mod.py` (seed)")
    idx_done_old = out_one.index("#### `src/demo/done_old_mod.py` (seed)")
    idx_goal = out_one.index("#### `src/demo/goal_mod.py` (seed)")
    idx_constraint = out_one.index("#### `src/demo/constraint_mod.py` (seed)")
    assert idx_direct < idx_done_new < idx_done_old < idx_goal < idx_constraint
    assert "#### `src/demo/active_mod.py` (seed)" not in out_one
    assert "tests/test_done_old.py" not in out_one
    assert "future_mod.py" not in out_one


def test_ctx_code_write_step_seeds_skipped_with_two_existing_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_seed_repo(tmp_path)
    _write(
        repo / ".ai/current-task.md",
        """\
# Task: Seeds

## Goal
Reuse `src/demo/goal_mod.py`.

## Constraints
- Follow `src/demo/constraint_mod.py`.

## Steps
- [x] Шаг 1: Старый (`src/demo/done_old_mod.py`)
- [x] Шаг 2: Новый (`src/demo/done_new_mod.py`)
- [ ] Шаг 3: (`src/demo/active_mod.py`, `src/demo/second_mod.py`, `src/demo/brand_new.py`)
""",
    )
    rc, out, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc == 0
    before_task = out.split("### Current task (.ai/current-task.md)", 1)[0]
    assert "(seed)" not in out
    assert "done_new_mod.py" not in before_task
    assert "done_old_mod.py" not in before_task
    assert "goal_mod.py" not in before_task
    assert "constraint_mod.py" not in before_task


def test_ctx_code_write_step_seeds_test_only_new_file_and_empty_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_seed_repo(tmp_path)
    task_file = repo / ".ai/current-task.md"

    # Creating only a test file keeps test seed files alongside source seeds.
    _write(
        task_file,
        """\
# Task: Test Seeds

## Steps
- [x] Шаг 1: (`src/demo/done_old_mod.py`, `tests/test_done_old.py`)
- [ ] Шаг 2: Создать `tests/test_brand_new.py`
""",
    )
    rc_test, out_test, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_test == 0
    assert "#### `src/demo/done_old_mod.py` (seed)" in out_test
    assert "#### `tests/test_done_old.py` (seed)" in out_test

    # If only test seeds exist, keep them even for a non-test new file.
    _write(
        task_file,
        """\
# Task: Only Test Seed

## Steps
- [x] Шаг 1: (`tests/test_done_old.py`)
- [ ] Шаг 2: Создать `src/demo/brand_new.py`
""",
    )
    rc_fallback, out_fallback, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_fallback == 0
    assert "#### `tests/test_done_old.py` (seed)" in out_fallback

    # Empty Goal/Constraints and no checked steps do not break output.
    _write(
        task_file,
        """\
# Task: Empty

## Goal

## Constraints

## Steps
- [ ] Шаг 1: Создать `src/demo/brand_new.py`
""",
    )
    rc_empty, out_empty, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_empty == 0
    assert "### New files for this step (WRITE)" in out_empty
    assert "### Active step dependencies and symbols" not in out_empty
    assert "(seed)" not in out_empty


def _setup_explicit_step_repo(tmp_path: Path) -> Path:
    repo = _make_py_repo(tmp_path)
    _write(
        repo / "src/demo/read_only_mod.py",
        "def read_only_fn(val: int) -> int:\n    return val * 10\n",
    )
    _write(
        repo / "src/demo/sig_mod.py",
        "def sig_fn(name: str) -> str:\n    return f'hi {name}'\n",
    )
    _write(
        repo / "src/demo/prose_only_mod.py",
        "def prose_only() -> str:\n    return 'should_not_pack'\n",
    )
    return repo


def test_ctx_code_explicit_first_mixed_fields_and_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_explicit_step_repo(tmp_path)
    _write(
        repo / ".ai/current-task.md",
        """\
# Task: Explicit

## Goal
Verify explicit context loading.

## Steps
- [x] Шаг 1: Готово (`src/demo/done_mod.py`)
- [ ] Шаг 2: Явный контекст
  - Упоминание в тексте: `src/demo/prose_only_mod.py`, `src/demo/prose_new.py`
  - Edit: `src/demo/active_mod.py`
  - Create: `src/demo/new_mod.py`
  - Read: `src/demo/read_only_mod.py`, `src/demo/extra_mod.py::_private_target`
  - Sig: `src/demo/sig_mod.py`
- [ ] Шаг 3: Будущий (`src/demo/future_mod.py`)
""",
    )
    summaries = _capture_summaries(monkeypatch)
    rc, out, err = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout", "-t", "Выполни шаг"])
    assert rc == 0
    assert "code | partial" in summaries[-1]
    assert "task-focus" in summaries[-1]
    assert "Автофокус шага 2/3 (current-task.md) [explicit]" in err
    assert "Срезы шага (Read): src/demo/extra_mod.py::_private_target" in err

    # Edit and full Read are unpacked in full; Sig is compressed as AST skeleton.
    assert "## File: src/demo/active_mod.py" in out
    assert "return public_helper(x)" in out
    assert "## File: src/demo/read_only_mod.py" in out
    assert "return val * 10" in out
    assert "## File: src/demo/sig_mod.py" in out
    assert "Python AST skeleton" in out
    assert "def sig_fn(name: str) -> str:" in out
    assert "return f'hi {name}'" not in out

    # Only Edit emits Control SHA.
    sha_block = out.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_block
    assert "src/demo/read_only_mod.py" not in sha_block
    assert "src/demo/sig_mod.py" not in sha_block

    # Read slice, Create list, and paired test hint.
    assert "### Read-only slices" in out
    assert "#### `src/demo/extra_mod.py::_private_target` [L1-L2]" in out
    assert "return 'ok' if flag else 'no'" in out
    assert "### New files for this step (WRITE)" in out
    assert "- `src/demo/new_mod.py`" in out
    assert "prose_new.py" not in out.split("### Current task (.ai/current-task.md)", 1)[0]
    assert "### Available paired tests (use SIG/READ)" in out
    assert "- `tests/test_active_mod.py`" in out
    assert "## File: tests/test_active_mod.py" not in out

    # No 1-hop deps, no write seeds, no prose files.
    assert "### Active step dependencies and symbols" not in out
    before_task = out.split("### Current task (.ai/current-task.md)", 1)[0]
    assert "dep_mod.py" not in before_task
    assert "done_mod.py" not in before_task
    assert "prose_only_mod.py" not in before_task
    assert "future_mod.py" not in out

    # Section order.
    idx_meta = out.index("### Project metadata")
    idx_code = out.index("## File: src/demo/active_mod.py")
    idx_slices = out.index("### Read-only slices")
    idx_sha = out.index("### Control SHAs (for ai-apply)")
    idx_new = out.index("### New files for this step (WRITE)")
    idx_tests = out.index("### Available paired tests (use SIG/READ)")
    idx_task = out.index("### Current task (.ai/current-task.md)")
    idx_req = out.index("### User request\nВыполни шаг")
    assert idx_meta < idx_code < idx_slices < idx_sha < idx_new < idx_tests < idx_task < idx_req


def test_ctx_code_explicit_first_cli_flags_and_slice_only_and_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_explicit_step_repo(tmp_path)
    task_file = repo / ".ai/current-task.md"
    _write(
        task_file,
        """\
# Task: Explicit Flags

## Steps
- [ ] Шаг 1: Флаги
  - Edit: `src/demo/active_mod.py`
  - Read: `src/demo/read_only_mod.py`
  - Sig: `src/demo/sig_mod.py`
""",
    )
    summaries = _capture_summaries(monkeypatch)

    # --full unpacks Sig in full, but SHA is still emitted only for Edit.
    rc_full, out_full, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--full", "--stdout"])
    assert rc_full == 0
    assert "code | full" in summaries[-1]
    assert "return f'hi {name}'" in out_full
    sha_full = out_full.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_full
    assert "src/demo/read_only_mod.py" not in sha_full
    assert "src/demo/sig_mod.py" not in sha_full

    # --tests packs paired test compressed; SHA stays Edit-only.
    rc_tests, out_tests, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--tests", "--stdout"])
    assert rc_tests == 0
    assert "code | partial" in summaries[-1]
    assert "### Available paired tests (use SIG/READ)" not in out_tests
    assert "## File: tests/test_active_mod.py" in out_tests
    assert "def test_run_active() -> None:" in out_tests
    assert "assert run_active(1) == 2" not in out_tests
    sha_tests = out_tests.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_tests
    assert "tests/test_active_mod.py" not in sha_tests

    # --full-tests packs paired test in full; SHA stays Edit-only.
    rc_ft, out_ft, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--full-tests", "--stdout"])
    assert rc_ft == 0
    assert "assert run_active(1) == 2" in out_ft
    sha_ft = out_ft.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_ft
    assert "tests/test_active_mod.py" not in sha_ft

    # --compress-all compresses everything and drops SHA.
    rc_ca, out_ca, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--compress-all", "--stdout"])
    assert rc_ca == 0
    assert "code | compress" in summaries[-1]
    assert "return public_helper(x)" not in out_ca
    assert "return val * 10" not in out_ca
    assert "return f'hi {name}'" not in out_ca
    assert "### Control SHAs (for ai-apply)" not in out_ca

    # Slice-only step + Create on existing file + missing symbol fallback warning.
    _write(
        task_file,
        """\
# Task: Slice Only

## Steps
- [ ] Шаг 1: Только срез
  - Create: `src/demo/active_mod.py`
  - Read: `src/demo/extra_mod.py::missing_symbol`
""",
    )
    rc_slice, out_slice, err_slice = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_slice == 0
    assert "### Read-only slices" in out_slice
    assert "#### `src/demo/extra_mod.py::missing_symbol` (fallback: skeleton" in out_slice
    assert "## File:" not in out_slice
    assert "### Control SHAs (for ai-apply)" not in out_slice
    assert "### New files for this step (WRITE)" not in out_slice
    assert "### Active step dependencies and symbols" not in out_slice
    assert "missing_symbol" in err_slice
    assert "active_mod.py" in err_slice


def test_ctx_code_explicit_first_read_only_dedup_and_secret_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _setup_explicit_step_repo(tmp_path)
    task_file = repo / ".ai/current-task.md"

    # Dedup priority: Edit > Read > Sig.
    _write(
        task_file,
        """\
# Task: Dedup

## Steps
- [ ] Шаг 1: Дедупликация
  - Edit: `src/demo/active_mod.py`
  - Read: `src/demo/active_mod.py`, `src/demo/read_only_mod.py`
  - Sig: `src/demo/active_mod.py`, `src/demo/read_only_mod.py`
""",
    )
    rc_dedup, out_dedup, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_dedup == 0
    assert out_dedup.count("## File: src/demo/active_mod.py") == 1
    assert out_dedup.count("## File: src/demo/read_only_mod.py") == 1
    assert "return public_helper(x)" in out_dedup
    assert "return val * 10" in out_dedup
    sha_dedup = out_dedup.split("### Control SHAs (for ai-apply)", 1)[1].split("### ", 1)[0]
    assert "src/demo/active_mod.py" in sha_dedup
    assert "src/demo/read_only_mod.py" not in sha_dedup

    # Read-only full file without Edit emits no SHA.
    _write(
        task_file,
        """\
# Task: Read Only

## Steps
- [ ] Шаг 1: Только чтение
  - Read: `src/demo/read_only_mod.py`
""",
    )
    rc_ro, out_ro, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_ro == 0
    assert "## File: src/demo/read_only_mod.py" in out_ro
    assert "### Control SHAs (for ai-apply)" not in out_ro

    # check_secrets inspects read_slices_block.
    _write(
        task_file,
        """\
# Task: Secret Slice

## Steps
- [ ] Шаг 1: Проверка секретов
  - Read: `src/demo/extra_mod.py::_private_target`
""",
    )
    seen_targets: list[str] = []

    def _fake_check_secrets(
        text: str,
        *,
        allow_secrets: bool = False,
        git_diff: bool = False,
    ) -> bool:
        seen_targets.append(text)
        return allow_secrets

    monkeypatch.setattr(ctx, "check_secrets", _fake_check_secrets)
    rc_sec, out_sec, _ = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc_sec == 2
    assert out_sec == ""
    assert any("return 'ok' if flag else 'no'" in t for t in seen_targets)

    rc_allow, out_allow, _ = _run_ctx(
        monkeypatch, capsys, repo, ["code", "--allow-secrets", "--stdout"]
    )
    assert rc_allow == 0
    assert "### Read-only slices" in out_allow


def test_ctx_code_explicit_empty_fields_keep_legacy_autofocus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(
        repo / ".ai/current-task.md",
        """\
# Task: Legacy Empty Fields

## Steps
- [ ] Шаг 1: Активный (`src/demo/active_mod.py`)
  - Edit:
  - Create:
  - Read:
  - Sig:
""",
    )
    rc, out, err = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc == 0
    assert "[explicit]" not in err
    assert "### Active step dependencies and symbols" in out
    assert "#### `src/demo/dep_mod.py` (1-hop)" in out
    assert "### Read-only slices" not in out


def test_ctx_code_explicit_all_invalid_fails_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_py_repo(tmp_path)
    _write(
        repo / ".ai/current-task.md",
        """\
# Task: Invalid Explicit

## Steps
- [ ] Шаг 1: Невалидный явный контекст (`src/demo/active_mod.py`)
  - Edit: `src/demo/does_not_exist.py`
  - Create: `src/demo/active_mod.py`
""",
    )
    rc, out, err = _run_ctx(monkeypatch, capsys, repo, ["code", "--stdout"])
    assert rc == 1
    assert out == ""
    assert "does_not_exist.py" in err
    assert "already exists" in err
    assert "[explicit]" in err
    assert "не осталось валидных файлов или срезов контекста" in err
