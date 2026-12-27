from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.commands import ctx
from ai_kit.commands.ctx import PLAN_WRITE_EXAMPLE, builtin_prompt
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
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
    content = _extract_write_content(PLAN_WRITE_EXAMPLE)
    assert "- [ ] Шаг 1:" in content
    assert "- [ ] Шаг 2:" in content
    assert "1–3 файла" in content
    assert "`путь/к/файлу`" in content
    assert "`key_symbol`" in content

    plan = parse_task_plan(content)
    assert plan.has_checklist is True
    assert plan.is_completed is False
    assert plan.total_steps == 2
    assert plan.completed_steps == 0
    assert plan.goal
    assert plan.constraints
    assert plan.active_step is not None
    assert plan.active_step.index == 1
    assert "Шаг 1:" in plan.active_step.title
    assert plan.active_step.body


@pytest.mark.parametrize("stack", ["python", "android", "generic"])
@pytest.mark.parametrize("fast", [False, True])
def test_plan_prompt_requires_atomic_checklist_steps(stack: str, fast: bool) -> None:
    prompt = builtin_prompt("plan", stack, fast=fast)  # type: ignore[arg-type]
    assert PLAN_WRITE_EXAMPLE in prompt
    assert "checklist steps" in prompt
    assert "1–3 files" in prompt
    assert "explicit file paths" in prompt
    assert "key symbols" in prompt
    assert "Respond to the user in Russian" in prompt
    assert "tests/" in prompt
    assert f"{PLAN_WRITE_EXAMPLE}\n\n{PROTOCOL_REQUEST_INSTRUCTIONS}" in prompt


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

    # Key constraints appear at both edges of the prompt.
    lines = [ln for ln in prompt.splitlines() if ln.strip()]
    head = "\n".join(lines[:4]).lower()
    tail = lines[-1].lower()
    for edge in (head, tail):
        assert "one active step" in edge
        assert "unrelated files" in edge
        assert "reuse existing helpers" in edge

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

    # Packs active file + paired test, NOT completed or future files.
    assert "## File: src/demo/active_mod.py" in out
    assert "## File: tests/test_active_mod.py" in out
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

    # Section ordering: prompt -> metadata -> code -> deps -> new -> active step -> request.
    idx_prompt = out.index(PROMPT_OUTPUT_MARKER)
    idx_meta = out.index("### Project metadata")
    idx_code = out.index("## File: src/demo/active_mod.py")
    idx_deps = out.index("### Active step dependencies and symbols")
    idx_new = out.index("### New files for this step (WRITE)")
    idx_task = out.index("### Current task (.ai/current-task.md)")
    idx_req = out.index("### User request\nСделай шаг")
    assert idx_prompt < idx_meta < idx_code < idx_deps < idx_new < idx_task < idx_req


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
