from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest

from ai_kit.core.config import read_current_task
from ai_kit.core.task_plan import (
    MAP_FILE_REL,
    ReadSpec,
    archive_plan,
    clear_context_map,
    extract_step_paths,
    load_context_map,
    load_task_plan,
    mark_plan_step_done,
    mark_step_done,
    parse_task_plan,
    render_active_step,
)


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_symlink(link: Path, target: Path) -> bool:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        return False
    return True


def test_empty_and_missing_plan_are_quiet(tmp_path: Path) -> None:
    empty = parse_task_plan("")
    assert not empty.has_checklist
    assert not empty.is_completed
    assert empty.active_step is None
    assert render_active_step(empty) == ""

    ws = parse_task_plan("   \r\n\t\n")
    assert not ws.has_checklist
    assert not ws.is_completed
    assert render_active_step(ws) == ""

    assert load_task_plan(tmp_path) is None
    assert mark_plan_step_done(tmp_path) is None
    assert archive_plan(tmp_path) is None

    _write_bytes(tmp_path / ".ai" / "current-task.md", b"   \n")
    assert load_task_plan(tmp_path) is None


def test_legacy_plan_without_checklist(tmp_path: Path) -> None:
    text = "# Задача: Старый план\n\n## Цель\nСделать фичу.\n\n1. Первый пункт\n2. Второй пункт\n"
    plan = parse_task_plan(text)
    assert not plan.has_checklist
    assert not plan.is_completed
    assert plan.total_steps == 0
    assert plan.active_step is None
    assert render_active_step(plan) == text.strip()
    assert mark_step_done(text) == text

    _write_bytes(tmp_path / ".ai" / "current-task.md", text.encode("utf-8"))
    assert mark_plan_step_done(tmp_path) is None


def test_parse_checklist_with_indented_body_and_code_fences() -> None:
    text = (
        "# Задача: План\n"
        "\n"
        "## Цель\n"
        "Автоматизировать цикл.\n"
        "\n"
        "## Ограничения и edge-cases\n"
        "- Pure Python stdlib.\n"
        "- Без новых зависимостей.\n"
        "\n"
        "Пример в коде:\n"
        "```markdown\n"
        "- [ ] Фейковый шаг внутри блока кода\n"
        "```\n"
        "\n"
        "## Шаги (вертикальные срезы)\n"
        "- [x] Шаг 1: Подготовка\n"
        "  - деталь 1\n"
        "- [ ] Шаг 2: Реализация\n"
        "  Первая строка тела\n"
        "\n"
        "  ```python\n"
        "  x = 1\n"
        "  ```\n"
        "  - [ ] подпункт внутри шага 2\n"
        "* [X] Шаг 3: Проверка\n"
        "- [ ] Шаг 4: Финал\n"
        "\n"
        "## Примечания\n"
        "Не должно попасть в тело шага 4.\n"
    )
    plan = parse_task_plan(text)
    assert plan.has_checklist
    assert not plan.is_completed
    assert plan.total_steps == 4
    assert plan.completed_steps == 2
    assert plan.title == "Задача: План"
    assert plan.goal == "Автоматизировать цикл."
    assert "- Pure Python stdlib." in plan.constraints
    assert "- Без новых зависимостей." in plan.constraints

    active = plan.active_step
    assert active is not None
    assert active.index == 2
    assert active.title == "Шаг 2: Реализация"
    assert "Первая строка тела" in active.body
    assert "x = 1" in active.body
    assert "подпункт внутри шага 2" in active.body
    assert "Примечания" not in plan.steps[3].body


def test_completed_plan_is_ignored_in_render() -> None:
    text = "## Шаги\n- [x] Шаг 1\n- [X] Шаг 2\n"
    plan = parse_task_plan(text)
    assert plan.has_checklist
    assert plan.is_completed
    assert plan.active_step is None
    assert render_active_step(plan) == ""


def test_render_active_step_omits_completed_and_future_steps() -> None:
    text = (
        "# Задача: Тест\n\n"
        "## Цель\nКраткая цель.\n\n"
        "## Ограничения и edge-cases\n- Без внешних CLI.\n\n"
        "## Шаги\n"
        "- [x] Шаг 1: Секрет первого шага\n"
        "- [ ] Шаг 2: Активная работа\n"
        "  Деталь второго шага\n"
        "- [ ] Шаг 3: Будущая работа\n"
    )
    rendered = render_active_step(parse_task_plan(text))
    assert "# Задача: Тест" in rendered
    assert "## Goal\nКраткая цель." in rendered
    assert "## Constraints\n- Без внешних CLI." in rendered
    assert "## Progress\nStep 2 of 3" in rendered
    assert "## Active step\n- [ ] Шаг 2: Активная работа" in rendered
    assert "Деталь второго шага" in rendered
    assert "Секрет первого шага" not in rendered
    assert "Будущая работа" not in rendered


def test_render_active_step_clips_when_limits_provided() -> None:
    text = (
        "## Цель\n" + ("строка цели\n" * 10) + "\n"
        "## Ограничения\n" + ("ограничение\n" * 10) + "\n"
        "## Шаги\n- [ ] Шаг 1\n"
    )
    rendered = render_active_step(
        parse_task_plan(text),
        max_goal_chars=30,
        max_constraints_chars=30,
    )
    assert "..." in rendered
    assert "Step 1 of 1" in rendered


def test_render_active_step_reports_out_of_order_completion() -> None:
    text = "## Шаги\n- [ ] Шаг 1\n- [x] Шаг 2\n- [ ] Шаг 3\n"
    rendered = render_active_step(parse_task_plan(text))
    assert "Step 1 of 3 (completed: 1/3)" in rendered


def test_mark_step_done_preserves_crlf_lf_and_mixed_eols(tmp_path: Path) -> None:
    crlf_text = "## Шаги\r\n- [ ] Шаг 1: один\r\n- [ ] Шаг 2: два\r\n"
    updated_crlf = mark_step_done(crlf_text)
    assert updated_crlf == "## Шаги\r\n- [x] Шаг 1: один\r\n- [ ] Шаг 2: два\r\n"

    mixed = "## Шаги\r\n- [ ] Шаг 1\n  тело\r\n- [ ] Шаг 2"
    updated_mixed = mark_step_done(mixed, step_index=2)
    assert updated_mixed == "## Шаги\r\n- [ ] Шаг 1\n  тело\r\n- [x] Шаг 2"

    # Already checked / out of range -> no-op
    assert mark_step_done(updated_mixed, step_index=2) == updated_mixed
    assert mark_step_done(updated_mixed, step_index=99) == updated_mixed

    task_file = _write_bytes(tmp_path / ".ai" / "current-task.md", crlf_text.encode("utf-8"))
    marked = mark_plan_step_done(tmp_path)
    assert marked is not None
    assert marked.index == 1
    assert task_file.read_bytes() == (
        "## Шаги\r\n- [x] Шаг 1: один\r\n- [ ] Шаг 2: два\r\n".encode()
    )


def test_load_and_mark_handle_invalid_utf8_with_replace(tmp_path: Path) -> None:
    raw = b"## \xd0\xa8\xd0\xb0\xd0\xb3\xd0\xb8\r\n- [ ] bad \xff byte\r\n"
    task_file = _write_bytes(tmp_path / ".ai" / "current-task.md", raw)
    plan = load_task_plan(tmp_path)
    assert plan is not None
    assert "\ufffd" in plan.raw_text
    assert plan.has_checklist

    marked = mark_plan_step_done(tmp_path)
    assert marked is not None
    saved = task_file.read_bytes().decode("utf-8")
    assert "- [x] bad \ufffd byte\r\n" in saved


def test_extract_step_paths_existing_missing_and_security(tmp_path: Path) -> None:
    _write_bytes(tmp_path / "src" / "app.py", b"print('hi')\n")
    _write_bytes(tmp_path / "tests" / "test_app.py", b"def test_ok(): pass\n")
    _write_bytes(tmp_path / "README.md", b"# Repo\n")
    _write_bytes(tmp_path / "docs" / "my notes.md", b"notes\n")
    _write_bytes(tmp_path / ".env", b"SECRET=1\n")
    _write_bytes(tmp_path / ".git" / "config", b"[core]\n")
    _write_bytes(tmp_path / "ignored" / "skip.py", b"# skip\n")
    (tmp_path / "empty_dir").mkdir()

    outside = tmp_path.parent / f"{tmp_path.name}_outside.py"
    _write_bytes(outside, b"secret\n")
    sym_file = tmp_path / "src" / "link.py"
    has_symlink = _make_symlink(sym_file, outside)

    step_text = (
        "- [ ] Обновить `src\\app.py:10-20`, `./tests/test_app.py:5`, "
        "[readme](README.md#top) и `docs/my notes.md`.\n"
        "  Проверить `pytest -q tests/test_app.py`.\n"
        "  Создать `src/core/new_mod.py` и `helper.py`.\n"
        "  Игнорировать: https://example.com/a/b.py, http://x.test/c.py, "
        "mailto:a@b.com, git@github.com:org/repo.git, "
        "../outside.py, src/../../etc/passwd, /etc/passwd, C:\\Windows\\win.ini, "
        ".env, .git/config, ignored/skip.py, src/link.py, empty_dir, "
        ".ai/archive/<YYYYMMDD-HHMMSS>.md, tests/test_*.py, self.steps, 3.11.\n"
        "  Повтор `src/app.py` и `src/core/new_mod.py`.\n"
    )
    res = extract_step_paths(step_text, tmp_path, ignore_pattern="ignored/**")

    assert res.existing == (
        "src/app.py",
        "tests/test_app.py",
        "README.md",
        "docs/my notes.md",
    )
    assert res.missing == (
        "src/core/new_mod.py",
        "helper.py",
    )
    if has_symlink:
        assert "src/link.py" not in res.existing
        assert "src/link.py" not in res.missing
    if outside.exists():
        outside.unlink()


def test_archive_plan_moves_and_avoids_collisions(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 11, 26, 0)
    task_file = tmp_path / ".ai" / "current-task.md"

    first_bytes = b"- [x] \xd0\xa8\xd0\xb0\xd0\xb3 1\r\n"
    _write_bytes(task_file, first_bytes)
    arch1 = archive_plan(tmp_path, now=now)
    assert arch1 == tmp_path / ".ai" / "archive" / "20261223-112600.md"
    assert arch1.read_bytes() == first_bytes
    assert not task_file.exists()

    second_bytes = b"- [x] second\n"
    _write_bytes(task_file, second_bytes)
    arch2 = archive_plan(tmp_path, now=now)
    assert arch2 == tmp_path / ".ai" / "archive" / "20261223-112600-2.md"
    assert arch2.read_bytes() == second_bytes
    assert arch1.read_bytes() == first_bytes

    third_bytes = b"- [x] third\n"
    _write_bytes(task_file, third_bytes)
    arch3 = archive_plan(tmp_path, now=now)
    assert arch3 == tmp_path / ".ai" / "archive" / "20261223-112600-3.md"
    assert arch3.read_bytes() == third_bytes


def test_symlink_task_file_is_rejected(tmp_path: Path) -> None:
    target = _write_bytes(tmp_path / "other.md", "- [ ] Шаг 1\n".encode())
    link = tmp_path / ".ai" / "current-task.md"
    if not _make_symlink(link, target):
        pytest.skip("symlinks are not supported in this environment")

    assert load_task_plan(tmp_path) is None
    assert mark_plan_step_done(tmp_path) is None
    assert archive_plan(tmp_path) is None
    assert target.exists()


def test_utf8_bom_heading_checkbox_and_preserve(tmp_path: Path) -> None:
    text = "\ufeff# Задача: BOM\r\n- [ ] Шаг 1\r\n- [ ] Шаг 2\r\n"
    plan = parse_task_plan(text)
    assert plan.title == "Задача: BOM"
    assert plan.total_steps == 2

    bom_first = "\ufeff- [ ] Шаг 1\r\n- [ ] Шаг 2\r\n"
    parsed_first = parse_task_plan(bom_first)
    assert parsed_first.has_checklist
    assert parsed_first.total_steps == 2
    assert mark_step_done(bom_first) == "\ufeff- [x] Шаг 1\r\n- [ ] Шаг 2\r\n"

    bom_blank = "\ufeff   \r\n"
    assert not parse_task_plan(bom_blank).has_checklist
    assert render_active_step(parse_task_plan(bom_blank)) == ""
    _write_bytes(tmp_path / ".ai" / "current-task.md", bom_blank.encode("utf-8"))
    assert load_task_plan(tmp_path) is None


def test_extract_step_paths_ignores_links_in_backticks_and_oserror(tmp_path: Path) -> None:
    _write_bytes(tmp_path / "src" / "app.py", b"print('hi')\n")
    long_token = "a/" + ("x" * 300) + ".py"
    step_text = (
        "- [ ] Не трогать `[doc](docs/fake.md)` и обновить `routes/[id](modal)/page.ts`, "
        f"[app](src/app.py#top), {long_token}.\n"
    )
    res = extract_step_paths(step_text, tmp_path)
    assert res.existing == ("src/app.py",)
    assert "docs/fake.md" not in res.missing
    assert "docs/fake.md" not in res.existing
    assert "routes/[id](modal)/page.ts" in res.missing


def test_archive_plan_returns_none_when_open_and_unlink_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_file = _write_bytes(tmp_path / ".ai" / "current-task.md", b"- [x] done\n")
    real_open = Path.open

    def fake_open(self: Path, mode: str = "r", *args, **kwargs):
        if mode == "xb":
            raise PermissionError("denied")
        return real_open(self, mode, *args, **kwargs)

    def fake_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "open", fake_open)
    monkeypatch.setattr(Path, "unlink", fake_unlink)

    assert archive_plan(tmp_path) is None
    assert task_file.exists()


def test_read_current_task_ignores_completed_plan(tmp_path: Path) -> None:
    task_file = tmp_path / ".ai" / "current-task.md"
    assert read_current_task(tmp_path) == ""

    _write_bytes(task_file, "\ufeff   \r\n".encode("utf-8"))
    assert read_current_task(tmp_path) == ""

    completed = (
        "# Задача: Готово\n"
        "\n"
        "## Цель\n"
        "Все шаги выполнены.\n"
        "\n"
        "```markdown\n"
        "- [ ] Фейковый шаг в коде\n"
        "```\n"
        "\n"
        "## Шаги\n"
        "- [x] Шаг 1\n"
        "- [X] Шаг 2\n"
    )
    _write_bytes(task_file, completed.encode("utf-8"))
    # Default ignores completed plan even when max_lines hides the checkboxes
    # (matches consumers: ctx.py, diff.py with max_lines=15, test.py with max_lines=40).
    assert read_current_task(tmp_path) == ""
    assert read_current_task(tmp_path, max_lines=2) == ""
    assert read_current_task(tmp_path, max_lines=15) == ""
    assert read_current_task(tmp_path, max_lines=40) == ""
    assert read_current_task(tmp_path, errors="replace") == ""
    assert read_current_task(tmp_path, include_completed=True) == completed.strip()
    assert read_current_task(tmp_path, max_lines=3, include_completed=True) == (
        "# Задача: Готово\n\n## Цель"
    )

    _write_bytes(task_file, "\ufeff- [x] Шаг 1\r\n".encode("utf-8"))
    assert read_current_task(tmp_path) == ""
    assert "- [x] Шаг 1" in read_current_task(tmp_path, include_completed=True)

    active = "# Задача: В работе\n- [x] Шаг 1\n- [ ] Шаг 2\n"
    _write_bytes(task_file, active.encode("utf-8"))
    assert read_current_task(tmp_path) == active.strip()
    assert read_current_task(tmp_path, max_lines=2) == "# Задача: В работе\n- [x] Шаг 1"

    legacy = "# Задача: Старый формат\n1. Первый пункт\n2. Второй пункт\n"
    _write_bytes(task_file, legacy.encode("utf-8"))
    assert read_current_task(tmp_path) == legacy.strip()

    _write_bytes(task_file, b"- [x] bad \xff byte\n")
    assert read_current_task(tmp_path, errors="ignore") == ""
    assert read_current_task(tmp_path, errors="replace") == ""

    _write_bytes(task_file, b"- [ ] bad \xff byte\n")
    assert read_current_task(tmp_path, errors="ignore") == "- [ ] bad  byte"
    assert read_current_task(tmp_path, errors="replace") == "- [ ] bad \ufffd byte"


def test_read_current_task_completed_plan_does_not_leak_to_ctx_lazy_paths(
    tmp_path: Path,
) -> None:
    from ai_kit.core.ctx_builder import infer_lazy_paths

    no_git = lambda *args, **kwargs: ""
    _write_bytes(tmp_path / "src" / "stale.py", b"x = 1\n")

    task_file = tmp_path / ".ai" / "current-task.md"
    _write_bytes(
        task_file,
        "# Задача: Завершено\n- [x] Обновить `src/stale.py`\n".encode(),
    )
    paths_done, source_done = infer_lazy_paths(tmp_path, "", git_runner=no_git)
    assert "current-task.md" not in source_done
    assert "src/stale.py" not in paths_done

    _write_bytes(
        task_file,
        "# Задача: Активно\n- [ ] Обновить `src/stale.py`\n".encode(),
    )
    paths_active, source_active = infer_lazy_paths(tmp_path, "", git_runner=no_git)
    assert "current-task.md" in source_active
    assert "src/stale.py" in paths_active


def test_parse_fences_headings_tabs_and_indented_root_steps() -> None:
    text = (
        "# Первый заголовок\n"
        "\n"
        "## Цель\n"
        "Первая часть цели.\n"
        "\n"
        "## Описание\n"
        "Вторая часть цели.\n"
        "\n"
        "# Игнорируемый второй H1\n"
        "\n"
        "~~~markdown\n"
        "# Фейковый H1 в тильдах\n"
        "## Ограничения\n"
        "- [ ] Фейковый шаг в тильдах\n"
        "~~~ trailing\n"
        "~~~\n"
        "\n"
        "````text\n"
        "```\n"
        "- [ ] Не закрыто коротким забором\n"
        "````\n"
        "\n"
        "```lang`with_backtick\n"
        "  - [ ] Шаг 1 после невалидного забора\n"
        "\tВнутри табом\n"
        "\n"
        "    ```py\n"
        "\n"
        "    pass\n"
        "    ```\n"
        "\n"
        "  - [ ] Шаг 2 на базовом отступе\n"
        "\t  - [ ] Вложенный подшаг\n"
    )
    plan = parse_task_plan(text)
    assert plan.title == "Первый заголовок"
    assert plan.goal == "Первая часть цели.\n\nВторая часть цели."
    assert plan.constraints == ""
    assert plan.total_steps == 2
    assert plan.steps[0].indent == 2
    assert "\tВнутри табом" in plan.steps[0].body
    assert "    ```py\n\n    pass" in plan.steps[0].body
    assert plan.steps[1].title == "Шаг 2 на базовом отступе"
    assert "Вложенный подшаг" in plan.steps[1].body


def test_load_and_mark_task_file_override_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = _write_bytes(tmp_path / "custom-task.md", "- [ ] Шаг 1\n- [ ] Шаг 2\n".encode())
    plan = load_task_plan(tmp_path, task_file=custom)
    assert plan is not None
    assert plan.total_steps == 2

    marked = mark_plan_step_done(tmp_path, step_index=2, task_file=custom)
    assert marked is not None
    assert marked.index == 2
    assert mark_plan_step_done(tmp_path, step_index=2, task_file=custom) is None
    assert mark_plan_step_done(tmp_path, step_index=99, task_file=custom) is None

    sym = tmp_path / "sym-task.md"
    if _make_symlink(sym, custom):
        assert load_task_plan(tmp_path, task_file=sym) is None
        assert mark_plan_step_done(tmp_path, task_file=sym) is None

    real_read = Path.read_bytes
    real_write = Path.write_bytes

    def fail_read(self: Path) -> bytes:
        if self == custom:
            raise PermissionError("read denied")
        return real_read(self)

    def fail_write(self: Path, data: bytes) -> int:
        if self == custom:
            raise PermissionError("write denied")
        return real_write(self, data)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    assert load_task_plan(tmp_path, task_file=custom) is None
    assert mark_plan_step_done(tmp_path, task_file=custom) is None

    monkeypatch.setattr(Path, "read_bytes", real_read)
    monkeypatch.setattr(Path, "write_bytes", fail_write)
    assert mark_plan_step_done(tmp_path, step_index=1, task_file=custom) is None


def test_render_active_step_clipping_edge_cases() -> None:
    text = (
        "## Цель\n"
        "аб\n" + ("длинная_строка_без_пробелов" * 3) + "\n\n"
        "## Ограничения\n"
        "кратко\n\n"
        "## Шаги\n"
        "- [ ] Шаг 1\n"
    )
    plan = parse_task_plan(text)
    unclipped = render_active_step(plan, max_goal_chars=0, max_constraints_chars=100)
    assert "..." not in unclipped

    clipped = render_active_step(plan, max_goal_chars=25)
    assert "..." in clipped
    assert "аб\nдлинная_строка_без_про\n..." in clipped


def test_archive_plan_overrides_and_error_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 23, 12, 0, 0)
    custom_task = _write_bytes(tmp_path / "custom.md", b"- [x] done\n")
    custom_archive = tmp_path / "custom-archive"

    # archive_dir symlink rejected
    sym_dir = tmp_path / "sym-archive"
    if _make_symlink(sym_dir, tmp_path):
        assert archive_plan(tmp_path, task_file=custom_task, archive_dir=sym_dir) is None

    # read_bytes OSError returns None without creating archive_dir
    real_read = Path.read_bytes

    def fail_read(self: Path) -> bytes:
        if self == custom_task:
            raise OSError("read error")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    assert archive_plan(tmp_path, task_file=custom_task, archive_dir=custom_archive) is None
    assert not custom_archive.exists()
    monkeypatch.setattr(Path, "read_bytes", real_read)

    # mkdir OSError returns None
    real_mkdir = Path.mkdir

    def fail_mkdir(self: Path, *args, **kwargs) -> None:
        if self == custom_archive:
            raise PermissionError("mkdir denied")
        real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    assert archive_plan(tmp_path, task_file=custom_task, archive_dir=custom_archive) is None
    monkeypatch.setattr(Path, "mkdir", real_mkdir)

    # write OSError after open("xb") removes newly created partial candidate
    real_open = Path.open

    class _FailWriteProxy:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def write(self, _data: bytes) -> int:
            raise OSError("disk full")

    def fail_write_open(self: Path, mode: str = "r", *args, **kwargs):
        fh = real_open(self, mode, *args, **kwargs)
        if mode == "xb":
            return _FailWriteProxy(fh)
        return fh

    monkeypatch.setattr(Path, "open", fail_write_open)
    assert (
        archive_plan(tmp_path, now=now, task_file=custom_task, archive_dir=custom_archive)
        is None
    )
    assert not (custom_archive / "20261223-120000.md").exists()
    assert custom_task.exists()
    monkeypatch.setattr(Path, "open", real_open)

    # unlink OSError after successful write still returns dest_path
    def fail_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == custom_task:
            raise PermissionError("unlink denied")

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    archived = archive_plan(tmp_path, now=now, task_file=custom_task, archive_dir=custom_archive)
    assert archived == custom_archive / "20261223-120000.md"
    assert archived.read_bytes() == b"- [x] done\n"
    assert custom_task.exists()


def test_extract_step_paths_edge_cases(tmp_path: Path) -> None:
    _write_bytes(tmp_path / "src" / "app.py", b"print('ok')\n")

    empty = extract_step_paths("   \n", tmp_path)
    assert empty.existing == ()
    assert empty.missing == ()

    step_text = (
        "- [ ] Проверить ``, `   `, 'src/app.py', (\"src/app.py\"), :10, "
        "[empty](), [sec](#top), [web](https://example.com/a.py).\n"
        "  Создать `add src/new_dir/mod.custom`, игнорировать `src/bad.toolongext12`, "
        "`src/noext` и `standalone.unknownext`.\n"
    )
    res = extract_step_paths(step_text, tmp_path)
    assert res.existing == ("src/app.py",)
    assert res.missing == ("src/new_dir/mod.custom",)


def test_bilingual_task_plan_parsing_and_render() -> None:
    en_text = (
        "# Task: English plan\n"
        "\n"
        "## Goal\n"
        "Translate task headers.\n"
        "\n"
        "## Constraints\n"
        "- Stdlib only.\n"
        "\n"
        "## Steps\n"
        "- [x] Step 1: Prepare\n"
        "- [ ] Step 2: Implement\n"
        "  Details for step 2.\n"
        "- [ ] Step 3: Verify\n"
        "\n"
        "## Notes\n"
        "Not part of step 3.\n"
    )
    en_plan = parse_task_plan(en_text)
    assert en_plan.title == "Task: English plan"
    assert en_plan.goal == "Translate task headers."
    assert en_plan.constraints == "- Stdlib only."
    assert en_plan.total_steps == 3
    assert en_plan.completed_steps == 1
    assert en_plan.active_step is not None
    assert en_plan.active_step.index == 2
    assert en_plan.active_step.title == "Step 2: Implement"
    assert "Not part of step 3." not in en_plan.steps[2].body

    en_rendered = render_active_step(en_plan)
    assert en_rendered == (
        "# Task: English plan\n\n"
        "## Goal\nTranslate task headers.\n\n"
        "## Constraints\n- Stdlib only.\n\n"
        "## Progress\nStep 2 of 3\n\n"
        "## Active step\n- [ ] Step 2: Implement\n  Details for step 2."
    )
    assert mark_step_done(en_text) == en_text.replace("- [ ] Step 2:", "- [x] Step 2:")

    ru_text = (
        "# Задача: Русский план\n"
        "\n"
        "## Цель\n"
        "Поддержка русского шаблона.\n"
        "\n"
        "## Ограничения\n"
        "- Только stdlib.\n"
        "\n"
        "## Шаги\n"
        "- [x] Шаг 1: Подготовка\n"
        "- [ ] Шаг 2: Реализация\n"
    )
    ru_plan = parse_task_plan(ru_text)
    assert ru_plan.title == "Задача: Русский план"
    assert ru_plan.goal == "Поддержка русского шаблона."
    assert ru_plan.constraints == "- Только stdlib."
    assert ru_plan.total_steps == 2
    assert ru_plan.active_step is not None
    assert ru_plan.active_step.title == "Шаг 2: Реализация"

    ru_rendered = render_active_step(ru_plan)
    assert ru_rendered == (
        "# Задача: Русский план\n\n"
        "## Goal\nПоддержка русского шаблона.\n\n"
        "## Constraints\n- Только stdlib.\n\n"
        "## Progress\nStep 2 of 2\n\n"
        "## Active step\n- [ ] Шаг 2: Реализация"
    )


def test_load_and_clear_context_map_basics_and_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    map_path = tmp_path / MAP_FILE_REL
    assert load_context_map(tmp_path) is None
    assert clear_context_map(tmp_path) is False

    for empty_data in (b"", b"   \r\n\t\n", "\ufeff  \r\n".encode("utf-8")):
        _write_bytes(map_path, empty_data)
        assert load_context_map(tmp_path) is None

    _write_bytes(map_path, b"# Map\r\n- bad \xff byte\r\n")
    loaded = load_context_map(tmp_path)
    assert loaded == "# Map\r\n- bad \ufffd byte\r\n"

    assert clear_context_map(tmp_path) is True
    assert not map_path.exists()
    assert clear_context_map(tmp_path) is False

    map_path.mkdir(parents=True)
    assert load_context_map(tmp_path) is None
    assert clear_context_map(tmp_path) is False
    assert map_path.is_dir()

    custom_map = _write_bytes(tmp_path / "custom-map.md", b"# Custom\n")
    assert load_context_map(tmp_path, map_file=custom_map) == "# Custom\n"

    def fail_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == custom_map:
            raise PermissionError("denied")

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    assert clear_context_map(tmp_path, map_file=custom_map) is False
    assert custom_map.exists()

    monkeypatch.undo()
    assert clear_context_map(tmp_path, map_file=custom_map) is True
    assert not custom_map.exists()


def test_context_map_rejects_symlinks_and_outside_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside-map.md"
    _write_bytes(outside, b"# Secret\n")

    sym_map = repo / MAP_FILE_REL
    if not _make_symlink(sym_map, outside):
        pytest.skip("symlinks are not supported in this environment")

    assert load_context_map(repo) is None
    assert clear_context_map(repo) is False
    assert outside.exists()

    sym_override = repo / "override-link.md"
    _make_symlink(sym_override, outside)
    assert load_context_map(repo, map_file=sym_override) is None
    assert clear_context_map(repo, map_file=sym_override) is False
    assert outside.exists()

    repo_ai_link = tmp_path / "repo-ai-link"
    repo_ai_link.mkdir()
    outside_dir = tmp_path / "outside-ai"
    outside_map = _write_bytes(outside_dir / "current-map.md", b"# Outside dir\n")
    _make_symlink(repo_ai_link / ".ai", outside_dir)

    assert load_context_map(repo_ai_link) is None
    assert clear_context_map(repo_ai_link) is False
    assert outside_map.exists()


def test_archive_plan_context_map_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 27, 13, 35, 0)
    task_path = tmp_path / ".ai" / "current-task.md"
    map_path = tmp_path / MAP_FILE_REL

    # Default archive_plan removes repository map
    _write_bytes(task_path, b"- [x] done\n")
    _write_bytes(map_path, b"# Map\n")
    assert archive_plan(tmp_path, now=now) is not None
    assert not task_path.exists()
    assert not map_path.exists()

    # clear_map=False preserves repository map
    _write_bytes(task_path, b"- [x] done\n")
    _write_bytes(map_path, b"# Keep map\n")
    assert archive_plan(tmp_path, now=now, clear_map=False) is not None
    assert not task_path.exists()
    assert map_path.read_bytes() == b"# Keep map\n"

    # Override task_file without map_file preserves repository map
    custom_task = _write_bytes(tmp_path / "custom-task.md", b"- [x] custom\n")
    assert archive_plan(tmp_path, now=now, task_file=custom_task) is not None
    assert not custom_task.exists()
    assert map_path.read_bytes() == b"# Keep map\n"

    # Override task_file with explicit map_file clears only custom_map
    _write_bytes(custom_task, b"- [x] custom 2\n")
    custom_map = _write_bytes(tmp_path / "custom-map.md", b"# Custom map\n")
    assert (
        archive_plan(tmp_path, now=now, task_file=custom_task, map_file=custom_map)
        is not None
    )
    assert not custom_task.exists()
    assert not custom_map.exists()
    assert map_path.read_bytes() == b"# Keep map\n"

    # Failed archive leaves both task and map intact
    _write_bytes(task_path, b"- [x] failed\n")
    real_open = Path.open

    def fail_xb_open(self: Path, mode: str = "r", *args, **kwargs):
        if mode == "xb":
            raise PermissionError("denied")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_xb_open)
    assert archive_plan(tmp_path, now=now) is None
    assert task_path.exists()
    assert map_path.read_bytes() == b"# Keep map\n"


def test_bom_handling_in_context_map_and_extract_step_paths(tmp_path: Path) -> None:
    _write_bytes(tmp_path / "src" / "app.py", b"print('ok')\n")
    map_path = tmp_path / MAP_FILE_REL

    for bom_empty in ("\ufeff", "\ufeff   \r\n"):
        _write_bytes(map_path, bom_empty.encode("utf-8"))
        assert load_context_map(tmp_path) is None

        empty_paths = extract_step_paths(bom_empty, tmp_path)
        assert empty_paths.existing == ()
        assert empty_paths.missing == ()

    _write_bytes(map_path, "\ufeffsrc/app.py\r\n# Map\r\n".encode("utf-8"))
    loaded_map = load_context_map(tmp_path)
    assert loaded_map == "src/app.py\r\n# Map\r\n"

    first_line_paths = extract_step_paths("\ufeffsrc/app.py\r\nsrc/new_mod.py\r\n", tmp_path)
    assert first_line_paths.existing == ("src/app.py",)
    assert first_line_paths.missing == ("src/new_mod.py",)

    backtick_paths = extract_step_paths("\ufeff`src/app.py` и `docs/new_guide.md`\r\n", tmp_path)
    assert backtick_paths.existing == ("src/app.py",)
    assert backtick_paths.missing == ("docs/new_guide.md",)


def test_extract_step_paths_filters_matching_basenames_from_missing(tmp_path: Path) -> None:
    _write_bytes(tmp_path / "src" / "app.py", b"print('ok')\n")

    empty = extract_step_paths("", tmp_path)
    assert empty.existing == ()
    assert empty.missing == ()
    assert extract_step_paths("   \n", tmp_path) == empty

    step_text = "- [ ] Проверить `app.py`, `src/app.py`, `other/app.py` и `helper.py`.\n"
    res = extract_step_paths(step_text, tmp_path)
    assert res.existing == ("src/app.py",)
    assert res.missing == ("other/app.py", "helper.py")


def test_parse_explicit_context_all_fields_and_formats() -> None:
    text = (
        "# Task: Explicit context\n"
        "\n"
        "## Steps\n"
        "- [ ] Шаг 1: Все поля\n"
        "  - Edit: `src\\a.py`, ./src/b.py src/a.py\n"
        "  - **Create:** `src/new_mod.py`, `docs/my notes.md`\n"
        "  - **Read**: `src/mod.py::MyClass.method`, src/plain.py\n"
        "  - sig:\n"
        "    - `src/sig_a.py`\n"
        "    * src/sig_b.py\n"
        "    + `src/sig_a.py`\n"
        "  - Note: `src/ignored.py`\n"
        "    - `src/also_ignored.py`\n"
        "  Read:\n"
        "    - `src/other.py::helper`\n"
        "- [ ] Шаг 2: Legacy шаг\n"
        "  Обычное описание без полей.\n"
    )
    plan = parse_task_plan(text)
    assert plan.total_steps == 2

    step1, step2 = plan.steps
    assert step1.has_explicit_context
    assert step1.edit_paths == ("src/a.py", "src/b.py")
    assert step1.create_paths == ("src/new_mod.py", "docs/my notes.md")
    assert step1.read_specs == (
        ReadSpec(path="src/mod.py", symbol="MyClass.method"),
        ReadSpec(path="src/plain.py", symbol=""),
        ReadSpec(path="src/other.py", symbol="helper"),
    )
    assert step1.sig_paths == ("src/sig_a.py", "src/sig_b.py")

    assert not step2.has_explicit_context
    assert step2.edit_paths == ()
    assert step2.create_paths == ()
    assert step2.read_specs == ()
    assert step2.sig_paths == ()


def test_parse_explicit_context_empty_fences_crlf_bom_and_invalid_read() -> None:
    text = (
        "\ufeff- [ ] Шаг 1: Проверка edge-cases\r\n"
        "  - Edit:\r\n"
        "    ```markdown\r\n"
        "    - `src/fake_edit.py`\r\n"
        "    ```\r\n"
        "    - `src/real_edit.py`\r\n"
        "  - Create: ``   \r\n"
        "  - Read: ::NoPath, `  ::SpacePath`, src/a.py::, `src/a.py::   `, "
        "src/a.py::A::B, `src/a.py::A::`, src/a.py::::B, ../out.py::fn, "
        "/etc/passwd::root, https://example.com/a.py, `src/ok.py::Cls.run`\r\n"
        "  ~~~text\r\n"
        "  - Sig: `src/fake_sig.py`\r\n"
        "  - Edit: `src/fake_edit_2.py`\r\n"
        "  ~~~\r\n"
        "  - Sig:\r\n"
        "- [ ] Шаг 2: Только пустые поля\r\n"
        "  - Edit:\r\n"
        "  - Create:\r\n"
        "  - Read: ``\r\n"
        "  - Sig:   \r\n"
    )
    plan = parse_task_plan(text)
    assert plan.total_steps == 2

    step1, step2 = plan.steps
    assert step1.has_explicit_context
    assert step1.edit_paths == ("src/real_edit.py",)
    assert step1.create_paths == ()
    assert step1.read_specs == (ReadSpec(path="src/ok.py", symbol="Cls.run"),)
    assert step1.sig_paths == ()

    assert not step2.has_explicit_context
    assert step2.edit_paths == ()
    assert step2.create_paths == ()
    assert step2.read_specs == ()
    assert step2.sig_paths == ()
