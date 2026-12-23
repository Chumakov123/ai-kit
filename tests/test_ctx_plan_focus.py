from __future__ import annotations

import pytest

from ai_kit.commands.ctx import PLAN_WRITE_EXAMPLE, builtin_prompt
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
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
    assert "шаги-чеклист" in prompt
    assert "1–3 файла" in prompt
    assert "явные пути файлов" in prompt
    assert "ключевые символы" in prompt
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

    # Key constraints appear at both edges of the prompt.
    lines = [ln for ln in prompt.splitlines() if ln.strip()]
    head = "\n".join(lines[:4]).lower()
    tail = lines[-1].lower()
    for edge in (head, tail):
        assert "один активный шаг" in edge
        assert "посторонних файлов" in edge or "посторонние файлы" in edge
        assert "переиспользуй существующие хелперы" in edge

    # No Self-Refine instructions without running tests.
    lower = prompt.lower()
    assert "self-refine" not in lower
    assert "перечитай свой патч" not in lower
    assert "проверь свой ответ" not in lower
