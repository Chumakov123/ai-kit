from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

AUTO_DIFF_MODES = frozenset({"review", "commit", "agent", "off"})


@dataclass(slots=True)
class AiKitConfig:
    max_tokens: int = 24000
    max_tokens_ctx: int = 28000
    extra_packages: list[str] = field(default_factory=list)
    ignore_rules: list[str] = field(default_factory=list)
    extra_excludes: list[str] = field(default_factory=list)
    verify_cmd: str | None = None
    auto_diff: str = ""


def _read_toml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}


def load_config(repo_root: Path | None = None) -> AiKitConfig:
    cfg = AiKitConfig()
    sources = [Path.home() / ".config" / "ai-kit" / "config.toml"]
    if repo_root is not None:
        sources.append(repo_root / ".ai" / "config.toml")

    for src in sources:
        data = _read_toml(src)
        if not data:
            continue
        max_tokens = data.get("max_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
            cfg.max_tokens = max_tokens
        max_tokens_ctx = data.get("max_tokens_ctx")
        if (
            isinstance(max_tokens_ctx, int)
            and not isinstance(max_tokens_ctx, bool)
            and max_tokens_ctx > 0
        ):
            cfg.max_tokens_ctx = max_tokens_ctx
        if isinstance(data.get("extra_packages"), list):
            cfg.extra_packages.extend(str(x) for x in data["extra_packages"])
        if isinstance(data.get("ignore_rules"), list):
            cfg.ignore_rules.extend(str(x) for x in data["ignore_rules"])
        if isinstance(data.get("extra_excludes"), list):
            cfg.extra_excludes.extend(str(x) for x in data["extra_excludes"])
        if isinstance(data.get("verify_cmd"), str) and data["verify_cmd"].strip():
            cfg.verify_cmd = data["verify_cmd"].strip()
        auto_diff = data.get("auto_diff")
        if isinstance(auto_diff, bool):
            cfg.auto_diff = "review" if auto_diff else "off"
        elif isinstance(auto_diff, str):
            norm_diff = auto_diff.strip().lower()
            if norm_diff in AUTO_DIFF_MODES:
                cfg.auto_diff = norm_diff

    cfg.extra_packages = list(dict.fromkeys(cfg.extra_packages))
    cfg.ignore_rules = list(dict.fromkeys(cfg.ignore_rules))
    cfg.extra_excludes = list(dict.fromkeys(cfg.extra_excludes))
    return cfg


def read_current_task(
    repo_root: Path,
    *,
    max_lines: int | None = None,
    errors: str = "ignore",
    include_completed: bool = False,
) -> str:
    task_file = repo_root / ".ai" / "current-task.md"
    if not task_file.is_file():
        return ""
    try:
        text = task_file.read_text(encoding="utf-8", errors=errors)
    except OSError:
        return ""
    if not text.lstrip("\ufeff").strip():
        return ""
    if not include_completed:
        from ai_kit.core.task_plan import parse_task_plan

        if parse_task_plan(text).is_completed:
            return ""
    if max_lines is not None:
        text = "\n".join(text.splitlines()[:max_lines])
    return text.strip()