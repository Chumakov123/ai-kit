from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

AUTO_DIFF_MODES = frozenset({"review", "commit", "agent", "off"})


@dataclass(slots=True)
class AiKitConfig:
    max_tokens: int = 24000
    max_tokens_ctx: int = 28000
    max_req_tokens: int | None = None
    extra_packages: list[str] = field(default_factory=list)
    ignore_rules: list[str] = field(default_factory=list)
    extra_excludes: list[str] = field(default_factory=list)
    verify_cmd: str | None = None
    auto_diff: str = ""


def _read_toml(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}


def _parse_positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _extend_str_list(target: list[str], raw: object) -> None:
    if isinstance(raw, list):
        target.extend(str(x) for x in raw)


def _parse_auto_diff(value: object) -> str | None:
    if isinstance(value, bool):
        return "review" if value else "off"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in AUTO_DIFF_MODES:
            return norm
    return None


def _merge_config_data(cfg: AiKitConfig, data: dict[str, object]) -> None:
    if (max_tokens := _parse_positive_int(data.get("max_tokens"))) is not None:
        cfg.max_tokens = max_tokens
    if (max_tokens_ctx := _parse_positive_int(data.get("max_tokens_ctx"))) is not None:
        cfg.max_tokens_ctx = max_tokens_ctx
    if (max_req_tokens := _parse_positive_int(data.get("max_req_tokens"))) is not None:
        cfg.max_req_tokens = max_req_tokens
    _extend_str_list(cfg.extra_packages, data.get("extra_packages"))
    _extend_str_list(cfg.ignore_rules, data.get("ignore_rules"))
    _extend_str_list(cfg.extra_excludes, data.get("extra_excludes"))
    verify_cmd = data.get("verify_cmd")
    if isinstance(verify_cmd, str) and verify_cmd.strip():
        cfg.verify_cmd = verify_cmd.strip()
    if (auto_diff := _parse_auto_diff(data.get("auto_diff"))) is not None:
        cfg.auto_diff = auto_diff


def load_config(repo_root: Path | None = None) -> AiKitConfig:
    cfg = AiKitConfig()
    sources = [Path.home() / ".config" / "ai-kit" / "config.toml"]
    if repo_root is not None:
        sources.append(repo_root / ".ai" / "config.toml")

    for src in sources:
        data = _read_toml(src)
        if data:
            _merge_config_data(cfg, data)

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