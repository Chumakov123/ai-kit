from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

AUTO_DIFF_MODES = frozenset({"review", "commit", "agent", "off"})


@dataclass(slots=True)
class RunConfig:
    backend: str = ""
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    timeout_sec: int = 120
    max_turns: int = 8
    max_total_turns: int | None = None
    cli_cmd: str = ""
    verify: bool = True
    full_verify: bool = False
    verify_two_tier: bool = True
    verify_cmd: str | None = None
    verify_cmds: list[str] = field(default_factory=list)
    context_gc: bool = True
    context_keep_turns: int = 3
    context_gc_trigger_tokens: int | None = None
    context_gc_min_saved_tokens: int = 1000
    context_rebuild_turns: int | None = None


@dataclass(slots=True)
class AiKitConfig:
    max_tokens: int = 24000
    max_tokens_ctx: int = 28000
    max_req_tokens: int | None = None
    extra_packages: list[str] = field(default_factory=list)
    ignore_rules: list[str] = field(default_factory=list)
    extra_excludes: list[str] = field(default_factory=list)
    verify_cmd: str | None = None
    verify_cmds: list[str] = field(default_factory=list)
    verify_two_tier: bool = True
    auto_diff: str = ""
    run: RunConfig = field(default_factory=RunConfig)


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


def _parse_non_empty_str(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _parse_str_list(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    items = [item for raw in value if (item := _parse_non_empty_str(raw)) is not None]
    return items or None


def _parse_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _parse_auto_diff(value: object) -> str | None:
    if isinstance(value, bool):
        return "review" if value else "off"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in AUTO_DIFF_MODES:
            return norm
    return None


def _merge_run_strings(run_cfg: RunConfig, data: dict[str, object]) -> None:
    if (backend := _parse_non_empty_str(data.get("backend"))) is not None:
        run_cfg.backend = backend.lower()
    if (model := _parse_non_empty_str(data.get("model"))) is not None:
        run_cfg.model = model
    if (base_url := _parse_non_empty_str(data.get("base_url"))) is not None:
        run_cfg.base_url = base_url
    if (api_key_env := _parse_non_empty_str(data.get("api_key_env"))) is not None:
        run_cfg.api_key_env = api_key_env
    if (cli_cmd := _parse_non_empty_str(data.get("cli_cmd"))) is not None:
        run_cfg.cli_cmd = cli_cmd
    if (verify_cmd := _parse_non_empty_str(data.get("verify_cmd"))) is not None:
        run_cfg.verify_cmd = verify_cmd


def _merge_run_context(run_cfg: RunConfig, data: dict[str, object]) -> None:
    if (context_gc := _parse_bool(data.get("context_gc"))) is not None:
        run_cfg.context_gc = context_gc
    if (context_keep_turns := _parse_positive_int(data.get("context_keep_turns"))) is not None:
        run_cfg.context_keep_turns = context_keep_turns
    if (trigger_tokens := _parse_positive_int(data.get("context_gc_trigger_tokens"))) is not None:
        run_cfg.context_gc_trigger_tokens = trigger_tokens
    if (min_saved := _parse_positive_int(data.get("context_gc_min_saved_tokens"))) is not None:
        run_cfg.context_gc_min_saved_tokens = min_saved
    if (rebuild_turns := _parse_positive_int(data.get("context_rebuild_turns"))) is not None:
        run_cfg.context_rebuild_turns = rebuild_turns


def _merge_run_config(run_cfg: RunConfig, data: dict[str, object]) -> None:
    _merge_run_strings(run_cfg, data)
    _merge_run_context(run_cfg, data)
    if (timeout_sec := _parse_positive_int(data.get("timeout_sec"))) is not None:
        run_cfg.timeout_sec = timeout_sec
    if (max_turns := _parse_positive_int(data.get("max_turns"))) is not None:
        run_cfg.max_turns = max_turns
    if (max_total_turns := _parse_positive_int(data.get("max_total_turns"))) is not None:
        run_cfg.max_total_turns = max_total_turns
    if (verify := _parse_bool(data.get("verify"))) is not None:
        run_cfg.verify = verify
    if (full_verify := _parse_bool(data.get("full_verify"))) is not None:
        run_cfg.full_verify = full_verify
    if (verify_two_tier := _parse_bool(data.get("verify_two_tier"))) is not None:
        run_cfg.verify_two_tier = verify_two_tier
    if (verify_cmds := _parse_str_list(data.get("verify_cmds"))) is not None:
        run_cfg.verify_cmds = verify_cmds
    elif _parse_non_empty_str(data.get("verify_cmd")) is not None:
        run_cfg.verify_cmds = []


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
    verify_cmd = _parse_non_empty_str(data.get("verify_cmd"))
    verify_cmds = _parse_str_list(data.get("verify_cmds"))
    if verify_cmd is not None:
        cfg.verify_cmd = verify_cmd
    if verify_cmds is not None:
        cfg.verify_cmds = verify_cmds
    elif verify_cmd is not None:
        cfg.verify_cmds = []
    if (verify_two_tier := _parse_bool(data.get("verify_two_tier"))) is not None:
        cfg.verify_two_tier = verify_two_tier
    if (auto_diff := _parse_auto_diff(data.get("auto_diff"))) is not None:
        cfg.auto_diff = auto_diff
    run_data = data.get("run")
    if isinstance(run_data, dict):
        _merge_run_config(cfg.run, run_data)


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