from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.core.foundation import config


def _write_toml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def test_run_config_defaults_and_slots() -> None:
    run_a = config.RunConfig()
    cfg_a = config.AiKitConfig()
    cfg_b = config.AiKitConfig()

    assert run_a.backend == ""
    assert run_a.model == ""
    assert run_a.base_url == ""
    assert run_a.api_key_env == ""
    assert run_a.timeout_sec == 120
    assert run_a.max_turns == 8
    assert run_a.max_total_turns is None
    assert run_a.cli_cmd == ""
    assert run_a.verify is True
    assert run_a.full_verify is False
    assert run_a.verify_two_tier is True
    assert run_a.verify_cmd is None
    assert run_a.verify_cmds == []
    assert run_a.context_gc is True
    assert run_a.context_keep_turns == 3
    assert run_a.context_gc_trigger_tokens is None
    assert run_a.context_gc_min_saved_tokens == 1000
    assert run_a.context_rebuild_turns is None

    run_a.verify_cmds.append("pytest")
    assert cfg_b.run.verify_cmds == []
    run_a.verify_cmds.clear()

    assert cfg_a.run == run_a
    assert cfg_a.run is not cfg_b.run

    with pytest.raises(AttributeError):
        run_a.unknown = 1  # type: ignore[attr-defined]


def test_load_config_run_missing_and_empty_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    assert config.load_config().run == config.RunConfig()
    assert config.load_config(repo).run == config.RunConfig()

    _write_toml(home / ".config" / "ai-kit" / "config.toml", "")
    _write_toml(repo / ".ai" / "config.toml", 'max_tokens = 12000\nverify_cmd = "pytest"\n')

    cfg = config.load_config(repo)
    assert cfg.max_tokens == 12000
    assert cfg.verify_cmd == "pytest"
    assert cfg.run == config.RunConfig()


def test_load_config_run_merges_global_and_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        'verify_cmd = "ruff check ."\n'
        "[run]\n"
        'backend = "  OpenAI "\n'
        'model = "gpt-4o-mini"\n'
        'base_url = "https://api.openai.com/v1"\n'
        'api_key_env = "OPENAI_API_KEY"\n'
        "timeout_sec = 90\n"
        "max_turns = 6\n"
        "max_total_turns = 24\n"
        'cli_cmd = "codex exec"\n'
        "verify = false\n"
        "full_verify = true\n"
        'verify_cmd = "pytest -q"\n',
    )
    _write_toml(
        repo / ".ai" / "config.toml",
        "[run]\r\n"
        'backend = "  ANTHROPIC  "\r\n'
        'model = "  claude-3-7-sonnet  "\r\n'
        "max_turns = 12\r\n"
        "verify = true\r\n"
        "full_verify = false\r\n"
        'verify_cmd = "  pytest tests/test_run_config.py  "\r\n',
    )

    cfg = config.load_config(repo)

    assert cfg.verify_cmd == "ruff check ."
    assert cfg.run == config.RunConfig(
        backend="anthropic",
        model="claude-3-7-sonnet",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        timeout_sec=90,
        max_turns=12,
        max_total_turns=24,
        cli_cmd="codex exec",
        verify=True,
        full_verify=False,
        verify_cmd="pytest tests/test_run_config.py",
    )


def test_load_config_run_ignores_invalid_values_and_raw_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "[run]\n"
        'backend = "openai"\n'
        'model = "gpt-4o"\n'
        'base_url = "https://example.test/v1"\n'
        'api_key_env = "LLM_API_KEY"\n'
        "timeout_sec = 45\n"
        "max_turns = 10\n"
        "max_total_turns = 30\n"
        'cli_cmd = "runner --flag"\n'
        "verify = false\n"
        "full_verify = true\n"
        'verify_cmd = "pytest"\n',
    )
    repo_cfg = _write_toml(repo / ".ai" / "config.toml", 'run = "not-a-table"\n')

    expected = config.RunConfig(
        backend="openai",
        model="gpt-4o",
        base_url="https://example.test/v1",
        api_key_env="LLM_API_KEY",
        timeout_sec=45,
        max_turns=10,
        max_total_turns=30,
        cli_cmd="runner --flag",
        verify=False,
        full_verify=True,
        verify_cmd="pytest",
    )
    assert config.load_config(repo).run == expected

    _write_toml(
        repo_cfg,
        "[run]\n"
        'backend = "   "\n'
        "model = 123\n"
        "base_url = false\n"
        'api_key_env = ""\n'
        'api_key = "sk-raw-secret"\n'
        'secret = "do-not-store"\n'
        'cli_cmd = ["bad"]\n'
        'verify_cmd = "  \\t  "\n'
        "timeout_sec = 0\n"
        "max_turns = true\n"
        "max_total_turns = -5\n"
        'verify = "false"\n'
        "full_verify = 0\n",
    )

    cfg = config.load_config(repo)
    assert cfg.run == expected
    assert not hasattr(cfg.run, "api_key")
    assert not hasattr(cfg.run, "secret")


def test_load_config_run_verify_cmds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    global_cfg = _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "[run]\n"
        'verify_cmds = ["  pytest -q  ", " ", 42, "  ruff check .  "]\n',
    )
    assert config.load_config(repo).run.verify_cmds == ["pytest -q", "ruff check ."]

    repo_cfg = _write_toml(
        repo / ".ai" / "config.toml",
        "[run]\r\n"
        'verify_cmds = ["  mypy src  ", "pytest tests/test_run_config.py"]\r\n',
    )
    assert config.load_config(repo).run.verify_cmds == [
        "mypy src",
        "pytest tests/test_run_config.py",
    ]

    for bad in ("[]", '["", "  \\t  "]', "[123, false]", '"pytest"', "123", "{ a = 1 }"):
        _write_toml(repo_cfg, f"[run]\nverify_cmds = {bad}\n")
        assert config.load_config(repo).run.verify_cmds == ["pytest -q", "ruff check ."]

    _write_toml(global_cfg, "[run]\n")
    _write_toml(repo_cfg, '[run]\nverify_cmds = ["  ", 99]\n')
    assert config.load_config(repo).run.verify_cmds == []

    _write_toml(global_cfg, '[run]\nverify_cmds = ["pytest -q", "ruff check ."]\n')
    _write_toml(repo_cfg, '[run]\nverify_cmd = "pytest tests/unit"\n')
    overridden = config.load_config(repo).run
    assert overridden.verify_cmd == "pytest tests/unit"
    assert overridden.verify_cmds == []

    _write_toml(repo_cfg, '[run]\nverify_cmd = "pytest tests/unit"\nverify_cmds = ["mypy src"]\n')
    both = config.load_config(repo).run
    assert both.verify_cmd == "pytest tests/unit"
    assert both.verify_cmds == ["mypy src"]


def test_load_config_run_verify_two_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    global_cfg = _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "verify_two_tier = false\n[run]\nverify_two_tier = false\n",
    )
    cfg = config.load_config(repo)
    assert cfg.verify_two_tier is False
    assert cfg.run.verify_two_tier is False

    repo_cfg = _write_toml(
        repo / ".ai" / "config.toml",
        "[run]\r\nverify_two_tier = true\r\n",
    )
    cfg = config.load_config(repo)
    assert cfg.verify_two_tier is False
    assert cfg.run.verify_two_tier is True

    _write_toml(global_cfg, "[run]\nverify_two_tier = false\n")
    for bad in ('"true"', '"false"', "0", "1", '["false"]'):
        _write_toml(repo_cfg, f"[run]\nverify_two_tier = {bad}\n")
        cfg = config.load_config(repo)
        assert cfg.verify_two_tier is True
        assert cfg.run.verify_two_tier is False


def test_load_config_run_context_gc_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "[run]\n"
        "context_gc = false\n"
        "context_keep_turns = 5\n"
        "context_gc_trigger_tokens = 16000\n"
        "context_gc_min_saved_tokens = 2500\n"
        "context_rebuild_turns = 6\n",
    )
    cfg = config.load_config(repo)
    assert cfg.run.context_gc is False
    assert cfg.run.context_keep_turns == 5
    assert cfg.run.context_gc_trigger_tokens == 16000
    assert cfg.run.context_gc_min_saved_tokens == 2500
    assert cfg.run.context_rebuild_turns == 6

    repo_cfg = _write_toml(
        repo / ".ai" / "config.toml",
        "[run]\r\n"
        "context_gc = true\r\n"
        "context_keep_turns = 2\r\n"
        "context_rebuild_turns = 10\r\n",
    )
    cfg = config.load_config(repo)
    assert cfg.run.context_gc is True
    assert cfg.run.context_keep_turns == 2
    assert cfg.run.context_gc_trigger_tokens == 16000
    assert cfg.run.context_gc_min_saved_tokens == 2500
    assert cfg.run.context_rebuild_turns == 10

    bad_types = (
        'context_gc = "false"\n'
        "context_keep_turns = 0\n"
        "context_gc_trigger_tokens = true\n"
        "context_gc_min_saved_tokens = -100\n"
        'context_rebuild_turns = "4"\n'
    )
    bad_zero_and_bool = (
        "context_gc = 0\n"
        "context_keep_turns = false\n"
        "context_gc_trigger_tokens = -1\n"
        "context_gc_min_saved_tokens = 0\n"
        "context_rebuild_turns = false\n"
    )
    for invalid_block in (bad_types, bad_zero_and_bool):
        _write_toml(repo_cfg, f"[run]\n{invalid_block}")
        cfg = config.load_config(repo)
        assert cfg.run.context_gc is False
        assert cfg.run.context_keep_turns == 5
        assert cfg.run.context_gc_trigger_tokens == 16000
        assert cfg.run.context_gc_min_saved_tokens == 2500
        assert cfg.run.context_rebuild_turns == 6
