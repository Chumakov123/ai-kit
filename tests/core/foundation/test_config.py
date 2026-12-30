from __future__ import annotations

from pathlib import Path

import pytest

from ai_kit.core.foundation import config


def _write_toml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def test_ai_kit_config_defaults_and_slots() -> None:
    cfg_a = config.AiKitConfig()
    cfg_b = config.AiKitConfig()

    assert cfg_a.max_tokens == 24000
    assert cfg_a.max_tokens_ctx == 28000
    assert cfg_a.max_req_tokens is None
    assert cfg_a.extra_packages == []
    assert cfg_a.ignore_rules == []
    assert cfg_a.extra_excludes == []
    assert cfg_a.verify_cmd is None
    assert cfg_a.verify_cmds == []
    assert cfg_a.verify_two_tier is True
    assert cfg_a.auto_diff == ""

    cfg_a.extra_packages.append("pkg")
    cfg_a.verify_cmds.append("pytest")
    assert cfg_b.extra_packages == []
    assert cfg_b.verify_cmds == []

    with pytest.raises(AttributeError):
        cfg_a.unknown = 1  # type: ignore[attr-defined]


def test_read_toml_handles_missing_dir_empty_and_crlf(tmp_path) -> None:
    missing = tmp_path / "missing.toml"
    assert config._read_toml(missing) == {}

    directory = tmp_path / "dir"
    directory.mkdir()
    assert config._read_toml(directory) == {}

    empty = _write_toml(tmp_path / "empty.toml", "")
    assert config._read_toml(empty) == {}

    crlf = _write_toml(
        tmp_path / "crlf.toml",
        'max_tokens = 1000\r\nverify_cmd = "pytest -q"\r\n'
        'extra_packages = ["ядро"]\r\n',
    )
    assert config._read_toml(crlf) == {
        "max_tokens": 1000,
        "verify_cmd": "pytest -q",
        "extra_packages": ["ядро"],
    }


def test_read_toml_errors(tmp_path, monkeypatch) -> None:
    broken = _write_toml(tmp_path / "broken.toml", "max_tokens = [invalid")
    assert config._read_toml(broken) == {}

    unreadable = _write_toml(tmp_path / "unreadable.toml", "max_tokens = 1")
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self == unreadable:
            raise OSError("permission denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(config.Path, "read_text", fake_read_text)
    assert config._read_toml(unreadable) == {}

    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    assert config._read_toml(bad_utf8) == {}


def test_load_config_defaults_when_no_files(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    assert config.load_config() == config.AiKitConfig()
    assert config.load_config(repo) == config.AiKitConfig()


def test_load_config_global_only(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(config.Path, "home", lambda: home)
    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "max_tokens = 10000\n"
        "max_tokens_ctx = 15000\n"
        'extra_packages = ["alpha", 123, "alpha", "бета"]\n'
        'ignore_rules = ["*.log", "*.log", "tmp/"]\n'
        'extra_excludes = ["dist", "build", "dist"]\n'
        'verify_cmd = "  ruff check .  "\n',
    )

    cfg = config.load_config()

    assert cfg.max_tokens == 10000
    assert cfg.max_tokens_ctx == 15000
    assert cfg.extra_packages == ["alpha", "123", "бета"]
    assert cfg.ignore_rules == ["*.log", "tmp/"]
    assert cfg.extra_excludes == ["dist", "build"]
    assert cfg.verify_cmd == "ruff check ."


def test_load_config_merges_global_and_repo(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "external_repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "max_tokens = 10000\n"
        "max_tokens_ctx = 12000\n"
        'extra_packages = ["core", "cli"]\n'
        'ignore_rules = ["*.tmp"]\n'
        'extra_excludes = ["cache"]\n'
        'verify_cmd = "pytest"\n',
    )
    _write_toml(
        repo / ".ai" / "config.toml",
        "max_tokens = 4000\r\n"
        "max_tokens_ctx = 5000\r\n"
        'extra_packages = ["cli", "юнит"]\r\n'
        'ignore_rules = ["*.pyc", "*.tmp"]\r\n'
        'extra_excludes = ["cache", "htmlcov"]\r\n'
        'verify_cmd = "  pytest -q  "\r\n',
    )
    # Посторонний config.toml вне .ai/ не должен подхватываться.
    _write_toml(repo / "config.toml", "max_tokens = 99999\n")

    cfg = config.load_config(repo)

    assert cfg.max_tokens == 4000
    assert cfg.max_tokens_ctx == 5000
    assert cfg.extra_packages == ["core", "cli", "юнит"]
    assert cfg.ignore_rules == ["*.tmp", "*.pyc"]
    assert cfg.extra_excludes == ["cache", "htmlcov"]
    assert cfg.verify_cmd == "pytest -q"


def test_load_config_blank_verify_cmd_preserves_previous(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        'max_tokens = 8000\nverify_cmd = "pytest"\n',
    )
    _write_toml(
        repo / ".ai" / "config.toml",
        'verify_cmd = "   \\t  "\nextra_excludes = ["logs"]\n',
    )

    cfg = config.load_config(repo)

    assert cfg.max_tokens == 8000
    assert cfg.verify_cmd == "pytest"
    assert cfg.extra_excludes == ["logs"]


def test_load_config_ignores_invalid_types(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        repo / ".ai" / "config.toml",
        'max_tokens = "2000"\n'
        "max_tokens_ctx = 12.5\n"
        'extra_packages = "not-a-list"\n'
        "ignore_rules = 42\n"
        "extra_excludes = { a = 1 }\n"
        "verify_cmd = 123\n",
    )

    assert config.load_config(repo) == config.AiKitConfig()


def test_load_config_ignores_bool_and_non_positive_ints(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        repo / ".ai" / "config.toml",
        "max_tokens = true\nmax_tokens_ctx = false\n",
    )
    cfg = config.load_config(repo)
    assert cfg.max_tokens == 24000
    assert cfg.max_tokens_ctx == 28000

    _write_toml(
        repo / ".ai" / "config.toml",
        "max_tokens = 0\nmax_tokens_ctx = -10\n",
    )
    cfg = config.load_config(repo)
    assert cfg.max_tokens == 24000
    assert cfg.max_tokens_ctx == 28000


def test_load_config_skips_corrupted_or_unreadable_source(
    tmp_path, monkeypatch
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    global_cfg = _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "max_tokens = 1111\n",
    )
    repo_cfg = _write_toml(repo / ".ai" / "config.toml", "max_tokens = [broken")

    cfg = config.load_config(repo)
    assert cfg.max_tokens == 1111

    _write_toml(repo_cfg, "max_tokens = 2222\n")
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self == global_cfg:
            raise OSError("boom")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(config.Path, "read_text", fake_read_text)
    cfg = config.load_config(repo)
    assert cfg.max_tokens == 2222


def test_load_config_auto_diff_modes_and_bool(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    global_cfg = _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "auto_diff = true\n",
    )
    assert config.load_config(repo).auto_diff == "review"

    repo_cfg = _write_toml(repo / ".ai" / "config.toml", "auto_diff = false\n")
    assert config.load_config(repo).auto_diff == "off"

    for raw, expected in (
        ('"  COMMIT  "', "commit"),
        ('"agent"', "agent"),
        ('"review"', "review"),
        ('"OFF"', "off"),
    ):
        _write_toml(repo_cfg, f"auto_diff = {raw}\n")
        assert config.load_config(repo).auto_diff == expected

    _write_toml(global_cfg, 'auto_diff = "commit"\n')
    for bad in ('"unknown"', '""', "123", '["review"]'):
        _write_toml(repo_cfg, f"auto_diff = {bad}\n")
        assert config.load_config(repo).auto_diff == "commit"


def test_load_config_max_req_tokens(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "max_req_tokens = 16000\n",
    )
    assert config.load_config(repo).max_req_tokens == 16000

    repo_cfg = _write_toml(repo / ".ai" / "config.toml", "max_req_tokens = 9000\n")
    assert config.load_config(repo).max_req_tokens == 9000

    for bad in ("0", "-10", "12.5", "true", "false", '"1000"'):
        _write_toml(repo_cfg, f"max_req_tokens = {bad}\n")
        assert config.load_config(repo).max_req_tokens == 16000


def test_load_config_verify_cmds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    global_cfg = _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        'verify_cmds = ["  pytest -q  ", "", "   \\t ", 123, "  ruff check .  "]\n',
    )
    assert config.load_config(repo).verify_cmds == ["pytest -q", "ruff check ."]

    repo_cfg = _write_toml(
        repo / ".ai" / "config.toml",
        'verify_cmds = ["  mypy src  ", "pytest tests/test_config.py"]\r\n',
    )
    assert config.load_config(repo).verify_cmds == ["mypy src", "pytest tests/test_config.py"]

    for bad in ("[]", '["", "  \\t  "]', "[123, true]", '"pytest"', "123", "{ cmd = 'pytest' }"):
        _write_toml(repo_cfg, f"verify_cmds = {bad}\n")
        assert config.load_config(repo).verify_cmds == ["pytest -q", "ruff check ."]

    _write_toml(global_cfg, "")
    _write_toml(repo_cfg, 'verify_cmds = ["   ", false]\n')
    assert config.load_config(repo).verify_cmds == []

    _write_toml(global_cfg, 'verify_cmds = ["pytest -q", "ruff check ."]\n')
    _write_toml(repo_cfg, 'verify_cmd = "pytest tests/unit"\n')
    overridden = config.load_config(repo)
    assert overridden.verify_cmd == "pytest tests/unit"
    assert overridden.verify_cmds == []

    _write_toml(repo_cfg, 'verify_cmd = "pytest tests/unit"\nverify_cmds = ["mypy src"]\n')
    both = config.load_config(repo)
    assert both.verify_cmd == "pytest tests/unit"
    assert both.verify_cmds == ["mypy src"]


def test_load_config_verify_two_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    monkeypatch.setattr(config.Path, "home", lambda: home)

    _write_toml(
        home / ".config" / "ai-kit" / "config.toml",
        "verify_two_tier = false\n",
    )
    assert config.load_config(repo).verify_two_tier is False

    repo_cfg = _write_toml(
        repo / ".ai" / "config.toml",
        "verify_two_tier = true\r\n",
    )
    assert config.load_config(repo).verify_two_tier is True

    for bad in ('"true"', '"false"', "0", "1", "12.5", '["false"]'):
        _write_toml(repo_cfg, f"verify_two_tier = {bad}\n")
        assert config.load_config(repo).verify_two_tier is False
