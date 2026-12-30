from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ai_kit.core.foundation import secrets


def _aws_key(suffix: str = "0123456789ABCDEF") -> str:
    return "AKIA" + suffix


@pytest.mark.parametrize("git_diff", [False, True])
def test_scan_with_regex_empty_and_clean_input(
    capsys: pytest.CaptureFixture[str],
    git_diff: bool,
) -> None:
    assert secrets._scan_with_regex("", git_diff=git_diff) == 0
    assert secrets._scan_with_regex("   \r\n\t\n", git_diff=git_diff) == 0
    clean = (
        "Обычный комментарий с кириллицей — без секретов.\n"
        'password = "short_12345"\n'
        'api_key = "has space inside value"\n'
        'auth_token = "$ENV_TOKEN_VARIABLE"\n'
    )
    assert secrets._scan_with_regex(clean, git_diff=git_diff) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


@pytest.mark.parametrize(
    ("label", "sample", "raw_secret", "expected_masked"),
    [
        ("AWS Access Key", _aws_key(), _aws_key(), "AKIA***"),
        ("Google API Key", "AIza" + "A1b2_" * 7, "AIza" + "A1b2_" * 7, "AIza***"),
        ("GitHub Token", "ghp_" + "a1B2c3" * 6, "ghp_" + "a1B2c3" * 6, "ghp_***"),
        (
            "GitHub Token",
            "github_pat_" + "Ab12_cD34_eF" * 2,
            "github_pat_" + "Ab12_cD34_eF" * 2,
            "gith***",
        ),
        ("LLM API Key", "sk-" + "aB1_" * 6, "sk-" + "aB1_" * 6, "sk-a***"),
        ("LLM API Key", "sk-proj-" + "aB1-" * 6, "sk-proj-" + "aB1-" * 6, "sk-p***"),
        ("LLM API Key", "sk-ant-" + "xY9_" * 6, "sk-ant-" + "xY9_" * 6, "sk-a***"),
        ("Slack Token", "xoxb-" + "12345-abcde", "xoxb-" + "12345-abcde", "xoxb***"),
        (
            "Private Key",
            "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
            "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
            "----***",
        ),
        (
            "Private Key",
            "-----BEGIN " + "PRIVATE KEY-----",
            "-----BEGIN " + "PRIVATE KEY-----",
            "----***",
        ),
        (
            "JWT",
            "eyJ" + "a1B2c3d4e5" + ".eyJ" + "f6G7h8i9j0" + "." + "k1L2m3n4o5p",
            "eyJ" + "a1B2c3d4e5" + ".eyJ" + "f6G7h8i9j0" + "." + "k1L2m3n4o5p",
            "eyJa***",
        ),
        (
            "Hardcoded secret literal",
            'API_KEY = "s3cr3tValu3XyZ"',
            "s3cr3tValu3XyZ",
            "s3cr***",
        ),
        (
            "Hardcoded secret literal",
            "password: 'SuperSecret99'",
            "SuperSecret99",
            "Supe***",
        ),
    ],
)
def test_scan_with_regex_detects_and_masks_all_patterns(
    capsys: pytest.CaptureFixture[str],
    label: str,
    sample: str,
    raw_secret: str,
    expected_masked: str,
) -> None:
    rc = secrets._scan_with_regex(f"конфиг: {sample}\n", git_diff=False)
    captured = capsys.readouterr()

    assert rc == 2
    assert captured.out == ""
    assert f"  - [{label}] {expected_masked}" in captured.err
    assert raw_secret not in captured.err


@pytest.mark.parametrize("word", secrets.IGNORE_LITERAL_WORDS)
def test_scan_with_regex_ignores_placeholder_literals_case_insensitive(
    capsys: pytest.CaptureFixture[str],
    word: str,
) -> None:
    text = f'api_key = "val_{word.upper()}_123456"\n'
    assert secrets._scan_with_regex(text, git_diff=False) == 0
    assert secrets._scan_with_regex(f"+++ b/app.py\n+{text}", git_diff=True) == 0
    assert capsys.readouterr().err == ""


def test_scan_with_regex_detects_real_literal_after_ignored(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = 'api_key = "your_example_key"\napi_key = "RealSecretValue99"\n'
    assert secrets._scan_with_regex(text, git_diff=False) == 2
    err = capsys.readouterr().err
    assert "  - [Hardcoded secret literal] Real***" in err
    assert "your***" not in err
    assert "RealSecretValue99" not in err

    diff = (
        "+++ b/config.py\n"
        '+api_key = "your_example_key"\n'
        '+api_key = "RealSecretValue99"\n'
    )
    assert secrets._scan_with_regex(diff, git_diff=True) == 2
    err = capsys.readouterr().err
    assert "  - [Hardcoded secret literal] config.py: Real***" in err
    assert "your***" not in err
    assert "RealSecretValue99" not in err


def test_scan_with_regex_non_diff_reports_once_per_pattern(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = (
        'secret_key = "FirstRealSecret1"\n'
        'secret_key = "SecondRealSecret2"\n'
    )
    assert secrets._scan_with_regex(text, git_diff=False) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    assert "Firs***" in lines[1]
    assert "Seco***" not in lines[1]


def test_scan_with_regex_git_diff_tracks_files_crlf_and_skips_removed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    removed_key = _aws_key("AAAAAAAAAAAAAAAA")
    context_key = _aws_key("BBBBBBBBBBBBBBBB")
    unknown_file_key = _aws_key("CCCCCCCCCCCCCCCC")
    added_key = _aws_key("DDDDDDDDDDDDDDDD")
    slack_token = "xoxb-" + "12345-abcde"

    diff = "\r\n".join(
        [
            f"+{unknown_file_key}",
            "--- a/src/old.py",
            "+++ /dev/null",
            f"-{removed_key}",
            "--- a/src/a.py",
            "+++ b/src/a.py",
            "@@ -1,3 +1,3 @@",
            f" {context_key}",
            f"-{removed_key}",
            f"+token = {added_key}",
            "--- a/src/b.py",
            "+++ b/src/b.py",
            "@@ -1,1 +1,1 @@",
            f"+slack = '{slack_token}'",
        ]
    ) + "\r\n"

    assert secrets._scan_with_regex(diff, git_diff=True) == 2
    err = capsys.readouterr().err
    assert "\r" not in err
    assert "  - [AWS Access Key] ?: AKIA***" in err
    assert "  - [AWS Access Key] src/a.py: AKIA***" in err
    assert "  - [Slack Token] src/b.py: xoxb***" in err
    assert "src/old.py" not in err
    assert removed_key not in err
    assert context_key not in err
    assert added_key not in err
    assert slack_token not in err
    assert len(err.splitlines()) == 4


def test_scan_with_regex_caps_findings_at_15(
    capsys: pytest.CaptureFixture[str],
) -> None:
    chunks: list[str] = []
    for idx in range(18):
        key = _aws_key(f"{idx:016X}")
        chunks.append(f"+++ b/src/f{idx:02d}.py\n+{key}\n")

    assert secrets._scan_with_regex("".join(chunks), git_diff=True) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 16
    assert "src/f00.py" in lines[1]
    assert "src/f14.py" in lines[15]
    assert "src/f15.py" not in "\n".join(lines)


def test_scan_with_cli_returns_none_when_no_tools_in_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    def _unexpected_run(*_args, **_kwargs):
        pytest.fail("subprocess.run must not be called when no CLI scanner exists")

    monkeypatch.setattr(secrets.subprocess, "run", _unexpected_run)

    assert secrets._scan_with_cli("hello", git_diff=False) is None
    assert secrets._scan_with_cli("hello", git_diff=True) is None


def test_scan_with_cli_betterleaks_preferred_and_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"betterleaks", "gitleaks"} else None,
    )

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(secrets.subprocess, "run", _fake_run)

    assert secrets._scan_with_cli("", git_diff=False) == 0
    assert secrets._scan_with_cli("diff text", git_diff=True) == 0
    assert capsys.readouterr().err == ""

    assert calls == [
        (
            ["betterleaks", "stdin", "--redact", "--exit-code=2"],
            {
                "check": False,
                "input": "",
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "capture_output": True,
                "timeout": 30,
            },
        ),
        (
            ["betterleaks", "stdin", "--redact", "--exit-code=2", "--git-diff"],
            {
                "check": False,
                "input": "diff text",
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "capture_output": True,
                "timeout": 30,
            },
        ),
    ]


@pytest.mark.parametrize("tool", ["betterleaks", "gitleaks"])
def test_scan_with_cli_handles_findings_stderr_fallback_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tool: str,
) -> None:
    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name == tool else None,
    )
    seen_cmds: list[list[str]] = []

    many_lines = "\n".join(f"finding-{i}" for i in range(40))

    def _run_stdout(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=2, stdout=many_lines, stderr="ignored")

    monkeypatch.setattr(secrets.subprocess, "run", _run_stdout)
    assert secrets._scan_with_cli("payload", git_diff=True) == 2
    err_lines = capsys.readouterr().err.splitlines()
    assert f"[{tool}]" in err_lines[0]
    assert len(err_lines) == 31
    assert err_lines[1] == "finding-0"
    assert err_lines[30] == "finding-29"
    if tool == "betterleaks":
        assert seen_cmds[0] == ["betterleaks", "stdin", "--redact", "--exit-code=2", "--git-diff"]
    else:
        assert seen_cmds[0] == ["gitleaks", "stdin", "--redact", "--exit-code", "2"]

    def _run_stderr(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=2, stdout="", stderr="from-stderr")

    monkeypatch.setattr(secrets.subprocess, "run", _run_stderr)
    assert secrets._scan_with_cli("payload", git_diff=False) == 2
    assert "from-stderr" in capsys.readouterr().err

    def _run_error(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(secrets.subprocess, "run", _run_error)
    assert secrets._scan_with_cli("payload", git_diff=False) is None
    err = capsys.readouterr().err
    assert f"{tool} вернул код 1" in err
    assert "переключаюсь на regex" in err


def test_check_secrets_regex_fallback_and_allow_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(secrets.shutil, "which", lambda _name: None)

    assert secrets.check_secrets("чистый текст") is True
    assert capsys.readouterr().err == ""

    key = _aws_key()
    assert secrets.check_secrets(f"key={key}", allow_secrets=False) is False
    err = capsys.readouterr().err
    assert "Отменено для безопасности" in err
    assert key not in err

    assert secrets.check_secrets(f"key={key}", allow_secrets=True) is True
    err = capsys.readouterr().err
    assert "Продолжаю из-за флага --allow-secrets." in err
    assert key not in err


def test_check_secrets_respects_cli_result_and_falls_back_on_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = _aws_key()
    diff_calls: list[bool] = []

    def _fake_regex(_text: str, *, git_diff: bool) -> int:
        diff_calls.append(git_diff)
        return 2

    monkeypatch.setattr(secrets, "_scan_with_regex", _fake_regex)

    monkeypatch.setattr(secrets, "_scan_with_cli", lambda _text, *, git_diff: 0)
    assert secrets.check_secrets(key, allow_secrets=False, git_diff=True) is True
    assert diff_calls == []
    assert capsys.readouterr().err == ""

    monkeypatch.setattr(secrets, "_scan_with_cli", lambda _text, *, git_diff: 2)
    assert secrets.check_secrets("clean", allow_secrets=False) is False
    assert "Отменено для безопасности" in capsys.readouterr().err
    assert secrets.check_secrets("clean", allow_secrets=True) is True
    assert "--allow-secrets" in capsys.readouterr().err
    assert diff_calls == []

    monkeypatch.setattr(secrets, "_scan_with_cli", lambda _text, *, git_diff: None)
    assert secrets.check_secrets(key, allow_secrets=False, git_diff=True) is False
    assert diff_calls == [True]
    assert "Отменено для безопасности" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "***"),
        ("a", "***"),
        ("abcd", "***"),
        ("abcde", "abcd***"),
    ],
)
def test_mask_secret_handles_short_and_long_values(raw: str, expected: str) -> None:
    assert secrets._mask_secret(raw) == expected


@pytest.mark.parametrize("tool", ["betterleaks", "gitleaks"])
@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd=["scanner"], timeout=30),
        subprocess.SubprocessError("pipe broken"),
        OSError("exec format error"),
    ],
)
def test_scan_with_cli_handles_subprocess_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tool: str,
    exc: Exception,
) -> None:
    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name == tool else None,
    )

    def _raise_exc(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise exc

    monkeypatch.setattr(secrets.subprocess, "run", _raise_exc)

    assert secrets._scan_with_cli("payload", git_diff=True) is None
    err = capsys.readouterr().err
    assert f"Ошибка запуска {tool}" in err
    assert "переключаюсь на regex" in err


def test_scan_with_cli_gitleaks_zero_and_no_fallback_from_betterleaks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called_tools: list[str] = []

    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"betterleaks", "gitleaks"} else None,
    )

    def _betterleaks_fails(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        called_tools.append(cmd[0])
        raise OSError("not executable")

    monkeypatch.setattr(secrets.subprocess, "run", _betterleaks_fails)
    assert secrets._scan_with_cli("payload", git_diff=False) is None
    assert called_tools == ["betterleaks"]
    assert "Ошибка запуска betterleaks" in capsys.readouterr().err

    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name == "gitleaks" else None,
    )
    monkeypatch.setattr(
        secrets.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="", stderr=""
        ),
    )
    assert secrets._scan_with_cli("payload", git_diff=False) == 0
    assert capsys.readouterr().err == ""


def test_check_secrets_cli_error_falls_back_to_regex_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        secrets.shutil,
        "which",
        lambda name: "/usr/bin/betterleaks" if name == "betterleaks" else None,
    )

    def _raise_os_error(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("broken binary")

    monkeypatch.setattr(secrets.subprocess, "run", _raise_os_error)

    key = _aws_key()
    assert secrets.check_secrets(f"token={key}", allow_secrets=False) is False
    err = capsys.readouterr().err
    assert "Ошибка запуска betterleaks" in err
    assert "[AWS Access Key] AKIA***" in err
    assert "Отменено для безопасности" in err
    assert key not in err
