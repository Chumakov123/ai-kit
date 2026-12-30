from __future__ import annotations

import re
import shutil
import subprocess
import sys

_CLI_TIMEOUT_SEC = 30
_EXIT_SECRET_FOUND = 2
_MAX_CLI_OUTPUT_LINES = 30
_MAX_REGEX_FINDINGS = 15
_MASK_PREFIX_LEN = 4

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("GitHub Token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("LLM API Key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Private Key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "Hardcoded secret literal",
        re.compile(
            r"""(?i)\b(?:api[_-]?key|client[_-]?secret|secret[_-]?key|password|passwd|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*["']([^"'\s$]{12,})["']"""
        ),
    ),
]

IGNORE_LITERAL_WORDS = (
    "your_",
    "example",
    "placeholder",
    "changeme",
    "dummy",
    "mock",
    "sample",
    "xxxx",
    "****",
    "todo",
)


def _mask_secret(value: str) -> str:
    return f"{value[:_MASK_PREFIX_LEN]}***" if len(value) > _MASK_PREFIX_LEN else "***"


def _run_cli_scanner(tool: str, cmd: list[str], text: str) -> int | None:
    try:
        res = subprocess.run(
            cmd,
            check=False,
            input=text,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=_CLI_TIMEOUT_SEC,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"⚠️  Ошибка запуска {tool} ({exc}) — переключаюсь на regex.", file=sys.stderr)
        return None

    if res.returncode == _EXIT_SECRET_FOUND:
        out = (res.stdout or res.stderr).splitlines()[:_MAX_CLI_OUTPUT_LINES]
        print(f"🛑 [{tool}] Обнаружены потенциальные секреты (замаскировано):", file=sys.stderr)
        print("\n".join(out), file=sys.stderr)
        return _EXIT_SECRET_FOUND
    if res.returncode == 0:
        return 0
    print(f"⚠️  {tool} вернул код {res.returncode} — переключаюсь на regex.", file=sys.stderr)
    return None


def _scan_with_cli(text: str, *, git_diff: bool) -> int | None:
    if shutil.which("betterleaks"):
        cmd = ["betterleaks", "stdin", "--redact", f"--exit-code={_EXIT_SECRET_FOUND}"]
        if git_diff:
            cmd.append("--git-diff")
        return _run_cli_scanner("betterleaks", cmd, text)
    if shutil.which("gitleaks"):
        cmd = ["gitleaks", "stdin", "--redact", "--exit-code", str(_EXIT_SECRET_FOUND)]
        return _run_cli_scanner("gitleaks", cmd, text)
    return None


def _scan_text_patterns(chunk: str, *, source: str | None = None) -> list[str]:
    findings: list[str] = []
    prefix = f"{source}: " if source is not None else ""
    for label, rx in SECRET_PATTERNS:
        for match in rx.finditer(chunk):
            val = match.group(1) if match.lastindex else match.group(0)
            if label == "Hardcoded secret literal" and any(
                w in val.lower() for w in IGNORE_LITERAL_WORDS
            ):
                continue
            findings.append(f"  - [{label}] {prefix}{_mask_secret(val)}")
            break
    return findings


def _scan_with_regex(text: str, *, git_diff: bool) -> int:
    findings: list[str] = []

    if git_diff:
        cur_file = "?"
        for raw in text.splitlines():
            if raw.startswith("+++ b/"):
                cur_file = raw[6:]
                continue
            if not raw.startswith("+") or raw.startswith("+++"):
                continue
            findings.extend(_scan_text_patterns(raw[1:], source=cur_file))
    else:
        findings.extend(_scan_text_patterns(text))

    if findings:
        print("🛑 [secret-check] Найдены потенциальные секреты:", file=sys.stderr)
        for item in findings[:_MAX_REGEX_FINDINGS]:
            print(item, file=sys.stderr)
        return _EXIT_SECRET_FOUND
    return 0


def check_secrets(text: str, *, allow_secrets: bool = False, git_diff: bool = False) -> bool:
    """Возвращает True, если можно продолжать, и False, если нужно прервать выполнение."""
    cli_rc = _scan_with_cli(text, git_diff=git_diff)
    rc = cli_rc if cli_rc is not None else _scan_with_regex(text, git_diff=git_diff)

    if rc == _EXIT_SECRET_FOUND:
        if allow_secrets:
            print("⚠️  Продолжаю из-за флага --allow-secrets.", file=sys.stderr)
            return True
        print(
            "   Отменено для безопасности. Перезапустите с --allow-secrets при необходимости.",
            file=sys.stderr,
        )
        return False
    return True
