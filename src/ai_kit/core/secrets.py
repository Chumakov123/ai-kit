from __future__ import annotations

import re
import shutil
import subprocess
import sys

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


def _scan_with_cli(text: str, *, git_diff: bool) -> int | None:
    if shutil.which("betterleaks"):
        cmd = ["betterleaks", "stdin", "--redact", "--exit-code=2"]
        if git_diff:
            cmd.append("--git-diff")
        try:
            res = subprocess.run(
                cmd,
                check=False,
                input=text,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=30,
            )
            if res.returncode == 2:
                out = (res.stdout or res.stderr).splitlines()[:30]
                print("🛑 [betterleaks] Обнаружены потенциальные секреты (замаскировано):", file=sys.stderr)
                print("\n".join(out), file=sys.stderr)
                return 2
            if res.returncode == 0:
                return 0
            print(f"⚠️  betterleaks вернул код {res.returncode} — переключаюсь на regex.", file=sys.stderr)
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"⚠️  Ошибка запуска betterleaks ({exc}) — переключаюсь на regex.", file=sys.stderr)

    elif shutil.which("gitleaks"):
        cmd = ["gitleaks", "stdin", "--redact", "--exit-code", "2"]
        try:
            res = subprocess.run(
                cmd,
                check=False,
                input=text,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=30,
            )
            if res.returncode == 2:
                out = (res.stdout or res.stderr).splitlines()[:30]
                print("🛑 [gitleaks] Обнаружены потенциальные секреты (замаскировано):", file=sys.stderr)
                print("\n".join(out), file=sys.stderr)
                return 2
            if res.returncode == 0:
                return 0
            print(f"⚠️  gitleaks вернул код {res.returncode} — переключаюсь на regex.", file=sys.stderr)
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"⚠️  Ошибка запуска gitleaks ({exc}) — переключаюсь на regex.", file=sys.stderr)

    return None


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
            body = raw[1:]
            for label, rx in SECRET_PATTERNS:
                for m in rx.finditer(body):
                    val = m.group(1) if m.lastindex else m.group(0)
                    if label == "Hardcoded secret literal" and any(w in val.lower() for w in IGNORE_LITERAL_WORDS):
                        continue
                    masked = (val[:4] + "***") if len(val) > 4 else "***"
                    findings.append(f"  - [{label}] {cur_file}: {masked}")
                    break
    else:
        for label, rx in SECRET_PATTERNS:
            for m in rx.finditer(text):
                val = m.group(1) if m.lastindex else m.group(0)
                if label == "Hardcoded secret literal" and any(w in val.lower() for w in IGNORE_LITERAL_WORDS):
                    continue
                masked = (val[:4] + "***") if len(val) > 4 else "***"
                findings.append(f"  - [{label}] {masked}")
                break

    if findings:
        print("🛑 [secret-check] Найдены потенциальные секреты:", file=sys.stderr)
        for item in findings[:15]:
            print(item, file=sys.stderr)
        return 2
    return 0


def check_secrets(text: str, *, allow_secrets: bool = False, git_diff: bool = False) -> bool:
    """Возвращает True, если можно продолжать, и False, если нужно прервать выполнение."""
    cli_rc = _scan_with_cli(text, git_diff=git_diff)
    rc = cli_rc if cli_rc is not None else _scan_with_regex(text, git_diff=git_diff)

    if rc == 2:
        if allow_secrets:
            print("⚠️  Продолжаю из-за флага --allow-secrets.", file=sys.stderr)
            return True
        print("   Отменено для безопасности. Перезапустите с --allow-secrets при необходимости.", file=sys.stderr)
        return False
    return True