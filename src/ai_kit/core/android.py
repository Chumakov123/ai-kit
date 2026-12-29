from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

ANDROID_DIFF_EXCLUDES: tuple[str, ...] = (
    ":(top,exclude)*.lock",
    ":(top,exclude)*lockfile*",
    ":(top,exclude)package-lock.json",
    ":(top,exclude)*.jar",
    ":(top,exclude)*.aar",
    ":(top,exclude)*.apk",
    ":(top,exclude)*.aab",
    ":(top,exclude)*.klib",
    ":(top,exclude)*.keystore",
    ":(top,exclude)*.jks",
    ":(top,exclude)*.p12",
    ":(top,exclude)*.pem",
    ":(top,exclude)local.properties",
    ":(top,exclude)keystore.properties",
    ":(top,exclude)google-services.json",
    ":(top,exclude).env*",
    ":(top,exclude)*.webp",
    ":(top,exclude)*.png",
    ":(top,exclude)*.jpg",
    ":(top,exclude)*.svg",
    ":(top,exclude)*.ttf",
    ":(top,exclude)*.otf",
    ":(top,exclude)*/drawable*/*.xml",
    ":(top,exclude)*/mipmap*/*",
    ":(top,exclude)*/values-*/strings.xml",
    ":(top,exclude)*/snapshots/*",
    ":(top,exclude)*paparazzi*",
    ":(top,exclude)*roborazzi*",
    ":(top,exclude)baseline-prof.txt",
    ":(top,exclude)*.prof",
    ":(top,exclude)*.profm",
    ":(top,exclude)build/*",
    ":(top,exclude)*/build/*",
    ":(top,exclude)*/build/generated/*",
    ":(top,exclude)*/ksp/*",
    ":(top,exclude)*/kapt/*",
    ":(top,exclude)*.pb.kt",
    ":(top,exclude)*.pb.java",
    ":(top,exclude)*compose_metrics*",
    ":(top,exclude).gradle/*",
    ":(top,exclude).idea/*",
    ":(top,exclude).cxx/*",
    ":(top,exclude)schemas/*",
    ":(top,exclude)*/schemas/*",
)

PYTHON_DIFF_EXCLUDES: tuple[str, ...] = (
    ":(top,exclude)*.lock",
    ":(top,exclude)uv.lock",
    ":(top,exclude)poetry.lock",
    ":(top,exclude)__pycache__/*",
    ":(top,exclude)*/__pycache__/*",
    ":(top,exclude)*.pyc",
    ":(top,exclude).pytest_cache/*",
    ":(top,exclude).ruff_cache/*",
    ":(top,exclude).mypy_cache/*",
    ":(top,exclude).venv/*",
    ":(top,exclude)venv/*",
    ":(top,exclude)dist/*",
    ":(top,exclude)build/*",
    ":(top,exclude)*.egg-info/*",
    ":(top,exclude).env*",
    ":(top,exclude).testmondata*",
)

ANDROID_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/build/**",
    "**/.gradle/**",
    "**/.idea/**",
    "**/.cxx/**",
    "**/ksp/**",
    "**/kapt/**",
    "**/schemas/**",
    "**/snapshots/**",
    "**/*paparazzi*",
    "**/*roborazzi*",
    "**/*compose_metrics*",
    "**/drawable*/*.xml",
    "**/mipmap*/*",
    "**/values-*/strings.xml",
    "**/*.lock",
    "**/*lockfile*",
    "**/*.jar",
    "**/*.aar",
    "**/*.apk",
    "**/*.aab",
    "**/*.klib",
    "**/*.keystore",
    "**/*.jks",
    "**/*.p12",
    "**/*.pem",
    "**/local.properties",
    "**/keystore.properties",
    "**/google-services.json",
    "**/.env*",
    "**/*.webp",
    "**/*.png",
    "**/*.jpg",
    "**/*.svg",
    "**/*.ttf",
    "**/*.otf",
    "**/*.pb.kt",
    "**/*.pb.java",
    "baseline-prof.txt",
    "**/*.prof",
    "**/*.profm",
)

PYTHON_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/*.lock",
    "**/uv.lock",
    "**/poetry.lock",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.pytest_cache/**",
    "**/.ruff_cache/**",
    "**/.mypy_cache/**",
    "**/.venv/**",
    "**/venv/**",
    "**/dist/**",
    "**/build/**",
    "**/*.egg-info/**",
    "**/.env*",
    "**/htmlcov/**",
    "**/.coverage*",
)

GENERIC_REPOMIX_IGNORES: tuple[str, ...] = (
    "**/*.lock",
    "**/*lockfile*",
    "**/.env*",
    "**/dist/**",
    "**/build/**",
    "**/*.png",
    "**/*.jpg",
    "**/*.webp",
)


SENSITIVE_IGNORE_PATTERNS: tuple[str, ...] = (
    "**/.env*",
    "*.env*",
    "**/*.keystore",
    "**/*.jks",
    "**/*.p12",
    "**/*.pem",
    "**/local.properties",
    "**/keystore.properties",
    "**/google-services.json",
)


def _strip_leading_dotslash(value: str) -> str:
    norm = value.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


_SLASH_ORD = ord("/")


def _escape_char_class_char(ch: str) -> str:
    if ch in r"\]^&~[-":
        return "\\" + ch
    return ch


def _is_glob_range_at(pat: str, k: int, last_close: int) -> bool:
    return k + 2 <= last_close and pat[k + 1] == "-" and pat[k + 2] != "]"


def _is_valid_glob_range(start_ch: str, end_ch: str) -> bool:
    start_ord = ord(start_ch)
    end_ord = ord(end_ch)
    return end_ch != "/" and start_ord <= end_ord and not (start_ord <= _SLASH_ORD <= end_ord)


def _parse_glob_class_body(pat: str, start: int, last_close: int) -> tuple[str, int] | None:
    class_parts: list[str] = []
    k = start
    while k <= last_close:
        ch = pat[k]
        if ch == "]" and k > start:
            return "".join(class_parts), k
        if ch == "/":
            return None
        if not _is_glob_range_at(pat, k, last_close):
            class_parts.append(_escape_char_class_char(ch))
            k += 1
            continue
        end = pat[k + 2]
        if not _is_valid_glob_range(ch, end):
            return None
        class_parts.append(f"{_escape_char_class_char(ch)}-{_escape_char_class_char(end)}")
        k += 3
    return None


def _consume_glob_char_class(
    pat: str,
    i: int,
    parts: list[str],
    last_close: int,
) -> int:
    j = i + 1
    negated = j < last_close and pat[j] in ("!", "^")
    if negated:
        j += 1
    if j >= last_close:
        parts.append(r"\[")
        return i + 1

    parsed = _parse_glob_class_body(pat, j, last_close)
    if parsed is None:
        parts.append(r"\[")
        return i + 1
    body, close_idx = parsed
    prefix = "^/" if negated else ""
    parts.append(f"[{prefix}{body}]")
    return close_idx + 1


def _consume_glob_star(pat: str, i: int, parts: list[str]) -> int:
    n = len(pat)
    if i + 1 >= n or pat[i + 1] != "*":
        parts.append("[^/]*")
        return i + 1
    if i + 2 < n and pat[i + 2] == "/":
        parts.append(r"(?:.*/)?")
        return i + 3
    if i > 0 and pat[i - 1] == "/":
        parts[-1] = r"(?:/.*)?"
        return i + 2
    parts.append(".*")
    return i + 2


@lru_cache(maxsize=256)
def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    pat = _strip_leading_dotslash(pattern)
    if not pat:
        return re.compile(r"^$")
    if pat.endswith("/"):
        pat = pat + "**"

    has_prefix = "/" in pat or pat.startswith("**/")
    last_close = pat.rfind("]")
    parts: list[str] = ["^" if has_prefix else r"^(?:.*/)?"]
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch == "*":
            i = _consume_glob_star(pat, i, parts)
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            i = _consume_glob_char_class(pat, i, parts, last_close)
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def match_repo_glob(rel_path: str, pattern: str) -> bool:
    norm = _strip_leading_dotslash(rel_path)
    pat = pattern.strip().replace("\\", "/")
    if not norm or not pat:
        return False
    return bool(_glob_to_regex(pat).match(norm))


def is_ignored_repo_path(rel_path: str, ignore_pattern: str = "") -> bool:
    norm = _strip_leading_dotslash(rel_path)
    if not norm:
        return True
    if norm == ".git" or norm.startswith(".git/"):
        return True
    for sens in SENSITIVE_IGNORE_PATTERNS:
        if match_repo_glob(norm, sens):
            return True
    if ignore_pattern:
        for raw_pat in ignore_pattern.split(","):
            pat = raw_pat.strip()
            if pat and match_repo_glob(norm, pat):
                return True
    return False


def get_repomix_ignores(stack: str, extra_excludes: list[str] | None = None) -> str:
    if stack == "python":
        base = PYTHON_REPOMIX_IGNORES
    elif stack == "android":
        base = ANDROID_REPOMIX_IGNORES
    else:
        base = GENERIC_REPOMIX_IGNORES
    items = list(base)
    if extra_excludes:
        items.extend(extra_excludes)
    return ",".join(dict.fromkeys(items))


def infer_app_packages(project_root: Path, extra_packages: list[str] | None = None) -> list[str]:
    pkgs: list[str] = list(extra_packages or [])
    for cand in (project_root / "app" / "build.gradle.kts", project_root / "app" / "build.gradle"):
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(
                r'(?:namespace|applicationId)(?:[ \t]*=[ \t]*|[ \t]+)["\']([a-zA-Z0-9_.]+)["\']',
                txt,
            ):
                parts = m.group(1).split(".")
                if len(parts) >= 2:
                    pkgs.append(".".join(parts[:2]))
    return list(dict.fromkeys(pkgs))
