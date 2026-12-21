from __future__ import annotations

import re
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
                r'(?:namespace|applicationId)\s*=?\s*["\']([a-zA-Z0-9_.]+)["\']',
                txt,
            ):
                parts = m.group(1).split(".")
                if len(parts) >= 2:
                    pkgs.append(".".join(parts[:2]))
    return list(dict.fromkeys(pkgs))
