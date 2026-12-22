from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from ai_kit.core.android import is_ignored_repo_path

_LANG_BY_EXT: dict[str, str] = {
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".java": "java",
    ".py": "python",
    ".toml": "toml",
    ".xml": "xml",
    ".json": "json",
    ".md": "markdown",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".sh": "bash",
}


def lang_for_path(path: Path) -> str:
    return _LANG_BY_EXT.get(path.suffix.lower(), "")


def code_fence(content: str, lang: str = "") -> str:
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", content)), default=0)
    fence = "`" * max(3, max_ticks + 1)
    return f"{fence}{lang}\n{content}\n{fence}"


def pack_files_markdown(
    repo_root: Path,
    rel_paths: list[str],
    *,
    line_numbers: bool = False,
    ignore_pattern: str = "",
) -> str:
    """Pack explicit repo-relative files via repomix, with pure-Python markdown fallback."""
    clean_paths = [p.strip() for p in rel_paths if p.strip()]
    if not clean_paths:
        return ""

    repomix_bin = shutil.which("repomix")
    if repomix_bin:
        cmd = [repomix_bin, "--stdin", "--stdout", "--style", "markdown"]
        if line_numbers:
            cmd.append("--output-show-line-numbers")
        if ignore_pattern:
            cmd.extend(["--ignore", ignore_pattern])
        try:
            res = subprocess.run(
                cmd,
                check=False,
                cwd=str(repo_root),
                input="\n".join(clean_paths) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.rstrip("\n")
            print(
                f"⚠️  repomix вернул код {res.returncode} — использую встроенный markdown-форматер.",
                file=sys.stderr,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(
                f"⚠️  Ошибка запуска repomix ({exc}) — использую встроенный markdown-форматер.",
                file=sys.stderr,
            )

    resolved_root = repo_root.resolve()
    sections: list[str] = ["# Files"]
    for rel in clean_paths:
        try:
            fp = (resolved_root / rel).resolve()
        except OSError:
            continue
        if not fp.is_relative_to(resolved_root) or not fp.is_file():
            continue
        rel_norm = fp.relative_to(resolved_root).as_posix()
        if is_ignored_repo_path(rel_norm, ignore_pattern):
            continue
        raw = fp.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        if line_numbers:
            lines = raw.splitlines()
            body = "\n".join(f"{idx:4d}: {ln}" for idx, ln in enumerate(lines, 1))
        else:
            body = raw.rstrip("\n")
        lang = lang_for_path(fp)
        sections.append(f"## File: {rel}\n{code_fence(body, lang)}")
    return "\n\n".join(sections) if len(sections) > 1 else ""
