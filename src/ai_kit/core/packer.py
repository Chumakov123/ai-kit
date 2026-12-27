from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.git_repo import safe_resolve_repo_path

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


def _collect_safe_entries(
    resolved_root: Path,
    rel_paths: list[str],
    ignore_pattern: str,
) -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    for raw_rel in rel_paths:
        cleaned = raw_rel.strip()
        if not cleaned:
            continue
        resolved = safe_resolve_repo_path(resolved_root, cleaned, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        rel_norm = posix_rel.as_posix()
        if is_ignored_repo_path(rel_norm, ignore_pattern):
            continue
        entries.append((target, rel_norm))
    return entries


def _run_repomix(
    repomix_bin: str,
    resolved_root: Path,
    safe_entries: list[tuple[Path, str]],
    *,
    line_numbers: bool,
    ignore_pattern: str,
) -> str | None:
    cmd = [repomix_bin, "--stdin", "--stdout", "--style", "markdown"]
    if line_numbers:
        cmd.append("--output-show-line-numbers")
    if ignore_pattern:
        cmd.extend(["--ignore", ignore_pattern])
    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=str(resolved_root),
            input="\n".join(rel_norm for _, rel_norm in safe_entries) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(
            f"⚠️  Ошибка запуска repomix ({exc}) — использую встроенный markdown-форматер.",
            file=sys.stderr,
        )
        return None
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.rstrip("\n")
    print(
        f"⚠️  repomix вернул код {res.returncode} — использую встроенный markdown-форматер.",
        file=sys.stderr,
    )
    return None


def _pack_files_fallback(
    safe_entries: list[tuple[Path, str]],
    *,
    line_numbers: bool,
) -> str:
    sections: list[str] = ["# Files"]
    for fp, rel in safe_entries:
        if not fp.is_file():
            continue
        try:
            raw = (
                fp.read_text(encoding="utf-8", errors="replace")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
        except OSError:
            continue
        if line_numbers:
            body = "\n".join(f"{idx:4d}: {ln}" for idx, ln in enumerate(raw.splitlines(), 1))
        else:
            body = raw.rstrip("\n")
        sections.append(f"## File: {rel}\n{code_fence(body, lang_for_path(fp))}")
    return "\n\n".join(sections) if len(sections) > 1 else ""


def pack_files_markdown(
    repo_root: Path,
    rel_paths: list[str],
    *,
    line_numbers: bool = False,
    ignore_pattern: str = "",
) -> str:
    """Pack explicit repo-relative files via repomix, with pure-Python markdown fallback."""
    resolved_root = repo_root.resolve()
    safe_entries = _collect_safe_entries(resolved_root, rel_paths, ignore_pattern)
    if not safe_entries:
        return ""

    repomix_bin = shutil.which("repomix")
    if repomix_bin:
        packed = _run_repomix(
            repomix_bin,
            resolved_root,
            safe_entries,
            line_numbers=line_numbers,
            ignore_pattern=ignore_pattern,
        )
        if packed is not None:
            return packed

    return _pack_files_fallback(safe_entries, line_numbers=line_numbers)
