from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def run_git(repo_root: Path, args: list[str], timeout: int = 5) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def find_repo_root(start: Path | None = None, *, require_git: bool = True) -> Path | None:
    cwd = (start or Path.cwd()).resolve()
    try:
        res = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    except (subprocess.SubprocessError, OSError):
        pass
    return None if require_git else cwd


def norm_sha8(text: str) -> str:
    normalized = text.replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]


def file_sha8(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return norm_sha8(raw)
    except OSError:
        return None


def find_module_root(repo_root: Path, rel_path: str) -> Path:
    resolved_root = repo_root.resolve()
    p = (resolved_root / rel_path).resolve().parent
    while p != resolved_root and p.is_relative_to(resolved_root):
        if (p / "build.gradle.kts").exists() or (p / "build.gradle").exists():
            return p
        p = p.parent
    return resolved_root


def git_ls_files(repo_root: Path, patterns: list[str] | None = None) -> list[str]:
    args = ["ls-files", *(patterns or [])]
    out = run_git(repo_root, args, timeout=10)
    return [line.strip() for line in out.splitlines() if line.strip()]


def format_sha_block(
    repo_root: Path,
    rel_paths: list[str],
    *,
    limit: int = 30,
    skip_if_over_limit: bool = False,
) -> str:
    if not rel_paths:
        return ""
    if skip_if_over_limit and len(rel_paths) > limit:
        return ""
    resolved_root = repo_root.resolve()
    lines: list[str] = []
    for rel in rel_paths[:limit]:
        try:
            target = (resolved_root / rel).resolve()
        except OSError:
            continue
        if not target.is_relative_to(resolved_root):
            continue
        h = file_sha8(target)
        if h:
            lines.append(f"- `{rel}` `[sha:{h}]`")
    if not lines:
        return ""
    return "### Контрольные SHA (для ai-apply)\n" + "\n".join(lines)