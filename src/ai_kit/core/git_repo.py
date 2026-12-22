from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path, PurePosixPath

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "build", ".gradle", "__pycache__", "node_modules"}
)


def run_git(repo_root: Path, args: list[str], timeout: int = 5) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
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
            encoding="utf-8",
            errors="replace",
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


def walk_repo_files(
    repo_root: Path,
    skip_dirs: set[str] | frozenset[str] = DEFAULT_SKIP_DIRS,
) -> list[str]:
    items: list[str] = []
    for root_dir, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip_dirs]
        for fn in sorted(filenames):
            items.append((Path(root_dir) / fn).relative_to(repo_root).as_posix())
    return items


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
    from ai_kit.core.android import is_ignored_repo_path

    resolved_root = repo_root.resolve()
    lines: list[str] = []
    for rel in rel_paths[:limit]:
        resolved = safe_resolve_repo_path(resolved_root, rel, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        if is_ignored_repo_path(posix_rel.as_posix()):
            continue
        h = file_sha8(target)
        if h:
            lines.append(f"- `{posix_rel.as_posix()}` `[sha:{h}]`")
    if not lines:
        return ""
    return "### Контрольные SHA (для ai-apply)\n" + "\n".join(lines)


def is_inside_undo_dir(rel_norm: Path | PurePosixPath) -> bool:
    parts = rel_norm.parts
    return len(parts) >= 2 and parts[0].casefold() == ".ai" and parts[1].casefold() == "undo"


def safe_resolve_repo_path(
    repo_root: Path,
    raw_rel: str,
    *,
    reject_symlinks: bool = True,
    allow_undo_dir: bool = False,
) -> tuple[Path, PurePosixPath] | None:
    if not isinstance(raw_rel, str):
        return None
    cleaned = raw_rel.strip()
    if not cleaned or "\x00" in cleaned:
        return None
    if len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha():
        return None
    norm = cleaned.replace("\\", "/")
    if norm.startswith("/"):
        return None
    posix_rel = PurePosixPath(norm)
    if posix_rel.is_absolute() or not posix_rel.parts or ".." in posix_rel.parts:
        return None
    if posix_rel.parts[0].casefold() == ".git":
        return None
    if not allow_undo_dir and is_inside_undo_dir(posix_rel):
        return None

    repo_root_resolved = repo_root.resolve()
    cur = repo_root_resolved
    for part in posix_rel.parts:
        cur = cur / part
        if reject_symlinks and cur.is_symlink():
            return None

    try:
        resolved = cur.resolve()
        rel_resolved = resolved.relative_to(repo_root_resolved)
    except (OSError, ValueError):
        return None

    if rel_resolved == Path("."):
        return None
    if rel_resolved.parts and rel_resolved.parts[0].casefold() == ".git":
        return None
    if not allow_undo_dir and is_inside_undo_dir(rel_resolved):
        return None

    return cur, posix_rel