from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path, PurePosixPath

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "build", ".gradle", "__pycache__", "node_modules"}
)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 5,
    merge_stderr: bool = False,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            check=False,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError):
        return None


def run_cmd_stdout(cmd: list[str], cwd: Path, timeout: int = 5) -> str:
    res = run_cmd(cmd, cwd=cwd, timeout=timeout)
    return res.stdout.strip() if res is not None and res.returncode == 0 else ""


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
    header: str = "### Control SHAs (for ai-apply)",
    item_prefix: str = "",
) -> str:
    if not rel_paths:
        return ""
    if skip_if_over_limit and len(rel_paths) > limit:
        return ""
    from ai_kit.core.foundation.android import is_ignored_repo_path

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
            lines.append(f"{item_prefix}- `{posix_rel.as_posix()}` `[sha:{h}]`")
    if not lines:
        return ""
    return f"{header}\n" + "\n".join(lines)


def is_inside_undo_dir(rel_norm: Path | PurePosixPath) -> bool:
    parts = rel_norm.parts
    return len(parts) >= 2 and parts[0].casefold() == ".ai" and parts[1].casefold() == "undo"


def _is_forbidden_repo_rel(rel: Path | PurePosixPath, *, allow_undo_dir: bool) -> bool:
    parts = rel.parts
    if not parts:
        return True
    if parts[0].casefold() == ".git":
        return True
    return not allow_undo_dir and is_inside_undo_dir(rel)


def _parse_safe_rel_path(raw_rel: str, *, allow_undo_dir: bool) -> PurePosixPath | None:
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
    if _is_forbidden_repo_rel(posix_rel, allow_undo_dir=allow_undo_dir):
        return None
    return posix_rel


def safe_resolve_repo_path(
    repo_root: Path,
    raw_rel: str,
    *,
    reject_symlinks: bool = True,
    allow_undo_dir: bool = False,
) -> tuple[Path, PurePosixPath] | None:
    posix_rel = _parse_safe_rel_path(raw_rel, allow_undo_dir=allow_undo_dir)
    if posix_rel is None:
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

    if _is_forbidden_repo_rel(rel_resolved, allow_undo_dir=allow_undo_dir):
        return None

    return cur, posix_rel


PY_IGNORE_SEGMENTS: tuple[str, ...] = ("/.venv/", "/venv/", "/site-packages/", "/dist-packages/")


def _is_ignored_py_path(norm_path: str) -> bool:
    return any(seg in norm_path for seg in PY_IGNORE_SEGMENTS)


def _rel_if_inside_repo(candidate: Path, repo_root: Path, *, require_file: bool) -> str | None:
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if require_file and not resolved.is_file():
        return None
    if not resolved.is_relative_to(repo_root):
        return None
    rel = resolved.relative_to(repo_root).as_posix()
    return None if _is_ignored_py_path(f"/{rel}") else rel


def _match_known_repo_file(norm: str, all_repo_files_desc: list[str]) -> str | None:
    for rf in all_repo_files_desc:
        if norm == rf or norm.endswith("/" + rf):
            return rf
    return None


def _to_repo_rel(path_str: str, repo_root: Path, all_repo_files_desc: list[str]) -> str | None:
    cleaned = path_str.strip()
    if not cleaned or "://" in cleaned or cleaned.startswith("<"):
        return None

    norm = cleaned.replace("\\", "/")
    if _is_ignored_py_path(norm):
        return None

    resolved_root = repo_root.resolve()
    p = Path(cleaned)
    if not p.is_absolute():
        rel = _rel_if_inside_repo(resolved_root / p, resolved_root, require_file=True)
        if rel is not None:
            return rel
        p = Path("/" + cleaned.lstrip("/"))

    rel = _rel_if_inside_repo(p, resolved_root, require_file=False)
    if rel is not None:
        return rel
    return _match_known_repo_file(norm, all_repo_files_desc)
