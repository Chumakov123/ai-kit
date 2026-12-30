from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ai_kit.core.git_repo import is_inside_undo_dir, norm_sha8, safe_resolve_repo_path
from ai_kit.core.patcher import FileState, read_safe_repo_bytes

SHA8_RE = re.compile(r"^[0-9a-fA-F]{8}$")
UNDO_DIR_REL = Path(".ai") / "undo"
UNDO_MANIFEST_NAME = "manifest.json"
UNDO_MANIFEST_VERSION = 1
UNDO_MAX_SNAPSHOTS = 20
UNDO_BLOBS_DIR = "blobs"
UndoPlanItem = tuple[Path, PurePosixPath, bool, bytes | None]

__all__ = [
    "SHA8_RE",
    "UNDO_BLOBS_DIR",
    "UNDO_DIR_REL",
    "UNDO_MANIFEST_NAME",
    "UNDO_MANIFEST_VERSION",
    "UNDO_MAX_SNAPSHOTS",
    "UndoMissingBytesError",
    "UndoOutsideRepoError",
    "UndoPlanItem",
    "UndoProtectedPathError",
    "UndoSymlinkError",
    "_remove_empty_parents",
    "_snapshot_sha_lines",
    "_sync_undo_snapshot_shas",
    "create_undo_snapshot",
    "undo_last_patch",
]


class UndoSymlinkError(OSError):
    def __init__(self, undo_rel: str, part: str) -> None:
        super().__init__(f"путь {undo_rel} не должен содержать символические ссылки ({part})")


class UndoOutsideRepoError(OSError):
    def __init__(self, undo_rel: str) -> None:
        super().__init__(f"директория {undo_rel} выходит за пределы репозитория")


class UndoProtectedPathError(OSError):
    def __init__(self, rel_posix: str) -> None:
        super().__init__(f"путь внутри защищённой директории .ai/undo: {rel_posix}")


class UndoMissingBytesError(OSError):
    def __init__(self, rel_posix: str) -> None:
        super().__init__(f"отсутствуют исходные байты для {rel_posix}")


def _sha256_8(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:8]


def _is_valid_posix_rel(raw: object) -> PurePosixPath | None:
    if not isinstance(raw, str) or not raw or "\\" in raw or "\x00" in raw:
        return None
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        return None
    p = PurePosixPath(raw)
    if p.is_absolute() or not p.parts or ".." in p.parts:
        return None
    return p


def _list_undo_snapshots(undo_root: Path) -> list[Path]:
    if not undo_root.is_dir():
        return []
    return sorted(
        (p for p in undo_root.iterdir() if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.name,
    )


def _prune_undo_snapshots(undo_root: Path, keep: int = UNDO_MAX_SNAPSHOTS) -> None:
    snapshots = _list_undo_snapshots(undo_root)
    for old_snap in snapshots[: max(0, len(snapshots) - keep)]:
        shutil.rmtree(old_snap, ignore_errors=True)


def _resolve_undo_root(repo_root: Path) -> Path:
    repo_root_resolved = repo_root.resolve()
    undo_rel_posix = UNDO_DIR_REL.as_posix()
    cur = repo_root_resolved
    for part in UNDO_DIR_REL.parts:
        cur = cur / part
        if cur.is_symlink():
            raise UndoSymlinkError(undo_rel_posix, part)
    undo_resolved = cur.resolve()
    try:
        undo_resolved.relative_to(repo_root_resolved)
    except ValueError as exc:
        raise UndoOutsideRepoError(undo_rel_posix) from exc
    return undo_resolved


def _write_manifest_json(manifest_path: Path, manifest: dict[str, object]) -> None:
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    manifest_path.write_text(text, encoding="utf-8")


def _write_snapshot_entries(
    snap_dir: Path,
    pending_writes: list[tuple[Path, Path, FileState, bytes]],
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for idx, (_, rel_norm, st, out_bytes) in enumerate(pending_writes, 1):
        rel_posix = rel_norm.as_posix()
        if is_inside_undo_dir(rel_norm):
            raise UndoProtectedPathError(rel_posix)
        blob_rel: str | None = None
        if st.existed:
            if st.orig_bytes is None:
                raise UndoMissingBytesError(rel_posix)
            blob_rel = f"{UNDO_BLOBS_DIR}/{idx:04d}.bin"
            blob_path = snap_dir / UNDO_BLOBS_DIR / f"{idx:04d}.bin"
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            blob_path.write_bytes(st.orig_bytes)
        entry: dict[str, object] = {
            "rel_path": rel_posix,
            "existed": st.existed,
            "blob": blob_rel,
            "after_sha8": None if st.deleted else _sha256_8(out_bytes),
        }
        if st.deleted:
            entry["deleted"] = True
        entries.append(entry)
    return entries


def _write_snapshot_payload(
    snap_dir: Path,
    now: datetime,
    pending_writes: list[tuple[Path, Path, FileState, bytes]],
) -> None:
    manifest: dict[str, object] = {
        "version": UNDO_MANIFEST_VERSION,
        "created_at": now.isoformat().replace("+00:00", "Z"),
        "entries": _write_snapshot_entries(snap_dir, pending_writes),
    }
    _write_manifest_json(snap_dir / UNDO_MANIFEST_NAME, manifest)


def create_undo_snapshot(
    repo_root: Path,
    pending_writes: list[tuple[Path, Path, FileState, bytes]],
) -> Path:
    undo_root = _resolve_undo_root(repo_root)
    now = datetime.now(UTC)
    snap_dir = undo_root / f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{secrets.token_hex(4)}"
    snap_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_snapshot_payload(snap_dir, now, pending_writes)
    except Exception:
        shutil.rmtree(snap_dir, ignore_errors=True)
        raise
    _prune_undo_snapshots(undo_root, UNDO_MAX_SNAPSHOTS)
    return snap_dir


def _validate_undo_target(
    repo_root_resolved: Path, raw_rel: object
) -> tuple[Path, PurePosixPath] | None:
    posix_rel = _is_valid_posix_rel(raw_rel)
    if posix_rel is None:
        return None
    cur = repo_root_resolved
    for part in posix_rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    try:
        rel_norm = cur.resolve().relative_to(repo_root_resolved)
    except ValueError:
        return None
    if rel_norm == Path(".") or (
        len(rel_norm.parts) == 1 and rel_norm.parts[0].casefold() == ".ai"
    ):
        return None
    if is_inside_undo_dir(rel_norm) or is_inside_undo_dir(posix_rel):
        return None
    return cur, posix_rel


def _is_empty_dir(path: Path) -> bool:
    try:
        next(path.iterdir())
    except StopIteration:
        return True
    except OSError:
        return False
    return False


def _remove_empty_parents(start_dir: Path, repo_root_resolved: Path) -> None:
    cur = start_dir
    while cur != repo_root_resolved:
        try:
            rel = cur.relative_to(repo_root_resolved)
        except ValueError:
            break
        if len(rel.parts) == 1 and rel.parts[0].casefold() == ".ai":
            break
        if cur.is_symlink() or not cur.is_dir() or not _is_empty_dir(cur):
            break
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def _load_latest_snapshot(repo_root_resolved: Path) -> tuple[Path, Path] | None:
    try:
        undo_root = _resolve_undo_root(repo_root_resolved)
    except OSError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return None
    snapshots = _list_undo_snapshots(undo_root)
    if not snapshots:
        print("ℹ️  Нет снапшотов для отката в .ai/undo/.", file=sys.stderr)
        return None
    snap_dir = snapshots[-1]
    snap_dir_resolved = snap_dir.resolve()
    try:
        snap_dir_resolved.relative_to(undo_root)
    except ValueError:
        print(f"❌ Снапшот вне директории .ai/undo/: {snap_dir.name}", file=sys.stderr)
        return None
    return snap_dir, snap_dir_resolved


def _load_undo_manifest_entries(snap_dir: Path, snap_dir_resolved: Path) -> list[object] | None:
    manifest_path = snap_dir / UNDO_MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        print(f"❌ Повреждённый снапшот {snap_dir.name}: отсутствует manifest.json.", file=sys.stderr)
        return None
    try:
        raw = read_safe_repo_bytes(snap_dir_resolved, snap_dir_resolved / UNDO_MANIFEST_NAME)
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"❌ Не удалось прочитать manifest.json в {snap_dir.name}: {exc}", file=sys.stderr)
        return None
    if not isinstance(manifest, dict):
        print(f"❌ Повреждённый manifest.json в {snap_dir.name}: ожидался объект JSON.", file=sys.stderr)
        return None
    version = manifest.get("version")
    if type(version) is not int or version != UNDO_MANIFEST_VERSION:
        print(f"❌ Неподдерживаемая версия manifest.json в {snap_dir.name}: {version!r}.", file=sys.stderr)
        return None
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        print(
            f"❌ Повреждённый manifest.json в {snap_dir.name}: пустой или некорректный список entries.",
            file=sys.stderr,
        )
        return None
    return entries


def _read_snapshot_blob(
    snap_dir_resolved: Path, snap_name: str, idx: int, blob_raw: object
) -> tuple[bool, bytes | None]:
    blob_rel = _is_valid_posix_rel(blob_raw)
    if blob_rel is None:
        print(f"❌ [{idx}] Некорректный путь блоба в {snap_name}: {blob_raw!r}", file=sys.stderr)
        return False, None
    cur_blob = snap_dir_resolved
    for part in blob_rel.parts:
        cur_blob = cur_blob / part
        if cur_blob.is_symlink():
            print(f"❌ [{idx}] Блоб не должен быть символической ссылкой: {blob_raw}", file=sys.stderr)
            return False, None
    blob_resolved = cur_blob.resolve()
    try:
        blob_resolved.relative_to(snap_dir_resolved)
    except ValueError:
        print(f"❌ [{idx}] Путь блоба выходит за пределы снапшота: {blob_raw}", file=sys.stderr)
        return False, None
    if not blob_resolved.is_file():
        print(f"❌ [{idx}] Отсутствует файл блоба в {snap_name}: {blob_raw}", file=sys.stderr)
        return False, None
    try:
        return True, read_safe_repo_bytes(snap_dir_resolved, blob_resolved)
    except OSError as exc:
        print(f"❌ [{idx}] Ошибка чтения блоба {blob_raw}: {exc}", file=sys.stderr)
        return False, None


_EntryHeader = tuple[dict[str, object], Path, PurePosixPath, bool, str | None, bool]


def _matches_created_target(
    target: Path,
    rel_str: str,
    rel_lower: str,
    c_target: Path,
    c_posix: PurePosixPath,
) -> bool:
    c_str = c_posix.as_posix()
    c_lower = c_str.lower()
    if c_str.startswith(rel_str + "/"):
        return True
    if os.name == "nt" and (
        rel_lower == c_lower or c_lower.startswith(rel_lower + "/")
    ):
        return True
    with suppress(OSError):
        if os.path.samefile(target, c_target):
            return True
    with suppress(OSError):
        for parent in c_target.parents:
            if len(parent.parts) < len(target.parts):
                break
            if os.path.samefile(target, parent):
                return True
    return False


def _collides_with_created_entry(
    target: Path,
    posix_rel: PurePosixPath,
    created_targets: list[tuple[Path, PurePosixPath]],
) -> bool:
    rel_str = posix_rel.as_posix()
    rel_lower = rel_str.lower()
    return any(
        _matches_created_target(target, rel_str, rel_lower, c_target, c_posix)
        for c_target, c_posix in created_targets
    )


def _has_created_descendant(
    target: Path,
    posix_rel: PurePosixPath,
    created_targets: list[tuple[Path, PurePosixPath]],
) -> bool:
    rel_str = posix_rel.as_posix()
    rel_prefix = rel_str + "/"
    rel_lower_prefix = rel_str.lower() + "/"
    for c_target, c_posix in created_targets:
        c_str = c_posix.as_posix()
        if c_str.startswith(rel_prefix):
            return True
        if os.name == "nt" and c_str.lower().startswith(rel_lower_prefix):
            return True
        with suppress(OSError):
            for parent in c_target.parents:
                if len(parent.parts) < len(target.parts):
                    break
                if os.path.samefile(target, parent):
                    return True
    return False


def _check_target_drift(
    repo_root_resolved: Path,
    idx: int,
    target: Path,
    posix_rel: PurePosixPath,
    after_sha8: str | None,
    *,
    deleted: bool = False,
    created_targets: list[tuple[Path, PurePosixPath]] | None = None,
) -> bool:
    if deleted:
        if target.exists():
            if created_targets and _collides_with_created_entry(
                target, posix_rel, created_targets
            ):
                return True
            print(
                f"❌ [{idx}] Откат отклонён: удалённый файл {posix_rel} снова существует на диске "
                "(обход: --ignore-sha или --force-write).",
                file=sys.stderr,
            )
            return False
        return True
    if not target.exists():
        print(
            f"❌ [{idx}] Откат отклонён: файл {posix_rel} отсутствует после патча "
            f"(ожидался sha:{after_sha8}; обход: --ignore-sha или --force-write).",
            file=sys.stderr,
        )
        return False
    try:
        cur_bytes = read_safe_repo_bytes(repo_root_resolved, target)
    except OSError as exc:
        print(f"❌ [{idx}] Не удалось прочитать {posix_rel}: {exc}", file=sys.stderr)
        return False
    cur_sha8 = _sha256_8(cur_bytes)
    if cur_sha8 != after_sha8:
        print(
            f"❌ [{idx}] Откат отклонён: файл {posix_rel} изменён после патча "
            f"(ожидался sha:{after_sha8}, на диске sha:{cur_sha8}; обход: --ignore-sha или --force-write).",
            file=sys.stderr,
        )
        return False
    return True


def _validate_entry_header(
    repo_root_resolved: Path,
    snap_name: str,
    idx: int,
    entry: object,
    seen_paths: set[PurePosixPath],
) -> tuple[dict[str, object], Path, PurePosixPath, bool, str | None, bool] | None:
    if not isinstance(entry, dict):
        print(f"❌ [{idx}] Некорректная запись в manifest.json ({snap_name}).", file=sys.stderr)
        return None
    validated = _validate_undo_target(repo_root_resolved, entry.get("rel_path"))
    if validated is None:
        print(
            f"❌ [{idx}] Небезопасный или некорректный путь в снапшоте "
            f"{snap_name}: {entry.get('rel_path')!r}",
            file=sys.stderr,
        )
        return None
    target, posix_rel = validated
    if posix_rel in seen_paths:
        print(f"❌ [{idx}] Дублирующийся путь в manifest.json ({snap_name}): {posix_rel}", file=sys.stderr)
        return None
    seen_paths.add(posix_rel)
    existed = entry.get("existed")
    if not isinstance(existed, bool):
        print(f"❌ [{idx}] Некорректное поле existed в {snap_name}: {posix_rel}", file=sys.stderr)
        return None
    deleted = entry.get("deleted", False)
    if not isinstance(deleted, bool):
        print(f"❌ [{idx}] Некорректное поле deleted в {snap_name}: {posix_rel}", file=sys.stderr)
        return None
    raw_sha = entry.get("after_sha8")
    if deleted:
        if not existed:
            print(
                f"❌ [{idx}] Некорректное сочетание existed=False и deleted=True в "
                f"{snap_name}: {posix_rel}",
                file=sys.stderr,
            )
            return None
        if raw_sha is not None:
            print(
                f"❌ [{idx}] Для удалённого файла ожидалось after_sha8=null в "
                f"{snap_name}: {posix_rel}",
                file=sys.stderr,
            )
            return None
        after_sha8: str | None = None
    else:
        if not isinstance(raw_sha, str) or not SHA8_RE.fullmatch(raw_sha):
            print(f"❌ [{idx}] Некорректное поле after_sha8 в {snap_name}: {posix_rel}", file=sys.stderr)
            return None
        after_sha8 = raw_sha.lower()
    return entry, target, posix_rel, existed, after_sha8, deleted


def _parse_manifest_entry(
    repo_root_resolved: Path,
    snap_dir_resolved: Path,
    snap_name: str,
    idx: int,
    header: _EntryHeader,
    *,
    created_targets: list[tuple[Path, PurePosixPath]],
    skip_sha: bool,
) -> UndoPlanItem | None:
    entry_dict, target, posix_rel, existed, after_sha8, deleted = header
    blob_raw = entry_dict.get("blob")
    orig_bytes: bytes | None = None
    if existed:
        ok, orig_bytes = _read_snapshot_blob(snap_dir_resolved, snap_name, idx, blob_raw)
        if not ok:
            return None
    elif blob_raw is not None:
        print(f"❌ [{idx}] Некорректный blob для созданного файла в {snap_name}: {posix_rel}", file=sys.stderr)
        return None
    if target.exists() and target.is_dir():
        has_descendant = existed and _has_created_descendant(
            target, posix_rel, created_targets
        )
        if not has_descendant:
            print(f"❌ [{idx}] Целевой путь является директорией: {posix_rel}", file=sys.stderr)
            return None
    if not skip_sha and not _check_target_drift(
        repo_root_resolved,
        idx,
        target,
        posix_rel,
        after_sha8,
        deleted=deleted,
        created_targets=created_targets,
    ):
        return None
    return target, posix_rel, existed, orig_bytes


def _build_undo_plan(
    repo_root_resolved: Path,
    snap_dir_resolved: Path,
    snap_name: str,
    entries: list[object],
    *,
    skip_sha: bool,
) -> list[UndoPlanItem] | None:
    seen_paths: set[PurePosixPath] = set()
    headers: list[tuple[int, _EntryHeader]] = []
    for idx, entry in enumerate(entries, 1):
        header = _validate_entry_header(repo_root_resolved, snap_name, idx, entry, seen_paths)
        if header is None:
            return None
        headers.append((idx, header))
    created_targets = [
        (target, posix_rel)
        for _, (_, target, posix_rel, existed, _, _) in headers
        if not existed
    ]
    plan: list[UndoPlanItem] = []
    for idx, parsed_header in headers:
        item = _parse_manifest_entry(
            repo_root_resolved,
            snap_dir_resolved,
            snap_name,
            idx,
            parsed_header,
            created_targets=created_targets,
            skip_sha=skip_sha,
        )
        if item is None:
            return None
        plan.append(item)
    return plan


def _apply_undo_plan(plan: list[UndoPlanItem], repo_root_resolved: Path) -> None:
    deletes = [item for item in plan if not item[2]]
    restores = [item for item in plan if item[2]]
    for target, posix_rel, _, _ in deletes:
        if target.exists():
            target.unlink()
            print(f"   🗑️  удалён {posix_rel}")
        else:
            print(f"   ℹ️  уже отсутствует {posix_rel}")
        _remove_empty_parents(target.parent, repo_root_resolved)
    for target, posix_rel, _, orig_bytes in restores:
        if orig_bytes is None:
            raise UndoMissingBytesError(posix_rel.as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(orig_bytes)
        print(f"   🔄 восстановлен {posix_rel}")


def _print_undo_dry_run(plan: list[UndoPlanItem], snap_name: str) -> int:
    for idx, (_, posix_rel, existed, _) in enumerate(plan, 1):
        print(f"🔎 [{idx}] Dry-run OK [{'RESTORE' if existed else 'DELETE'}]: {posix_rel}")
    print(f"Итого (--undo dry-run): файлов {len(plan)}, снапшот {snap_name} сохранён.")
    return 0


def undo_last_patch(
    repo_root: Path,
    *,
    dry_run: bool = False,
    ignore_sha: bool = False,
    force_write: bool = False,
) -> int:
    repo_root_resolved = repo_root.resolve()
    snap_info = _load_latest_snapshot(repo_root_resolved)
    if snap_info is None:
        return 1
    snap_dir, snap_dir_resolved = snap_info
    entries = _load_undo_manifest_entries(snap_dir, snap_dir_resolved)
    if entries is None:
        return 1
    plan = _build_undo_plan(
        repo_root_resolved, snap_dir_resolved, snap_dir.name, entries, skip_sha=ignore_sha or force_write
    )
    if plan is None:
        return 1
    if dry_run:
        return _print_undo_dry_run(plan, snap_dir.name)
    print(f"↩️  Откат снапшота {snap_dir.name}:")
    try:
        _apply_undo_plan(plan, repo_root_resolved)
    except OSError as exc:
        print(f"❌ Ошибка при откате файлов (снапшот {snap_dir.name} сохранён): {exc}", file=sys.stderr)
        return 1
    try:
        shutil.rmtree(snap_dir)
    except OSError as exc:
        print(f"⚠️  Файлы откачены, но не удалось удалить снапшот {snap_dir.name}: {exc}", file=sys.stderr)
        return 1
    print(f"Итого (--undo): откачено {len(plan)}, снапшот {snap_dir.name} удалён.")
    return 0


def _read_manifest_dict(manifest_path: Path) -> dict[str, object] | None:
    if manifest_path.parent.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
        return None
    try:
        raw = read_safe_repo_bytes(manifest_path.parent, manifest_path)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _format_entry_sha_line(repo_root: Path, entry: object) -> str | None:
    if not isinstance(entry, dict):
        return None
    rel_p = entry.get("rel_path")
    if not isinstance(rel_p, str) or not rel_p:
        return None
    resolved = safe_resolve_repo_path(repo_root, rel_p, reject_symlinks=True)
    if resolved is None or not resolved[0].is_file():
        return None
    try:
        raw_text = read_safe_repo_bytes(repo_root, resolved[0]).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return f"- `{resolved[1].as_posix()}` `[sha:{norm_sha8(raw_text)}]`"


def _snapshot_sha_lines(repo_root: Path, undo_snapshot: Path | None) -> list[str]:
    if undo_snapshot is None:
        return []
    manifest = _read_manifest_dict(undo_snapshot / UNDO_MANIFEST_NAME)
    entries = manifest.get("entries") if manifest is not None else None
    if not isinstance(entries, list):
        return []
    return [line for entry in entries if (line := _format_entry_sha_line(repo_root, entry)) is not None]


def _updated_entry_sha8(repo_root: Path, entry: object, target_set: set[str]) -> str | None:
    if not isinstance(entry, dict):
        return None
    rel_p = entry.get("rel_path")
    if not isinstance(rel_p, str) or rel_p not in target_set:
        return None
    resolved = safe_resolve_repo_path(repo_root, rel_p, reject_symlinks=True)
    if resolved is None or not resolved[0].is_file():
        return None
    try:
        data = read_safe_repo_bytes(repo_root, resolved[0])
    except OSError:
        return None
    new_sha = _sha256_8(data)
    return new_sha if entry.get("after_sha8") != new_sha else None


def _sync_undo_snapshot_shas(repo_root: Path, snap_dir: Path, targets: list[str]) -> None:
    manifest_path = snap_dir / UNDO_MANIFEST_NAME
    manifest = _read_manifest_dict(manifest_path)
    entries = manifest.get("entries") if manifest is not None else None
    if manifest is None or not isinstance(entries, list):
        return
    target_set = set(targets)
    changed = False
    for entry in entries:
        new_sha = _updated_entry_sha8(repo_root, entry, target_set)
        if new_sha is not None and isinstance(entry, dict):
            entry["after_sha8"] = new_sha
            changed = True
    if changed:
        with suppress(OSError):
            _write_manifest_json(manifest_path, manifest)
