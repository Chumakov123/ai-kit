from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ai_kit.commands import diff as diff_mod
from ai_kit.core.cli_io import estimate_tokens, should_use_stdout
from ai_kit.core.clipboard import notify_user, read_clipboard, write_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    BLOCK_SEP_MARKER,
    CONTENT_END_MARKER,
    CONTENT_START_MARKER,
    SEARCH_END_MARKER,
    SEARCH_START_MARKER,
    fence_for_text,
    is_outgoing_prompt,
    is_patch_payload,
    is_request_payload,
    normalize_newlines,
)
from ai_kit.core.git_repo import (
    find_repo_root,
    is_inside_undo_dir,
    norm_sha8,
    safe_resolve_repo_path,
)
from ai_kit.core.request import execute_request_text
from ai_kit.core.task_plan import (
    TASK_FILE_REL,
    archive_plan,
    load_task_plan,
    mark_plan_step_done,
)
from ai_kit.core.toolchains import find_gradle_runner, resolve_venv_bin
from ai_kit.core.verify_output import (
    check_python_syntax,
    collect_snapshot_py_files,
    compact_verify_error,
    format_search_miss_hint,
)

DIRECTIVE_LINE_RE = re.compile(r"^(FILE|WRITE|NEW_FILE):\s*(.+?)[ \t]*$")
HEADING_FILE_RE = re.compile(r"^#{1,4}\s*`?([^\s`]+\.[a-zA-Z0-9]+)`?[ \t]*$")
SHA_SUFFIX_RE = re.compile(r"\s+\[sha:([0-9a-fA-F]{7,64})\]\s*$")
SHA8_RE = re.compile(r"^[0-9a-fA-F]{8}$")

UNDO_DIR_REL = Path(".ai") / "undo"
UNDO_MANIFEST_NAME = "manifest.json"
UNDO_MANIFEST_VERSION = 1
UNDO_MAX_SNAPSHOTS = 20
UNDO_BLOBS_DIR = "blobs"


@dataclass(slots=True)
class PatchOp:
    op_type: str       # "PATCH" | "WRITE" | "ERROR"
    directive: str     # "FILE" | "WRITE" | "NEW_FILE"
    rel_path: str | None
    expected_sha: str | None
    search_block: str
    replace_block: str
    error: str = ""


@dataclass(slots=True)
class FileState:
    content: str
    orig: str | None
    eol: str
    existed: bool
    written: bool
    orig_bytes: bytes | None = None


@dataclass(slots=True)
class AppliedOp:
    idx: int
    kind: str          # "PATCH" | "CREATE" | "OVERWRITE"
    target: Path
    rel: str
    line: int
    tier: str


def _parse_directive_target(raw_path: str) -> tuple[str, str | None]:
    path = raw_path.strip()
    sha: str | None = None
    sm = SHA_SUFFIX_RE.search(path)
    if sm:
        sha = sm.group(1).lower()
        path = path[: sm.start()].strip()
    return path.strip("`").strip(), sha


def parse_patch_ops(text: str) -> list[PatchOp]:
    normalized = normalize_newlines(text)
    if not normalized.strip():
        return []

    ops: list[PatchOp] = []
    state = "IDLE"  # "IDLE" | "IN_SEARCH" | "IN_REPLACE" | "IN_CONTENT"
    cur_kind: str | None = None
    cur_file: str | None = None
    cur_sha: str | None = None
    pending_directive = False
    search_lines: list[str] = []
    replace_lines: list[str] = []
    content_lines: list[str] = []

    def _emit_error(reason: str = "") -> None:
        ops.append(
            PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", "", error=reason)
        )

    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")

        if state == "IDLE":
            if stripped == SEARCH_START_MARKER:
                pending_directive = False
                search_lines = []
                state = "IN_SEARCH"
                continue
            if stripped == CONTENT_START_MARKER:
                pending_directive = False
                content_lines = []
                state = "IN_CONTENT"
                continue
            if stripped in (BLOCK_SEP_MARKER, SEARCH_END_MARKER, CONTENT_END_MARKER):
                pending_directive = False
                _emit_error(f"лишний маркер '{stripped}' вне блока")
                continue

            dm = DIRECTIVE_LINE_RE.match(line)
            if dm:
                if pending_directive:
                    _emit_error()
                cur_kind = dm.group(1)
                cur_file, cur_sha = _parse_directive_target(dm.group(2))
                pending_directive = True
                continue

            hm = HEADING_FILE_RE.match(line)
            if hm:
                if pending_directive:
                    _emit_error()
                cur_kind = "FILE"
                cur_file = hm.group(1).strip("`").strip()
                cur_sha = None
                pending_directive = False
                continue

        elif state == "IN_SEARCH":
            if stripped == BLOCK_SEP_MARKER:
                replace_lines = []
                state = "IN_REPLACE"
            elif stripped == SEARCH_START_MARKER:
                _emit_error("незакрытый SEARCH-блок перед новым SEARCH")
                search_lines = []
            elif stripped == CONTENT_START_MARKER:
                _emit_error("незакрытый SEARCH-блок перед CONTENT")
                content_lines = []
                state = "IN_CONTENT"
            elif stripped == SEARCH_END_MARKER:
                _emit_error(f"закрывающий маркер '{SEARCH_END_MARKER}' без разделителя '{BLOCK_SEP_MARKER}'")
                state = "IDLE"
            elif stripped == CONTENT_END_MARKER:
                _emit_error(f"неожиданный маркер '{CONTENT_END_MARKER}' внутри SEARCH-блока")
                state = "IDLE"
            else:
                search_lines.append(line)

        elif state == "IN_REPLACE":
            if stripped == SEARCH_END_MARKER:
                ops.append(
                    PatchOp(
                        "PATCH",
                        cur_kind or "FILE",
                        cur_file,
                        cur_sha,
                        "\n".join(search_lines),
                        "\n".join(replace_lines),
                    )
                )
                search_lines = []
                replace_lines = []
                state = "IDLE"
            elif stripped == BLOCK_SEP_MARKER:
                _emit_error(f"лишний разделитель '{BLOCK_SEP_MARKER}' внутри REPLACE-блока")
                search_lines = []
                replace_lines = []
                state = "IDLE"
            elif stripped == SEARCH_START_MARKER:
                _emit_error("незакрытый REPLACE-блок перед новым SEARCH")
                search_lines = []
                replace_lines = []
                state = "IN_SEARCH"
            elif stripped == CONTENT_START_MARKER:
                _emit_error("незакрытый REPLACE-блок перед CONTENT")
                search_lines = []
                replace_lines = []
                content_lines = []
                state = "IN_CONTENT"
            elif stripped == CONTENT_END_MARKER:
                _emit_error(f"неожиданный маркер '{CONTENT_END_MARKER}' внутри REPLACE-блока")
                search_lines = []
                replace_lines = []
                state = "IDLE"
            else:
                replace_lines.append(line)

        else:  # IN_CONTENT
            if stripped == CONTENT_END_MARKER:
                ops.append(
                    PatchOp(
                        "WRITE",
                        cur_kind or "",
                        cur_file,
                        cur_sha,
                        "",
                        "\n".join(content_lines),
                    )
                )
                content_lines = []
                state = "IDLE"
            elif stripped == CONTENT_START_MARKER:
                _emit_error("незакрытый CONTENT-блок перед новым CONTENT")
                content_lines = []
            elif stripped == SEARCH_START_MARKER:
                _emit_error("незакрытый CONTENT-блок перед SEARCH")
                content_lines = []
                search_lines = []
                state = "IN_SEARCH"
            elif stripped == BLOCK_SEP_MARKER:
                _emit_error(f"лишний разделитель '{BLOCK_SEP_MARKER}' внутри CONTENT-блока")
                content_lines = []
                state = "IDLE"
            elif stripped == SEARCH_END_MARKER:
                _emit_error(f"неожиданный маркер '{SEARCH_END_MARKER}' внутри CONTENT-блока")
                content_lines = []
                state = "IDLE"
            else:
                content_lines.append(line)

    if state == "IN_SEARCH":
        _emit_error("незакрытый SEARCH-блок")
    elif state == "IN_REPLACE":
        _emit_error("незакрытый REPLACE-блок")
    elif state == "IN_CONTENT":
        _emit_error("незакрытый CONTENT-блок")
    elif pending_directive:
        _emit_error()

    return ops


def _first_diff_offset(search_s: str, replace_s: str) -> int:
    s_lines = search_s.splitlines()
    r_lines = replace_s.splitlines()
    for idx in range(min(len(s_lines), len(r_lines))):
        if s_lines[idx] != r_lines[idx]:
            return idx
    return min(len(s_lines), len(r_lines))


def _format_link(target: Path, line_no: int, *, is_jetbrains: bool) -> str:
    label = f"{target.name}:{line_no}"
    if is_jetbrains or not sys.stdout.isatty():
        return label
    return f"\033]8;;{target.as_uri()}\033\\{label}\033]8;;\033\\"


def _leading_ws(s: str) -> str:
    return s[: len(s) - len(s.lstrip(" \t"))]


def find_indent_agnostic_match(
    content: str, search_block: str
) -> tuple[tuple[int, int, str, str] | None, int]:
    c_lines = content.splitlines(keepends=True)
    s_lines = search_block.splitlines()
    s_non_empty = [line for line in s_lines if line.strip()]
    if not s_non_empty or len(s_lines) > len(c_lines):
        return None, 0

    s_base_ws = min((_leading_ws(line) for line in s_non_empty), key=len)
    s_base_len = len(s_base_ws)
    s_norm = [("" if not line.strip() else line[s_base_len:].rstrip()) for line in s_lines]

    matches: list[tuple[int, str]] = []
    n = len(s_lines)
    for start in range(len(c_lines) - n + 1):
        window = c_lines[start : start + n]
        w_non_empty = [line.rstrip("\r\n") for line in window if line.strip()]
        if len(w_non_empty) != len(s_non_empty):
            continue
        w_base_ws = min((_leading_ws(line) for line in w_non_empty), key=len)
        w_base_len = len(w_base_ws)
        ok = True
        for wl, sn in zip(window, s_norm):
            w_stripped = wl.rstrip("\r\n")
            if not w_stripped.strip():
                if sn != "":
                    ok = False
                    break
            elif w_stripped[w_base_len:].rstrip() != sn:
                ok = False
                break
        if ok:
            matches.append((start, w_base_ws))
            if len(matches) > 1:
                break

    if len(matches) != 1:
        return None, len(matches)

    start, w_base_ws = matches[0]
    return (start, n, s_base_ws, w_base_ws), 1


def find_trimmed_eol_match(content: str, search_block: str) -> tuple[tuple[int, int] | None, int]:
    c_lines = [line.rstrip("\r\n").rstrip() for line in content.splitlines()]
    s_lines = [line.rstrip() for line in search_block.splitlines()]
    n = len(s_lines)
    if n == 0 or n > len(c_lines):
        return None, 0

    matches: list[int] = []
    for start in range(len(c_lines) - n + 1):
        if c_lines[start : start + n] == s_lines:
            matches.append(start)
            if len(matches) > 1:
                break

    if len(matches) != 1:
        return None, len(matches)
    return (matches[0], n), 1


def reindent_replace(replace_block: str, s_base_ws: str, w_base_ws: str) -> str:
    if replace_block == "":
        return ""
    s_len, w_len = len(s_base_ws), len(w_base_ws)
    out: list[str] = []
    for line in replace_block.splitlines():
        if not line.strip():
            out.append("")
        elif s_len == 0:
            out.append(w_base_ws + line)
        elif line.startswith(s_base_ws):
            out.append(w_base_ws + line[s_len:])
        elif w_len >= s_len:
            out.append(w_base_ws[: w_len - s_len] + line)
        else:
            drop = min(s_len - w_len, len(_leading_ws(line)))
            out.append(line[drop:])
    return "\n".join(out)


def _load_target(file_states: dict[Path, FileState], target: Path) -> FileState:
    if target not in file_states:
        raw_bytes = target.read_bytes()
        raw_str = raw_bytes.decode("utf-8")
        eol = "\r\n" if "\r\n" in raw_str else "\n"
        norm = raw_str.replace("\r\n", "\n")
        file_states[target] = FileState(
            content=norm,
            orig=norm,
            eol=eol,
            existed=True,
            written=False,
            orig_bytes=raw_bytes,
        )
    return file_states[target]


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
    if len(snapshots) <= keep:
        return
    for old_snap in snapshots[: len(snapshots) - keep]:
        shutil.rmtree(old_snap, ignore_errors=True)


def _resolve_undo_root(repo_root: Path) -> Path:
    repo_root_resolved = repo_root.resolve()
    cur = repo_root_resolved
    for part in UNDO_DIR_REL.parts:
        cur = cur / part
        if cur.is_symlink():
            raise OSError(
                f"путь {UNDO_DIR_REL.as_posix()} не должен содержать символические ссылки ({part})"
            )
    undo_resolved = cur.resolve()
    try:
        undo_resolved.relative_to(repo_root_resolved)
    except ValueError as exc:
        raise OSError(f"директория {UNDO_DIR_REL.as_posix()} выходит за пределы репозитория") from exc
    return undo_resolved


def _create_undo_snapshot(
    repo_root: Path,
    pending_writes: list[tuple[Path, Path, FileState, bytes]],
) -> Path:
    undo_root = _resolve_undo_root(repo_root)

    now = datetime.now(UTC)
    snap_name = f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{secrets.token_hex(4)}"
    snap_dir = undo_root / snap_name
    snap_dir.mkdir(parents=True, exist_ok=False)

    try:
        entries: list[dict[str, object]] = []
        for idx, (_, rel_norm, st, out_bytes) in enumerate(pending_writes, 1):
            if is_inside_undo_dir(rel_norm):
                raise OSError(f"путь внутри защищённой директории .ai/undo: {rel_norm.as_posix()}")

            blob_rel: str | None = None
            if st.existed:
                if st.orig_bytes is None:
                    raise OSError(f"отсутствуют исходные байты для {rel_norm.as_posix()}")
                blob_rel = f"{UNDO_BLOBS_DIR}/{idx:04d}.bin"
                blob_path = snap_dir / UNDO_BLOBS_DIR / f"{idx:04d}.bin"
                blob_path.parent.mkdir(parents=True, exist_ok=True)
                blob_path.write_bytes(st.orig_bytes)

            entries.append(
                {
                    "rel_path": rel_norm.as_posix(),
                    "existed": st.existed,
                    "blob": blob_rel,
                    "after_sha8": _sha256_8(out_bytes),
                }
            )

        manifest = {
            "version": UNDO_MANIFEST_VERSION,
            "created_at": now.isoformat().replace("+00:00", "Z"),
            "entries": entries,
        }
        manifest_path = snap_dir / UNDO_MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(snap_dir, ignore_errors=True)
        raise

    _prune_undo_snapshots(undo_root, UNDO_MAX_SNAPSHOTS)
    return snap_dir


def _validate_undo_target(repo_root_resolved: Path, raw_rel: object) -> tuple[Path, PurePosixPath] | None:
    posix_rel = _is_valid_posix_rel(raw_rel)
    if posix_rel is None:
        return None

    cur = repo_root_resolved
    for part in posix_rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return None

    resolved = cur.resolve()
    try:
        rel_norm = resolved.relative_to(repo_root_resolved)
    except ValueError:
        return None

    if rel_norm == Path(".") or (len(rel_norm.parts) == 1 and rel_norm.parts[0].casefold() == ".ai"):
        return None
    if is_inside_undo_dir(rel_norm) or is_inside_undo_dir(posix_rel):
        return None

    return cur, posix_rel


def _remove_empty_parents(start_dir: Path, repo_root_resolved: Path) -> None:
    cur = start_dir
    while cur != repo_root_resolved:
        try:
            rel = cur.relative_to(repo_root_resolved)
        except ValueError:
            break
        if len(rel.parts) == 1 and rel.parts[0].casefold() == ".ai":
            break
        if cur.is_symlink() or not cur.is_dir():
            break
        try:
            next(cur.iterdir())
            break
        except StopIteration:
            try:
                cur.rmdir()
            except OSError:
                break
        except OSError:
            break
        cur = cur.parent


def undo_last_patch(
    repo_root: Path,
    *,
    dry_run: bool = False,
    ignore_sha: bool = False,
    force_write: bool = False,
) -> int:
    repo_root_resolved = repo_root.resolve()
    try:
        undo_root = _resolve_undo_root(repo_root_resolved)
    except OSError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    snapshots = _list_undo_snapshots(undo_root)
    if not snapshots:
        print("ℹ️  Нет снапшотов для отката в .ai/undo/.", file=sys.stderr)
        return 1

    snap_dir = snapshots[-1]
    snap_dir_resolved = snap_dir.resolve()
    try:
        snap_dir_resolved.relative_to(undo_root)
    except ValueError:
        print(f"❌ Снапшот вне директории .ai/undo/: {snap_dir.name}", file=sys.stderr)
        return 1

    manifest_path = snap_dir / UNDO_MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        print(f"❌ Повреждённый снапшот {snap_dir.name}: отсутствует manifest.json.", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"❌ Не удалось прочитать manifest.json в {snap_dir.name}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(manifest, dict):
        print(f"❌ Повреждённый manifest.json в {snap_dir.name}: ожидался объект JSON.", file=sys.stderr)
        return 1

    version = manifest.get("version")
    if type(version) is not int or version != UNDO_MANIFEST_VERSION:
        print(
            f"❌ Неподдерживаемая версия manifest.json в {snap_dir.name}: {version!r}.",
            file=sys.stderr,
        )
        return 1

    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        print(f"❌ Повреждённый manifest.json в {snap_dir.name}: пустой или некорректный список entries.", file=sys.stderr)
        return 1

    skip_sha = ignore_sha or force_write
    seen_paths: set[PurePosixPath] = set()
    plan: list[tuple[Path, PurePosixPath, bool, bytes | None]] = []

    for idx, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            print(f"❌ [{idx}] Некорректная запись в manifest.json ({snap_dir.name}).", file=sys.stderr)
            return 1

        validated = _validate_undo_target(repo_root_resolved, entry.get("rel_path"))
        if validated is None:
            print(
                f"❌ [{idx}] Небезопасный или некорректный путь в снапшоте {snap_dir.name}: {entry.get('rel_path')!r}",
                file=sys.stderr,
            )
            return 1
        target, posix_rel = validated

        if posix_rel in seen_paths:
            print(f"❌ [{idx}] Дублирующийся путь в manifest.json ({snap_dir.name}): {posix_rel}", file=sys.stderr)
            return 1
        seen_paths.add(posix_rel)

        existed = entry.get("existed")
        if not isinstance(existed, bool):
            print(f"❌ [{idx}] Некорректное поле existed в {snap_dir.name}: {posix_rel}", file=sys.stderr)
            return 1

        raw_sha = entry.get("after_sha8")
        if not isinstance(raw_sha, str) or not SHA8_RE.fullmatch(raw_sha):
            print(f"❌ [{idx}] Некорректное поле after_sha8 в {snap_dir.name}: {posix_rel}", file=sys.stderr)
            return 1
        after_sha8 = raw_sha.lower()

        blob_raw = entry.get("blob")
        orig_bytes: bytes | None = None
        if existed:
            blob_rel = _is_valid_posix_rel(blob_raw)
            if blob_rel is None:
                print(f"❌ [{idx}] Некорректный путь блоба в {snap_dir.name}: {blob_raw!r}", file=sys.stderr)
                return 1
            cur_blob = snap_dir_resolved
            for part in blob_rel.parts:
                cur_blob = cur_blob / part
                if cur_blob.is_symlink():
                    print(f"❌ [{idx}] Блоб не должен быть символической ссылкой: {blob_raw}", file=sys.stderr)
                    return 1
            blob_resolved = cur_blob.resolve()
            try:
                blob_resolved.relative_to(snap_dir_resolved)
            except ValueError:
                print(f"❌ [{idx}] Путь блоба выходит за пределы снапшота: {blob_raw}", file=sys.stderr)
                return 1
            if not blob_resolved.is_file():
                print(f"❌ [{idx}] Отсутствует файл блоба в {snap_dir.name}: {blob_raw}", file=sys.stderr)
                return 1
            try:
                orig_bytes = blob_resolved.read_bytes()
            except OSError as exc:
                print(f"❌ [{idx}] Ошибка чтения блоба {blob_raw}: {exc}", file=sys.stderr)
                return 1
        elif blob_raw is not None:
            print(f"❌ [{idx}] Некорректный blob для созданного файла в {snap_dir.name}: {posix_rel}", file=sys.stderr)
            return 1

        if target.exists() and target.is_dir():
            print(f"❌ [{idx}] Целевой путь является директорией: {posix_rel}", file=sys.stderr)
            return 1

        if not skip_sha:
            if not target.exists():
                print(
                    f"❌ [{idx}] Откат отклонён: файл {posix_rel} отсутствует после патча "
                    f"(ожидался sha:{after_sha8}; обход: --ignore-sha или --force-write).",
                    file=sys.stderr,
                )
                return 1
            try:
                cur_sha8 = _sha256_8(target.read_bytes())
            except OSError as exc:
                print(f"❌ [{idx}] Не удалось прочитать {posix_rel}: {exc}", file=sys.stderr)
                return 1
            if cur_sha8 != after_sha8:
                print(
                    f"❌ [{idx}] Откат отклонён: файл {posix_rel} изменён после патча "
                    f"(ожидался sha:{after_sha8}, на диске sha:{cur_sha8}; обход: --ignore-sha или --force-write).",
                    file=sys.stderr,
                )
                return 1

        plan.append((target, posix_rel, existed, orig_bytes))

    if dry_run:
        for idx, (_, posix_rel, existed, _) in enumerate(plan, 1):
            action = "RESTORE" if existed else "DELETE"
            print(f"🔎 [{idx}] Dry-run OK [{action}]: {posix_rel}")
        print(f"Итого (--undo dry-run): файлов {len(plan)}, снапшот {snap_dir.name} сохранён.")
        return 0

    print(f"↩️  Откат снапшота {snap_dir.name}:")
    try:
        for target, posix_rel, existed, orig_bytes in plan:
            if existed:
                assert orig_bytes is not None
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(orig_bytes)
                print(f"   🔄 восстановлен {posix_rel}")
            else:
                if target.exists():
                    target.unlink()
                    print(f"   🗑️  удалён {posix_rel}")
                else:
                    print(f"   ℹ️  уже отсутствует {posix_rel}")
                _remove_empty_parents(target.parent, repo_root_resolved)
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


def apply_patch_text(
    patch_text: str,
    repo_root: Path,
    *,
    dry_run: bool = False,
    partial: bool = False,
    force_write: bool = False,
    ignore_sha: bool = False,
    mode: str = "once",
    out_snapshot: list[Path] | None = None,
) -> int:
    text = normalize_newlines(patch_text)

    if is_outgoing_prompt(text):
        if mode == "once":
            print("ℹ️  В буфере сейчас промпт от ai-*, а не патч от AI.", file=sys.stderr)
        return 2

    if is_request_payload(text) and is_patch_payload(text):
        print(
            "❌ Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — "
            "правки отклонены, чтобы не менять код на неполном контексте.",
            file=sys.stderr,
        )
        return 1

    if not text.strip():
        print("❌ Блоки FILE/SEARCH/REPLACE или WRITE/CONTENT не найдены.", file=sys.stderr)
        return 1

    ops = parse_patch_ops(text)
    if not ops:
        print("❌ Блоки FILE/SEARCH/REPLACE или WRITE/CONTENT не найдены.", file=sys.stderr)
        return 1

    repo_root_resolved = repo_root.resolve()
    file_states: dict[Path, FileState] = {}
    sha_checked: set[Path] = set()
    applied_ops: list[AppliedOp] = []
    applied, failed = 0, 0

    for i, op in enumerate(ops, 1):
        if op.op_type == "ERROR":
            if op.error:
                target_label = f"{op.directive}: {op.rel_path}" if op.rel_path else op.directive
                print(f"❌ [{i}] {target_label}: {op.error}", file=sys.stderr)
            else:
                print(
                    f"❌ [{i}] После {op.directive}: {op.rel_path or ''} "
                    "не найден блок SEARCH/REPLACE или CONTENT",
                    file=sys.stderr,
                )
            failed += 1
            continue

        if not op.rel_path:
            print(f"❌ [{i}] Не указан FILE: / WRITE: перед блоком", file=sys.stderr)
            failed += 1
            continue

        resolved_target = safe_resolve_repo_path(
            repo_root_resolved, op.rel_path, reject_symlinks=True
        )
        if resolved_target is None:
            norm_check = PurePosixPath(op.rel_path.strip().replace("\\", "/"))
            if is_inside_undo_dir(norm_check):
                print(
                    f"⚠️  [{i}] Запись в защищённую директорию снапшотов .ai/undo/ запрещена: {op.rel_path}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"⚠️  [{i}] Небезопасный путь или путь вне репозитория: {op.rel_path}",
                    file=sys.stderr,
                )
            failed += 1
            continue
        target, posix_rel = resolved_target
        rel_norm = Path(*posix_rel.parts)

        if op.op_type == "WRITE":
            if op.directive not in ("WRITE", "NEW_FILE"):
                print(
                    f"❌ [{i}] Для блока CONTENT требуется явная директива WRITE: или NEW_FILE: ({op.rel_path})",
                    file=sys.stderr,
                )
                failed += 1
                continue

            if target.exists() and target.is_dir():
                print(f"❌ [{i}] Целевой путь является директорией: {op.rel_path}", file=sys.stderr)
                failed += 1
                continue

            is_ai_doc = len(rel_norm.parts) >= 1 and rel_norm.parts[0] == ".ai"
            existed_on_disk = target.exists()
            if existed_on_disk and not is_ai_doc and not force_write:
                print(
                    f"❌ [{i}] Файл уже существует: {op.rel_path} "
                    "(для перезаписи вне .ai/ используйте --force-write или SEARCH/REPLACE)",
                    file=sys.stderr,
                )
                failed += 1
                continue

            new_body = op.replace_block + ("\n" if op.replace_block else "")
            if target in file_states:
                file_states[target].content = new_body
            else:
                orig_norm: str | None = None
                orig_bytes: bytes | None = None
                eol = "\n"
                if existed_on_disk:
                    try:
                        orig_bytes = target.read_bytes()
                        raw_str = orig_bytes.decode("utf-8")
                    except (OSError, UnicodeDecodeError) as exc:
                        print(
                            f"❌ [{i}] Не удалось прочитать {op.rel_path} как UTF-8: {exc}",
                            file=sys.stderr,
                        )
                        failed += 1
                        continue
                    eol = "\r\n" if "\r\n" in raw_str else "\n"
                    orig_norm = raw_str.replace("\r\n", "\n")
                file_states[target] = FileState(
                    content=new_body,
                    orig=orig_norm,
                    eol=eol,
                    existed=existed_on_disk,
                    written=True,
                    orig_bytes=orig_bytes,
                )

            applied_ops.append(
                AppliedOp(
                    idx=i,
                    kind="OVERWRITE" if existed_on_disk else "CREATE",
                    target=target,
                    rel=str(rel_norm),
                    line=1,
                    tier="WRITE",
                )
            )
            applied += 1
            continue

        # PATCH
        if target not in file_states:
            if not target.exists():
                print(f"❌ [{i}] Файл не найден: {op.rel_path}", file=sys.stderr)
                failed += 1
                continue
            if target.is_dir():
                print(f"❌ [{i}] Целевой путь является директорией: {op.rel_path}", file=sys.stderr)
                failed += 1
                continue

        try:
            st = _load_target(file_states, target)
        except (OSError, UnicodeDecodeError) as exc:
            print(
                f"❌ [{i}] Не удалось прочитать {op.rel_path} как UTF-8: {exc}",
                file=sys.stderr,
            )
            failed += 1
            continue

        if op.expected_sha and not ignore_sha and target not in sha_checked and st.orig is not None:
            actual_sha = norm_sha8(st.orig)
            if not actual_sha.startswith(op.expected_sha):
                print(
                    f"❌ [{i}] Дрейф файла {op.rel_path}: ожидался sha:{op.expected_sha}, "
                    f"на диске sha:{actual_sha} (обход: --ignore-sha)",
                    file=sys.stderr,
                )
                failed += 1
                continue
            sha_checked.add(target)

        if not op.search_block:
            print(f"❌ [{i}] Пустой SEARCH-блок для {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        content = st.content
        tier = "T1"
        count = content.count(op.search_block)
        start_line = 1

        if count == 1:
            match_idx = content.index(op.search_block)
            start_line = content[:match_idx].count("\n") + 1
            if op.replace_block == "" and (op.search_block + "\n") in content:
                new_content = content.replace(op.search_block + "\n", "", 1)
            else:
                new_content = content.replace(op.search_block, op.replace_block, 1)
        elif count > 1:
            print(
                f"❌ [{i}] Найдено {count} совпадений в {op.rel_path} — нужен больший контекст",
                file=sys.stderr,
            )
            failed += 1
            continue
        else:
            t2_match, t2_count = find_trimmed_eol_match(content, op.search_block)

            if t2_count == 1 and t2_match is not None:
                tier = "T2"
                line_start, line_count = t2_match
                start_line = line_start + 1
                lines = content.splitlines(keepends=True)
                sep = "\n" if lines and lines[line_start + line_count - 1].endswith("\n") else ""
                if op.replace_block == "":
                    new_content = "".join(lines[:line_start]) + "".join(lines[line_start + line_count :])
                else:
                    new_content = (
                        "".join(lines[:line_start])
                        + op.replace_block
                        + sep
                        + "".join(lines[line_start + line_count :])
                    )
            elif t2_count > 1:
                print(
                    f"❌ [{i}] Найдено {t2_count} совпадений (без trailing whitespace) в {op.rel_path}",
                    file=sys.stderr,
                )
                failed += 1
                continue
            else:
                match, t3_count = find_indent_agnostic_match(content, op.search_block)
                if t3_count == 1 and match is not None:
                    tier = "T3-indent"
                    line_start, line_count, s_base_ws, w_base_ws = match
                    start_line = line_start + 1
                    adj_replace = reindent_replace(op.replace_block, s_base_ws, w_base_ws)
                    lines = content.splitlines(keepends=True)
                    sep = "\n" if lines and lines[line_start + line_count - 1].endswith("\n") else ""
                    if adj_replace == "":
                        new_content = "".join(lines[:line_start]) + "".join(lines[line_start + line_count :])
                    else:
                        new_content = (
                            "".join(lines[:line_start])
                            + adj_replace
                            + sep
                            + "".join(lines[line_start + line_count :])
                        )
                elif t3_count > 1:
                    print(
                        f"❌ [{i}] Найдено >1 совпадений (indent-agnostic) в {op.rel_path}",
                        file=sys.stderr,
                    )
                    failed += 1
                    continue
                else:
                    print(f"❌ [{i}] SEARCH-блок не найден в {op.rel_path}", file=sys.stderr)
                    miss_hint = format_search_miss_hint(content, op.search_block, op.rel_path)
                    if miss_hint:
                        print(miss_hint, file=sys.stderr)
                    failed += 1
                    continue

        target_line = start_line + _first_diff_offset(op.search_block, op.replace_block)
        line_delta = len(new_content.splitlines()) - len(content.splitlines())
        for prev in applied_ops:
            if prev.target == target and prev.line > start_line:
                prev.line += line_delta

        st.content = new_content
        applied_ops.append(
            AppliedOp(idx=i, kind="PATCH", target=target, rel=str(rel_norm), line=target_line, tier=tier)
        )
        applied += 1

    if failed > 0 and not partial:
        print(
            f"🛑 Атомарный откат: ошибок {failed}, ни один файл не изменён (для частичного применения: --partial).",
            file=sys.stderr,
        )
        return 1

    if applied == 0:
        print(f"Итого: применено 0, ошибок {failed}.", file=sys.stderr)
        return 1

    if dry_run:
        for h in applied_ops:
            tier_tag = f" ({h.tier})" if h.tier not in ("T1", "WRITE") else ""
            print(f"🔎 [{h.idx}] Dry-run OK [{h.kind}]: {h.rel}:{h.line}{tier_tag}")
        print(f"Итого (dry-run): валидно {applied}, ошибок {failed}.")
        return 0 if failed == 0 else 1

    pending_writes: list[tuple[Path, Path, FileState, bytes]] = []
    for target, st in file_states.items():
        if st.orig is not None and st.content == st.orig:
            continue
        out_text = st.content.replace("\n", st.eol) if st.eol == "\r\n" else st.content
        pending_writes.append(
            (target, target.relative_to(repo_root_resolved), st, out_text.encode("utf-8"))
        )

    if pending_writes:
        try:
            snap_dir = _create_undo_snapshot(repo_root_resolved, pending_writes)
            if out_snapshot is not None:
                out_snapshot.append(snap_dir)
        except OSError as exc:
            print(f"❌ Не удалось создать снапшот отката в .ai/undo/: {exc}", file=sys.stderr)
            return 1

    try:
        for target, _, _, out_bytes in pending_writes:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(out_bytes)
    except OSError as exc:
        print(f"❌ Ошибка записи файлов: {exc}", file=sys.stderr)
        return 1

    is_jetbrains = os.environ.get("TERMINAL_EMULATOR") == "JetBrains-JediTerm"
    grouped: OrderedDict[Path, list[AppliedOp]] = OrderedDict()
    for h in applied_ops:
        grouped.setdefault(h.target, []).append(h)

    for target, items in grouped.items():
        print(f"📄 {items[0].rel}")
        for h in items:
            link = _format_link(target, h.line, is_jetbrains=is_jetbrains)
            if h.kind == "CREATE":
                print(f"   🆕 [{h.idx}] создан {link}")
            elif h.kind == "OVERWRITE":
                print(f"   🔄 [{h.idx}] перезаписан {link}")
            else:
                note = f"  ({h.tier})" if h.tier != "T1" else ""
                print(f"   ✅ [{h.idx}] {link}{note}")

    print(f"Итого: применено {applied}, ошибок {failed}.")
    _print_diff_summary(repo_root_resolved, file_states)
    return 0 if failed == 0 else 1


def _print_diff_summary(repo_root: Path, file_states: dict[Path, FileState]) -> None:
    print("\n--- Конкретные правки AI ---")
    for target, st in file_states.items():
        rel = target.relative_to(repo_root)
        if st.orig is None:
            lines = st.content.splitlines()
            print(f"\033[1m+++ new/{rel} ({len(lines)} строк)\033[0m")
            for ln in lines[:40]:
                sys.stdout.write(f"\033[32m+{ln}\033[0m\n")
            if len(lines) > 40:
                print(f"\033[36m... ещё {len(lines) - 40} строк\033[0m")
            continue

        if st.content == st.orig:
            continue

        diff_lines = list(
            difflib.unified_diff(
                st.orig.splitlines(keepends=True),
                st.content.splitlines(keepends=True),
                fromfile=f"before/{rel}",
                tofile=f"after/{rel}",
                n=2,
            )
        )
        for line in diff_lines:
            if line.startswith(("+++", "---")):
                sys.stdout.write(f"\033[1m{line}\033[0m")
            elif line.startswith("@@"):
                sys.stdout.write(f"\033[36m{line}\033[0m")
            elif line.startswith("+"):
                sys.stdout.write(f"\033[32m{line}\033[0m")
            elif line.startswith("-"):
                sys.stdout.write(f"\033[31m{line}\033[0m")
            else:
                sys.stdout.write(line)
        if diff_lines and not diff_lines[-1].endswith("\n"):
            sys.stdout.write("\n")


def _snapshot_sha_lines(repo_root: Path, undo_snapshot: Path | None) -> list[str]:
    if undo_snapshot is None:
        return []
    manifest_path = undo_snapshot / UNDO_MANIFEST_NAME
    if not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        return []

    lines: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        rel_p = entry.get("rel_path")
        if not isinstance(rel_p, str) or not rel_p:
            continue
        resolved = safe_resolve_repo_path(repo_root, rel_p, reject_symlinks=True)
        if resolved is None:
            continue
        target, posix_rel = resolved
        if not target.is_file():
            continue
        try:
            raw_text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines.append(f"- `{posix_rel.as_posix()}` `[sha:{norm_sha8(raw_text)}]`")
    return lines


def _sync_undo_snapshot_shas(repo_root: Path, snap_dir: Path, targets: list[str]) -> None:
    manifest_path = snap_dir / UNDO_MANIFEST_NAME
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("entries")
        if not isinstance(entries, list):
            return
        target_set = set(targets)
        changed = False
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            rel_p = entry.get("rel_path")
            if isinstance(rel_p, str) and rel_p in target_set:
                fp = repo_root / rel_p
                if fp.is_file():
                    new_sha = _sha256_8(fp.read_bytes())
                    if entry.get("after_sha8") != new_sha:
                        entry["after_sha8"] = new_sha
                        changed = True
        if changed:
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        pass


def _send_verify_feedback(
    cmd_label: str,
    returncode: int,
    short_err: str,
    repo_root: Path,
    undo_snapshot: Path | None,
) -> None:
    fence = fence_for_text(short_err)
    sha_lines = _snapshot_sha_lines(repo_root, undo_snapshot)
    sha_section = (
        "Актуальные [sha:] затронутых файлов:\n" + "\n".join(sha_lines) + "\n"
        if sha_lines
        else ""
    )
    feedback = (
        f"После применения патча проверка `{cmd_label}` упала (exit {returncode}).\n"
        f"{sha_section}"
        f"Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE (или WRITE) "
        f"внутри блока ```text (или ````text, если внутри есть ```):\n"
        f"{fence}text\n{short_err}\n{fence}\n"
    )
    write_clipboard(feedback)
    print("📋 Сжатый лог ошибки скопирован в буфер — вставьте в чат (Ctrl+V).", file=sys.stderr)


def run_verify(
    repo_root: Path,
    verify_cmd: str | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
) -> int:
    commands: list[tuple[str, list[str]]] = []
    changed_py = collect_snapshot_py_files(repo_root, undo_snapshot)
    will_run_pytest = False
    ruff_exe: str | None = None

    if verify_cmd:
        will_run_pytest = "pytest" in verify_cmd.lower()
        if os.name == "nt":
            commands.append((verify_cmd, ["cmd", "/c", verify_cmd]))
        else:
            sh_bin = "bash" if shutil.which("bash") else "sh"
            commands.append((verify_cmd, [sh_bin, "-c", verify_cmd]))
    elif (
        gradle_runner := find_gradle_runner(
            repo_root,
            ["ktlintCheck", "detekt", "--continue"],
            use_rtk=True,
        )
    ) is not None:
        commands.append(gradle_runner)
    elif (repo_root / "pyproject.toml").is_file():
        pytest_exe = resolve_venv_bin(repo_root, "pytest")
        ruff_exe = resolve_venv_bin(repo_root, "ruff")
        if pytest_exe:
            will_run_pytest = True
            commands.append(("pytest -q --tb=short", [pytest_exe, "-q", "--tb=short"]))
        if ruff_exe:
            commands.append(("ruff check .", [ruff_exe, "check", "."]))

    if will_run_pytest and changed_py:
        syntax_errors = check_python_syntax(repo_root, changed_py)
        if syntax_errors:
            short_err = "\n\n".join(syntax_errors)
            print("❌ SyntaxError перед запуском pytest:", file=sys.stderr)
            print(short_err, file=sys.stderr)
            _send_verify_feedback("ast.parse", 1, short_err, repo_root, undo_snapshot)
            return 1

    if ruff_exe and allow_autofix:
        fix_targets: list[str] = ["."]
        if undo_snapshot is not None:
            fix_targets = changed_py
        if fix_targets:
            print(f"🔧 Автоисправление: ruff check --fix {' '.join(fix_targets)}")
            try:
                subprocess.run(
                    [ruff_exe, "check", "--fix", *fix_targets],
                    check=False,
                    cwd=repo_root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            except (subprocess.SubprocessError, OSError):
                pass
            if undo_snapshot is not None and fix_targets != ["."]:
                _sync_undo_snapshot_shas(repo_root, undo_snapshot, fix_targets)

    if not commands:
        print("ℹ️  --verify: команды проверки не найдены (gradlew / pyproject.toml / --verify-cmd).")
        return 0

    for cmd_label, cmd in commands:
        print(f"🔍 Проверяю: {cmd_label}")
        try:
            res = subprocess.run(
                cmd,
                check=False,
                cwd=repo_root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"❌ Verify не завершился ({cmd_label}): {exc}", file=sys.stderr)
            return 1
        if res.returncode != 0:
            short_err = compact_verify_error(res.stdout, repo_root=repo_root)
            print(f"❌ Verify упал (exit {res.returncode}):", file=sys.stderr)
            if short_err:
                print(short_err, file=sys.stderr)
            _send_verify_feedback(cmd_label, res.returncode, short_err, repo_root, undo_snapshot)
            return res.returncode

    print("✅ Verify: OK")
    return 0


_REAL_RUN_VERIFY = run_verify


def _invoke_verify(
    repo_root: Path,
    verify_cmd: str | None,
    *,
    allow_autofix: bool = True,
    undo_snapshot: Path | None = None,
) -> int:
    if run_verify is _REAL_RUN_VERIFY:
        return run_verify(
            repo_root,
            verify_cmd,
            allow_autofix=allow_autofix,
            undo_snapshot=undo_snapshot,
        )
    return run_verify(repo_root, verify_cmd)


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _handle_request(
    payload: str,
    repo_root: Path,
    *,
    max_req_tokens: int,
    allow_test: bool,
    allow_secrets: bool = False,
    force_clipboard: bool,
) -> tuple[int, str]:
    rc, response = execute_request_text(
        payload,
        repo_root,
        max_tokens=max_req_tokens,
        allow_test=allow_test,
        allow_secrets=allow_secrets,
    )
    if rc != 0:
        if rc == 2:
            print("🛑 REQUEST отклонён проверкой секретов.", file=sys.stderr)
        elif response:
            print(f"❌ {response}", file=sys.stderr)
        return rc, ""

    tokens = estimate_tokens(response)
    if not force_clipboard and should_use_stdout(False):
        sys.stdout.write(response if response.endswith("\n") else response + "\n")
        return 0, response

    if write_clipboard(response):
        print(f"📋 Контекст по REQUEST скопирован (~{tokens} токенов) — вставьте в чат (Ctrl+V).")
        return 0, response

    print("ℹ️  Инструмент буфера обмена не найден, вывожу в stdout:", file=sys.stderr)
    sys.stdout.write(response if response.endswith("\n") else response + "\n")
    return 0, ""


def _resolve_auto_diff_mode(args: argparse.Namespace, cfg_auto_diff: str) -> str:
    if args.no_diff:
        return ""
    if args.diff:
        return str(args.diff)
    if cfg_auto_diff in ("review", "commit", "agent"):
        return cfg_auto_diff
    return ""


def _run_auto_diff(repo_root: Path, mode: str) -> int:
    diff_argv: list[str] = ["--untracked"]
    if mode == "commit":
        diff_argv.append("--commit")
    elif mode == "agent":
        diff_argv.append("--agent")
    print(f"📎 Авто-diff ({mode}, с untracked) -> буфер обмена...")
    rc = diff_mod.main(
        diff_argv,
        include_untracked=True,
        force_clipboard=True,
        repo_root=repo_root,
    )
    if rc != 0:
        print(f"⚠️  ai-diff завершился с кодом {rc}.", file=sys.stderr)
    return rc


def _patch_touches_task_file(patch_text: str, repo_root: Path) -> bool:
    repo_root_resolved = repo_root.resolve()
    for op in parse_patch_ops(patch_text):
        if op.op_type not in ("PATCH", "WRITE") or not op.rel_path:
            continue
        resolved = safe_resolve_repo_path(
            repo_root_resolved, op.rel_path, reject_symlinks=True
        )
        if resolved is None:
            continue
        rel_posix = resolved[1].as_posix()
        if os.name == "nt":
            if rel_posix.casefold() == TASK_FILE_REL:
                return True
        elif rel_posix == TASK_FILE_REL:
            return True
    return False


def _maybe_handle_step_done(
    repo_root: Path,
    patch_text: str,
    *,
    done: bool = False,
    no_done: bool = False,
) -> None:
    if no_done:
        return
    if _patch_touches_task_file(patch_text, repo_root):
        return

    plan = load_task_plan(repo_root)
    if plan is None or not plan.has_checklist:
        return
    active = plan.active_step
    if active is None:
        return

    if not done:
        if not (sys.stdin and sys.stdin.isatty()):
            print(
                f"ℹ️  Чтобы отметить шаг {active.index}/{plan.total_steps} выполненным, "
                "передайте --done.",
                file=sys.stderr,
            )
            return
        try:
            answer = input(
                f"Отметить шаг {active.index}/{plan.total_steps} выполненным? [Y/n] "
            )
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if answer.strip().lower() not in ("", "y", "yes", "д", "да"):
            return

    done_step = mark_plan_step_done(repo_root, active.index)
    if done_step is None:
        return

    print(f"✅ Шаг {done_step.index}/{plan.total_steps} отмечен выполненным: {done_step.title}")

    updated_plan = load_task_plan(repo_root)
    if updated_plan is not None and updated_plan.is_completed:
        archived = archive_plan(repo_root)
        if archived is not None:
            try:
                archived_label = (
                    archived.resolve().relative_to(repo_root.resolve()).as_posix()
                )
            except ValueError:
                archived_label = str(archived)
            print(f"📦 Все шаги выполнены — план архивирован в {archived_label}.")
        else:
            print(
                "⚠️  Все шаги выполнены, но не удалось архивировать .ai/current-task.md.",
                file=sys.stderr,
            )
        print("💡 План завершён. Рекомендуется начать новый чат для следующей задачи.")
        return

    next_step = updated_plan.active_step if updated_plan is not None else None
    if updated_plan is not None and next_step is not None:
        print(
            f"💡 Рекомендуется начать новый чат для следующего шага "
            f"({next_step.index}/{updated_plan.total_steps}: {next_step.title})."
        )
    else:
        print("💡 Рекомендуется начать новый чат для следующего шага.")


def _watch_loop(
    repo_root: Path,
    args: argparse.Namespace,
    verify_cmd: str | None,
    max_req_tokens: int,
    auto_diff_mode: str = "",
) -> int:
    init_clip = read_clipboard()
    last_hash = _hash_text(init_clip)
    print(f"👀 [ai-apply --watch] Репозиторий: {repo_root}")
    if args.verify:
        print("   🔍 Автопроверка (--verify) включена.")
        if auto_diff_mode:
            print(f"   📎 Авто-diff ({auto_diff_mode}, с untracked) включён.")
    if args.allow_test:
        print("   🧪 Команда TEST: внутри REQUEST разрешена.")
    if is_patch_payload(init_clip) or is_request_payload(init_clip):
        print("ℹ️  В буфере уже есть патч/REQUEST! Нажмите Copy ещё раз или выполните 'ai-apply' разово.")
    print("   Жду новый патч/REQUEST в буфере обмена (Ctrl+C для выхода)...")

    try:
        while True:
            clip = read_clipboard()
            cur_hash = _hash_text(clip)
            if cur_hash != last_hash:
                last_hash = cur_hash
                has_patch = is_patch_payload(clip)
                has_req = is_request_payload(clip)
                if has_patch and has_req:
                    print(f"\n⚠️  Смешанный ответ ({time.strftime('%H:%M:%S')}): REQUEST + FILE/WRITE — пропущено.")
                    notify_user("ai-apply ⚠️", "Смешанный REQUEST и патч — не применено")
                    print("\n👀 Жду следующий патч/REQUEST...")
                elif has_req:
                    print(f"\n🔎 REQUEST обнаружен ({time.strftime('%H:%M:%S')}):")
                    rc, response = _handle_request(
                        clip,
                        repo_root,
                        max_req_tokens=max_req_tokens,
                        allow_test=args.allow_test,
                        allow_secrets=args.allow_secrets,
                        force_clipboard=True,
                    )
                    if rc == 0:
                        if response:
                            last_hash = _hash_text(read_clipboard())
                            notify_user("ai-apply 📋", "Контекст готов — жми Ctrl+V")
                        else:
                            last_hash = cur_hash
                            notify_user("ai-apply ⚠️", "Контекст выведен в терминал (буфер недоступен)")
                    elif rc == 2:
                        notify_user("ai-apply 🛑", "REQUEST заблокирован: найдены секреты")
                    else:
                        notify_user("ai-apply ⚠️", "Ошибка REQUEST — проверь терминал")
                    print("\n👀 Жду следующий патч/REQUEST...")
                elif has_patch:
                    print(f"\n📥 Патч обнаружен ({time.strftime('%H:%M:%S')}):")
                    snap_out: list[Path] = []
                    rc = apply_patch_text(
                        clip,
                        repo_root,
                        dry_run=args.dry_run,
                        partial=args.partial,
                        force_write=args.force_write,
                        ignore_sha=args.ignore_sha,
                        mode="watch",
                        out_snapshot=snap_out,
                    )
                    if rc == 0:
                        if not args.dry_run and args.verify:
                            if _invoke_verify(
                                repo_root,
                                verify_cmd,
                                undo_snapshot=snap_out[0] if snap_out else None,
                            ) == 0:
                                if auto_diff_mode:
                                    diff_rc = _run_auto_diff(repo_root, auto_diff_mode)
                                    last_hash = _hash_text(read_clipboard())
                                    _maybe_handle_step_done(
                                        repo_root,
                                        clip,
                                        done=args.done,
                                        no_done=args.no_done,
                                    )
                                    if diff_rc == 0:
                                        notify_user(
                                            "ai-apply ✅",
                                            f"Проверено и diff ({auto_diff_mode}) в буфере ({repo_root.name})",
                                        )
                                    else:
                                        notify_user(
                                            "ai-apply ⚠️",
                                            f"Проверено, но ai-diff завершился ({diff_rc})",
                                        )
                                else:
                                    _maybe_handle_step_done(
                                        repo_root,
                                        clip,
                                        done=args.done,
                                        no_done=args.no_done,
                                    )
                                    notify_user("ai-apply ✅", f"Фиксы применены и проверены ({repo_root.name})")
                            else:
                                last_hash = _hash_text(read_clipboard())
                                notify_user("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")
                        else:
                            notify_user("ai-apply ✅", f"Фиксы применены в {repo_root.name}")
                    else:
                        notify_user("ai-apply ⚠️", "Патч отклонён — проверь терминал")
                    print("\n👀 Жду следующий патч/REQUEST...")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n👋 Watch остановлен.")
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-apply", description="Apply AI SEARCH/REPLACE, WRITE & REQUEST blocks")
    p.add_argument("-w", "--watch", action="store_true", help="Watch clipboard and apply patches/REQUEST automatically")
    p.add_argument("-n", "--dry-run", action="store_true", help="Validate and preview without writing files")
    p.add_argument("--undo", action="store_true", help="Rollback the latest applied patch snapshot (LIFO)")
    p.add_argument("--partial", action="store_true", help="Apply valid hunks even if some hunks fail")
    p.add_argument("--force-write", action="store_true", help="Allow WRITE: to overwrite existing files outside .ai/")
    p.add_argument("--ignore-sha", action="store_true", help="Ignore [sha:...] drift checks on FILE: headers")
    p.add_argument("--allow-test", action="store_true", help="Allow TEST: directives inside REQUEST blocks")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort REQUEST if secret scanner flags context")
    p.add_argument("--verify", action="store_true", help="Run verification after applying (ai-gradle / gradlew / pytest)")
    p.add_argument("--verify-cmd", default="", help="Custom shell command for --verify")
    p.add_argument(
        "--diff",
        nargs="?",
        const="review",
        choices=("review", "commit", "agent"),
        default=None,
        help="Run ai-diff --untracked to clipboard after successful --verify (default mode: review)",
    )
    p.add_argument(
        "--no-diff",
        action="store_true",
        help="Disable auto-diff even if auto_diff is enabled in config",
    )
    p.add_argument(
        "--done",
        action="store_true",
        help="Mark active checklist step in .ai/current-task.md as done after green --verify",
    )
    p.add_argument(
        "--no-done",
        action="store_true",
        help="Do not mark or prompt to mark active checklist step as done",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_cmd:
        args.verify = True

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    verify_cmd = args.verify_cmd or cfg.verify_cmd
    max_req_tokens = min(16000, cfg.max_tokens_ctx)
    auto_diff_mode = _resolve_auto_diff_mode(args, cfg.auto_diff)

    if args.undo:
        if args.watch:
            print("❌ Флаги --undo и --watch нельзя использовать вместе.", file=sys.stderr)
            return 1
        rc = undo_last_patch(
            repo_root,
            dry_run=args.dry_run,
            ignore_sha=args.ignore_sha,
            force_write=args.force_write,
        )
        if rc == 0 and not args.dry_run and args.verify:
            rc = _invoke_verify(repo_root, verify_cmd, allow_autofix=False)
        return rc

    if args.watch:
        return _watch_loop(repo_root, args, verify_cmd, max_req_tokens, auto_diff_mode)

    payload = sys.stdin.read() if not sys.stdin.isatty() else read_clipboard()
    has_patch = is_patch_payload(payload)
    has_req = is_request_payload(payload)

    if has_patch and has_req:
        print(
            "❌ Смешанный ответ: одновременно найдены REQUEST и FILE:/WRITE: — "
            "правки отклонены, чтобы не менять код на неполном контексте.",
            file=sys.stderr,
        )
        return 1

    if has_req:
        rc, _ = _handle_request(
            payload,
            repo_root,
            max_req_tokens=max_req_tokens,
            allow_test=args.allow_test,
            allow_secrets=args.allow_secrets,
            force_clipboard=False,
        )
        return rc

    snap_out: list[Path] = []
    rc = apply_patch_text(
        payload,
        repo_root,
        dry_run=args.dry_run,
        partial=args.partial,
        force_write=args.force_write,
        ignore_sha=args.ignore_sha,
        mode="once",
        out_snapshot=snap_out,
    )
    if rc == 0 and not args.dry_run and args.verify:
        rc = _invoke_verify(
            repo_root,
            verify_cmd,
            undo_snapshot=snap_out[0] if snap_out else None,
        )
        if rc == 0:
            if auto_diff_mode:
                _run_auto_diff(repo_root, auto_diff_mode)
            _maybe_handle_step_done(
                repo_root,
                payload,
                done=args.done,
                no_done=args.no_done,
            )
    return rc


if __name__ == "__main__":
    sys.exit(main())
