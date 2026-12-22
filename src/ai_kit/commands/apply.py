from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ai_kit.core.clipboard import notify_user, read_clipboard, write_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import is_outgoing_prompt, is_patch_payload
from ai_kit.core.git_repo import find_repo_root, norm_sha8

TOKEN_RE = re.compile(
    r"(?:^|\n)(?:(FILE|WRITE|NEW_FILE):\s*([^\n]+?)"
    r"|#{1,4}\s*`?([^\s`]+\.[a-zA-Z0-9]+)`?)[ \t]*(?=\n|$)"
    r"|(?:^|\n)<<<<<<< SEARCH\n(.*?)(?<=\n)=======\n(.*?)(?<=\n)>>>>>>> REPLACE(?=\n|$)"
    r"|(?:^|\n)<<<<<<< CONTENT\n(.*?)(?<=\n)>>>>>>> END(?=\n|$)",
    re.DOTALL,
)
SHA_SUFFIX_RE = re.compile(r"\s+\[sha:([0-9a-fA-F]{7,64})\]\s*$")


@dataclass(slots=True)
class PatchOp:
    op_type: str       # "PATCH" | "WRITE" | "ERROR"
    directive: str     # "FILE" | "WRITE" | "NEW_FILE"
    rel_path: str | None
    expected_sha: str | None
    search_block: str
    replace_block: str


@dataclass(slots=True)
class FileState:
    content: str
    orig: str | None
    eol: str
    existed: bool
    written: bool


@dataclass(slots=True)
class AppliedOp:
    idx: int
    kind: str          # "PATCH" | "CREATE" | "OVERWRITE"
    target: Path
    rel: str
    line: int
    tier: str


def parse_patch_ops(text: str) -> list[PatchOp]:
    ops: list[PatchOp] = []
    cur_kind: str | None = None
    cur_file: str | None = None
    cur_sha: str | None = None
    pending_directive = False

    for m in TOKEN_RE.finditer(text):
        if m.group(1):
            if pending_directive:
                ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))
            cur_kind = m.group(1)
            raw_path = m.group(2).strip()
            cur_sha = None
            sm = SHA_SUFFIX_RE.search(raw_path)
            if sm:
                cur_sha = sm.group(1).lower()
                raw_path = raw_path[: sm.start()].strip()
            cur_file = raw_path.strip("`").strip()
            pending_directive = True
        elif m.group(3):
            if pending_directive:
                ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))
            cur_kind = "FILE"
            cur_file = m.group(3).strip("`").strip()
            cur_sha = None
            pending_directive = False
        elif m.group(4) is not None:
            pending_directive = False
            search_block = m.group(4).removesuffix("\n")
            replace_block = m.group(5).removesuffix("\n")
            ops.append(
                PatchOp("PATCH", cur_kind or "FILE", cur_file, cur_sha, search_block, replace_block)
            )
        elif m.group(6) is not None:
            pending_directive = False
            content_block = m.group(6).removesuffix("\n")
            ops.append(
                PatchOp("WRITE", cur_kind or "", cur_file, cur_sha, "", content_block)
            )

    if pending_directive:
        ops.append(PatchOp("ERROR", cur_kind or "FILE", cur_file, cur_sha, "", ""))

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
        raw_str = target.read_bytes().decode("utf-8")
        eol = "\r\n" if "\r\n" in raw_str else "\n"
        norm = raw_str.replace("\r\n", "\n")
        file_states[target] = FileState(
            content=norm, orig=norm, eol=eol, existed=True, written=False
        )
    return file_states[target]


def apply_patch_text(
    patch_text: str,
    repo_root: Path,
    *,
    dry_run: bool = False,
    partial: bool = False,
    force_write: bool = False,
    ignore_sha: bool = False,
    mode: str = "once",
) -> int:
    text = patch_text.replace("\r\n", "\n")

    if is_outgoing_prompt(text):
        if mode == "once":
            print("ℹ️  В буфере сейчас промпт от ai-*, а не патч от AI.", file=sys.stderr)
        return 2

    ops = parse_patch_ops(text)
    if not ops:
        print("❌ Блоки FILE/SEARCH/REPLACE или WRITE/CONTENT не найдены.", file=sys.stderr)
        return 1

    file_states: dict[Path, FileState] = {}
    sha_checked: set[Path] = set()
    applied_ops: list[AppliedOp] = []
    applied, failed = 0, 0

    for i, op in enumerate(ops, 1):
        if op.op_type == "ERROR":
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

        target = (repo_root / op.rel_path).resolve()
        try:
            rel_norm = target.relative_to(repo_root)
        except ValueError:
            print(f"⚠️  [{i}] Путь вне репозитория: {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        if op.op_type == "WRITE":
            if op.directive not in ("WRITE", "NEW_FILE"):
                print(
                    f"❌ [{i}] Для блока CONTENT требуется явная директива WRITE: или NEW_FILE: ({op.rel_path})",
                    file=sys.stderr,
                )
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
                eol = "\n"
                if existed_on_disk:
                    raw_str = target.read_bytes().decode("utf-8")
                    eol = "\r\n" if "\r\n" in raw_str else "\n"
                    orig_norm = raw_str.replace("\r\n", "\n")
                file_states[target] = FileState(
                    content=new_body, orig=orig_norm, eol=eol, existed=existed_on_disk, written=True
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
        if target not in file_states and not target.exists():
            print(f"❌ [{i}] Файл не найден: {op.rel_path}", file=sys.stderr)
            failed += 1
            continue

        st = _load_target(file_states, target)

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

    for target, st in file_states.items():
        if st.orig is not None and st.content == st.orig:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        out_text = st.content.replace("\n", st.eol) if st.eol == "\r\n" else st.content
        target.write_bytes(out_text.encode("utf-8"))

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
    _print_diff_summary(repo_root, file_states)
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


def run_verify(repo_root: Path, verify_cmd: str | None) -> int:
    gradlew = repo_root / ("gradlew.bat" if os.name == "nt" else "gradlew")
    commands: list[tuple[str, list[str]]] = []

    if verify_cmd:
        if os.name == "nt":
            commands.append((verify_cmd, ["cmd", "/c", verify_cmd]))
        else:
            sh_bin = "bash" if shutil.which("bash") else "sh"
            commands.append((verify_cmd, [sh_bin, "-c", verify_cmd]))
    elif gradlew.is_file() and shutil.which("ai-gradle"):
        commands.append((
            "ai-gradle ktlintCheck detekt --continue",
            ["ai-gradle", "ktlintCheck", "detekt", "--continue"],
        ))
    elif gradlew.is_file():
        if shutil.which("rtk"):
            commands.append((
                "rtk ./gradlew --console=plain ktlintCheck detekt --continue",
                ["rtk", str(gradlew), "--console=plain", "ktlintCheck", "detekt", "--continue"],
            ))
        else:
            commands.append((
                "./gradlew --console=plain ktlintCheck detekt --continue",
                [str(gradlew), "--console=plain", "ktlintCheck", "detekt", "--continue"],
            ))
    elif (repo_root / "pyproject.toml").is_file():
        venv_dir = repo_root / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        pytest_bin = venv_dir / ("pytest.exe" if os.name == "nt" else "pytest")
        ruff_bin = venv_dir / ("ruff.exe" if os.name == "nt" else "ruff")
        pytest_exe = str(pytest_bin) if pytest_bin.is_file() else shutil.which("pytest")
        ruff_exe = str(ruff_bin) if ruff_bin.is_file() else shutil.which("ruff")
        if pytest_exe:
            commands.append(("pytest -q", [pytest_exe, "-q"]))
        if ruff_exe:
            commands.append(("ruff check .", [ruff_exe, "check", "."]))

    if not commands:
        print("ℹ️  --verify: команды проверки не найдены (gradlew / pyproject.toml / --verify-cmd).")
        return 0

    for cmd_label, cmd in commands:
        print(f"🔍 Проверяю: {cmd_label}")
        res = subprocess.run(
            cmd,
            check=False,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if res.returncode != 0:
            short_err = "\n".join(res.stdout.splitlines()[-45:])
            print(f"❌ Verify упал (exit {res.returncode}):", file=sys.stderr)
            print(short_err, file=sys.stderr)

            feedback = (
                f"После применения патча проверка `{cmd_label}` упала (exit {res.returncode}).\n"
                f"Исправь причину и верни ТОЛЬКО блоки FILE/SEARCH/REPLACE (или WRITE):\n"
                f"```text\n{short_err}\n```\n"
            )
            write_clipboard(feedback)
            print("📋 Сжатый лог ошибки скопирован в буфер — вставьте в чат (Ctrl+V).", file=sys.stderr)
            return res.returncode

    print("✅ Verify: OK")
    return 0


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _watch_loop(repo_root: Path, args: argparse.Namespace, verify_cmd: str | None) -> int:
    init_clip = read_clipboard()
    last_hash = _hash_text(init_clip)
    print(f"👀 [ai-apply --watch] Репозиторий: {repo_root}")
    if args.verify:
        print("   🔍 Автопроверка (--verify) включена.")
    if is_patch_payload(init_clip):
        print("ℹ️  В буфере уже есть патч! Нажмите Copy в браузере ещё раз или выполните 'ai-apply' разово.")
    print("   Жду новый патч/файл в буфере обмена (Ctrl+C для выхода)...")

    try:
        while True:
            clip = read_clipboard()
            cur_hash = _hash_text(clip)
            if cur_hash != last_hash:
                last_hash = cur_hash
                if is_patch_payload(clip):
                    print(f"\n📥 Патч обнаружен ({time.strftime('%H:%M:%S')}):")
                    rc = apply_patch_text(
                        clip,
                        repo_root,
                        dry_run=args.dry_run,
                        partial=args.partial,
                        force_write=args.force_write,
                        ignore_sha=args.ignore_sha,
                        mode="watch",
                    )
                    if rc == 0:
                        if not args.dry_run and args.verify:
                            if run_verify(repo_root, verify_cmd) == 0:
                                notify_user("ai-apply ✅", f"Фиксы применены и проверены ({repo_root.name})")
                            else:
                                last_hash = _hash_text(read_clipboard())
                                notify_user("ai-apply ⚠️", "Патч применён, но проверка упала — лог в буфере")
                        else:
                            notify_user("ai-apply ✅", f"Фиксы применены в {repo_root.name}")
                    else:
                        notify_user("ai-apply ⚠️", "Патч отклонён — проверь терминал")
                    print("\n👀 Жду следующий патч...")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n👋 Watch остановлен.")
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-apply", description="Apply AI SEARCH/REPLACE & WRITE patches")
    p.add_argument("-w", "--watch", action="store_true", help="Watch clipboard and apply patches automatically")
    p.add_argument("-n", "--dry-run", action="store_true", help="Validate and preview without writing files")
    p.add_argument("--partial", action="store_true", help="Apply valid hunks even if some hunks fail")
    p.add_argument("--force-write", action="store_true", help="Allow WRITE: to overwrite existing files outside .ai/")
    p.add_argument("--ignore-sha", action="store_true", help="Ignore [sha:...] drift checks on FILE: headers")
    p.add_argument("--verify", action="store_true", help="Run verification after applying (ai-gradle / gradlew / pytest)")
    p.add_argument("--verify-cmd", default="", help="Custom shell command for --verify")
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

    if args.watch:
        return _watch_loop(repo_root, args, verify_cmd)

    payload = sys.stdin.read() if not sys.stdin.isatty() else read_clipboard()
    rc = apply_patch_text(
        payload,
        repo_root,
        dry_run=args.dry_run,
        partial=args.partial,
        force_write=args.force_write,
        ignore_sha=args.ignore_sha,
        mode="once",
    )
    if rc == 0 and not args.dry_run and args.verify:
        rc = run_verify(repo_root, verify_cmd)
    return rc


if __name__ == "__main__":
    sys.exit(main())
