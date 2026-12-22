from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai_kit.core.android import get_repomix_ignores
from ai_kit.core.cli_io import emit_output
from ai_kit.core.clipboard import read_clipboard
from ai_kit.core.config import load_config
from ai_kit.core.contracts import (
    PATCH_BLOCK_INSTRUCTIONS,
    PROMPT_OUTPUT_MARKER,
    PROTOCOL_REQUEST_INSTRUCTIONS,
    WRITE_BLOCK_INSTRUCTIONS,
    is_outgoing_prompt,
)
from ai_kit.core.git_repo import find_repo_root, format_sha_block, git_ls_files, run_git
from ai_kit.core.packer import pack_files_markdown
from ai_kit.core.secrets import check_secrets
from ai_kit.core.stack import StackKind, detect_stack

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

SYSTEM_DENY_PREFIXES = (
    "android.", "androidx.", "java.", "javax.", "kotlin.", "kotlinx.",
    "dalvik.", "com.android.", "com.google.", "sun.", "jdk.",
    "org.jetbrains.", "org.junit.", "junit.", "io.mockk.", "org.mockito.",
    "okhttp3.", "retrofit2.", "coil.", "dagger.", "hilt.", "org.koin.",
    "com.squareup.", "io.reactivex.", "org.gradle.", "com.sun.",
    "libcore.", "worker.org.gradle.", "_COROUTINE.",
)

COMMON_VENDOR_2SEG = frozenset({
    "com.google", "org.apache", "io.github", "com.facebook", "com.amazon", "org.eclipse",
})

NOISE_TAGS = frozenset({
    "EGL_emulation", "Choreographer", "InsetsController", "InputMethodManager",
    "OpenGLRenderer", "HWUI", "BLASTBufferQueue", "ViewRootImpl", "SurfaceComposerClient",
    "TrafficStats", "libEGL", "AudioTrack", "MediaCodec", "WifiService", "BatteryStats",
    "ProfileInstaller", "WindowOnBackDispatcher", "ImeTracker", "InsetsSourceConsumer",
})

LOGCAT_THREADTIME_RE = re.compile(
    r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\d+\s+([VDIWEFA])\s+([^:]+?)\s*:\s?(.*)$"
)
LOGCAT_TIME_RE = re.compile(
    r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+([VDIWEFA])/([^:(\s]+)(?:\(\s*\d+\))?:\s?(.*)$"
)
LOGCAT_BRIEF_RE = re.compile(r"^([VDIWEFA])/([^:(\s]+)(?:\(\s*\d+\))?:\s?(.*)$")

JVM_FRAME_RE = re.compile(r"^\s*at\s+([A-Za-z0-9_.$<>]+)\(([^):]+)(?::(\d+))?\)\s*$")
JVM_MORE_RE = re.compile(r"^\s*\.\.\.\s+\d+\s+more\s*$")
JVM_EXC_HEAD_RE = re.compile(
    r"^(?:Caused by:\s*|Suppressed:\s*)?"
    r"(?:[a-zA-Z_][a-zA-Z0-9_.]*(?:Exception|Error|Throwable|Failure)\b"
    r"|FATAL EXCEPTION:.*"
    r"|Process:\s+.*, PID:.*"
    r"|ANR in\s+\S.*"
    r"|Reason:\s+.*"
    r"|Verification failed:.*"
    r"|FAILURE:\s+Build failed.*"
    r"|>\s*Task\s+:\S+\s+FAILED.*)"
)
ANR_THREAD_RE = re.compile(r'^"([^"]+)"\s+(?:daemon\s+)?prio=\d+.*')
OBF_RE = re.compile(r"^[a-z](?:\.[a-z0-9]{1,2})+\.[A-Za-z0-9$]+$")

KOTLINC_URI_RE = re.compile(r"^e:\s*file:/{1,3}(.+?):(\d+)(?::(\d+))?\s+(.+)$")
KOTLINC_REL_RE = re.compile(r"^e:\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::(\d+))?\s+(.+)$")
JAVAC_ERR_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+):\s*error:\s*(.+)$")
LINT_ERR_RE = re.compile(r"^\[(?:detekt|ktlint|ERROR)\]\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::\d+)?\s*(.+)$")

PY_TB_HEAD_RE = re.compile(r"^Traceback \(most recent call last\):$")
PY_CHAIN_RE = re.compile(
    r"^(?:The above exception was the direct cause of the following exception:"
    r"|During handling of the above exception, another exception occurred:)$"
)
PY_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.+))?$')
PY_EXC_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Interrupt)"
    r"|SystemExit|KeyboardInterrupt|StopIteration)(?::.*)?$"
)
PYTEST_FAILED_RE = re.compile(r"^FAILED\s+((?:[A-Za-z]:)?[^\s:]+)(?:::([^\s]+))?(?:\s+-\s+(.*))?$")
PY_DIAG_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:]+\.py):(\d+)(?::(\d+))?:\s*(.+)$")
PY_IGNORE_SEGMENTS = ("/.venv/", "/venv/", "/site-packages/", "/dist-packages/")


@dataclass(slots=True)
class ParsedCrash:
    found: bool
    trace_kind: Literal["jvm", "python", "mixed", "build"]
    trace: str
    files: list[str]
    all_files_count: int
    hotspots: str
    project_frames: int
    system_frames_stripped: int
    obfuscated: bool


def read_adb_logcat(serial: str = "") -> str | None:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        return None
    base_cmd = [adb_bin]
    if serial:
        base_cmd.extend(["-s", serial])
    try:
        st_res = subprocess.run(
            [*base_cmd, "get-state"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if st_res.returncode != 0 or st_res.stdout.strip() != "device":
            return None

        crash_res = subprocess.run(
            [*base_cmd, "logcat", "-b", "crash", "-d", "-v", "threadtime"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        buf = crash_res.stdout
        if buf and re.search(r"FATAL EXCEPTION|Exception|Error|ANR in|Build failed", buf):
            return buf

        err_res = subprocess.run(
            [*base_cmd, "logcat", "-d", "-t", "500", "-v", "threadtime", "*:E"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if err_res.stdout.strip():
            return err_res.stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return None


def _strip_logcat(line: str) -> tuple[str | None, str | None, str]:
    for rx in (LOGCAT_THREADTIME_RE, LOGCAT_TIME_RE, LOGCAT_BRIEF_RE):
        m = rx.match(line)
        if m:
            return m.group(1), m.group(2).strip(), m.group(3)
    return None, None, line


def _to_repo_rel(path_str: str, repo_root: Path, all_repo_files_desc: list[str]) -> str | None:
    cleaned = path_str.strip()
    if not cleaned or "://" in cleaned or cleaned.startswith("<"):
        return None

    norm = cleaned.replace("\\", "/")
    if any(seg in norm for seg in PY_IGNORE_SEGMENTS):
        return None

    p = Path(cleaned)
    if not p.is_absolute():
        cand = (repo_root / p).resolve()
        if cand.is_file() and cand.is_relative_to(repo_root):
            rel = cand.relative_to(repo_root).as_posix()
            if not any(seg in f"/{rel}" for seg in PY_IGNORE_SEGMENTS):
                return rel
        p_abs = Path("/" + cleaned.lstrip("/"))
    else:
        p_abs = p

    try:
        resolved = p_abs.resolve()
        if resolved.is_relative_to(repo_root):
            rel = resolved.relative_to(repo_root).as_posix()
            if not any(seg in f"/{rel}" for seg in PY_IGNORE_SEGMENTS):
                return rel
    except OSError:
        pass

    for rf in all_repo_files_desc:
        if norm == rf or norm.endswith("/" + rf):
            return rf
    return None


def parse_crash_log(
    raw_text: str,
    repo_root: Path,
    *,
    all_crashes: bool = False,
    max_files: int = 8,
    extra_pkgs: list[str] | None = None,
) -> ParsedCrash:
    cleaned_text = ANSI_RE.sub("", raw_text).replace("\r\n", "\n").replace("\r", "\n")

    repo_files = git_ls_files(
        repo_root,
        ["--cached", "--others", "--exclude-standard", "--", "*.kt", "*.java", "*.kts", "*.py"],
    )
    if not repo_files:
        # Fallback if repo has untracked source files in tests/new projects
        repo_files = [
            p.relative_to(repo_root).as_posix()
            for p in repo_root.rglob("*")
            if p.is_file()
            and p.suffix in (".kt", ".java", ".kts", ".py")
            and not any(part in (".git", ".venv", "venv", "build", "__pycache__") for part in p.parts)
        ]
    all_repo_files_desc = sorted(repo_files, key=len, reverse=True)

    pkg_file_map: dict[tuple[str, str], list[str]] = {}
    stem_map: dict[str, list[str]] = {}
    known_pkgs: set[str] = set()
    clean_extra = [p.strip().rstrip(".") for p in (extra_pkgs or []) if p.strip()]
    pkg_prefixes: set[str] = set(clean_extra)

    srcset_re = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+\.(?:kt|java))$")
    for rel in repo_files:
        if not rel.endswith((".kt", ".java")):
            continue
        norm = "/" + rel.replace("\\", "/")
        fname = Path(rel).name
        stem_map.setdefault(fname, []).append(rel)
        m = srcset_re.search(norm)
        if m:
            pkg = m.group(1).replace("/", ".")
            known_pkgs.add(pkg)
            pkg_file_map.setdefault((pkg, fname), []).append(rel)

    for pat in ("**/build.gradle.kts", "**/build.gradle"):
        for gf in list(repo_root.glob(pat))[:25]:
            if "/build/" in gf.as_posix():
                continue
            try:
                gtxt = gf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for km in re.finditer(
                r'\b(?:namespace|applicationId)\s*=?\s*["\']([A-Za-z0-9_.]+)["\']', gtxt
            ):
                pkg_prefixes.add(km.group(1))

    seg_counts: dict[str, int] = {}
    for p in known_pkgs:
        parts = p.split(".")
        if len(parts) >= 2:
            two = ".".join(parts[:2])
            pref = ".".join(parts[:3]) if (two in COMMON_VENDOR_2SEG and len(parts) >= 3) else two
            seg_counts[pref] = seg_counts.get(pref, 0) + 1
    for pref, cnt in seg_counts.items():
        if cnt >= 2 or len(known_pkgs) <= 5:
            pkg_prefixes.add(pref)

    pkg_header_cache: dict[tuple[str, str], bool] = {}

    def file_declares_pkg(rel: str, pkg: str) -> bool:
        key = (rel, pkg)
        if key in pkg_header_cache:
            return pkg_header_cache[key]
        fp = repo_root / rel
        ok = False
        try:
            with fp.open("r", encoding="utf-8", errors="ignore") as fh:
                for idx, line in enumerate(fh):
                    if idx > 25:
                        break
                    st = line.strip()
                    if st.startswith("package "):
                        decl = st[8:].strip().rstrip(";").strip()
                        ok = decl == pkg
                        break
        except OSError:
            pass
        pkg_header_cache[key] = ok
        return ok

    def is_project_pkg(pkg: str) -> bool:
        if not pkg:
            return False
        if pkg in known_pkgs:
            return True
        for pref in clean_extra:
            if pkg == pref or pkg.startswith(pref + "."):
                return True
        for pref in pkg_prefixes:
            if pkg == pref or pkg.startswith(pref + "."):
                return True
        for deny in SYSTEM_DENY_PREFIXES:
            if pkg.startswith(deny):
                return False
        return False

    def resolve_jvm_frame(fqn: str, src_file: str, line_no: int | None) -> tuple[str, int | None, bool] | None:
        if src_file == "Native Method" or "." not in fqn:
            return None
        class_part, _ = fqn.rsplit(".", 1)
        pkg = class_part.rsplit(".", 1)[0] if "." in class_part else ""
        outer_class = class_part.split("$", 1)[0]
        outer_stem = outer_class.rsplit(".", 1)[-1]
        is_inlined_sym = "$$inlined$" in class_part

        if src_file not in ("Unknown Source", "SourceFile") and (pkg, src_file) in pkg_file_map:
            return pkg_file_map[(pkg, src_file)][0], line_no, False

        if is_inlined_sym:
            cands = [
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
                f"{outer_stem}.java",
            ]
            for cname in cands:
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], None, True

        if is_project_pkg(pkg) and src_file not in ("Unknown Source", "SourceFile"):
            cands = stem_map.get(src_file, [])
            for c in cands:
                if file_declares_pkg(c, pkg):
                    return c, line_no, False
            for cname in (
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
            ):
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], line_no, False

        if src_file == "Unknown Source" and is_project_pkg(pkg):
            for cname in (
                f"{outer_stem}.kt",
                f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
                f"{outer_stem}.java",
            ):
                if cname and (pkg, cname) in pkg_file_map:
                    return pkg_file_map[(pkg, cname)][0], None, False
        return None

    normalized: list[tuple[str | None, str | None, str]] = []
    for raw in cleaned_text.splitlines():
        lvl, tag, msg = _strip_logcat(raw)
        if tag and tag in NOISE_TAGS:
            continue
        normalized.append((lvl, tag, msg))

    # Separate Python traceback blocks and JVM/ANR blocks
    jvm_blocks: list[tuple[str, list[str]]] = []
    py_blocks: list[list[str]] = []

    cur_jvm: list[str] = []
    in_crash = False
    in_anr = False
    in_anr_main = False

    def flush_jvm() -> None:
        nonlocal cur_jvm, in_crash, in_anr, in_anr_main
        if cur_jvm:
            jvm_blocks.append(("anr" if in_anr else "crash", cur_jvm))
        cur_jvm = []
        in_crash = False
        in_anr = False
        in_anr_main = False

    cur_py: list[str] = []
    in_py_tb = False
    py_wait_chain = False

    def flush_py() -> None:
        nonlocal cur_py, in_py_tb, py_wait_chain
        if cur_py:
            py_blocks.append(cur_py)
        cur_py = []
        in_py_tb = False
        py_wait_chain = False

    idx = 0
    while idx < len(normalized):
        _, _, msg = normalized[idx]
        s = msg.strip()
        raw_msg = msg.rstrip()

        # Python traceback state machine
        if PY_TB_HEAD_RE.match(s):
            flush_jvm()
            if not py_wait_chain:
                flush_py()
            in_py_tb = True
            py_wait_chain = False
            cur_py.append(s)
            idx += 1
            continue

        if py_wait_chain:
            if s == "":
                idx += 1
                continue
            if PY_CHAIN_RE.match(s):
                cur_py.append(s)
                idx += 1
                continue
            flush_py()

        if in_py_tb:
            if PY_FRAME_RE.match(raw_msg):
                cur_py.append(raw_msg)
                # Attach indented code line (and optional Python 3.11+ caret line)
                if idx + 1 < len(normalized):
                    nxt = normalized[idx + 1][2].rstrip()
                    if nxt.startswith("    ") and not PY_FRAME_RE.match(nxt) and not PY_EXC_RE.match(nxt.strip()):
                        cur_py.append(nxt)
                        idx += 1
                        if idx + 1 < len(normalized):
                            caret = normalized[idx + 1][2].rstrip()
                            if caret.startswith("    ") and set(caret.strip()) <= {"^", "~"}:
                                cur_py.append(caret)
                                idx += 1
                idx += 1
                continue
            if PY_EXC_RE.match(s):
                cur_py.append(s)
                in_py_tb = False
                py_wait_chain = True
                idx += 1
                continue
            if s == "" or raw_msg.startswith("    "):
                if s:
                    cur_py.append(raw_msg)
                idx += 1
                continue
            flush_py()

        # ANR
        if s.startswith("ANR in "):
            flush_jvm()
            in_anr = True
            cur_jvm.append(s)
            idx += 1
            continue
        if in_anr:
            if s.startswith(("Reason:", "Load:", "CPU usage")):
                cur_jvm.append(s)
                idx += 1
                continue
            if s.startswith("FATAL EXCEPTION:") or (
                JVM_EXC_HEAD_RE.match(s) and not s.startswith(("FAILURE:", "> Task"))
            ):
                flush_jvm()
            else:
                tm = ANR_THREAD_RE.match(s)
                if tm:
                    in_anr_main = tm.group(1) == "main"
                    if in_anr_main:
                        cur_jvm.append(s)
                    idx += 1
                    continue
                if in_anr_main:
                    if JVM_FRAME_RE.match(s) or "waiting to lock" in s or "held by thread" in s:
                        cur_jvm.append(s)
                    elif s == "":
                        in_anr_main = False
                idx += 1
                continue

        # JVM Crash / Exception / Assertion
        if s.startswith("FATAL EXCEPTION:"):
            flush_jvm()
            in_crash = True
            cur_jvm.append(s)
            idx += 1
            continue

        if JVM_EXC_HEAD_RE.match(s) and not s.startswith(("FAILURE:", "> Task")):
            if not in_crash:
                in_crash = True
            elif s.startswith(("Caused by:", "Suppressed:", "Process:")):
                pass
            elif cur_jvm and (
                any(JVM_FRAME_RE.match(x.strip()) for x in cur_jvm[-5:])
                or any(x.startswith("... ") for x in cur_jvm[-2:])
            ):
                flush_jvm()
                in_crash = True
            cur_jvm.append(s)
            idx += 1
            continue

        if in_crash:
            if (
                JVM_FRAME_RE.match(s)
                or JVM_MORE_RE.match(s)
                or s.startswith(("expected:<", "but was:<", "Actually,", "at line "))
                or (
                    cur_jvm
                    and cur_jvm[-1]
                    and not JVM_FRAME_RE.match(cur_jvm[-1].strip())
                    and not cur_jvm[-1].startswith(("FATAL EXCEPTION:", "Process:", "... "))
                    and s
                    and len(s) < 220
                    and len(cur_jvm) < 40
                    and not s.startswith(("---", "===", "SELECT ", "I/", "D/"))
                )
            ):
                cur_jvm.append(s)
            else:
                flush_jvm()
        idx += 1

    flush_jvm()
    flush_py()

    selected_jvm = jvm_blocks if all_crashes else (jvm_blocks[-1:] if jvm_blocks else [])
    selected_py = py_blocks if all_crashes else (py_blocks[-1:] if py_blocks else [])

    # Compiler / build / pytest / ruff / mypy diagnostics
    compiler_items: list[tuple[str | None, int | None, str]] = []
    gradle_headers: list[str] = []
    i = 0
    while i < len(normalized):
        _, _, msg = normalized[i]
        s = msg.strip()
        if s.startswith(("FAILURE: Build failed", "> Task ")) and ("FAILED" in s or "Build failed" in s):
            if s not in gradle_headers:
                gradle_headers.append(s)
            i += 1
            continue

        pm = PYTEST_FAILED_RE.match(s)
        if pm:
            rel = _to_repo_rel(pm.group(1), repo_root, all_repo_files_desc)
            if rel or pm.group(1).endswith(".py"):
                compiler_items.append((rel, None, s))
                i += 1
                continue

        matched_err: tuple[str | None, int, str, str] | None = None
        for rx in (KOTLINC_URI_RE, KOTLINC_REL_RE, JAVAC_ERR_RE, LINT_ERR_RE):
            m = rx.match(s)
            if m:
                raw_path = m.group(1)
                lno = int(m.group(2))
                desc = m.group(4) if m.lastindex == 4 else m.group(3)
                rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)
                matched_err = (rel, lno, desc, raw_path)
                break

        if matched_err:
            rel, lno, desc, raw_path = matched_err
            disp = f"{rel}:{lno}" if rel else f"{raw_path}:{lno}"
            entry_lines = [f"e: {disp} {desc}"]
            j = i + 1
            while j < len(normalized) and j <= i + 4:
                ns = normalized[j][2].strip()
                if (
                    ns
                    and not ns.startswith(("e: ", "> Task ", "FAILURE:", "w: ", "at "))
                    and any(
                        k in ns
                        for k in ("Actual", "Expected", "Candidate", "found", "required", "Argument", "^")
                    )
                ):
                    entry_lines.append("   " + ns)
                    j += 1
                    continue
                break
            compiler_items.append((rel, lno, "\n".join(entry_lines)))
            i = j
            continue

        dm = PY_DIAG_RE.match(s)
        if dm:
            raw_path = dm.group(1)
            lno = int(dm.group(2))
            desc = dm.group(4)
            rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)
            if rel:
                entry_lines = [f"{rel}:{lno}: {desc}"]
                j = i + 1
                while j < len(normalized) and j <= i + 4:
                    ns = normalized[j][2].rstrip()
                    if ns.startswith("E   "):
                        entry_lines.append("  " + ns)
                        j += 1
                        continue
                    break
                compiler_items.append((rel, lno, "\n".join(entry_lines)))
                i = j
                continue

        i += 1

    if not selected_jvm and not selected_py and not compiler_items and not gradle_headers:
        return ParsedCrash(
            found=False,
            trace_kind="build",
            trace="",
            files=[],
            all_files_count=0,
            hotspots="",
            project_frames=0,
            system_frames_stripped=0,
            obfuscated=False,
        )

    out_trace_sections: list[str] = []
    ordered_root_cause_hits: list[tuple[str, int | None]] = []
    obfuscated_frames = 0
    total_project_frames = 0
    total_system_frames = 0

    def _flush_skipped(lines: list[str], count: int) -> int:
        if count > 0:
            lines.append(f"  ... [скрыто {count} системных фреймов]")
        return 0

    # 1. Process JVM blocks (Caused by: reversed -> deepest cause first)
    jvm_cause_hits: list[list[tuple[str, int | None]]] = []
    for btype, blines in selected_jvm:
        sec_lines: list[str] = []
        skipped = 0
        cur_cause: list[tuple[str, int | None]] = []

        for ln in blines:
            s = ln.strip()
            fm = JVM_FRAME_RE.match(s)
            if fm:
                fqn = fm.group(1)
                src = fm.group(2)
                lno = int(fm.group(3)) if fm.group(3) else None
                res = resolve_jvm_frame(fqn, src, lno)
                if res is not None:
                    skipped = _flush_skipped(sec_lines, skipped)
                    rel, eff_lno, is_inlined = res
                    total_project_frames += 1
                    cur_cause.append((rel, eff_lno))
                    if is_inlined:
                        sec_lines.append(f"  at {fqn} [inlined in {rel}]")
                    elif eff_lno is not None:
                        sec_lines.append(f"  at {fqn} ({rel}:{eff_lno})")
                    else:
                        sec_lines.append(f"  at {fqn} ({rel})")
                else:
                    skipped += 1
                    total_system_frames += 1
                    if src == "SourceFile" or OBF_RE.match(fqn.rsplit(".", 1)[0]):
                        obfuscated_frames += 1
                continue

            if JVM_MORE_RE.match(s):
                continue

            if s.startswith(("Caused by:", "Suppressed:")):
                skipped = _flush_skipped(sec_lines, skipped)
                if cur_cause:
                    jvm_cause_hits.append(cur_cause)
                    cur_cause = []
                sec_lines.append(s)
                continue

            skipped = _flush_skipped(sec_lines, skipped)
            sec_lines.append(s)

        skipped = _flush_skipped(sec_lines, skipped)
        if cur_cause:
            jvm_cause_hits.append(cur_cause)

        title = "ANR" if btype == "anr" else "Crash / Exception"
        out_trace_sections.append(f"[{title}]\n" + "\n".join(sec_lines))

    for hits in reversed(jvm_cause_hits):
        ordered_root_cause_hits.extend(hits)

    # 2. Process Python tracebacks (earliest chained cause first, deepest frame in each first)
    for blines in selected_py:
        sec_lines = []
        skipped = 0
        py_segments: list[list[tuple[str, int | None]]] = []
        cur_seg: list[tuple[str, int | None]] = []

        j = 0
        while j < len(blines):
            ln = blines[j]
            s = ln.strip()
            fm = PY_FRAME_RE.match(ln)
            if fm:
                raw_path = fm.group(1)
                lno = int(fm.group(2))
                func = fm.group(3)
                rel = _to_repo_rel(raw_path, repo_root, all_repo_files_desc)

                # Consume optional indented code line + caret line attached to this frame
                extra_code: list[str] = []
                if j + 1 < len(blines) and blines[j + 1].startswith("    ") and not PY_FRAME_RE.match(blines[j + 1]):
                    extra_code.append(blines[j + 1])
                    j += 1
                    if j + 1 < len(blines) and blines[j + 1].startswith("    ") and set(blines[j + 1].strip()) <= {"^", "~"}:
                        extra_code.append(blines[j + 1])
                        j += 1

                if rel is not None:
                    skipped = _flush_skipped(sec_lines, skipped)
                    total_project_frames += 1
                    cur_seg.append((rel, lno))
                    in_part = f", in {func}" if func else ""
                    sec_lines.append(f'  File "{rel}", line {lno}{in_part}')
                    sec_lines.extend(extra_code)
                else:
                    skipped += 1
                    total_system_frames += 1
                j += 1
                continue

            if PY_CHAIN_RE.match(s):
                skipped = _flush_skipped(sec_lines, skipped)
                if cur_seg:
                    py_segments.append(cur_seg)
                    cur_seg = []
                sec_lines.append(s)
                j += 1
                continue

            skipped = _flush_skipped(sec_lines, skipped)
            sec_lines.append(ln)
            j += 1

        skipped = _flush_skipped(sec_lines, skipped)
        if cur_seg:
            py_segments.append(cur_seg)

        for seg in py_segments:
            ordered_root_cause_hits.extend(reversed(seg))

        out_trace_sections.append("[Python Traceback]\n" + "\n".join(sec_lines))

    # 3. Compiler / Build / Lint diagnostics
    if gradle_headers or compiler_items:
        glines = list(gradle_headers[:5])
        for rel, lno, text in compiler_items[:15]:
            glines.append(text)
            if rel:
                ordered_root_cause_hits.append((rel, lno))
        out_trace_sections.append("[Build / Compiler / Lint]\n" + "\n".join(glines))

    ordered_files: list[str] = []
    file_lines_map: dict[str, list[int]] = {}
    for rel, lno in ordered_root_cause_hits:
        if rel not in ordered_files:
            ordered_files.append(rel)
        if lno is not None:
            lst = file_lines_map.setdefault(rel, [])
            if lno not in lst and len(lst) < 5:
                lst.append(lno)

    suspect_files = ordered_files[:max_files]
    hotspot_lines: list[str] = []
    for rel in suspect_files:
        lns = file_lines_map.get(rel, [])
        if lns:
            hotspot_lines.append(f"- `{rel}` (строки: {', '.join(str(x) for x in lns)})")
        else:
            hotspot_lines.append(f"- `{rel}`")

    has_jvm = bool(selected_jvm or gradle_headers or any(f.endswith((".kt", ".java", ".kts")) for f in ordered_files))
    has_py = bool(selected_py or any(f.endswith(".py") for f in ordered_files))
    if has_py and not has_jvm:
        trace_kind: Literal["jvm", "python", "mixed", "build"] = "python"
    elif has_jvm and not has_py:
        trace_kind = "jvm"
    elif has_py and has_jvm:
        trace_kind = "mixed"
    else:
        trace_kind = "build"

    return ParsedCrash(
        found=True,
        trace_kind=trace_kind,
        trace="\n\n".join(out_trace_sections),
        files=suspect_files,
        all_files_count=len(ordered_files),
        hotspots="\n".join(hotspot_lines),
        project_frames=total_project_frames,
        system_frames_stripped=total_system_frames,
        obfuscated=(total_project_frames == 0 and obfuscated_frames >= 2),
    )


def _build_prompt(stack: StackKind, trace_kind: str) -> str:
    use_python = trace_kind == "python" or (stack == "python" and trace_kind != "jvm")
    if use_python:
        intro = (
            "Ты Senior Python-разработчик (CLI, stdlib, pytest, ruff). "
            "Найди корневую причину сбоя/ошибки ниже и предложи минимальный фикс."
        )
        env_rule = (
            "- Системные и библиотечные фреймы уже удалены. НЕ обвиняй Python/библиотеки, "
            "если код проекта нарушает их контракт (типы, кодировки, пути, ресурсы, edge-cases)."
        )
    elif stack == "generic" and trace_kind != "jvm":
        intro = (
            "Ты Senior software engineer. "
            "Найди корневую причину сбоя/ошибки ниже и предложи минимальный фикс."
        )
        env_rule = (
            "- Системные фреймы уже удалены. Фокусируйся на контрактах проектного кода, "
            "обработке ошибок и граничных случаях."
        )
    else:
        intro = (
            "Ты Senior Android-developer (Kotlin, Jetpack Compose, Coroutines). "
            "Найди корневую причину сбоя/ошибки ниже и предложи минимальный фикс."
        )
        env_rule = (
            "- Системные фреймы уже удалены. НЕ обвиняй фреймворк/ОС, если код проекта нарушает "
            "его контракт (lifecycle, nullability, Main-thread, CancellationException, Compose stability, race condition)."
        )

    return (
        f"{intro}\n\n"
        f"{PROMPT_OUTPUT_MARKER}\n"
        f"{env_rule}\n"
        "- Сначала кратко (1–3 строки) укажи корневую причину и точный сценарий сбоя.\n"
        "- Затем выдай ТОЛЬКО минимальное исправление строго внутри ОДНОГО markdown-блока ```text в формате:\n"
        f"{PATCH_BLOCK_INSTRUCTIONS}\n"
        "Для создания нового файла используй формат:\n"
        f"{WRITE_BLOCK_INSTRUCTIONS}\n"
        "(Поле [sha:...] копируй из метаданных.)\n"
        f"{PROTOCOL_REQUEST_INSTRUCTIONS}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai-fix", description="Extract crash/traceback context and suspect files for AI")
    p.add_argument("--logcat", action="store_true", help="Pull latest crash/ANR directly from adb")
    p.add_argument("-s", "--serial", default="", help="ADB device serial")
    p.add_argument("--all", action="store_true", help="Include all crash blocks instead of only the latest")
    p.add_argument("--pkg", action="append", default=[], dest="extra_pkgs", help="Extra project package prefix (repeatable)")
    p.add_argument("--max-files", type=int, default=8, help="Max suspect files to pack (default: 8)")
    p.add_argument("--no-git", action="store_true", help="Skip recent git log hints for suspect files")
    p.add_argument("--trace-only", action="store_true", help="Print only cleaned trace & resolved files")
    p.add_argument("--allow-secrets", action="store_true", help="Do not abort if secret scanner flags log or code")
    p.add_argument("--no-prompt", action="store_true", help="Do not prepend debugging prompt")
    p.add_argument("--stdout", action="store_true", help="Print to stdout instead of clipboard")
    p.add_argument("--max-tokens", type=int, default=None, help="Warn if output exceeds N estimated tokens")
    p.add_argument("source_file", nargs="?", default="", help="Optional crash log file path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_files < 1:
        print(f"❌ --max-files должно быть >= 1, получено: {args.max_files}", file=sys.stderr)
        return 2
    if args.max_tokens is not None and args.max_tokens < 1:
        print(f"❌ --max-tokens должно быть >= 1, получено: {args.max_tokens}", file=sys.stderr)
        return 2

    repo_root = find_repo_root(require_git=True)
    if repo_root is None:
        print("❌ Запустите из директории git-репозитория.", file=sys.stderr)
        return 1

    cfg = load_config(repo_root)
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_tokens
    stack = detect_stack(repo_root)
    merged_pkgs = list(dict.fromkeys([*cfg.extra_packages, *args.extra_pkgs]))

    raw_input = ""
    input_src = ""
    if args.source_file:
        src_path = Path(args.source_file)
        if not src_path.is_file():
            print(f"❌ Файл не найден: {args.source_file}", file=sys.stderr)
            return 1
        raw_input = src_path.read_text(encoding="utf-8", errors="replace")
        input_src = f"file:{args.source_file}"
    elif args.logcat:
        adb_buf = read_adb_logcat(args.serial)
        if not adb_buf:
            print(
                "❌ Не удалось получить краш из adb logcat (проверьте подключение устройства / -s SERIAL).",
                file=sys.stderr,
            )
            return 1
        raw_input = adb_buf
        input_src = "adb-logcat"
    elif not sys.stdin.isatty():
        raw_input = sys.stdin.read()
        input_src = "stdin"
    else:
        raw_input = read_clipboard()
        input_src = "clipboard"

    if input_src == "clipboard" and is_outgoing_prompt(raw_input):
        parsed = ParsedCrash(False, "build", "", [], 0, "", 0, 0, False)
    else:
        parsed = parse_crash_log(
            raw_input,
            repo_root,
            all_crashes=args.all,
            max_files=args.max_files,
            extra_pkgs=merged_pkgs,
        )

    if not parsed.found and input_src == "clipboard":
        adb_buf = read_adb_logcat(args.serial)
        if adb_buf:
            print("ℹ️  В буфере нет стектрейса — проверяю adb logcat...", file=sys.stderr)
            parsed = parse_crash_log(
                adb_buf,
                repo_root,
                all_crashes=args.all,
                max_files=args.max_files,
                extra_pkgs=merged_pkgs,
            )
            if parsed.found:
                input_src = "adb-logcat(auto)"

    if not parsed.found:
        print(f"❌ Стектрейс, ANR или ошибка сборки не найдены (источник: {input_src}).", file=sys.stderr)
        if stack == "android":
            print(
                "   Скопируйте лог из Logcat/Gradle или подключите устройство и выполните 'ai-fix --logcat'.",
                file=sys.stderr,
            )
        else:
            print("   Передайте лог в stdin, укажите файл или скопируйте traceback/pytest в буфер.", file=sys.stderr)
        return 1

    if parsed.obfuscated:
        print("⚠️  Похоже на R8/ProGuard-обфускацию (SourceFile / минифицированные пакеты).", file=sys.stderr)
        print("   Сначала деобфусцируйте лог через retrace с вашим mapping.txt, затем передайте в ai-fix.", file=sys.stderr)

    if args.trace_only:
        print(
            f"=== Источник: {input_src} | Проектных фреймов: {parsed.project_frames} "
            f"| Скрыто системных: {parsed.system_frames_stripped} ==="
        )
        print(parsed.trace)
        if parsed.hotspots:
            print(
                f"\n=== Точки падения (root cause first, показано до {args.max_files} из {parsed.all_files_count}) ==="
            )
            print(parsed.hotspots)
        return 0

    git_hints = ""
    if not args.no_git and parsed.files:
        hint_lines: list[str] = []
        for f in parsed.files[:4]:
            log_out = run_git(repo_root, ["log", "-n", "3", "--oneline", "--", f])
            if log_out:
                joined = " | ".join(log_out.splitlines())
                hint_lines.append(f"  - `{f}`: {joined}")
        if hint_lines:
            git_hints = "### Недавние коммиты по подозреваемым файлам\n" + "\n".join(hint_lines)

    sha_block = format_sha_block(repo_root, parsed.files, limit=30) if parsed.files else ""

    packed_code = ""
    if parsed.files:
        packed_code = pack_files_markdown(
            repo_root,
            parsed.files,
            line_numbers=True,
            ignore_pattern=get_repomix_ignores(stack, cfg.extra_excludes),
        )
    else:
        print(
            "⚠️  Проектные файлы в стектрейсе не найдены (попробуйте --pkg <ваш.пакет>). Отправляю очищенные заголовки ошибки.",
            file=sys.stderr,
        )

    sections: list[str] = []
    if not args.no_prompt:
        sections.append(_build_prompt(stack, parsed.trace_kind))
    if packed_code:
        sections.append(packed_code)
    if git_hints:
        sections.append(git_hints)
    if sha_block:
        sections.append(sha_block)
    if parsed.hotspots:
        sections.append(f"### Точки падения (root cause first)\n{parsed.hotspots}")
    fence = "`" * 3
    sections.append(f"### Очищенный лог ошибки (системные фреймы удалены)\n{fence}text\n{parsed.trace}\n{fence}")

    output = "\n\n".join(sections)

    if not check_secrets(output, allow_secrets=args.allow_secrets):
        return 2

    summary = (
        f"✅ [{input_src} | файлов: {len(parsed.files)} | скрыто системных фреймов: "
        f"{parsed.system_frames_stripped}] Скопировано!"
    )
    return emit_output(
        output,
        to_stdout=args.stdout,
        max_tokens=max_tokens,
        summary_line=summary,
        large_hint="Совет: 'ai-fix --max-files 4'.",
    )


if __name__ == "__main__":
    sys.exit(main())
