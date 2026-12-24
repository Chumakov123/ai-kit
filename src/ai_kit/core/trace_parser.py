from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ai_kit.core.git_repo import _to_repo_rel, git_ls_files

TraceKind = Literal["jvm", "python", "mixed", "build"]
NormalizedLine = tuple[str | None, str | None, str]

ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

SYSTEM_DENY_PREFIXES = (
    "android.",
    "androidx.",
    "java.",
    "javax.",
    "kotlin.",
    "kotlinx.",
    "dalvik.",
    "com.android.",
    "com.google.",
    "sun.",
    "jdk.",
    "org.jetbrains.",
    "org.junit.",
    "junit.",
    "io.mockk.",
    "org.mockito.",
    "okhttp3.",
    "retrofit2.",
    "coil.",
    "dagger.",
    "hilt.",
    "org.koin.",
    "com.squareup.",
    "io.reactivex.",
    "org.gradle.",
    "com.sun.",
    "libcore.",
    "worker.org.gradle.",
    "_COROUTINE.",
)

COMMON_VENDOR_2SEG = frozenset(
    {"com.google", "org.apache", "io.github", "com.facebook", "com.amazon", "org.eclipse"}
)

NOISE_TAGS = frozenset(
    {
        "EGL_emulation",
        "Choreographer",
        "InsetsController",
        "InputMethodManager",
        "OpenGLRenderer",
        "HWUI",
        "BLASTBufferQueue",
        "ViewRootImpl",
        "SurfaceComposerClient",
        "TrafficStats",
        "libEGL",
        "AudioTrack",
        "MediaCodec",
        "WifiService",
        "BatteryStats",
        "ProfileInstaller",
        "WindowOnBackDispatcher",
        "ImeTracker",
        "InsetsSourceConsumer",
    }
)

LOGCAT_THREADTIME_RE = re.compile(
    r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\d+\s+([VDIWEFA])\s+([^\s:][^:]*):\s?(.*)$"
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

SRCSET_RE = re.compile(r"/src/[^/]+/(?:kotlin|java)/(.+)/([^/]+\.(?:kt|java))$")
GRADLE_PKG_RE = re.compile(r'\b(?:namespace|applicationId)\s*=?\s*["\']([A-Za-z0-9_.]+)["\']')

KOTLINC_URI_RE = re.compile(r"^e:\s*file:/{1,3}(.+?):(\d+)(?::(\d+))?\s+(.+)$")
KOTLINC_REL_RE = re.compile(
    r"^e:\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::(\d+))?\s+(.+)$"
)
JAVAC_ERR_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+):\s*error:\s*(.+)$")
LINT_ERR_RE = re.compile(
    r"^\[(?:detekt|ktlint|ERROR)\]\s*((?:[A-Za-z]:)?[^\s:]+\.(?:kt|java|kts)):(\d+)(?::\d+)?\s*(.+)$"
)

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

FALLBACK_SKIP_PARTS = frozenset({".git", ".venv", "venv", "build", "__pycache__"})
SOURCE_SUFFIXES = (".kt", ".java", ".kts", ".py")
COMPILER_CONT_HINTS = ("Actual", "Expected", "Candidate", "found", "required", "Argument", "^")


@dataclass(slots=True)
class ParsedCrash:
    found: bool
    trace_kind: TraceKind
    trace: str
    files: list[str]
    all_files_count: int
    hotspots: str
    project_frames: int
    system_frames_stripped: int
    obfuscated: bool


@dataclass(slots=True)
class ProjectIndex:
    repo_root: Path
    all_repo_files_desc: list[str]
    pkg_file_map: dict[tuple[str, str], list[str]]
    stem_map: dict[str, list[str]]
    known_pkgs: set[str]
    clean_extra: list[str]
    pkg_prefixes: set[str]
    pkg_header_cache: dict[tuple[str, str], bool] = field(default_factory=dict)


@dataclass(slots=True)
class LogBlocks:
    jvm_blocks: list[tuple[str, list[str]]] = field(default_factory=list)
    py_blocks: list[list[str]] = field(default_factory=list)


@dataclass(slots=True)
class DiagnosticsResult:
    gradle_headers: list[str] = field(default_factory=list)
    compiler_items: list[tuple[str | None, int | None, str]] = field(default_factory=list)


@dataclass(slots=True)
class FormattedSection:
    text: str
    hits: list[tuple[str, int | None]]
    project_frames: int = 0
    system_frames: int = 0
    obfuscated_frames: int = 0


@dataclass(slots=True)
class _BlockScanState:
    blocks: LogBlocks = field(default_factory=LogBlocks)
    cur_jvm: list[str] = field(default_factory=list)
    in_crash: bool = False
    in_anr: bool = False
    in_anr_main: bool = False
    cur_py: list[str] = field(default_factory=list)
    in_py_tb: bool = False
    py_wait_chain: bool = False


def strip_logcat(line: str) -> NormalizedLine:
    for rx in (LOGCAT_THREADTIME_RE, LOGCAT_TIME_RE, LOGCAT_BRIEF_RE):
        m = rx.match(line)
        if m:
            return m.group(1), m.group(2).strip(), m.group(3)
    return None, None, line


def normalize_log_lines(raw_text: str) -> list[NormalizedLine]:
    cleaned_text = ANSI_RE.sub("", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    normalized: list[NormalizedLine] = []
    for raw in cleaned_text.splitlines():
        lvl, tag, msg = strip_logcat(raw)
        if tag and tag in NOISE_TAGS:
            continue
        normalized.append((lvl, tag, msg))
    return normalized


def _is_fallback_source_file(path: Path) -> bool:
    if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
        return False
    return not any(part in FALLBACK_SKIP_PARTS for part in path.parts)


def _collect_repo_source_files(repo_root: Path) -> list[str]:
    repo_files = git_ls_files(
        repo_root,
        ["--cached", "--others", "--exclude-standard", "--", "*.kt", "*.java", "*.kts", "*.py"],
    )
    if repo_files:
        return repo_files
    return [
        p.relative_to(repo_root).as_posix()
        for p in repo_root.rglob("*")
        if _is_fallback_source_file(p)
    ]


def _scan_jvm_sources(
    repo_files: list[str],
) -> tuple[dict[tuple[str, str], list[str]], dict[str, list[str]], set[str]]:
    pkg_file_map: dict[tuple[str, str], list[str]] = {}
    stem_map: dict[str, list[str]] = {}
    known_pkgs: set[str] = set()
    for rel in repo_files:
        if not rel.endswith((".kt", ".java")):
            continue
        norm = "/" + rel.replace("\\", "/")
        fname = Path(rel).name
        stem_map.setdefault(fname, []).append(rel)
        m = SRCSET_RE.search(norm)
        if m:
            pkg = m.group(1).replace("/", ".")
            known_pkgs.add(pkg)
            pkg_file_map.setdefault((pkg, fname), []).append(rel)
    return pkg_file_map, stem_map, known_pkgs


def _collect_gradle_pkg_prefixes(repo_root: Path) -> set[str]:
    prefixes: set[str] = set()
    for pat in ("**/build.gradle.kts", "**/build.gradle"):
        for gf in list(repo_root.glob(pat))[:25]:
            if "/build/" in gf.as_posix():
                continue
            try:
                gtxt = gf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for km in GRADLE_PKG_RE.finditer(gtxt):
                prefixes.add(km.group(1))
    return prefixes


def _infer_pkg_prefixes(known_pkgs: set[str]) -> set[str]:
    seg_counts: dict[str, int] = {}
    for pkg in known_pkgs:
        parts = pkg.split(".")
        if len(parts) < 2:
            continue
        two = ".".join(parts[:2])
        is_vendor_3seg = two in COMMON_VENDOR_2SEG and len(parts) >= 3
        pref = ".".join(parts[:3]) if is_vendor_3seg else two
        seg_counts[pref] = seg_counts.get(pref, 0) + 1
    return {pref for pref, cnt in seg_counts.items() if cnt >= 2 or len(known_pkgs) <= 5}


def build_project_index(repo_root: Path, extra_pkgs: list[str] | None = None) -> ProjectIndex:
    repo_files = _collect_repo_source_files(repo_root)
    pkg_file_map, stem_map, known_pkgs = _scan_jvm_sources(repo_files)
    clean_extra = [p.strip().rstrip(".") for p in (extra_pkgs or []) if p.strip()]
    pkg_prefixes = set(clean_extra)
    pkg_prefixes.update(_collect_gradle_pkg_prefixes(repo_root))
    pkg_prefixes.update(_infer_pkg_prefixes(known_pkgs))
    return ProjectIndex(
        repo_root=repo_root,
        all_repo_files_desc=sorted(repo_files, key=len, reverse=True),
        pkg_file_map=pkg_file_map,
        stem_map=stem_map,
        known_pkgs=known_pkgs,
        clean_extra=clean_extra,
        pkg_prefixes=pkg_prefixes,
    )


def _file_declares_pkg(index: ProjectIndex, rel: str, pkg: str) -> bool:
    key = (rel, pkg)
    if key in index.pkg_header_cache:
        return index.pkg_header_cache[key]
    ok = False
    try:
        with (index.repo_root / rel).open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, line in enumerate(fh):
                if idx > 25:
                    break
                st = line.strip()
                if st.startswith("package "):
                    ok = st[8:].strip().rstrip(";").strip() == pkg
                    break
    except OSError:
        pass
    index.pkg_header_cache[key] = ok
    return ok


def _matches_prefix(pkg: str, prefixes: set[str] | list[str]) -> bool:
    return any(pkg == pref or pkg.startswith(pref + ".") for pref in prefixes)


def _is_project_pkg(index: ProjectIndex, pkg: str) -> bool:
    if not pkg:
        return False
    if pkg in index.known_pkgs:
        return True
    return _matches_prefix(pkg, index.clean_extra) or _matches_prefix(pkg, index.pkg_prefixes)


def _find_outer_pkg_file(
    index: ProjectIndex, pkg: str, outer_stem: str, *, include_java: bool
) -> str | None:
    cands = [
        f"{outer_stem}.kt",
        f"{outer_stem[:-2]}.kt" if outer_stem.endswith("Kt") else "",
    ]
    if include_java:
        cands.append(f"{outer_stem}.java")
    for cname in cands:
        if cname and (pkg, cname) in index.pkg_file_map:
            return index.pkg_file_map[(pkg, cname)][0]
    return None


def _resolve_fallback_pkg_file(
    index: ProjectIndex, pkg: str, outer_stem: str, *, include_java: bool, is_inlined: bool
) -> tuple[str, int | None, bool] | None:
    found = _find_outer_pkg_file(index, pkg, outer_stem, include_java=include_java)
    if found is None:
        return None
    return found, None, is_inlined


def _resolve_known_project_src(
    index: ProjectIndex, pkg: str, src_file: str, outer_stem: str, line_no: int | None
) -> tuple[str, int | None, bool] | None:
    for cand in index.stem_map.get(src_file, []):
        if _file_declares_pkg(index, cand, pkg):
            return cand, line_no, False
    found = _find_outer_pkg_file(index, pkg, outer_stem, include_java=False)
    if found is None:
        return None
    return found, line_no, False


def resolve_jvm_frame(
    index: ProjectIndex, fqn: str, src_file: str, line_no: int | None
) -> tuple[str, int | None, bool] | None:
    if src_file == "Native Method" or "." not in fqn:
        return None
    class_part, _ = fqn.rsplit(".", 1)
    pkg = class_part.rsplit(".", 1)[0] if "." in class_part else ""
    outer_stem = class_part.split("$", 1)[0].rsplit(".", 1)[-1]
    known_src = src_file not in ("Unknown Source", "SourceFile")

    if known_src and (pkg, src_file) in index.pkg_file_map:
        return index.pkg_file_map[(pkg, src_file)][0], line_no, False
    if "$$inlined$" in class_part:
        return _resolve_fallback_pkg_file(
            index, pkg, outer_stem, include_java=True, is_inlined=True
        )
    if not _is_project_pkg(index, pkg):
        return None
    if known_src:
        return _resolve_known_project_src(index, pkg, src_file, outer_stem, line_no)
    if src_file == "Unknown Source":
        return _resolve_fallback_pkg_file(
            index, pkg, outer_stem, include_java=True, is_inlined=False
        )
    return None


def _flush_jvm(state: _BlockScanState) -> None:
    if state.cur_jvm:
        kind = "anr" if state.in_anr else "crash"
        state.blocks.jvm_blocks.append((kind, state.cur_jvm))
    state.cur_jvm = []
    state.in_crash = False
    state.in_anr = False
    state.in_anr_main = False


def _flush_py(state: _BlockScanState) -> None:
    if state.cur_py:
        state.blocks.py_blocks.append(state.cur_py)
    state.cur_py = []
    state.in_py_tb = False
    state.py_wait_chain = False


def _is_py_caret_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and line.startswith("    ") and set(stripped) <= {"^", "~"}


def _take_py_code_lines(normalized: list[NormalizedLine], start: int) -> tuple[list[str], int]:
    extras: list[str] = []
    idx = start
    if idx + 1 >= len(normalized):
        return extras, idx
    nxt = normalized[idx + 1][2].rstrip()
    if not nxt.startswith("    ") or PY_FRAME_RE.match(nxt) or PY_EXC_RE.match(nxt.strip()):
        return extras, idx
    extras.append(nxt)
    idx += 1
    if idx + 1 < len(normalized):
        caret = normalized[idx + 1][2].rstrip()
        if _is_py_caret_line(caret):
            extras.append(caret)
            idx += 1
    return extras, idx


def _consume_in_py_tb(state: _BlockScanState, normalized: list[NormalizedLine], idx: int) -> int | None:
    raw_msg = normalized[idx][2].rstrip()
    s = raw_msg.strip()
    if PY_FRAME_RE.match(raw_msg):
        state.cur_py.append(raw_msg)
        extras, new_idx = _take_py_code_lines(normalized, idx)
        state.cur_py.extend(extras)
        return new_idx + 1
    if PY_EXC_RE.match(s):
        state.cur_py.append(s)
        state.in_py_tb = False
        state.py_wait_chain = True
        return idx + 1
    if s == "" or raw_msg.startswith("    "):
        if s:
            state.cur_py.append(raw_msg)
        return idx + 1
    _flush_py(state)
    return None


def _consume_py_step(
    state: _BlockScanState, normalized: list[NormalizedLine], idx: int
) -> int | None:
    raw_msg = normalized[idx][2].rstrip()
    s = raw_msg.strip()
    if PY_TB_HEAD_RE.match(s):
        _flush_jvm(state)
        if not state.py_wait_chain:
            _flush_py(state)
        state.in_py_tb = True
        state.py_wait_chain = False
        state.cur_py.append(s)
        return idx + 1
    if state.py_wait_chain:
        if s == "":
            return idx + 1
        if PY_CHAIN_RE.match(s):
            state.cur_py.append(s)
            return idx + 1
        _flush_py(state)
    if state.in_py_tb:
        return _consume_in_py_tb(state, normalized, idx)
    return None


def _is_non_gradle_jvm_head(s: str) -> bool:
    return bool(JVM_EXC_HEAD_RE.match(s)) and not s.startswith(("FAILURE:", "> Task"))


def _consume_anr_step(state: _BlockScanState, s: str) -> bool:
    if s.startswith("ANR in "):
        _flush_jvm(state)
        state.in_anr = True
        state.cur_jvm.append(s)
        return True
    if not state.in_anr:
        return False
    if s.startswith(("Reason:", "Load:", "CPU usage")):
        state.cur_jvm.append(s)
        return True
    if s.startswith("FATAL EXCEPTION:") or _is_non_gradle_jvm_head(s):
        _flush_jvm(state)
        return False
    tm = ANR_THREAD_RE.match(s)
    if tm:
        state.in_anr_main = tm.group(1) == "main"
        if state.in_anr_main:
            state.cur_jvm.append(s)
        return True
    if state.in_anr_main:
        if JVM_FRAME_RE.match(s) or "waiting to lock" in s or "held by thread" in s:
            state.cur_jvm.append(s)
        elif s == "":
            state.in_anr_main = False
    return True


def _has_recent_jvm_frame(cur_jvm: list[str]) -> bool:
    return any(JVM_FRAME_RE.match(x.strip()) for x in cur_jvm[-5:]) or any(
        x.startswith("... ") for x in cur_jvm[-2:]
    )


def _is_jvm_crash_continuation(s: str, cur_jvm: list[str]) -> bool:
    if JVM_FRAME_RE.match(s) or JVM_MORE_RE.match(s):
        return True
    if s.startswith(("expected:<", "but was:<", "Actually,", "at line ")):
        return True
    if not cur_jvm or not cur_jvm[-1] or not s or len(s) >= 220 or len(cur_jvm) >= 40:
        return False
    last = cur_jvm[-1]
    if JVM_FRAME_RE.match(last.strip()) or last.startswith(("FATAL EXCEPTION:", "Process:", "... ")):
        return False
    return not s.startswith(("---", "===", "SELECT ", "I/", "D/"))


def _consume_jvm_step(state: _BlockScanState, s: str) -> None:
    if s.startswith("FATAL EXCEPTION:"):
        _flush_jvm(state)
        state.in_crash = True
        state.cur_jvm.append(s)
        return
    if _is_non_gradle_jvm_head(s):
        if not state.in_crash:
            state.in_crash = True
        elif not s.startswith(("Caused by:", "Suppressed:", "Process:")) and _has_recent_jvm_frame(
            state.cur_jvm
        ):
            _flush_jvm(state)
            state.in_crash = True
        state.cur_jvm.append(s)
        return
    if not state.in_crash:
        return
    if _is_jvm_crash_continuation(s, state.cur_jvm):
        state.cur_jvm.append(s)
    else:
        _flush_jvm(state)


def extract_log_blocks(normalized: list[NormalizedLine]) -> LogBlocks:
    state = _BlockScanState()
    idx = 0
    while idx < len(normalized):
        next_idx = _consume_py_step(state, normalized, idx)
        if next_idx is not None:
            idx = next_idx
            continue
        s = normalized[idx][2].strip()
        if not _consume_anr_step(state, s):
            _consume_jvm_step(state, s)
        idx += 1
    _flush_jvm(state)
    _flush_py(state)
    return state.blocks


def _match_jvm_compiler_err(
    s: str, index: ProjectIndex
) -> tuple[str | None, int, str, str] | None:
    for rx in (KOTLINC_URI_RE, KOTLINC_REL_RE, JAVAC_ERR_RE, LINT_ERR_RE):
        m = rx.match(s)
        if m:
            raw_path = m.group(1)
            lno = int(m.group(2))
            desc = m.group(4) if m.lastindex == 4 else m.group(3)
            rel = _to_repo_rel(raw_path, index.repo_root, index.all_repo_files_desc)
            return rel, lno, desc, raw_path
    return None


def _is_compiler_cont_line(ns: str) -> bool:
    if not ns or ns.startswith(("e: ", "> Task ", "FAILURE:", "w: ", "at ")):
        return False
    return any(hint in ns for hint in COMPILER_CONT_HINTS)


def _collect_compiler_cont(normalized: list[NormalizedLine], start: int) -> tuple[list[str], int]:
    extra: list[str] = []
    j = start
    while j < len(normalized) and j < start + 4:
        ns = normalized[j][2].strip()
        if not _is_compiler_cont_line(ns):
            break
        extra.append("   " + ns)
        j += 1
    return extra, j


def _collect_pytest_e_lines(normalized: list[NormalizedLine], start: int) -> tuple[list[str], int]:
    extra: list[str] = []
    j = start
    while j < len(normalized) and j < start + 4:
        ns = normalized[j][2].rstrip()
        if not ns.startswith("E   "):
            break
        extra.append("  " + ns)
        j += 1
    return extra, j


def _try_gradle_header(s: str, result: DiagnosticsResult) -> bool:
    if not s.startswith(("FAILURE: Build failed", "> Task ")):
        return False
    if "FAILED" not in s and "Build failed" not in s:
        return False
    if s not in result.gradle_headers:
        result.gradle_headers.append(s)
    return True


def _try_pytest_failed(s: str, index: ProjectIndex, result: DiagnosticsResult) -> bool:
    pm = PYTEST_FAILED_RE.match(s)
    if not pm:
        return False
    rel = _to_repo_rel(pm.group(1), index.repo_root, index.all_repo_files_desc)
    if not rel and not pm.group(1).endswith(".py"):
        return False
    result.compiler_items.append((rel, None, s))
    return True


def _consume_diagnostic_at(
    normalized: list[NormalizedLine], idx: int, index: ProjectIndex, result: DiagnosticsResult
) -> int:
    s = normalized[idx][2].strip()
    if _try_gradle_header(s, result) or _try_pytest_failed(s, index, result):
        return idx + 1

    matched_err = _match_jvm_compiler_err(s, index)
    if matched_err is not None:
        rel, lno, desc, raw_path = matched_err
        disp = f"{rel}:{lno}" if rel else f"{raw_path}:{lno}"
        extra, next_idx = _collect_compiler_cont(normalized, idx + 1)
        result.compiler_items.append((rel, lno, "\n".join([f"e: {disp} {desc}", *extra])))
        return next_idx

    dm = PY_DIAG_RE.match(s)
    if dm:
        rel = _to_repo_rel(dm.group(1), index.repo_root, index.all_repo_files_desc)
        if rel:
            lno = int(dm.group(2))
            extra, next_idx = _collect_pytest_e_lines(normalized, idx + 1)
            entry = "\n".join([f"{rel}:{lno}: {dm.group(4)}", *extra])
            result.compiler_items.append((rel, lno, entry))
            return next_idx
    return idx + 1


def extract_diagnostics(normalized: list[NormalizedLine], index: ProjectIndex) -> DiagnosticsResult:
    result = DiagnosticsResult()
    i = 0
    while i < len(normalized):
        i = _consume_diagnostic_at(normalized, i, index, result)
    return result


def _flush_skipped(lines: list[str], count: int) -> int:
    if count > 0:
        lines.append(f"  ... [скрыто {count} системных фреймов]")
    return 0


def _format_jvm_frame_line(fqn: str, rel: str, eff_lno: int | None, is_inlined: bool) -> str:
    if is_inlined:
        return f"  at {fqn} [inlined in {rel}]"
    if eff_lno is not None:
        return f"  at {fqn} ({rel}:{eff_lno})"
    return f"  at {fqn} ({rel})"


@dataclass(slots=True)
class _JvmFormatState:
    sec_lines: list[str] = field(default_factory=list)
    cause_groups: list[list[tuple[str, int | None]]] = field(default_factory=list)
    cur_cause: list[tuple[str, int | None]] = field(default_factory=list)
    skipped: int = 0
    proj_frames: int = 0
    sys_frames: int = 0
    obf_frames: int = 0


def _append_jvm_frame(state: _JvmFormatState, fm: re.Match[str], index: ProjectIndex) -> None:
    fqn, src = fm.group(1), fm.group(2)
    lno = int(fm.group(3)) if fm.group(3) else None
    res = resolve_jvm_frame(index, fqn, src, lno)
    if res is not None:
        state.skipped = _flush_skipped(state.sec_lines, state.skipped)
        rel, eff_lno, is_inlined = res
        state.proj_frames += 1
        state.cur_cause.append((rel, eff_lno))
        state.sec_lines.append(_format_jvm_frame_line(fqn, rel, eff_lno, is_inlined))
        return
    state.skipped += 1
    state.sys_frames += 1
    if src == "SourceFile" or OBF_RE.match(fqn.rsplit(".", 1)[0]):
        state.obf_frames += 1


def _format_jvm_block(
    btype: str, blines: list[str], index: ProjectIndex
) -> tuple[str, list[list[tuple[str, int | None]]], int, int, int]:
    state = _JvmFormatState()
    for ln in blines:
        s = ln.strip()
        fm = JVM_FRAME_RE.match(s)
        if fm:
            _append_jvm_frame(state, fm, index)
            continue
        if JVM_MORE_RE.match(s):
            continue
        state.skipped = _flush_skipped(state.sec_lines, state.skipped)
        if s.startswith(("Caused by:", "Suppressed:")) and state.cur_cause:
            state.cause_groups.append(state.cur_cause)
            state.cur_cause = []
        state.sec_lines.append(s)

    _flush_skipped(state.sec_lines, state.skipped)
    if state.cur_cause:
        state.cause_groups.append(state.cur_cause)
    title = "ANR" if btype == "anr" else "Crash / Exception"
    return (
        f"[{title}]\n" + "\n".join(state.sec_lines),
        state.cause_groups,
        state.proj_frames,
        state.sys_frames,
        state.obf_frames,
    )


def _format_jvm_sections(
    jvm_blocks: list[tuple[str, list[str]]], index: ProjectIndex
) -> list[FormattedSection]:
    texts: list[str] = []
    all_cause_groups: list[list[tuple[str, int | None]]] = []
    total_proj = total_sys = total_obf = 0

    for btype, blines in jvm_blocks:
        text, cause_groups, proj, sys_f, obf = _format_jvm_block(btype, blines, index)
        texts.append(text)
        all_cause_groups.extend(cause_groups)
        total_proj += proj
        total_sys += sys_f
        total_obf += obf

    if not texts:
        return []
    ordered_hits = [hit for group in reversed(all_cause_groups) for hit in group]
    return [
        FormattedSection(
            text="\n\n".join(texts),
            hits=ordered_hits,
            project_frames=total_proj,
            system_frames=total_sys,
            obfuscated_frames=total_obf,
        )
    ]


def _take_formatted_py_extras(blines: list[str], start: int) -> tuple[list[str], int]:
    extra: list[str] = []
    j = start
    if j + 1 < len(blines) and blines[j + 1].startswith("    ") and not PY_FRAME_RE.match(blines[j + 1]):
        extra.append(blines[j + 1])
        j += 1
        if j + 1 < len(blines) and _is_py_caret_line(blines[j + 1]):
            extra.append(blines[j + 1])
            j += 1
    return extra, j


def _format_python_block(blines: list[str], index: ProjectIndex) -> FormattedSection:
    sec_lines: list[str] = []
    segments: list[list[tuple[str, int | None]]] = []
    cur_seg: list[tuple[str, int | None]] = []
    skipped = proj_frames = sys_frames = 0
    j = 0
    while j < len(blines):
        ln = blines[j]
        fm = PY_FRAME_RE.match(ln)
        if fm:
            rel = _to_repo_rel(fm.group(1), index.repo_root, index.all_repo_files_desc)
            extra, j = _take_formatted_py_extras(blines, j)
            if rel is not None:
                skipped = _flush_skipped(sec_lines, skipped)
                lno = int(fm.group(2))
                in_part = f", in {fm.group(3)}" if fm.group(3) else ""
                proj_frames += 1
                cur_seg.append((rel, lno))
                sec_lines.append(f'  File "{rel}", line {lno}{in_part}')
                sec_lines.extend(extra)
            else:
                skipped += 1
                sys_frames += 1
            j += 1
            continue
        skipped = _flush_skipped(sec_lines, skipped)
        if PY_CHAIN_RE.match(ln.strip()) and cur_seg:
            segments.append(cur_seg)
            cur_seg = []
        sec_lines.append(ln)
        j += 1

    _flush_skipped(sec_lines, skipped)
    if cur_seg:
        segments.append(cur_seg)
    ordered_hits = [hit for seg in segments for hit in reversed(seg)]
    return FormattedSection(
        text="[Python Traceback]\n" + "\n".join(sec_lines),
        hits=ordered_hits,
        project_frames=proj_frames,
        system_frames=sys_frames,
    )


def _format_diagnostics_section(diag: DiagnosticsResult) -> FormattedSection:
    glines = list(diag.gradle_headers[:5])
    hits: list[tuple[str, int | None]] = []
    for rel, lno, text in diag.compiler_items[:15]:
        glines.append(text)
        if rel:
            hits.append((rel, lno))
    return FormattedSection(text="[Build / Compiler / Lint]\n" + "\n".join(glines), hits=hits)


def rank_suspect_files(
    hits: list[tuple[str, int | None]], max_files: int
) -> tuple[list[str], int, str]:
    ordered_files: list[str] = []
    file_lines_map: dict[str, list[int]] = {}
    for rel, lno in hits:
        if rel not in ordered_files:
            ordered_files.append(rel)
        if lno is not None:
            lst = file_lines_map.setdefault(rel, [])
            if lno not in lst and len(lst) < 5:
                lst.append(lno)

    suspect_files = ordered_files[:max_files]
    hotspot_lines = [
        f"- `{rel}` (строки: {', '.join(str(x) for x in file_lines_map[rel])})"
        if file_lines_map.get(rel)
        else f"- `{rel}`"
        for rel in suspect_files
    ]
    return suspect_files, len(ordered_files), "\n".join(hotspot_lines)


def classify_trace_kind(
    has_jvm_blocks: bool,
    has_py_blocks: bool,
    has_gradle_headers: bool,
    ordered_files: list[str],
) -> TraceKind:
    has_jvm = (
        has_jvm_blocks
        or has_gradle_headers
        or any(f.endswith((".kt", ".java", ".kts")) for f in ordered_files)
    )
    has_py = has_py_blocks or any(f.endswith(".py") for f in ordered_files)
    if has_py and not has_jvm:
        return "python"
    if has_jvm and not has_py:
        return "jvm"
    if has_py and has_jvm:
        return "mixed"
    return "build"


def parse_crash_log(
    raw_text: str,
    repo_root: Path,
    *,
    all_crashes: bool = False,
    max_files: int = 8,
    extra_pkgs: list[str] | None = None,
) -> ParsedCrash:
    index = build_project_index(repo_root, extra_pkgs=extra_pkgs)
    normalized = normalize_log_lines(raw_text)
    blocks = extract_log_blocks(normalized)
    diag = extract_diagnostics(normalized, index)

    selected_jvm = blocks.jvm_blocks if all_crashes else blocks.jvm_blocks[-1:]
    selected_py = blocks.py_blocks if all_crashes else blocks.py_blocks[-1:]
    if not selected_jvm and not selected_py and not diag.compiler_items and not diag.gradle_headers:
        return ParsedCrash(False, "build", "", [], 0, "", 0, 0, False)

    sections = [
        *_format_jvm_sections(selected_jvm, index),
        *[_format_python_block(blines, index) for blines in selected_py],
    ]
    if diag.gradle_headers or diag.compiler_items:
        sections.append(_format_diagnostics_section(diag))

    all_hits = [hit for sec in sections for hit in sec.hits]
    proj_frames = sum(sec.project_frames for sec in sections)
    sys_frames = sum(sec.system_frames for sec in sections)
    obf_frames = sum(sec.obfuscated_frames for sec in sections)
    suspect_files, all_files_count, hotspots = rank_suspect_files(all_hits, max_files)
    all_ordered = list(dict.fromkeys(rel for rel, _ in all_hits))
    trace_kind = classify_trace_kind(
        bool(selected_jvm), bool(selected_py), bool(diag.gradle_headers), all_ordered
    )

    return ParsedCrash(
        found=True,
        trace_kind=trace_kind,
        trace="\n\n".join(sec.text for sec in sections),
        files=suspect_files,
        all_files_count=all_files_count,
        hotspots=hotspots,
        project_frames=proj_frames,
        system_frames_stripped=sys_frames,
        obfuscated=(proj_frames == 0 and obf_frames >= 2),
    )
