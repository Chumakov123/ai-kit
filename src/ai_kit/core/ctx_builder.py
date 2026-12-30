from __future__ import annotations

import contextlib
import re
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from ai_kit.core.android import is_ignored_repo_path
from ai_kit.core.ctx_deps import read_code_file_safe
from ai_kit.core.git_repo import (
    find_module_root,
    git_ls_files,
    run_git,
    safe_resolve_repo_path,
    walk_repo_files,
)
from ai_kit.core.packer import code_fence, lang_for_path
from ai_kit.core.signatures import (
    extract_signatures,
    format_python_skeleton,
    resolve_python_symbol_range,
)
from ai_kit.core.stack import StackKind
from ai_kit.core.task_plan import TaskStep, extract_step_paths, load_task_plan

_MAX_META_FILE_BYTES = 256_000
_EXPLICIT_SIG_MAX_LINES = 80
_UTF8_BOM = "\ufeff"
_GRADLE_SDK_PATTERNS = {
    "minSdk": re.compile(r"\bminSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
    "compileSdk": re.compile(r"\bcompileSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
    "targetSdk": re.compile(r"\btargetSdk(?:Version)?\s*(?:=\s*|\(\s*|\s+)(\d+)\b"),
}
_GRADLE_KOTLIN_PATTERNS = (
    re.compile(r'kotlin\(\s*"[^"]+"\s*\)\s*version\s*"([^"]+)"'),
    re.compile(r'id\(\s*"org\.jetbrains\.kotlin\.[^"]+"\s*\)\s*version\s*"([^"]+)"'),
    re.compile(r'org\.jetbrains\.kotlin:[^:\s"\']+:([0-9][0-9A-Za-z.+-]*)'),
)
_DEP_NAME_SPLIT_RE = re.compile(r"[\s\[<>=!~;@]")
_ANDROID_META_KEYS = ("minSdk", "compileSdk", "targetSdk", "kotlin")


def _dep_pkg_name(raw_dep: str) -> str:
    return _DEP_NAME_SPLIT_RE.split(raw_dep.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _parse_toml_safe(text: str) -> dict[str, object] | None:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _collect_py_dep_names(project: dict[str, object]) -> set[str]:
    names: set[str] = set()
    deps = project.get("dependencies")
    if isinstance(deps, list):
        names.update(_dep_pkg_name(str(d)) for d in deps)
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group in opt_deps.values():
            if isinstance(group, list):
                names.update(_dep_pkg_name(str(d)) for d in group)
    return names


def _format_py_deps_summary(project: dict[str, object]) -> str | None:
    raw_deps = project.get("dependencies")
    if not isinstance(raw_deps, list):
        return None
    deps = [str(d).strip() for d in raw_deps if str(d).strip()]
    if not deps:
        return "deps: none"
    shown = ", ".join(deps[:6])
    extra = f", +{len(deps) - 6}" if len(deps) > 6 else ""
    return f"deps: {shown}{extra}"


def _format_ruff_summary(ruff_cfg: object, all_dep_names: set[str]) -> str | None:
    if isinstance(ruff_cfg, dict):
        opts: list[str] = []
        line_len = ruff_cfg.get("line-length")
        if isinstance(line_len, int) and not isinstance(line_len, bool):
            opts.append(f"line-length={line_len}")
        target_ver = ruff_cfg.get("target-version")
        if isinstance(target_ver, str) and target_ver.strip():
            opts.append(f"target-version={target_ver.strip()}")
        return f"ruff ({', '.join(opts)})" if opts else "ruff"
    return "ruff" if "ruff" in all_dep_names else None


def _format_py_tools_summary(tool: dict[str, object], all_dep_names: set[str]) -> str | None:
    tools: list[str] = []
    if isinstance(tool.get("pytest"), dict) or "pytest" in all_dep_names:
        tools.append("pytest")
    ruff_label = _format_ruff_summary(tool.get("ruff"), all_dep_names)
    if ruff_label:
        tools.append(ruff_label)
    return f"tools: {', '.join(tools)}" if tools else None


def build_python_meta(repo_root: Path) -> str:
    loaded = read_code_file_safe(
        repo_root,
        "pyproject.toml",
        max_bytes=_MAX_META_FILE_BYTES,
        errors="strict",
    )
    if loaded is None:
        return ""
    data = _parse_toml_safe(loaded[2])
    if data is None:
        return ""

    raw_project = data.get("project")
    raw_tool = data.get("tool")
    project = raw_project if isinstance(raw_project, dict) else {}
    tool = raw_tool if isinstance(raw_tool, dict) else {}
    parts: list[str] = []

    req_py = project.get("requires-python")
    if isinstance(req_py, str) and req_py.strip():
        parts.append(f"requires-python {req_py.strip()}")

    deps_summary = _format_py_deps_summary(project)
    if deps_summary:
        parts.append(deps_summary)

    tools_summary = _format_py_tools_summary(tool, _collect_py_dep_names(project))
    if tools_summary:
        parts.append(tools_summary)

    return f"Project (python): {' | '.join(parts)}" if parts else ""


def _load_gradle_catalog_versions(resolved_root: Path) -> dict[str, str]:
    loaded = read_code_file_safe(
        resolved_root,
        "gradle/libs.versions.toml",
        max_bytes=_MAX_META_FILE_BYTES,
        errors="strict",
    )
    if loaded is None:
        return {}
    cat_data = _parse_toml_safe(loaded[2])
    raw_versions = cat_data.get("versions") if cat_data is not None else None
    if not isinstance(raw_versions, dict):
        return {}
    catalog_versions: dict[str, str] = {}
    for key, val in raw_versions.items():
        if isinstance(val, (str, int)) and not isinstance(val, bool):
            norm_k = str(key).lower().replace("-", "").replace("_", "")
            catalog_versions[norm_k] = str(val).strip()
    return catalog_versions


def _list_gradle_build_rels(resolved_root: Path, ignore_pattern: str) -> list[str]:
    gradle_rels = ["app/build.gradle.kts", "build.gradle.kts"]
    if not resolved_root.is_dir():
        return gradle_rels
    try:
        children = sorted(resolved_root.iterdir())
    except OSError:
        return gradle_rels
    for child in children:
        if len(gradle_rels) >= 7:
            break
        if (
            not child.is_dir()
            or child.is_symlink()
            or child.name in ("app", "build", ".gradle")
        ):
            continue
        cand_rel = f"{child.name}/build.gradle.kts"
        if not is_ignored_repo_path(cand_rel, ignore_pattern):
            gradle_rels.append(cand_rel)
    return gradle_rels


def _extract_gradle_values(content: str, values: dict[str, str]) -> None:
    for key, pattern in _GRADLE_SDK_PATTERNS.items():
        if key not in values and (match := pattern.search(content)):
            values[key] = match.group(1)
    if "kotlin" in values:
        return
    for pattern in _GRADLE_KOTLIN_PATTERNS:
        if match := pattern.search(content):
            values["kotlin"] = match.group(1)
            return


def build_android_meta(repo_root: Path, ignore_pattern: str = "") -> str:
    resolved_root = repo_root.resolve()
    values: dict[str, str] = {}
    catalog_versions = _load_gradle_catalog_versions(resolved_root)

    for rel in _list_gradle_build_rels(resolved_root, ignore_pattern):
        loaded = read_code_file_safe(
            resolved_root,
            rel,
            max_bytes=_MAX_META_FILE_BYTES,
        )
        if loaded is not None:
            _extract_gradle_values(loaded[2], values)

    for key in _ANDROID_META_KEYS:
        norm_k = key.lower()
        if key not in values and catalog_versions.get(norm_k):
            values[key] = catalog_versions[norm_k]

    ordered = [f"{k}={values[k]}" for k in _ANDROID_META_KEYS if k in values]
    return f"Project (android): {' | '.join(ordered)}" if ordered else ""


def build_project_meta(repo_root: Path, stack: StackKind, ignore_pattern: str = "") -> str:
    if stack == "python":
        return build_python_meta(repo_root)
    if stack == "android":
        return build_android_meta(repo_root, ignore_pattern=ignore_pattern)
    return ""


def _collect_dir_files_for_sha(
    repo_root: Path,
    resolved_root: Path,
    cand_dir: Path,
    ignore_pattern: str,
    max_needed: int,
) -> list[str]:
    try:
        cand_resolved = cand_dir.resolve()
        rel_dir = cand_resolved.relative_to(resolved_root).as_posix()
    except ValueError:
        return []
    tracked = (
        git_ls_files(repo_root, ["--", rel_dir]) if rel_dir != "." else git_ls_files(repo_root)
    )
    source = tracked or [
        sub_rel if rel_dir == "." else f"{rel_dir}/{sub_rel}"
        for sub_rel in walk_repo_files(cand_resolved)
    ]
    found: list[str] = []
    for rel in source:
        if is_ignored_repo_path(rel, ignore_pattern):
            continue
        found.append(rel)
        if len(found) >= max_needed:
            break
    return found


def collect_files_for_sha(
    repo_root: Path,
    paths: list[str],
    limit: int = 30,
    ignore_pattern: str = "",
) -> list[str]:
    resolved_root = repo_root.resolve()
    collected: list[str] = []
    for raw in paths:
        path_obj = Path(raw)
        cand = path_obj if path_obj.is_absolute() else (Path.cwd() / path_obj)
        if cand.is_file():
            with contextlib.suppress(ValueError):
                collected.append(cand.resolve().relative_to(resolved_root).as_posix())
        elif cand.is_dir():
            remaining = limit + 1 - len(collected)
            collected.extend(
                _collect_dir_files_for_sha(
                    repo_root,
                    resolved_root,
                    cand,
                    ignore_pattern,
                    remaining,
                )
            )
        if len(collected) > limit:
            return collected
    return list(dict.fromkeys(collected))


def add_candidate(
    resolved_root: Path,
    raw_rel: str,
    candidates: list[str],
    ignore_pattern: str,
) -> bool:
    resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return False
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if (
        not target.is_file()
        or is_ignored_repo_path(rel, ignore_pattern)
        or rel in candidates
    ):
        return False
    candidates.append(rel)
    return True


def _glob_python_paired_tests(
    resolved_root: Path, norm: str, p_rel: PurePosixPath
) -> list[Path]:
    if (
        p_rel.name == "__init__.py"
        or p_rel.name.startswith("test_")
        or norm.startswith("tests/")
        or "/tests/" in norm
    ):
        return []
    tests_dir = resolved_root / "tests"
    if not tests_dir.is_dir() or tests_dir.is_symlink():
        return []
    dir_parts = list(p_rel.parts[:-1])
    if dir_parts and dir_parts[0] == "src":
        dir_parts = dir_parts[1:]
    test_name = f"test_{p_rel.stem}.py"
    return [tests_dir.joinpath(*dir_parts[i:], test_name) for i in range(len(dir_parts) + 1)]


def _glob_kotlin_paired_tests(
    resolved_root: Path, norm: str, p_rel: Path | PurePosixPath
) -> list[Path]:
    if (
        norm.startswith(("src/test/", "src/androidTest/"))
        or "/src/test/" in norm
        or "/src/androidTest/" in norm
        or p_rel.stem.endswith(("Test", "Tests"))
    ):
        return []
    stem = p_rel.stem
    mod_root = find_module_root(resolved_root, norm)
    paired = list(mod_root.glob(f"src/test/**/{stem}Test*.kt"))
    if not paired:
        paired = list(resolved_root.glob(f"**/src/test/**/{stem}Test*.kt"))
    paired.sort(
        key=lambda p: (
            0 if p.name == f"{stem}Test.kt" else (1 if p.name == f"{stem}Tests.kt" else 2),
            p.as_posix(),
        )
    )
    return paired


def _resolve_valid_paired_test(
    resolved_root: Path, cand: Path, ignore_pattern: str
) -> str | None:
    try:
        raw_rel = cand.relative_to(resolved_root).as_posix()
    except ValueError:
        return None
    resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        return None
    target, posix_rel = resolved
    cand_rel = posix_rel.as_posix()
    if not target.is_file() or is_ignored_repo_path(cand_rel, ignore_pattern):
        return None
    return cand_rel


def find_paired_tests(
    repo_root: Path,
    rel_path: str,
    ignore_pattern: str = "",
) -> list[str]:
    resolved_root = repo_root.resolve()
    norm = rel_path.replace("\\", "/")
    p_rel = PurePosixPath(norm)
    if (
        not norm
        or p_rel.is_absolute()
        or bool(PureWindowsPath(rel_path).drive)
        or ".." in p_rel.parts
    ):
        return []
    norm_posix = p_rel.as_posix()
    is_python = norm.endswith(".py")
    if is_python:
        paired = _glob_python_paired_tests(resolved_root, norm_posix, p_rel)
    elif norm.endswith(".kt"):
        paired = _glob_kotlin_paired_tests(resolved_root, norm_posix, p_rel)
    else:
        return []

    result: list[str] = []
    for cand in paired:
        cand_rel = _resolve_valid_paired_test(resolved_root, cand, ignore_pattern)
        if cand_rel is None or cand_rel in result:
            continue
        result.append(cand_rel)
        if is_python:
            break
    return result


def collect_paired_tests(
    repo_root: Path,
    rel_paths: list[str] | tuple[str, ...],
    ignore_pattern: str = "",
) -> list[str]:
    result: list[str] = []
    seen = {PurePosixPath(rel.replace("\\", "/")).as_posix() for rel in rel_paths}
    for rel in rel_paths:
        for test_rel in find_paired_tests(repo_root, rel, ignore_pattern):
            if test_rel not in seen:
                seen.add(test_rel)
                result.append(test_rel)
    return result


@dataclass(slots=True, frozen=True)
class ReadSlice:
    path: str
    symbol: str
    start_line: int
    end_line: int
    content: str
    is_fallback: bool = False
    note: str = ""


@dataclass(slots=True, frozen=True)
class ExplicitStepContext:
    edit_files: tuple[str, ...]
    create_files: tuple[str, ...]
    read_full_files: tuple[str, ...]
    read_slices: tuple[ReadSlice, ...]
    sig_files: tuple[str, ...]
    paired_tests: tuple[str, ...]
    warnings: tuple[str, ...]


def _normalize_source_text(text: str) -> str:
    if text.startswith(_UTF8_BOM):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _resolve_existing_step_path(
    resolved_root: Path,
    raw_rel: str,
    ignore_pattern: str,
    warnings: list[str],
    *,
    field: str,
) -> tuple[Path, str] | None:
    resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        warnings.append(
            f"{field}: skipped '{raw_rel}' (outside repo root, invalid path, or symlink)."
        )
        return None
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        warnings.append(f"{field}: skipped '{rel}' (ignored by pattern).")
        return None
    if not target.is_file():
        warnings.append(f"{field}: skipped '{rel}' (file not found).")
        return None
    return target, rel


def _resolve_create_step_path(
    resolved_root: Path,
    raw_rel: str,
    ignore_pattern: str,
    warnings: list[str],
) -> str | None:
    resolved = safe_resolve_repo_path(resolved_root, raw_rel, reject_symlinks=True)
    if resolved is None:
        warnings.append(
            f"Create: skipped '{raw_rel}' (outside repo root, invalid path, or symlink)."
        )
        return None
    target, posix_rel = resolved
    rel = posix_rel.as_posix()
    if is_ignored_repo_path(rel, ignore_pattern):
        warnings.append(f"Create: skipped '{rel}' (ignored by pattern).")
        return None
    if target.exists():
        warnings.append(f"Create: '{rel}' already exists (skipping from WRITE).")
        return None
    return rel


def _collect_unique_existing_paths(
    resolved_root: Path,
    raw_paths: Sequence[str],
    ignore_pattern: str,
    warnings: list[str],
    *,
    field: str,
    exclude: set[str],
) -> list[str]:
    result: list[str] = []
    seen = set(exclude)
    for raw_rel in raw_paths:
        res = _resolve_existing_step_path(
            resolved_root,
            raw_rel,
            ignore_pattern,
            warnings,
            field=field,
        )
        if res is None:
            continue
        _, rel = res
        if rel not in seen:
            seen.add(rel)
            result.append(rel)
    return result


def _make_fallback_slice(rel: str, symbol: str, skeleton: str, note: str) -> ReadSlice:
    line_count = len(skeleton.splitlines()) if skeleton else 0
    return ReadSlice(
        path=rel,
        symbol=symbol,
        start_line=1 if line_count else 0,
        end_line=line_count,
        content=skeleton,
        is_fallback=True,
        note=note,
    )


def _build_read_slice(
    resolved_root: Path,
    target: Path,
    rel: str,
    symbol: str,
    ignore_pattern: str,
    warnings: list[str],
) -> ReadSlice | None:
    if target.suffix.lower() != ".py":
        skeleton = extract_signatures(target, max_lines=_EXPLICIT_SIG_MAX_LINES)
        note = (
            "Symbol slicing is only supported for Python (.py) files; "
            "falling back to signatures."
        )
        warnings.append(f"Read: '{rel}::{symbol}' -> fallback to signatures ({note})")
        return _make_fallback_slice(rel, symbol, skeleton, note)

    loaded = read_code_file_safe(resolved_root, rel, ignore_pattern, errors="replace")
    if loaded is None:
        warnings.append(f"Read: skipped '{rel}::{symbol}' (unreadable or exceeds size limit).")
        return None
    content = _normalize_source_text(loaded[2])
    span, err = resolve_python_symbol_range(content, symbol)
    if span is None:
        note = err or f"Symbol '{symbol}' could not be resolved."
        skeleton = format_python_skeleton(content, max_lines=_EXPLICIT_SIG_MAX_LINES)
        warnings.append(f"Read: '{rel}::{symbol}' -> fallback to AST skeleton ({note})")
        return _make_fallback_slice(rel, symbol, skeleton, note)

    start_line, end_line = span
    lines = content.splitlines()
    slice_content = "\n".join(lines[max(0, start_line - 1) : min(len(lines), end_line)])
    return ReadSlice(
        path=rel,
        symbol=symbol,
        start_line=start_line,
        end_line=end_line,
        content=slice_content,
    )


def _collect_read_slices(
    resolved_root: Path,
    step: TaskStep,
    ignore_pattern: str,
    warnings: list[str],
    full_covered: set[str],
) -> list[ReadSlice]:
    slices: list[ReadSlice] = []
    seen_pairs: set[tuple[str, str]] = set()
    for spec in step.read_specs:
        if not spec.symbol:
            continue
        res = _resolve_existing_step_path(
            resolved_root,
            spec.path,
            ignore_pattern,
            warnings,
            field="Read",
        )
        if res is None:
            continue
        target, rel = res
        if rel in full_covered or (rel, spec.symbol) in seen_pairs:
            continue
        seen_pairs.add((rel, spec.symbol))
        built = _build_read_slice(
            resolved_root,
            target,
            rel,
            spec.symbol,
            ignore_pattern,
            warnings,
        )
        if built is not None:
            slices.append(built)
    return slices


def resolve_explicit_step_context(
    repo_root: Path,
    step: TaskStep,
    ignore_pattern: str = "",
) -> ExplicitStepContext:
    resolved_root = repo_root.resolve()
    warnings: list[str] = []

    edit_files = _collect_unique_existing_paths(
        resolved_root,
        step.edit_paths,
        ignore_pattern,
        warnings,
        field="Edit",
        exclude=set(),
    )
    create_files: list[str] = []
    for raw_rel in step.create_paths:
        rel = _resolve_create_step_path(resolved_root, raw_rel, ignore_pattern, warnings)
        if rel is not None and rel not in create_files:
            create_files.append(rel)

    full_read_raw = [spec.path for spec in step.read_specs if not spec.symbol]
    read_full_files = _collect_unique_existing_paths(
        resolved_root,
        full_read_raw,
        ignore_pattern,
        warnings,
        field="Read",
        exclude=set(edit_files),
    )
    full_covered = set(edit_files) | set(read_full_files)
    read_slices = _collect_read_slices(
        resolved_root,
        step,
        ignore_pattern,
        warnings,
        full_covered,
    )
    slice_covered = full_covered | {sl.path for sl in read_slices}
    sig_files = _collect_unique_existing_paths(
        resolved_root,
        step.sig_paths,
        ignore_pattern,
        warnings,
        field="Sig",
        exclude=slice_covered,
    )
    paired_tests = collect_paired_tests(
        resolved_root,
        [*edit_files, *create_files],
        ignore_pattern,
    )
    return ExplicitStepContext(
        edit_files=tuple(edit_files),
        create_files=tuple(create_files),
        read_full_files=tuple(read_full_files),
        read_slices=tuple(read_slices),
        sig_files=tuple(sig_files),
        paired_tests=tuple(paired_tests),
        warnings=tuple(warnings),
    )


def _format_single_read_slice(sl: ReadSlice) -> str:
    label = f"`{sl.path}::{sl.symbol}`"
    if sl.is_fallback:
        reason = f" — {sl.note}" if sl.note else ""
        if not sl.content:
            return f"#### {label} (fallback: skeleton unavailable{reason})"
        header = f"#### {label} (fallback: skeleton{reason})"
    else:
        header = f"#### {label} [L{sl.start_line}-L{sl.end_line}]"
    return f"{header}\n{code_fence(sl.content, lang_for_path(Path(sl.path)))}"


def format_read_slices_block(slices: Sequence[ReadSlice]) -> str:
    if not slices:
        return ""
    sections = ["### Read-only slices", *(_format_single_read_slice(sl) for sl in slices)]
    return "\n\n".join(sections)


def _append_task_candidates(
    resolved_root: Path,
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
) -> bool:
    plan = load_task_plan(resolved_root)
    if plan is None or plan.is_completed:
        return False
    active_step = plan.active_step if plan.has_checklist else None
    if active_step is not None and active_step.has_explicit_context:
        read_paths = [spec.path for spec in active_step.read_specs]
        return _append_raw_candidates(
            resolved_root,
            [*active_step.edit_paths, *read_paths, *active_step.sig_paths],
            candidates,
            ignore_pattern,
            limit,
        )
    task_source_text = active_step.raw_text if active_step is not None else plan.raw_text
    step_paths = extract_step_paths(
        task_source_text,
        resolved_root,
        ignore_pattern=ignore_pattern,
    )
    added = False
    for rel in step_paths.existing:
        if len(candidates) >= limit:
            break
        if rel not in candidates:
            candidates.append(rel)
            added = True
    return added


def _append_raw_candidates(
    resolved_root: Path,
    raw_lines: list[str],
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
) -> bool:
    added = False
    for raw_f in raw_lines:
        if len(candidates) >= limit:
            break
        if add_candidate(resolved_root, raw_f, candidates, ignore_pattern):
            added = True
    return added


def _append_git_dirty_candidates(
    resolved_root: Path,
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
    *,
    git_runner: Callable[..., str] | None = None,
) -> bool:
    runner = run_git if git_runner is None else git_runner
    dirty_raw = runner(resolved_root, ["diff", "--relative", "--name-only"])
    cached_raw = runner(resolved_root, ["diff", "--cached", "--relative", "--name-only"])
    return _append_raw_candidates(
        resolved_root,
        [*dirty_raw.splitlines(), *cached_raw.splitlines()],
        candidates,
        ignore_pattern,
        limit,
    )


def _append_git_untracked_candidates(
    resolved_root: Path,
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
    *,
    git_runner: Callable[..., str] | None = None,
) -> bool:
    runner = run_git if git_runner is None else git_runner
    untracked_raw = runner(
        resolved_root,
        ["ls-files", "--others", "--exclude-standard"],
        timeout=10,
    )
    return _append_raw_candidates(
        resolved_root,
        untracked_raw.splitlines(),
        candidates,
        ignore_pattern,
        limit,
    )


def _append_git_log_candidates(
    resolved_root: Path,
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
    *,
    git_runner: Callable[..., str] | None = None,
) -> bool:
    runner = run_git if git_runner is None else git_runner
    recent_raw = runner(
        resolved_root,
        ["log", "-n", "10", "--relative", "--name-only", "--pretty=format:"],
    )
    return _append_raw_candidates(
        resolved_root,
        recent_raw.splitlines(),
        candidates,
        ignore_pattern,
        limit,
    )


def _append_paired_test_candidates(
    resolved_root: Path,
    candidates: list[str],
    ignore_pattern: str,
    limit: int,
) -> None:
    if not candidates or len(candidates) >= limit:
        return
    for test_rel in collect_paired_tests(resolved_root, candidates, ignore_pattern):
        if test_rel not in candidates:
            candidates.append(test_rel)
            if len(candidates) >= limit:
                return


def infer_lazy_paths(
    repo_root: Path,
    ignore_pattern: str,
    limit: int = 12,
    *,
    use_git: bool = True,
    use_task: bool = True,
    git_runner: Callable[..., str] | None = None,
) -> tuple[list[str], str]:
    resolved_root = repo_root.resolve()
    candidates: list[str] = []
    sources: list[str] = []

    if use_task and _append_task_candidates(resolved_root, candidates, ignore_pattern, limit):
        sources.append("current-task.md")
    if (
        use_git
        and len(candidates) < limit
        and _append_git_dirty_candidates(
            resolved_root,
            candidates,
            ignore_pattern,
            limit,
            git_runner=git_runner,
        )
    ):
        sources.append("git diff")
    if (
        use_git
        and len(candidates) < limit
        and _append_git_untracked_candidates(
            resolved_root,
            candidates,
            ignore_pattern,
            limit,
            git_runner=git_runner,
        )
    ):
        sources.append("untracked")
    if (
        use_git
        and not candidates
        and _append_git_log_candidates(
            resolved_root,
            candidates,
            ignore_pattern,
            limit,
            git_runner=git_runner,
        )
    ):
        sources.append("git log")

    _append_paired_test_candidates(resolved_root, candidates, ignore_pattern, limit)
    return candidates[:limit], "+".join(sources)


def collect_last_commit_paths(repo_root: Path, ignore_pattern: str) -> list[str]:
    resolved_root = repo_root.resolve()
    raw = run_git(
        resolved_root,
        [
            "log",
            "-n",
            "1",
            "-m",
            "--first-parent",
            "--relative",
            "--name-only",
            "--pretty=format:",
            "HEAD",
        ],
        timeout=10,
    )
    if not raw:
        return []
    files: list[str] = []
    for line in raw.splitlines():
        add_candidate(resolved_root, line, files, ignore_pattern)
    for rel in list(files):
        for test_rel in find_paired_tests(resolved_root, rel, ignore_pattern):
            if test_rel not in files:
                files.append(test_rel)
    return files
