"""
Phase 3: Read-Only TuSimple Dataset Validation Script
-----------------------------------------------------
Safely inspects the extracted TuSimple dataset without creating, modifying,
downloading, extracting, or deleting any files or folders.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_NON_REGULAR_SAMPLES = 10
MAX_ACCESS_ERROR_SAMPLES = 10
MAX_MISSING_IMAGE_SAMPLES = 10
MAX_UNSAFE_PATH_SAMPLES = 10

# Expected TuSimple locations (relative to dataset root) to pre-initialize with 0
EXPECTED_LOCATIONS = (
    ".",
    "train_set",
    "train_set/clips",
    "train_set/clips/0313-1",
    "train_set/clips/0313-2",
    "train_set/clips/0531",
    "train_set/clips/0601",
    "test_set",
    "test_set/clips",
    "test_set/clips/0530",
    "test_set/clips/0531",
    "test_set/clips/0601",
)


def normalize_rel_path(path_str: str) -> str:
    """Normalize a path string to forward slashes with no leading './' or '/'."""
    cleaned = path_str.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def is_safe_relative_raw_path(raw_file: str) -> tuple[bool, str]:
    """
    Validate that a raw_file path from JSON is a safe relative path
    (no null bytes, drive letters, absolute/UNC roots, or '..' traversal).
    """
    if "\x00" in raw_file:
        return False, "contains_null_byte"

    raw_stripped = raw_file.strip()
    if not raw_stripped:
        return False, "empty"

    if raw_stripped.startswith(("/", "\\")):
        return False, "absolute_or_unc_path"
    if len(raw_stripped) >= 2 and raw_stripped[1] == ":" and raw_stripped[0].isalpha():
        return False, "drive_qualified_path"

    posix_norm = normalize_rel_path(raw_stripped)
    if not posix_norm:
        return False, "empty_after_normalization"

    parts = PurePosixPath(posix_norm).parts
    if ".." in parts:
        return False, "parent_traversal"

    return True, posix_norm


def is_reparse_point(st: os.stat_result) -> bool:
    """
    Detect Windows junctions, symlinks, and other reparse points safely
    without raising on non-Windows platforms.
    """
    attrs = getattr(st, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0) or 0
    reparse_tag = getattr(st, "st_reparse_tag", 0) or 0
    return bool((reparse_flag and (attrs & reparse_flag)) or reparse_tag != 0)


def is_safe_dir_chain(path: Path) -> tuple[bool, str]:
    """
    Verify that `path` and EVERY directory component from the drive/root anchor
    down to `path` is a real regular directory (blocking symlinks and Windows
    junctions/reparse points on both the anchor and all descendant components).
    """
    if ".." in path.parts:
        return False, "parent_traversal_in_path"

    abs_path = Path(os.path.abspath(path))
    parts = abs_path.parts
    if not parts:
        return False, "empty_path"

    current = Path(parts[0])
    try:
        st_anchor = os.lstat(current)
    except FileNotFoundError:
        return False, "missing"
    except OSError:
        return False, "stat_error"

    if stat.S_ISLNK(st_anchor.st_mode) or is_reparse_point(st_anchor):
        return False, "symlink_or_reparse_point"
    if not stat.S_ISDIR(st_anchor.st_mode):
        return False, "unsafe_anchor"

    for part in parts[1:]:
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return False, "missing"
        except OSError:
            return False, "stat_error"

        if stat.S_ISLNK(st.st_mode) or is_reparse_point(st):
            return False, "symlink_or_reparse_point"
        if not stat.S_ISDIR(st.st_mode):
            return False, "not_a_directory"

    return True, "ok"


def get_rel_ancestors(rel_loc: str) -> list[str]:
    """Return proper dataset-relative ancestor paths for a relative location."""
    if rel_loc == ".":
        return []
    parts = rel_loc.split("/")
    ancestors = ["."]
    for idx in range(1, len(parts)):
        ancestors.append("/".join(parts[:idx]))
    return ancestors


def find_dataset_root(project_root: Path, explicit_dataset_root: Path | None) -> Path | None:
    """Locate the TuSimple dataset root in read-only mode without following parent links."""
    if explicit_dataset_root is not None:
        return explicit_dataset_root

    candidates = [
        project_root / "Dataset" / "TuSimple" / "Downloads" / "archive" / "TUSimple",
        project_root / "data" / "raw" / "tusimple",
        project_root / "data" / "raw" / "TUSimple",
        project_root / "data" / "tusimple",
        project_root / "data" / "TUSimple",
        project_root / "datasets" / "tusimple",
        project_root / "datasets" / "TUSimple",
        project_root / "dataset" / "tusimple",
        project_root / "tusimple",
        project_root / "TUSimple",
        project_root,
    ]
    for candidate in candidates:
        ok_candidate, _ = is_safe_dir_chain(candidate)
        if not ok_candidate:
            continue
        ok_train, _ = is_safe_dir_chain(candidate / "train_set")
        ok_test, _ = is_safe_dir_chain(candidate / "test_set")
        if ok_train or ok_test:
            return candidate
    return None


def scan_filesystem(dataset_root: Path) -> dict[str, Any]:
    """
    Walk the dataset directory tree in read-only mode without following symlinks.
    Enforces a root safety gate before scanning, tracks direct vs. recursive
    count completeness separately, and distinguishes excluded links from errors.
    """
    expected_direct_images: dict[str, int] = {loc: 0 for loc in EXPECTED_LOCATIONS}
    expected_recursive_images: dict[str, int] = {loc: 0 for loc in EXPECTED_LOCATIONS}
    dir_direct_images: dict[str, int] = {loc: 0 for loc in EXPECTED_LOCATIONS}
    dir_recursive_images: dict[str, int] = {loc: 0 for loc in EXPECTED_LOCATIONS}

    # Existence + safe regular-dir chain only (does NOT imply readable or scanned)
    expected_chain_status: dict[str, str] = {
        loc: is_safe_dir_chain(dataset_root if loc == "." else dataset_root / loc)[1]
        for loc in EXPECTED_LOCATIONS
    }
    expected_exists: dict[str, bool] = {
        loc: (status == "ok") for loc, status in expected_chain_status.items()
    }

    root_status: dict[str, str] = {}
    discovered_dirs: list[str] = []
    empty_root_dirs: list[str] = []
    empty_nested_dirs: list[str] = []
    zero_direct_image_dirs: list[str] = []
    zero_recursive_image_dirs: list[str] = []
    unreadable_dirs: list[str] = []
    incomplete_direct_dirs: list[str] = []
    incomplete_recursive_dirs: list[str] = []
    direct_excluded_non_regular_dirs: list[str] = []
    excluded_non_regular_dirs: list[str] = []

    non_regular_counts: Counter[str] = Counter()
    non_regular_samples: list[dict[str, str]] = []

    access_error_counts: Counter[str] = Counter()
    access_error_samples: list[dict[str, str]] = []

    json_files: list[dict[str, Any]] = []
    disk_images: set[str] = set()
    disk_images_by_split: dict[str, set[str]] = defaultdict(set)
    other_regular_files = 0

    def format_rel(entry_path: Path) -> str:
        rel = normalize_rel_path(os.path.relpath(entry_path, dataset_root))
        return "." if rel == "." else rel

    def record_non_regular(kind: str, entry_path: Path, detail: str = "") -> None:
        non_regular_counts[kind] += 1
        if len(non_regular_samples) < MAX_NON_REGULAR_SAMPLES:
            non_regular_samples.append(
                {"kind": kind, "path": format_rel(entry_path), "detail": detail}
            )

    def record_access_error(kind: str, entry_path: Path, detail: str = "") -> None:
        access_error_counts[kind] += 1
        if len(access_error_samples) < MAX_ACCESS_ERROR_SAMPLES:
            access_error_samples.append(
                {"kind": kind, "path": format_rel(entry_path), "detail": detail}
            )

    def infer_split(rel_dir: str) -> str:
        if rel_dir == "train_set" or rel_dir.startswith("train_set/"):
            return "train_set"
        if rel_dir == "test_set" or rel_dir.startswith("test_set/"):
            return "test_set"
        return "root"

    def scan_dir(
        current_dir: Path, is_dataset_root: bool = False
    ) -> tuple[int, bool, bool]:
        rel_dir = (
            "."
            if is_dataset_root
            else normalize_rel_path(os.path.relpath(current_dir, dataset_root))
        )
        dir_direct_images.setdefault(rel_dir, 0)
        dir_recursive_images.setdefault(rel_dir, 0)

        direct_images = 0
        recursive_images = 0
        child_count = 0
        had_direct_stat_error = False
        recursive_complete = True
        had_direct_excluded_non_regular = False
        has_excluded_non_regular = False

        try:
            with os.scandir(current_dir) as entries:
                sorted_entries = sorted(entries, key=lambda e: e.name.lower())
        except OSError as exc:
            record_access_error("dir_open_error", current_dir, str(exc))
            unreadable_dirs.append(rel_dir)
            if is_dataset_root or rel_dir in ("train_set", "test_set"):
                root_status[rel_dir] = "scan_error"
            return 0, False, False

        discovered_dirs.append(rel_dir)

        for entry in sorted_entries:
            child_count += 1
            entry_path = Path(entry.path)

            try:
                if entry.is_symlink():
                    record_non_regular("symlink", entry_path)
                    had_direct_excluded_non_regular = True
                    has_excluded_non_regular = True
                    continue
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                record_access_error("stat_error", entry_path, str(exc))
                had_direct_stat_error = True
                recursive_complete = False
                continue

            if stat.S_ISLNK(st.st_mode) or is_reparse_point(st):
                if stat.S_ISLNK(st.st_mode):
                    kind = "symlink"
                elif stat.S_ISDIR(st.st_mode):
                    kind = "reparse_point_or_junction"
                else:
                    kind = "file_reparse_point"
                record_non_regular(kind, entry_path)
                had_direct_excluded_non_regular = True
                has_excluded_non_regular = True
                continue

            if stat.S_ISDIR(st.st_mode):
                sub_images, sub_complete, sub_excluded = scan_dir(
                    entry_path, is_dataset_root=False
                )
                recursive_images += sub_images
                if not sub_complete:
                    recursive_complete = False
                if sub_excluded:
                    has_excluded_non_regular = True
            elif stat.S_ISREG(st.st_mode):
                suffix = entry_path.suffix.lower()
                rel_file = normalize_rel_path(os.path.relpath(entry_path, dataset_root))
                if suffix in IMAGE_EXTENSIONS:
                    direct_images += 1
                    recursive_images += 1
                    disk_images.add(rel_file)
                    disk_images_by_split[infer_split(rel_dir)].add(rel_file)
                elif suffix == ".json":
                    json_files.append(
                        {
                            "abs_path": entry_path,
                            "rel_path": rel_file,
                            "split": infer_split(rel_dir),
                        }
                    )
                else:
                    nonlocal other_regular_files
                    other_regular_files += 1
            else:
                record_non_regular(
                    "special_non_regular", entry_path, f"mode={oct(st.st_mode)}"
                )
                had_direct_excluded_non_regular = True
                has_excluded_non_regular = True

        dir_direct_images[rel_dir] = direct_images
        dir_recursive_images[rel_dir] = recursive_images

        if rel_dir in expected_direct_images:
            expected_direct_images[rel_dir] = direct_images
            expected_recursive_images[rel_dir] = recursive_images

        direct_complete = not had_direct_stat_error
        if not direct_complete:
            incomplete_direct_dirs.append(rel_dir)
        if not recursive_complete:
            incomplete_recursive_dirs.append(rel_dir)
        if had_direct_excluded_non_regular:
            direct_excluded_non_regular_dirs.append(rel_dir)
        if has_excluded_non_regular:
            excluded_non_regular_dirs.append(rel_dir)

        if direct_complete and not had_direct_excluded_non_regular and direct_images == 0:
            zero_direct_image_dirs.append(rel_dir)
        if recursive_complete and not has_excluded_non_regular and recursive_images == 0:
            zero_recursive_image_dirs.append(rel_dir)

        if child_count == 0:
            if is_dataset_root or rel_dir in ("train_set", "test_set"):
                empty_root_dirs.append(rel_dir)
            else:
                empty_nested_dirs.append(rel_dir)

        if is_dataset_root or rel_dir in ("train_set", "test_set"):
            root_status[rel_dir] = "empty" if child_count == 0 else "non_empty"

        return recursive_images, recursive_complete, has_excluded_non_regular

    # Root safety gate: do NOT scan unless dataset_root passes is_safe_dir_chain()
    chain_to_root_status = {
        "missing": "missing",
        "symlink_or_reparse_point": "non_regular",
        "not_a_directory": "non_dir",
        "stat_error": "stat_error",
        "unsafe_anchor": "unsafe_anchor",
        "parent_traversal_in_path": "unsafe_path",
    }
    root_chain_st = expected_chain_status["."]
    if root_chain_st != "ok":
        mapped_root = chain_to_root_status.get(root_chain_st, root_chain_st)
        root_status["."] = mapped_root
        root_status["train_set"] = f"blocked_by_root:{mapped_root}"
        root_status["test_set"] = f"blocked_by_root:{mapped_root}"
        if root_chain_st == "stat_error":
            record_access_error("root_stat_error", dataset_root, "Dataset root stat_error")
        elif root_chain_st in ("symlink_or_reparse_point", "unsafe_anchor"):
            record_non_regular("unsafe_dataset_root", dataset_root, root_chain_st)
    else:
        for split_root in ("train_set", "test_set"):
            split_path = dataset_root / split_root
            try:
                st = os.lstat(split_path)
                if stat.S_ISLNK(st.st_mode) or is_reparse_point(st):
                    root_status[split_root] = "non_regular"
                elif not stat.S_ISDIR(st.st_mode):
                    root_status[split_root] = "non_dir"
            except FileNotFoundError:
                root_status[split_root] = "missing"
            except OSError as exc:
                root_status[split_root] = "stat_error"
                record_access_error("root_stat_error", split_path, str(exc))

        scan_dir(dataset_root, is_dataset_root=True)

    discovered_set = set(discovered_dirs)
    unreadable_set = set(unreadable_dirs)
    incomplete_direct_set = set(incomplete_direct_dirs)
    incomplete_recursive_set = set(incomplete_recursive_dirs)
    direct_excluded_set = set(direct_excluded_non_regular_dirs)
    excluded_non_regular_set = set(excluded_non_regular_dirs)
    empty_set = set(empty_root_dirs) | set(empty_nested_dirs)

    # Consistent status priority:
    # Unsafe/Missing -> SCAN_ERR -> BLOCKED_BY_PARENT_ERROR -> NOT_SCANNED
    # -> PARTIAL_SCAN -> HAS_EXCLUDED_LINKS -> EMPTY -> OK
    expected_status: dict[str, str] = {}
    expected_verified_scanned: dict[str, bool] = {}
    expected_direct_verified: dict[str, bool] = {}
    expected_recursive_verified: dict[str, bool] = {}
    status_map = {
        "missing": "MISSING",
        "symlink_or_reparse_point": "UNSAFE_LINK",
        "not_a_directory": "NOT_DIR",
        "stat_error": "STAT_ERR",
        "unsafe_anchor": "UNSAFE_ANCHOR",
        "parent_traversal_in_path": "UNSAFE_PATH",
    }
    for loc in EXPECTED_LOCATIONS:
        chain_st = expected_chain_status[loc]
        if chain_st != "ok":
            expected_status[loc] = status_map.get(chain_st, chain_st.upper())
        elif loc in unreadable_set:
            expected_status[loc] = "SCAN_ERR"
        elif loc not in discovered_set:
            if any(anc in unreadable_set for anc in get_rel_ancestors(loc)):
                expected_status[loc] = "BLOCKED_BY_PARENT_ERROR"
            else:
                expected_status[loc] = "NOT_SCANNED"
        elif loc in incomplete_direct_set or loc in incomplete_recursive_set:
            expected_status[loc] = "PARTIAL_SCAN"
        elif loc in excluded_non_regular_set:
            expected_status[loc] = "HAS_EXCLUDED_LINKS"
        elif loc in empty_set:
            expected_status[loc] = "EMPTY"
        else:
            expected_status[loc] = "OK"

        expected_direct_verified[loc] = (
            chain_st == "ok"
            and loc in discovered_set
            and loc not in incomplete_direct_set
            and loc not in direct_excluded_set
        )
        expected_recursive_verified[loc] = (
            chain_st == "ok"
            and loc in discovered_set
            and loc not in incomplete_recursive_set
            and loc not in excluded_non_regular_set
        )
        expected_verified_scanned[loc] = expected_status[loc] in ("OK", "EMPTY")

    missing_expected_locations = [
        loc for loc in EXPECTED_LOCATIONS if expected_status[loc] == "MISSING"
    ]
    blocked_or_unscanned_expected = [
        loc
        for loc in EXPECTED_LOCATIONS
        if expected_status[loc] in ("BLOCKED_BY_PARENT_ERROR", "NOT_SCANNED")
    ]

    return {
        "expected_exists": expected_exists,
        "expected_verified_scanned": expected_verified_scanned,
        "expected_direct_verified": expected_direct_verified,
        "expected_recursive_verified": expected_recursive_verified,
        "expected_status": expected_status,
        "missing_expected_locations": missing_expected_locations,
        "blocked_or_unscanned_expected": blocked_or_unscanned_expected,
        "expected_direct_images": expected_direct_images,
        "expected_recursive_images": expected_recursive_images,
        "dir_direct_images": dir_direct_images,
        "dir_recursive_images": dir_recursive_images,
        "discovered_dirs": sorted(discovered_dirs),
        "root_status": root_status,
        "empty_root_dirs": sorted(empty_root_dirs),
        "empty_nested_dirs": sorted(empty_nested_dirs),
        "zero_direct_image_dirs": sorted(zero_direct_image_dirs),
        "zero_recursive_image_dirs": sorted(zero_recursive_image_dirs),
        "unreadable_dirs": sorted(unreadable_dirs),
        "incomplete_direct_dirs": sorted(incomplete_direct_dirs),
        "incomplete_recursive_dirs": sorted(incomplete_recursive_dirs),
        "direct_excluded_non_regular_dirs": sorted(direct_excluded_non_regular_dirs),
        "excluded_non_regular_dirs": sorted(excluded_non_regular_dirs),
        "non_regular_counts": non_regular_counts,
        "non_regular_total": sum(non_regular_counts.values()),
        "non_regular_samples": non_regular_samples,
        "access_error_counts": access_error_counts,
        "access_errors_total": sum(access_error_counts.values()),
        "access_error_samples": access_error_samples,
        "json_files": sorted(json_files, key=lambda x: x["rel_path"]),
        "disk_images": disk_images,
        "disk_images_by_split": dict(disk_images_by_split),
        "other_regular_files": other_regular_files,
    }


def infer_target_image_split(rel_json_path: str, file_split: str) -> str:
    """
    Determine which image split folder a label file's relative paths target.
    Keeps the file's physical folder split separate so train_set/seg_label/test.json
    resolves strictly against test_set/ without adding a blind cross-split fallback.
    """
    if normalize_rel_path(rel_json_path).lower() == "train_set/seg_label/test.json":
        return "test_set"
    return file_split


def resolve_image_path(image_split: str, norm_raw: str, disk_images: set[str]) -> str:
    """Resolve a safe normalized raw_file string to a dataset-root relative path."""
    if norm_raw.startswith("train_set/") or norm_raw.startswith("test_set/"):
        return norm_raw
    if image_split in ("train_set", "test_set"):
        return f"{image_split}/{norm_raw}"
    if f"test_set/{norm_raw}" in disk_images:
        return f"test_set/{norm_raw}"
    if f"train_set/{norm_raw}" in disk_images:
        return f"train_set/{norm_raw}"
    return norm_raw


def validate_labels(
    json_files: list[dict[str, Any]],
    disk_images: set[str],
) -> dict[str, Any]:
    """
    Parse TuSimple JSONL label files atomically per file:
    - If any OSError or UnicodeDecodeError happens while opening or reading a file,
      NONE of that file's partial rows are committed to global statistics.
    - Tracks within-file duplicates, cross-file duplicates, reconciled global unique
      statistics, unsafe raw_file paths, and disk image matches.
    """
    per_file_stats: list[dict[str, Any]] = []

    global_raw_counts: Counter[str] = Counter()
    raw_to_files: dict[str, set[str]] = defaultdict(set)
    split_scoped_counts: Counter[tuple[str, str]] = Counter()
    resolved_ref_images: set[str] = set()
    missing_ref_images: list[dict[str, str]] = []
    missing_ref_seen: set[str] = set()
    unsafe_raw_samples: list[dict[str, str]] = []

    files_fully_processed = 0
    files_with_read_errors = 0
    total_valid_rows = 0
    total_parse_errors = 0
    total_missing_raw_field = 0
    total_unsafe_raw_paths = 0

    for jf in json_files:
        abs_path: Path = jf["abs_path"]
        rel_json_path: str = jf["rel_path"]
        split: str = jf["split"]
        image_split: str = infer_target_image_split(rel_json_path, split)

        # Stage all counts locally; commit only after clean EOF read
        file_raw_counts: Counter[str] = Counter()
        file_resolved_refs: set[str] = set()
        file_unsafe_samples: list[dict[str, str]] = []
        file_total_nonempty_lines = 0
        file_valid_rows = 0
        file_parse_errors = 0
        file_missing_raw_field = 0
        file_unsafe_raw_paths = 0

        try:
            with abs_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    file_total_nonempty_lines += 1

                    try:
                        record = json.loads(stripped)
                    except json.JSONDecodeError:
                        file_parse_errors += 1
                        continue

                    if not isinstance(record, dict):
                        file_parse_errors += 1
                        continue

                    raw_file = record.get("raw_file")
                    if not isinstance(raw_file, str) or not raw_file.strip():
                        file_missing_raw_field += 1
                        continue

                    is_safe, result = is_safe_relative_raw_path(raw_file)
                    if not is_safe:
                        file_unsafe_raw_paths += 1
                        if len(file_unsafe_samples) < MAX_UNSAFE_PATH_SAMPLES:
                            file_unsafe_samples.append(
                                {
                                    "json_file": rel_json_path,
                                    "raw_file": raw_file,
                                    "reason": result,
                                }
                            )
                        continue

                    norm_raw = result
                    file_valid_rows += 1
                    file_raw_counts[norm_raw] += 1
                    file_resolved_refs.add(
                        resolve_image_path(image_split, norm_raw, disk_images)
                    )

        except (OSError, UnicodeDecodeError) as exc:
            files_with_read_errors += 1
            per_file_stats.append(
                {
                    "rel_path": rel_json_path,
                    "split": split,
                    "status": "read_error",
                    "read_error": f"{type(exc).__name__}: {exc}",
                    "lines_seen_before_error": file_total_nonempty_lines,
                }
            )
            continue

        files_fully_processed += 1

        for norm_raw, cnt in file_raw_counts.items():
            global_raw_counts[norm_raw] += cnt
            raw_to_files[norm_raw].add(rel_json_path)
            split_scoped_counts[(split, norm_raw)] += cnt

        for resolved_rel in sorted(file_resolved_refs):
            resolved_ref_images.add(resolved_rel)
            if resolved_rel not in disk_images and resolved_rel not in missing_ref_seen:
                missing_ref_seen.add(resolved_rel)
                if len(missing_ref_images) < MAX_MISSING_IMAGE_SAMPLES:
                    missing_ref_images.append(
                        {"json_file": rel_json_path, "expected_path": resolved_rel}
                    )

        for sample in file_unsafe_samples:
            if len(unsafe_raw_samples) < MAX_UNSAFE_PATH_SAMPLES:
                unsafe_raw_samples.append(sample)

        within_dup_distinct_paths = sum(1 for cnt in file_raw_counts.values() if cnt > 1)
        within_dup_extra_entries = sum(cnt - 1 for cnt in file_raw_counts.values() if cnt > 1)

        total_valid_rows += file_valid_rows
        total_parse_errors += file_parse_errors
        total_missing_raw_field += file_missing_raw_field
        total_unsafe_raw_paths += file_unsafe_raw_paths

        per_file_stats.append(
            {
                "rel_path": rel_json_path,
                "split": split,
                "status": "ok",
                "nonempty_lines": file_total_nonempty_lines,
                "valid_rows": file_valid_rows,
                "parse_errors": file_parse_errors,
                "missing_raw_field": file_missing_raw_field,
                "unsafe_raw_paths": file_unsafe_raw_paths,
                "unique_paths_in_file": len(file_raw_counts),
                "within_dup_distinct_paths": within_dup_distinct_paths,
                "within_dup_extra_entries": within_dup_extra_entries,
            }
        )

    ok_files = [item for item in per_file_stats if item["status"] == "ok"]
    sum_within_dup_extra = sum(item["within_dup_extra_entries"] for item in ok_files)
    sum_per_file_unique = sum(item["unique_paths_in_file"] for item in ok_files)

    cross_file_dup_paths = {
        path: sorted(files)
        for path, files in raw_to_files.items()
        if len(files) > 1
    }
    cross_file_dup_extra_entries = sum(
        len(files) - 1 for files in raw_to_files.values() if len(files) > 1
    )

    overlap_groups: Counter[tuple[str, ...]] = Counter()
    for files in cross_file_dup_paths.values():
        overlap_groups[tuple(files)] += 1

    global_unique_raw_paths = len(global_raw_counts)
    split_scoped_unique_paths = len(split_scoped_counts)

    reconciled_total = (
        global_unique_raw_paths + sum_within_dup_extra + cross_file_dup_extra_entries
    )

    found_ref_images = resolved_ref_images & disk_images
    unreferenced_disk_images = disk_images - resolved_ref_images

    return {
        "per_file_stats": per_file_stats,
        "json_files_total": len(json_files),
        "files_fully_processed": files_fully_processed,
        "files_with_read_errors": files_with_read_errors,
        "total_valid_rows": total_valid_rows,
        "total_parse_errors": total_parse_errors,
        "total_missing_raw_field": total_missing_raw_field,
        "total_unsafe_raw_paths": total_unsafe_raw_paths,
        "unsafe_raw_samples": unsafe_raw_samples,
        "sum_per_file_unique": sum_per_file_unique,
        "global_unique_raw_paths": global_unique_raw_paths,
        "split_scoped_unique_paths": split_scoped_unique_paths,
        "sum_within_dup_extra": sum_within_dup_extra,
        "cross_file_dup_distinct_paths": len(cross_file_dup_paths),
        "cross_file_dup_extra_entries": cross_file_dup_extra_entries,
        "overlap_groups": dict(overlap_groups),
        "reconciled_total": reconciled_total,
        "reconciliation_ok": (reconciled_total == total_valid_rows),
        "unique_resolved_ref_images": len(resolved_ref_images),
        "found_ref_images_count": len(found_ref_images),
        "missing_ref_images_count": len(missing_ref_seen),
        "missing_ref_images_samples": missing_ref_images,
        "unreferenced_disk_images_count": len(unreferenced_disk_images),
    }


def print_report(dataset_root: Path, fs: dict[str, Any], lbl: dict[str, Any]) -> None:
    """Print a beginner-friendly Phase 3 validation summary."""
    print("=" * 72)
    print("PHASE 3: TUSIMPLE DATASET VALIDATION REPORT (READ-ONLY)")
    print("=" * 72)
    print(f"Dataset root: {dataset_root}")

    print("\n1) Root & Empty Directory Checks")
    print("-" * 72)
    for root_name in (".", "train_set", "test_set"):
        label = ". (root)" if root_name == "." else root_name
        print(f"  - {label:<10}: {fs['root_status'].get(root_name, 'not_scanned')}")
    print(f"  - Scanned existing directories     : {len(fs['discovered_dirs'])}")
    print(f"  - Missing expected locations       : {len(fs['missing_expected_locations'])}")
    print(f"  - Unreadable directories (scan err): {len(fs['unreadable_dirs'])}")
    print(f"  - Blocked/unscanned expected locs  : {len(fs['blocked_or_unscanned_expected'])}")
    print(f"  - Incomplete direct scan dirs      : {len(fs['incomplete_direct_dirs'])}")
    print(f"  - Incomplete recursive scan dirs   : {len(fs['incomplete_recursive_dirs'])}")
    print(f"  - Dirs with excluded links/reparse : {len(fs['excluded_non_regular_dirs'])}")
    print(f"  - Verified empty root dirs         : {len(fs['empty_root_dirs'])}")
    if fs["empty_root_dirs"]:
        print(f"    Empty roots: {', '.join(fs['empty_root_dirs'])}")
    print(f"  - Verified empty nested dirs       : {len(fs['empty_nested_dirs'])}")
    if fs["empty_nested_dirs"]:
        preview = ", ".join(fs["empty_nested_dirs"][:10])
        suffix = " ..." if len(fs["empty_nested_dirs"]) > 10 else ""
        print(f"    Sample empty nested dirs: {preview}{suffix}")
    print(f"  - Verified 0 direct-image dirs     : {len(fs['zero_direct_image_dirs'])}")
    print(f"  - Verified 0 recursive-image dirs  : {len(fs['zero_recursive_image_dirs'])}")

    print("\n2A) Unexpected Non-Regular Filesystem Entries (Entry Types Only)")
    print("-" * 72)
    print(f"  - Total unexpected non-regular entries: {fs['non_regular_total']}")
    if fs["non_regular_counts"]:
        for kind, count in sorted(fs["non_regular_counts"].items()):
            print(f"    * {kind}: {count}")
        for sample in fs["non_regular_samples"]:
            detail = f" ({sample['detail']})" if sample["detail"] else ""
            print(f"      sample [{sample['kind']}]: {sample['path']}{detail}")

    print("\n2B) Filesystem Access Errors (I/O & Permission Failures)")
    print("-" * 72)
    print(f"  - Total filesystem access errors     : {fs['access_errors_total']}")
    if fs["access_error_counts"]:
        for kind, count in sorted(fs["access_error_counts"].items()):
            print(f"    * {kind}: {count}")
        for sample in fs["access_error_samples"]:
            detail = f" ({sample['detail']})" if sample["detail"] else ""
            print(f"      sample [{sample['kind']}]: {sample['path']}{detail}")

    print("\n3) Image Counts for All Expected Locations (0-Initialized)")
    print("-" * 72)
    discovered_set = set(fs["discovered_dirs"])
    incomplete_direct_set = set(fs["incomplete_direct_dirs"])
    incomplete_rec_set = set(fs["incomplete_recursive_dirs"])
    direct_excl_set = set(fs["direct_excluded_non_regular_dirs"])
    rec_excl_set = set(fs["excluded_non_regular_dirs"])

    def count_note(
        loc: str, verified: bool, incomplete_set: set[str], excl_set: set[str]
    ) -> str:
        if loc not in discovered_set:
            return " (not scanned)"
        if verified:
            return ""
        tags: list[str] = []
        if loc in incomplete_set:
            tags.append("incomplete")
        if loc in excl_set:
            tags.append("excluded_links")
        return f" ({', '.join(tags)})" if tags else " (unverified)"

    for loc in EXPECTED_LOCATIONS:
        exists_str = "YES" if fs["expected_exists"][loc] else "NO"
        verified_str = "YES" if fs["expected_verified_scanned"][loc] else "NO"
        direct_ver_str = "YES" if fs["expected_direct_verified"][loc] else "NO"
        rec_ver_str = "YES" if fs["expected_recursive_verified"][loc] else "NO"
        status_tag = fs["expected_status"][loc]
        direct_cnt = fs["expected_direct_images"][loc]
        rec_cnt = fs["expected_recursive_images"][loc]
        direct_note = count_note(
            loc,
            fs["expected_direct_verified"][loc],
            incomplete_direct_set,
            direct_excl_set,
        )
        rec_note = count_note(
            loc,
            fs["expected_recursive_verified"][loc],
            incomplete_rec_set,
            rec_excl_set,
        )
        display_loc = ". (dataset root)" if loc == "." else loc
        print(
            f"  - {display_loc:<24} | exists={exists_str:<3} | verified_scan={verified_str:<3} | "
            f"status={status_tag:<23} | direct_ok={direct_ver_str:<3} direct={direct_cnt}{direct_note} | "
            f"rec_ok={rec_ver_str:<3} recursive={rec_cnt}{rec_note}"
        )

    print("\n4) Per-File Label Validation & Within-File Duplicates")
    print("-" * 72)
    print(
        f"  - JSON files discovered={lbl['json_files_total']}, "
        f"fully_processed={lbl['files_fully_processed']}, "
        f"read_errors={lbl['files_with_read_errors']}"
    )
    if not lbl["per_file_stats"]:
        print("  - No .json label files found.")
    for item in lbl["per_file_stats"]:
        if item["status"] == "read_error":
            print(
                f"  - {item['rel_path']} ({item['split']}): READ ERROR "
                f"(excluded from global stats; lines_seen_before_error={item['lines_seen_before_error']}): "
                f"{item['read_error']}"
            )
            continue
        print(
            f"  - {item['rel_path']} ({item['split']}): "
            f"valid_rows={item['valid_rows']}, "
            f"unique_in_file={item['unique_paths_in_file']}, "
            f"within_file_dup_paths={item['within_dup_distinct_paths']}, "
            f"within_file_extra_entries={item['within_dup_extra_entries']}, "
            f"parse_errors={item['parse_errors']}, "
            f"missing_raw={item['missing_raw_field']}, "
            f"unsafe_paths={item['unsafe_raw_paths']}"
        )

    print("\n5) Overall Unique & Cross-File Duplicate Statistics")
    print("-" * 72)
    if lbl["files_with_read_errors"] > 0:
        print(
            f"  [WARNING] {lbl['files_with_read_errors']} JSON file(s) failed to read "
            "completely and were excluded from the global totals below."
        )
    print(f"  - Total valid label rows               : {lbl['total_valid_rows']}")
    print(f"  - Sum of per-file unique paths         : {lbl['sum_per_file_unique']}")
    print(f"  - Global unique raw_file paths         : {lbl['global_unique_raw_paths']}")
    print(f"  - Split-scoped unique (split, raw_file): {lbl['split_scoped_unique_paths']}")
    print(f"  - Within-file duplicate extra entries  : {lbl['sum_within_dup_extra']}")
    print(f"  - Cross-file duplicated distinct paths : {lbl['cross_file_dup_distinct_paths']}")
    print(f"  - Cross-file duplicate extra entries   : {lbl['cross_file_dup_extra_entries']}")
    print(f"  - Unsafe raw_file paths rejected       : {lbl['total_unsafe_raw_paths']}")
    print(
        f"  - Reconciliation check                 : "
        f"{lbl['global_unique_raw_paths']} + {lbl['sum_within_dup_extra']} + "
        f"{lbl['cross_file_dup_extra_entries']} = {lbl['reconciled_total']} "
        f"({'MATCHES' if lbl['reconciliation_ok'] else 'MISMATCH'} total_valid_rows={lbl['total_valid_rows']})"
    )
    if lbl["overlap_groups"]:
        print("  - Cross-file overlap breakdown:")
        for files_tuple, count in sorted(lbl["overlap_groups"].items()):
            print(f"    * {count} paths shared by: {', '.join(files_tuple)}")
    if lbl["unsafe_raw_samples"]:
        print("  - Sample unsafe raw_file paths:")
        for sample in lbl["unsafe_raw_samples"]:
            print(
                f"    * [{sample['json_file']}] ({sample['reason']}): {sample['raw_file']}"
            )

    print("\n6) Disk Images vs. Label References")
    print("-" * 72)
    print(f"  - Total image files on disk            : {len(fs['disk_images'])}")
    print(f"  - Unique referenced image paths        : {lbl['unique_resolved_ref_images']}")
    print(f"  - Referenced images found on disk      : {lbl['found_ref_images_count']}")
    print(f"  - Referenced images MISSING on disk    : {lbl['missing_ref_images_count']}")
    print(
        f"  - Unreferenced images on disk          : {lbl['unreferenced_disk_images_count']} "
        "(expected in TuSimple due to unlabeled context frames 1..19 per clip)"
    )
    if lbl["missing_ref_images_samples"]:
        print("  - Sample missing referenced images:")
        for sample in lbl["missing_ref_images_samples"]:
            print(f"    * [{sample['json_file']}] -> {sample['expected_path']}")

    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Phase 3 validation for the TuSimple dataset."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(r"D:\SelfDriven.Car"),
        help="Project root directory (default: D:\\SelfDriven.Car)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional explicit path to the folder containing train_set and test_set.",
    )
    args = parser.parse_args()

    dataset_root = find_dataset_root(args.project_root, args.dataset_root)
    if dataset_root is None:
        print(
            "Could not locate a safe train_set/test_set directory under "
            f"{args.project_root}. Re-run with --dataset-root <path_to_tusimple>.",
            file=sys.stderr,
        )
        return 1

    ok_root, root_reason = is_safe_dir_chain(dataset_root)
    if not ok_root:
        print(
            f"Rejected dataset root '{dataset_root}' due to unsafe or invalid "
            f"path chain ({root_reason}).",
            file=sys.stderr,
        )
        return 1

    fs_report = scan_filesystem(dataset_root)
    lbl_report = validate_labels(
        json_files=fs_report["json_files"],
        disk_images=fs_report["disk_images"],
    )
    print_report(dataset_root, fs_report, lbl_report)
    if (
        fs_report["root_status"].get(".") not in ("empty", "non_empty")
        or fs_report["access_errors_total"] > 0
        or lbl_report["files_with_read_errors"] > 0
        or lbl_report["total_parse_errors"] > 0
        or lbl_report["total_missing_raw_field"] > 0
        or lbl_report["total_unsafe_raw_paths"] > 0
        or lbl_report["missing_ref_images_count"] > 0
        or not lbl_report["reconciliation_ok"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
