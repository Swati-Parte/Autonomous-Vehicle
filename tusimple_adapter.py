"""Phase 6 TuSimple dataset adapter for the integrated lane detection pipeline.

Provides safe read-only loading of TuSimple JSONL annotations (`raw_file`,
`h_samples`, `lanes`), `-2` visibility filtering, geometric ego-lane boundary
selection with explicit ambiguity rejection, `DatasetFrame` conversion with full
metadata preservation (including failed frames), and non-invasive execution
against `full_lane_pipeline.run_dataset_frames` writing Phase 6 outputs under
`outputs/tusimple_integration/`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

import numpy as np

from full_lane_pipeline import (
    CurvedBoundaryEstimate,
    DatasetFrame,
    FullPipelineConfig,
    FullPipelineRecord,
    _eval_any_boundary_x,
    _get_boundary_y_range,
    run_dataset_frames,
)
from lane_detection_pipeline import BoundaryEstimate
from preprocessing_pipeline import SUPPORTED_EXTENSIONS, load_image

TUSIMPLE_NOT_VISIBLE: int = -2
DEFAULT_TUSIMPLE_OUTPUT_DIR: Path = (
    Path(__file__).resolve().parent / "outputs" / "tusimple_integration"
)


@dataclass(frozen=True)
class EgoLaneMatchConfig:
    """Validated geometric parameters for selecting ego-lane boundaries."""

    min_visible_points: int = 4
    min_y_span_ratio: float = 0.12
    lower_roi_reach_ratio: float = 0.60
    lower_consistency_y_ratio: float = 0.72
    anchor_y_ratio: float = 0.80
    max_extrapolation_ratio: float = 0.25
    center_clearance_ratio: float = 0.03
    max_ego_half_width_ratio: float = 0.48
    min_candidate_separation_ratio: float = 0.05
    min_lane_width_ratio: float = 0.12
    max_lane_width_ratio: float = 0.88
    min_side_consistency_ratio: float = 0.85

    def validated(self) -> "EgoLaneMatchConfig":
        """Validate numeric thresholds for geometric ego-lane matching."""
        if isinstance(self.min_visible_points, bool) or self.min_visible_points < 2:
            raise ValueError(
                f"min_visible_points must be int >= 2, got {self.min_visible_points!r}."
            )
        for name, val in (
            ("min_y_span_ratio", self.min_y_span_ratio),
            ("lower_roi_reach_ratio", self.lower_roi_reach_ratio),
            ("lower_consistency_y_ratio", self.lower_consistency_y_ratio),
            ("anchor_y_ratio", self.anchor_y_ratio),
            ("center_clearance_ratio", self.center_clearance_ratio),
            ("max_ego_half_width_ratio", self.max_ego_half_width_ratio),
            ("min_candidate_separation_ratio", self.min_candidate_separation_ratio),
            ("min_lane_width_ratio", self.min_lane_width_ratio),
            ("max_lane_width_ratio", self.max_lane_width_ratio),
            ("min_side_consistency_ratio", self.min_side_consistency_ratio),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 < float(val) <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {val!r}.")
        if (
            isinstance(self.max_extrapolation_ratio, bool)
            or not isinstance(self.max_extrapolation_ratio, (int, float))
            or float(self.max_extrapolation_ratio) < 0.0
            or not math.isfinite(float(self.max_extrapolation_ratio))
        ):
            raise ValueError(
                f"max_extrapolation_ratio must be >= 0, got {self.max_extrapolation_ratio!r}."
            )
        if self.min_lane_width_ratio >= self.max_lane_width_ratio:
            raise ValueError(
                "min_lane_width_ratio must be smaller than max_lane_width_ratio."
            )
        return self


@dataclass(frozen=True)
class TuSimpleSample:
    """Validated single TuSimple JSONL annotation record paired with disk path."""

    raw_file: str
    image_path: Path
    h_samples: tuple[float, ...]
    lanes: tuple[tuple[float, ...], ...]
    visible_lanes: tuple[tuple[tuple[float, float], ...], ...]
    split: str
    label_file: str
    line_number: int


@dataclass(frozen=True)
class TuSimpleLoadIssue:
    """Structured diagnostic for a skipped/invalid JSONL row or missing image."""

    label_file: str
    line_number: int
    raw_file: str
    reason: str


@dataclass(frozen=True)
class TuSimpleLoadResult:
    """Summary of loaded TuSimple samples and any skipped/invalid entries."""

    dataset_root: Path
    label_files: tuple[Path, ...]
    samples: tuple[TuSimpleSample, ...]
    issues: tuple[TuSimpleLoadIssue, ...]
    duplicate_count: int


@dataclass(frozen=True)
class EgoLaneMatchResult:
    """Result of geometric ego-lane selection on a TuSimple annotation."""

    status: str  # "matched", "partial_left", "partial_right", "no_ego_lanes", "ambiguous"
    left_status: str  # "matched", "missing", "ambiguous"
    right_status: str  # "matched", "missing", "ambiguous"
    left_lane_index: int | None = None
    right_lane_index: int | None = None
    left_points: tuple[tuple[float, float], ...] = ()
    right_points: tuple[tuple[float, float], ...] = ()
    left_x_anchor: float | None = None
    right_x_anchor: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class BoundaryEvalMetrics:
    """Comparison metrics for one boundary against matched TuSimple ground truth."""

    side: str
    status: str  # "evaluated", "skipped_no_gt", "skipped_no_prediction", "skipped_no_y_overlap"
    points_evaluated: int = 0
    mean_abs_error_px: float | None = None
    max_abs_error_px: float | None = None
    within_tolerance_ratio: float | None = None


@dataclass(frozen=True)
class TuSimpleFrameOutcome:
    """Aligned per-frame output preserving metadata even when pipeline processing fails."""

    frame: DatasetFrame
    record: FullPipelineRecord
    artifacts: dict[str, Any]
    metadata: dict[str, Any]
    ego_match: EgoLaneMatchResult | None = None
    left_eval: BoundaryEvalMetrics | None = None
    right_eval: BoundaryEvalMetrics | None = None
    evaluation_status: str = "not_evaluated"


def _is_finite_number(value: object) -> bool:
    """Return True if value is a finite int/float and not a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _is_reparse_point(st: os.stat_result) -> bool:
    """Detect symlinks, Windows junctions, or reparse points without raising."""
    attrs = getattr(st, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0) or 0
    reparse_tag = getattr(st, "st_reparse_tag", 0) or 0
    return bool((reparse_flag and (attrs & reparse_flag)) or reparse_tag != 0)


def is_safe_dir_chain(path: Path) -> tuple[bool, str]:
    """Verify `path` and every ancestor component is a real directory without symlinks/junctions."""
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

    if stat.S_ISLNK(st_anchor.st_mode) or _is_reparse_point(st_anchor):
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

        if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
            return False, "symlink_or_reparse_point"
        if not stat.S_ISDIR(st.st_mode):
            return False, "not_a_directory"

    return True, "ok"


def _is_safe_file_under_root(root: Path, target_file: Path) -> tuple[bool, str]:
    """Verify `target_file` resides inside `root` without symlink or traversal escapes."""
    try:
        resolved_root = root.resolve(strict=True)
    except OSError:
        return False, "root_unresolvable"

    if ".." in target_file.parts:
        return False, "parent_traversal_in_target"

    try:
        rel = target_file.relative_to(root)
        check_base = root
    except ValueError:
        try:
            rel = target_file.resolve(strict=False).relative_to(resolved_root)
            check_base = resolved_root
        except ValueError:
            return False, "escapes_dataset_root"

    current = check_base
    for idx, part in enumerate(rel.parts):
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return False, "missing_file"
        except OSError:
            return False, "stat_error"

        if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
            return False, "symlink_or_reparse_point"

        is_last = idx == len(rel.parts) - 1
        if is_last:
            if not stat.S_ISREG(st.st_mode):
                return False, "not_a_regular_file"
        else:
            if not stat.S_ISDIR(st.st_mode):
                return False, "not_a_directory"

    try:
        resolved_target = target_file.resolve(strict=True)
    except OSError:
        return False, "target_unresolvable"

    if not resolved_target.is_relative_to(resolved_root):
        return False, "escapes_dataset_root"

    return True, "ok"


def normalize_rel_path(path_str: str) -> str:
    """Normalize relative path separators to POSIX forward slashes."""
    cleaned = path_str.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def is_safe_relative_raw_path(raw_file: str) -> tuple[bool, str]:
    """Validate that a TuSimple `raw_file` entry is a safe relative path."""
    if not isinstance(raw_file, str):
        return False, "not_a_string"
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
    if not parts or any(part in ("", ".", "..") for part in parts):
        return False, "parent_traversal_or_invalid_segment"

    return True, "/".join(parts)


def infer_split_from_rel_path(rel_path: str) -> str:
    """Infer dataset split (`train_set`, `test_set`, or `root`) from relative path."""
    norm = normalize_rel_path(rel_path).lower()
    if norm == "train_set" or norm.startswith("train_set/"):
        return "train_set"
    if norm == "test_set" or norm.startswith("test_set/"):
        return "test_set"
    return "root"


def infer_target_image_split(rel_json_path: str, file_split: str) -> str:
    """Match Shakhi's split-resolution rule (`train_set/seg_label/test.json` -> `test_set`)."""
    if normalize_rel_path(rel_json_path).lower() == "train_set/seg_label/test.json":
        return "test_set"
    return file_split


def resolve_tusimple_image_path(
    dataset_root: Path,
    image_split: str,
    norm_raw: str,
) -> Path:
    """Resolve safe relative `raw_file` to an image path under `dataset_root`.

    Enforces Shakhi's strict split scoping when `image_split` is `train_set` or
    `test_set` (including mapping `train_set/seg_label/test.json` to `test_set/`
    without falling back across splits).
    """
    rel_parts = PurePosixPath(norm_raw).parts
    if norm_raw.startswith(("train_set/", "test_set/")):
        return dataset_root.joinpath(*rel_parts)

    if image_split in ("train_set", "test_set"):
        return dataset_root.joinpath(image_split, *rel_parts)

    direct_candidate = dataset_root.joinpath(*rel_parts)
    if direct_candidate.exists():
        return direct_candidate

    for split_name in ("test_set", "train_set"):
        candidate = dataset_root.joinpath(split_name, *rel_parts)
        if candidate.exists():
            return candidate

    return direct_candidate


def extract_visible_lanes(
    h_samples: Sequence[float],
    lanes: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Convert TuSimple `h_samples` and `lanes` to visible `(x, y)` point tuples.

    TuSimple uses `-2` to indicate that a lane is not visible at the
    corresponding `y` coordinate in `h_samples`. All `-2` entries are excluded.
    """
    if not isinstance(h_samples, Sequence) or isinstance(h_samples, (str, bytes)):
        raise ValueError("h_samples must be a non-empty sequence of numbers.")
    if len(h_samples) == 0:
        raise ValueError("h_samples must not be empty.")

    validated_y: list[float] = []
    for idx, y_val in enumerate(h_samples):
        if not _is_finite_number(y_val):
            raise ValueError(f"h_samples[{idx}] must be a finite number, got {y_val!r}.")
        y_float = float(y_val)
        if y_float < 0.0:
            raise ValueError(f"h_samples[{idx}] must be >= 0, got {y_float!r}.")
        if validated_y and y_float <= validated_y[-1]:
            raise ValueError(
                f"h_samples must be strictly increasing (index {idx}: {y_float} <= {validated_y[-1]})."
            )
        validated_y.append(y_float)

    if not isinstance(lanes, Sequence) or isinstance(lanes, (str, bytes)):
        raise ValueError("lanes must be a sequence of per-lane coordinate sequences.")

    visible_lanes: list[tuple[tuple[float, float], ...]] = []
    for lane_idx, lane in enumerate(lanes):
        if not isinstance(lane, Sequence) or isinstance(lane, (str, bytes)):
            raise ValueError(f"lanes[{lane_idx}] must be a sequence, got {type(lane).__name__}.")
        if len(lane) != len(validated_y):
            raise ValueError(
                f"lanes[{lane_idx}] length ({len(lane)}) does not match h_samples length ({len(validated_y)})."
            )

        pts: list[tuple[float, float]] = []
        for sample_idx, x_val in enumerate(lane):
            if not _is_finite_number(x_val):
                raise ValueError(
                    f"lanes[{lane_idx}][{sample_idx}] must be a finite number, got {x_val!r}."
                )
            x_float = float(x_val)
            if x_float == float(TUSIMPLE_NOT_VISIBLE):
                continue
            if x_float < 0.0:
                raise ValueError(
                    f"lanes[{lane_idx}][{sample_idx}] has invalid negative value {x_float!r} "
                    f"(expected >= 0 or -2 for invisible)."
                )
            pts.append((x_float, validated_y[sample_idx]))

        visible_lanes.append(tuple(pts))

    return tuple(visible_lanes)


def discover_tusimple_label_files(
    dataset_root: str | Path,
    label_files: Sequence[str | Path] | None = None,
) -> tuple[Path, list[Path]]:
    """Discover `.json` TuSimple label files safely under `dataset_root`."""
    root = Path(dataset_root)
    ok_root, reason = is_safe_dir_chain(root)
    if not ok_root:
        raise ValueError(f"Unsafe or invalid dataset_root '{root}': {reason}.")

    discovered: list[Path] = []
    if label_files is not None:
        for item in label_files:
            p = Path(item)
            candidate = p if p.is_absolute() else root / p
            ok_file, file_reason = _is_safe_file_under_root(root, candidate)
            if not ok_file:
                raise ValueError(f"Unsafe or invalid label file '{candidate}': {file_reason}.")
            if candidate.suffix.lower() != ".json":
                raise ValueError(f"Expected .json label file, got '{candidate.name}'.")
            discovered.append(candidate)
    else:
        def _walk_safe(directory: Path) -> None:
            with os.scandir(directory) as entries:
                for entry in sorted(entries, key=lambda e: e.name.lower()):
                    entry_path = Path(entry.path)
                    try:
                        if entry.is_symlink():
                            continue
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        _walk_safe(entry_path)
                    elif stat.S_ISREG(st.st_mode) and entry_path.suffix.lower() == ".json":
                        discovered.append(entry_path)

        _walk_safe(root)

    if not discovered:
        raise FileNotFoundError(f"No TuSimple .json label files found under '{root}'.")
    return root, sorted(discovered, key=lambda p: str(p).lower())


def load_tusimple_samples(
    dataset_root: str | Path,
    label_files: Sequence[str | Path] | None = None,
    max_frames: int | None = None,
    deduplicate: bool = True,
    strict: bool = False,
) -> TuSimpleLoadResult:
    """Read and validate TuSimple JSONL samples without modifying any files on disk."""
    if max_frames is not None and (isinstance(max_frames, bool) or max_frames < 1):
        raise ValueError(f"max_frames must be an integer >= 1, got {max_frames!r}.")

    root, discovered_jsons = discover_tusimple_label_files(dataset_root, label_files=label_files)

    samples: list[TuSimpleSample] = []
    issues: list[TuSimpleLoadIssue] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicate_count = 0

    for json_path in discovered_jsons:
        rel_json = normalize_rel_path(os.path.relpath(json_path, root))
        file_split = infer_split_from_rel_path(rel_json)
        target_split = infer_target_image_split(rel_json, file_split)

        with json_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if max_frames is not None and len(samples) >= max_frames:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue

                def _record_issue(raw_str: str, msg: str) -> None:
                    issue = TuSimpleLoadIssue(
                        label_file=rel_json,
                        line_number=line_number,
                        raw_file=raw_str,
                        reason=msg,
                    )
                    if strict:
                        raise ValueError(f"[{rel_json}:{line_number}] {msg}")
                    issues.append(issue)

                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    _record_issue("", f"Invalid JSON line: {exc}")
                    continue

                if not isinstance(record, dict):
                    _record_issue("", f"Expected JSON object, got {type(record).__name__}.")
                    continue

                raw_file = record.get("raw_file")
                if not isinstance(raw_file, str) or not raw_file.strip():
                    _record_issue("", "Missing or non-string 'raw_file' field.")
                    continue

                is_safe_raw, safe_result = is_safe_relative_raw_path(raw_file)
                if not is_safe_raw:
                    _record_issue(raw_file, f"Unsafe raw_file path ({safe_result}).")
                    continue

                norm_raw = safe_result
                if "h_samples" not in record or "lanes" not in record:
                    _record_issue(norm_raw, "Missing required 'h_samples' or 'lanes' field.")
                    continue

                try:
                    visible_lanes = extract_visible_lanes(record["h_samples"], record["lanes"])
                except ValueError as exc:
                    _record_issue(norm_raw, f"Invalid annotation geometry: {exc}")
                    continue

                h_tuple = tuple(float(y) for y in record["h_samples"])
                lanes_tuple = tuple(tuple(float(x) for x in lane) for lane in record["lanes"])

                resolved_img = resolve_tusimple_image_path(root, target_split, norm_raw)
                ok_img, img_reason = _is_safe_file_under_root(root, resolved_img)
                if not ok_img:
                    _record_issue(
                        norm_raw,
                        f"Resolved image unavailable or unsafe ({img_reason}): '{resolved_img}'.",
                    )
                    continue

                if resolved_img.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    _record_issue(
                        norm_raw,
                        f"Unsupported image extension '{resolved_img.suffix.lower()}'.",
                    )
                    continue

                dedup_key = (target_split, norm_raw.lower())
                if dedup_key in seen_keys:
                    duplicate_count += 1
                    if deduplicate:
                        issues.append(
                            TuSimpleLoadIssue(
                                label_file=rel_json,
                                line_number=line_number,
                                raw_file=norm_raw,
                                reason="Duplicate raw_file entry skipped.",
                            )
                        )
                        continue
                seen_keys.add(dedup_key)

                effective_split = infer_split_from_rel_path(norm_raw)
                if effective_split == "root":
                    effective_split = target_split

                samples.append(
                    TuSimpleSample(
                        raw_file=norm_raw,
                        image_path=resolved_img,
                        h_samples=h_tuple,
                        lanes=lanes_tuple,
                        visible_lanes=visible_lanes,
                        split=effective_split,
                        label_file=rel_json,
                        line_number=line_number,
                    )
                )

        if max_frames is not None and len(samples) >= max_frames:
            break

    return TuSimpleLoadResult(
        dataset_root=root,
        label_files=tuple(discovered_jsons),
        samples=tuple(samples),
        issues=tuple(issues),
        duplicate_count=duplicate_count,
    )


def build_unique_frame_id(
    raw_file: str,
    split: str,
    used_frame_ids: set[str],
    used_stems: set[str],
) -> str:
    """Create a collision-free filename-style `frame_id` whose stem is also unique."""
    norm = normalize_rel_path(raw_file)
    if split in ("train_set", "test_set") and not norm.startswith(f"{split}/"):
        scoped = f"{split}/{norm}"
    else:
        scoped = norm

    posix = PurePosixPath(scoped)
    suffix = posix.suffix or ".jpg"
    parent_parts = [part for part in posix.parent.parts if part not in ("", ".", "..")]
    base_parts = parent_parts + [posix.stem]
    sanitized_stem = "__".join(base_parts).replace(" ", "_") or "frame"

    candidate_stem = sanitized_stem
    counter = 2
    while (
        candidate_stem.lower() in used_stems
        or f"{candidate_stem}{suffix}".lower() in used_frame_ids
    ):
        candidate_stem = f"{sanitized_stem}_{counter}"
        counter += 1

    frame_id = f"{candidate_stem}{suffix}"
    used_stems.add(candidate_stem.lower())
    used_frame_ids.add(frame_id.lower())
    return frame_id


def sample_to_dataset_frame(
    sample: TuSimpleSample,
    frame_id: str,
    preload_image: bool = False,
) -> DatasetFrame:
    """Convert one `TuSimpleSample` into a `full_lane_pipeline.DatasetFrame`."""
    image_arr: np.ndarray | None = load_image(sample.image_path) if preload_image else None
    visible_count = sum(1 for lane in sample.visible_lanes if len(lane) >= 2)
    metadata: dict[str, Any] = {
        "dataset": "tusimple",
        "raw_file": sample.raw_file,
        "split": sample.split,
        "label_file": sample.label_file,
        "line_number": sample.line_number,
        "h_samples": list(sample.h_samples),
        "lanes": [list(lane) for lane in sample.lanes],
        "visible_lanes_xy": [[list(pt) for pt in lane] for lane in sample.visible_lanes],
        "visible_lane_count": visible_count,
    }
    return DatasetFrame(
        frame_id=frame_id,
        image=image_arr,
        image_path=sample.image_path,
        metadata=metadata,
    )


def samples_to_dataset_frames(
    samples: Sequence[TuSimpleSample],
    preload_image: bool = False,
) -> list[DatasetFrame]:
    """Convert a sequence of `TuSimpleSample` records into unique `DatasetFrame`s."""
    used_ids: set[str] = set()
    used_stems: set[str] = set()
    frames: list[DatasetFrame] = []
    for sample in samples:
        frame_id = build_unique_frame_id(sample.raw_file, sample.split, used_ids, used_stems)
        frames.append(sample_to_dataset_frame(sample, frame_id=frame_id, preload_image=preload_image))
    return frames


def _eval_lane_x_at_y(
    pts: Sequence[tuple[float, float]],
    y_query: float,
    max_extrap_px: float,
) -> tuple[bool, float]:
    """Evaluate a lane's x-coordinate at `y_query` via piecewise interpolation or bounded tail extrapolation."""
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)

    if ys[0] <= y_query <= ys[-1]:
        return True, float(np.interp(y_query, ys, xs))

    if y_query > ys[-1]:
        gap = float(y_query - ys[-1])
        if gap > max_extrap_px:
            return False, float(xs[-1])
        tail_count = min(len(pts), 4)
        ty = ys[-tail_count:]
        tx = xs[-tail_count:]
        if ty[-1] == ty[0]:
            return True, float(tx[-1])
        slope_dx_dy, intercept = np.polyfit(ty, tx, 1)
        return True, float(slope_dx_dy * y_query + intercept)

    # y_query < ys[0]: lane starts below y_query; do not use top extrapolation for ego anchor
    return False, float(xs[0])


@dataclass(frozen=True)
class _LaneCandidate:
    lane_index: int
    points: tuple[tuple[float, float], ...]
    x_anchor: float
    side: str


def select_ego_lane_boundaries(
    h_samples: Sequence[float],
    lanes: Sequence[Sequence[float]],
    image_shape: tuple[int, int],
    config: EgoLaneMatchConfig | None = None,
) -> EgoLaneMatchResult:
    """Select ego-left and ego-right ground-truth lanes using geometric criteria.

    Rejects `-2` markers, ignores far-horizon stubs that do not reach the lower
    road region, classifies sides near the vehicle midline, and rejects
    ambiguous cases (centerline-straddling lanes, closely spaced competing
    candidates on the same side, crossing candidates, or implausible lane widths).
    """
    cfg = (config or EgoLaneMatchConfig()).validated()
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape must have positive dimensions, got {image_shape!r}.")

    visible_lanes = extract_visible_lanes(h_samples, lanes)
    x_center = 0.5 * (width - 1)
    y_anchor = cfg.anchor_y_ratio * (height - 1)
    min_y_span = cfg.min_y_span_ratio * height
    lower_reach_y = cfg.lower_roi_reach_ratio * (height - 1)
    lower_consistency_y = cfg.lower_consistency_y_ratio * (height - 1)
    max_extrap_px = cfg.max_extrapolation_ratio * height
    center_clearance_px = cfg.center_clearance_ratio * width
    max_ego_offset_px = cfg.max_ego_half_width_ratio * width
    min_cand_sep_px = cfg.min_candidate_separation_ratio * width
    min_lane_width_px = cfg.min_lane_width_ratio * width
    max_lane_width_px = cfg.max_lane_width_ratio * width

    min_pts_required = min(cfg.min_visible_points, len(h_samples))
    min_pts_required = max(2, min_pts_required)

    left_candidates: list[_LaneCandidate] = []
    right_candidates: list[_LaneCandidate] = []
    left_ambiguous_reasons: list[str] = []
    right_ambiguous_reasons: list[str] = []
    center_ambiguous = False

    for lane_idx, pts in enumerate(visible_lanes):
        if len(pts) < min_pts_required:
            continue
        y_min = pts[0][1]
        y_max = pts[-1][1]
        if (y_max - y_min) < min_y_span:
            continue
        if y_max < lower_reach_y:
            continue

        ok_anchor, x_anchor = _eval_lane_x_at_y(pts, y_anchor, max_extrap_px=max_extrap_px)
        if not ok_anchor:
            # Fallback to bottom-most visible x when anchor falls below bounded extrapolation
            x_anchor = pts[-1][0]

        if x_anchor < -0.25 * width or x_anchor > 1.25 * width:
            continue

        signed_offset = x_anchor - x_center
        if abs(signed_offset) < center_clearance_px:
            center_ambiguous = True
            continue

        side = "left" if signed_offset < 0.0 else "right"

        # Check lateral side consistency in the lower near-vehicle region
        lower_pts = [p for p in pts if p[1] >= lower_consistency_y]
        if not lower_pts:
            lower_pts = list(pts[-min(3, len(pts)):])

        if side == "left":
            consistent = sum(1 for px, _ in lower_pts if px <= x_center + 0.5 * center_clearance_px)
        else:
            consistent = sum(1 for px, _ in lower_pts if px >= x_center - 0.5 * center_clearance_px)

        if consistent / len(lower_pts) < cfg.min_side_consistency_ratio:
            if side == "left":
                left_ambiguous_reasons.append(
                    f"lane[{lane_idx}] crosses vehicle midline in lower road region"
                )
            else:
                right_ambiguous_reasons.append(
                    f"lane[{lane_idx}] crosses vehicle midline in lower road region"
                )
            continue

        cand = _LaneCandidate(
            lane_index=lane_idx,
            points=pts,
            x_anchor=x_anchor,
            side=side,
        )
        if side == "left":
            left_candidates.append(cand)
        else:
            right_candidates.append(cand)

    if center_ambiguous:
        return EgoLaneMatchResult(
            status="ambiguous",
            left_status="ambiguous",
            right_status="ambiguous",
            reason="Candidate lane passes too close to vehicle centerline at lower anchor.",
        )

    def _pick_side(
        candidates: list[_LaneCandidate],
        side_name: str,
        existing_reasons: list[str],
    ) -> tuple[str, _LaneCandidate | None, str]:
        if existing_reasons:
            return ("ambiguous", None, "; ".join(existing_reasons))
        if not candidates:
            return ("missing", None, f"No valid {side_name} ego-lane candidates.")

        ordered = sorted(candidates, key=lambda c: abs(c.x_anchor - x_center))
        best = ordered[0]
        if abs(best.x_anchor - x_center) > max_ego_offset_px:
            return (
                "missing",
                None,
                f"Closest {side_name} candidate lane[{best.lane_index}] outside ego offset bound.",
            )
        if len(ordered) >= 2:
            runner_up = ordered[1]
            if abs(best.x_anchor - runner_up.x_anchor) < min_cand_sep_px:
                return (
                    "ambiguous",
                    None,
                    f"Competing {side_name} lanes {best.lane_index} and {runner_up.lane_index} "
                    f"too close at anchor ({abs(best.x_anchor - runner_up.x_anchor):.1f}px).",
                )
            # Check if runner-up crosses inside best in shared lower points
            best_by_y = {py: px for px, py in best.points if py >= lower_consistency_y}
            for rx, ry in runner_up.points:
                if ry in best_by_y:
                    bx = best_by_y[ry]
                    if (side_name == "left" and rx >= bx) or (side_name == "right" and rx <= bx):
                        return (
                            "ambiguous",
                            None,
                            f"Competing {side_name} lanes {best.lane_index} and {runner_up.lane_index} "
                            "cross in lower road region.",
                        )
        return ("matched", best, f"Selected {side_name} lane[{best.lane_index}].")

    left_status, left_best, left_note = _pick_side(left_candidates, "left", left_ambiguous_reasons)
    right_status, right_best, right_note = _pick_side(right_candidates, "right", right_ambiguous_reasons)

    if left_status == "ambiguous" or right_status == "ambiguous":
        return EgoLaneMatchResult(
            status="ambiguous",
            left_status=left_status,
            right_status=right_status,
            reason="; ".join(msg for msg in (left_note, right_note) if msg),
        )

    if left_best is not None and right_best is not None:
        anchor_width = right_best.x_anchor - left_best.x_anchor
        if anchor_width < min_lane_width_px or anchor_width > max_lane_width_px:
            return EgoLaneMatchResult(
                status="ambiguous",
                left_status="ambiguous",
                right_status="ambiguous",
                reason=(
                    f"Selected ego pair ({left_best.lane_index}, {right_best.lane_index}) "
                    f"anchor width {anchor_width:.1f}px outside plausible bounds."
                ),
            )
        left_by_y = {py: px for px, py in left_best.points}
        for rx, ry in right_best.points:
            if ry in left_by_y and rx <= left_by_y[ry] + 4.0:
                return EgoLaneMatchResult(
                    status="ambiguous",
                    left_status="ambiguous",
                    right_status="ambiguous",
                    reason=(
                        f"Selected ego lanes {left_best.lane_index} and {right_best.lane_index} "
                        "cross or collapse at shared y-samples."
                    ),
                )
        return EgoLaneMatchResult(
            status="matched",
            left_status="matched",
            right_status="matched",
            left_lane_index=left_best.lane_index,
            right_lane_index=right_best.lane_index,
            left_points=left_best.points,
            right_points=right_best.points,
            left_x_anchor=left_best.x_anchor,
            right_x_anchor=right_best.x_anchor,
            reason="Ego left and right ground-truth lanes matched cleanly.",
        )

    if left_best is not None:
        return EgoLaneMatchResult(
            status="partial_left",
            left_status="matched",
            right_status=right_status,
            left_lane_index=left_best.lane_index,
            left_points=left_best.points,
            left_x_anchor=left_best.x_anchor,
            reason=f"{left_note} {right_note}".strip(),
        )

    if right_best is not None:
        return EgoLaneMatchResult(
            status="partial_right",
            left_status=left_status,
            right_status="matched",
            right_lane_index=right_best.lane_index,
            right_points=right_best.points,
            right_x_anchor=right_best.x_anchor,
            reason=f"{left_note} {right_note}".strip(),
        )

    return EgoLaneMatchResult(
        status="no_ego_lanes",
        left_status=left_status,
        right_status=right_status,
        reason="No valid ego-lane boundaries identified in annotation.",
    )


def _evaluate_boundary_against_points(
    side: str,
    gt_points: Sequence[tuple[float, float]],
    straight: BoundaryEstimate | None,
    curved: CurvedBoundaryEstimate | None,
    tolerance_px: float,
) -> BoundaryEvalMetrics:
    """Compare predicted boundary (`straight` or `curved`) against GT `(x, y)` points."""
    if not gt_points:
        return BoundaryEvalMetrics(side=side, status="skipped_no_gt")
    if straight is None:
        return BoundaryEvalMetrics(side=side, status="skipped_no_prediction")

    y_range = _get_boundary_y_range(straight, curved)
    if y_range is None:
        return BoundaryEvalMetrics(side=side, status="skipped_no_prediction")

    pred_y_top, pred_y_bot = y_range
    overlap_pts = [(gx, gy) for gx, gy in gt_points if pred_y_top <= gy <= pred_y_bot]
    if not overlap_pts:
        return BoundaryEvalMetrics(side=side, status="skipped_no_y_overlap")

    ys = np.array([pt[1] for pt in overlap_pts], dtype=np.float64)
    gt_xs = np.array([pt[0] for pt in overlap_pts], dtype=np.float64)
    pred_xs = _eval_any_boundary_x(straight, curved, ys)
    if pred_xs is None:
        return BoundaryEvalMetrics(side=side, status="skipped_no_prediction")

    errors = np.abs(pred_xs - gt_xs)
    return BoundaryEvalMetrics(
        side=side,
        status="evaluated",
        points_evaluated=len(overlap_pts),
        mean_abs_error_px=float(np.mean(errors)),
        max_abs_error_px=float(np.max(errors)),
        within_tolerance_ratio=float(np.mean(errors <= tolerance_px)),
    )


def _parse_dimensions_hw(dim_str: str) -> tuple[int, int] | None:
    """Parse `'HxWxC'` string into `(height, width)` if present."""
    parts = dim_str.split("x")
    if len(parts) < 2:
        return None
    try:
        h = int(parts[0])
        w = int(parts[1])
    except ValueError:
        return None
    if h <= 0 or w <= 0:
        return None
    return (h, w)


def _write_adapter_report_csv(
    report_path: Path,
    outcomes: Sequence[TuSimpleFrameOutcome],
) -> Path:
    """Write Phase 6 TuSimple adapter summary CSV preserving metadata even on failures."""
    headers = [
        "frame_id",
        "raw_file",
        "split",
        "label_file",
        "line_number",
        "overall_status",
        "detection_method",
        "left_boundary_status",
        "right_boundary_status",
        "lane_center_status",
        "ego_match_status",
        "ego_left_lane_index",
        "ego_right_lane_index",
        "evaluation_status",
        "left_mean_err_px",
        "right_mean_err_px",
        "error_message",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        for item in outcomes:
            meta = item.metadata
            ego = item.ego_match
            writer.writerow([
                item.frame.frame_id,
                meta.get("raw_file", ""),
                meta.get("split", ""),
                meta.get("label_file", ""),
                meta.get("line_number", ""),
                item.record.overall_status,
                item.record.detection_method,
                item.record.left_boundary_status,
                item.record.right_boundary_status,
                item.record.lane_center_status,
                ego.status if ego is not None else "",
                ego.left_lane_index if ego is not None and ego.left_lane_index is not None else "",
                ego.right_lane_index if ego is not None and ego.right_lane_index is not None else "",
                item.evaluation_status,
                (
                    f"{item.left_eval.mean_abs_error_px:.3f}"
                    if item.left_eval is not None and item.left_eval.mean_abs_error_px is not None
                    else ""
                ),
                (
                    f"{item.right_eval.mean_abs_error_px:.3f}"
                    if item.right_eval is not None and item.right_eval.mean_abs_error_px is not None
                    else ""
                ),
                item.record.error_message,
            ])
    return report_path


def run_tusimple_frames(
    frames: Sequence[DatasetFrame],
    output_dir: str | Path | None = None,
    config: FullPipelineConfig | None = None,
    ego_config: EgoLaneMatchConfig | None = None,
    save_outputs: bool = False,
    tolerance_px: float = 20.0,
) -> dict[str, Any]:
    """Run prepared TuSimple `DatasetFrame`s through `full_lane_pipeline.run_dataset_frames`.

    Preserves each frame's original `DatasetFrame.metadata` in both
    `summary["artifacts"][i]["metadata"]` and `summary["outcomes"][i].metadata`,
    including when `process_frame()` fails and returns an empty artifacts dict.
    """
    if isinstance(tolerance_px, bool) or tolerance_px <= 0.0 or not math.isfinite(tolerance_px):
        raise ValueError(f"tolerance_px must be > 0, got {tolerance_px!r}.")

    frame_list = list(frames)
    if not frame_list:
        raise ValueError("Input TuSimple frame sequence is empty.")

    # Guard against caller-supplied duplicate frame_ids before invoking Phase 5
    seen_ids: set[str] = set()
    for idx, frm in enumerate(frame_list):
        if not isinstance(frm, DatasetFrame):
            raise TypeError(f"Expected DatasetFrame at index {idx}, got {type(frm).__name__}.")
        fid_key = frm.frame_id.lower()
        if fid_key in seen_ids:
            raise ValueError(f"Duplicate DatasetFrame.frame_id detected: '{frm.frame_id}'.")
        seen_ids.add(fid_key)

    ego_cfg = (ego_config or EgoLaneMatchConfig()).validated()
    resolved_out = (
        Path(output_dir).resolve()
        if output_dir is not None
        else DEFAULT_TUSIMPLE_OUTPUT_DIR.resolve()
    )

    pipeline_summary = run_dataset_frames(
        frames=frame_list,
        output_dir=resolved_out,
        config=config,
        save_outputs=save_outputs,
    )

    records: list[FullPipelineRecord] = pipeline_summary["records"]
    raw_artifacts: list[dict[str, Any]] = pipeline_summary["artifacts"]
    preserved_artifacts: list[dict[str, Any]] = []
    outcomes: list[TuSimpleFrameOutcome] = []

    for frm, rec, art in zip(frame_list, records, raw_artifacts):
        preserved_meta = copy.deepcopy(frm.metadata)
        art_with_meta = dict(art)
        # process_frame returns {} on error; ensure metadata is still preserved for every frame
        if "metadata" not in art_with_meta:
            art_with_meta["metadata"] = preserved_meta
        preserved_artifacts.append(art_with_meta)

        if rec.overall_status != "success":
            outcomes.append(
                TuSimpleFrameOutcome(
                    frame=frm,
                    record=rec,
                    artifacts=art_with_meta,
                    metadata=preserved_meta,
                    ego_match=None,
                    evaluation_status="skipped_failed_frame",
                )
            )
            continue

        hw: tuple[int, int] | None = None
        if "edges" in art_with_meta and isinstance(art_with_meta["edges"], np.ndarray):
            hw = (int(art_with_meta["edges"].shape[0]), int(art_with_meta["edges"].shape[1]))
        elif frm.image is not None:
            hw = (int(frm.image.shape[0]), int(frm.image.shape[1]))
        else:
            hw = _parse_dimensions_hw(rec.input_dimensions)

        h_samples = preserved_meta.get("h_samples")
        lanes = preserved_meta.get("lanes")
        if hw is None or not isinstance(h_samples, Sequence) or not isinstance(lanes, Sequence):
            outcomes.append(
                TuSimpleFrameOutcome(
                    frame=frm,
                    record=rec,
                    artifacts=art_with_meta,
                    metadata=preserved_meta,
                    ego_match=None,
                    evaluation_status="skipped_missing_annotations",
                )
            )
            continue

        ego_match = select_ego_lane_boundaries(h_samples, lanes, hw, config=ego_cfg)
        if ego_match.status == "ambiguous":
            outcomes.append(
                TuSimpleFrameOutcome(
                    frame=frm,
                    record=rec,
                    artifacts=art_with_meta,
                    metadata=preserved_meta,
                    ego_match=ego_match,
                    evaluation_status="skipped_ambiguous_gt",
                )
            )
            continue
        if ego_match.status == "no_ego_lanes":
            outcomes.append(
                TuSimpleFrameOutcome(
                    frame=frm,
                    record=rec,
                    artifacts=art_with_meta,
                    metadata=preserved_meta,
                    ego_match=ego_match,
                    evaluation_status="skipped_no_gt_ego",
                )
            )
            continue

        left_eval = _evaluate_boundary_against_points(
            "left",
            ego_match.left_points,
            art_with_meta.get("left_straight"),
            art_with_meta.get("left_curved"),
            tolerance_px=tolerance_px,
        )
        right_eval = _evaluate_boundary_against_points(
            "right",
            ego_match.right_points,
            art_with_meta.get("right_straight"),
            art_with_meta.get("right_curved"),
            tolerance_px=tolerance_px,
        )
        eval_status = (
            "evaluated"
            if left_eval.status == "evaluated" or right_eval.status == "evaluated"
            else "skipped_no_prediction"
        )
        outcomes.append(
            TuSimpleFrameOutcome(
                frame=frm,
                record=rec,
                artifacts=art_with_meta,
                metadata=preserved_meta,
                ego_match=ego_match,
                left_eval=left_eval,
                right_eval=right_eval,
                evaluation_status=eval_status,
            )
        )

    pipeline_summary["artifacts"] = preserved_artifacts
    pipeline_summary["outcomes"] = outcomes

    adapter_report_path: Path | None = None
    if save_outputs:
        adapter_report_path = _write_adapter_report_csv(
            resolved_out / "tusimple_adapter_report.csv",
            outcomes,
        )
    pipeline_summary["adapter_report_path"] = adapter_report_path
    return pipeline_summary


def run_tusimple_dataset(
    dataset_root: str | Path,
    label_files: Sequence[str | Path] | None = None,
    output_dir: str | Path | None = None,
    config: FullPipelineConfig | None = None,
    ego_config: EgoLaneMatchConfig | None = None,
    max_frames: int | None = None,
    preload_images: bool = False,
    deduplicate: bool = True,
    strict: bool = False,
    save_outputs: bool = True,
    tolerance_px: float = 20.0,
) -> dict[str, Any]:
    """Load TuSimple annotations + images and execute the Phase 5 lane pipeline."""
    load_result = load_tusimple_samples(
        dataset_root=dataset_root,
        label_files=label_files,
        max_frames=max_frames,
        deduplicate=deduplicate,
        strict=strict,
    )
    if not load_result.samples:
        raise ValueError(
            f"No valid TuSimple samples found under '{load_result.dataset_root}' "
            f"(issues={len(load_result.issues)})."
        )

    frames = samples_to_dataset_frames(load_result.samples, preload_image=preload_images)
    summary = run_tusimple_frames(
        frames=frames,
        output_dir=output_dir,
        config=config,
        ego_config=ego_config,
        save_outputs=save_outputs,
        tolerance_px=tolerance_px,
    )
    summary["load_result"] = load_result
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 6 TuSimple adapter runs."""
    parser = argparse.ArgumentParser(
        description="Run Phase 6 TuSimple adapter on a local TuSimple-structured folder."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to TuSimple dataset root containing train_set/test_set and label .json files.",
    )
    parser.add_argument(
        "--label-file",
        action="append",
        dest="label_files",
        default=None,
        help="Optional relative/absolute path to a specific TuSimple .json label file (repeatable).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_TUSIMPLE_OUTPUT_DIR,
        help=f"Output root directory (default: {DEFAULT_TUSIMPLE_OUTPUT_DIR}).",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--preload-images", action="store_true")
    parser.add_argument("--no-deduplicate", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--no-save-outputs", action="store_true")
    parser.add_argument("--tolerance-px", type=float, default=20.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 when all frames succeed, 1 on errors."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_tusimple_dataset(
            dataset_root=args.dataset_root,
            label_files=args.label_files,
            output_dir=args.output,
            max_frames=args.max_frames,
            preload_images=args.preload_images,
            deduplicate=not args.no_deduplicate,
            strict=args.strict,
            save_outputs=not args.no_save_outputs,
            tolerance_px=args.tolerance_px,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("===== PHASE 6 TUSIMPLE ADAPTER SUMMARY =====")
    print(f"Total frames     : {summary['total']}")
    print(f"Succeeded        : {summary['succeeded']}")
    print(f"Failed           : {summary['failed']}")
    print(f"Output dir       : {summary['output_dir']}")
    print(f"Adapter report   : {summary['adapter_report_path']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
