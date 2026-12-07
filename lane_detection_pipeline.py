"""Modular Hough Transform and lane boundary estimation pipeline (Phase 4).

Connects Phase 2 edge outputs (`outputs/preprocessing/edges/`), Phase 3 ROI
masked edges (`outputs/roi/masked_edges/`), and original images (`images/`) to:
1. Validate ROI coverage visually against original images (`roi_debug/`)
2. Detect probabilistic Hough line segments (`cv2.HoughLinesP`)
3. Filter and separate left/right lane candidates by slope, orientation,
   length, and road-region position
4. Estimate straight lane boundaries and lane centre where justified, while
   detecting and honestly reporting curved-road Hough limitations
5. Save diagnostic overlays and `lane_detection_report.csv`
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from preprocessing_pipeline import (
    SUPPORTED_EXTENSIONS,
    build_output_stems,
    collect_input_files,
    format_dimensions,
    load_image,
    save_stage_image,
)
from roi_pipeline import (
    DEFAULT_ROI_POLYGON,
    load_edge_image,
    parse_polygon_string,
    resolve_polygon_vertices,
    validate_normalized_polygon,
)

DEFAULT_HOUGH_RHO: float = 1.0
DEFAULT_HOUGH_THETA: float = math.pi / 180.0
DEFAULT_HOUGH_THRESHOLD: int = 40
DEFAULT_HOUGH_MIN_LINE_LENGTH: float = 40.0
DEFAULT_HOUGH_MAX_LINE_GAP: float = 20.0

DEFAULT_MIN_ANGLE_DEG: float = 20.0
DEFAULT_MAX_ANGLE_DEG: float = 82.0
DEFAULT_MIN_SEGMENT_LENGTH: float = 40.0
DEFAULT_MIN_TOTAL_SIDE_LENGTH: float = 60.0
DEFAULT_MAX_LINE_FIT_RESIDUAL_PX: float = 14.0
DEFAULT_MAX_ANGLE_SPREAD_DEG: float = 16.0
DEFAULT_MIN_INLIER_LENGTH_RATIO: float = 0.60
DEFAULT_MIN_LANE_WIDTH_RATIO: float = 0.15


@dataclass(frozen=True)
class HoughConfig:
    """Validated parameters for cv2.HoughLinesP."""

    rho: float = DEFAULT_HOUGH_RHO
    theta: float = DEFAULT_HOUGH_THETA
    threshold: int = DEFAULT_HOUGH_THRESHOLD
    min_line_length: float = DEFAULT_HOUGH_MIN_LINE_LENGTH
    max_line_gap: float = DEFAULT_HOUGH_MAX_LINE_GAP

    def validated(self) -> "HoughConfig":
        """Validate and return normalized HoughConfig."""
        return validate_hough_config(self)


@dataclass(frozen=True)
class LaneDetectionConfig:
    """Configurable filtering, geometric validation, and estimation settings."""

    hough: HoughConfig = HoughConfig()
    normalized_polygon: tuple[tuple[float, float], ...] = DEFAULT_ROI_POLYGON
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG
    max_angle_deg: float = DEFAULT_MAX_ANGLE_DEG
    min_segment_length: float = DEFAULT_MIN_SEGMENT_LENGTH
    min_total_side_length: float = DEFAULT_MIN_TOTAL_SIDE_LENGTH
    max_line_fit_residual_px: float = DEFAULT_MAX_LINE_FIT_RESIDUAL_PX
    max_angle_spread_deg: float = DEFAULT_MAX_ANGLE_SPREAD_DEG
    min_inlier_length_ratio: float = DEFAULT_MIN_INLIER_LENGTH_RATIO
    min_lane_width_ratio: float = DEFAULT_MIN_LANE_WIDTH_RATIO

    def validated(self) -> "LaneDetectionConfig":
        """Validate all nested Hough, ROI, and geometric parameters."""
        return validate_lane_config(self)


@dataclass(frozen=True)
class LaneDirectories:
    """Output directory layout for Phase 4 lane detection."""

    base_dir: Path
    roi_debug_dir: Path
    hough_segments_dir: Path
    lane_overlays_dir: Path
    report_path: Path


@dataclass(frozen=True)
class SegmentInfo:
    """Geometric properties of a single Hough line segment in image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    length: float
    slope: float
    angle_deg: float
    x_mid: float
    y_mid: float
    side: str  # "left", "right", or "rejected"
    reject_reason: str = ""


@dataclass(frozen=True)
class BoundaryEstimate:
    """Estimated straight boundary or explicit detection/limitation status."""

    status: str  # "detected", "not_detected", or "curved_not_fitted"
    line: tuple[int, int, int, int] | None  # (x_bottom, y_bottom, x_top, y_top)
    x_bottom: float | None = None
    x_top: float | None = None
    mean_residual_px: float | None = None
    max_residual_px: float | None = None
    angle_spread_deg: float | None = None
    note: str = ""


@dataclass(frozen=True)
class LaneDetectionRecord:
    """Execution summary record for one processed image."""

    filename: str
    input_dimensions: str
    hough_segments_count: int
    left_boundary_status: str
    right_boundary_status: str
    lane_center_status: str
    processing_status: str
    error_message: str
    roi_debug_path: str = ""
    hough_segments_path: str = ""
    lane_overlay_path: str = ""
    notes: str = ""


def _is_real_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def validate_hough_config(config: HoughConfig) -> HoughConfig:
    """Validate HoughLinesP numeric parameters."""
    if not _is_real_number(config.rho) or float(config.rho) <= 0.0:
        raise ValueError(f"Hough rho must be > 0, got {config.rho!r}.")
    if not _is_real_number(config.theta) or float(config.theta) <= 0.0:
        raise ValueError(f"Hough theta must be > 0, got {config.theta!r}.")
    if not _is_real_int(config.threshold) or int(config.threshold) <= 0:
        raise ValueError(f"Hough threshold must be a positive integer, got {config.threshold!r}.")
    if not _is_real_number(config.min_line_length) or float(config.min_line_length) <= 0.0:
        raise ValueError(f"Hough min_line_length must be > 0, got {config.min_line_length!r}.")
    if not _is_real_number(config.max_line_gap) or float(config.max_line_gap) < 0.0:
        raise ValueError(f"Hough max_line_gap must be >= 0, got {config.max_line_gap!r}.")

    return HoughConfig(
        rho=float(config.rho),
        theta=float(config.theta),
        threshold=int(config.threshold),
        min_line_length=float(config.min_line_length),
        max_line_gap=float(config.max_line_gap),
    )


def validate_lane_config(config: LaneDetectionConfig) -> LaneDetectionConfig:
    """Validate full LaneDetectionConfig."""
    hough = validate_hough_config(config.hough)
    polygon = validate_normalized_polygon(config.normalized_polygon)

    if not _is_real_number(config.min_angle_deg) or not _is_real_number(config.max_angle_deg):
        raise ValueError("min_angle_deg and max_angle_deg must be finite numbers.")
    min_ang = float(config.min_angle_deg)
    max_ang = float(config.max_angle_deg)
    if not (0.0 < min_ang < max_ang < 90.0):
        raise ValueError(
            f"Require 0 < min_angle_deg < max_angle_deg < 90, got ({min_ang}, {max_ang})."
        )

    if not _is_real_number(config.min_segment_length) or float(config.min_segment_length) < 0.0:
        raise ValueError(f"min_segment_length must be >= 0, got {config.min_segment_length!r}.")
    if not _is_real_number(config.min_total_side_length) or float(config.min_total_side_length) <= 0.0:
        raise ValueError(
            f"min_total_side_length must be > 0, got {config.min_total_side_length!r}."
        )
    if (
        not _is_real_number(config.max_line_fit_residual_px)
        or float(config.max_line_fit_residual_px) <= 0.0
    ):
        raise ValueError(
            f"max_line_fit_residual_px must be > 0, got {config.max_line_fit_residual_px!r}."
        )
    if (
        not _is_real_number(config.max_angle_spread_deg)
        or float(config.max_angle_spread_deg) <= 0.0
    ):
        raise ValueError(
            f"max_angle_spread_deg must be > 0, got {config.max_angle_spread_deg!r}."
        )
    if (
        not _is_real_number(config.min_inlier_length_ratio)
        or not (0.0 < float(config.min_inlier_length_ratio) <= 1.0)
    ):
        raise ValueError(
            f"min_inlier_length_ratio must be in (0, 1], got {config.min_inlier_length_ratio!r}."
        )
    if (
        not _is_real_number(config.min_lane_width_ratio)
        or not (0.0 < float(config.min_lane_width_ratio) < 1.0)
    ):
        raise ValueError(
            f"min_lane_width_ratio must be in (0, 1), got {config.min_lane_width_ratio!r}."
        )

    return LaneDetectionConfig(
        hough=hough,
        normalized_polygon=polygon,
        min_angle_deg=min_ang,
        max_angle_deg=max_ang,
        min_segment_length=float(config.min_segment_length),
        min_total_side_length=float(config.min_total_side_length),
        max_line_fit_residual_px=float(config.max_line_fit_residual_px),
        max_angle_spread_deg=float(config.max_angle_spread_deg),
        min_inlier_length_ratio=float(config.min_inlier_length_ratio),
        min_lane_width_ratio=float(config.min_lane_width_ratio),
    )


def prepare_lane_directories(output_dir: str | Path) -> LaneDirectories:
    """Create Phase 4 output directories and return resolved LaneDirectories."""
    base_dir = Path(output_dir).resolve()
    roi_debug_dir = base_dir / "roi_debug"
    hough_segments_dir = base_dir / "hough_segments"
    lane_overlays_dir = base_dir / "lane_overlays"
    report_path = base_dir / "lane_detection_report.csv"

    try:
        for directory in (base_dir, roi_debug_dir, hough_segments_dir, lane_overlays_dir):
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create lane detection directories under '{base_dir}': {exc}") from exc

    return LaneDirectories(
        base_dir=base_dir,
        roi_debug_dir=roi_debug_dir,
        hough_segments_dir=hough_segments_dir,
        lane_overlays_dir=lane_overlays_dir,
        report_path=report_path,
    )


def strip_pipeline_suffix(stem: str) -> str:
    """Strip '_masked_edges' or '_edges' suffix to match original image stem."""
    lowered = stem.lower()
    for suffix in ("_masked_edges", "_edges"):
        if lowered.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


def build_image_lookup(images_dir: str | Path) -> dict[str, Path]:
    """Index original images in `images_dir` by case-insensitive stem."""
    directory = Path(images_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Original images directory does not exist: '{directory}'.")
    if not directory.is_dir():
        raise ValueError(f"Original images path is not a directory: '{directory}'.")

    lookup: dict[str, Path] = {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            lookup.setdefault(path.stem.lower(), path)
    return lookup


def detect_hough_segments(masked_edges: np.ndarray, config: HoughConfig) -> np.ndarray:
    """Run cv2.HoughLinesP on a 2D uint8 masked edge image and return an (N, 4) int32 array."""
    if not isinstance(masked_edges, np.ndarray) or masked_edges.size == 0:
        raise ValueError("Masked edge image array is empty or invalid.")
    if masked_edges.ndim != 2:
        raise ValueError(f"Expected 2D masked edge image, got shape {masked_edges.shape}.")
    if masked_edges.dtype != np.uint8:
        raise ValueError(f"Expected uint8 masked edge image, got dtype {masked_edges.dtype}.")

    validated = validate_hough_config(config)
    if cv2.countNonZero(masked_edges) == 0:
        return np.empty((0, 4), dtype=np.int32)

    raw_lines = cv2.HoughLinesP(
        masked_edges,
        rho=validated.rho,
        theta=validated.theta,
        threshold=validated.threshold,
        minLineLength=validated.min_line_length,
        maxLineGap=validated.max_line_gap,
    )
    if raw_lines is None:
        return np.empty((0, 4), dtype=np.int32)

    return np.asarray(raw_lines, dtype=np.int32).reshape(-1, 4)


def filter_and_classify_segments(
    segments: np.ndarray,
    image_shape: tuple[int, int],
    config: LaneDetectionConfig,
) -> tuple[list[SegmentInfo], list[SegmentInfo], list[SegmentInfo]]:
    """Filter Hough segments and separate left vs right lane candidates.

    In image coordinates (y increases downward):
    - Left boundary goes from bottom-left to top-center -> negative slope (dy/dx < 0)
    - Right boundary goes from top-center to bottom-right -> positive slope (dy/dx > 0)
    """
    height, width = image_shape
    validated = config.validated()
    poly_pts = resolve_polygon_vertices(width, height, validated.normalized_polygon)[0]
    poly_contour = poly_pts.reshape(-1, 1, 2).astype(np.float32)

    left_segments: list[SegmentInfo] = []
    right_segments: list[SegmentInfo] = []
    rejected_segments: list[SegmentInfo] = []

    for row in segments:
        x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        x_mid = 0.5 * (x1 + x2)
        y_mid = 0.5 * (y1 + y2)

        if length < validated.min_segment_length:
            rejected_segments.append(
                SegmentInfo(x1, y1, x2, y2, length, 0.0, 0.0, x_mid, y_mid, "rejected", "short segment")
            )
            continue

        if dx == 0:
            rejected_segments.append(
                SegmentInfo(x1, y1, x2, y2, length, math.inf, 90.0, x_mid, y_mid, "rejected", "vertical line")
            )
            continue

        slope = dy / dx
        abs_angle_deg = abs(math.degrees(math.atan2(dy, dx)))
        if abs_angle_deg > 90.0:
            abs_angle_deg = 180.0 - abs_angle_deg

        if abs_angle_deg < validated.min_angle_deg:
            rejected_segments.append(
                SegmentInfo(
                    x1, y1, x2, y2, length, slope, abs_angle_deg, x_mid, y_mid, "rejected", "horizontal noise"
                )
            )
            continue

        if abs_angle_deg > validated.max_angle_deg:
            rejected_segments.append(
                SegmentInfo(
                    x1, y1, x2, y2, length, slope, abs_angle_deg, x_mid, y_mid, "rejected", "near-vertical line"
                )
            )
            continue

        # Check midpoint lies inside (or within 2px of) the configured ROI polygon
        in_roi = cv2.pointPolygonTest(poly_contour, (float(x_mid), float(y_mid)), True) >= -2.0
        if not in_roi:
            rejected_segments.append(
                SegmentInfo(
                    x1, y1, x2, y2, length, slope, abs_angle_deg, x_mid, y_mid, "rejected", "outside ROI"
                )
            )
            continue

        # Project segment to bottom edge (y = height - 1) for position sanity check
        x_bottom = x1 + ((height - 1) - y1) / slope
        signed_angle = math.degrees(math.atan(slope))

        if slope < 0.0 and x_mid < width * 0.52 and x_bottom < width * 0.55:
            left_segments.append(
                SegmentInfo(x1, y1, x2, y2, length, slope, signed_angle, x_mid, y_mid, "left")
            )
        elif slope > 0.0 and x_mid > width * 0.48 and x_bottom > width * 0.45:
            right_segments.append(
                SegmentInfo(x1, y1, x2, y2, length, slope, signed_angle, x_mid, y_mid, "right")
            )
        else:
            rejected_segments.append(
                SegmentInfo(
                    x1,
                    y1,
                    x2,
                    y2,
                    length,
                    slope,
                    signed_angle,
                    x_mid,
                    y_mid,
                    "rejected",
                    "inconsistent side/slope",
                )
            )

    return left_segments, right_segments, rejected_segments


def _point_to_line_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Compute perpendicular Euclidean distance from point (px, py) to infinite line (x1, y1)-(x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    denom = math.hypot(dx, dy)
    if denom <= 1e-9:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom


def _find_dominant_collinear_cluster(
    segments: Sequence[SegmentInfo],
    max_perp_dist_px: float = 14.0,
    max_angle_diff_deg: float = 10.0,
) -> list[SegmentInfo]:
    """Find the largest-length collinear cluster of segments sharing one straight line."""
    best_cluster: list[SegmentInfo] = []
    best_length = -1.0

    for seed in segments:
        cluster: list[SegmentInfo] = []
        cluster_length = 0.0
        for cand in segments:
            if abs(cand.angle_deg - seed.angle_deg) > max_angle_diff_deg:
                continue
            d1 = _point_to_line_distance(cand.x1, cand.y1, seed.x1, seed.y1, seed.x2, seed.y2)
            d2 = _point_to_line_distance(cand.x2, cand.y2, seed.x1, seed.y1, seed.x2, seed.y2)
            if max(d1, d2) <= max_perp_dist_px:
                cluster.append(cand)
                cluster_length += cand.length
        if cluster_length > best_length:
            best_length = cluster_length
            best_cluster = cluster

    return best_cluster


def _weighted_linear_fit_x_vs_y(
    segments: Sequence[SegmentInfo],
) -> tuple[float, float, float, float]:
    """Fit x = a * y + b weighted by segment length and compute perpendicular residuals.

    Returns (a, b, mean_perp_residual_px, max_perp_residual_px).
    """
    ys: list[float] = []
    xs: list[float] = []
    weights: list[float] = []

    for seg in segments:
        xs.extend((float(seg.x1), float(seg.x2)))
        ys.extend((float(seg.y1), float(seg.y2)))
        weights.extend((seg.length, seg.length))

    y_arr = np.array(ys, dtype=np.float64)
    x_arr = np.array(xs, dtype=np.float64)
    w_arr = np.array(weights, dtype=np.float64)

    w_sum = float(np.sum(w_arr))
    y_mean = float(np.sum(w_arr * y_arr) / w_sum)
    x_mean = float(np.sum(w_arr * x_arr) / w_sum)

    dy = y_arr - y_mean
    denom = float(np.sum(w_arr * dy * dy))
    if denom <= 1e-9:
        raise ValueError("Candidate segments have insufficient vertical span for linear fit.")

    a = float(np.sum(w_arr * dy * (x_arr - x_mean)) / denom)
    b = x_mean - a * y_mean

    # Perpendicular distance from (x, y) to x - a*y - b = 0
    norm = math.hypot(1.0, a)
    perp_dists = np.abs(x_arr - (a * y_arr + b)) / norm
    mean_res = float(np.sum(w_arr * perp_dists) / w_sum)
    max_res = float(np.max(perp_dists))
    return a, b, mean_res, max_res


def estimate_boundary_line(
    segments: Sequence[SegmentInfo],
    image_shape: tuple[int, int],
    config: LaneDetectionConfig,
    side_label: str,
) -> BoundaryEstimate:
    """Estimate one straight lane boundary, or report non-detection / curvature."""
    height, width = image_shape
    if not segments:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            note=f"No valid {side_label} Hough candidates found.",
        )

    total_length = sum(seg.length for seg in segments)
    if total_length < config.min_total_side_length:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            note=(
                f"Insufficient combined {side_label} length "
                f"({total_length:.1f}px < {config.min_total_side_length:.1f}px)."
            ),
        )

    inlier_segments = _find_dominant_collinear_cluster(
        segments,
        max_perp_dist_px=config.max_line_fit_residual_px,
        max_angle_diff_deg=min(12.0, config.max_angle_spread_deg),
    )
    inlier_length = sum(seg.length for seg in inlier_segments)
    inlier_ratio = inlier_length / total_length if total_length > 0 else 0.0

    # If no single straight consensus captures enough of the side's segments, the road
    # boundary is curving or split across conflicting structures — do not fabricate a chord.
    if not inlier_segments or inlier_ratio < config.min_inlier_length_ratio:
        all_angles = [seg.angle_deg for seg in segments]
        full_spread = max(all_angles) - min(all_angles)
        return BoundaryEstimate(
            status="curved_not_fitted",
            line=None,
            angle_spread_deg=full_spread,
            note=(
                f"Curved/diverging {side_label} segments detected "
                f"(straight_consensus={inlier_ratio:.0%}, angle_spread={full_spread:.1f}deg); "
                "straight Hough line omitted to avoid misleading fit."
            ),
        )

    angles = [seg.angle_deg for seg in inlier_segments]
    angle_spread = max(angles) - min(angles)

    try:
        a, b, mean_res, max_res = _weighted_linear_fit_x_vs_y(inlier_segments)
    except ValueError as exc:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            angle_spread_deg=angle_spread,
            note=str(exc),
        )

    # Reject if even the dominant cluster exhibits strong curvature
    if max_res > config.max_line_fit_residual_px or angle_spread > config.max_angle_spread_deg:
        return BoundaryEstimate(
            status="curved_not_fitted",
            line=None,
            mean_residual_px=mean_res,
            max_residual_px=max_res,
            angle_spread_deg=angle_spread,
            note=(
                f"Curved/non-collinear {side_label} segments detected "
                f"(max_residual={max_res:.1f}px, angle_spread={angle_spread:.1f}deg); "
                "straight Hough line omitted to avoid misleading fit."
            ),
        )

    # Verify fitted slope orientation still matches expected side
    if abs(a) < 1e-6:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            mean_residual_px=mean_res,
            max_residual_px=max_res,
            angle_spread_deg=angle_spread,
            note=f"Fitted {side_label} line is near-vertical.",
        )
    fitted_slope = 1.0 / a
    if side_label == "left" and fitted_slope >= 0.0:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            note="Fitted left boundary slope is non-negative.",
        )
    if side_label == "right" and fitted_slope <= 0.0:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            note="Fitted right boundary slope is non-positive.",
        )

    # Extrapolate only within the justified straight visible road region inside ROI
    roi_y_top_ratio = min(y_norm for _, y_norm in config.normalized_polygon)
    roi_y_top = int(round(roi_y_top_ratio * (height - 1)))
    observed_y_top = min(min(seg.y1, seg.y2) for seg in inlier_segments)
    y_top = max(roi_y_top, observed_y_top)
    y_bottom = height - 1

    if y_bottom - y_top < 20:
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            note=f"Visible {side_label} vertical span ({y_bottom - y_top}px) too short.",
        )

    x_bottom = a * y_bottom + b
    x_top = a * y_top + b

    # Guard against wild extrapolations far outside the image frame
    if not (-width <= x_bottom <= 2 * width and -width <= x_top <= 2 * width):
        return BoundaryEstimate(
            status="not_detected",
            line=None,
            mean_residual_px=mean_res,
            max_residual_px=max_res,
            angle_spread_deg=angle_spread,
            note=f"Extrapolated {side_label} boundary out of plausible horizontal bounds.",
        )

    return BoundaryEstimate(
        status="detected",
        line=(int(round(x_bottom)), y_bottom, int(round(x_top)), y_top),
        x_bottom=x_bottom,
        x_top=x_top,
        mean_residual_px=mean_res,
        max_residual_px=max_res,
        angle_spread_deg=angle_spread,
        note=(
            f"Straight boundary estimated (consensus={inlier_ratio:.0%}, "
            f"mean_res={mean_res:.1f}px)."
        ),
    )


def _interpolate_x_at_y(line: tuple[int, int, int, int], y: float) -> float:
    x_bot, y_bot, x_top, y_top = line
    if y_bot == y_top:
        return float(x_bot)
    t = (y - y_top) / (y_bot - y_top)
    return float(x_top + t * (x_bot - x_top))


def estimate_lane_center(
    left: BoundaryEstimate,
    right: BoundaryEstimate,
    image_shape: tuple[int, int],
    config: LaneDetectionConfig,
) -> tuple[str, tuple[int, int, int, int] | None, int | None, str]:
    """Compute lane centre line when both straight boundaries are validly separated."""
    height, width = image_shape

    if left.status == "curved_not_fitted" or right.status == "curved_not_fitted":
        return (
            "not_estimated_curved",
            None,
            None,
            "Lane centre not estimated because road boundary curvature exceeds straight-line tolerance.",
        )

    if left.status != "detected" or right.status != "detected":
        return (
            "not_estimated_missing_boundary",
            None,
            None,
            "Both left and right boundaries are required to estimate lane centre.",
        )

    assert left.x_bottom is not None and left.x_top is not None and left.line is not None
    assert right.x_bottom is not None and right.x_top is not None and right.line is not None

    y_bottom = height - 1
    y_top_shared = max(left.line[3], right.line[3])
    left_x_top_shared = _interpolate_x_at_y(left.line, y_top_shared)
    right_x_top_shared = _interpolate_x_at_y(right.line, y_top_shared)

    lane_width_bottom = right.x_bottom - left.x_bottom
    min_width_px = config.min_lane_width_ratio * width
    if lane_width_bottom < min_width_px or right_x_top_shared < left_x_top_shared - 10.0:
        return (
            "rejected_invalid_geometry",
            None,
            None,
            (
                f"Invalid lane geometry between left and right estimates "
                f"(bottom_width={lane_width_bottom:.1f}px < {min_width_px:.1f}px)."
            ),
        )

    x_center_bottom = int(round(0.5 * (left.x_bottom + right.x_bottom)))
    x_center_top = int(round(0.5 * (left_x_top_shared + right_x_top_shared)))

    return (
        "estimated",
        (x_center_bottom, y_bottom, x_center_top, int(y_top_shared)),
        x_center_bottom,
        "Lane centre estimated from both straight boundaries.",
    )


def render_roi_debug_image(
    original_bgr: np.ndarray,
    normalized_polygon: Sequence[Sequence[float]],
) -> np.ndarray:
    """Draw translucent ROI polygon and vertices over the original BGR image."""
    height, width = original_bgr.shape[:2]
    poly_pts = resolve_polygon_vertices(width, height, normalized_polygon)

    overlay = original_bgr.copy()
    cv2.fillPoly(overlay, poly_pts, (0, 200, 0))
    vis = cv2.addWeighted(overlay, 0.22, original_bgr, 0.78, 0.0)
    cv2.polylines(vis, poly_pts, isClosed=True, color=(0, 255, 0), thickness=3)

    for idx, (px, py) in enumerate(poly_pts[0]):
        cv2.circle(vis, (int(px), int(py)), 6, (0, 255, 255), -1)
        label_y = max(20, int(py) - 10)
        label_x = min(width - 95, max(5, int(px) + 6))
        cv2.putText(
            vis,
            f"V{idx}({px},{py})",
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def render_hough_segments_image(
    original_bgr: np.ndarray,
    left_segments: Sequence[SegmentInfo],
    right_segments: Sequence[SegmentInfo],
    rejected_segments: Sequence[SegmentInfo],
) -> np.ndarray:
    """Draw raw Hough segments color-coded by filtering outcome."""
    vis = original_bgr.copy()
    for seg in rejected_segments:
        cv2.line(vis, (seg.x1, seg.y1), (seg.x2, seg.y2), (0, 180, 255), 2)  # orange/rejected
    for seg in left_segments:
        cv2.line(vis, (seg.x1, seg.y1), (seg.x2, seg.y2), (255, 220, 0), 3)  # cyan/left
    for seg in right_segments:
        cv2.line(vis, (seg.x1, seg.y1), (seg.x2, seg.y2), (0, 255, 0), 3)    # green/right

    cv2.rectangle(vis, (10, 10), (470, 88), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"Left accepted: {len(left_segments)} | Right accepted: {len(right_segments)}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        vis,
        f"Rejected (angle/length/pos): {len(rejected_segments)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 200, 255),
        1,
    )
    return vis


def render_lane_overlay_image(
    original_bgr: np.ndarray,
    left: BoundaryEstimate,
    right: BoundaryEstimate,
    center_status: str,
    center_line: tuple[int, int, int, int] | None,
    center_x_bottom: int | None,
) -> np.ndarray:
    """Draw final estimated left/right boundaries, lane centre, and status banner."""
    vis = original_bgr.copy()
    height, width = vis.shape[:2]

    for line_tuple, color, thickness in (
        (left.line, (0, 255, 0), 6),
        (right.line, (0, 255, 0), 6),
    ):
        if line_tuple is not None:
            ok, p1, p2 = cv2.clipLine(
                (0, 0, width, height),
                (line_tuple[0], line_tuple[1]),
                (line_tuple[2], line_tuple[3]),
            )
            if ok:
                cv2.line(vis, p1, p2, color, thickness)

    if center_line is not None:
        ok, p1, p2 = cv2.clipLine(
            (0, 0, width, height),
            (center_line[0], center_line[1]),
            (center_line[2], center_line[3]),
        )
        if ok:
            cv2.line(vis, p1, p2, (255, 0, 255), 4)
            cv2.circle(vis, (p1[0], min(height - 6, p1[1] - 4)), 8, (255, 0, 255), -1)

    cv2.rectangle(vis, (10, 10), (min(width - 10, 620), 110), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"Left: {left.status} | Right: {right.status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    center_msg = (
        f"Lane center: {center_x_bottom}px (img mid: {width // 2}px)"
        if center_x_bottom is not None
        else f"Lane center: {center_status}"
    )
    cv2.putText(
        vis,
        center_msg,
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 180, 255),
        2,
    )
    if "curved_not_fitted" in (left.status, right.status):
        cv2.putText(
            vis,
            "Limitation: Curved road - straight Hough line omitted",
            (20, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 215, 255),
            1,
        )
    return vis


def process_single_lane_image(
    masked_edge_path: str | Path,
    original_image_path: str | Path | None,
    lane_dirs: LaneDirectories,
    config: LaneDetectionConfig,
    output_stem: str | None = None,
    phase2_edges_dir: Path | None = None,
) -> LaneDetectionRecord:
    """Run Hough Transform, lane filtering, geometric validation, and save outputs."""
    edge_path = Path(masked_edge_path)
    validated_config = config.validated()
    stem = output_stem if output_stem else strip_pipeline_suffix(edge_path.stem)

    if original_image_path is None or not Path(original_image_path).is_file():
        return LaneDetectionRecord(
            filename=edge_path.name,
            input_dimensions="",
            hough_segments_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            lane_center_status="not_estimated",
            processing_status="failed",
            error_message=f"Matching original image not found for '{edge_path.name}'.",
        )

    try:
        masked_edges = load_edge_image(edge_path)
        original_bgr = load_image(original_image_path)
        if original_bgr.ndim == 2:
            original_bgr = cv2.cvtColor(original_bgr, cv2.COLOR_GRAY2BGR)
        elif original_bgr.ndim == 3 and original_bgr.shape[2] == 4:
            original_bgr = cv2.cvtColor(original_bgr, cv2.COLOR_BGRA2BGR)
    except Exception as exc:
        return LaneDetectionRecord(
            filename=edge_path.name,
            input_dimensions="",
            hough_segments_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            lane_center_status="not_estimated",
            processing_status="failed",
            error_message=str(exc),
        )

    edge_h, edge_w = masked_edges.shape[:2]
    orig_h, orig_w = original_bgr.shape[:2]
    input_dims = format_dimensions(original_bgr)

    if (edge_h, edge_w) != (orig_h, orig_w):
        return LaneDetectionRecord(
            filename=edge_path.name,
            input_dimensions=input_dims,
            hough_segments_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            lane_center_status="not_estimated",
            processing_status="failed",
            error_message=(
                f"Dimension mismatch: masked edge ({edge_h}x{edge_w}) vs original ({orig_h}x{orig_w})."
            ),
        )

    # Optional cross-check against Phase 2 edges if supplied
    if phase2_edges_dir is not None and phase2_edges_dir.is_dir():
        p2_candidate = phase2_edges_dir / f"{stem}_edges.png"
        if p2_candidate.is_file():
            try:
                p2_img = load_edge_image(p2_candidate)
                if p2_img.shape != masked_edges.shape:
                    raise ValueError(
                        f"Phase 2 edge shape {p2_img.shape} != ROI edge shape {masked_edges.shape}"
                    )
            except Exception as exc:
                return LaneDetectionRecord(
                    filename=edge_path.name,
                    input_dimensions=input_dims,
                    hough_segments_count=0,
                    left_boundary_status="not_detected",
                    right_boundary_status="not_detected",
                    lane_center_status="not_estimated",
                    processing_status="failed",
                    error_message=f"Phase 2 edge validation error: {exc}",
                )

    try:
        segments = detect_hough_segments(masked_edges, validated_config.hough)
        left_segs, right_segs, rejected_segs = filter_and_classify_segments(
            segments, (edge_h, edge_w), validated_config
        )
        left_est = estimate_boundary_line(left_segs, (edge_h, edge_w), validated_config, "left")
        right_est = estimate_boundary_line(right_segs, (edge_h, edge_w), validated_config, "right")
        center_status, center_line, center_x_bottom, center_note = estimate_lane_center(
            left_est, right_est, (edge_h, edge_w), validated_config
        )

        roi_vis = render_roi_debug_image(original_bgr, validated_config.normalized_polygon)
        hough_vis = render_hough_segments_image(original_bgr, left_segs, right_segs, rejected_segs)
        lane_vis = render_lane_overlay_image(
            original_bgr, left_est, right_est, center_status, center_line, center_x_bottom
        )

        roi_path = save_stage_image(
            lane_dirs.roi_debug_dir / f"{stem}_roi_debug.png", roi_vis, source_path=edge_path
        )
        hough_path = save_stage_image(
            lane_dirs.hough_segments_dir / f"{stem}_hough_segments.png",
            hough_vis,
            source_path=edge_path,
        )
        lane_path = save_stage_image(
            lane_dirs.lane_overlays_dir / f"{stem}_lane_overlay.png",
            lane_vis,
            source_path=edge_path,
        )
    except Exception as exc:
        return LaneDetectionRecord(
            filename=edge_path.name,
            input_dimensions=input_dims,
            hough_segments_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            lane_center_status="not_estimated",
            processing_status="failed",
            error_message=f"Lane detection/save error: {exc}",
        )

    notes = "; ".join(
        msg for msg in (left_est.note, right_est.note, center_note) if msg
    )
    return LaneDetectionRecord(
        filename=edge_path.name,
        input_dimensions=input_dims,
        hough_segments_count=int(len(segments)),
        left_boundary_status=left_est.status,
        right_boundary_status=right_est.status,
        lane_center_status=center_status,
        processing_status="success",
        error_message="",
        roi_debug_path=str(roi_path),
        hough_segments_path=str(hough_path),
        lane_overlay_path=str(lane_path),
        notes=notes,
    )


def write_lane_detection_report(
    report_path: Path, records: Iterable[LaneDetectionRecord]
) -> Path:
    """Write Phase 4 detection results to lane_detection_report.csv."""
    headers = [
        "filename",
        "input_dimensions",
        "hough_segments_count",
        "left_boundary_status",
        "right_boundary_status",
        "lane_center_status",
        "processing_status",
        "error_message",
        "roi_debug_path",
        "hough_segments_path",
        "lane_overlay_path",
        "notes",
    ]
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(headers)
            for rec in records:
                writer.writerow([
                    rec.filename,
                    rec.input_dimensions,
                    rec.hough_segments_count,
                    rec.left_boundary_status,
                    rec.right_boundary_status,
                    rec.lane_center_status,
                    rec.processing_status,
                    rec.error_message,
                    rec.roi_debug_path,
                    rec.hough_segments_path,
                    rec.lane_overlay_path,
                    rec.notes,
                ])
    except OSError as exc:
        raise OSError(f"Failed to write lane detection report '{report_path}': {exc}") from exc
    return report_path


def run_lane_detection_pipeline(
    masked_edges_input: str | Path,
    images_dir: str | Path,
    output_dir: str | Path | None = None,
    config: LaneDetectionConfig | None = None,
    phase2_edges_dir: str | Path | None = None,
    recursive: bool = False,
) -> dict[str, object]:
    """Execute Phase 4 lane detection across a single edge image or folder."""
    validated_config = (config or LaneDetectionConfig()).validated()

    input_target = Path(masked_edges_input)
    files = collect_input_files(input_target, recursive=recursive)
    image_lookup = build_image_lookup(images_dir)

    p2_dir = Path(phase2_edges_dir) if phase2_edges_dir is not None else None

    resolved_output = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "outputs" / "lane_detection"
    )
    lane_dirs = prepare_lane_directories(resolved_output)

    input_root = input_target if input_target.is_dir() else input_target.parent
    raw_stems = build_output_stems(files, input_root=input_root)

    used_stems: set[str] = set()
    clean_stems: dict[Path, str] = {}
    for file_path in files:
        candidate = strip_pipeline_suffix(raw_stems[file_path])
        unique_candidate = candidate
        counter = 2
        while unique_candidate.lower() in used_stems:
            unique_candidate = f"{candidate}_{counter}"
            counter += 1
        used_stems.add(unique_candidate.lower())
        clean_stems[file_path] = unique_candidate

    records: list[LaneDetectionRecord] = []
    for file_path in files:
        match_key = strip_pipeline_suffix(file_path.stem).lower()
        orig_path = image_lookup.get(match_key)
        record = process_single_lane_image(
            masked_edge_path=file_path,
            original_image_path=orig_path,
            lane_dirs=lane_dirs,
            config=validated_config,
            output_stem=clean_stems[file_path],
            phase2_edges_dir=p2_dir,
        )
        records.append(record)

    write_lane_detection_report(lane_dirs.report_path, records)

    succeeded = sum(1 for r in records if r.processing_status == "success")
    failed = len(records) - succeeded

    return {
        "total": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "output_dir": lane_dirs.base_dir,
        "report_path": lane_dirs.report_path,
        "records": records,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 4 Hough lane detection."""
    project_root = Path(__file__).resolve().parent
    default_masked_edges = project_root / "outputs" / "roi" / "masked_edges"
    default_edges = project_root / "outputs" / "preprocessing" / "edges"
    default_images = project_root / "images"
    default_output = project_root / "outputs" / "lane_detection"

    parser = argparse.ArgumentParser(
        description="Run Phase 4 Hough Transform and lane boundary estimation."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=default_masked_edges,
        help=f"Masked edge file or folder (default: {default_masked_edges}).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=default_images,
        help=f"Folder containing original images for visualization (default: {default_images}).",
    )
    parser.add_argument(
        "--edges-dir",
        type=Path,
        default=default_edges,
        help=f"Optional Phase 2 edges folder for cross-check (default: {default_edges}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output,
        help=f"Base output directory (default: {default_output}).",
    )
    parser.add_argument(
        "-p",
        "--polygon",
        type=str,
        default=None,
        help="Optional normalized ROI polygon vertices as 'x1,y1 x2,y2 ...' in [0, 1].",
    )
    parser.add_argument("--rho", type=float, default=DEFAULT_HOUGH_RHO)
    parser.add_argument("--theta", type=float, default=DEFAULT_HOUGH_THETA)
    parser.add_argument("--threshold", type=int, default=DEFAULT_HOUGH_THRESHOLD)
    parser.add_argument("--min-line-length", type=float, default=DEFAULT_HOUGH_MIN_LINE_LENGTH)
    parser.add_argument("--max-line-gap", type=float, default=DEFAULT_HOUGH_MAX_LINE_GAP)
    parser.add_argument("--min-angle", type=float, default=DEFAULT_MIN_ANGLE_DEG)
    parser.add_argument("--max-angle", type=float, default=DEFAULT_MAX_ANGLE_DEG)
    parser.add_argument("-r", "--recursive", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on full success, 1 on pipeline or per-file failures."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        polygon = (
            parse_polygon_string(args.polygon)
            if args.polygon is not None
            else DEFAULT_ROI_POLYGON
        )
        config = LaneDetectionConfig(
            hough=HoughConfig(
                rho=args.rho,
                theta=args.theta,
                threshold=args.threshold,
                min_line_length=args.min_line_length,
                max_line_gap=args.max_line_gap,
            ),
            normalized_polygon=polygon,
            min_angle_deg=args.min_angle,
            max_angle_deg=args.max_angle,
        ).validated()

        summary = run_lane_detection_pipeline(
            masked_edges_input=args.input,
            images_dir=args.images_dir,
            output_dir=args.output,
            config=config,
            phase2_edges_dir=args.edges_dir,
            recursive=args.recursive,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected lane detection error: {exc}", file=sys.stderr)
        return 1

    print("===== PHASE 4 LANE DETECTION SUMMARY =====")
    print(f"Total files : {summary['total']}")
    print(f"Succeeded   : {summary['succeeded']}")
    print(f"Failed      : {summary['failed']}")
    print(f"Output dir  : {summary['output_dir']}")
    print(f"Report CSV  : {summary['report_path']}")

    records: list[LaneDetectionRecord] = summary["records"]  # type: ignore[assignment]
    for rec in records:
        print(
            f"  {rec.filename}: segs={rec.hough_segments_count}, "
            f"left={rec.left_boundary_status}, right={rec.right_boundary_status}, "
            f"center={rec.lane_center_status}, status={rec.processing_status}"
        )
        if rec.processing_status == "failed":
            print(f"    [FAILED] {rec.error_message}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
