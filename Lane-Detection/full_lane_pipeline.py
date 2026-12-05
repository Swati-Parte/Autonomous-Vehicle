"""End-to-end integrated lane detection pipeline (Phase 5).

Connects existing Phase 2 (preprocessing), Phase 3 (ROI masking), and Phase 4
(Hough straight lane detection) modules in memory, adds validated RANSAC quadratic
curve fitting (`x = a*y^2 + b*y + c`) for curved boundaries, saves organized
visualizations and `pipeline_report.csv`, and exposes a dataset-loader interface
(`DatasetFrame`, `process_frame`, `run_dataset_frames`, `run_full_pipeline`).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from lane_detection_pipeline import (
    BoundaryEstimate,
    HoughConfig,
    LaneDetectionConfig,
    SegmentInfo,
    detect_hough_segments,
    estimate_boundary_line,
    estimate_lane_center,
    filter_and_classify_segments,
    render_hough_segments_image,
    render_roi_debug_image,
)
from preprocessing_pipeline import (
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_GAUSSIAN_KERNEL,
    DEFAULT_GAUSSIAN_SIGMA,
    SUPPORTED_EXTENSIONS,
    PreprocessingConfig,
    apply_canny_edge_detection,
    apply_gaussian_blur,
    build_output_stems,
    collect_input_files,
    convert_to_grayscale,
    format_dimensions,
    load_image,
    save_stage_image,
)
from roi_pipeline import (
    DEFAULT_ROI_POLYGON,
    ROIConfig,
    apply_roi_mask,
    create_roi_mask,
    parse_polygon_string,
)


@dataclass(frozen=True)
class CurvedFitConfig:
    """Validated parameters for RANSAC quadratic curve fitting (`x = a*y^2 + b*y + c`)."""

    enabled: bool = True
    ransac_iterations: int = 300
    inlier_threshold_px: float = 8.0
    min_inlier_points: int = 60
    min_inlier_ratio: float = 0.45
    max_mean_residual_px: float = 5.0
    min_y_span_ratio: float = 0.25
    hough_corridor_half_width_px: int = 10
    random_seed: int = 42

    def validated(self) -> "CurvedFitConfig":
        """Validate numeric ranges for curve-fitting parameters."""
        if not isinstance(self.enabled, bool):
            raise ValueError(f"CurvedFitConfig.enabled must be bool, got {self.enabled!r}.")
        if isinstance(self.ransac_iterations, bool) or not isinstance(self.ransac_iterations, int) or self.ransac_iterations < 10:
            raise ValueError(f"ransac_iterations must be int >= 10, got {self.ransac_iterations!r}.")
        if isinstance(self.inlier_threshold_px, bool) or self.inlier_threshold_px <= 0.0 or not math.isfinite(self.inlier_threshold_px):
            raise ValueError(f"inlier_threshold_px must be > 0, got {self.inlier_threshold_px!r}.")
        if isinstance(self.min_inlier_points, bool) or not isinstance(self.min_inlier_points, int) or self.min_inlier_points < 10:
            raise ValueError(f"min_inlier_points must be int >= 10, got {self.min_inlier_points!r}.")
        if not (0.0 < self.min_inlier_ratio <= 1.0) or not math.isfinite(self.min_inlier_ratio):
            raise ValueError(f"min_inlier_ratio must be in (0, 1], got {self.min_inlier_ratio!r}.")
        if self.max_mean_residual_px <= 0.0 or not math.isfinite(self.max_mean_residual_px):
            raise ValueError(f"max_mean_residual_px must be > 0, got {self.max_mean_residual_px!r}.")
        if not (0.0 < self.min_y_span_ratio <= 1.0) or not math.isfinite(self.min_y_span_ratio):
            raise ValueError(f"min_y_span_ratio must be in (0, 1], got {self.min_y_span_ratio!r}.")
        if isinstance(self.hough_corridor_half_width_px, bool) or self.hough_corridor_half_width_px < 1:
            raise ValueError(
                f"hough_corridor_half_width_px must be >= 1, got {self.hough_corridor_half_width_px!r}."
            )
        return self


@dataclass(frozen=True)
class FullPipelineConfig:
    """Combined validated configuration across Phases 2, 3, 4, and 5."""

    preprocessing: PreprocessingConfig = PreprocessingConfig()
    roi: ROIConfig = ROIConfig()
    lane: LaneDetectionConfig = LaneDetectionConfig()
    curved: CurvedFitConfig = CurvedFitConfig()

    def validated(self) -> "FullPipelineConfig":
        """Validate all stage configurations and keep ROI polygon synchronized."""
        prep = self.preprocessing.validated()
        roi_cfg = self.roi.validated()
        lane_cfg = LaneDetectionConfig(
            hough=self.lane.hough,
            normalized_polygon=roi_cfg.normalized_polygon,
            min_angle_deg=self.lane.min_angle_deg,
            max_angle_deg=self.lane.max_angle_deg,
            min_segment_length=self.lane.min_segment_length,
            min_total_side_length=self.lane.min_total_side_length,
            max_line_fit_residual_px=self.lane.max_line_fit_residual_px,
            max_angle_spread_deg=self.lane.max_angle_spread_deg,
            min_inlier_length_ratio=self.lane.min_inlier_length_ratio,
            min_lane_width_ratio=self.lane.min_lane_width_ratio,
        ).validated()
        curved_cfg = self.curved.validated()
        return FullPipelineConfig(
            preprocessing=prep,
            roi=roi_cfg,
            lane=lane_cfg,
            curved=curved_cfg,
        )


@dataclass(frozen=True)
class DatasetFrame:
    """Standardized input container for files, OpenCV arrays, or external dataset loaders.

    Input Contract:
    - `frame_id`: Required non-empty identifier/filename (e.g. "clip1_20.jpg").
    - `image`: Optional NumPy array in BGR (`HxWx3`), BGRA (`HxWx4`), or grayscale
      (`HxW` / `HxWx1`) `uint8`/`uint16` format. When provided, disk loading is skipped.
    - `image_path`: Optional path used when `image` is None.
    - `metadata`: Optional caller/dataset metadata dictionary preserved alongside output.
    """

    frame_id: str
    image: np.ndarray | None = None
    image_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FullPipelineDirectories:
    """Output folder layout under `outputs/full_lane_pipeline/`."""

    base_dir: Path
    grayscale_dir: Path
    blurred_dir: Path
    edges_dir: Path
    roi_masks_dir: Path
    roi_masked_edges_dir: Path
    roi_debug_dir: Path
    lane_segments_dir: Path
    lane_overlays_dir: Path
    report_path: Path


@dataclass(frozen=True)
class CurvedBoundaryEstimate:
    """Validated quadratic fit `x = a*y^2 + b*y + c` or rejection status."""

    status: str  # "detected", "not_detected", "curved_rejected"
    coeffs: tuple[float, float, float] | None
    y_top: int | None = None
    y_bottom: int | None = None
    inlier_count: int = 0
    total_candidates: int = 0
    mean_residual_px: float | None = None
    note: str = ""

    def eval_x(self, y: np.ndarray | float) -> np.ndarray | float:
        """Evaluate fitted quadratic `x(y)`."""
        assert self.coeffs is not None
        a, b, c = self.coeffs
        return a * (y * y) + b * y + c


@dataclass(frozen=True)
class FullPipelineRecord:
    """CSV report row for one processed image/frame."""

    filename: str
    input_dimensions: str
    preprocessing_status: str
    roi_status: str
    hough_segment_count: int
    left_boundary_status: str
    right_boundary_status: str
    detection_method: str  # "straight", "curved", or "none"
    lane_center_status: str
    overall_status: str
    error_message: str
    lane_overlay_path: str = ""
    notes: str = ""


def prepare_full_pipeline_directories(output_dir: str | Path) -> FullPipelineDirectories:
    """Create organized Phase 5 output directories under `output_dir`."""
    base_dir = Path(output_dir).resolve()
    prep_dir = base_dir / "preprocessing"
    grayscale_dir = prep_dir / "grayscale"
    blurred_dir = prep_dir / "blurred"
    edges_dir = prep_dir / "edges"

    roi_dir = base_dir / "roi"
    roi_masks_dir = roi_dir / "masks"
    roi_masked_edges_dir = roi_dir / "masked_edges"
    roi_debug_dir = roi_dir / "roi_debug"

    lane_segments_dir = base_dir / "lane_segments"
    lane_overlays_dir = base_dir / "lane_overlays"
    report_path = base_dir / "pipeline_report.csv"

    all_dirs = (
        base_dir,
        prep_dir,
        grayscale_dir,
        blurred_dir,
        edges_dir,
        roi_dir,
        roi_masks_dir,
        roi_masked_edges_dir,
        roi_debug_dir,
        lane_segments_dir,
        lane_overlays_dir,
    )
    try:
        for directory in all_dirs:
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create pipeline directories under '{base_dir}': {exc}") from exc

    return FullPipelineDirectories(
        base_dir=base_dir,
        grayscale_dir=grayscale_dir,
        blurred_dir=blurred_dir,
        edges_dir=edges_dir,
        roi_masks_dir=roi_masks_dir,
        roi_masked_edges_dir=roi_masked_edges_dir,
        roi_debug_dir=roi_debug_dir,
        lane_segments_dir=lane_segments_dir,
        lane_overlays_dir=lane_overlays_dir,
        report_path=report_path,
    )


def _extract_side_edge_pixels(
    masked_edges: np.ndarray,
    side_segments: Sequence[SegmentInfo],
    rejected_segments: Sequence[SegmentInfo],
    side_label: str,
    corridor_half_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select candidate (y, x) edge pixels for left/right curved fitting.

    Uses Hough segment corridors when available to reject isolated background brush/noise,
    while explicitly suppressing pixels along rejected horizontal noise segments.
    """
    height, width = masked_edges.shape
    candidate_mask = masked_edges.copy()

    # Mask out horizontal/noise lines rejected by Phase 4 filtering
    for seg in rejected_segments:
        if seg.reject_reason == "horizontal noise":
            cv2.line(candidate_mask, (seg.x1, seg.y1), (seg.x2, seg.y2), 0, 5)

    if side_segments:
        corridor = np.zeros_like(masked_edges)
        thickness = max(3, corridor_half_width * 2 + 1)
        for seg in side_segments:
            cv2.line(corridor, (seg.x1, seg.y1), (seg.x2, seg.y2), 255, thickness)
        ys, xs = np.where((candidate_mask > 0) & (corridor > 0))
        if len(xs) >= 15:
            return ys, xs

    # Fallback: side split around image midline
    midpoint = width // 2
    if side_label == "left":
        ys, xs = np.where(candidate_mask[:, :midpoint] > 0)
    else:
        ys, xs = np.where(candidate_mask[:, midpoint:] > 0)
        xs = xs + midpoint
    return ys, xs


def fit_curved_boundary_ransac(
    ys: np.ndarray,
    xs: np.ndarray,
    image_shape: tuple[int, int],
    curved_cfg: CurvedFitConfig,
    side_label: str,
) -> CurvedBoundaryEstimate:
    """Fit `x = a*y^2 + b*y + c` using deterministic RANSAC and validate geometry."""
    height, width = image_shape
    total_pts = int(len(xs))
    min_pts = min(curved_cfg.min_inlier_points, max(20, int(0.12 * height)))

    if total_pts < min_pts:
        return CurvedBoundaryEstimate(
            status="not_detected",
            coeffs=None,
            total_candidates=total_pts,
            note=f"Too few {side_label} edge pixels ({total_pts} < {min_pts}) for curve fit.",
        )

    rng = np.random.default_rng(curved_cfg.random_seed)
    best_inliers: np.ndarray | None = None
    best_count = 0

    for _ in range(curved_cfg.ransac_iterations):
        sample_idx = rng.choice(total_pts, size=3, replace=False)
        sy = ys[sample_idx]
        sx = xs[sample_idx]
        if len(np.unique(sy)) < 3 or int(sy.max() - sy.min()) < 10:
            continue
        try:
            coeffs = np.polyfit(sy, sx, 2)
        except (ValueError, np.linalg.LinAlgError):
            continue

        residuals = np.abs(xs - np.polyval(coeffs, ys))
        inliers = residuals <= curved_cfg.inlier_threshold_px
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < min_pts:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            note=f"Insufficient {side_label} RANSAC curve support ({best_count}/{total_pts}).",
        )

    inlier_ratio = best_count / total_pts
    if inlier_ratio < curved_cfg.min_inlier_ratio:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            note=(
                f"Ambiguous/cluttered {side_label} edge support "
                f"(inlier_ratio={inlier_ratio:.1%} < {curved_cfg.min_inlier_ratio:.0%})."
            ),
        )

    iy = ys[best_inliers]
    ix = xs[best_inliers]
    if len(np.unique(iy)) < 3:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            note=f"Degenerate vertical support for {side_label} quadratic fit.",
        )

    try:
        refit = np.polyfit(iy, ix, 2)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            note=f"Quadratic refit failed for {side_label}: {exc}",
        )

    final_res = np.abs(ix - np.polyval(refit, iy))
    mean_res = float(np.mean(final_res))
    if mean_res > curved_cfg.max_mean_residual_px:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            mean_residual_px=mean_res,
            note=f"High {side_label} quadratic residual ({mean_res:.2f}px).",
        )

    y_top = int(iy.min())
    y_bottom = int(iy.max())
    y_span = y_bottom - y_top
    if y_span < curved_cfg.min_y_span_ratio * height:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            inlier_count=best_count,
            total_candidates=total_pts,
            mean_residual_px=mean_res,
            note=(
                f"{side_label.capitalize()} curved fit spans only {y_span}px "
                f"(< {curved_cfg.min_y_span_ratio:.0%} of image height)."
            ),
        )

    # Evaluate only over the observed vertical span (do not extrapolate blindly off-road)
    sample_y = np.linspace(y_top, y_bottom, num=25)
    sample_x = np.polyval(refit, sample_y)
    if float(np.min(sample_x)) < -0.25 * width or float(np.max(sample_x)) > 1.25 * width:
        return CurvedBoundaryEstimate(
            status="curved_rejected",
            coeffs=None,
            y_top=y_top,
            y_bottom=y_bottom,
            inlier_count=best_count,
            total_candidates=total_pts,
            mean_residual_px=mean_res,
            note=f"{side_label.capitalize()} curved fit drifts outside plausible horizontal bounds.",
        )

    return CurvedBoundaryEstimate(
        status="detected",
        coeffs=(float(refit[0]), float(refit[1]), float(refit[2])),
        y_top=y_top,
        y_bottom=y_bottom,
        inlier_count=best_count,
        total_candidates=total_pts,
        mean_residual_px=mean_res,
        note=(
            f"Curved boundary fitted (inliers={best_count}/{total_pts} [{inlier_ratio:.0%}], "
            f"mean_res={mean_res:.2f}px)."
        ),
    )


def _eval_any_boundary_x(
    straight: BoundaryEstimate,
    curved: CurvedBoundaryEstimate | None,
    y_vals: np.ndarray,
) -> np.ndarray | None:
    """Evaluate x(y) from either straight or curved boundary estimate."""
    if curved is not None and curved.status == "detected" and curved.coeffs is not None:
        return np.asarray(curved.eval_x(y_vals), dtype=np.float64)
    if straight.status == "detected" and straight.line is not None:
        x_bot, y_bot, x_top, y_top = straight.line
        if y_bot == y_top:
            return np.full_like(y_vals, float(x_bot), dtype=np.float64)
        t = (y_vals - y_top) / (y_bot - y_top)
        return x_top + t * (x_bot - x_top)
    return None


def _get_boundary_y_range(
    straight: BoundaryEstimate,
    curved: CurvedBoundaryEstimate | None,
) -> tuple[int, int] | None:
    if curved is not None and curved.status == "detected":
        assert curved.y_top is not None and curved.y_bottom is not None
        return (curved.y_top, curved.y_bottom)
    if straight.status == "detected" and straight.line is not None:
        return (straight.line[3], straight.line[1])
    return None


def _validate_and_compute_curved_center(
    left_straight: BoundaryEstimate,
    left_curved: CurvedBoundaryEstimate | None,
    right_straight: BoundaryEstimate,
    right_curved: CurvedBoundaryEstimate | None,
    image_shape: tuple[int, int],
    min_lane_width_ratio: float,
) -> tuple[str, np.ndarray | None, int | None, str]:
    """Compute lane centerline along shared vertical range for curved or hybrid lanes."""
    _, width = image_shape
    l_range = _get_boundary_y_range(left_straight, left_curved)
    r_range = _get_boundary_y_range(right_straight, right_curved)
    if l_range is None or r_range is None:
        return ("not_estimated_missing_boundary", None, None, "Both boundaries required.")

    y_top = max(l_range[0], r_range[0])
    y_bottom = min(l_range[1], r_range[1])
    if y_bottom - y_top < 20:
        return (
            "rejected_invalid_geometry",
            None,
            None,
            "Insufficient overlapping vertical span between left and right boundaries.",
        )

    y_samples = np.linspace(y_top, y_bottom, num=40)
    lx = _eval_any_boundary_x(left_straight, left_curved, y_samples)
    rx = _eval_any_boundary_x(right_straight, right_curved, y_samples)
    assert lx is not None and rx is not None

    widths = rx - lx
    if float(np.min(widths)) < min_lane_width_ratio * width * 0.5 or float(widths[-1]) < min_lane_width_ratio * width:
        return (
            "rejected_invalid_geometry",
            None,
            None,
            "Curved boundaries cross or violate minimum lane-width consistency.",
        )

    cx = 0.5 * (lx + rx)
    pts = np.column_stack((cx, y_samples)).astype(np.int32)
    return ("estimated", pts, int(round(float(cx[-1]))), "Curved lane centre estimated.")


def _render_integrated_overlay(
    original_bgr: np.ndarray,
    left_straight: BoundaryEstimate,
    left_curved: CurvedBoundaryEstimate | None,
    right_straight: BoundaryEstimate,
    right_curved: CurvedBoundaryEstimate | None,
    detection_method: str,
    left_status: str,
    right_status: str,
    center_status: str,
    center_points: np.ndarray | None,
    center_x_bottom: int | None,
    roi_mask: np.ndarray,
) -> np.ndarray:
    """Render integrated overlay with ROI tint, detected boundaries, lane center, and banner."""
    height, width = original_bgr.shape[:2]

    # Subtle ROI highlight so road boundary alignment is immediately inspectable
    roi_tint = original_bgr.copy()
    roi_tint[roi_mask > 0] = (
        0.85 * roi_tint[roi_mask > 0] + 0.15 * np.array([0, 180, 0])
    ).astype(np.uint8)
    vis = roi_tint

    # Draw left & right boundaries
    for straight, curved, color in (
        (left_straight, left_curved, (0, 255, 0)),
        (right_straight, right_curved, (0, 255, 0)),
    ):
        if curved is not None and curved.status == "detected" and curved.coeffs is not None:
            assert curved.y_top is not None and curved.y_bottom is not None
            ys = np.linspace(curved.y_top, curved.y_bottom, num=60)
            xs = curved.eval_x(ys)
            pts = np.column_stack((xs, ys)).astype(np.int32)
            cv2.polylines(vis, [pts], False, color, 6)
        elif straight.status == "detected" and straight.line is not None:
            ok, p1, p2 = cv2.clipLine(
                (0, 0, width, height),
                (straight.line[0], straight.line[1]),
                (straight.line[2], straight.line[3]),
            )
            if ok:
                cv2.line(vis, p1, p2, color, 6)

    # Draw lane center
    if center_points is not None and len(center_points) >= 2:
        cv2.polylines(vis, [center_points], False, (255, 0, 255), 4)
        cv2.circle(
            vis,
            (int(center_points[-1][0]), min(height - 6, int(center_points[-1][1]))),
            8,
            (255, 0, 255),
            -1,
        )

    cv2.rectangle(vis, (10, 10), (min(width - 10, 680), 118), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"Method: {detection_method} | Left: {left_status} | Right: {right_status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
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
        0.58,
        (255, 180, 255),
        2,
    )
    if detection_method == "none" and "curved" in (left_status + right_status):
        cv2.putText(
            vis,
            "Honest report: Curved/ambiguous road rejected by confidence checks",
            (20, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 215, 255),
            1,
        )
    return vis


def _coerce_dataset_frame(item: DatasetFrame | np.ndarray | str | Path, index: int) -> DatasetFrame:
    """Normalize supported caller inputs into a DatasetFrame."""
    if isinstance(item, DatasetFrame):
        return item
    if isinstance(item, np.ndarray):
        return DatasetFrame(frame_id=f"frame_{index:04d}.png", image=item)
    if isinstance(item, (str, Path)):
        p = Path(item)
        return DatasetFrame(frame_id=p.name, image_path=p)
    raise TypeError(f"Unsupported frame input type: {type(item).__name__}.")


def process_frame(
    frame_input: DatasetFrame | np.ndarray | str | Path,
    output_dirs: FullPipelineDirectories | None = None,
    config: FullPipelineConfig | None = None,
    output_stem: str | None = None,
    save_outputs: bool = True,
) -> tuple[FullPipelineRecord, dict[str, Any]]:
    """Run Preprocessing -> ROI -> Hough/Curved Lane Detection on one frame in memory."""
    cfg = (config or FullPipelineConfig()).validated()
    frame = _coerce_dataset_frame(frame_input, 0)
    filename = frame.frame_id
    stem = output_stem if output_stem else Path(filename).stem

    if save_outputs and output_dirs is None:
        raise ValueError("output_dirs must be provided when save_outputs=True.")

    # Stage 1: Resolve image array
    try:
        if frame.image is not None:
            raw_image = frame.image
            source_path = frame.image_path
        elif frame.image_path is not None:
            raw_image = load_image(frame.image_path)
            source_path = frame.image_path
        else:
            raise ValueError(f"DatasetFrame '{filename}' provides neither image nor image_path.")
    except Exception as exc:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions="",
            preprocessing_status="failed",
            roi_status="skipped",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message=str(exc),
        )
        return record, {}

    if not isinstance(raw_image, np.ndarray) or raw_image.size == 0:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions="",
            preprocessing_status="failed",
            roi_status="skipped",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message="Input image array is empty or invalid.",
        )
        return record, {}

    input_dims = format_dimensions(raw_image)
    if raw_image.ndim == 2:
        orig_bgr = cv2.cvtColor(convert_to_grayscale(raw_image), cv2.COLOR_GRAY2BGR)
    elif raw_image.ndim == 3 and raw_image.shape[2] == 4:
        orig_bgr = cv2.cvtColor(raw_image, cv2.COLOR_BGRA2BGR)
    elif raw_image.ndim == 3 and raw_image.shape[2] == 1:
        orig_bgr = cv2.cvtColor(convert_to_grayscale(raw_image), cv2.COLOR_GRAY2BGR)
    elif raw_image.ndim == 3 and raw_image.shape[2] == 3:
        orig_bgr = raw_image
    else:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions=input_dims,
            preprocessing_status="failed",
            roi_status="skipped",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message=f"Unsupported image shape: {raw_image.shape}.",
        )
        return record, {}

    # Stage 2: In-memory Preprocessing (Phase 2)
    try:
        gray = convert_to_grayscale(raw_image)
        blurred = apply_gaussian_blur(
            gray,
            kernel_size=cfg.preprocessing.gaussian_kernel,
            sigma_x=cfg.preprocessing.gaussian_sigma,
        )
        edges = apply_canny_edge_detection(
            blurred,
            low_threshold=cfg.preprocessing.canny_low,
            high_threshold=cfg.preprocessing.canny_high,
        )
        if save_outputs and output_dirs is not None:
            save_stage_image(output_dirs.grayscale_dir / f"{stem}_gray.png", gray, source_path)
            save_stage_image(output_dirs.blurred_dir / f"{stem}_blur.png", blurred, source_path)
            save_stage_image(output_dirs.edges_dir / f"{stem}_edges.png", edges, source_path)
    except Exception as exc:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions=input_dims,
            preprocessing_status="failed",
            roi_status="skipped",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message=f"Preprocessing error: {exc}",
        )
        return record, {}

    # Stage 3: In-memory ROI Masking (Phase 3)
    try:
        roi_mask = create_roi_mask(edges.shape, cfg.roi.normalized_polygon)
        masked_edges = apply_roi_mask(edges, roi_mask)
        if save_outputs and output_dirs is not None:
            save_stage_image(output_dirs.roi_masks_dir / f"{stem}_mask.png", roi_mask, source_path)
            save_stage_image(
                output_dirs.roi_masked_edges_dir / f"{stem}_masked_edges.png",
                masked_edges,
                source_path,
            )
            roi_debug = render_roi_debug_image(orig_bgr, cfg.roi.normalized_polygon)
            save_stage_image(output_dirs.roi_debug_dir / f"{stem}_roi_debug.png", roi_debug, source_path)
    except Exception as exc:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions=input_dims,
            preprocessing_status="success",
            roi_status="failed",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message=f"ROI masking error: {exc}",
        )
        return record, {}

    # Stage 4 + 5: Hough Straight Detection + Validated Curved Fallback
    try:
        height, width = masked_edges.shape[:2]
        segments = detect_hough_segments(masked_edges, cfg.lane.hough)
        left_segs, right_segs, rejected_segs = filter_and_classify_segments(
            segments, (height, width), cfg.lane
        )
        left_straight = estimate_boundary_line(left_segs, (height, width), cfg.lane, "left")
        right_straight = estimate_boundary_line(right_segs, (height, width), cfg.lane, "right")

        left_curved: CurvedBoundaryEstimate | None = None
        right_curved: CurvedBoundaryEstimate | None = None

        if cfg.curved.enabled:
            if left_straight.status in ("curved_not_fitted", "not_detected"):
                ly, lx = _extract_side_edge_pixels(
                    masked_edges,
                    left_segs,
                    rejected_segs,
                    "left",
                    cfg.curved.hough_corridor_half_width_px,
                )
                candidate = fit_curved_boundary_ransac(ly, lx, (height, width), cfg.curved, "left")
                if candidate.status == "detected" or left_straight.status == "curved_not_fitted":
                    left_curved = candidate

            if right_straight.status in ("curved_not_fitted", "not_detected"):
                ry, rx = _extract_side_edge_pixels(
                    masked_edges,
                    right_segs,
                    rejected_segs,
                    "right",
                    cfg.curved.hough_corridor_half_width_px,
                )
                candidate = fit_curved_boundary_ransac(ry, rx, (height, width), cfg.curved, "right")
                if candidate.status == "detected" or right_straight.status == "curved_not_fitted":
                    right_curved = candidate

        # Resolve final boundary statuses & detection method
        left_used_curve = left_curved is not None and left_curved.status == "detected"
        right_used_curve = right_curved is not None and right_curved.status == "detected"

        left_status = (
            "detected_curved"
            if left_used_curve
            else (left_curved.status if left_curved is not None else left_straight.status)
        )
        right_status = (
            "detected_curved"
            if right_used_curve
            else (right_curved.status if right_curved is not None else right_straight.status)
        )

        # Pairwise geometric consistency check if both boundaries are curves (or hybrid)
        if left_used_curve or right_used_curve:
            detection_method = "curved"
            center_status, center_pts, center_x_bot, center_note = _validate_and_compute_curved_center(
                left_straight,
                left_curved,
                right_straight,
                right_curved,
                (height, width),
                cfg.lane.min_lane_width_ratio,
            )
            if center_status == "rejected_invalid_geometry" and left_used_curve and right_used_curve:
                # Reject conflicting curves rather than rendering intersecting boundaries
                left_curved = CurvedBoundaryEstimate(
                    status="curved_rejected",
                    coeffs=None,
                    note="Rejected due to cross/width inconsistency with right curve.",
                )
                right_curved = CurvedBoundaryEstimate(
                    status="curved_rejected",
                    coeffs=None,
                    note="Rejected due to cross/width inconsistency with left curve.",
                )
                left_status = "curved_rejected"
                right_status = "curved_rejected"
                detection_method = "none"
                center_status = "not_estimated_curved"
        elif left_straight.status == "detected" or right_straight.status == "detected":
            detection_method = "straight"
            center_status, straight_line, center_x_bot, center_note = estimate_lane_center(
                left_straight, right_straight, (height, width), cfg.lane
            )
            center_pts = (
                np.array([[straight_line[2], straight_line[3]], [straight_line[0], straight_line[1]]], dtype=np.int32)
                if straight_line is not None
                else None
            )
        else:
            detection_method = "none"
            center_pts = None
            center_x_bot = None
            if "curved" in left_status or "curved" in right_status:
                center_status = "not_estimated_curved"
                center_note = "Curved boundaries did not pass geometric validation."
            else:
                center_status = "not_estimated_missing_boundary"
                center_note = "Insufficient lane boundaries detected."

        overlay_out_str = ""
        if save_outputs and output_dirs is not None:
            hough_vis = render_hough_segments_image(orig_bgr, left_segs, right_segs, rejected_segs)
            save_stage_image(
                output_dirs.lane_segments_dir / f"{stem}_hough_segments.png",
                hough_vis,
                source_path,
            )
            overlay_vis = _render_integrated_overlay(
                orig_bgr,
                left_straight,
                left_curved,
                right_straight,
                right_curved,
                detection_method,
                left_status,
                right_status,
                center_status,
                center_pts,
                center_x_bot,
                roi_mask,
            )
            overlay_path = save_stage_image(
                output_dirs.lane_overlays_dir / f"{stem}_lane_overlay.png",
                overlay_vis,
                source_path,
            )
            overlay_out_str = str(overlay_path)
    except Exception as exc:
        record = FullPipelineRecord(
            filename=filename,
            input_dimensions=input_dims,
            preprocessing_status="success",
            roi_status="success",
            hough_segment_count=0,
            left_boundary_status="not_detected",
            right_boundary_status="not_detected",
            detection_method="none",
            lane_center_status="not_estimated",
            overall_status="failed",
            error_message=f"Lane detection/save error: {exc}",
        )
        return record, {}

    notes = "; ".join(
        msg
        for msg in (
            left_curved.note if left_curved is not None else left_straight.note,
            right_curved.note if right_curved is not None else right_straight.note,
            center_note,
        )
        if msg
    )

    record = FullPipelineRecord(
        filename=filename,
        input_dimensions=input_dims,
        preprocessing_status="success",
        roi_status="success",
        hough_segment_count=int(len(segments)),
        left_boundary_status=left_status,
        right_boundary_status=right_status,
        detection_method=detection_method,
        lane_center_status=center_status,
        overall_status="success",
        error_message="",
        lane_overlay_path=overlay_out_str,
        notes=notes,
    )
    artifacts: dict[str, Any] = {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "roi_mask": roi_mask,
        "masked_edges": masked_edges,
        "hough_segments": segments,
        "left_straight": left_straight,
        "right_straight": right_straight,
        "left_curved": left_curved,
        "right_curved": right_curved,
        "center_points": center_pts,
        "center_x_bottom": center_x_bot,
        "metadata": frame.metadata,
    }
    return record, artifacts


def write_pipeline_report(report_path: Path, records: Iterable[FullPipelineRecord]) -> Path:
    """Write integrated end-to-end execution results to `pipeline_report.csv`."""
    headers = [
        "filename",
        "input_dimensions",
        "preprocessing_status",
        "roi_status",
        "hough_segment_count",
        "left_boundary_status",
        "right_boundary_status",
        "detection_method",
        "lane_center_status",
        "overall_status",
        "error_message",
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
                    rec.preprocessing_status,
                    rec.roi_status,
                    rec.hough_segment_count,
                    rec.left_boundary_status,
                    rec.right_boundary_status,
                    rec.detection_method,
                    rec.lane_center_status,
                    rec.overall_status,
                    rec.error_message,
                    rec.lane_overlay_path,
                    rec.notes,
                ])
    except OSError as exc:
        raise OSError(f"Failed to write pipeline report '{report_path}': {exc}") from exc
    return report_path


def run_dataset_frames(
    frames: Iterable[DatasetFrame | np.ndarray | str | Path],
    output_dir: str | Path | None = None,
    config: FullPipelineConfig | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Process an iterable stream of DatasetFrame / arrays / file paths (dataset-loader API)."""
    cfg = (config or FullPipelineConfig()).validated()
    normalized_frames = [_coerce_dataset_frame(item, idx) for idx, item in enumerate(frames)]
    if not normalized_frames:
        raise ValueError("Input dataset frame stream is empty.")

    resolved_out = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "outputs" / "full_lane_pipeline"
    )
    out_dirs = prepare_full_pipeline_directories(resolved_out) if save_outputs else None

    path_stems: dict[Path, str] = {}
    file_paths = [f.image_path for f in normalized_frames if f.image_path is not None]
    if file_paths:
        path_stems = build_output_stems(file_paths)

    used_stems: set[str] = set()
    records: list[FullPipelineRecord] = []
    results: list[dict[str, Any]] = []

    for frame in normalized_frames:
        if frame.image_path is not None and frame.image_path in path_stems:
            base_stem = path_stems[frame.image_path]
        else:
            base_stem = Path(frame.frame_id).stem or "frame"

        unique_stem = base_stem
        counter = 2
        while unique_stem.lower() in used_stems:
            unique_stem = f"{base_stem}_{counter}"
            counter += 1
        used_stems.add(unique_stem.lower())

        record, artifacts = process_frame(
            frame_input=frame,
            output_dirs=out_dirs,
            config=cfg,
            output_stem=unique_stem,
            save_outputs=save_outputs,
        )
        records.append(record)
        results.append(artifacts)

    report_path: Path | None = None
    if save_outputs and out_dirs is not None:
        report_path = write_pipeline_report(out_dirs.report_path, records)

    succeeded = sum(1 for r in records if r.overall_status == "success")
    failed = len(records) - succeeded

    return {
        "total": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "output_dir": out_dirs.base_dir if out_dirs is not None else None,
        "report_path": report_path,
        "records": records,
        "artifacts": results,
    }


def run_full_pipeline(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    config: FullPipelineConfig | None = None,
    recursive: bool = False,
) -> dict[str, Any]:
    """Run the complete end-to-end pipeline on a single image file or image directory."""
    cfg = (config or FullPipelineConfig()).validated()
    files = collect_input_files(input_path, recursive=recursive)
    frames = [DatasetFrame(frame_id=p.name, image_path=p) for p in files]
    return run_dataset_frames(
        frames=frames,
        output_dir=output_dir,
        config=cfg,
        save_outputs=True,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the integrated Phase 5 pipeline."""
    project_root = Path(__file__).resolve().parent
    default_input = project_root / "images"
    default_output = project_root / "outputs" / "full_lane_pipeline"

    parser = argparse.ArgumentParser(
        description="Run Phase 5 complete integrated lane detection pipeline."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=default_input,
        help=f"Input image file or directory (default: {default_input}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output,
        help=f"Output root directory (default: {default_output}).",
    )
    parser.add_argument("-k", "--kernel", type=int, nargs="+", default=list(DEFAULT_GAUSSIAN_KERNEL))
    parser.add_argument("--sigma", type=float, default=DEFAULT_GAUSSIAN_SIGMA)
    parser.add_argument("--canny-low", type=float, default=DEFAULT_CANNY_LOW)
    parser.add_argument("--canny-high", type=float, default=DEFAULT_CANNY_HIGH)
    parser.add_argument("-p", "--polygon", type=str, default=None)
    parser.add_argument("--threshold", type=int, default=40)
    parser.add_argument("--min-line-length", type=float, default=40.0)
    parser.add_argument("--max-line-gap", type=float, default=20.0)
    parser.add_argument("--disable-curved-fit", action="store_true")
    parser.add_argument("-r", "--recursive", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on full success, 1 on pipeline or per-file error."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        if len(args.kernel) == 1:
            kernel = (args.kernel[0], args.kernel[0])
        elif len(args.kernel) == 2:
            kernel = (args.kernel[0], args.kernel[1])
        else:
            raise ValueError(f"--kernel expects 1 or 2 ints, got {args.kernel!r}.")

        polygon = parse_polygon_string(args.polygon) if args.polygon else DEFAULT_ROI_POLYGON
        config = FullPipelineConfig(
            preprocessing=PreprocessingConfig(
                gaussian_kernel=kernel,
                gaussian_sigma=args.sigma,
                canny_low=args.canny_low,
                canny_high=args.canny_high,
            ),
            roi=ROIConfig(normalized_polygon=polygon),
            lane=LaneDetectionConfig(
                hough=HoughConfig(
                    threshold=args.threshold,
                    min_line_length=args.min_line_length,
                    max_line_gap=args.max_line_gap,
                ),
                normalized_polygon=polygon,
            ),
            curved=CurvedFitConfig(enabled=not args.disable_curved_fit),
        ).validated()

        summary = run_full_pipeline(
            input_path=args.input,
            output_dir=args.output,
            config=config,
            recursive=args.recursive,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected integrated pipeline error: {exc}", file=sys.stderr)
        return 1

    print("===== PHASE 5 INTEGRATED PIPELINE SUMMARY =====")
    print(f"Total files : {summary['total']}")
    print(f"Succeeded   : {summary['succeeded']}")
    print(f"Failed      : {summary['failed']}")
    print(f"Output dir  : {summary['output_dir']}")
    print(f"Report CSV  : {summary['report_path']}")

    records: list[FullPipelineRecord] = summary["records"]
    for rec in records:
        print(
            f"  {rec.filename}: method={rec.detection_method}, segs={rec.hough_segment_count}, "
            f"left={rec.left_boundary_status}, right={rec.right_boundary_status}, "
            f"center={rec.lane_center_status}, overall={rec.overall_status}"
        )
        if rec.overall_status == "failed":
            print(f"    [FAILED] {rec.error_message}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
