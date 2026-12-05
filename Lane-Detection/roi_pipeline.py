"""Modular Region of Interest (ROI) masking pipeline for lane detection (Phase 3).

Takes Canny edge images (e.g. from Phase 2 `outputs/preprocessing/edges/`),
generates a normalized polygon mask matching each input's dimensions, applies
bitwise AND masking, and writes organized masks, masked edge maps, and a CSV report.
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
    save_stage_image,
)

# 6-point wide road-apron polygon normalized to (x_norm, y_norm) in [0.0, 1.0].
# Captures wide near-field road shoulders (including curved lanes) while masking out
# sky, overhead lines, and upper roadside foliage.
DEFAULT_ROI_POLYGON: tuple[tuple[float, float], ...] = (
    (0.00, 1.00),
    (0.00, 0.70),
    (0.35, 0.54),
    (0.65, 0.54),
    (1.00, 0.70),
    (1.00, 1.00),
)


@dataclass(frozen=True)
class ROIConfig:
    """Configuration for normalized polygon ROI masking."""

    normalized_polygon: tuple[tuple[float, float], ...] = DEFAULT_ROI_POLYGON

    def validated(self) -> "ROIConfig":
        """Return a validated copy of the ROI configuration."""
        return ROIConfig(normalized_polygon=validate_normalized_polygon(self.normalized_polygon))


@dataclass(frozen=True)
class ROIDirectories:
    """Output directory layout for Phase 3 ROI artifacts."""

    base_dir: Path
    masks_dir: Path
    masked_edges_dir: Path
    report_path: Path


@dataclass(frozen=True)
class ROIProcessingRecord:
    """Execution summary record for a single edge image."""

    filename: str
    input_dimensions: str
    mask_status: str
    apply_status: str
    roi_pixels: int
    retained_edge_pixels: int
    mask_output_path: str
    masked_edges_output_path: str
    overall_status: str
    error_message: str


def _is_real_number(value: object) -> bool:
    """Return True if value is a finite int/float and not a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _polygon_area(vertices: Sequence[tuple[float, float]]) -> float:
    """Compute signed area magnitude using the shoelace formula."""
    total = 0.0
    count = len(vertices)
    for idx in range(count):
        x1, y1 = vertices[idx]
        x2, y2 = vertices[(idx + 1) % count]
        total += (x1 * y2) - (x2 * y1)
    return abs(total) * 0.5


def validate_normalized_polygon(
    polygon: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    """Validate normalized (x, y) polygon vertices in [0.0, 1.0] with non-zero area."""
    if isinstance(polygon, (str, bytes)) or not isinstance(polygon, Sequence):
        raise ValueError(f"ROI polygon must be a sequence of (x, y) vertices, got {polygon!r}.")

    if len(polygon) < 3:
        raise ValueError(f"ROI polygon requires at least 3 vertices, got {len(polygon)}.")

    validated: list[tuple[float, float]] = []
    for index, point in enumerate(polygon):
        if isinstance(point, (str, bytes)) or not isinstance(point, Sequence) or len(point) != 2:
            raise ValueError(f"Polygon vertex {index} must be a (x, y) pair, got {point!r}.")

        raw_x, raw_y = point[0], point[1]
        if not (_is_real_number(raw_x) and _is_real_number(raw_y)):
            raise ValueError(
                f"Polygon vertex {index} coordinates must be finite numbers, got {point!r}."
            )

        x = float(raw_x)
        y = float(raw_y)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Polygon vertex {index} out of normalized [0.0, 1.0] range: ({x}, {y})."
            )
        validated.append((x, y))

    if _polygon_area(validated) <= 1e-9:
        raise ValueError("ROI polygon vertices are collinear or enclose zero area.")

    return tuple(validated)


def parse_polygon_string(text: str) -> tuple[tuple[float, float], ...]:
    """Parse CLI polygon string formatted as 'x1,y1 x2,y2 x3,y3 ...'."""
    tokens = [tok.strip() for tok in text.split() if tok.strip()]
    if not tokens:
        raise ValueError("Polygon string is empty.")

    vertices: list[tuple[float, float]] = []
    for token in tokens:
        parts = token.split(",")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid polygon vertex '{token}'. Expected 'x,y' pairs separated by spaces."
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"Non-numeric polygon coordinate in '{token}': {exc}") from exc
        vertices.append((x, y))

    return validate_normalized_polygon(vertices)


def prepare_roi_directories(output_dir: str | Path) -> ROIDirectories:
    """Create Phase 3 output folders and return resolved ROIDirectories."""
    base_dir = Path(output_dir).resolve()
    masks_dir = base_dir / "masks"
    masked_edges_dir = base_dir / "masked_edges"
    report_path = base_dir / "roi_report.csv"

    try:
        for directory in (base_dir, masks_dir, masked_edges_dir):
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create ROI output directories under '{base_dir}': {exc}") from exc

    return ROIDirectories(
        base_dir=base_dir,
        masks_dir=masks_dir,
        masked_edges_dir=masked_edges_dir,
        report_path=report_path,
    )


def load_edge_image(edge_path: str | Path) -> np.ndarray:
    """Load and validate a single-channel uint8 Canny edge image from disk."""
    path = Path(edge_path)
    if not path.exists():
        raise FileNotFoundError(f"Edge image file not found: '{path}'.")
    if not path.is_file():
        raise ValueError(f"Path is not a file: '{path}'.")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{suffix or '(none)'}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}."
        )

    try:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"OpenCV failed to decode '{path.name}': {exc}") from exc

    if image is None or image.size == 0:
        raise ValueError(f"Could not read or decode edge image (file may be corrupted): '{path.name}'.")

    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    elif image.ndim != 2:
        raise ValueError(
            f"Expected single-channel 2D edge image for '{path.name}', got shape {image.shape}."
        )

    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 edge image for '{path.name}', got dtype '{image.dtype}'.")

    height, width = image.shape
    if height < 2 or width < 2:
        raise ValueError(f"Edge image '{path.name}' is too small ({height}x{width}); minimum is 2x2.")

    return image


def resolve_polygon_vertices(
    width: int,
    height: int,
    normalized_polygon: Sequence[Sequence[float]] = DEFAULT_ROI_POLYGON,
) -> np.ndarray:
    """Convert normalized polygon coordinates into integer pixel vertices for (width, height)."""
    if not isinstance(width, (int, np.integer)) or isinstance(width, bool) or width < 2:
        raise ValueError(f"Image width must be an integer >= 2, got {width!r}.")
    if not isinstance(height, (int, np.integer)) or isinstance(height, bool) or height < 2:
        raise ValueError(f"Image height must be an integer >= 2, got {height!r}.")

    validated = validate_normalized_polygon(normalized_polygon)
    pixel_points = [
        (int(round(x_norm * (int(width) - 1))), int(round(y_norm * (int(height) - 1))))
        for x_norm, y_norm in validated
    ]
    return np.array([pixel_points], dtype=np.int32)


def create_roi_mask(
    image_shape: tuple[int, ...],
    normalized_polygon: Sequence[Sequence[float]] = DEFAULT_ROI_POLYGON,
) -> np.ndarray:
    """Create a binary uint8 ROI mask (0/255) matching image_shape height and width."""
    if not isinstance(image_shape, tuple) or len(image_shape) < 2:
        raise ValueError(f"Expected image_shape with at least (height, width), got {image_shape!r}.")

    height, width = image_shape[0], image_shape[1]
    polygon_pts = resolve_polygon_vertices(width=width, height=height, normalized_polygon=normalized_polygon)

    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    cv2.fillPoly(mask, polygon_pts, 255)

    if cv2.countNonZero(mask) == 0:
        raise ValueError("Generated ROI mask covers zero pixels for the given image dimensions.")

    return mask


def apply_roi_mask(edge_image: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Apply a binary ROI mask to a 2D uint8 edge image using bitwise AND."""
    if not isinstance(edge_image, np.ndarray) or edge_image.size == 0:
        raise ValueError("Edge image array is empty or invalid.")
    if not isinstance(roi_mask, np.ndarray) or roi_mask.size == 0:
        raise ValueError("ROI mask array is empty or invalid.")

    if edge_image.ndim != 2:
        raise ValueError(f"Edge image must be 2D, got shape {edge_image.shape}.")
    if roi_mask.ndim != 2:
        raise ValueError(f"ROI mask must be 2D, got shape {roi_mask.shape}.")
    if edge_image.shape != roi_mask.shape:
        raise ValueError(
            f"Dimension mismatch between edge image {edge_image.shape} and ROI mask {roi_mask.shape}."
        )
    if edge_image.dtype != np.uint8 or roi_mask.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 arrays, got edge={edge_image.dtype}, mask={roi_mask.dtype}."
        )

    return cv2.bitwise_and(edge_image, roi_mask)


def _derive_roi_stems(files: Sequence[Path], input_root: Path | None = None) -> dict[Path, str]:
    """Build collision-free output stems, stripping a trailing '_edges' suffix when present."""
    raw_stems = build_output_stems(files, input_root=input_root)
    cleaned: dict[Path, str] = {}
    used: set[str] = set()

    for path in files:
        stem = raw_stems[path]
        if stem.lower().endswith("_edges") and len(stem) > len("_edges"):
            candidate = stem[:-len("_edges")]
        else:
            candidate = stem

        unique_candidate = candidate
        counter = 2
        while unique_candidate.lower() in used:
            unique_candidate = f"{candidate}_{counter}"
            counter += 1

        used.add(unique_candidate.lower())
        cleaned[path] = unique_candidate

    return cleaned


def process_single_edge_image(
    edge_path: str | Path,
    roi_dirs: ROIDirectories,
    config: ROIConfig,
    output_stem: str | None = None,
) -> ROIProcessingRecord:
    """Generate and apply an ROI mask for one Canny edge image and record results."""
    path = Path(edge_path)
    validated_config = config.validated()
    stem = output_stem if output_stem else path.stem

    input_dims = ""
    mask_status = "skipped"
    apply_status = "skipped"
    mask_out_str = ""
    masked_out_str = ""
    roi_pixels = 0
    retained_edge_pixels = 0

    try:
        edge_image = load_edge_image(path)
        input_dims = format_dimensions(edge_image)
    except Exception as exc:
        return ROIProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            mask_status="failed",
            apply_status=apply_status,
            roi_pixels=0,
            retained_edge_pixels=0,
            mask_output_path="",
            masked_edges_output_path="",
            overall_status="failed",
            error_message=str(exc),
        )

    try:
        mask = create_roi_mask(
            image_shape=edge_image.shape,
            normalized_polygon=validated_config.normalized_polygon,
        )
        roi_pixels = int(cv2.countNonZero(mask))
        mask_path = save_stage_image(
            roi_dirs.masks_dir / f"{stem}_mask.png",
            mask,
            source_path=path,
        )
        mask_status = "success"
        mask_out_str = str(mask_path)
    except Exception as exc:
        return ROIProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            mask_status="failed",
            apply_status=apply_status,
            roi_pixels=0,
            retained_edge_pixels=0,
            mask_output_path="",
            masked_edges_output_path="",
            overall_status="failed",
            error_message=f"ROI mask creation/save error: {exc}",
        )

    try:
        masked_edges = apply_roi_mask(edge_image, mask)
        retained_edge_pixels = int(cv2.countNonZero(masked_edges))
        masked_path = save_stage_image(
            roi_dirs.masked_edges_dir / f"{stem}_masked_edges.png",
            masked_edges,
            source_path=path,
        )
        apply_status = "success"
        masked_out_str = str(masked_path)
    except Exception as exc:
        return ROIProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            mask_status=mask_status,
            apply_status="failed",
            roi_pixels=roi_pixels,
            retained_edge_pixels=0,
            mask_output_path=mask_out_str,
            masked_edges_output_path="",
            overall_status="failed",
            error_message=f"ROI mask application/save error: {exc}",
        )

    return ROIProcessingRecord(
        filename=path.name,
        input_dimensions=input_dims,
        mask_status=mask_status,
        apply_status=apply_status,
        roi_pixels=roi_pixels,
        retained_edge_pixels=retained_edge_pixels,
        mask_output_path=mask_out_str,
        masked_edges_output_path=masked_out_str,
        overall_status="success",
        error_message="",
    )


def write_roi_report(report_path: Path, records: Iterable[ROIProcessingRecord]) -> Path:
    """Write ROI masking execution status rows to roi_report.csv."""
    headers = [
        "filename",
        "input_dimensions",
        "mask_status",
        "apply_status",
        "roi_pixels",
        "retained_edge_pixels",
        "mask_output_path",
        "masked_edges_output_path",
        "overall_status",
        "error_message",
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
                    rec.mask_status,
                    rec.apply_status,
                    rec.roi_pixels,
                    rec.retained_edge_pixels,
                    rec.mask_output_path,
                    rec.masked_edges_output_path,
                    rec.overall_status,
                    rec.error_message,
                ])
    except OSError as exc:
        raise OSError(f"Failed to write ROI report '{report_path}': {exc}") from exc

    return report_path


def run_roi_pipeline(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    config: ROIConfig | None = None,
    recursive: bool = False,
) -> dict[str, object]:
    """Execute Phase 3 ROI masking on a single edge image or folder of edge images."""
    validated_config = (config or ROIConfig()).validated()

    input_target = Path(input_path)
    files = collect_input_files(input_target, recursive=recursive)

    resolved_output = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "outputs" / "roi"
    )
    roi_dirs = prepare_roi_directories(resolved_output)

    input_root = input_target if input_target.is_dir() else input_target.parent
    stems = _derive_roi_stems(files, input_root=input_root)

    records: list[ROIProcessingRecord] = []
    for file_path in files:
        record = process_single_edge_image(
            edge_path=file_path,
            roi_dirs=roi_dirs,
            config=validated_config,
            output_stem=stems[file_path],
        )
        records.append(record)

    write_roi_report(roi_dirs.report_path, records)

    succeeded = sum(1 for r in records if r.overall_status == "success")
    failed = len(records) - succeeded

    return {
        "total": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "output_dir": roi_dirs.base_dir,
        "report_path": roi_dirs.report_path,
        "records": records,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the Phase 3 ROI pipeline."""
    project_root = Path(__file__).resolve().parent
    default_input = project_root / "outputs" / "preprocessing" / "edges"
    default_output = project_root / "outputs" / "roi"

    parser = argparse.ArgumentParser(
        description="Run Phase 3 ROI masking on Canny edge images."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=default_input,
        help=f"Path to an edge image file or folder (default: {default_input}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output,
        help=f"Base ROI output directory (default: {default_output}).",
    )
    parser.add_argument(
        "-p",
        "--polygon",
        type=str,
        default=None,
        help="Optional normalized ROI polygon vertices as 'x1,y1 x2,y2 x3,y3 ...' in [0, 1].",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when --input is a folder.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on full success, 1 on any pipeline or file error."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        polygon = (
            parse_polygon_string(args.polygon)
            if args.polygon is not None
            else DEFAULT_ROI_POLYGON
        )
        config = ROIConfig(normalized_polygon=polygon).validated()
        summary = run_roi_pipeline(
            input_path=args.input,
            output_dir=args.output,
            config=config,
            recursive=args.recursive,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected ROI pipeline failure: {exc}", file=sys.stderr)
        return 1

    print("===== ROI MASKING PIPELINE SUMMARY =====")
    print(f"Total files : {summary['total']}")
    print(f"Succeeded   : {summary['succeeded']}")
    print(f"Failed      : {summary['failed']}")
    print(f"Output dir  : {summary['output_dir']}")
    print(f"Report CSV  : {summary['report_path']}")

    records: list[ROIProcessingRecord] = summary["records"]  # type: ignore[assignment]
    for rec in records:
        if rec.overall_status == "failed":
            print(f"[FAILED] {rec.filename}: {rec.error_message}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
