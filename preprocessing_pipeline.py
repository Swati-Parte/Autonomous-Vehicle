"""Modular image preprocessing pipeline for lane detection (Phase 2).

Provides reusable functions and a CLI to execute:
1. Image loading & format validation (JPG, JPEG, PNG, BMP)
2. Grayscale conversion (BGR, BGRA, or already-grayscale inputs)
3. Gaussian blur with validated odd kernel dimensions
4. Canny edge detection with validated thresholds
5. Organized output saving and CSV processing/error reporting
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

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})

DEFAULT_GAUSSIAN_KERNEL: tuple[int, int] = (5, 5)
DEFAULT_GAUSSIAN_SIGMA: float = 0.0
DEFAULT_CANNY_LOW: float = 50.0
DEFAULT_CANNY_HIGH: float = 150.0


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration parameters for image preprocessing stages."""

    gaussian_kernel: tuple[int, int] | int = DEFAULT_GAUSSIAN_KERNEL
    gaussian_sigma: float = DEFAULT_GAUSSIAN_SIGMA
    canny_low: float = DEFAULT_CANNY_LOW
    canny_high: float = DEFAULT_CANNY_HIGH

    def validated(self) -> "PreprocessingConfig":
        """Return a normalized copy after validating all parameters."""
        kernel = validate_gaussian_kernel(self.gaussian_kernel)
        sigma = validate_gaussian_sigma(self.gaussian_sigma)
        low, high = validate_canny_thresholds(self.canny_low, self.canny_high)
        return PreprocessingConfig(
            gaussian_kernel=kernel,
            gaussian_sigma=sigma,
            canny_low=low,
            canny_high=high,
        )


@dataclass(frozen=True)
class StageDirectories:
    """Output directory layout for preprocessing artifacts."""

    base_dir: Path
    grayscale_dir: Path
    blurred_dir: Path
    edges_dir: Path
    report_path: Path


@dataclass(frozen=True)
class ImageProcessingRecord:
    """Execution summary and status record for one input file."""

    filename: str
    input_dimensions: str
    grayscale_status: str
    blur_status: str
    canny_status: str
    grayscale_output_path: str
    blurred_output_path: str
    edges_output_path: str
    overall_status: str
    error_message: str


def _is_real_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    """Return True if value is a finite int/float and not a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def validate_gaussian_kernel(kernel_size: tuple[int, int] | Sequence[int] | int) -> tuple[int, int]:
    """Validate and normalize Gaussian kernel size to a positive odd (kx, ky) tuple."""
    if _is_real_int(kernel_size):
        dims = (int(kernel_size), int(kernel_size))
    elif isinstance(kernel_size, (tuple, list)) and len(kernel_size) == 2:
        if not (_is_real_int(kernel_size[0]) and _is_real_int(kernel_size[1])):
            raise ValueError(f"Gaussian kernel dimensions must be integers, got {kernel_size!r}.")
        dims = (int(kernel_size[0]), int(kernel_size[1]))
    else:
        raise ValueError(
            f"Gaussian kernel must be an integer or a 2-element (kx, ky) sequence, got {kernel_size!r}."
        )

    for dim in dims:
        if dim <= 0 or dim % 2 == 0:
            raise ValueError(
                f"Gaussian kernel dimensions must be positive odd integers, got {dims!r}."
            )
    return dims


def validate_gaussian_sigma(sigma_x: float) -> float:
    """Validate Gaussian blur standard deviation (must be finite and >= 0)."""
    if not _is_real_number(sigma_x) or float(sigma_x) < 0.0:
        raise ValueError(f"Gaussian sigma must be a non-negative finite number, got {sigma_x!r}.")
    return float(sigma_x)


def validate_canny_thresholds(low_threshold: float, high_threshold: float) -> tuple[float, float]:
    """Validate Canny lower and upper thresholds."""
    if not _is_real_number(low_threshold) or not _is_real_number(high_threshold):
        raise ValueError(
            f"Canny thresholds must be finite numbers, got low={low_threshold!r}, high={high_threshold!r}."
        )

    low = float(low_threshold)
    high = float(high_threshold)

    if low < 0.0 or high < 0.0:
        raise ValueError(
            f"Canny thresholds must be non-negative, got low={low}, high={high}."
        )
    if high <= low:
        raise ValueError(
            f"Canny upper threshold must be greater than lower threshold, got low={low}, high={high}."
        )
    return low, high


def prepare_output_directories(output_dir: str | Path) -> StageDirectories:
    """Create stage output folders and return resolved StageDirectories."""
    base_dir = Path(output_dir).resolve()
    grayscale_dir = base_dir / "grayscale"
    blurred_dir = base_dir / "blurred"
    edges_dir = base_dir / "edges"
    report_path = base_dir / "processing_report.csv"

    try:
        for directory in (base_dir, grayscale_dir, blurred_dir, edges_dir):
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create output directories under '{base_dir}': {exc}") from exc

    return StageDirectories(
        base_dir=base_dir,
        grayscale_dir=grayscale_dir,
        blurred_dir=blurred_dir,
        edges_dir=edges_dir,
        report_path=report_path,
    )


def collect_input_files(input_path: str | Path, recursive: bool = False) -> list[Path]:
    """Validate input path and return a sorted list of files to process."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: '{target}'.")

    if target.is_file():
        return [target]

    if not target.is_dir():
        raise ValueError(f"Input path is neither a file nor a directory: '{target}'.")

    iterator = target.rglob("*") if recursive else target.iterdir()
    files = sorted(
        (p for p in iterator if p.is_file()),
        key=lambda p: str(p).lower(),
    )

    if not files:
        raise ValueError(f"Input folder is empty: '{target}'.")

    return files


def build_output_stems(files: Sequence[Path], input_root: Path | None = None) -> dict[Path, str]:
    """Generate consistent, collision-free output filename stems for input files."""
    stems: dict[Path, str] = {}
    stem_counts: dict[str, int] = {}

    for path in files:
        key = path.stem.lower()
        stem_counts[key] = stem_counts.get(key, 0) + 1

    used: set[str] = set()
    for path in files:
        base_stem = path.stem
        if stem_counts[path.stem.lower()] > 1:
            ext_tag = path.suffix.lstrip(".").lower() or "file"
            candidate = f"{base_stem}_{ext_tag}"
            if candidate.lower() in used and input_root is not None:
                try:
                    rel_parent = path.parent.relative_to(input_root)
                    if str(rel_parent) != ".":
                        prefix = "_".join(rel_parent.parts)
                        candidate = f"{prefix}_{candidate}"
                except ValueError:
                    pass
        else:
            candidate = base_stem

        unique_candidate = candidate
        counter = 2
        while unique_candidate.lower() in used:
            unique_candidate = f"{candidate}_{counter}"
            counter += 1

        used.add(unique_candidate.lower())
        stems[path] = unique_candidate

    return stems


def format_dimensions(image: np.ndarray) -> str:
    """Format image shape as 'HxWxC'."""
    if image.ndim == 2:
        height, width = image.shape
        return f"{height}x{width}x1"
    if image.ndim == 3:
        height, width, channels = image.shape
        return f"{height}x{width}x{channels}"
    return "x".join(str(dim) for dim in image.shape)


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk while preserving channel count and validating format."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: '{path}'.")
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
        raise ValueError(f"Could not read or decode image (file may be corrupted): '{path.name}'.")

    return image


def _ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Ensure image dtype is uint8 for downstream OpenCV filtering and Canny."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image >> 8).astype(np.uint8)
    raise ValueError(f"Unsupported image dtype '{image.dtype}'; expected uint8 or uint16.")


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA images to single-channel uint8 grayscale, or pass through grayscale safely."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image array is empty or invalid.")

    normalized = _ensure_uint8(image)

    if normalized.ndim == 2:
        return normalized.copy()

    if normalized.ndim == 3:
        channels = normalized.shape[2]
        if channels == 1:
            return normalized[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(normalized, cv2.COLOR_BGRA2GRAY)

    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}.")


def apply_gaussian_blur(
    gray_image: np.ndarray,
    kernel_size: tuple[int, int] | int = DEFAULT_GAUSSIAN_KERNEL,
    sigma_x: float = DEFAULT_GAUSSIAN_SIGMA,
) -> np.ndarray:
    """Apply Gaussian blur to a single-channel grayscale image."""
    if not isinstance(gray_image, np.ndarray) or gray_image.size == 0:
        raise ValueError("Input grayscale image array is empty or invalid.")

    if gray_image.ndim == 3 and gray_image.shape[2] == 1:
        gray_2d = gray_image[:, :, 0]
    elif gray_image.ndim == 2:
        gray_2d = gray_image
    else:
        raise ValueError(f"Gaussian blur expects a 2D grayscale image, got shape {gray_image.shape}.")

    kernel = validate_gaussian_kernel(kernel_size)
    sigma = validate_gaussian_sigma(sigma_x)
    return cv2.GaussianBlur(gray_2d, kernel, sigma)


def apply_canny_edge_detection(
    blurred_image: np.ndarray,
    low_threshold: float = DEFAULT_CANNY_LOW,
    high_threshold: float = DEFAULT_CANNY_HIGH,
) -> np.ndarray:
    """Run Canny edge detection on a 2D uint8 blurred grayscale image."""
    if not isinstance(blurred_image, np.ndarray) or blurred_image.size == 0:
        raise ValueError("Input blurred image array is empty or invalid.")

    if blurred_image.ndim != 2:
        raise ValueError(
            f"Canny edge detection expects a 2D grayscale image, got shape {blurred_image.shape}."
        )
    if blurred_image.dtype != np.uint8:
        raise ValueError(
            f"Canny edge detection expects uint8 dtype, got {blurred_image.dtype}."
        )

    low, high = validate_canny_thresholds(low_threshold, high_threshold)
    return cv2.Canny(blurred_image, low, high)


def save_stage_image(output_path: Path, image: np.ndarray, source_path: Path | None = None) -> Path:
    """Write a processed stage image to disk without overwriting the source file."""
    resolved_output = output_path.resolve()
    if source_path is not None and resolved_output == source_path.resolve():
        raise ValueError(f"Refusing to overwrite original input file: '{source_path}'.")

    try:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(resolved_output), image)
    except (cv2.error, OSError) as exc:
        raise OSError(f"Failed to write image '{resolved_output}': {exc}") from exc

    if not ok or not resolved_output.is_file() or resolved_output.stat().st_size == 0:
        raise OSError(f"OpenCV could not save image to '{resolved_output}'.")

    return resolved_output


def process_single_image(
    image_path: str | Path,
    stage_dirs: StageDirectories,
    config: PreprocessingConfig,
    output_stem: str | None = None,
) -> ImageProcessingRecord:
    """Run all preprocessing stages for one image and record exact stage outcomes."""
    path = Path(image_path)
    validated_config = config.validated()
    stem = output_stem if output_stem else path.stem

    input_dims = ""
    gray_status = "skipped"
    blur_status = "skipped"
    canny_status = "skipped"
    gray_out_str = ""
    blur_out_str = ""
    edge_out_str = ""

    # Stage 1: Load image
    try:
        image = load_image(path)
        input_dims = format_dimensions(image)
    except Exception as exc:
        return ImageProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            grayscale_status="failed",
            blur_status=blur_status,
            canny_status=canny_status,
            grayscale_output_path=gray_out_str,
            blurred_output_path=blur_out_str,
            edges_output_path=edge_out_str,
            overall_status="failed",
            error_message=str(exc),
        )

    # Stage 2: Grayscale conversion + save
    try:
        gray = convert_to_grayscale(image)
        gray_path = save_stage_image(
            stage_dirs.grayscale_dir / f"{stem}_gray.png",
            gray,
            source_path=path,
        )
        gray_status = "success"
        gray_out_str = str(gray_path)
    except Exception as exc:
        return ImageProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            grayscale_status="failed",
            blur_status=blur_status,
            canny_status=canny_status,
            grayscale_output_path=gray_out_str,
            blurred_output_path=blur_out_str,
            edges_output_path=edge_out_str,
            overall_status="failed",
            error_message=f"Grayscale stage error: {exc}",
        )

    # Stage 3: Gaussian blur + save
    try:
        blurred = apply_gaussian_blur(
            gray,
            kernel_size=validated_config.gaussian_kernel,
            sigma_x=validated_config.gaussian_sigma,
        )
        blur_path = save_stage_image(
            stage_dirs.blurred_dir / f"{stem}_blur.png",
            blurred,
            source_path=path,
        )
        blur_status = "success"
        blur_out_str = str(blur_path)
    except Exception as exc:
        return ImageProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            grayscale_status=gray_status,
            blur_status="failed",
            canny_status=canny_status,
            grayscale_output_path=gray_out_str,
            blurred_output_path=blur_out_str,
            edges_output_path=edge_out_str,
            overall_status="failed",
            error_message=f"Gaussian blur stage error: {exc}",
        )

    # Stage 4: Canny edge detection + save
    try:
        edges = apply_canny_edge_detection(
            blurred,
            low_threshold=validated_config.canny_low,
            high_threshold=validated_config.canny_high,
        )
        edge_path = save_stage_image(
            stage_dirs.edges_dir / f"{stem}_edges.png",
            edges,
            source_path=path,
        )
        canny_status = "success"
        edge_out_str = str(edge_path)
    except Exception as exc:
        return ImageProcessingRecord(
            filename=path.name,
            input_dimensions=input_dims,
            grayscale_status=gray_status,
            blur_status=blur_status,
            canny_status="failed",
            grayscale_output_path=gray_out_str,
            blurred_output_path=blur_out_str,
            edges_output_path=edge_out_str,
            overall_status="failed",
            error_message=f"Canny edge stage error: {exc}",
        )

    return ImageProcessingRecord(
        filename=path.name,
        input_dimensions=input_dims,
        grayscale_status=gray_status,
        blur_status=blur_status,
        canny_status=canny_status,
        grayscale_output_path=gray_out_str,
        blurred_output_path=blur_out_str,
        edges_output_path=edge_out_str,
        overall_status="success",
        error_message="",
    )


def write_processing_report(report_path: Path, records: Iterable[ImageProcessingRecord]) -> Path:
    """Write preprocessing execution status rows to a CSV report."""
    headers = [
        "filename",
        "input_dimensions",
        "grayscale_status",
        "blur_status",
        "canny_status",
        "grayscale_output_path",
        "blurred_output_path",
        "edges_output_path",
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
                    rec.grayscale_status,
                    rec.blur_status,
                    rec.canny_status,
                    rec.grayscale_output_path,
                    rec.blurred_output_path,
                    rec.edges_output_path,
                    rec.overall_status,
                    rec.error_message,
                ])
    except OSError as exc:
        raise OSError(f"Failed to write processing report '{report_path}': {exc}") from exc

    return report_path


def run_preprocessing_pipeline(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    config: PreprocessingConfig | None = None,
    recursive: bool = False,
) -> dict[str, object]:
    """Execute the full preprocessing pipeline on a single image or image folder."""
    validated_config = (config or PreprocessingConfig()).validated()

    input_target = Path(input_path)
    files = collect_input_files(input_target, recursive=recursive)

    resolved_output = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "outputs" / "preprocessing"
    )
    stage_dirs = prepare_output_directories(resolved_output)

    input_root = input_target if input_target.is_dir() else input_target.parent
    stems = build_output_stems(files, input_root=input_root)

    records: list[ImageProcessingRecord] = []
    for file_path in files:
        record = process_single_image(
            image_path=file_path,
            stage_dirs=stage_dirs,
            config=validated_config,
            output_stem=stems[file_path],
        )
        records.append(record)

    write_processing_report(stage_dirs.report_path, records)

    succeeded = sum(1 for r in records if r.overall_status == "success")
    failed = len(records) - succeeded

    return {
        "total": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "output_dir": stage_dirs.base_dir,
        "report_path": stage_dirs.report_path,
        "records": records,
    }


def _parse_kernel_arg(values: Sequence[int]) -> tuple[int, int]:
    """Convert 1 or 2 CLI integers into a (kx, ky) tuple for validation."""
    if len(values) == 1:
        return (values[0], values[0])
    if len(values) == 2:
        return (values[0], values[1])
    raise ValueError(f"--kernel expects 1 or 2 integers, got {len(values)}: {list(values)}")


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the preprocessing pipeline."""
    default_input = Path(__file__).resolve().parent / "images"
    default_output = Path(__file__).resolve().parent / "outputs" / "preprocessing"

    parser = argparse.ArgumentParser(
        description="Run Phase 2 image preprocessing (load, grayscale, Gaussian blur, Canny edges)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=default_input,
        help=f"Path to an image file or folder (default: {default_input}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output,
        help=f"Base output directory (default: {default_output}).",
    )
    parser.add_argument(
        "-k",
        "--kernel",
        type=int,
        nargs="+",
        default=list(DEFAULT_GAUSSIAN_KERNEL),
        help="Gaussian blur kernel size: 1 int (N -> NxN) or 2 ints (KX KY). Default: 5 5.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=DEFAULT_GAUSSIAN_SIGMA,
        help=f"Gaussian blur sigmaX (default: {DEFAULT_GAUSSIAN_SIGMA}).",
    )
    parser.add_argument(
        "--canny-low",
        type=float,
        default=DEFAULT_CANNY_LOW,
        help=f"Canny lower threshold (default: {DEFAULT_CANNY_LOW}).",
    )
    parser.add_argument(
        "--canny-high",
        type=float,
        default=DEFAULT_CANNY_HIGH,
        help=f"Canny upper threshold (default: {DEFAULT_CANNY_HIGH}).",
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
        kernel_tuple = _parse_kernel_arg(args.kernel)
        config = PreprocessingConfig(
            gaussian_kernel=kernel_tuple,
            gaussian_sigma=args.sigma,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
        ).validated()

        summary = run_preprocessing_pipeline(
            input_path=args.input,
            output_dir=args.output,
            config=config,
            recursive=args.recursive,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected pipeline failure: {exc}", file=sys.stderr)
        return 1

    print("===== PREPROCESSING PIPELINE SUMMARY =====")
    print(f"Total files : {summary['total']}")
    print(f"Succeeded   : {summary['succeeded']}")
    print(f"Failed      : {summary['failed']}")
    print(f"Output dir  : {summary['output_dir']}")
    print(f"Report CSV  : {summary['report_path']}")

    records: list[ImageProcessingRecord] = summary["records"]  # type: ignore[assignment]
    for rec in records:
        if rec.overall_status == "failed":
            print(f"[FAILED] {rec.filename}: {rec.error_message}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
