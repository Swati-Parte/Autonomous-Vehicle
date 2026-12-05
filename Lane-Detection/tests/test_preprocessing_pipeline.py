"""Comprehensive tests for preprocessing_pipeline.py (Phase 2).

All tests run inside isolated temporary directories so original project
images and other team scripts remain untouched.
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import preprocessing_pipeline as pp


def _make_lane_like_bgr(height: int, width: int) -> np.ndarray:
    """Create a synthetic BGR test image with high-contrast lane-like stripes."""
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    cv2.line(
        img,
        (int(width * 0.2), height - 1),
        (int(width * 0.45), int(height * 0.4)),
        (255, 255, 255),
        4,
    )
    cv2.line(
        img,
        (int(width * 0.8), height - 1),
        (int(width * 0.55), int(height * 0.4)),
        (0, 220, 255),
        4,
    )
    return img


def _make_grayscale_2d(height: int, width: int) -> np.ndarray:
    """Create a synthetic 2D grayscale test image."""
    gray = np.full((height, width), 30, dtype=np.uint8)
    cv2.rectangle(gray, (width // 4, height // 4), (3 * width // 4, 3 * height // 4), 220, 3)
    return gray


class TestPreprocessingPipeline(unittest.TestCase):
    """Test suite covering all Phase 2 requirements and failure modes."""

    def test_valid_colour_image_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "road_color.jpg"
            out_dir = tmp_path / "out"
            bgr = _make_lane_like_bgr(240, 320)
            self.assertTrue(cv2.imwrite(str(img_path), bgr))

            summary = pp.run_preprocessing_pipeline(img_path, output_dir=out_dir)

            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 0)

            record = summary["records"][0]
            self.assertEqual(record.filename, "road_color.jpg")
            self.assertEqual(record.input_dimensions, "240x320x3")
            self.assertEqual(record.grayscale_status, "success")
            self.assertEqual(record.blur_status, "success")
            self.assertEqual(record.canny_status, "success")
            self.assertEqual(record.overall_status, "success")
            self.assertEqual(record.error_message, "")

            for saved_path_str in (
                record.grayscale_output_path,
                record.blurred_output_path,
                record.edges_output_path,
            ):
                saved = Path(saved_path_str)
                self.assertTrue(saved.is_file())
                loaded = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.shape, (240, 320))

            edges = cv2.imread(record.edges_output_path, cv2.IMREAD_UNCHANGED)
            self.assertTrue(set(np.unique(edges).tolist()).issubset({0, 255}))

    def test_grayscale_input_image_and_3d_single_channel_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gray_path = tmp_path / "road_gray.png"
            out_dir = tmp_path / "out"
            gray = _make_grayscale_2d(180, 260)
            self.assertTrue(cv2.imwrite(str(gray_path), gray))

            summary = pp.run_preprocessing_pipeline(gray_path, output_dir=out_dir)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 0)

            record = summary["records"][0]
            self.assertEqual(record.input_dimensions, "180x260x1")
            self.assertEqual(record.overall_status, "success")

            saved_gray = cv2.imread(record.grayscale_output_path, cv2.IMREAD_UNCHANGED)
            self.assertEqual(saved_gray.shape, (180, 260))

            # Also verify 3D (H, W, 1) and BGRA (H, W, 4) in-memory conversions
            gray_3d = gray[:, :, np.newaxis]
            converted_3d = pp.convert_to_grayscale(gray_3d)
            self.assertEqual(converted_3d.shape, (180, 260))

            bgra = np.zeros((100, 120, 4), dtype=np.uint8)
            bgra[:, :, :3] = 180
            bgra[:, :, 3] = 255
            converted_bgra = pp.convert_to_grayscale(bgra)
            self.assertEqual(converted_bgra.shape, (100, 120))

    def test_multiple_images_different_dimensions_and_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            in_dir.mkdir()
            out_dir = tmp_path / "outputs" / "preprocessing"

            specs = [
                ("frame_a.jpg", (120, 160), True),
                ("frame_b.jpeg", (200, 350), True),
                ("frame_c.png", (360, 640), False),
                ("frame_d.bmp", (150, 220), True),
                ("same_stem.jpg", (100, 140), True),
                ("same_stem.png", (110, 150), True),
            ]
            for name, (h, w), is_color in specs:
                data = _make_lane_like_bgr(h, w) if is_color else _make_grayscale_2d(h, w)
                self.assertTrue(cv2.imwrite(str(in_dir / name), data))

            summary = pp.run_preprocessing_pipeline(in_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], len(specs))
            self.assertEqual(summary["succeeded"], len(specs))
            self.assertEqual(summary["failed"], 0)

            self.assertTrue((out_dir / "grayscale").is_dir())
            self.assertTrue((out_dir / "blurred").is_dir())
            self.assertTrue((out_dir / "edges").is_dir())
            self.assertTrue((out_dir / "processing_report.csv").is_file())

            with open(out_dir / "processing_report.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(specs))

            edge_paths = {row["edges_output_path"] for row in rows}
            self.assertEqual(len(edge_paths), len(specs))

            # Ensure dimensions match original images without resizing
            row_by_name = {row["filename"]: row for row in rows}
            for name, (h, w), is_color in specs:
                expected_c = 3 if is_color else 1
                self.assertEqual(row_by_name[name]["input_dimensions"], f"{h}x{w}x{expected_c}")
                edge_img = cv2.imread(row_by_name[name]["edges_output_path"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(edge_img.shape, (h, w))

    def test_empty_input_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "empty"):
                pp.run_preprocessing_pipeline(empty_dir, output_dir=Path(tmp) / "out")

    def test_corrupted_and_unsupported_files_recorded_in_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "mixed"
            in_dir.mkdir()
            out_dir = tmp_path / "out"

            # Valid image
            valid_path = in_dir / "good.png"
            cv2.imwrite(str(valid_path), _make_lane_like_bgr(120, 160))

            # Corrupted image (invalid bytes with .jpg extension)
            corrupt_path = in_dir / "corrupt.jpg"
            corrupt_path.write_bytes(b"not a valid jpeg binary stream")

            # Empty 0-byte image
            empty_img_path = in_dir / "zero_bytes.bmp"
            empty_img_path.write_bytes(b"")

            # Unsupported format
            unsupported_path = in_dir / "notes.txt"
            unsupported_path.write_text("hello", encoding="utf-8")

            summary = pp.run_preprocessing_pipeline(in_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], 4)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 3)

            with open(out_dir / "processing_report.csv", "r", encoding="utf-8") as f:
                rows = {row["filename"]: row for row in csv.DictReader(f)}

            self.assertEqual(rows["good.png"]["overall_status"], "success")
            self.assertEqual(rows["corrupt.jpg"]["overall_status"], "failed")
            self.assertIn("corrupted", rows["corrupt.jpg"]["error_message"].lower())
            self.assertEqual(rows["zero_bytes.bmp"]["overall_status"], "failed")
            self.assertEqual(rows["notes.txt"]["overall_status"], "failed")
            self.assertIn("unsupported", rows["notes.txt"]["error_message"].lower())

    def test_missing_input_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                pp.run_preprocessing_pipeline(missing, output_dir=Path(tmp) / "out")

    def test_invalid_gaussian_kernel_values(self) -> None:
        invalid_kernels = [
            0,
            -3,
            4,
            (3, 4),
            (4, 3),
            (5, 0),
            (-5, 5),
            (3.5, 3.5),
            True,
            (True, 5),
            (5, 5, 5),
        ]
        for kernel in invalid_kernels:
            with self.subTest(kernel=kernel):
                with self.assertRaises(ValueError):
                    pp.validate_gaussian_kernel(kernel)  # type: ignore[arg-type]

        # Valid kernels
        self.assertEqual(pp.validate_gaussian_kernel(5), (5, 5))
        self.assertEqual(pp.validate_gaussian_kernel((3, 7)), (3, 7))

    def test_invalid_canny_thresholds(self) -> None:
        invalid_pairs = [
            (150, 50),
            (100, 100),
            (-1, 100),
            (50, -10),
            (True, 100),
            (50, False),
            (math.nan, 100),
            (50, math.inf),
        ]
        for low, high in invalid_pairs:
            with self.subTest(low=low, high=high):
                with self.assertRaises(ValueError):
                    pp.validate_canny_thresholds(low, high)  # type: ignore[arg-type]

        # Valid pair
        self.assertEqual(pp.validate_canny_thresholds(50, 150), (50.0, 150.0))

    def test_output_directory_creation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = Path(tmp) / "not_a_directory"
            blocker_file.write_text("file blocking mkdir", encoding="utf-8")
            with self.assertRaises(OSError):
                pp.prepare_output_directories(blocker_file / "nested_out")

    def test_image_saving_failure_and_opencv_exception_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "sample.png"
            out_dir = tmp_path / "out"
            cv2.imwrite(str(img_path), _make_lane_like_bgr(120, 160))

            # Simulate cv2.imwrite returning False on the blur stage save
            original_imwrite = cv2.imwrite

            def fake_imwrite(path_str: str, img: np.ndarray) -> bool:
                if path_str.endswith("_blur.png"):
                    return False
                return original_imwrite(path_str, img)

            with patch.object(pp.cv2, "imwrite", side_effect=fake_imwrite):
                summary = pp.run_preprocessing_pipeline(img_path, output_dir=out_dir)

            self.assertEqual(summary["failed"], 1)
            rec = summary["records"][0]
            self.assertEqual(rec.grayscale_status, "success")
            self.assertEqual(rec.blur_status, "failed")
            self.assertEqual(rec.canny_status, "skipped")
            self.assertEqual(rec.overall_status, "failed")
            self.assertIn("blur stage error", rec.error_message.lower())

            # Simulate unexpected cv2.error in Canny
            with patch.object(pp.cv2, "Canny", side_effect=cv2.error("mocked OpenCV failure")):
                summary2 = pp.run_preprocessing_pipeline(img_path, output_dir=tmp_path / "out2")
            rec2 = summary2["records"][0]
            self.assertEqual(rec2.grayscale_status, "success")
            self.assertEqual(rec2.blur_status, "success")
            self.assertEqual(rec2.canny_status, "failed")
            self.assertEqual(rec2.overall_status, "failed")
            self.assertIn("mocked opencv failure", rec2.error_message.lower())

    def test_cli_execution_with_valid_and_invalid_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "cli_test.png"
            out_dir = tmp_path / "cli_out"
            cv2.imwrite(str(img_path), _make_lane_like_bgr(160, 240))

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "preprocessing_pipeline.py"),
                    "--input",
                    str(img_path),
                    "--output",
                    str(out_dir),
                    "--kernel",
                    "7",
                    "7",
                    "--canny-low",
                    "40",
                    "--canny-high",
                    "120",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            self.assertTrue((out_dir / "edges" / "cli_test_edges.png").is_file())
            self.assertTrue((out_dir / "processing_report.csv").is_file())

            bad_kernel_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "preprocessing_pipeline.py"),
                    "--input",
                    str(img_path),
                    "--output",
                    str(tmp_path / "bad_out"),
                    "--kernel",
                    "4",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_kernel_proc.returncode, 0)
            self.assertIn("positive odd integers", bad_kernel_proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
