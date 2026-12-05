"""Automated tests for roi_pipeline.py (Phase 3)."""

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

import roi_pipeline as rp


def _make_synthetic_edge_map(height: int, width: int) -> np.ndarray:
    """Create a synthetic binary edge image with sky noise (top) and curved road edges (bottom)."""
    edges = np.zeros((height, width), dtype=np.uint8)
    # Unwanted top-half clutter (sky/trees)
    cv2.line(edges, (10, int(height * 0.15)), (width - 10, int(height * 0.25)), 255, 2)
    cv2.rectangle(
        edges,
        (int(width * 0.2), int(height * 0.1)),
        (int(width * 0.8), int(height * 0.4)),
        255,
        1,
    )
    # Lower road curved left and right boundaries
    cv2.line(
        edges,
        (int(width * 0.1), height - 1),
        (int(width * 0.42), int(height * 0.58)),
        255,
        2,
    )
    cv2.line(
        edges,
        (int(width * 0.9), height - 1),
        (int(width * 0.58), int(height * 0.58)),
        255,
        2,
    )
    return edges


class TestROIPipeline(unittest.TestCase):
    """Comprehensive test suite for Phase 3 ROI masking."""

    def test_synthetic_multiple_resolutions_preserve_shape_and_dtype(self) -> None:
        resolutions = [
            (120, 160),
            (360, 640),
            (720, 1280),
            (500, 350),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "edges"
            in_dir.mkdir()
            out_dir = tmp_path / "roi_out"

            for idx, (h, w) in enumerate(resolutions):
                edge = _make_synthetic_edge_map(h, w)
                self.assertTrue(cv2.imwrite(str(in_dir / f"road_{idx}_edges.png"), edge))

            summary = rp.run_roi_pipeline(in_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], len(resolutions))
            self.assertEqual(summary["succeeded"], len(resolutions))
            self.assertEqual(summary["failed"], 0)

            self.assertTrue((out_dir / "masks").is_dir())
            self.assertTrue((out_dir / "masked_edges").is_dir())
            self.assertTrue((out_dir / "roi_report.csv").is_file())

            with open(out_dir / "roi_report.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(resolutions))

            for idx, (h, w) in enumerate(resolutions):
                row = rows[idx]
                self.assertEqual(row["overall_status"], "success")
                self.assertEqual(row["input_dimensions"], f"{h}x{w}x1")

                mask = cv2.imread(row["mask_output_path"], cv2.IMREAD_UNCHANGED)
                masked = cv2.imread(row["masked_edges_output_path"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(mask.shape, (h, w))
                self.assertEqual(masked.shape, (h, w))
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(masked.dtype, np.uint8)
                self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))
                # Everything outside the mask must be strictly zero
                self.assertFalse(np.any(masked[mask == 0] != 0))
                # Upper clutter removed while lower lane edges retained
                self.assertGreater(int(cv2.countNonZero(masked)), 0)
                self.assertEqual(int(cv2.countNonZero(masked[: int(h * 0.45), :])), 0)

    def test_actual_project_preprocessed_edges_in_temp_output(self) -> None:
        real_edges_dir = PROJECT_ROOT / "outputs" / "preprocessing" / "edges"
        if not real_edges_dir.is_dir():
            self.skipTest("Phase 2 edge outputs not present")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "roi"
            summary = rp.run_roi_pipeline(real_edges_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 0)
            for rec in summary["records"]:
                self.assertEqual(rec.overall_status, "success")
                self.assertGreater(rec.roi_pixels, 0)
                self.assertGreater(rec.retained_edge_pixels, 0)
                self.assertTrue(Path(rec.mask_output_path).is_file())
                self.assertTrue(Path(rec.masked_edges_output_path).is_file())

    def test_empty_and_missing_input_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "empty"):
                rp.run_roi_pipeline(empty_dir, output_dir=tmp_path / "out")

            missing_dir = tmp_path / "missing"
            with self.assertRaises(FileNotFoundError):
                rp.run_roi_pipeline(missing_dir, output_dir=tmp_path / "out")

    def test_invalid_polygon_coordinates(self) -> None:
        invalid_polygons = [
            [(0.0, 1.0), (1.0, 1.0)],  # fewer than 3 vertices
            [(-0.1, 1.0), (1.0, 1.0), (0.5, 0.5)],  # < 0
            [(0.0, 1.0), (1.2, 1.0), (0.5, 0.5)],  # > 1
            [(0.0, 1.0), (math.nan, 1.0), (0.5, 0.5)],  # NaN
            [(True, 1.0), (1.0, 1.0), (0.5, 0.5)],  # bool
            [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)],  # collinear / zero area
            [(0.0, 1.0), (1.0,), (0.5, 0.5)],  # wrong tuple length
        ]
        for poly in invalid_polygons:
            with self.subTest(poly=poly):
                with self.assertRaises(ValueError):
                    rp.validate_normalized_polygon(poly)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            rp.parse_polygon_string("0,1 1,1 bad_token")

        custom_poly = rp.parse_polygon_string("0.05,1.0 0.95,1.0 0.6,0.55 0.4,0.55")
        self.assertEqual(len(custom_poly), 4)

    def test_corrupted_and_non_2d_edge_inputs_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            in_dir.mkdir()
            out_dir = tmp_path / "out"

            cv2.imwrite(str(in_dir / "valid.png"), _make_synthetic_edge_map(120, 160))
            (in_dir / "corrupt.png").write_bytes(b"broken png")
            # 3-channel color image is rejected as edge input
            color = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.imwrite(str(in_dir / "color_not_edges.png"), color)

            summary = rp.run_roi_pipeline(in_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 2)

            with open(out_dir / "roi_report.csv", "r", encoding="utf-8") as f:
                rows = {row["filename"]: row for row in csv.DictReader(f)}

            self.assertEqual(rows["valid.png"]["overall_status"], "success")
            self.assertEqual(rows["corrupt.png"]["overall_status"], "failed")
            self.assertEqual(rows["color_not_edges.png"]["overall_status"], "failed")
            self.assertIn("single-channel", rows["color_not_edges.png"]["error_message"].lower())

    def test_output_saving_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            edge_path = tmp_path / "edge.png"
            cv2.imwrite(str(edge_path), _make_synthetic_edge_map(180, 240))

            original_imwrite = cv2.imwrite

            def fail_mask_save(path_str: str, img: np.ndarray) -> bool:
                if path_str.endswith("_mask.png"):
                    return False
                return original_imwrite(path_str, img)

            with patch.object(rp.cv2, "imwrite", side_effect=fail_mask_save):
                summary1 = rp.run_roi_pipeline(edge_path, output_dir=tmp_path / "out1")
            rec1 = summary1["records"][0]
            self.assertEqual(rec1.mask_status, "failed")
            self.assertEqual(rec1.apply_status, "skipped")
            self.assertEqual(rec1.overall_status, "failed")

            def fail_masked_save(path_str: str, img: np.ndarray) -> bool:
                if path_str.endswith("_masked_edges.png"):
                    return False
                return original_imwrite(path_str, img)

            with patch.object(rp.cv2, "imwrite", side_effect=fail_masked_save):
                summary2 = rp.run_roi_pipeline(edge_path, output_dir=tmp_path / "out2")
            rec2 = summary2["records"][0]
            self.assertEqual(rec2.mask_status, "success")
            self.assertEqual(rec2.apply_status, "failed")
            self.assertEqual(rec2.overall_status, "failed")

    def test_cli_execution_with_custom_and_invalid_polygon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            edge_path = tmp_path / "cli_edge.png"
            out_dir = tmp_path / "cli_out"
            cv2.imwrite(str(edge_path), _make_synthetic_edge_map(200, 300))

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "roi_pipeline.py"),
                    "--input",
                    str(edge_path),
                    "--output",
                    str(out_dir),
                    "--polygon",
                    "0.05,1.0 0.95,1.0 0.65,0.55 0.35,0.55",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            self.assertTrue((out_dir / "masks" / "cli_edge_mask.png").is_file())
            self.assertTrue((out_dir / "masked_edges" / "cli_edge_masked_edges.png").is_file())
            self.assertTrue((out_dir / "roi_report.csv").is_file())

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "roi_pipeline.py"),
                    "--input",
                    str(edge_path),
                    "--output",
                    str(tmp_path / "bad_out"),
                    "--polygon",
                    "0,1 1.5,1 0.5,0.5",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("normalized", bad_proc.stderr.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
