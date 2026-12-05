"""Comprehensive automated tests for lane_detection_pipeline.py (Phase 4)."""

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

import lane_detection_pipeline as ld


def _make_synthetic_road(
    height: int,
    width: int,
    draw_left: bool = True,
    draw_right: bool = True,
    add_horizontal_noise: bool = False,
    add_short_segments: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a matching (BGR image, 2D uint8 masked_edges) straight-road synthetic pair."""
    bgr = np.full((height, width, 3), 50, dtype=np.uint8)
    edges = np.zeros((height, width), dtype=np.uint8)

    y_bottom = height - 1
    y_top = int(round(0.56 * (height - 1)))

    if draw_left:
        p1 = (int(round(width * 0.15)), y_bottom)
        p2 = (int(round(width * 0.42)), y_top)
        cv2.line(bgr, p1, p2, (255, 255, 255), 3)
        cv2.line(edges, p1, p2, 255, 2)

    if draw_right:
        p1 = (int(round(width * 0.85)), y_bottom)
        p2 = (int(round(width * 0.58)), y_top)
        cv2.line(bgr, p1, p2, (255, 255, 255), 3)
        cv2.line(edges, p1, p2, 255, 2)

    if add_horizontal_noise:
        for frac in (0.68, 0.78, 0.88):
            y_row = int(height * frac)
            cv2.line(edges, (int(width * 0.15), y_row), (int(width * 0.85), y_row), 255, 2)

    if add_short_segments:
        # Short 12px diagonal fragments that should be rejected
        for x_off in (0.30, 0.48, 0.70):
            cx = int(width * x_off)
            cy = int(height * 0.75)
            cv2.line(edges, (cx, cy), (cx + 8, cy - 8), 255, 2)

    return bgr, edges


class TestLaneDetectionPipeline(unittest.TestCase):
    """Test suite covering all Phase 4 requirements and edge cases."""

    def test_both_actual_project_images_in_temp_output(self) -> None:
        masked_dir = PROJECT_ROOT / "outputs" / "roi" / "masked_edges"
        edges_dir = PROJECT_ROOT / "outputs" / "preprocessing" / "edges"
        images_dir = PROJECT_ROOT / "images"
        if not masked_dir.is_dir():
            self.skipTest("Phase 3 masked_edges outputs not present")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "lane_detection"
            summary = ld.run_lane_detection_pipeline(
                masked_edges_input=masked_dir,
                images_dir=images_dir,
                output_dir=out_dir,
                phase2_edges_dir=edges_dir,
            )

            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 0)

            for rec in summary["records"]:
                self.assertEqual(rec.processing_status, "success")
                self.assertTrue(Path(rec.roi_debug_path).is_file())
                self.assertTrue(Path(rec.hough_segments_path).is_file())
                self.assertTrue(Path(rec.lane_overlay_path).is_file())

    def test_synthetic_straight_road_both_boundaries_and_noise_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            bgr, edges = _make_synthetic_road(
                360,
                640,
                draw_left=True,
                draw_right=True,
                add_horizontal_noise=True,
                add_short_segments=True,
            )
            cv2.imwrite(str(img_dir / "straight.png"), bgr)
            cv2.imwrite(str(edge_dir / "straight_masked_edges.png"), edges)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 0)

            rec = summary["records"][0]
            self.assertEqual(rec.left_boundary_status, "detected")
            self.assertEqual(rec.right_boundary_status, "detected")
            self.assertEqual(rec.lane_center_status, "estimated")
            self.assertGreater(rec.hough_segments_count, 0)

            # Verify horizontal lines & short fragments were rejected cleanly
            segs = ld.detect_hough_segments(edges, ld.HoughConfig())
            left_s, right_s, rejected_s = ld.filter_and_classify_segments(
                segs, (360, 640), ld.LaneDetectionConfig()
            )
            self.assertGreater(len(left_s), 0)
            self.assertGreater(len(right_s), 0)
            self.assertTrue(any(r.reject_reason == "horizontal noise" for r in rejected_s))

    def test_no_detected_lines_empty_edge_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            bgr, edges = _make_synthetic_road(240, 320, draw_left=False, draw_right=False)
            cv2.imwrite(str(img_dir / "empty_edges.png"), bgr)
            cv2.imwrite(str(edge_dir / "empty_edges_masked_edges.png"), edges)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            self.assertEqual(summary["succeeded"], 1)
            rec = summary["records"][0]
            self.assertEqual(rec.hough_segments_count, 0)
            self.assertEqual(rec.left_boundary_status, "not_detected")
            self.assertEqual(rec.right_boundary_status, "not_detected")
            self.assertEqual(rec.lane_center_status, "not_estimated_missing_boundary")

    def test_only_left_boundary_and_only_right_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            bgr_l, edge_l = _make_synthetic_road(360, 640, draw_left=True, draw_right=False)
            cv2.imwrite(str(img_dir / "only_left.png"), bgr_l)
            cv2.imwrite(str(edge_dir / "only_left_masked_edges.png"), edge_l)

            bgr_r, edge_r = _make_synthetic_road(360, 640, draw_left=False, draw_right=True)
            cv2.imwrite(str(img_dir / "only_right.png"), bgr_r)
            cv2.imwrite(str(edge_dir / "only_right_masked_edges.png"), edge_r)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)

            by_name = {r.filename: r for r in summary["records"]}
            left_rec = by_name["only_left_masked_edges.png"]
            self.assertEqual(left_rec.left_boundary_status, "detected")
            self.assertEqual(left_rec.right_boundary_status, "not_detected")
            self.assertEqual(left_rec.lane_center_status, "not_estimated_missing_boundary")

            right_rec = by_name["only_right_masked_edges.png"]
            self.assertEqual(right_rec.left_boundary_status, "not_detected")
            self.assertEqual(right_rec.right_boundary_status, "detected")
            self.assertEqual(right_rec.lane_center_status, "not_estimated_missing_boundary")

    def test_curved_boundary_rejected_instead_of_misleading_straight_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            h, w = 480, 640
            bgr = np.full((h, w, 3), 40, dtype=np.uint8)
            edges = np.zeros((h, w), dtype=np.uint8)
            # Strongly curved right boundary: equal-length piecewise curve bending smoothly
            pts = np.array(
                [
                    [int(w * 0.90), h - 1],
                    [int(w * 0.68), int(h * 0.85)],
                    [int(w * 0.57), int(h * 0.70)],
                    [int(w * 0.59), int(h * 0.55)],
                ],
                dtype=np.int32,
            )
            cv2.polylines(edges, [pts], False, 255, 2)
            cv2.imwrite(str(img_dir / "curved.png"), bgr)
            cv2.imwrite(str(edge_dir / "curved_masked_edges.png"), edges)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            rec = summary["records"][0]
            self.assertEqual(rec.processing_status, "success")
            self.assertEqual(rec.right_boundary_status, "curved_not_fitted")
            self.assertEqual(rec.lane_center_status, "not_estimated_curved")

    def test_different_image_resolutions(self) -> None:
        resolutions = [(240, 320), (360, 640), (720, 1280), (480, 360)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            for idx, (h, w) in enumerate(resolutions):
                bgr, edges = _make_synthetic_road(h, w, draw_left=True, draw_right=True)
                cv2.imwrite(str(img_dir / f"res_{idx}.png"), bgr)
                cv2.imwrite(str(edge_dir / f"res_{idx}_masked_edges.png"), edges)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            self.assertEqual(summary["succeeded"], len(resolutions))
            self.assertEqual(summary["failed"], 0)

            for rec, (h, w) in zip(summary["records"], resolutions):
                self.assertEqual(rec.input_dimensions, f"{h}x{w}x3")
                self.assertEqual(rec.left_boundary_status, "detected")
                self.assertEqual(rec.right_boundary_status, "detected")
                self.assertEqual(rec.lane_center_status, "estimated")
                overlay = cv2.imread(rec.lane_overlay_path, cv2.IMREAD_UNCHANGED)
                self.assertEqual(overlay.shape, (h, w, 3))

    def test_missing_or_corrupted_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            # Missing edge directory
            with self.assertRaises(FileNotFoundError):
                ld.run_lane_detection_pipeline(tmp_path / "missing_edges", img_dir, output_dir=out_dir)

            # Corrupted edge file, missing matching original image, and valid file
            bgr, edges = _make_synthetic_road(240, 320)
            cv2.imwrite(str(img_dir / "ok.png"), bgr)
            cv2.imwrite(str(edge_dir / "ok_masked_edges.png"), edges)

            # Missing images directory
            with self.assertRaises(FileNotFoundError):
                ld.run_lane_detection_pipeline(edge_dir, tmp_path / "missing_imgs", output_dir=out_dir)

            cv2.imwrite(str(img_dir / "corrupt.png"), bgr)
            (edge_dir / "corrupt_masked_edges.png").write_bytes(b"corrupt")

            cv2.imwrite(str(edge_dir / "no_orig_masked_edges.png"), edges)

            summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)
            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 2)

            with open(out_dir / "lane_detection_report.csv", "r", encoding="utf-8") as f:
                rows = {r["filename"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["ok_masked_edges.png"]["processing_status"], "success")
            self.assertEqual(rows["corrupt_masked_edges.png"]["processing_status"], "failed")
            self.assertEqual(rows["no_orig_masked_edges.png"]["processing_status"], "failed")

    def test_invalid_hough_parameters(self) -> None:
        bad_configs = [
            ld.HoughConfig(rho=0.0),
            ld.HoughConfig(rho=-1.0),
            ld.HoughConfig(theta=0.0),
            ld.HoughConfig(theta=math.nan),
            ld.HoughConfig(threshold=0),
            ld.HoughConfig(threshold=True),  # type: ignore[arg-type]
            ld.HoughConfig(min_line_length=0.0),
            ld.HoughConfig(max_line_gap=-5.0),
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    cfg.validated()

    def test_output_saving_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            bgr, edges = _make_synthetic_road(240, 320)
            cv2.imwrite(str(img_dir / "save_fail.png"), bgr)
            cv2.imwrite(str(edge_dir / "save_fail_masked_edges.png"), edges)

            original_imwrite = cv2.imwrite

            def fail_lane_overlay(path_str: str, img: np.ndarray) -> bool:
                if path_str.endswith("_lane_overlay.png"):
                    return False
                return original_imwrite(path_str, img)

            with patch.object(ld.cv2, "imwrite", side_effect=fail_lane_overlay):
                summary = ld.run_lane_detection_pipeline(edge_dir, img_dir, output_dir=out_dir)

            self.assertEqual(summary["succeeded"], 0)
            self.assertEqual(summary["failed"], 1)
            rec = summary["records"][0]
            self.assertEqual(rec.processing_status, "failed")
            self.assertIn("save error", rec.error_message.lower())

    def test_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            edge_dir = tmp_path / "masked_edges"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            edge_dir.mkdir()

            bgr, edges = _make_synthetic_road(360, 640)
            cv2.imwrite(str(img_dir / "cli_road.png"), bgr)
            cv2.imwrite(str(edge_dir / "cli_road_masked_edges.png"), edges)

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "lane_detection_pipeline.py"),
                    "--input",
                    str(edge_dir),
                    "--images-dir",
                    str(img_dir),
                    "--output",
                    str(out_dir),
                    "--threshold",
                    "30",
                    "--min-line-length",
                    "35",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            self.assertTrue((out_dir / "roi_debug" / "cli_road_roi_debug.png").is_file())
            self.assertTrue((out_dir / "hough_segments" / "cli_road_hough_segments.png").is_file())
            self.assertTrue((out_dir / "lane_overlays" / "cli_road_lane_overlay.png").is_file())
            self.assertTrue((out_dir / "lane_detection_report.csv").is_file())

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "lane_detection_pipeline.py"),
                    "--input",
                    str(edge_dir),
                    "--images-dir",
                    str(img_dir),
                    "--output",
                    str(tmp_path / "bad_out"),
                    "--threshold",
                    "0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("threshold", bad_proc.stderr.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
