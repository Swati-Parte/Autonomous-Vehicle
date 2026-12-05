"""Comprehensive automated tests for full_lane_pipeline.py (Phase 5)."""

from __future__ import annotations

import csv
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

import full_lane_pipeline as fp


def _make_straight_road_bgr(
    height: int,
    width: int,
    draw_left: bool = True,
    draw_right: bool = True,
) -> np.ndarray:
    """Create a synthetic dark asphalt BGR image with straight white lane lines."""
    img = np.full((height, width, 3), 35, dtype=np.uint8)
    y_bot = height - 1
    y_top = int(round(0.56 * (height - 1)))

    if draw_left:
        cv2.line(
            img,
            (int(round(width * 0.15)), y_bot),
            (int(round(width * 0.42)), y_top),
            (255, 255, 255),
            4,
        )
    if draw_right:
        cv2.line(
            img,
            (int(round(width * 0.85)), y_bot),
            (int(round(width * 0.58)), y_top),
            (255, 255, 255),
            4,
        )
    return img


def _make_curved_road_bgr(height: int, width: int) -> np.ndarray:
    """Create a synthetic dark road BGR image with smooth quadratic lane curves."""
    img = np.full((height, width, 3), 35, dtype=np.uint8)
    ys = np.linspace(int(height * 0.56), height - 1, num=80)
    t = (ys - ys[0]) / max(1.0, ys[-1] - ys[0])

    # Symmetric strongly curved quadratic parabola pair (~22 deg angle bend across ROI)
    left_xs = width * (0.44 - 0.50 * t + 0.22 * (t ** 2))
    right_xs = width * (0.56 + 0.50 * t - 0.22 * (t ** 2))

    left_pts = np.column_stack((left_xs, ys)).astype(np.int32)
    right_pts = np.column_stack((right_xs, ys)).astype(np.int32)
    cv2.polylines(img, [left_pts], False, (255, 255, 255), 4)
    cv2.polylines(img, [right_pts], False, (255, 255, 255), 4)
    return img


class TestFullLanePipeline(unittest.TestCase):
    """End-to-end integration test suite for Phase 5."""

    def test_both_actual_project_images_in_temp_output(self) -> None:
        images_dir = PROJECT_ROOT / "images"
        if not images_dir.is_dir():
            self.skipTest("Project images directory missing")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "full_lane_pipeline"
            summary = fp.run_full_pipeline(images_dir, output_dir=out_dir)

            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 0)
            self.assertTrue((out_dir / "preprocessing" / "grayscale").is_dir())
            self.assertTrue((out_dir / "preprocessing" / "blurred").is_dir())
            self.assertTrue((out_dir / "preprocessing" / "edges").is_dir())
            self.assertTrue((out_dir / "roi" / "masks").is_dir())
            self.assertTrue((out_dir / "roi" / "masked_edges").is_dir())
            self.assertTrue((out_dir / "roi" / "roi_debug").is_dir())
            self.assertTrue((out_dir / "lane_segments").is_dir())
            self.assertTrue((out_dir / "lane_overlays").is_dir())
            self.assertTrue((out_dir / "pipeline_report.csv").is_file())

    def test_synthetic_straight_and_curved_roads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            in_dir.mkdir()
            out_dir = tmp_path / "out"

            cv2.imwrite(str(in_dir / "straight_road.png"), _make_straight_road_bgr(360, 640))
            cv2.imwrite(str(in_dir / "curved_road.png"), _make_curved_road_bgr(400, 640))

            summary = fp.run_full_pipeline(in_dir, output_dir=out_dir)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 0)

            by_name = {r.filename: r for r in summary["records"]}

            straight_rec = by_name["straight_road.png"]
            self.assertEqual(straight_rec.detection_method, "straight")
            self.assertEqual(straight_rec.left_boundary_status, "detected")
            self.assertEqual(straight_rec.right_boundary_status, "detected")
            self.assertEqual(straight_rec.lane_center_status, "estimated")

            curved_rec = by_name["curved_road.png"]
            self.assertEqual(curved_rec.detection_method, "curved")
            self.assertEqual(curved_rec.left_boundary_status, "detected_curved")
            self.assertEqual(curved_rec.right_boundary_status, "detected_curved")
            self.assertEqual(curved_rec.lane_center_status, "estimated")

    def test_missing_boundaries_and_empty_road(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            in_dir.mkdir()
            out_dir = tmp_path / "out"

            cv2.imwrite(
                str(in_dir / "no_left.png"),
                _make_straight_road_bgr(360, 640, draw_left=False, draw_right=True),
            )
            cv2.imwrite(
                str(in_dir / "no_right.png"),
                _make_straight_road_bgr(360, 640, draw_left=True, draw_right=False),
            )
            cv2.imwrite(
                str(in_dir / "none.png"),
                _make_straight_road_bgr(360, 640, draw_left=False, draw_right=False),
            )

            summary = fp.run_full_pipeline(in_dir, output_dir=out_dir)
            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["succeeded"], 3)

            by_name = {r.filename: r for r in summary["records"]}
            self.assertEqual(by_name["no_left.png"].left_boundary_status, "not_detected")
            self.assertEqual(by_name["no_left.png"].right_boundary_status, "detected")
            self.assertEqual(by_name["no_left.png"].lane_center_status, "not_estimated_missing_boundary")

            self.assertEqual(by_name["no_right.png"].left_boundary_status, "detected")
            self.assertEqual(by_name["no_right.png"].right_boundary_status, "not_detected")
            self.assertEqual(by_name["no_right.png"].lane_center_status, "not_estimated_missing_boundary")

            self.assertEqual(by_name["none.png"].detection_method, "none")
            self.assertEqual(by_name["none.png"].lane_center_status, "not_estimated_missing_boundary")

    def test_different_resolutions_and_batch_processing(self) -> None:
        resolutions = [(240, 320), (360, 640), (720, 1280), (480, 360)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "batch"
            in_dir.mkdir()
            out_dir = tmp_path / "out"

            for idx, (h, w) in enumerate(resolutions):
                cv2.imwrite(str(in_dir / f"road_{idx}.png"), _make_straight_road_bgr(h, w))

            summary = fp.run_full_pipeline(in_dir, output_dir=out_dir)
            self.assertEqual(summary["total"], len(resolutions))
            self.assertEqual(summary["succeeded"], len(resolutions))
            self.assertEqual(summary["failed"], 0)

            with open(out_dir / "pipeline_report.csv", "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(resolutions))
            for row, (h, w) in zip(rows, resolutions):
                self.assertEqual(row["input_dimensions"], f"{h}x{w}x3")
                self.assertEqual(row["overall_status"], "success")

    def test_dataset_loader_array_interface_without_disk_writes(self) -> None:
        frames = [
            fp.DatasetFrame(
                frame_id="tusimple_like_001.jpg",
                image=_make_straight_road_bgr(360, 640),
                metadata={"clip": "0313-1", "frame_idx": 20},
            ),
            fp.DatasetFrame(
                frame_id="tusimple_like_002.jpg",
                image=_make_curved_road_bgr(360, 640),
                metadata={"clip": "0313-1", "frame_idx": 40},
            ),
        ]
        summary = fp.run_dataset_frames(frames, save_outputs=False)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["succeeded"], 2)
        self.assertIsNone(summary["report_path"])
        self.assertEqual(summary["artifacts"][0]["metadata"]["clip"], "0313-1")
        self.assertEqual(summary["records"][0].detection_method, "straight")
        self.assertEqual(summary["records"][1].detection_method, "curved")

    def test_corrupted_images_and_empty_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "empty"):
                fp.run_full_pipeline(empty_dir, output_dir=tmp_path / "out_empty")

            mixed_dir = tmp_path / "mixed"
            mixed_dir.mkdir()
            cv2.imwrite(str(mixed_dir / "valid.png"), _make_straight_road_bgr(240, 320))
            (mixed_dir / "bad.jpg").write_bytes(b"corrupted image stream")

            summary = fp.run_full_pipeline(mixed_dir, output_dir=tmp_path / "out_mixed")
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 1)

            by_name = {r.filename: r for r in summary["records"]}
            self.assertEqual(by_name["bad.jpg"].preprocessing_status, "failed")
            self.assertEqual(by_name["bad.jpg"].overall_status, "failed")
            self.assertIn("corrupted", by_name["bad.jpg"].error_message.lower())

    def test_invalid_configurations(self) -> None:
        with self.assertRaises(ValueError):
            fp.FullPipelineConfig(
                preprocessing=fp.PreprocessingConfig(gaussian_kernel=(4, 4))
            ).validated()

        with self.assertRaises(ValueError):
            fp.FullPipelineConfig(
                roi=fp.ROIConfig(normalized_polygon=((0.0, 1.0), (1.0, 1.0)))
            ).validated()

        with self.assertRaises(ValueError):
            fp.FullPipelineConfig(
                lane=fp.LaneDetectionConfig(hough=fp.HoughConfig(threshold=0))
            ).validated()

        with self.assertRaises(ValueError):
            fp.FullPipelineConfig(
                curved=fp.CurvedFitConfig(ransac_iterations=2)
            ).validated()

    def test_output_saving_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "save_err.png"
            cv2.imwrite(str(img_path), _make_straight_road_bgr(240, 320))

            original_imwrite = cv2.imwrite

            def fail_overlay(path_str: str, img: np.ndarray) -> bool:
                if path_str.endswith("_lane_overlay.png"):
                    return False
                return original_imwrite(path_str, img)

            with patch("preprocessing_pipeline.cv2.imwrite", side_effect=fail_overlay):
                summary = fp.run_full_pipeline(img_path, output_dir=tmp_path / "out")

            self.assertEqual(summary["succeeded"], 0)
            self.assertEqual(summary["failed"], 1)
            self.assertEqual(summary["records"][0].overall_status, "failed")
            self.assertIn("save error", summary["records"][0].error_message.lower())

    def test_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "cli_road.png"
            out_dir = tmp_path / "cli_out"
            cv2.imwrite(str(img_path), _make_straight_road_bgr(360, 640))

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "full_lane_pipeline.py"),
                    "--input",
                    str(img_path),
                    "--output",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            self.assertTrue((out_dir / "pipeline_report.csv").is_file())
            self.assertTrue((out_dir / "lane_overlays" / "cli_road_lane_overlay.png").is_file())

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "full_lane_pipeline.py"),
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
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("positive odd integers", bad_proc.stderr.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
