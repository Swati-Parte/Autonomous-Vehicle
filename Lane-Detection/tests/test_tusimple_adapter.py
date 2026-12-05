"""Comprehensive automated tests for tusimple_adapter.py (Phase 6).

Uses synthetic TuSimple-style fixtures only; never downloads real TuSimple data
and never writes into Phase 5 or existing project `outputs/` directories.
"""

from __future__ import annotations

import csv
import json
import os
import stat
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
import tusimple_adapter as ta


def _render_synthetic_lanes_bgr(
    height: int,
    width: int,
    h_samples: list[int],
    lanes: list[list[int]],
) -> np.ndarray:
    """Render a synthetic dark road BGR image directly from TuSimple coordinates."""
    img = np.full((height, width, 3), 35, dtype=np.uint8)
    for lane in lanes:
        pts = [(int(round(x)), int(round(y))) for x, y in zip(lane, h_samples) if x != -2]
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(img, [arr], False, (255, 255, 255), 4)
    return img


def _make_straight_tusimple_gt(
    height: int = 360,
    width: int = 640,
    num_samples: int = 18,
) -> tuple[list[int], list[list[int]]]:
    """Generate 4-lane synthetic TuSimple annotation in non-trivial lane order."""
    y_top = int(round(0.56 * (height - 1)))
    y_bot = height - 1
    h_samples = [int(round(y)) for y in np.linspace(y_top, y_bot, num=num_samples)]
    t = np.linspace(0.0, 1.0, num=num_samples)

    # Outer-left, ego-left, ego-right, outer-right (stored in scrambled order).
    # Keep outer lanes shorter in image space so ego lanes stay dominant for straight Hough fit
    # while still reaching the lower ROI for geometric ego-lane disambiguation.
    ego_left = [int(round(width * (0.42 - 0.27 * ti))) for ti in t]
    ego_right = [int(round(width * (0.58 + 0.27 * ti))) for ti in t]
    outer_left = [
        -2 if ti > 0.36 else int(round(width * (0.31 - 0.36 * ti)))
        for ti in t
    ]
    outer_right = [
        -2 if ti > 0.36 else int(round(width * (0.69 + 0.36 * ti)))
        for ti in t
    ]
    # Deliberately NOT putting ego lanes at indices 0 and 1
    lanes = [outer_right, outer_left, ego_right, ego_left]
    return h_samples, lanes


def _make_curved_tusimple_gt(
    height: int = 400,
    width: int = 640,
) -> tuple[list[int], list[list[int]]]:
    """Generate smooth curved ego-lane GT with `-2` sky padding matching Phase 5 geometry."""
    h_samples = list(range(160, height, 4))
    y_top = int(height * 0.56)
    y_bot = h_samples[-1]
    span = max(1, y_bot - y_top)

    left_xs = [
        -2 if y < y_top else int(round(width * (0.44 - 0.50 * ((y - y_top) / span) + 0.22 * (((y - y_top) / span) ** 2))))
        for y in h_samples
    ]
    right_xs = [
        -2 if y < y_top else int(round(width * (0.56 + 0.50 * ((y - y_top) / span) - 0.22 * (((y - y_top) / span) ** 2))))
        for y in h_samples
    ]
    # Include an invisible all-(-2) lane first to prove index order is ignored
    invisible = [-2] * len(h_samples)
    return h_samples, [invisible, right_xs, left_xs]


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")


class TestTuSimplePathAndAnnotationSafety(unittest.TestCase):
    """Validate path safety, split resolution, `-2` filtering, and schema checks."""

    def test_rejects_unsafe_relative_raw_paths(self) -> None:
        unsafe_paths = [
            "",
            "   ",
            "../secret.jpg",
            "clips/../../escape.jpg",
            "/etc/passwd",
            "\\server\\share\\img.jpg",
            "C:\\Users\\test\\img.jpg",
            "D:relative.jpg",
            "clips/0313-1/20.jpg\x00.png",
            ".",
            "./..",
        ]
        for raw in unsafe_paths:
            ok, reason = ta.is_safe_relative_raw_path(raw)
            self.assertFalse(ok, msg=f"Expected rejection for {raw!r}, got ok ({reason})")

        ok_norm, clean = ta.is_safe_relative_raw_path("./clips\\0313-1\\6040/20.jpg")
        self.assertTrue(ok_norm)
        self.assertEqual(clean, "clips/0313-1/6040/20.jpg")

    def test_extract_visible_lanes_filters_minus_two_and_rejects_bad_schemas(self) -> None:
        h_samples = [160, 200, 240, 280]
        lanes = [
            [-2, 300, 280, -2],
            [-2, -2, -2, -2],
        ]
        visible = ta.extract_visible_lanes(h_samples, lanes)
        self.assertEqual(visible[0], ((300.0, 200.0), (280.0, 240.0)))
        self.assertEqual(visible[1], ())

        with self.assertRaisesRegex(ValueError, "does not match h_samples length"):
            ta.extract_visible_lanes(h_samples, [[300, 280]])

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            ta.extract_visible_lanes([200, 200, 240], [[100, 110, 120]])

        with self.assertRaisesRegex(ValueError, "invalid negative value"):
            ta.extract_visible_lanes(h_samples, [[-1, 300, 280, 260]])

        with self.assertRaisesRegex(ValueError, "finite number"):
            ta.extract_visible_lanes([160, True, 240], [[100, 110, 120]])

    def test_split_resolution_and_seg_label_test_json_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tusimple"
            h_samples, lanes = _make_straight_tusimple_gt()
            img = _render_synthetic_lanes_bgr(360, 640, h_samples, lanes)

            train_img = root / "train_set" / "clips" / "0313-1" / "6040" / "20.jpg"
            test_img = root / "test_set" / "clips" / "0530" / "1001" / "20.jpg"
            # Same relative path under train_set should NOT satisfy train_set/seg_label/test.json
            decoy_train_img = root / "train_set" / "clips" / "0530" / "1001" / "20.jpg"
            for path in (train_img, test_img, decoy_train_img):
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), img)

            _write_jsonl(
                root / "train_set" / "label_data_0313.json",
                [{"raw_file": "clips/0313-1/6040/20.jpg", "h_samples": h_samples, "lanes": lanes}],
            )
            _write_jsonl(
                root / "train_set" / "seg_label" / "test.json",
                [
                    {"raw_file": "clips/0530/1001/20.jpg", "h_samples": h_samples, "lanes": lanes},
                    {"raw_file": "clips/0530/missing/20.jpg", "h_samples": h_samples, "lanes": lanes},
                ],
            )

            res = ta.load_tusimple_samples(root, strict=False)
            self.assertEqual(len(res.samples), 2)
            by_raw = {s.raw_file: s for s in res.samples}
            self.assertEqual(by_raw["clips/0313-1/6040/20.jpg"].image_path, train_img)
            self.assertEqual(by_raw["clips/0313-1/6040/20.jpg"].split, "train_set")
            self.assertEqual(by_raw["clips/0530/1001/20.jpg"].image_path, test_img)
            self.assertEqual(by_raw["clips/0530/1001/20.jpg"].split, "test_set")
            self.assertEqual(len(res.issues), 1)
            self.assertIn("missing", res.issues[0].raw_file)

    def test_traversal_and_symlink_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tusimple"
            outside = Path(tmp) / "outside.jpg"
            outside_json = Path(tmp) / "outside.json"
            h_samples, lanes = _make_straight_tusimple_gt()
            cv2.imwrite(str(outside), _render_synthetic_lanes_bgr(360, 640, h_samples, lanes))
            _write_jsonl(outside_json, [{"raw_file": "outside.jpg", "h_samples": h_samples, "lanes": lanes}])

            (root / "train_set").mkdir(parents=True)
            _write_jsonl(
                root / "train_set" / "bad.json",
                [
                    {"raw_file": "../outside.jpg", "h_samples": h_samples, "lanes": lanes},
                    {"raw_file": "clips/../../outside.jpg", "h_samples": h_samples, "lanes": lanes},
                ],
            )

            with self.assertRaisesRegex(ValueError, "Unsafe raw_file path"):
                ta.load_tusimple_samples(root, strict=True)

            with self.assertRaisesRegex(ValueError, "parent_traversal|escapes_dataset_root"):
                ta.load_tusimple_samples(root, label_files=["../outside.json"], strict=True)

            # Verify symlink/reparse detection even on Windows without symlink privileges
            real_img = root / "train_set" / "clips" / "0313-1" / "10" / "20.jpg"
            real_img.parent.mkdir(parents=True)
            cv2.imwrite(str(real_img), _render_synthetic_lanes_bgr(360, 640, h_samples, lanes))
            _write_jsonl(
                root / "train_set" / "label_data.json",
                [{"raw_file": "clips/0313-1/10/20.jpg", "h_samples": h_samples, "lanes": lanes}],
            )

            orig_lstat = os.lstat

            def fake_lstat(path_obj: os.PathLike[str] | str) -> os.stat_result:
                st = orig_lstat(path_obj)
                if Path(path_obj) == real_img:
                    return os.stat_result(
                        (stat.S_IFLNK | 0o777, st.st_ino, st.st_dev, st.st_nlink,
                         st.st_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime)
                    )
                return st

            with patch("tusimple_adapter.os.lstat", side_effect=fake_lstat):
                with self.assertRaisesRegex(ValueError, "symlink_or_reparse_point"):
                    ta.load_tusimple_samples(
                        root, label_files=["train_set/label_data.json"], strict=True
                    )


class TestDuplicateHandlingAndMetadataPreservation(unittest.TestCase):
    """Validate duplicate frame ID prevention and metadata retention on failures."""

    def test_unique_frame_ids_for_shared_leaf_names_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tusimple"
            h_samples, lanes = _make_straight_tusimple_gt()
            img = _render_synthetic_lanes_bgr(360, 640, h_samples, lanes)

            p1 = root / "train_set" / "clips" / "0313-1" / "6040" / "20.jpg"
            p2 = root / "train_set" / "clips" / "0313-1" / "6050" / "20.jpg"
            for p in (p1, p2):
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), img)

            _write_jsonl(
                root / "train_set" / "label_data_0313.json",
                [
                    {"raw_file": "clips/0313-1/6040/20.jpg", "h_samples": h_samples, "lanes": lanes},
                    {"raw_file": "clips/0313-1/6040/20.jpg", "h_samples": h_samples, "lanes": lanes},
                    {"raw_file": "clips/0313-1/6050/20.jpg", "h_samples": h_samples, "lanes": lanes},
                ],
            )

            dedup_res = ta.load_tusimple_samples(root, deduplicate=True)
            self.assertEqual(len(dedup_res.samples), 2)
            self.assertEqual(dedup_res.duplicate_count, 1)

            keep_dup_res = ta.load_tusimple_samples(root, deduplicate=False)
            self.assertEqual(len(keep_dup_res.samples), 3)
            frames = ta.samples_to_dataset_frames(keep_dup_res.samples)
            frame_ids = [f.frame_id for f in frames]
            stems = [Path(fid).stem.lower() for fid in frame_ids]
            self.assertEqual(len(set(frame_ids)), 3)
            self.assertEqual(len(set(stems)), 3)
            self.assertEqual(frames[0].metadata["raw_file"], "clips/0313-1/6040/20.jpg")

            # Caller-supplied duplicate frame_id must be rejected explicitly
            with self.assertRaisesRegex(ValueError, "Duplicate DatasetFrame.frame_id"):
                ta.run_tusimple_frames([frames[0], frames[0]], save_outputs=False)

    def test_preserves_metadata_for_all_frames_including_failed_frames(self) -> None:
        h_straight, lanes_straight = _make_straight_tusimple_gt()
        h_curved, lanes_curved = _make_curved_tusimple_gt()

        straight_frame = fp.DatasetFrame(
            frame_id="synthetic_straight.jpg",
            image=_render_synthetic_lanes_bgr(360, 640, h_straight, lanes_straight),
            metadata={
                "dataset": "tusimple",
                "raw_file": "clips/0313-1/0001/20.jpg",
                "split": "train_set",
                "h_samples": h_straight,
                "lanes": lanes_straight,
                "custom_tag": "straight_ok",
            },
        )
        curved_frame = fp.DatasetFrame(
            frame_id="synthetic_curved.jpg",
            image=_render_synthetic_lanes_bgr(400, 640, h_curved, lanes_curved),
            metadata={
                "dataset": "tusimple",
                "raw_file": "clips/0313-1/0002/20.jpg",
                "split": "train_set",
                "h_samples": h_curved,
                "lanes": lanes_curved,
                "custom_tag": "curved_ok",
            },
        )
        failed_frame = fp.DatasetFrame(
            frame_id="synthetic_failed.jpg",
            image=None,
            image_path=Path("non_existent_missing_frame.jpg"),
            metadata={
                "dataset": "tusimple",
                "raw_file": "clips/0313-1/0003/20.jpg",
                "split": "train_set",
                "label_file": "train_set/label_data_0313.json",
                "line_number": 99,
                "h_samples": h_straight,
                "lanes": lanes_straight,
                "custom_tag": "preserve_on_failure",
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tusimple_integration"
            summary = ta.run_tusimple_frames(
                [straight_frame, curved_frame, failed_frame],
                output_dir=out_dir,
                save_outputs=True,
            )

            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 1)

            # Artifacts and outcomes preserve metadata even on the failed frame
            self.assertEqual(summary["artifacts"][0]["metadata"]["custom_tag"], "straight_ok")
            self.assertEqual(summary["artifacts"][1]["metadata"]["custom_tag"], "curved_ok")
            self.assertEqual(summary["artifacts"][2]["metadata"]["custom_tag"], "preserve_on_failure")
            self.assertEqual(summary["outcomes"][2].record.overall_status, "failed")
            self.assertEqual(summary["outcomes"][2].metadata["line_number"], 99)
            self.assertEqual(summary["outcomes"][2].evaluation_status, "skipped_failed_frame")

            # Verify adapter CSV also preserves failed frame provenance
            adapter_csv = summary["adapter_report_path"]
            self.assertIsNotNone(adapter_csv)
            with open(adapter_csv, "r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]["overall_status"], "failed")
            self.assertEqual(rows[2]["raw_file"], "clips/0313-1/0003/20.jpg")
            self.assertEqual(rows[2]["line_number"], "99")


class TestGeometricEgoLaneMatchingAndOutputs(unittest.TestCase):
    """Validate geometric ego-lane selection, ambiguity rejection, and Phase 6 outputs."""

    def test_selects_ego_lanes_geometrically_regardless_of_lane_order(self) -> None:
        h_samples, lanes = _make_straight_tusimple_gt(height=360, width=640)
        match = ta.select_ego_lane_boundaries(h_samples, lanes, (360, 640))

        self.assertEqual(match.status, "matched")
        # In _make_straight_tusimple_gt, lanes = [outer_right, outer_left, ego_right, ego_left]
        self.assertEqual(match.left_lane_index, 3)
        self.assertEqual(match.right_lane_index, 2)
        self.assertLess(match.left_x_anchor, 320.0)
        self.assertGreater(match.right_x_anchor, 320.0)

    def test_ignores_far_horizon_stub_near_center(self) -> None:
        h_samples = [160, 190, 220, 260, 300, 340]
        # Lane 0 is a tiny far-horizon segment near image center (never reaches lower ROI)
        far_stub = [318, 320, 322, -2, -2, -2]
        ego_left = [270, 240, 210, 175, 140, 105]
        ego_right = [370, 400, 430, 465, 500, 535]
        match = ta.select_ego_lane_boundaries(
            h_samples, [far_stub, ego_left, ego_right], (360, 640)
        )
        self.assertEqual(match.status, "matched")
        self.assertEqual(match.left_lane_index, 1)
        self.assertEqual(match.right_lane_index, 2)

    def test_skips_ambiguous_ego_matches(self) -> None:
        h_samples = [200, 230, 260, 290, 320, 350]

        # 1. Centerline-straddling lane
        center_lane = [315, 317, 319, 320, 321, 322]
        right_lane = [380, 410, 440, 470, 500, 530]
        res_center = ta.select_ego_lane_boundaries(
            h_samples, [center_lane, right_lane], (360, 640)
        )
        self.assertEqual(res_center.status, "ambiguous")

        # 2. Two closely competing candidates on the left side (< 5% image width apart)
        left_a = [265, 240, 215, 190, 165, 140]
        left_b = [275, 250, 225, 200, 175, 150]
        res_close = ta.select_ego_lane_boundaries(
            h_samples, [left_a, left_b, right_lane], (360, 640)
        )
        self.assertEqual(res_close.status, "ambiguous")

        # 3. Crossing left and right candidates
        cross_left = [250, 270, 290, 310, 330, 350]
        cross_right = [390, 370, 350, 330, 310, 290]
        res_cross = ta.select_ego_lane_boundaries(
            h_samples, [cross_left, cross_right], (360, 640)
        )
        self.assertEqual(res_cross.status, "ambiguous")

    def test_end_to_end_synthetic_tusimple_and_default_phase6_output_dir(self) -> None:
        # Confirm default Phase 6 output dir targets outputs/tusimple_integration/
        self.assertEqual(
            ta.DEFAULT_TUSIMPLE_OUTPUT_DIR.resolve(),
            (PROJECT_ROOT / "outputs" / "tusimple_integration").resolve(),
        )

        phase5_report = PROJECT_ROOT / "outputs" / "full_lane_pipeline" / "pipeline_report.csv"
        phase5_mtime_before = phase5_report.stat().st_mtime_ns if phase5_report.is_file() else None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_root = tmp_path / "tusimple_synth"
            fake_phase6_out = tmp_path / "outputs" / "tusimple_integration"

            h_s, lanes_s = _make_straight_tusimple_gt()
            h_c, lanes_c = _make_curved_tusimple_gt()
            # Ambiguous GT frame (centerline straddling)
            h_a = [200, 230, 260, 290, 320, 350]
            lanes_a = [[318, 319, 320, 320, 321, 322], [380, 410, 440, 470, 500, 530]]

            p_s = ds_root / "train_set" / "clips" / "0313-1" / "100" / "20.jpg"
            p_c = ds_root / "train_set" / "clips" / "0313-1" / "200" / "20.jpg"
            p_a = ds_root / "train_set" / "clips" / "0313-1" / "300" / "20.jpg"
            for p, hh, ll, shape in (
                (p_s, h_s, lanes_s, (360, 640)),
                (p_c, h_c, lanes_c, (400, 640)),
                (p_a, h_a, lanes_a, (360, 640)),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), _render_synthetic_lanes_bgr(shape[0], shape[1], hh, ll))

            _write_jsonl(
                ds_root / "train_set" / "label_data_0313.json",
                [
                    {"raw_file": "clips/0313-1/100/20.jpg", "h_samples": h_s, "lanes": lanes_s},
                    {"raw_file": "clips/0313-1/200/20.jpg", "h_samples": h_c, "lanes": lanes_c},
                    {"raw_file": "clips/0313-1/300/20.jpg", "h_samples": h_a, "lanes": lanes_a},
                ],
            )

            with patch.object(ta, "DEFAULT_TUSIMPLE_OUTPUT_DIR", fake_phase6_out):
                summary = ta.run_tusimple_dataset(ds_root, save_outputs=True)

            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["succeeded"], 3)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(Path(summary["output_dir"]).resolve(), fake_phase6_out.resolve())
            self.assertTrue((fake_phase6_out / "pipeline_report.csv").is_file())
            self.assertTrue((fake_phase6_out / "tusimple_adapter_report.csv").is_file())

            out_straight, out_curved, out_ambig = summary["outcomes"]
            self.assertEqual(out_straight.record.detection_method, "straight")
            self.assertEqual(out_straight.evaluation_status, "evaluated")
            self.assertLess(out_straight.left_eval.mean_abs_error_px, 8.0)
            self.assertLess(out_straight.right_eval.mean_abs_error_px, 8.0)

            self.assertEqual(out_curved.record.detection_method, "curved")
            self.assertEqual(out_curved.evaluation_status, "evaluated")
            self.assertLess(out_curved.left_eval.mean_abs_error_px, 10.0)
            self.assertLess(out_curved.right_eval.mean_abs_error_px, 10.0)

            self.assertEqual(out_ambig.evaluation_status, "skipped_ambiguous_gt")
            self.assertEqual(out_ambig.ego_match.status, "ambiguous")

            # Test max_frames slicing
            limited = ta.run_tusimple_dataset(ds_root, max_frames=1, save_outputs=False)
            self.assertEqual(limited["total"], 1)

            # Test CLI execution
            cli_out = tmp_path / "cli_phase6"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "tusimple_adapter.py"),
                    "--dataset-root",
                    str(ds_root),
                    "--output",
                    str(cli_out),
                    "--max-frames",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((cli_out / "tusimple_adapter_report.csv").is_file())

        if phase5_mtime_before is not None:
            self.assertEqual(phase5_report.stat().st_mtime_ns, phase5_mtime_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
