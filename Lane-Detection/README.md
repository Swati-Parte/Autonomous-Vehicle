# Lane Detection Module (`Lane-Detection/`)

Input processing, region-of-interest masking, classical/RANSAC lane detection, and TuSimple dataset integration for the **AI & ML Based Autonomous Self-Driving Car** project.

## 1. Project Overview

This directory contains the implemented **Phase 2–6** Python modules and automated unit/integration tests for road lane detection:

- **Phase 2 — Preprocessing** (`preprocessing_pipeline.py`): Image loading, grayscale conversion, Gaussian blur, and Canny edge detection with parameter validation and CSV reporting.
- **Phase 3 — Region of Interest (ROI)** (`roi_pipeline.py`): Configurable normalized road-polygon masking (`create_roi_mask`, `apply_roi_mask`) to suppress sky and upper roadside clutter.
- **Phase 4 — Straight Lane Detection** (`lane_detection_pipeline.py`): Probabilistic Hough line detection (`cv2.HoughLinesP`), slope/ROI filtering, collinear clustering, lane-centre estimation, and explicit rejection of straight fits on curved segments.
- **Phase 5 — Full End-to-End Integration** (`full_lane_pipeline.py`): Connects Phases 2–4 in memory, adds validated RANSAC quadratic curve fitting (`x = a*y^2 + b*y + c`), and provides a reusable `DatasetFrame` / `run_dataset_frames` interface.
- **Phase 6 — TuSimple Dataset Adapter** (`tusimple_adapter.py`): Safe read-only JSONL ingestion (`raw_file`, `h_samples`, `lanes`), `-2` visibility filtering, geometric ego-lane selection with ambiguity rejection, metadata preservation across failed frames, and isolated `outputs/tusimple_integration/` reporting.

## 2. Module & Test Layout

```text
Lane-Detection/
├── preprocessing_pipeline.py
├── roi_pipeline.py
├── lane_detection_pipeline.py
├── full_lane_pipeline.py
├── tusimple_adapter.py
├── README.md
└── tests/
    ├── test_preprocessing_pipeline.py
    ├── test_roi_pipeline.py
    ├── test_lane_detection_pipeline.py
    ├── test_full_lane_pipeline.py
    └── test_tusimple_adapter.py
```

## 3. Dependencies

- **Python**: 3.10+ (verified locally with Python `3.14.7`)
- **OpenCV**: `opencv-python` (verified locally with OpenCV `5.0.0`)
- **NumPy**: `numpy` (verified locally with NumPy `2.4.4`)

Standard library modules used: `argparse`, `copy`, `csv`, `dataclasses`, `json`, `math`, `os`, `pathlib`, `stat`, `subprocess`, `sys`, `tempfile`, `typing`, `unittest`.

## 4. Installation Instructions

From inside `Lane-Detection/` (recommended inside a virtual environment):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install opencv-python numpy
```

## 5. How to Run the Tests

Run the full automated test suite from inside `Lane-Detection/`:

```powershell
cd Lane-Detection
python -m unittest discover -s tests -v
```

Notes on test execution:
- Synthetic unit and integration tests cover preprocessing, ROI masking, Hough/RANSAC detection, path safety, `-2` annotation filtering, duplicate frame ID handling, metadata preservation on failures, and geometric ego-lane matching.
- Latest test run: 47 tests run, 44 passed, 0 failed, and 3 skipped.
- The three skipped tests require local sample artifacts: `images/`, `outputs/roi/masked_edges/`, and `outputs/preprocessing/edges/`. These folders were unavailable during the latest run.

## 6. Current Limitations & Pending Validation

- **Real TuSimple benchmarking is still pending**: `tusimple_adapter.py` has been verified against synthetic TuSimple-formatted fixtures and annotations only; full evaluation against the real TuSimple dataset has not yet been performed.
- **Physical / circular-track / webcam testing is still pending**: Real-world track and webcam-feed validation (including circular-track runs) have not yet been carried out.
- **Curved-road validation**: Synthetic curved-road tests pass using RANSAC quadratic fitting, but real-world curved-road performance has not yet been validated.
- **Classical CV scope**: The current pipeline relies on Canny + Hough/RANSAC heuristics rather than learned segmentation or temporal multi-frame tracking.
