# Dataset Management – Autonomous Vehicle Project

## 1. Overview

This module is part of the AI-Based Autonomous Vehicle Project. It focuses on managing, organizing, preparing, and validating datasets required for autonomous vehicle development.

The primary objective is to provide reliable road-image data for lane detection and other computer vision tasks.

## 2. Role and Responsibilities

**Module:** Dataset & Database Management

### Dataset Management Responsibilities

- Researching and selecting suitable autonomous driving datasets.
- Downloading and organizing dataset files locally.
- Maintaining a structured dataset management workspace.
- Checking dataset integrity and file consistency.
- Supporting dataset preparation for lane detection and object detection modules.
- Documenting dataset information and validation results.

### Planned Database Management Scope

Database Management is part of this module's planned scope (such as indexing dataset metadata, annotation summaries, and validation records in a structured database). No database schema, database engine, or database implementation has been added to this repository yet.

## 3. Dataset Selection

The project has evaluated the following lane-detection datasets:

### TuSimple Dataset

TuSimple is an autonomous driving dataset commonly used for lane detection research. It provides highway road-image clips and corresponding lane annotations in JSON format for lane detection development and testing.

**Current Focus:** TuSimple dataset validation.

> **Storage Note:** Raw TuSimple dataset files (images, archives, and annotation JSON files) are maintained locally outside this repository due to their size and are not included in GitHub.

### CULane Dataset

CULane is a large-scale lane detection dataset containing challenging road scenarios, including:

- Normal traffic conditions
- Crowded roads
- Night driving
- Shadows
- Dazzling light
- Other challenging driving environments

**Status:** Researched as a candidate dataset option; it is not currently downloaded, integrated, or validated in this repository.

## 4. Phase 3 – TuSimple Dataset Validation

A read-only Python validation script is maintained at [scripts/phase3_tusimple_validation.py](scripts/phase3_tusimple_validation.py) inside the [scripts/](scripts/) directory.

**Purpose:** Performs a read-only inspection of the extracted TuSimple dataset directory structure (blocking symlinks and Windows junctions/reparse points), verifies JSON lane-label file readability and `raw_file` path safety, checks within-file and cross-file duplicate references, and reconciles referenced label paths against image files on disk.

Static inspection confirms the script opens label files strictly in read-only (`"r"`) mode, prints reports to `stdout`/`stderr`, and contains no file-writing, directory-creation, or deletion operations.

### Usage (Windows PowerShell)

Run from the repository root (`Autonomous-Vehicle/`). The script uses Python standard library modules only (no third-party packages required). Replace the quoted placeholder with your local TuSimple root directory (the folder containing `train_set` and `test_set`):

```powershell
python .\Dataset-Management\scripts\phase3_tusimple_validation.py --dataset-root "<PATH_TO_TUSIMPLE_ROOT>"
```

Or specify a project root folder to search standard TuSimple subdirectory layouts:

```powershell
python .\Dataset-Management\scripts\phase3_tusimple_validation.py --project-root "<PATH_TO_PROJECT_ROOT>"
```

**Supported Arguments:**

- `--project-root <path>`: Optional project root directory searched for standard TuSimple folder layouts (script default: `D:\SelfDriven.Car`).
- `--dataset-root <path>`: Optional explicit path to the extracted TuSimple directory containing `train_set` and `test_set`.

**Exit Codes:**

- `0`: Validation completed without reported validation errors.
- `1`: Failed to locate a safe `train_set`/`test_set` dataset root, or the dataset root failed the directory-chain safety check.
- `2`: Dataset root was scanned, but one or more filesystem or label validation checks reported errors or missing images.

## 5. Script File Integrity Verification

[phase3_tusimple_validation.py](scripts/phase3_tusimple_validation.py) was copied from the original working directory into this repository.

The following file-copy integrity checks were verified after copying:

| Verification | Result |
|---|---|
| Destination file exists | PASS |
| Source and destination file sizes match | PASS |
| SHA-256 hashes match | PASS |
| Original source file unchanged at the time of copy verification | PASS |

**File Size:** `40,015` bytes
**SHA-256:** `1D008D7BEFAE7FEDB9556C4D97BCD3D87516A11F4A64CA94C2F61E4DEB0BC41B`

*Note: These results verify only the integrity of the copied script file. They do not represent dataset validation execution results (no validation report file is stored in `reports/` yet).*

## 6. Tools, Datasets, and Planned Technologies

### Currently Used Tools

- **Python** (standard library only in [phase3_tusimple_validation.py](scripts/phase3_tusimple_validation.py): `argparse`, `collections`, `json`, `os`, `pathlib`, `stat`, `sys`, `typing`)
- **Git and GitHub** (version control and repository hosting)

### Datasets and Resources

- **TuSimple Dataset** (primary lane-detection dataset; stored locally outside Git)
- **CULane Dataset** (researched candidate dataset option; not yet integrated into this repository)

### Planned Technologies (Not Yet Implemented)

- **OpenCV** (planned for future image inspection and preprocessing; not currently imported or used in this repository)
- **NumPy** (planned for future numerical array and label processing; not currently imported or used in this repository)
- **Database Tooling** (planned for dataset metadata management; exact engine and schema not yet selected or implemented)

## 7. Directory Structure

```text
Dataset-Management/
│
├── scripts/
│   └── phase3_tusimple_validation.py
│
├── documentation/   (currently empty)
│
├── reports/         (currently empty)
│
└── README.md
```

> **Git Tracking Note:** `documentation/` and `reports/` are currently empty directories on disk. Because Git does not track empty directories, these folders will not appear on GitHub until at least one file (such as documentation, a validation report, or a `.gitkeep` file) is added to each.

## 8. Current Project Status

- **Dataset selection and research:** TuSimple selected as primary focus; CULane researched as a future option
- **TuSimple dataset preparation:** Managed locally outside Git; validation report publication to `reports/` pending
- **Phase 3 validation script:** Copied to [scripts/phase3_tusimple_validation.py](scripts/phase3_tusimple_validation.py) and file-copy integrity verified
- **Database management:** Planned; not yet implemented
- **Documentation & version control:** Module structure and `README.md` maintained in the `Autonomous-Vehicle` repository

## 9. Future Work

- Archive verified Phase 3 validation output inside `reports/` and technical notes inside `documentation/`.
- Prepare and document road-image samples for lane-detection testing.
- Evaluate and design the database schema for dataset metadata tracking.
- Assess CULane integration if additional multi-condition training/testing data is required.

---

**Project:** AI-Based Autonomous Vehicle
**Module:** Dataset & Database Management
**Repository:** Autonomous-Vehicle
