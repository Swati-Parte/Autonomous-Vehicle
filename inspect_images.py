import sys
import shutil
from pathlib import Path
import cv2

# ---------------------------------------------------------------------------
# Path handling (robust, relative to this script)
# ---------------------------------------------------------------------------
script_dir = Path(__file__).resolve().parent
images_dir = script_dir / "images"
artifact_root = Path(r"C:/Users/DELL/.gemini/antigravity/brain/2136c947-55ae-488e-9d6b-f19ab0e75122")
output_dir = artifact_root / "output_images"
output_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Verify required folders/files exist
# ---------------------------------------------------------------------------
if not images_dir.is_dir():
    print(f"[ERROR] Images folder not found: {images_dir}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Supported image extensions (case‑insensitive)
# ---------------------------------------------------------------------------
valid_exts = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Gather image filenames
# ---------------------------------------------------------------------------
image_files = [p.name for p in images_dir.iterdir() if p.suffix.lower() in valid_exts]
if not image_files:
    print(f"[ERROR] No image files (jpg/png) found in {images_dir}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Process each image
# ---------------------------------------------------------------------------
for fname in image_files:
    img_path = images_dir / fname
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[WARNING] Failed to load image: {fname} (path: {img_path})")
        continue
    h, w, c = img.shape
    dtype = img.dtype
    print(f"--- {fname} ---")
    print(f"Dimensions: height={h}, width={w}, channels={c}")
    print(f"Data type: {dtype}")
    # Copy image to the artifact folder for easy viewing in the UI
    dest_path = output_dir / fname
    shutil.copyfile(str(img_path), str(dest_path))
    print(f"Copied to artifact for display: {dest_path}\n")

print("Inspection complete.")
