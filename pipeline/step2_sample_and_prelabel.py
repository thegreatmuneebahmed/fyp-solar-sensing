import os
import random
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# 1. Define paths matching your existing workspace structure
DATASET_ROOT = Path("Image Dataset/Dataset")
SAMPLE_DIR = Path("roboflow_upload_150")
PRELABEL_PROJECT = Path("prelabel_output")
PRELABEL_NAME = "labels_for_roboflow"

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# 2. Stratified sampling across all 34 patches and 5 years (weighted toward solar-rich years)
YEAR_QUOTAS = {
    "2021": 15,
    "2022": 20,
    "2023": 30,
    "2024": 40,
    "2025": 45,
}

random.seed(42)
selected_paths = []

for year, quota in YEAR_QUOTAS.items():
    year_dir = DATASET_ROOT / year
    if not year_dir.exists():
        raise FileNotFoundError(f"Missing folder: {year_dir.resolve()}")

    year_files = sorted([
        p for p in year_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ])

    # Group by patch (patch1 .. patch34) so every patch of Hayatabad is represented
    by_patch = {}
    for p in year_files:
        patch_name = p.stem.split("_")[0]  # e.g., 'patch11'
        by_patch.setdefault(patch_name, []).append(p)

    patches = list(by_patch.keys())
    random.shuffle(patches)

    picked_for_year = []
    # Round-robin across patches until quota is reached
    while len(picked_for_year) < min(quota, len(year_files)):
        for patch_name in patches:
            candidates = [p for p in by_patch[patch_name] if p not in picked_for_year]
            if candidates and len(picked_for_year) < quota:
                choice = random.choice(candidates)
                picked_for_year.append(choice)

    selected_paths.extend(picked_for_year)
    print(f"Year {year}: selected {len(picked_for_year)} images across {len(patches)} patches")

print(f"\nTotal images selected for Roboflow: {len(selected_paths)}")

# Clear any old files in roboflow_upload_150 and copy selected images
for existing_file in SAMPLE_DIR.glob("*"):
    if existing_file.is_file():
        existing_file.unlink()

for src_path in selected_paths:
    shutil.copy2(src_path, SAMPLE_DIR / src_path.name)

# 3. Download pre-trained solar segmentation weights from Hugging Face
local_hf_weights = Path("hf_solar_pretrained.pt")
if not local_hf_weights.exists():
    print("\nDownloading pre-trained weights from Hugging Face (finloop/yolov8s-seg-solar-panels)...")
    try:
        hf_weights_path = hf_hub_download(
            repo_id="finloop/yolov8s-seg-solar-panels",
            filename="best.pt"
        )
        shutil.copy2(hf_weights_path, local_hf_weights)
        print(f"Saved pre-trained weights to: {local_hf_weights.resolve()}")
    except Exception as e:
        print(f"Hugging Face download failed ({e}), falling back to local Training results/weights/yolo11m_best.pt")
        shutil.copy2("Training results/weights/yolo11m_best.pt", local_hf_weights)
else:
    print(f"\nUsing existing pre-trained weights: {local_hf_weights.resolve()}")

# 4. Run high-resolution pre-labeling (imgsz=1280 preserves 2218x1296 detail better)
if PRELABEL_PROJECT.exists():
    shutil.rmtree(PRELABEL_PROJECT, ignore_errors=True)

model = YOLO(str(local_hf_weights))
results = model.predict(
    source=str(SAMPLE_DIR),
    imgsz=1280,
    conf=0.25,
    iou=0.5,
    retina_masks=True,
    save=False,
    save_txt=True,
    project=str(PRELABEL_PROJECT.resolve()),
    name=PRELABEL_NAME,
    exist_ok=True,
)

# 5. Copy generated .txt polygon files into roboflow_upload_150/ alongside images
save_dir = Path(results[0].save_dir) if results else (PRELABEL_PROJECT / PRELABEL_NAME)
labels_dir = save_dir / "labels"
if not labels_dir.exists():
    labels_dir = Path("runs/segment") / PRELABEL_PROJECT / PRELABEL_NAME / "labels"

copied_labels = 0
if labels_dir.exists():
    for txt_file in labels_dir.glob("*.txt"):
        cleaned_lines = []
        for line in txt_file.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) >= 7:  # class_id + at least 3 polygon vertices (6 coords)
                parts[0] = "0"
                cleaned_lines.append(" ".join(parts))
        if cleaned_lines:
            (SAMPLE_DIR / txt_file.name).write_text("\n".join(cleaned_lines) + "\n")
            copied_labels += 1

# Write classes.txt for Roboflow import
(SAMPLE_DIR / "classes.txt").write_text("solar_panel\n")

print("=" * 65)
print("Pre-labeling complete!")
print(f"Folder ready for Roboflow upload: {SAMPLE_DIR.resolve()}")
print(f"Total images: {len(selected_paths)} | Auto-labeled with solar polygons: {copied_labels}")
print("=" * 65)

