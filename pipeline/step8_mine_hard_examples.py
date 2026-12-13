import random
import shutil
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# 1. Paths
DATASET_ROOT = Path("Image Dataset/Dataset")
PREV_UPLOAD_DIR = Path("roboflow_upload_150")
HARD_DIR = Path("roboflow_hard_75")
PRELABEL_PROJECT = Path("prelabel_hard_output")
PRELABEL_NAME = "labels_for_roboflow_hard"
RAW_CSV = Path("raw_detections_2021_2025.csv")
WEIGHTS_PATH = Path("hayatabad_training/solar_seg_1024/weights/best.pt")

HARD_DIR.mkdir(parents=True, exist_ok=True)
for old_f in HARD_DIR.glob("*"):
    if old_f.is_file():
        old_f.unlink()

# 2. Exclude the 150 images already uploaded in Batch 1
already_uploaded = set(p.name for p in PREV_UPLOAD_DIR.glob("*.jpg"))
print(f"Excluding {len(already_uploaded)} images already in {PREV_UPLOAD_DIR}")

# Load raw detections to find "hard" images (high density of borderline 0.35-0.55 conf detections)
df_raw = pd.read_csv(RAW_CSV) if RAW_CSV.exists() else pd.DataFrame()

def get_image_path(fname):
    year = fname.split("_")[-1].split(".")[0]
    p = DATASET_ROOT / year / fname
    return p if p.exists() else None

selected_files = []

# 3. Bucket 1: 35 Industrial Estate & Large-Shed Images (patch1..patch7, Base2..Base10 in 2024-2025)
must_include = [
    "patch3_Base4_2025.jpg",
    "patch4_Base8_2025.jpg",
    "patch5_Base8_2025.jpg",
    "patch3_Base4_2024.jpg",
    "patch4_Base8_2024.jpg",
    "patch5_Base8_2024.jpg",
]
for fname in must_include:
    if fname not in already_uploaded and get_image_path(fname) is not None:
        selected_files.append(fname)

industrial_candidates = []
for yr in ["2025", "2024"]:
    for p_idx in range(1, 8):
        for b_idx in range(2, 12):
            fname = f"patch{p_idx}_Base{b_idx}_{yr}.jpg"
            if fname not in already_uploaded and fname not in selected_files:
                if get_image_path(fname) is not None:
                    industrial_candidates.append(fname)

if not df_raw.empty:
    # Rank industrial candidates by number of borderline detections (conf < 0.55) + total area
    ind_df = df_raw[df_raw["filename"].isin(industrial_candidates)].copy()
    ind_df["is_borderline"] = (ind_df["conf"] < 0.55).astype(int)
    ranked_ind = (
        ind_df.groupby("filename")
        .agg(borderline=("is_borderline", "sum"), total=("conf", "count"))
        .sort_values(["borderline", "total"], ascending=False)
        .index.tolist()
    )
    for f in ranked_ind:
        if len(selected_files) < 35:
            selected_files.append(f)

random.seed(42)
for f in industrial_candidates:
    if len(selected_files) < 35 and f not in selected_files:
        selected_files.append(f)

print(f"Bucket 1 (Industrial Estate & Large Roofs): {len(selected_files)} images selected")

# 4. Bucket 2: 25 Dense Small-Rooftop Residential Hard Examples (patch8..patch34 in 2024-2025)
res_candidates = []
for yr in ["2025", "2024"]:
    for p_idx in range(8, 35):
        for b_idx in range(1, 16):
            fname = f"patch{p_idx}_Base{b_idx}_{yr}.jpg"
            if fname not in already_uploaded and fname not in selected_files:
                if get_image_path(fname) is not None:
                    res_candidates.append(fname)

if not df_raw.empty:
    res_df = df_raw[df_raw["filename"].isin(res_candidates)].copy()
    res_df["is_small_or_uncertain"] = ((res_df["conf"] < 0.52) | (res_df["area_m2"] < 25.0)).astype(int)
    ranked_res = (
        res_df.groupby("filename")
        .agg(hard_score=("is_small_or_uncertain", "sum"))
        .sort_values("hard_score", ascending=False)
        .index.tolist()
    )
    # Pick across distinct patches so we don't cluster in just one patch
    used_patches = set()
    for f in ranked_res:
        patch_id = f.split("_")[0]
        if len(selected_files) < 60 and patch_id not in used_patches:
            selected_files.append(f)
            used_patches.add(patch_id)
    for f in ranked_res:
        if len(selected_files) < 60 and f not in selected_files:
            selected_files.append(f)

print(f"Bucket 1 + 2 (+ Dense Residential Hard Examples): {len(selected_files)} images selected")

# 5. Bucket 3: 15 Hazy / Glare / Transition Year Images (2022-2023)
early_candidates = []
for yr in ["2023", "2022"]:
    for p_idx in range(1, 35):
        for b_idx in range(1, 16):
            fname = f"patch{p_idx}_Base{b_idx}_{yr}.jpg"
            if fname not in already_uploaded and fname not in selected_files:
                if get_image_path(fname) is not None:
                    early_candidates.append(fname)

if not df_raw.empty:
    early_df = df_raw[df_raw["filename"].isin(early_candidates)].copy()
    early_df["is_uncertain"] = (early_df["conf"] < 0.55).astype(int)
    ranked_early = (
        early_df.groupby("filename")
        .agg(uncertain=("is_uncertain", "sum"))
        .sort_values("uncertain", ascending=False)
        .index.tolist()
    )
    for f in ranked_early:
        if len(selected_files) < 75 and f not in selected_files:
            selected_files.append(f)

for f in early_candidates:
    if len(selected_files) < 75 and f not in selected_files:
        selected_files.append(f)

print(f"Total new hard-example images selected: {len(selected_files)}")

# Copy all 75 images into roboflow_hard_75/
for fname in selected_files:
    src = get_image_path(fname)
    shutil.copy2(src, HARD_DIR / fname)

# 6. Pre-label with our trained YOLO11m-seg (best.pt) at imgsz=1280, conf=0.22
if PRELABEL_PROJECT.exists():
    shutil.rmtree(PRELABEL_PROJECT, ignore_errors=True)

print(f"\nPre-labeling 75 hard images using {WEIGHTS_PATH.resolve()}...")
model = YOLO(str(WEIGHTS_PATH))
results = model.predict(
    source=str(HARD_DIR),
    imgsz=1280,
    conf=0.22,
    iou=0.5,
    retina_masks=True,
    save=False,
    save_txt=True,
    project=str(PRELABEL_PROJECT.resolve()),
    name=PRELABEL_NAME,
    exist_ok=True,
)

save_dir = Path(results[0].save_dir) if results else (PRELABEL_PROJECT / PRELABEL_NAME)
labels_dir = save_dir / "labels"

copied_labels = 0
if labels_dir.exists():
    for txt_file in labels_dir.glob("*.txt"):
        cleaned_lines = []
        for line in txt_file.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) >= 7:
                parts[0] = "0"
                cleaned_lines.append(" ".join(parts))
        if cleaned_lines:
            (HARD_DIR / txt_file.name).write_text("\n".join(cleaned_lines) + "\n")
            copied_labels += 1

(HARD_DIR / "classes.txt").write_text("solar_panel\n")

print("=" * 65)
print("Hard-example mining & pre-labeling complete!")
print(f"Folder ready for Roboflow upload: {HARD_DIR.resolve()}")
print(f"Total new images: {len(selected_files)} | Pre-labeled with polygons: {copied_labels}")
print("=" * 65)

