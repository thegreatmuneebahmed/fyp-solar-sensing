import os
import re
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# 1. Paths
DATASET_ROOT = Path("Image Dataset/Dataset")
WEIGHTS_PATH = Path("hayatabad_training/solar_seg_v2_1280/weights/best.pt")
if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(
        f"Trained weights not found at {WEIGHTS_PATH}. Please complete Step 4 training first!"
    )

OUTPUT_CSV = Path("raw_detections_v2_2021_2025.csv")
PROCESSED_LOG = Path("processed_images_log_v2.txt")

# 2. Spatial Calibration from KMLs/Scan_Grid.kml:
# Strip spacing = 0.001801 deg lat = 200.1 meters across 1296 vertical pixels
METERS_PER_PIXEL = 0.1544
PIXEL_AREA_M2 = METERS_PER_PIXEL ** 2  # 0.02384 m^2 per pixel
KW_PER_M2 = 0.20                       # ~200 W/m^2 (20% efficiency panel standard)

# 3. Collect all 2,550 images across 2021..2025
all_image_paths = []
for year in ["2021", "2022", "2023", "2024", "2025"]:
    year_dir = DATASET_ROOT / year
    if year_dir.exists():
        imgs = sorted([
            p for p in year_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
        all_image_paths.extend(imgs)

print(f"Found {len(all_image_paths)} total images across 2021-2025.")
print(f"Using model weights: {WEIGHTS_PATH.resolve()}")

# 4. Resume support (tracks all processed images, including 0-detection images)
records = []
processed_files = set()
if OUTPUT_CSV.exists():
    existing_df = pd.read_csv(OUTPUT_CSV)
    records = existing_df.to_dict("records")
    processed_files.update(existing_df["filename"].unique())
if PROCESSED_LOG.exists():
    processed_files.update(PROCESSED_LOG.read_text().splitlines())
if processed_files:
    print(f"Resuming: {len(processed_files)} images already processed.")

# 5. Initialize SAHI model on GPU (lower threshold 0.18 lets Bi-LSTM filter borderline detections)
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(WEIGHTS_PATH),
    confidence_threshold=0.18,
    image_size=1280,
    device="cuda:0",
)

pattern = re.compile(r"(patch\d+)_(Base\d+)_(\d{4})", re.IGNORECASE)

# 6. Run dual-scale sliced prediction (896x896 slices + full-image pass) with GREEDYNMM merging
for idx, img_path in enumerate(tqdm(all_image_paths, desc="Detecting Solar Panels")):
    img_name = img_path.name
    if img_name in processed_files:
        continue

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        continue
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    match = pattern.search(img_name)
    location_id = f"{match.group(1)}_{match.group(2)}" if match else img_path.stem
    patch_id = match.group(1) if match else "Unknown"
    base_id = match.group(2) if match else "Unknown"
    year = int(match.group(3)) if match else int(img_path.parent.name)

    result = get_sliced_prediction(
        img_rgb,
        detection_model,
        slice_height=896,
        slice_width=896,
        overlap_height_ratio=0.25,
        overlap_width_ratio=0.25,
        perform_standard_pred=True,
        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=0.50,
        verbose=0,
    )

    for obj in result.object_prediction_list:
        x1, y1, x2, y2 = obj.bbox.to_xyxy()[0:4]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        # Filter 1: Bottom-left 'Google Earth' watermark
        if cx < (w * 0.14) and cy > (h * 0.88):
            continue

        # Fast & exact polygon area calculation directly from COCO polygon vertices
        if obj.mask is not None and obj.mask.segmentation:
            pixel_area = float(sum(
                cv2.contourArea(np.array(poly, dtype=np.float32).reshape(-1, 2))
                for poly in obj.mask.segmentation if len(poly) >= 6
            ))
        else:
            pixel_area = float((x2 - x1) * (y2 - y1))

        # Filter 2: Tiny noise (< 25 pixels = < 0.6 m^2)
        if pixel_area < 25.0:
            continue

        area_m2 = round(pixel_area * PIXEL_AREA_M2, 2)
        estimated_kw = round(area_m2 * KW_PER_M2, 2)

        records.append({
            "filename": img_name,
            "location_id": location_id,
            "patch": patch_id,
            "base": base_id,
            "year": year,
            "conf": round(float(obj.score.value), 4),
            "cx": round(float(cx), 1),
            "cy": round(float(cy), 1),
            "bbox_w": round(float(x2 - x1), 1),
            "bbox_h": round(float(y2 - y1), 1),
            "pixel_area": round(pixel_area, 1),
            "area_m2": area_m2,
            "estimated_kw": estimated_kw,
        })

    processed_files.add(img_name)

    # Periodically save checkpoint every 100 images
    if (idx + 1) % 100 == 0:
        if records:
            pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)
        PROCESSED_LOG.write_text("\n".join(sorted(processed_files)) + "\n")

# Final save
df_raw = pd.DataFrame(records)
df_raw.to_csv(OUTPUT_CSV, index=False)
PROCESSED_LOG.write_text("\n".join(sorted(processed_files)) + "\n")
print("=" * 65)
print(f"Batch inference complete! Saved {len(df_raw)} raw detections to {OUTPUT_CSV.resolve()}")
print("=" * 65)
