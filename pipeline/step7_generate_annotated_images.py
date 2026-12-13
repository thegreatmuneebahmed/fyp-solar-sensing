import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# 1. Paths
SOURCE_ROOT = Path("Image Dataset/Dataset")
OUTPUT_ROOT = Path("Annotated Image Dataset")
CLEAN_CSV = Path("clean_solar_detections_2021_2025.csv")

if not CLEAN_CSV.exists():
    raise FileNotFoundError(f"Missing {CLEAN_CSV}. Please run step6_temporal_postprocess.py first!")

# Load cleaned detections and group by (year, filename) and (location_id, year)
df = pd.read_csv(CLEAN_CSV)
detections_by_loc_year = {}
for (loc_id, yr), grp in df.groupby(["location_id", "year"]):
    detections_by_loc_year[(str(loc_id), int(yr))] = grp.to_dict("records")


def annotate_single_image(args):
    src_path, dst_path, year = args
    img = cv2.imread(str(src_path))
    if img is None:
        return False

    h, w = img.shape[:2]
    stem_parts = src_path.stem.split("_")
    loc_id = f"{stem_parts[0]}_{stem_parts[1]}" if len(stem_parts) >= 2 else src_path.stem
    dets = detections_by_loc_year.get((loc_id, int(year)), [])

    if dets:
        overlay = img.copy()

        # First pass: draw semi-transparent fill inside each bounding box
        for d in dets:
            cx, cy = float(d["cx"]), float(d["cy"])
            bw, bh = float(d["bbox_w"]), float(d["bbox_h"])
            x1 = max(0, int(round(cx - bw / 2.0)))
            y1 = max(0, int(round(cy - bh / 2.0)))
            x2 = min(w - 1, int(round(cx + bw / 2.0)))
            y2 = min(h - 1, int(round(cy + bh / 2.0)))

            # Bright cyan/green highlight for direct detections, amber for temporally interpolated
            is_interp = bool(d.get("interpolated", False))
            fill_color = (0, 180, 255) if is_interp else (0, 230, 118)  # BGR
            cv2.rectangle(overlay, (x1, y1), (x2, y2), fill_color, -1)

        # Blend semi-transparent fill (25% opacity so solar panel grid lines stay visible)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        # Second pass: draw crisp bounding boxes and compact labels
        for d in dets:
            cx, cy = float(d["cx"]), float(d["cy"])
            bw, bh = float(d["bbox_w"]), float(d["bbox_h"])
            conf = float(d["conf"])
            x1 = max(0, int(round(cx - bw / 2.0)))
            y1 = max(0, int(round(cy - bh / 2.0)))
            x2 = min(w - 1, int(round(cx + bw / 2.0)))
            y2 = min(h - 1, int(round(cy + bh / 2.0)))

            is_interp = bool(d.get("interpolated", False))
            box_color = (0, 165, 255) if is_interp else (0, 220, 80)  # BGR

            # Bounding box outline
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2, lineType=cv2.LINE_AA)

            # Compact label tag above box
            label = f"solar {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.40
            thickness = 1
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

            ty1 = max(0, y1 - th - 6)
            ty2 = ty1 + th + 6
            tx2 = min(w - 1, x1 + tw + 6)

            cv2.rectangle(img, (x1, ty1), (tx2, ty2), box_color, -1)
            cv2.putText(
                img, label, (x1 + 3, ty2 - 3),
                font, font_scale, (0, 0, 0), thickness, lineType=cv2.LINE_AA
            )

    # Draw top-left presentation summary banner
    total_panels = len(dets)
    total_area = sum(float(d["area_m2"]) for d in dets)
    total_kw = sum(float(d["estimated_kw"]) for d in dets)
    banner_text = (
        f"{loc_id} ({year}) | Solar Arrays: {total_panels} | "
        f"Area: {total_area:.1f} m2 | Est. Power: {total_kw:.1f} kW"
    )

    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.65
    thickness = 1
    (bw_t, bh_t), _ = cv2.getTextSize(banner_text, font, font_scale, thickness)
    pad = 12
    banner_overlay = img.copy()
    cv2.rectangle(banner_overlay, (15, 15), (15 + bw_t + pad * 2, 15 + bh_t + pad * 2), (20, 20, 20), -1)
    cv2.addWeighted(banner_overlay, 0.75, img, 0.25, 0, img)
    cv2.rectangle(img, (15, 15), (15 + bw_t + pad * 2, 15 + bh_t + pad * 2), (0, 220, 80), 2, lineType=cv2.LINE_AA)
    cv2.putText(
        img, banner_text, (15 + pad, 15 + bh_t + pad - 2),
        font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return True


if __name__ == "__main__":
    tasks = []
    for year in ["2021", "2022", "2023", "2024", "2025"]:
        src_year_dir = SOURCE_ROOT / year
        dst_year_dir = OUTPUT_ROOT / year
        dst_year_dir.mkdir(parents=True, exist_ok=True)

        if src_year_dir.exists():
            for img_path in sorted(src_year_dir.glob("*.jpg")):
                tasks.append((img_path, dst_year_dir / img_path.name, int(year)))

    print(f"Generating {len(tasks)} annotated images into '{OUTPUT_ROOT.resolve()}'...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(tqdm(executor.map(annotate_single_image, tasks), total=len(tasks), desc="Annotating Images"))

    print("=" * 65)
    print(f"Done! All {len(tasks)} annotated images saved in:\n{OUTPUT_ROOT.resolve()}")
    print("=" * 65)

