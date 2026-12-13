import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_CSV = Path("raw_detections_2021_2025.csv")
CLEAN_CSV = Path("clean_solar_detections_2021_2025.csv")
LOCATION_SUMMARY_CSV = Path("hayatabad_location_year_summary.csv")
YEARLY_SUMMARY_CSV = Path("hayatabad_yearly_growth_2021_2025.csv")
CHART_PNG = Path("hayatabad_solar_growth_2021_2025.png")
DATASET_ROOT = Path("Image Dataset/Dataset")

DIST_THRESHOLD_PX = 30.0  # ~4.6 meters on 2218x1296 image

if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Run step5_detect_all_2550.py first! Missing: {INPUT_CSV}")

df = pd.read_csv(INPUT_CSV)
cleaned_rows = []

for loc_id, group in df.groupby("location_id"):
    group = group.sort_values("year").copy()
    clusters = []

    for _, row in group.iterrows():
        matched = False
        for cluster in clusters:
            mean_cx = np.mean([r["cx"] for r in cluster])
            mean_cy = np.mean([r["cy"] for r in cluster])
            if np.hypot(row["cx"] - mean_cx, row["cy"] - mean_cy) <= DIST_THRESHOLD_PX:
                cluster.append(row.to_dict())
                matched = True
                break
        if not matched:
            clusters.append([row.to_dict()])

    for cluster in clusters:
        years_present = sorted(list(set(int(r["year"]) for r in cluster)))
        max_conf = max(float(r["conf"]) for r in cluster)

        # Rule 1: Drop 1-year transient false positives before 2025 unless high confidence
        if len(years_present) == 1 and years_present[0] < 2025 and max_conf < 0.65:
            continue

        # Keep highest-confidence detection per year within the cluster
        year_map = {}
        for r in cluster:
            yr = int(r["year"])
            if yr not in year_map or r["conf"] > year_map[yr]["conf"]:
                r_copy = r.copy()
                r_copy["interpolated"] = False
                year_map[yr] = r_copy

        # Rule 2: Interpolate missing years once installed (if confirmed in >=2 years or in 2025)
        first_year = min(year_map.keys())
        last_year = max(year_map.keys())
        end_year = 2025 if (last_year == 2025 or len(years_present) >= 2) else last_year

        for yr in range(first_year, end_year + 1):
            if yr not in year_map:
                template = year_map[yr - 1].copy()
                template.update({
                    "year": yr,
                    "filename": f"{loc_id}_{yr}.jpg",
                    "interpolated": True,
                })
                year_map[yr] = template

        cleaned_rows.extend(year_map.values())

df_clean = pd.DataFrame(cleaned_rows).sort_values(["location_id", "year", "cx", "cy"])
df_clean.to_csv(CLEAN_CSV, index=False)

# Build complete grid of all 2,550 images (510 locations x 5 years) so 0-panel images are included
all_grid = []
pattern = re.compile(r"(patch\d+)_(Base\d+)_(\d{4})", re.IGNORECASE)
for yr in [2021, 2022, 2023, 2024, 2025]:
    yr_dir = DATASET_ROOT / str(yr)
    if yr_dir.exists():
        for p in sorted(yr_dir.glob("*.jpg")):
            m = pattern.search(p.name)
            if m:
                all_grid.append({
                    "location_id": f"{m.group(1)}_{m.group(2)}",
                    "patch": m.group(1),
                    "base": m.group(2),
                    "year": int(m.group(3)),
                })

df_grid = pd.DataFrame(all_grid)
grouped = df_clean.groupby(["location_id", "year"]).agg(
    solar_array_count=("conf", "count"),
    total_area_m2=("area_m2", "sum"),
    total_estimated_kw=("estimated_kw", "sum"),
).reset_index()

summary = pd.merge(df_grid, grouped, on=["location_id", "year"], how="left")
summary["solar_array_count"] = summary["solar_array_count"].fillna(0).astype(int)
summary["total_area_m2"] = summary["total_area_m2"].fillna(0.0).round(2)
summary["total_estimated_kw"] = summary["total_estimated_kw"].fillna(0.0).round(2)
summary.to_csv(LOCATION_SUMMARY_CSV, index=False)

# Aggregate city-wide yearly growth across Hayatabad
yearly = summary.groupby("year").agg(
    total_locations=("location_id", "count"),
    locations_with_solar=("solar_array_count", lambda s: int((s > 0).sum())),
    total_solar_arrays=("solar_array_count", "sum"),
    total_area_m2=("total_area_m2", "sum"),
    total_capacity_kw=("total_estimated_kw", "sum"),
).reset_index()
yearly["adoption_rate_pct"] = (yearly["locations_with_solar"] / yearly["total_locations"] * 100).round(2)
yearly["total_capacity_mw"] = (yearly["total_capacity_kw"] / 1000.0).round(3)
yearly.to_csv(YEARLY_SUMMARY_CSV, index=False)

print("\n=== HAYATABAD 5-YEAR SOLAR GROWTH SUMMARY (2021-2025) ===")
print(yearly.to_string(index=False))

# Plot 4-panel summary chart for FYP report
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Hayatabad Peshawar — Rooftop Solar Growth (2021–2025)", fontsize=16, fontweight="bold")
years_str = yearly["year"].astype(str).tolist()

axes[0, 0].bar(years_str, yearly["total_solar_arrays"], color="#1E88E5")
axes[0, 0].set_title("Total Solar Arrays Detected", fontweight="bold")

axes[0, 1].plot(years_str, yearly["adoption_rate_pct"], "o-", color="#D81B60", linewidth=2.5)
axes[0, 1].set_title("Grid Location Adoption Rate (%)", fontweight="bold")
axes[0, 1].set_ylim(0, 100)

axes[1, 0].bar(years_str, yearly["total_area_m2"], color="#43A047")
axes[1, 0].set_title("Total Solar Panel Area (m²)", fontweight="bold")

axes[1, 1].plot(years_str, yearly["total_capacity_mw"], "s-", color="#FB8C00", linewidth=2.5)
axes[1, 1].set_title("Estimated Installed Capacity (MW)", fontweight="bold")

plt.tight_layout()
plt.savefig(CHART_PNG, dpi=200, bbox_inches="tight")
print(f"\nSaved files:\n  1. {CLEAN_CSV}\n  2. {LOCATION_SUMMARY_CSV}\n  3. {YEARLY_SUMMARY_CSV}\n  4. {CHART_PNG}")

