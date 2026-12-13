#!/usr/bin/env python3
"""Pack the Hayatabad study results in pipeline/ into the small files the web app serves.

Run after step5 / step6:   python3 scripts/export_study.py [results folder]
Writes backend/study_data/summary.json and detections.json, and copies the research
graphs to frontend/images/study/. Without an argument the files are read from new/;
a results folder is searched by file name. The checkpoint always comes from new/.

Per-location forecasts for 2026-2028 are not saved by step6, so they are computed here
with the saved LSTM checkpoint, using step6's own model and feature code.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NEW = ROOT / "pipeline"
OUT = ROOT / "backend/study_data"
GRAPHS = ROOT / "frontend/images/study"
RESULTS = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else NEW
FORECAST_PNG = "hayatabad_lstm_forecast_2021_2028.png"
GROWTH_PNG = "hayatabad_solar_growth_2021_2025.png"
# Panels cut from the 2x2 forecast figure, as fractions of its size: left, top, right, bottom.
PANELS = {"actual-vs-predicted.png": (0.494, 0.036, 1.0, 0.512), "density-heatmap.png": (0.5, 0.517, 1.0, 1.0)}
YEARS = [2021, 2022, 2023, 2024, 2025]
FUTURE = [2026, 2027, 2028]
IMAGE_SIZE = [2218, 1296]
GSD = 0.1544


def source(name: str) -> Path:
    direct = RESULTS / name
    if direct.is_file():
        return direct
    found = sorted(RESULTS.rglob(name)) if RESULTS != NEW else []
    if not found:
        raise SystemExit(f"{name} not found under {RESULTS}")
    return found[0]


def publish_graphs() -> None:
    """Copy the supplied figures unchanged and cut out the two panels the page shows alone."""
    GRAPHS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source(GROWTH_PNG), GRAPHS / "solar-growth.png")
    shutil.copyfile(source(FORECAST_PNG), GRAPHS / "lstm-forecast.png")
    with Image.open(source(FORECAST_PNG)) as figure:
        width, height = figure.size
        for name, (left, top, right, bottom) in PANELS.items():
            figure.crop((round(left * width), round(top * height), round(right * width), round(bottom * height))).save(GRAPHS / name)


def load_step6():
    spec = importlib.util.spec_from_file_location("step6", NEW / "step6_lstm_temporal_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forecast_per_location(step6, summary: pd.DataFrame):
    """Roll the saved forecaster forward. Returns ([(patch, base, id)], {year: (N, 3)})."""
    tensor, keys, key_to_idx = step6.build_spatiotemporal_tensor(summary)
    # Same saturation cap as step6.run_module_b_forecaster.
    cap = np.array(
        [
            max(float(tensor[:, :, i].max()), np.log1p(floor)) * 1.12
            for i, floor in enumerate((200.0, 20000.0, 4000.0))
        ],
        dtype=np.float32,
    )
    model = step6.SpatioTemporalLSTMForecaster()
    model.load_state_dict(torch.load(NEW / "hayatabad_training/lstm_forecaster.pt", map_location="cpu", weights_only=True))
    model.eval()

    sequence, result = tensor.copy(), {}
    for year in FUTURE:
        with torch.no_grad():
            state = model(torch.tensor(sequence[:, -4:, :]), torch.tensor(cap).unsqueeze(0)).numpy()
        state = np.maximum(state, sequence[:, -1, :3])
        neighbours = step6.compute_neighbor_means(state, keys, key_to_idx)
        when = np.full((len(keys), 1), (year - 2021) / 7.0, dtype=np.float32)
        step = np.concatenate([state, neighbours[:, None], when], axis=1)[:, None, :]
        sequence = np.concatenate([sequence, step.astype(np.float32)], axis=1)
        result[year] = np.expm1(state)
    return [(int(p), int(b), loc) for p, b, loc in keys], result


def yearly_totals(frame: pd.DataFrame) -> dict:
    grouped = frame.groupby("year").agg(arrays=("conf", "count"), kw=("estimated_kw", "sum"))
    return {int(y): (int(r.arrays), round(float(r.kw) / 1000.0, 3)) for y, r in grouped.iterrows()}


def main() -> None:
    summary = pd.read_csv(source("hayatabad_location_year_summary.csv"))
    clean = pd.read_csv(source("clean_solar_detections_2021_2025.csv"))
    raw = pd.read_csv(source("raw_detections_v2_2021_2025.csv"))
    forecast = pd.read_csv(source("hayatabad_lstm_forecast_2021_2028.csv"))
    metrics = json.loads(source("hayatabad_lstm_metrics.json").read_text())

    keys, future = forecast_per_location(load_step6(), summary)

    # The recomputed forecast must agree with what step6 reported, or the files are out of step.
    for year in FUTURE:
        saved = float(forecast.loc[forecast.year == year, "total_capacity_mw"].iloc[0])
        computed = float(future[year][:, 2].sum()) / 1000.0
        if abs(saved - computed) > 0.01 * saved:
            raise SystemExit(f"{year}: checkpoint gives {computed:.1f} MW but the CSV says {saved:.1f} MW. Re-run step6.")

    raw_totals = yearly_totals(raw)
    city = []
    for row in forecast.itertuples():
        year = int(row.year)
        entry = {
            "year": year,
            "forecast": year in FUTURE,
            "arrays": int(row.total_solar_arrays),
            "capacityMw": round(float(row.total_capacity_mw), 3),
            "areaM2": round(float(row.total_area_m2), 2),
            "adoptionPct": round(float(row.adoption_rate_pct), 2),
        }
        if year in raw_totals:
            entry["rawArrays"], entry["rawCapacityMw"] = raw_totals[year]
        city.append(entry)

    counts = summary.set_index(["location_id", "year"])
    locations = []
    for index, (patch, base, loc) in enumerate(keys):
        kw = [round(float(counts.loc[(loc, y), "total_estimated_kw"]), 1) for y in YEARS]
        arrays = [int(counts.loc[(loc, y), "solar_array_count"]) for y in YEARS]
        kw += [round(float(future[y][index, 2]), 1) for y in FUTURE]
        arrays += [int(round(float(future[y][index, 0]))) for y in FUTURE]
        locations.append({"id": loc, "patch": patch, "base": base, "kw": kw, "arrays": arrays})

    # Per location and year: [x, y, w, h, kW, detector confidence, filled-or-weak]
    detections: dict = {loc: {} for _, _, loc in keys}
    for r in clean.itertuples():
        detections[r.location_id].setdefault(str(int(r.year)), []).append(
            [
                round(r.cx - r.bbox_w / 2), round(r.cy - r.bbox_h / 2), round(r.bbox_w), round(r.bbox_h),
                round(float(r.estimated_kw), 2), round(float(r.conf), 2), int(bool(r.interpolated)),
            ]
        )
    raw_counts: dict = {}
    for (loc, year), n in raw.groupby(["location_id", "year"]).size().items():
        raw_counts.setdefault(loc, {})[str(int(year))] = int(n)

    publish_graphs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "area": "Hayatabad, Peshawar",
                "years": YEARS + FUTURE,
                "gsdMetersPerPixel": GSD,
                "city": city,
                "locations": locations,
                "refiner": metrics["bilstm_refiner"],
                "backtest": metrics["lstm_forecaster_2025_backtest"],
                "rawDetections": int(len(raw)),
            },
            separators=(",", ":"),
        )
    )
    (OUT / "detections.json").write_text(
        json.dumps({"imageSize": IMAGE_SIZE, "boxes": detections, "rawCounts": raw_counts}, separators=(",", ":"))
    )
    print(f"Wrote {OUT}/summary.json and detections.json ({len(locations)} locations, {len(clean)} detections).")


if __name__ == "__main__":
    main()
