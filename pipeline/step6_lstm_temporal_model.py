import json
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# ==============================================================================
# Paths & Configuration
# ==============================================================================
INPUT_CSV = Path("raw_detections_v2_2021_2025.csv")
CLEAN_CSV = Path("clean_solar_detections_2021_2025.csv")
LOCATION_SUMMARY_CSV = Path("hayatabad_location_year_summary.csv")
YEARLY_SUMMARY_CSV = Path("hayatabad_yearly_growth_2021_2025.csv")
FORECAST_CSV = Path("hayatabad_lstm_forecast_2021_2028.csv")
METRICS_JSON = Path("hayatabad_lstm_metrics.json")
HISTORICAL_PNG = Path("hayatabad_solar_growth_2021_2025.png")
FORECAST_PNG = Path("hayatabad_lstm_forecast_2021_2028.png")
BILSTM_CKPT = Path("hayatabad_training/bilstm_refiner.pt")
FORECASTER_CKPT = Path("hayatabad_training/lstm_forecaster.pt")
DATASET_ROOT = Path("Image Dataset/Dataset")

YEARS = [2021, 2022, 2023, 2024, 2025]
DIST_THRESHOLD_PX = 35.0
IOU_THRESHOLD = 0.25
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Helper Functions
# ==============================================================================
def bbox_from_row(row):
    cx, cy = float(row["cx"]), float(row["cy"])
    bw, bh = float(row["bbox_w"]), float(row["bbox_h"])
    return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)


def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter)


def extract_crop_features(img_bgr, box):
    """Extract 5 visual appearance features directly from the rooftop crop."""
    if img_bgr is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    h, w = img_bgr.shape[:2]
    x1 = max(0, min(w - 2, int(round(box[0]))))
    y1 = max(0, min(h - 2, int(round(box[1]))))
    x2 = max(x1 + 2, min(w, int(round(box[2]))))
    y2 = max(y1 + 2, min(h, int(round(box[3]))))

    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # BGR -> RGB mean normalized to [0, 1]
    mean_b, mean_g, mean_r = crop.mean(axis=(0, 1)) / 255.0
    blue_darkness = float((mean_b - mean_r) / (mean_b + mean_r + 1e-5))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    grid_energy = float(np.log1p(max(0.0, lap_var)) / 10.0)
    return [float(mean_r), float(mean_g), float(mean_b), blue_darkness, grid_energy]


# ==============================================================================
# Module A: Bidirectional LSTM Detection Refiner
# ==============================================================================
class BiLSTMDetectionRefiner(nn.Module):
    def __init__(self, input_size=10, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.head = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out)
        logits = self.head(out).squeeze(-1)
        return logits


def run_module_a_bilstm():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Run step5_detect_all_2550.py first! Missing: {INPUT_CSV}")

    print("\n" + "=" * 70)
    print("MODULE A: Building 5-Year Rooftop Sequences & Training Bi-LSTM Refiner")
    print("=" * 70)
    df = pd.read_csv(INPUT_CSV)

    # Index all available images per (location_id, year)
    pattern = re.compile(r"(patch\d+)_(Base\d+)_(\d{4})", re.IGNORECASE)
    image_lookup = {}
    all_grid = []
    for yr in YEARS:
        yr_dir = DATASET_ROOT / str(yr)
        if yr_dir.exists():
            for p in sorted(yr_dir.glob("*.jpg")):
                m = pattern.search(p.name)
                if m:
                    loc_id = f"{m.group(1)}_{m.group(2)}"
                    image_lookup[(loc_id, yr)] = p
                    all_grid.append({
                        "location_id": loc_id,
                        "patch": m.group(1),
                        "base": m.group(2),
                        "year": yr,
                    })

    # Cluster candidate detections per location across 2021-2025
    clusters = []  # each item: dict(location_id, patch, base, year_map, ref_box, mean_cx, mean_cy)
    for loc_id, group in tqdm(df.groupby("location_id"), desc="Clustering & Extracting Crop Features"):
        group = group.sort_values("year")
        loc_clusters = []

        for _, row in group.iterrows():
            r_dict = row.to_dict()
            r_box = bbox_from_row(r_dict)
            matched = False
            for c in loc_clusters:
                dist = np.hypot(r_dict["cx"] - c["mean_cx"], r_dict["cy"] - c["mean_cy"])
                iou = compute_iou(r_box, c["ref_box"])
                if dist <= DIST_THRESHOLD_PX or iou >= IOU_THRESHOLD:
                    c["rows"].append(r_dict)
                    c["mean_cx"] = float(np.mean([x["cx"] for x in c["rows"]]))
                    c["mean_cy"] = float(np.mean([x["cy"] for x in c["rows"]]))
                    # Update reference box to highest-confidence detection so far
                    best_r = max(c["rows"], key=lambda x: x["conf"])
                    c["ref_box"] = bbox_from_row(best_r)
                    matched = True
                    break
            if not matched:
                loc_clusters.append({
                    "location_id": loc_id,
                    "patch": r_dict["patch"],
                    "base": r_dict["base"],
                    "rows": [r_dict],
                    "mean_cx": float(r_dict["cx"]),
                    "mean_cy": float(r_dict["cy"]),
                    "ref_box": r_box,
                })

        # Load the 5 images for this location once and extract crop appearance features
        imgs_by_yr = {}
        for yr in YEARS:
            p = image_lookup.get((loc_id, yr))
            imgs_by_yr[yr] = cv2.imread(str(p)) if p is not None else None

        for c in loc_clusters:
            year_map = {}
            for r in c["rows"]:
                yr = int(r["year"])
                if yr not in year_map or r["conf"] > year_map[yr]["conf"]:
                    year_map[yr] = r

            seq_feats = np.zeros((5, 10), dtype=np.float32)
            for t_idx, yr in enumerate(YEARS):
                time_norm = (yr - 2021) / 4.0
                if yr in year_map:
                    r = year_map[yr]
                    aspect = min(r["bbox_w"], r["bbox_h"]) / max(r["bbox_w"], r["bbox_h"], 1.0)
                    det_feats = [
                        float(r["conf"]),
                        float(np.log1p(max(0.0, r["area_m2"])) / 8.0),
                        float(aspect),
                        1.0,
                        time_norm,
                    ]
                    crop_box = bbox_from_row(r)
                else:
                    det_feats = [0.0, 0.0, 0.0, 0.0, time_norm]
                    crop_box = c["ref_box"]

                vis_feats = extract_crop_features(imgs_by_yr[yr], crop_box)
                seq_feats[t_idx] = det_feats + vis_feats

            c["year_map"] = year_map
            c["features"] = seq_feats
            clusters.append(c)

    print(f"Total spatio-temporal rooftop clusters built: {len(clusters)}")

    # Build high-confidence positive & negative anchor sequences for Bi-LSTM training
    anchor_X = []
    anchor_y = []
    anchor_is_pos = []

    for c in clusters:
        ym = c["year_map"]
        years_present = sorted(ym.keys())
        high_conf_years = [yr for yr, r in ym.items() if r["conf"] >= 0.45]
        max_conf = max(r["conf"] for r in ym.values())

        is_pos = (len(high_conf_years) >= 2) or (2025 in ym and ym[2025]["conf"] >= 0.65)
        is_neg = (len(years_present) == 1 and years_present[0] < 2025 and max_conf < 0.30)

        if is_pos:
            conf_35 = [yr for yr, r in ym.items() if r["conf"] >= 0.35]
            start_yr = min(conf_35) if conf_35 else min(years_present)
            target = np.array([1.0 if yr >= start_yr else 0.0 for yr in YEARS], dtype=np.float32)
            anchor_X.append(c["features"])
            anchor_y.append(target)
            anchor_is_pos.append(1)
        elif is_neg:
            target = np.zeros(5, dtype=np.float32)
            anchor_X.append(c["features"])
            anchor_y.append(target)
            anchor_is_pos.append(0)

    anchor_X = np.stack(anchor_X)
    anchor_y = np.stack(anchor_y)
    anchor_is_pos = np.array(anchor_is_pos)

    # 80/20 train-val split
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(anchor_X))
    split_idx = int(0.8 * len(anchor_X))
    train_idx, val_idx = perm[:split_idx], perm[split_idx:]

    X_train = torch.tensor(anchor_X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(anchor_y[train_idx], dtype=torch.float32)
    pos_train = torch.tensor(anchor_is_pos[train_idx], dtype=torch.bool)

    X_val = torch.tensor(anchor_X[val_idx], dtype=torch.float32)
    y_val = torch.tensor(anchor_y[val_idx], dtype=torch.float32)
    pos_val = torch.tensor(anchor_is_pos[val_idx], dtype=torch.bool)

    print(
        f"Bi-LSTM anchors -> Train: {len(X_train)} "
        f"(pos={int(pos_train.sum())}, neg={int((~pos_train).sum())}) | "
        f"Val: {len(X_val)}"
    )

    model = BiLSTMDetectionRefiner(input_size=10, hidden_size=64, num_layers=2, dropout=0.2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_loss = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(TensorDataset(X_train, y_train, pos_train), batch_size=256, shuffle=True)

    for epoch in range(1, 36):
        model.train()
        total_loss = 0.0
        for bx, by, bpos in train_loader:
            bx = bx.to(DEVICE)
            by = by.to(DEVICE)
            bpos = bpos.to(DEVICE)

            # 25% masked-year detector dropout on positive anchors so Bi-LSTM learns visual+temporal recovery
            if bpos.any():
                drop_mask = (torch.rand(bx.shape[0], bx.shape[1], device=DEVICE) < 0.25) & bpos.unsqueeze(1)
                bx_aug = bx.clone()
                bx_aug[:, :, :4][drop_mask] = 0.0
            else:
                bx_aug = bx

            logits = model(bx_aug)
            probs = torch.sigmoid(logits)
            loss_bce = bce_loss(logits, by)
            loss_mono = 0.5 * torch.relu(probs[:, :-1] - probs[:, 1:]).mean()
            loss = loss_bce + loss_mono

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        if epoch in (1, 10, 20, 35):
            print(f"  Epoch {epoch:2d}/35 | Train Loss: {total_loss / len(X_train):.4f}")

    # Evaluate Bi-LSTM on held-out validation anchors + masked-year recovery test
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val.to(DEVICE))).cpu().numpy()
        # Masked-year recovery test: zero out detector features at yr=2024 on positive val anchors
        X_val_masked = X_val.clone()
        X_val_masked[pos_val, 3, :4] = 0.0
        masked_probs = torch.sigmoid(model(X_val_masked.to(DEVICE))).cpu().numpy()

    preds = (val_probs >= 0.5).astype(int).ravel()
    targets = (y_val.numpy() >= 0.5).astype(int).ravel()
    tp = int(((preds == 1) & (targets == 1)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())

    val_acc = (tp + tn) / max(1, len(preds))
    val_prec = tp / max(1, tp + fp)
    val_rec = tp / max(1, tp + fn)
    val_f1 = 2 * val_prec * val_rec / max(1e-8, val_prec + val_rec)

    pos_2024_mask = (pos_val.numpy()) & (y_val.numpy()[:, 3] == 1.0)
    masked_2024_recall = float((masked_probs[pos_2024_mask, 3] >= 0.5).mean()) if pos_2024_mask.any() else 0.0

    print(
        f"Bi-LSTM Val Metrics -> Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | "
        f"Rec: {val_rec:.4f} | F1: {val_f1:.4f} | Masked-2024 Recovery Recall: {masked_2024_recall:.4f}"
    )

    BILSTM_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), BILSTM_CKPT)

    # Run Bi-LSTM inference across all clusters
    all_X = torch.tensor(np.stack([c["features"] for c in clusters]), dtype=torch.float32)
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(all_X), 1024):
            batch_x = all_X[i : i + 1024].to(DEVICE)
            all_probs.append(torch.sigmoid(model(batch_x)).cpu().numpy())
    all_probs = np.vstack(all_probs)

    cleaned_rows = []
    for c_idx, c in enumerate(clusters):
        ym = c["year_map"]
        # Identify confirmed years in cluster for filling geometry on missed years
        confirmed_years = [yr for yr, r in ym.items() if r["conf"] >= 0.35]
        if not confirmed_years:
            confirmed_years = list(ym.keys())

        for t_idx, yr in enumerate(YEARS):
            prob = float(all_probs[c_idx, t_idx])
            raw_r = ym.get(yr)
            raw_conf = float(raw_r["conf"]) if raw_r is not None else 0.0

            # Keep if Bi-LSTM approves OR direct high-confidence 2025 detection
            keep = (prob >= 0.50) or (yr == 2025 and raw_conf >= 0.50)
            if not keep:
                continue

            if raw_r is not None:
                out_row = raw_r.copy()
                out_row["interpolated"] = raw_conf < 0.35
                out_row["bilstm_prob"] = round(prob, 4)
            else:
                nearest_yr = min(confirmed_years, key=lambda y0: abs(y0 - yr))
                template = ym[nearest_yr].copy()
                template.update({
                    "year": yr,
                    "filename": f"{c['location_id']}_{yr}.jpg",
                    "interpolated": True,
                    "bilstm_prob": round(prob, 4),
                })
                out_row = template

            cleaned_rows.append(out_row)

    df_clean = pd.DataFrame(cleaned_rows).sort_values(["location_id", "year", "cx", "cy"])
    df_clean.to_csv(CLEAN_CSV, index=False)

    # Complete 2,550 location-year summary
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

    print("\n=== HAYATABAD 5-YEAR SOLAR GROWTH SUMMARY (v2 + Bi-LSTM) ===")
    print(yearly.to_string(index=False))

    bilstm_metrics = {
        "total_clusters": len(clusters),
        "val_accuracy": round(val_acc, 4),
        "val_precision": round(val_prec, 4),
        "val_recall": round(val_rec, 4),
        "val_f1": round(val_f1, 4),
        "masked_2024_recovery_recall": round(masked_2024_recall, 4),
        "cleaned_detections_count": len(df_clean),
        "recovered_or_interpolated_count": int(df_clean["interpolated"].sum()),
    }
    return summary, yearly, bilstm_metrics


# ==============================================================================
# Module B: Spatio-Temporal LSTM Growth & Capacity Forecaster (2025 Backtest + 2026-2028)
# ==============================================================================
class SpatioTemporalLSTMForecaster(nn.Module):
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 3),  # non-negative delta in [log1p(count), log1p(area_m2), log1p(kw)]
        )
        self.softplus = nn.Softplus()

    def forward(self, x, cap_vec):
        # x shape: (batch, seq_len, 5); first 3 dims are log1p(count, area, kw)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        raw_delta = self.softplus(self.head(last_hidden))
        last_state = x[:, -1, :3]
        # Logistic saturation damping as grid cell approaches cap_vec
        headroom = torch.clamp(1.0 - last_state / cap_vec, min=0.0, max=1.0)
        return last_state + raw_delta * headroom


def build_spatiotemporal_tensor(summary):
    """Build (510, 5, 5) tensor ordered by (patch 1..34, base 1..15) x (2021..2025)."""
    summary = summary.copy()
    summary["p_num"] = summary["patch"].str.extract(r"(\d+)").astype(int)
    summary["b_num"] = summary["base"].str.extract(r"(\d+)").astype(int)

    # Map (p_num, b_num) -> index 0..509
    loc_keys = sorted(summary[["p_num", "b_num", "location_id"]].drop_duplicates().values.tolist())
    key_to_idx = {(p, b): idx for idx, (p, b, _) in enumerate(loc_keys)}
    n_locs = len(loc_keys)

    tensor = np.zeros((n_locs, 5, 5), dtype=np.float32)
    log_kw_grid = np.zeros((35, 16, 5), dtype=np.float32)

    for _, row in summary.iterrows():
        idx = key_to_idx[(int(row["p_num"]), int(row["b_num"]))]
        t = int(row["year"]) - 2021
        c_log = np.log1p(float(row["solar_array_count"]))
        a_log = np.log1p(float(row["total_area_m2"]))
        k_log = np.log1p(float(row["total_estimated_kw"]))
        tensor[idx, t, 0] = c_log
        tensor[idx, t, 1] = a_log
        tensor[idx, t, 2] = k_log
        tensor[idx, t, 4] = t / 7.0
        log_kw_grid[int(row["p_num"]), int(row["b_num"]), t] = k_log

    # Spatial neighbor average (up to 8 adjacent cells in Hayatabad scan grid)
    for idx, (p, b, _) in enumerate(loc_keys):
        for t in range(5):
            nbrs = []
            for dp in (-1, 0, 1):
                for db in (-1, 0, 1):
                    if dp == 0 and db == 0:
                        continue
                    np_i, nb_i = p + dp, b + db
                    if (np_i, nb_i) in key_to_idx:
                        nbrs.append(log_kw_grid[np_i, nb_i, t])
            tensor[idx, t, 3] = float(np.mean(nbrs)) if nbrs else 0.0

    return tensor, loc_keys, key_to_idx


def compute_neighbor_means(state_3d, loc_keys, key_to_idx):
    """Compute neighbor_mean_log_kw from current (N, 3) log state."""
    nbr_means = np.zeros(len(loc_keys), dtype=np.float32)
    for idx, (p, b, _) in enumerate(loc_keys):
        vals = []
        for dp in (-1, 0, 1):
            for db in (-1, 0, 1):
                if dp == 0 and db == 0:
                    continue
                n_idx = key_to_idx.get((p + dp, b + db))
                if n_idx is not None:
                    vals.append(state_3d[n_idx, 2])
        nbr_means[idx] = float(np.mean(vals)) if vals else 0.0
    return nbr_means


def train_forecaster_on_windows(windows_x, windows_y, cap_vec, epochs=200, lr=3e-3):
    model = SpatioTemporalLSTMForecaster(input_size=5, hidden_size=64, num_layers=2, dropout=0.15).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    cap_t = torch.tensor(cap_vec, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    ds = TensorDataset(
        torch.tensor(windows_x, dtype=torch.float32),
        torch.tensor(windows_y, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=128, shuffle=True)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            pred = model(bx, cap_t)
            loss = loss_fn(pred, by)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model


def pad_and_build_windows(seq_tensor, target_indices):
    """Create variable-length history windows padded to length 4 for LSTM training."""
    xs, ys = [], []
    n_locs = seq_tensor.shape[0]
    for t_target in target_indices:
        hist = seq_tensor[:, :t_target, :]  # (N, t_target, 5)
        # Pad front if t_target < 4 so batching across windows works cleanly
        if hist.shape[1] < 4:
            pad_len = 4 - hist.shape[1]
            pad = np.repeat(hist[:, :1, :], pad_len, axis=1)
            hist = np.concatenate([pad, hist], axis=1)
        elif hist.shape[1] > 4:
            hist = hist[:, -4:, :]
        xs.append(hist)
        ys.append(seq_tensor[:, t_target, :3])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def run_module_b_forecaster(summary, yearly, bilstm_metrics):
    print("\n" + "=" * 70)
    print("MODULE B: Training Spatio-Temporal LSTM Forecaster (2025 Backtest + 2026-2028)")
    print("=" * 70)

    seq_tensor, loc_keys, key_to_idx = build_spatiotemporal_tensor(summary)

    # Realistic rooftop saturation cap per 200m x 342m grid cell (~68,400 m^2 footprint):
    # Max observed + headroom (30% of grid cell area = ~20,500 m^2 = ~4,100 kW peak)
    max_obs_c = max(float(seq_tensor[:, :, 0].max()), np.log1p(200.0))
    max_obs_a = max(float(seq_tensor[:, :, 1].max()), np.log1p(20000.0))
    max_obs_k = max(float(seq_tensor[:, :, 2].max()), np.log1p(4000.0))
    cap_vec = np.array([max_obs_c * 1.12, max_obs_a * 1.12, max_obs_k * 1.12], dtype=np.float32)

    # 1. Walk-Forward Validation: train on targets 2023 (t=2) and 2024 (t=3), test on held-out 2025 (t=4)
    X_val_train, y_val_train = pad_and_build_windows(seq_tensor, [2, 3])
    bt_model = train_forecaster_on_windows(X_val_train, y_val_train, cap_vec, epochs=180, lr=3e-3)

    bt_model.eval()
    X_test_2025, _ = pad_and_build_windows(seq_tensor, [4])
    cap_t = torch.tensor(cap_vec, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        pred_2025_log = bt_model(torch.tensor(X_test_2025, dtype=torch.float32, device=DEVICE), cap_t).cpu().numpy()

    pred_2025_kw = np.expm1(np.clip(pred_2025_log[:, 2], 0, None))
    actual_2025_kw = np.expm1(seq_tensor[:, 4, 2])

    mae_kw = float(np.mean(np.abs(pred_2025_kw - actual_2025_kw)))
    rmse_kw = float(np.sqrt(np.mean((pred_2025_kw - actual_2025_kw) ** 2)))
    ss_res = float(np.sum((actual_2025_kw - pred_2025_kw) ** 2))
    ss_tot = float(np.sum((actual_2025_kw - np.mean(actual_2025_kw)) ** 2))
    r2_kw = float(1.0 - ss_res / max(ss_tot, 1e-8))
    nonzero_mask = actual_2025_kw > 10.0
    mape_pct = float(
        np.mean(np.abs(pred_2025_kw[nonzero_mask] - actual_2025_kw[nonzero_mask]) / actual_2025_kw[nonzero_mask]) * 100.0
    ) if nonzero_mask.any() else 0.0

    pred_2025_mw = float(pred_2025_kw.sum() / 1000.0)
    actual_2025_mw = float(actual_2025_kw.sum() / 1000.0)

    print(
        f"2025 Walk-Forward Backtest -> MAE: {mae_kw:.2f} kW | RMSE: {rmse_kw:.2f} kW | "
        f"R2: {r2_kw:.4f} | MAPE (>10kW cells): {mape_pct:.2f}%"
    )
    print(f"2025 City-Wide Capacity -> LSTM Predicted: {pred_2025_mw:.3f} MW vs Actual Detected: {actual_2025_mw:.3f} MW")

    # 2. Full-History Training (targets 2023, 2024, 2025) for 2026-2028 Forecast
    X_full, y_full = pad_and_build_windows(seq_tensor, [2, 3, 4])
    full_model = train_forecaster_on_windows(X_full, y_full, cap_vec, epochs=220, lr=3e-3)
    torch.save(full_model.state_dict(), FORECASTER_CKPT)

    full_model.eval()
    rolling_seq = seq_tensor.copy()  # (510, 5, 5)
    forecast_rows = []

    # Include historical 2021-2025 rows
    for _, row in yearly.iterrows():
        yr = int(row["year"])
        forecast_rows.append({
            "year": yr,
            "source": "Detected (YOLO + Bi-LSTM)",
            "total_solar_arrays": int(row["total_solar_arrays"]),
            "total_area_m2": round(float(row["total_area_m2"]), 2),
            "total_capacity_kw": round(float(row["total_capacity_kw"]), 2),
            "total_capacity_mw": round(float(row["total_capacity_mw"]), 3),
            "adoption_rate_pct": round(float(row["adoption_rate_pct"]), 2),
        })

    # Roll forward 2026, 2027, 2028
    for step_idx, fut_yr in enumerate([2026, 2027, 2028]):
        x_in = rolling_seq[:, -4:, :]
        with torch.no_grad():
            next_log_3d = full_model(torch.tensor(x_in, dtype=torch.float32, device=DEVICE), cap_t).cpu().numpy()

        # Ensure monotonic non-decreasing per-location prediction
        next_log_3d = np.maximum(next_log_3d, rolling_seq[:, -1, :3])
        nbr_next = compute_neighbor_means(next_log_3d, loc_keys, key_to_idx)
        t_feat = np.full((len(loc_keys), 1), (fut_yr - 2021) / 7.0, dtype=np.float32)

        next_step = np.concatenate(
            [next_log_3d, nbr_next[:, None], t_feat], axis=1
        )[:, None, :]
        rolling_seq = np.concatenate([rolling_seq, next_step], axis=1)

        fut_counts = np.expm1(next_log_3d[:, 0])
        fut_areas = np.expm1(next_log_3d[:, 1])
        fut_kws = np.expm1(next_log_3d[:, 2])
        adoption_pct = float((fut_counts >= 0.5).mean() * 100.0)

        forecast_rows.append({
            "year": fut_yr,
            "source": "LSTM Forecast",
            "total_solar_arrays": int(round(fut_counts.sum())),
            "total_area_m2": round(float(fut_areas.sum()), 2),
            "total_capacity_kw": round(float(fut_kws.sum()), 2),
            "total_capacity_mw": round(float(fut_kws.sum() / 1000.0), 3),
            "adoption_rate_pct": round(adoption_pct, 2),
        })

    df_forecast = pd.DataFrame(forecast_rows)
    df_forecast.to_csv(FORECAST_CSV, index=False)
    print("\n=== HAYATABAD SOLAR TRAJECTORY & LSTM FORECAST (2021-2028) ===")
    print(df_forecast.to_string(index=False))

    # Save metrics JSON
    all_metrics = {
        "bilstm_refiner": bilstm_metrics,
        "lstm_forecaster_2025_backtest": {
            "mae_kw": round(mae_kw, 2),
            "rmse_kw": round(rmse_kw, 2),
            "r2": round(r2_kw, 4),
            "mape_pct_over_10kw": round(mape_pct, 2),
            "predicted_2025_mw": round(pred_2025_mw, 3),
            "actual_2025_mw": round(actual_2025_mw, 3),
        },
        "forecast_2026_2028": df_forecast[df_forecast["year"] >= 2026].to_dict("records"),
    }
    METRICS_JSON.write_text(json.dumps(all_metrics, indent=2))

    # Plot 1: Historical 2021-2025 4-panel chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Hayatabad Peshawar — Rooftop Solar Growth (2021–2025, v2 + Bi-LSTM)", fontsize=15, fontweight="bold")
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
    plt.savefig(HISTORICAL_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: LSTM Forecast & Spatial Heatmap 4-panel chart
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 11))
    fig2.suptitle("Hayatabad Peshawar — Spatio-Temporal LSTM Forecast & Validation (2021–2028)", fontsize=15, fontweight="bold")

    hist_df = df_forecast[df_forecast["year"] <= 2025]
    fut_df = df_forecast[df_forecast["year"] >= 2025]

    # Panel 1: Capacity Trajectory (2021-2028)
    ax = axes2[0, 0]
    ax.plot(hist_df["year"], hist_df["total_capacity_mw"], "o-", color="#1E88E5", linewidth=2.5, label="Observed (YOLO11-v2 + Bi-LSTM)")
    ax.plot(fut_df["year"], fut_df["total_capacity_mw"], "s--", color="#FB8C00", linewidth=2.5, label="LSTM Forecast (2026–2028)")
    ax.scatter([2025], [pred_2025_mw], color="#D81B60", s=90, zorder=5, label=f"LSTM 2025 Backtest ({pred_2025_mw:.1f} MW)")
    ax.set_title("Installed Solar Capacity (MW): 2021–2028", fontweight="bold")
    ax.set_ylabel("Capacity (MW)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Panel 2: 2025 Backtest Scatter (Actual vs Predicted per Grid Cell)
    ax = axes2[0, 1]
    ax.scatter(actual_2025_kw, pred_2025_kw, alpha=0.45, s=18, color="#43A047")
    max_v = max(float(actual_2025_kw.max()), float(pred_2025_kw.max()), 100.0)
    ax.plot([0, max_v], [0, max_v], "r--", linewidth=1.5, label="Ideal y = x")
    ax.set_title(f"2025 Backtest Per Grid Cell (R² = {r2_kw:.3f}, MAE = {mae_kw:.1f} kW)", fontweight="bold")
    ax.set_xlabel("Actual 2025 Capacity (kW)")
    ax.set_ylabel("LSTM Predicted 2025 Capacity (kW)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Panel 3: Grid Adoption Rate (%) 2021-2028
    ax = axes2[1, 0]
    ax.plot(hist_df["year"], hist_df["adoption_rate_pct"], "o-", color="#8E24AA", linewidth=2.5, label="Observed")
    ax.plot(fut_df["year"], fut_df["adoption_rate_pct"], "s--", color="#E91E63", linewidth=2.5, label="LSTM Forecast")
    ax.set_title("Grid Adoption Rate (% of 510 Locations)", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Panel 4: Spatial Capacity Heatmap (2025 Detected kW by Patch x Base)
    ax = axes2[1, 1]
    hm = np.zeros((34, 15), dtype=np.float32)
    for idx, (p, b, _) in enumerate(loc_keys):
        if 1 <= p <= 34 and 1 <= b <= 15:
            hm[p - 1, b - 1] = actual_2025_kw[idx]
    im = ax.imshow(hm, aspect="auto", cmap="YlOrRd")
    ax.set_title("2025 Spatial Solar Capacity Heatmap (kW: Patch 1–34 × Base 1–15)", fontweight="bold")
    ax.set_xlabel("Base (1–15)")
    ax.set_ylabel("Patch (1–34)")
    fig2.colorbar(im, ax=ax, label="Estimated kW")

    plt.tight_layout()
    plt.savefig(FORECAST_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"\nSaved LSTM outputs:\n  1. {CLEAN_CSV}\n  2. {LOCATION_SUMMARY_CSV}\n  3. {YEARLY_SUMMARY_CSV}\n  4. {FORECAST_CSV}\n  5. {METRICS_JSON}\n  6. {FORECAST_PNG}")


if __name__ == "__main__":
    summary_df, yearly_df, mod_a_metrics = run_module_a_bilstm()
    run_module_b_forecaster(summary_df, yearly_df, mod_a_metrics)

