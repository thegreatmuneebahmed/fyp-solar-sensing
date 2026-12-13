# Solar Sensing

Detects, measures and tracks rooftop solar panels in high-resolution satellite
imagery of Hayatabad, Peshawar, from 2021 to 2025, and forecasts growth to 2028.

BS final year project, Department of Computer Science, FAST-NUCES Peshawar.

![Hayatabad study screen](docs/screenshots/study.png)

## Results

| Year | Panel arrays | Estimated capacity (MW) |
| --- | ---: | ---: |
| 2021 | 43 | 0.62 |
| 2022 | 292 | 3.93 |
| 2023 | 2,671 | 27.53 |
| 2024 | 8,853 | 81.29 |
| 2025 | 13,627 | 133.13 |
| 2028 (forecast) | 28,108 | 317.05 |

| Model | Split | Box AP@50 | Mask AP@50 |
| --- | --- | ---: | ---: |
| YOLO11m-seg (1024 px) | validation | 86.9 | 84.1 |
| Mask R-CNN (432 px) | validation | 72.5 | 72.2 |
| Mask R-CNN (432 px) | test | 66.9 | 66.8 |

The models were not scored on one common set, so the gap between rows is
indicative only. The U-Net baseline reached 0.649 F1 and 0.481 IoU on the test
split.

**Limits.** Capacity is an estimate (0.20 kW per square metre of panel) and has
not been checked against a field survey or utility records. The totals cover a
34 x 15 grid that is larger than Hayatabad itself. A forecast backtest on 2025
came out about 32% too high.

## How it works

1. **Imagery:** 510 grid locations x 5 years, 2,550 Google Earth Pro captures.
2. **Detection:** YOLO11m-seg on 896 px slices (SAHI).
3. **Refinement:** a bidirectional LSTM checks each rooftop across the five years.
4. **Forecast:** a second LSTM projects 2026 to 2028.
5. **Web app:** analyse an image with any of the three models and explore the study.

![Workspace](docs/screenshots/workspace.png)

## Quick start

Requires Python 3.10 or newer.

1. Download `best_cnn_unet.pth` and `mask_rcnn_final.pth` from this repository's
   **Releases** page into `backend/models/`. The server needs both to start.
2. Install and run:

```bash
./scripts/install.sh
cp .env.example .env
./scripts/run.sh
```

Open <http://localhost:8000> once the log says the models are loaded.

## Configuration

Set these in `.env`. Never commit that file.

| Variable | Meaning |
| --- | --- |
| `SMTP_SERVER`, `SMTP_PORT` | Mail server for sign-up codes |
| `SMTP_USERNAME`, `SMTP_PASSWORD`, `FROM_EMAIL` | Sender account and app password |
| `OTP_EXPIRY_MINUTES` | Lifetime of a code |
| `SOLAR_DEMO_MODE` | `1` lets anyone enter without an account; keep `0` outside demos |
| `SOLAR_DB_PATH` | Database location (default `data/solar_sensing.db`) |

## Repository layout

| Folder | Contents |
| --- | --- |
| `backend/` | Python API, inference, database, saved study results, YOLO11 weights |
| `frontend/` | Single-page web app, no build step (photo credits in `images/CREDITS.txt`) |
| [`pipeline/`](pipeline/README.md) | Study scripts, KML grid and result files |
| `training/` | Baseline training scripts and notebooks |
| `scripts/` | Install, run, deploy and export helpers |
| `tests/` | Backend tests |
| [`docs/`](docs/README.md) | Diagrams, evaluation figures, screenshots and poster |

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

109 tests. Tests that need checkpoints or imagery are skipped when those are absent.

## Deployment

`./scripts/deploy.sh user@host` copies the app to a server and restarts it under
pm2 (`deploy/ecosystem.config.js`, port 3000).

## Team

Agha Talha Abbas, Syed Muneeb Ahmed, Hina Rashid.
Supervisor: Dr. Waqas Ali.
