# Solar Sensing — Rooftop Solar Panel Detection & Area-Wise Solarization Assessment (FYP I & II)

**Final Year Project (FYP I & II) · BS Computer Science (Batch 2022) · FAST-NUCES Peshawar Campus**

An academic research and engineering project investigating rooftop solar photovoltaic (PV) adoption across Hayatabad, Peshawar, using multi-year high-resolution satellite imagery (2021–2025), deep learning instance/semantic segmentation, and geospatial telemetry mapping.

---

## 1. Overview & Academic Context

Rapid decentralized rooftop solar adoption in urban Pakistan often goes unrecorded in central utility registries, complicating grid load forecasting and feeder-level distribution planning. **Solar Sensing** addresses this visibility gap by combining historical satellite imagery of Hayatabad, Peshawar with computer-vision segmentation models and spatial grid indexing to quantify rooftop solar installations and track multi-year adoption trends.

This repository preserves both the **software implementation** (`FYP-main (1)/FYP-main/`) and the **academic deliverables** (FYP-I proposal and defense artifacts, FYP-II mid-evaluation audit and verification packages, Overleaf LaTeX report sources, UML/system architecture diagrams, and geospatial KML/KMZ layers).

---

## 2. Dataset Strategy, Satellite Imagery & Telemetry

- **Geographic Area of Interest (AOI):** Hayatabad, Peshawar (`FYP_Solar_Hayatabad.kml` / `FYP_Solar_Hayatabad.kmz`), partitioned into spatial scan grid blocks for area-wise solarization assessment.
- **Temporal Coverage:** Multi-year satellite imagery spanning **2021–2025** acquired via Google Earth Pro historical imagery.
- **Dataset Scale:** **1,275 satellite image patches** across five annual snapshots (`2021`, `2022`, `2023`, `2024`, `2025`), organized into structured `train`, `valid`, and `test` splits.
- **Annotation Pipeline:**
  - Preliminary automated detection proposals using Hugging Face vision models.
  - Manual polygon and bounding-box verification, refinement, and export via **Roboflow** in both **COCO Segmentation** (`_annotations.coco.json`) and **YOLO Segmentation** (`data.yaml` + polygon labels) formats.
- **Telemetry & Solarization Assessment:** Extracted panel masks and detection counts are aggregated by spatial patch and year (`yearly_stats.json`) to estimate panel surface area, installation density, and temporal growth across Hayatabad sectors.

---

## 3. System Architecture & Technologies Used

### Deep Learning & Computer Vision Pipeline (`FYP-main (1)/FYP-main/training/`)
- **Models Investigated & Evaluated:**
  - **Mask R-CNN** (Torchvision `maskrcnn_resnet50_fpn`) for instance-level rooftop solar panel detection and mask segmentation.
  - **CNN / U-Net** (`cnn_model.py`) for pixel-wise semantic segmentation of solar arrays.
  - **YOLOv11-seg** (`ultralytics`) for real-time instance segmentation comparison.
- **Core Stack:** Python 3.10+, PyTorch, Torchvision, OpenCV, Albumentations, PyCOCOTools, NumPy, Matplotlib, Jupyter (`test.ipynb`).

### Web Application & Verification Dashboard (`FYP-main (1)/FYP-main/frontend/`)
- **Backend API (`app.py`, `otp_service.py`):** Flask REST API serving model inference endpoints, geospatial/temporal summary metrics, and email/OTP verification (`test_otp_service.py`).
- **Frontend UI (`src/App.tsx`, `src/main.tsx`):** React 18, TypeScript, Vite, and CSS dashboard (`SolarSight UI`) enabling interactive patch uploads, side-by-side Mask R-CNN vs. U-Net mask overlays, and temporal adoption visualization.

---

## 4. Directory Structure

```text
fyp-solar-sensing/
├── FYP-main (1)/FYP-main/              # Core application & ML engineering codebase
│   ├── frontend/                       # React + TypeScript (Vite) UI & Flask inference server
│   │   ├── src/                        # React components (App.tsx, main.tsx, styles.css)
│   │   ├── app.py                      # Flask API serving Mask R-CNN & U-Net inference
│   │   ├── cnn_model.py                # U-Net CNN architecture definition
│   │   ├── otp_service.py              # Authentication / OTP verification service
│   │   └── test_otp_service.py         # Unit tests for OTP verification workflow
│   ├── training/                       # Dataset configuration & model training pipeline
│   │   ├── data/                       # COCO & YOLO annotation JSONs and dataset downloader
│   │   ├── notebooks/                  # Training and experimentation notebooks
│   │   └── scripts/                    # Preprocessing, training, and evaluation scripts
│   ├── install.sh / run.sh             # Environment setup and local startup scripts
│   └── requirements-local.txt          # Python package dependencies
├── Overleaf_LaTeX_Source/              # Complete LaTeX source for the FYP-II Final Report
├── Updated_Deliverables/               # Finalized report, presentation, and evaluation files
├── FYP2_Mid_Evaluation_Final/          # Structured mid-evaluation evidence & rubric audit
│   ├── 01_Audit/                       # Codebase and dataset audit logs
│   ├── 02_Dataset_Analysis/            # Patch distribution and annotation verification
│   ├── 03_Model_Verification/          # Quantitative Mask R-CNN & U-Net evaluation metrics
│   ├── 05_Rubric_Compliance/           # FAST-NUCES FYP rubric mapping
│   └── 07_Final_Report/                # Compiled report artifacts
├── FYP1_Materials/                     # FYP-I proposal, logbook, midterm & defense slides
├── diagrams/ & Diagram included/       # PlantUML sources (.puml), Draw.io, SVG & PNG diagrams
├── scripts/                            # Report/diagram build and verification utilities
├── FYP_Solar_Hayatabad.kml / .kmz      # Geospatial AOI & grid boundaries for Hayatabad
├── Final_FYP2_Report.pdf               # Compiled FYP-II Final Report
├── FYP2_Mid_Evaluation_Solar_Sensing_Final.pptx
└── test.ipynb                          # Interactive model evaluation & visual comparison notebook
```

---

## 5. Installation & Execution Instructions

### Prerequisites
- Python 3.10+ and `pip`
- Node.js 18+ and `npm`
- Trained model weights placed in `FYP-main (1)/FYP-main/frontend/models/`:
  - `mask_rcnn_final.pth`
  - `best_cnn_unet.pth`

### Setup & Run
```bash
cd "FYP-main (1)/FYP-main"

# 1. Install Python dependencies
pip install -r requirements-local.txt

# 2. Install Frontend dependencies
cd frontend
npm install

# 3. Start Flask Backend & Vite Frontend
python app.py
# In a second terminal:
npm run dev
```

### Running Unit Tests
```bash
cd "FYP-main (1)/FYP-main/frontend"
python -m unittest test_otp_service.py
```

---

## 6. Implementation Status, Validation Methodology & Limitations

- **Implemented & Verified:**
  - Multi-year (2021–2025) satellite patch dataset curation (1,275 patches) and COCO/YOLO segmentation annotations.
  - Mask R-CNN and U-Net training, inference, and visual mask comparison across test patches (`scripts/_cache/mask_rcnn_metrics.json`, `test.ipynb`).
  - Interactive Flask + React/TypeScript web interface supporting dual-model inference overlays and multi-year growth summaries (`yearly_stats.json`).
- **Current Limitations:**
  - **Model Checkpoints Excluded from Git:** Trained PyTorch weights (`mask_rcnn_final.pth` at ~335 MB and `best_cnn_unet.pth` at ~93 MB) and raw satellite JPEG tiles are excluded via `.gitignore` to comply with GitHub's 100 MB file limit. Use `training/data/download_datasets.py` to fetch dataset splits.
  - **Temporal Forecasting Workstream:** Historical multi-year growth from 2021–2025 is quantified from empirical patch detections; predictive time-series forecasting (e.g., LSTM projection beyond 2025) remains an exploratory workstream and is not claimed as a production forecasting model.
  - **Spatial Generalization:** Models are trained and validated specifically on Hayatabad urban rooftop typologies and require domain adaptation before deployment to regions with different roof materials or nadir angles.
