import os
from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO

# ==============================================================================
# 1. ROBOFLOW API KEY, read from the environment (from Roboflow -> Export -> Show Code)
# ==============================================================================
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
WORKSPACE_ID = "jasons-workspace-ezufs"        # Pre-filled from your Roboflow URL
PROJECT_ID = "hayatabad-solar-highres"         # Pre-filled from your Roboflow URL
VERSION_NUM = 2                                # Upgraded v2 dataset (225 base -> 531 images)

if __name__ == "__main__":
    import yaml

    dataset_dir = Path("roboflow_dataset_v2")
    data_yaml = dataset_dir / "data.yaml"

    # 2. Download dataset from Roboflow if not already downloaded
    if not data_yaml.exists():
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace(WORKSPACE_ID).project(PROJECT_ID)
        version = project.version(VERSION_NUM)
        dataset = version.download("yolov8", location=str(dataset_dir))
        data_yaml = Path(dataset.location) / "data.yaml"

    # Fix relative paths inside data.yaml so Ultralytics resolves them cleanly
    cfg = yaml.safe_load(data_yaml.read_text())
    cfg["path"] = str(dataset_dir.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images"
    if (dataset_dir / "test" / "images").exists():
        cfg["test"] = "test/images"
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Dataset ready at: {data_yaml.resolve()}")

    # 3. Load pretrained base weights (uses your local yolo11m-seg.pt if available)
    base_weights = Path("Training results/yolo11m-seg.pt")
    if not base_weights.exists():
        base_weights = Path("yolov8m-seg.pt")
    print(f"Loading base segmentation model: {base_weights}")

    model = YOLO(str(base_weights))

    # 4. Train at 1024px resolution with copy-paste & glare augmentations (fits in 8GB RTX 3070 VRAM without WDDM paging)
    project_dir = Path("hayatabad_training").resolve()
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=100,
        imgsz=1024,
        batch=2,            # Fits within 8GB RTX 3070 VRAM alongside Windows WDDM apps
        nbs=32,             # Automatic gradient accumulation to effective batch=32
        patience=25,
        device=0,
        workers=2,          # Optimal for Windows multiprocessing
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        degrees=180.0,      # Solar panels can face different angles
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.3,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.5,
        retina_masks=True,
        project=str(project_dir),
        name="solar_seg_v2_1280",
        exist_ok=True,
    )

    best_pt = project_dir / "solar_seg_v2_1280" / "weights" / "best.pt"
    print("=" * 65)
    print(f"Training finished! Best weights saved at:\n{best_pt}")
    print("=" * 65)

