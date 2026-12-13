"""Model loading and inference for the CNN / U-Net, Mask R-CNN and YOLO11 checkpoints.

The CNN and Mask R-CNN were trained on 432 px tiles. Larger images are processed tile by
tile, because shrinking a whole scene to tile size makes panels too small to detect.
YOLO11 is the Hayatabad study detector (pipeline/step4, step5); it is run at the study's scale.
It is optional: without its weights or the ultralytics package the other two still run.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from backend.cnn_model import build_model, build_transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
CNN_WEIGHTS = ROOT_DIR / "backend/models/best_cnn_unet.pth"
RCNN_WEIGHTS = ROOT_DIR / "backend/models/mask_rcnn_final.pth"
YOLO_WEIGHTS = ROOT_DIR / "backend/models/yolo11_hayatabad.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = ("cnn", "rcnn", "yolo")
DEFAULT_MODELS = ("cnn", "rcnn")
TILE = 432  # training tile size
OVERLAP = 96  # panels up to this size are seen whole by at least one tile
SINGLE_PASS_MAX = 540  # images up to this size are run in one pass
DEFAULT_GSD = 0.3  # ground sample distance, metres per pixel
KW_PER_M2 = 0.2
MIN_CONFIDENCE = 0.50
YOLO_MIN_CONFIDENCE = 0.35  # the level the study treats as a confirmed detection
# The detector learned from whole study captures (2218 px at 0.1544 m/px) run at 1280 px, so
# every input is presented at that ground scale. Zoomed-in slices find far fewer panels.
YOLO_FOOTPRINT_M = 2218 * 0.1544
YOLO_IMAGE_SIZE = 1280

_cnn_model = None
_cnn_transform = None
_rcnn_predictor = None
_yolo_model = None


def init_models() -> None:
    global _cnn_model, _cnn_transform, _rcnn_predictor

    for weights in (CNN_WEIGHTS, RCNN_WEIGHTS):
        # A clone without Git LFS leaves a tiny text pointer where the checkpoint should be.
        if not weights.exists() or weights.stat().st_size < 1_000_000:
            raise SystemExit(f"Checkpoint {weights} is missing. Run: git lfs pull")

    logging.info("Loading CNN / U-Net from %s on %s...", CNN_WEIGHTS, DEVICE)
    model = build_model(None).to(DEVICE)
    model.load_state_dict(torch.load(CNN_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()
    _cnn_model, _cnn_transform = model, build_transforms(train=False)

    logging.info("Loading Mask R-CNN from %s on %s...", RCNN_WEIGHTS, DEVICE)
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.WEIGHTS = str(RCNN_WEIGHTS)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.DEVICE = str(DEVICE)
    cfg.INPUT.MIN_SIZE_TEST = TILE
    cfg.INPUT.MAX_SIZE_TEST = 512
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.45  # filter low-confidence false positives
    _rcnn_predictor = DefaultPredictor(cfg)
    init_yolo()
    logging.info("Models loaded.")


def init_yolo() -> None:
    global _yolo_model

    if not YOLO_WEIGHTS.exists() or YOLO_WEIGHTS.stat().st_size < 1_000_000:
        logging.warning("YOLO11 disabled: %s is missing (run: git lfs pull).", YOLO_WEIGHTS)
        return
    try:
        from ultralytics import YOLO
    except ImportError:
        logging.warning("YOLO11 disabled: install it with: pip install ultralytics")
        return
    logging.info("Loading YOLO11 from %s on %s...", YOLO_WEIGHTS, DEVICE)
    _yolo_model = YOLO(str(YOLO_WEIGHTS))


def available_models() -> list[str]:
    loaded = {"cnn": _cnn_model, "rcnn": _rcnn_predictor, "yolo": _yolo_model}
    return [name for name in MODELS if loaded[name] is not None]


def models_loaded() -> bool:
    return _cnn_model is not None and _rcnn_predictor is not None


def _spans(length: int, size: int = TILE, overlap: int = OVERLAP) -> list[tuple[int, int, int]]:
    """Tile positions along one axis as (start, core_start, core_end).

    Tiles overlap; the cores do not, and together they cover [0, length) exactly once.
    """
    if length <= size:
        return [(0, 0, length)]
    starts = list(range(0, length - size, size - overlap)) + [length - size]
    cuts = [0] + [(a + size + b) // 2 for a, b in zip(starts, starts[1:])] + [length]
    return [(s, cuts[i], cuts[i + 1]) for i, s in enumerate(starts)]


def _tiles(rgb: np.ndarray):
    """Yield (tile, x, y, core) where core is (x0, y0, x1, y1) in image coordinates."""
    h, w = rgb.shape[:2]
    if max(h, w) <= SINGLE_PASS_MAX:
        yield rgb, 0, 0, (0, 0, w, h)
        return
    for y, cy0, cy1 in _spans(h):
        for x, cx0, cx1 in _spans(w):
            tile = rgb[y : y + TILE, x : x + TILE]
            pad_h, pad_w = TILE - tile.shape[0], TILE - tile.shape[1]
            if pad_h or pad_w:  # keep the aspect ratio of narrow images
                tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)))
            yield tile, x, y, (cx0, cy0, cx1, cy1)


def cnn_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean panel mask, same height and width as the image."""
    full = np.zeros(rgb.shape[:2], dtype=bool)
    for tile, x, y, (x0, y0, x1, y1) in _tiles(rgb):
        tensor = _cnn_transform(image=tile)["image"].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = (torch.sigmoid(_cnn_model(tensor))[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
        pred = cv2.resize(pred, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
        full[y0:y1, x0:x1] = pred[y0 - y : y1 - y, x0 - x : x1 - x].astype(bool)
    return full


def rcnn_instances(rgb: np.ndarray, min_conf: float = MIN_CONFIDENCE) -> list[dict]:
    """Detected panels: box (x1, y1, x2, y2), score and the mask cropped to the box."""
    h, w = rgb.shape[:2]
    found: list[dict] = []
    for tile, x, y, (x0, y0, x1, y1) in _tiles(rgb):
        output = _rcnn_predictor(cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))["instances"].to("cpu")
        boxes = output.pred_boxes.tensor.numpy()
        scores = output.scores.numpy()
        masks = output.pred_masks.numpy()
        for box, score, mask in zip(boxes, scores, masks):
            if score < min_conf:
                continue
            # A panel in an overlap is seen twice; only the tile whose core holds its centre keeps it.
            cx, cy = (box[0] + box[2]) / 2 + x, (box[1] + box[3]) / 2 + y
            if not (x0 <= cx < x1 and y0 <= cy < y1):
                continue
            bx1, by1 = max(0, int(box[0])), max(0, int(box[1]))
            bx2 = min(tile.shape[1], w - x, int(np.ceil(box[2])))
            by2 = min(tile.shape[0], h - y, int(np.ceil(box[3])))
            if bx2 <= bx1 or by2 <= by1:
                continue
            found.append(
                {
                    "box": (bx1 + x, by1 + y, bx2 + x, by2 + y),
                    "score": float(score),
                    "mask": mask[by1:by2, bx1:bx2].copy(),
                }
            )
    return sorted(found, key=lambda i: -i["score"])


def yolo_instances(
    rgb: np.ndarray, gsd: float = DEFAULT_GSD, min_conf: float = YOLO_MIN_CONFIDENCE
) -> list[dict]:
    """Same result format as rcnn_instances, from the YOLO11 segmentation model.

    Each tile covers the same ground as one study capture; smaller images are padded, not enlarged.
    """
    h, w = rgb.shape[:2]
    size = max(64, round(YOLO_FOOTPRINT_M / gsd))
    overlap = size // 5
    found: list[dict] = []
    for y, y0, y1 in _spans(h, size, overlap):
        for x, x0, x1 in _spans(w, size, overlap):
            tile = rgb[y : y + size, x : x + size]
            th, tw = tile.shape[:2]
            canvas = np.full((size, size, 3), 114, np.uint8)
            canvas[:th, :tw] = tile
            result = _yolo_model.predict(
                cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                imgsz=YOLO_IMAGE_SIZE, conf=min_conf, device=str(DEVICE), verbose=False,
            )[0]
            if result.masks is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for box, score, polygon in zip(boxes, scores, result.masks.xy):
                cx, cy = (box[0] + box[2]) / 2 + x, (box[1] + box[3]) / 2 + y
                if not (x0 <= cx < x1 and y0 <= cy < y1):
                    continue
                bx1, by1 = max(0, int(box[0])), max(0, int(box[1]))
                bx2, by2 = min(tw, int(np.ceil(box[2]))), min(th, int(np.ceil(box[3])))
                if bx2 <= bx1 or by2 <= by1 or len(polygon) < 3:
                    continue
                mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
                cv2.fillPoly(mask, [np.round(polygon - (bx1, by1)).astype(np.int32)], 1)
                found.append(
                    {"box": (bx1 + x, by1 + y, bx2 + x, by2 + y), "score": float(score), "mask": mask.astype(bool)}
                )
    return sorted(found, key=lambda i: -i["score"])


def _data_url(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _blend(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    rgb[mask] = ((1 - alpha) * rgb[mask] + alpha * np.array(color)).astype(np.uint8)


def _draw_tag(rgb: np.ndarray, box: tuple[int, int, int, int], score: float) -> None:
    """1 px yellow box with a tiny percentage badge."""
    x1, y1, x2, y2 = box
    yellow = (255, 255, 0)
    cv2.rectangle(rgb, (x1, y1), (x2, y2), yellow, 1)
    label = f"{int(round(score * 100))}%"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.25, 1)
    bottom = max(th + 3, y1)
    cv2.rectangle(rgb, (x1, bottom - th - 3), (x1 + tw + 4, bottom), (42, 23, 15), -1)
    cv2.putText(rgb, label, (x1 + 2, bottom - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.25, yellow, 1, cv2.LINE_AA)


def render_cnn(rgb: np.ndarray, mask: np.ndarray) -> str:
    out = rgb.copy()
    _blend(out, mask, (34, 197, 94), 0.45)
    return _data_url(out)


def render_rcnn(rgb: np.ndarray, instances: list[dict]) -> str:
    out = rgb.copy()
    for inst in instances:
        x1, y1, x2, y2 = inst["box"]
        _blend(out[y1:y2, x1:x2], inst["mask"], (239, 0, 0), 0.45)
    for inst in instances:
        _draw_tag(out, inst["box"], inst["score"])
    return _data_url(out)


def render_yolo(rgb: np.ndarray, instances: list[dict]) -> str:
    out = rgb.copy()
    for inst in instances:
        x1, y1, x2, y2 = inst["box"]
        _blend(out[y1:y2, x1:x2], inst["mask"], (0, 140, 255), 0.45)
    for inst in instances:
        _draw_tag(out, inst["box"], inst["score"])
    return _data_url(out)


def render_combined(rgb: np.ndarray, mask: np.ndarray, instances: list[dict]) -> str:
    """CNN coverage (green fill) with Mask R-CNN outlines, boxes and scores on top."""
    out = rgb.copy()
    _blend(out, mask, (34, 197, 94), 0.4)
    for inst in instances:
        x1, y1 = inst["box"][:2]
        contours, _ = cv2.findContours(inst["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (239, 60, 60), 1, cv2.LINE_AA, offset=(x1, y1))
        _draw_tag(out, inst["box"], inst["score"])
    return _data_url(out)


def analyse(
    image: Image.Image,
    models: tuple[str, ...] = DEFAULT_MODELS,
    gsd: float = DEFAULT_GSD,
    min_conf: float | None = None,
) -> dict:
    """Run the selected models and return overlay images and metrics."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    mask = cnn_mask(rgb) if "cnn" in models else None
    rcnn = rcnn_instances(rgb, MIN_CONFIDENCE if min_conf is None else min_conf) if "rcnn" in models else None
    yolo = yolo_instances(rgb, gsd, YOLO_MIN_CONFIDENCE if min_conf is None else min_conf) if "yolo" in models else None
    # Counts and the instance table come from Mask R-CNN when it ran, otherwise from YOLO11.
    instances, instance_source = (rcnn, "rcnn") if rcnn is not None else (yolo, "yolo" if yolo is not None else None)

    # Area comes from the CNN's dense mask; without the CNN, from the union of instance masks.
    area_mask = mask
    if area_mask is None:
        area_mask = np.zeros((h, w), dtype=bool)
        for inst in instances:
            x1, y1, x2, y2 = inst["box"]
            area_mask[y1:y2, x1:x2] |= inst["mask"]

    pixel_m2 = gsd * gsd
    panel_pixels = int(area_mask.sum())
    total_area = round(panel_pixels * pixel_m2, 1)
    rows = [
        {
            "id": n,
            "bbox": [i["box"][0], i["box"][1], i["box"][2] - i["box"][0], i["box"][3] - i["box"][1]],
            "confidence": round(i["score"], 3),
            "areaM2": round(int(i["mask"].sum()) * pixel_m2, 1),
        }
        for n, i in enumerate(instances or [], start=1)
    ]
    return {
        "cnnResultUrl": render_cnn(rgb, mask) if mask is not None else None,
        "rcnnResultUrl": render_rcnn(rgb, rcnn) if rcnn is not None else None,
        "yoloResultUrl": render_yolo(rgb, yolo) if yolo is not None else None,
        "combinedResultUrl": (
            render_combined(rgb, mask, rcnn) if mask is not None and rcnn is not None else None
        ),
        "metrics": {
            "panelCount": len(rows) if instances is not None else None,
            "totalAreaM2": total_area,
            "areaSource": "cnn" if mask is not None else instance_source,
            "instanceSource": instance_source,
            "yoloPanelCount": len(yolo) if yolo is not None else None,
            "estimatedCapacityKw": round(total_area * KW_PER_M2, 1),
            "avgConfidence": (
                round(sum(r["confidence"] for r in rows) / len(rows) * 100, 1) if rows
                else (0.0 if instances is not None else None)
            ),
            "coveragePercent": round(panel_pixels / (w * h) * 100, 1),
            "gsdMetersPerPixel": gsd,
            "instances": rows,
        },
        "imageDimensions": {"width": w, "height": h},
    }
