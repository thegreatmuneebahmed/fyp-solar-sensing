"""Read-only access to the Hayatabad study results (made by scripts/export_study.py)."""

from __future__ import annotations

import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
STUDY_DIR = Path(__file__).resolve().parent / "study_data"
# The 2.5 GB of captures stay outside the repository; without them the page shows boxes only.
IMAGE_DIR = Path(os.getenv("SOLAR_STUDY_IMAGES", ROOT_DIR / "pipeline/Image Dataset/Dataset"))

# step7 output: the captures with the final boxes drawn on them.
ANNOTATED_DIR = Path(os.getenv("SOLAR_STUDY_ANNOTATED", ROOT_DIR / "pipeline/Annotated Image Dataset"))
THUMB_WIDTH = 560

_LOCATION_RE = re.compile(r"^patch\d{1,2}_Base\d{1,2}$")
_YEARS = {"2021", "2022", "2023", "2024", "2025"}


@lru_cache(maxsize=None)
def _load(name: str) -> Optional[dict]:
    path = STUDY_DIR / name
    return json.loads(path.read_text()) if path.is_file() else None


def summary() -> Optional[dict]:
    return _load("summary.json")


def _capture(folder: Path, year: str, location: str) -> Optional[Path]:
    if year not in _YEARS or not _LOCATION_RE.match(location):
        return None
    path = folder / year / f"{location}_{year}.jpg"
    return path if path.is_file() else None


def image_path(year: str, location: str) -> Optional[Path]:
    return _capture(IMAGE_DIR, year, location)


def annotated_path(year: str, location: str) -> Optional[Path]:
    return _capture(ANNOTATED_DIR, year, location)


def annotated_years() -> list[int]:
    return [int(y) for y in sorted(_YEARS) if (ANNOTATED_DIR / y).is_dir()]


@lru_cache(maxsize=512)
def _shrink(path: str) -> bytes:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=80)
        return out.getvalue()


def thumbnail(year: str, location: str) -> Optional[bytes]:
    path = annotated_path(year, location)
    return _shrink(str(path)) if path else None


def location(location_id: str) -> Optional[dict]:
    data = _load("detections.json")
    if not data or not _LOCATION_RE.match(location_id) or location_id not in data["boxes"]:
        return None
    return {
        "id": location_id,
        "imageSize": data["imageSize"],
        "boxes": data["boxes"][location_id],
        "rawCounts": data["rawCounts"].get(location_id, {}),
        "images": [int(y) for y in sorted(_YEARS) if image_path(y, location_id)],
    }
