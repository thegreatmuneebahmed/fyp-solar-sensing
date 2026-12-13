"""
=============================================================================
  GEE Satellite Imagery Downloader — Hayatabad, Peshawar
  CNN/LSTM Solar Panel Detection Dataset Builder
=============================================================================
  Author  : Expert GEE/Python Script
  Purpose : Download a grid of Sentinel-2 True Color PNG patches covering
            Hayatabad, Peshawar, Pakistan for the year 2026.
  Requires: earthengine-api, requests
            pip install earthengine-api requests
=============================================================================

  AUTHENTICATION (run once before executing this script):
  -------------------------------------------------------
  Option A — Interactive browser login (recommended for first-time setup):
      $ earthengine authenticate
      This opens a browser, asks you to log in with your Google account
      that has GEE access, and saves credentials to ~/.config/earthengine/

  Option B — Service account (for CI/headless servers):
      $ export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
      Then call ee.Initialize() with the service_account kwarg (see code below).

  After authenticating, just run:
      $ python download_hayatabad_imagery.py
=============================================================================
"""

import os
import time
import math
import requests
import ee

# =============================================================================
#  ██████╗ ██████╗ ███╗   ██╗███████╗██╗ ██████╗
# ██╔════╝██╔═══██╗████╗  ██║██╔════╝██║██╔════╝
# ██║     ██║   ██║██╔██╗ ██║█████╗  ██║██║  ███╗
# ██║     ██║   ██║██║╚██╗██║██╔══╝  ██║██║   ██║
# ╚██████╗╚██████╔╝██║ ╚████║██║     ██║╚██████╔╝
#  ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝     ╚═╝ ╚═════╝
#  Adjust these variables to change behaviour
# =============================================================================

# --- Grid dimensions ---
GRID_COLS = 8           # Number of columns (x-axis patches)
GRID_ROWS = 8           # Number of rows    (y-axis patches)
# Change to 10, 10 for a finer 10×10 grid, etc.

# --- Output directory ---
OUTPUT_DIR = "hayatabad_patches"

# --- Sentinel-2 image settings ---
DATE_START  = "2026-01-01"
DATE_END    = "2026-06-30"
MAX_CLOUD_COVER = 10        # Maximum scene cloud cover percentage (0–100)
COLLECTION  = "COPERNICUS/S2_SR_HARMONIZED"

# --- RGB bands and visualisation stretch (surface reflectance ×10000) ---
RGB_BANDS   = ["B4", "B3", "B2"]   # Red, Green, Blue
VIZ_MIN     = 0
VIZ_MAX     = 3000

# --- Thumbnail dimensions (pixels) ---
THUMB_WIDTH  = 512
THUMB_HEIGHT = 512

# --- Retry / throttle settings ---
MAX_RETRIES  = 4
RETRY_DELAY  = 5   # seconds between retries
REQUEST_PAUSE = 1  # polite pause between successful downloads (seconds)

# =============================================================================
#  BOUNDING BOX — Hayatabad, Peshawar, Pakistan
#  Coordinates chosen to fully encompass all phases of Hayatabad plus a
#  comfortable buffer so no relevant rooftop falls outside the grid.
# =============================================================================
#  SW corner → (lon_min, lat_min)   NE corner → (lon_max, lat_max)
LON_MIN =  71.400   # West  boundary
LAT_MIN =  33.975   # South boundary
LON_MAX =  71.470   # East  boundary
LAT_MAX =  34.030   # North boundary

# =============================================================================
#  HELPER FUNCTIONS
# =============================================================================

def initialize_gee() -> None:
    """Initialise the Earth Engine API using saved credentials."""
    try:
        ee.Initialize(project="nth-anchor-414211")
        print("[GEE] Initialised successfully.")
    except ee.EEException as exc:
        print(f"[GEE] Initialisation failed: {exc}")
        print("      Run `earthengine authenticate` and try again.")
        raise


def build_sentinel2_composite(bbox: ee.Geometry) -> ee.Image:
    """
    Build a cloud-filtered Sentinel-2 SR median composite for the bbox.

    Returns
    -------
    ee.Image  — single median composite clipped to bbox
    """
    collection = (
        ee.ImageCollection(COLLECTION)
        .filterBounds(bbox)
        .filterDate(DATE_START, DATE_END)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_COVER))
        .select(RGB_BANDS)
        .median()
        .clip(bbox)
    )
    return collection


def compute_patch_bbox(col: int, row: int,
                       lon_min: float, lat_min: float,
                       patch_lon_size: float, patch_lat_size: float
                       ) -> ee.Geometry.Rectangle:
    """
    Compute the ee.Geometry bounding box for a single grid patch.

    Parameters
    ----------
    col / row        : zero-based column and row indices
    lon_min / lat_min: south-west corner of the master bounding box
    patch_lon_size   : width  of one patch in decimal degrees
    patch_lat_size   : height of one patch in decimal degrees
    """
    west  = lon_min +  col      * patch_lon_size
    east  = lon_min + (col + 1) * patch_lon_size
    south = lat_min +  row      * patch_lat_size
    north = lat_min + (row + 1) * patch_lat_size
    return ee.Geometry.Rectangle([west, south, east, north])


def get_thumb_url(image: ee.Image, region: ee.Geometry) -> str:
    """
    Request a True-Colour thumbnail URL from GEE for the given image / region.
    """
    url = image.getThumbURL({
        "bands"      : RGB_BANDS,
        "min"        : VIZ_MIN,
        "max"        : VIZ_MAX,
        "dimensions" : f"{THUMB_WIDTH}x{THUMB_HEIGHT}",
        "region"     : region,
        "format"     : "png",
    })
    return url


def download_url_to_file(url: str, filepath: str) -> bool:
    """
    Download a URL and save it to filepath with retry logic.

    Returns True on success, False after all retries exhausted.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            with open(filepath, "wb") as fh:
                fh.write(resp.content)
            return True
        except requests.RequestException as exc:
            print(f"      [Attempt {attempt}/{MAX_RETRIES}] Download error: {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)   # exponential-ish back-off
    return False


# =============================================================================
#  MAIN
# =============================================================================

def main() -> None:
    # ── 0. Setup ──────────────────────────────────────────────────────────────
    initialize_gee()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_patches = GRID_COLS * GRID_ROWS
    print(f"\n[Config] Grid      : {GRID_COLS} cols × {GRID_ROWS} rows = {total_patches} patches")
    print(f"[Config] Date range: {DATE_START} → {DATE_END}")
    print(f"[Config] Cloud max : {MAX_CLOUD_COVER}%")
    print(f"[Config] Output dir: {os.path.abspath(OUTPUT_DIR)}\n")

    # ── 1. Master bounding box ────────────────────────────────────────────────
    master_bbox = ee.Geometry.Rectangle([LON_MIN, LAT_MIN, LON_MAX, LAT_MAX])

    # ── 2. Patch step sizes in decimal degrees ────────────────────────────────
    patch_lon_size = (LON_MAX - LON_MIN) / GRID_COLS   # width  per patch
    patch_lat_size = (LAT_MAX - LAT_MIN) / GRID_ROWS   # height per patch

    print(f"[Config] Patch size: {patch_lon_size:.6f}° lon × {patch_lat_size:.6f}° lat")

    # ── 3. Build Sentinel-2 composite ─────────────────────────────────────────
    print("\n[GEE] Building Sentinel-2 SR median composite …")
    composite = build_sentinel2_composite(master_bbox)
    print("[GEE] Composite ready.\n")

    # ── 4. Iterate grid and download ──────────────────────────────────────────
    success_count = 0
    fail_count    = 0

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            patch_num = row * GRID_COLS + col + 1
            filename  = f"base{col}_patch{row}.png"
            filepath  = os.path.join(OUTPUT_DIR, filename)

            # Skip already-downloaded patches (resumable run)
            if os.path.exists(filepath):
                print(f"  [{patch_num:>3}/{total_patches}] SKIP  (exists) → {filename}")
                success_count += 1
                continue

            # Compute patch geometry
            patch_bbox = compute_patch_bbox(
                col, row,
                LON_MIN, LAT_MIN,
                patch_lon_size, patch_lat_size
            )

            # Clip composite to this patch
            patch_image = composite.clip(patch_bbox)

            # Request thumbnail URL
            try:
                thumb_url = get_thumb_url(patch_image, patch_bbox)
            except ee.EEException as exc:
                print(f"  [{patch_num:>3}/{total_patches}] ERROR (GEE URL) col={col} row={row}: {exc}")
                fail_count += 1
                continue

            # Download PNG
            print(f"  [{patch_num:>3}/{total_patches}] DL    col={col} row={row} → {filename} … ", end="", flush=True)
            ok = download_url_to_file(thumb_url, filepath)

            if ok:
                size_kb = os.path.getsize(filepath) / 1024
                print(f"OK ({size_kb:.1f} KB)")
                success_count += 1
                time.sleep(REQUEST_PAUSE)
            else:
                print("FAILED after all retries")
                fail_count += 1

    # ── 5. Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Download complete.")
    print(f"  ✓ Saved  : {success_count}/{total_patches} patches")
    print(f"  ✗ Failed : {fail_count}/{total_patches} patches")
    print(f"  Folder   : {os.path.abspath(OUTPUT_DIR)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()