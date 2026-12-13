import os, time, requests

# =============================================================================
#  CONFIGURATION
# =============================================================================
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_KEY")  # set env variable
GEE_PROJECT_ID      = "my-project-493418"

OUTPUT_DIR  = "hayatabad_hires_patches"
GRID_COLS   = 10
GRID_ROWS   = 10
ZOOM        = 18        # 18 = ~0.6m/px  |  19 = ~0.3m/px (crystal clear)
TILE_SIZE   = 512

LAT_MIN, LAT_MAX = 33.975, 34.030
LON_MIN, LON_MAX = 71.400, 71.470

# =============================================================================
#  DOWNLOAD
# =============================================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

patch_lat = (LAT_MAX - LAT_MIN) / GRID_ROWS
patch_lon = (LON_MAX - LON_MIN) / GRID_COLS

total   = GRID_COLS * GRID_ROWS
count   = 0
failed  = []

for row in range(GRID_ROWS):
    for col in range(GRID_COLS):
        filename = f"base{col}_patch{row}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)

        if os.path.exists(filepath):
            print(f"  SKIP (exists) → {filename}")
            count += 1
            continue

        center_lat = LAT_MIN + (row + 0.5) * patch_lat
        center_lon = LON_MIN + (col + 0.5) * patch_lon

        url = (
            f"https://maps.googleapis.com/maps/api/staticmap"
            f"?center={center_lat},{center_lon}"
            f"&zoom={ZOOM}"
            f"&size={TILE_SIZE}x{TILE_SIZE}"
            f"&maptype=satellite"
            f"&key={GOOGLE_MAPS_API_KEY}"
        )

        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()

            # Detect if Google returned an error image (plain gray tile)
            if len(resp.content) < 5000:
                print(f"  WARN  → {filename} (suspiciously small, may be error tile)")

            with open(filepath, "wb") as f:
                f.write(resp.content)

            count += 1
            print(f"  [{count:>3}/{total}] OK → {filename}")
            time.sleep(0.2)   # polite rate limiting

        except requests.RequestException as e:
            print(f"  FAIL  → {filename}: {e}")
            failed.append(filename)

# =============================================================================
#  SUMMARY
# =============================================================================
print(f"\n{'='*50}")
print(f"  Done:   {count}/{total} patches saved")
print(f"  Folder: {os.path.abspath(OUTPUT_DIR)}")
if failed:
    print(f"  Failed: {failed}")
print(f"{'='*50}")