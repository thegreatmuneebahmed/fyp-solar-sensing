import ee

# Pass your project ID explicitly
ee.Initialize(project="nth-anchor-414211")

# Test with a simple calculation instead of a specific image
result = ee.Number(42).multiply(2).getInfo()
print(f"GEE connection working! Test result: {result}")

# Also verify Sentinel-2 collection is accessible
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterDate("2026-01-01", "2026-04-01")
    .filterBounds(ee.Geometry.Point([71.43, 34.00]))  # Hayatabad point
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

count = collection.size().getInfo()
print(f"Sentinel-2 images found over Hayatabad: {count}")