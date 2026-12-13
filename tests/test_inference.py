"""Inference tests. The model tests use the real checkpoints and are skipped without them."""
import base64
import csv
import io
import json
import unittest

import numpy as np
from PIL import Image

from tests import _env  # noqa: F401
from backend import inference
from backend.server import BadRequest, parse_predict_request

ROOT = inference.ROOT_DIR
SAMPLE = ROOT / "frontend/samples/rooftop_solar_2025.jpg"
EMPTY_SCENE = ROOT / "frontend/samples/satellite_field_3.jpg"


def encode(image: Image.Image, fmt="PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def body(**fields) -> bytes:
    fields.setdefault("image", encode(Image.new("RGB", (64, 48))))
    return json.dumps(fields).encode()


class TilingTests(unittest.TestCase):
    def test_tile_cores_cover_each_pixel_exactly_once(self):
        for length in (1, 300, 432, 433, 700, 864, 1000, 4321):
            covered = np.zeros(length, dtype=int)
            for start, lo, hi in inference._spans(length):
                self.assertLessEqual(start, lo)
                self.assertLessEqual(hi, start + inference.TILE)  # core lies inside its tile
                covered[lo:hi] += 1
            self.assertTrue((covered == 1).all(), length)

    def test_neighbouring_tiles_overlap(self):
        spans = inference._spans(2000)
        for (a, _, _), (b, _, _) in zip(spans, spans[1:]):
            self.assertGreaterEqual(a + inference.TILE - b, inference.OVERLAP)

    def test_small_images_are_one_pass(self):
        tiles = list(inference._tiles(np.zeros((500, 300, 3), np.uint8)))
        self.assertEqual(len(tiles), 1)
        self.assertEqual(tiles[0][0].shape, (500, 300, 3))

    def test_narrow_tiles_are_padded_not_stretched(self):
        for tile, *_ in inference._tiles(np.zeros((100, 3000, 3), np.uint8)):
            self.assertEqual(tile.shape, (inference.TILE, inference.TILE, 3))


class RequestValidationTests(unittest.TestCase):
    def assertRejected(self, raw: bytes, status=400):
        with self.assertRaises(BadRequest) as ctx:
            parse_predict_request(raw)
        self.assertEqual(ctx.exception.status, status)

    def test_defaults(self):
        image, name, models, gsd, conf = parse_predict_request(body(filename="a.png"))
        self.assertEqual((image.size, name, models, gsd, conf), ((64, 48), "a.png", ("cnn", "rcnn"), 0.3, None))

    def test_models_are_validated_and_ordered(self):
        self.assertEqual(parse_predict_request(body(models=["rcnn"]))[2], ("rcnn",))
        self.assertEqual(parse_predict_request(body(models=["rcnn", "cnn"]))[2], ("cnn", "rcnn"))
        self.assertEqual(parse_predict_request(body(models=["yolo", "cnn"]))[2], ("cnn", "yolo"))
        for bad in ([], ["sam"], "cnn", None):
            self.assertRejected(body(models=bad))

    def test_rejects_bad_input(self):
        for raw in (b"", b"not json", b"[1]", b'{"x": 1}', json.dumps({"image": "%%%"}).encode(),
                    json.dumps({"image": base64.b64encode(b"not an image").decode()}).encode()):
            self.assertRejected(raw)

    def test_rejects_bad_numbers(self):
        for fields in ({"gsd": 0}, {"gsd": "abc"}, {"gsd": 50}, {"min_confidence": 2}, {"min_confidence": "x"}):
            self.assertRejected(body(**fields))

    def test_rejects_huge_images(self):
        self.assertRejected(body(image=encode(Image.new("1", (8000, 8000)))), 413)

    def test_converts_transparency_and_greyscale_to_rgb(self):
        for mode in ("RGBA", "L", "P"):
            self.assertEqual(parse_predict_request(body(image=encode(Image.new(mode, (10, 10)))))[0].mode, "RGB")

    def test_applies_exif_rotation(self):
        image = Image.new("RGB", (40, 20))
        exif = image.getexif()
        exif[0x0112] = 6  # rotated 90 degrees
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", exif=exif)
        raw = json.dumps({"image": base64.b64encode(buffer.getvalue()).decode()}).encode()
        self.assertEqual(parse_predict_request(raw)[0].size, (20, 40))


def _models_available() -> bool:
    try:
        import detectron2  # noqa: F401
        inference.init_models()
        return True
    except (ImportError, SystemExit, RuntimeError, OSError):
        return False


@unittest.skipUnless(_models_available(), "model checkpoints or Detectron2 not available")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Image.open(SAMPLE).convert("RGB")
        cls.both = inference.analyse(cls.image)

    def test_finds_panels_on_a_rooftop_tile(self):
        metrics = self.both["metrics"]
        self.assertGreater(metrics["panelCount"], 10)
        self.assertGreater(metrics["totalAreaM2"], 0)
        self.assertGreater(metrics["avgConfidence"], 50)
        for url in ("cnnResultUrl", "rcnnResultUrl", "combinedResultUrl"):
            self.assertTrue(self.both[url].startswith("data:image/jpeg;base64,"))

    def test_no_panels_on_a_scene_without_solar(self):
        metrics = inference.analyse(Image.open(EMPTY_SCENE))["metrics"]
        self.assertEqual(metrics["panelCount"], 0)
        self.assertLess(metrics["coveragePercent"], 0.5)

    def test_instance_rows_are_consistent(self):
        rows = self.both["metrics"]["instances"]
        self.assertEqual([r["id"] for r in rows], list(range(1, len(rows) + 1)))
        confidences = [r["confidence"] for r in rows]
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        w, h = self.image.size
        for r in rows:
            x, y, bw, bh = r["bbox"]
            self.assertTrue(0 <= x and 0 <= y and x + bw <= w and y + bh <= h and bw > 0 and bh > 0)
            self.assertGreaterEqual(r["confidence"], inference.MIN_CONFIDENCE)
            self.assertLessEqual(r["areaM2"], bw * bh * 0.09 + 1e-6)  # mask area fits in its box

    def test_only_the_selected_model_runs(self):
        cnn = inference.analyse(self.image, ("cnn",))
        self.assertIsNone(cnn["rcnnResultUrl"])
        self.assertIsNone(cnn["combinedResultUrl"])
        self.assertIsNone(cnn["metrics"]["panelCount"])
        self.assertEqual(cnn["metrics"]["totalAreaM2"], self.both["metrics"]["totalAreaM2"])

        rcnn = inference.analyse(self.image, ("rcnn",))
        self.assertIsNone(rcnn["cnnResultUrl"])
        self.assertEqual(rcnn["metrics"]["areaSource"], "rcnn")
        self.assertEqual(rcnn["metrics"]["panelCount"], self.both["metrics"]["panelCount"])

    def test_area_scales_with_ground_resolution(self):
        half = inference.analyse(self.image, ("cnn",), gsd=0.15)["metrics"]["totalAreaM2"]
        self.assertAlmostEqual(half * 4, self.both["metrics"]["totalAreaM2"], delta=0.5)

    def test_large_scenes_are_tiled_so_panels_stay_visible(self):
        """A 2x2 mosaic of the tile must find about 4x the panels, not lose them to downscaling."""
        rgb = np.asarray(self.image)
        mosaic = Image.fromarray(np.vstack([np.hstack([rgb, rgb])] * 2))
        found = inference.analyse(mosaic, ("rcnn",))["metrics"]["panelCount"]
        single = self.both["metrics"]["panelCount"]
        self.assertGreater(found, 3 * single)
        self.assertLess(found, 5 * single)  # overlap does not double count
        result = inference.analyse(mosaic, ("cnn",))
        self.assertEqual(result["imageDimensions"], {"width": 864, "height": 864})

    @unittest.skipUnless(inference.YOLO_WEIGHTS.exists(), "YOLO11 weights not available")
    def test_yolo_runs_alone_and_beside_mask_rcnn(self):
        if "yolo" not in inference.available_models():
            self.skipTest("ultralytics not installed")
        alone = inference.analyse(self.image, ("yolo",))
        metrics = alone["metrics"]
        self.assertGreater(metrics["panelCount"], 0)
        self.assertEqual((metrics["instanceSource"], metrics["areaSource"]), ("yolo", "yolo"))
        self.assertTrue(alone["yoloResultUrl"].startswith("data:image/jpeg;base64,"))
        self.assertIsNone(alone["rcnnResultUrl"])
        w, h = self.image.size
        for r in metrics["instances"]:
            x, y, bw, bh = r["bbox"]
            self.assertTrue(0 <= x and 0 <= y and x + bw <= w and y + bh <= h)
            self.assertGreaterEqual(r["confidence"], inference.YOLO_MIN_CONFIDENCE)

        beside = inference.analyse(self.image, ("rcnn", "yolo"))["metrics"]
        self.assertEqual(beside["instanceSource"], "rcnn")
        self.assertEqual(beside["panelCount"], self.both["metrics"]["panelCount"])
        self.assertEqual(beside["yoloPanelCount"], metrics["panelCount"])

    def test_yolo_matches_the_study_on_a_study_capture(self):
        """Panel area on one capture must be close to what pipeline/step5 saved for it."""
        capture = ROOT / "pipeline/Image Dataset/Dataset/2025/patch3_Base4_2025.jpg"
        saved = ROOT / "pipeline/raw_detections_v2_2021_2025.csv"
        if "yolo" not in inference.available_models() or not (capture.exists() and saved.exists()):
            self.skipTest("YOLO11 or the study captures are not on this machine")
        with open(saved, newline="") as handle:
            expected = sum(
                float(r["area_m2"]) for r in csv.DictReader(handle)
                if r["filename"] == capture.name and float(r["conf"]) >= inference.YOLO_MIN_CONFIDENCE
            )
        metrics = inference.analyse(Image.open(capture), ("yolo",), gsd=0.1544)["metrics"]
        self.assertAlmostEqual(metrics["totalAreaM2"], expected, delta=0.2 * expected)


if __name__ == "__main__":
    unittest.main()
