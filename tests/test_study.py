"""Hayatabad study data: the exported files and the API that serves them."""
import urllib.request
import unittest

from tests import _env  # noqa: F401
from backend import study
from tests.test_api import ApiTestCase


@unittest.skipUnless(study.summary(), "run scripts/export_study.py first")
class StudyDataTests(unittest.TestCase):
    def test_yearly_totals_match_the_location_grid(self):
        data = study.summary()
        self.assertEqual(len(data["locations"]), 510)
        for index, row in enumerate(data["city"]):
            self.assertEqual(row["year"], data["years"][index])
            total = sum(loc["kw"][index] for loc in data["locations"]) / 1000
            self.assertAlmostEqual(total, row["capacityMw"], delta=0.01 * row["capacityMw"] + 0.05)

    def test_boxes_match_the_yearly_counts(self):
        data = study.summary()
        for loc in data["locations"][::37]:
            boxes = study.location(loc["id"])["boxes"]
            for index, year in enumerate(data["years"][:5]):
                self.assertEqual(len(boxes.get(str(year), [])), loc["arrays"][index])

    def test_only_real_locations_and_years_are_readable(self):
        for bad in ("../summary", "patch1_Base1/..", "patch99_Base99", ""):
            self.assertIsNone(study.location(bad))
        for year, loc in (("2020", "patch1_Base1"), ("..", "patch1_Base1"), ("2025", "../../.env")):
            self.assertIsNone(study.image_path(year, loc))


@unittest.skipUnless(study.summary(), "run scripts/export_study.py first")
class StudyApiTests(ApiTestCase):
    def test_requires_sign_in(self):
        for path in ("/api/study", "/api/study/location/patch1_Base1", "/api/study/image/2025/patch1_Base1"):
            self.assertEqual(self.call("GET", path)[0], 401)

    def test_summary_and_location(self):
        token = self.signup()
        status, body = self.call("GET", "/api/study", token=token)
        self.assertEqual(status, 200)
        self.assertEqual(body["study"]["city"][-1]["year"], 2028)
        loc = body["study"]["locations"][0]["id"]
        status, body = self.call("GET", f"/api/study/location/{loc}", token=token)
        self.assertEqual((status, body["location"]["id"]), (200, loc))
        for path in ("/api/study/location/nowhere", "/api/study/image/2025/nowhere", "/api/study/other"):
            self.assertEqual(self.call("GET", path, token=token)[0], 404)

    def test_capture_is_sent_when_present(self):
        loc = study.summary()["locations"][0]["id"]
        if not study.image_path("2025", loc):
            self.skipTest("captures not on this machine")
        request = urllib.request.Request(f"{self.base}/api/study/image/2025/{loc}")
        request.add_header("Authorization", f"Bearer {self.signup()}")
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.headers["Content-Type"], "image/jpeg")
            self.assertEqual(response.read()[:2], b"\xff\xd8")


if __name__ == "__main__":
    unittest.main()
