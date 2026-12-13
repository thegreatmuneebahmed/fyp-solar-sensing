"""Demonstration access: off by default, limited when on."""
import os
import unittest
from unittest import mock

from tests import _env  # noqa: F401
from backend import server, study
from tests.test_api import ApiTestCase


class DemoModeTests(ApiTestCase):
    def enter(self):
        status, body = self.call("POST", "/api/auth/demo", {})
        self.assertEqual(status, 200)
        return body["token"], body["user"]

    def test_off_unless_configured(self):
        with mock.patch.dict(os.environ, {"SOLAR_DEMO_MODE": "0"}):
            self.assertEqual(self.call("POST", "/api/auth/demo", {})[0], 404)
            self.assertFalse(self.call("GET", "/api/health")[1]["demo"])

    def test_signs_in_without_a_code_but_cannot_change_the_account(self):
        with mock.patch.dict(os.environ, {"SOLAR_DEMO_MODE": "1"}):
            token, user = self.enter()
            self.assertTrue(user["demo"])
            self.assertEqual(self.enter()[1]["id"], user["id"])  # one shared account
            self.assertEqual(self.call("GET", "/api/analyses", token=token)[0], 200)
            self.assertEqual(self.call("POST", "/api/me", {"displayName": "x"}, token=token)[0], 403)
            change = {"currentPassword": "x", "newPassword": "long-enough-1"}
            self.assertEqual(self.call("POST", "/api/me/password/request", change, token=token)[0], 403)

    def test_demo_address_has_no_password_or_sign_up(self):
        with mock.patch.dict(os.environ, {"SOLAR_DEMO_MODE": "1"}):
            self.enter()
            body = {"name": "x", "email": server.DEMO_EMAIL, "password": "long-enough-1"}
            self.assertEqual(self.call("POST", "/api/auth/register", body)[0], 400)
            self.assertEqual(self.call("POST", "/api/auth/login", body)[0], 401)

    def test_switching_it_off_ends_demo_sessions(self):
        with mock.patch.dict(os.environ, {"SOLAR_DEMO_MODE": "1"}):
            token, _ = self.enter()
        with mock.patch.dict(os.environ, {"SOLAR_DEMO_MODE": "0"}):
            self.assertEqual(self.call("GET", "/api/analyses", token=token)[0], 401)
            self.assertEqual(self.call("POST", "/api/session", {"token": token})[0], 401)


class GalleryPathTests(unittest.TestCase):
    def test_only_real_captures_are_readable(self):
        for year, loc in (("2020", "patch1_Base1"), ("2025", "../../.env"), ("..", "patch1_Base1")):
            self.assertIsNone(study.annotated_path(year, loc))
            self.assertIsNone(study.thumbnail(year, loc))


if __name__ == "__main__":
    unittest.main()
