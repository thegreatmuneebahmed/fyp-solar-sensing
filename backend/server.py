"""Inference API server connecting the real PyTorch models to the web page."""

import base64
import binascii
import io
import json
import hashlib
import mimetypes
import os
from pathlib import Path
import logging
import re
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageOps

from backend import db, inference, study
from backend.env import load_env
from backend.otp_service import otp_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# The built web app (frontend/dist). When it exists, this server also serves the
# frontend, so the whole application runs on one port.
FRONTEND_DIST = Path(os.getenv("SOLAR_FRONTEND_DIST", Path(__file__).resolve().parent.parent / "frontend"))

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_BODY_BYTES = MAX_UPLOAD_BYTES * 4 // 3 + 4096  # base64 plus the JSON around it
MAX_IMAGE_PIXELS = 40_000_000

# Requests are handled in threads: one model run at a time, and auth state stays consistent.
_inference_lock = threading.Lock()
_auth_lock = threading.Lock()


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def parse_predict_request(body: bytes):
    """Validate a /api/predict body. Returns (image, filename, models, gsd, min_conf)."""
    try:
        payload = json.loads(body.decode("utf-8"))
        raw = str(payload["image"])
        image_bytes = base64.b64decode(raw.split(",", 1)[-1], validate=True)
    except (ValueError, KeyError, TypeError, binascii.Error):
        raise BadRequest("Send JSON with a base64 encoded 'image'.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise BadRequest("Image is larger than 50 MB.", 413)

    models = payload.get("models", list(inference.DEFAULT_MODELS))
    if not isinstance(models, list) or not models or any(m not in inference.MODELS for m in models):
        raise BadRequest("'models' must list one or more of 'cnn', 'rcnn' and 'yolo'.")
    try:
        gsd = float(payload.get("gsd", inference.DEFAULT_GSD))
        min_conf = payload.get("min_confidence")  # None: each detector uses its own default
        min_conf = None if min_conf is None else float(min_conf)
    except (TypeError, ValueError):
        raise BadRequest("'gsd' and 'min_confidence' must be numbers.")
    if not 0.01 <= gsd <= 10:
        raise BadRequest("Ground resolution must be between 0.01 and 10 metres per pixel.")
    if min_conf is not None and not 0 <= min_conf <= 1:
        raise BadRequest("'min_confidence' must be between 0 and 1.")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise BadRequest("Image has more than 40 megapixels. Crop or downscale it.", 413)
        # Match the orientation the browser shows, so overlays line up.
        image = ImageOps.exif_transpose(image).convert("RGB")
    except BadRequest:
        raise
    except Exception:
        raise BadRequest("The file is not a readable JPG, PNG or WebP image.")

    ordered = tuple(m for m in inference.MODELS if m in models)
    return image, str(payload.get("filename", "image")), ordered, gsd, min_conf


# ─── Account auth: password (hashed) + email one-time code ───
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN_S = 30
LOGIN_MAX_FAILS = 5
LOGIN_WINDOW_S = 900
_otp_challenges: dict = {}  # email -> {"code_hash", "expires_at", "attempts", "sent"}
_pending: dict = {}  # email -> password step passed, waiting for the code
_login_fails: dict = {}  # email -> [timestamps of failed password attempts]
_DUMMY_HASH = db.hash_password("not-a-real-password")  # keeps timing equal for unknown emails


_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")


def _valid_email(email: str) -> bool:
    return len(email) <= 254 and bool(_EMAIL_RE.match(email))


def _sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _send_code(email: str, name: str, enforce_cooldown: bool = False, key: str = ""):
    key = key or email
    existing = _otp_challenges.get(key)
    if enforce_cooldown and existing and time.time() - existing["sent"] < OTP_RESEND_COOLDOWN_S:
        wait = int(OTP_RESEND_COOLDOWN_S - (time.time() - existing["sent"]))
        return 429, {"success": False, "error": f"Please wait {wait}s before requesting a new code."}

    challenge = otp_service.create_challenge()
    _otp_challenges[key] = {
        "code_hash": _sha(challenge.code),  # the code itself is never kept
        "expires_at": challenge.expires_at,
        "attempts": 0,
        "sent": time.time(),
    }
    if otp_service.smtp_username and otp_service.smtp_password:
        purpose = "password" if key.startswith("pwchange:") else "verify"
        if not otp_service.send_verification_email(name, email, challenge.code, purpose):
            _otp_challenges.pop(key, None)
            return 502, {"success": False, "error": "Could not send the verification email."}
    else:
        logging.warning("SMTP not configured. Verification code for %s: %s", email, challenge.code)
    return 200, {"success": True, "expiresInMinutes": otp_service.expiry_minutes}


def auth_register(name: str, email: str, password: str):
    name = " ".join(name.split())[:60]
    if not name:
        return 400, {"success": False, "error": "Please enter your name."}
    if not _valid_email(email) or email == DEMO_EMAIL:
        return 400, {"success": False, "error": "Please enter a valid email address."}
    if not 8 <= len(password) <= 128:
        return 400, {"success": False, "error": "Password must be 8-128 characters."}
    existing = db.get_user_by_email(email)
    if existing and existing["password_hash"]:
        # Already registered: verify ownership with a code and sign in. The existing
        # name and password are left untouched, and the response is identical to a new
        # sign-up, so this does not reveal whether an account exists.
        status, body = _send_code(email, existing["display_name"], enforce_cooldown=True)
        if status == 200:
            _pending[email] = {"kind": "login", "user_id": existing["id"]}
        return status, body
    status, body = _send_code(email, name, enforce_cooldown=True)
    if status == 200:
        _pending[email] = {"kind": "register", "name": name, "pw_hash": db.hash_password(password)}
    return status, body


def auth_login(email: str, password: str):
    now = time.time()
    fails = [t for t in _login_fails.get(email, []) if now - t < LOGIN_WINDOW_S]
    if len(fails) >= LOGIN_MAX_FAILS:
        return 429, {"success": False, "error": "Too many failed attempts. Try again in 15 minutes."}
    user = db.get_user_by_email(email) if _valid_email(email) else None
    stored = user["password_hash"] if user and user["password_hash"] else None
    ok = db.verify_password(password, stored or _DUMMY_HASH)
    if not (ok and stored):
        fails.append(now)
        _login_fails[email] = fails
        return 401, {"success": False, "error": "Incorrect email or password."}
    _login_fails.pop(email, None)
    db.touch_login(user["id"])
    token = secrets.token_urlsafe(32)
    db.create_session(user["id"], token)
    return 200, {"success": True, "token": token, "user": _public_user(db.get_user(user["id"]))}


def otp_resend(email: str):
    pending = _pending.get(email)
    if not pending:
        return 400, {"success": False, "error": "Start by signing in again."}
    name = pending.get("name") or (db.get_user(pending["user_id"]) or {}).get("display_name", "there")
    return _send_code(email, name, enforce_cooldown=True)


def _check_code(key: str, code: str):
    """Validate a one-time code. Returns None on success, else (status, body)."""
    entry = _otp_challenges.get(key)
    if not entry:
        return 400, {"success": False, "error": "No active code. Request a new one."}
    if datetime.now(timezone.utc) >= entry["expires_at"]:
        _otp_challenges.pop(key, None)
        return 400, {"success": False, "error": "This code has expired. Request a new one."}
    if entry["attempts"] >= OTP_MAX_ATTEMPTS:
        _otp_challenges.pop(key, None)
        return 429, {"success": False, "error": "Too many attempts. Request a new code."}
    entry["attempts"] += 1
    code = code.strip()
    if not (len(code) == 6 and code.isdecimal() and secrets.compare_digest(_sha(code), entry["code_hash"])):
        left = OTP_MAX_ATTEMPTS - entry["attempts"]
        return 401, {"success": False, "error": f"Incorrect code. {left} attempt(s) left."}
    _otp_challenges.pop(key, None)  # single use
    return None


def otp_verify(email: str, code: str):
    pending = _pending.get(email)
    if not pending:
        return 400, {"success": False, "error": "No active code. Sign in again."}
    failure = _check_code(email, code)
    if failure:
        if failure[0] == 429:
            _pending.pop(email, None)
        return failure
    _pending.pop(email, None)
    if pending["kind"] == "register":
        user = db.create_or_claim_account(email, pending["name"], pending["pw_hash"])
    else:
        user = db.get_user(pending["user_id"])
    db.touch_login(user["id"])
    token = secrets.token_urlsafe(32)
    db.create_session(user["id"], token)
    return 200, {"success": True, "token": token, "user": _public_user(db.get_user(user["id"]))}


def password_change_request(user: dict, current: str, new: str):
    if not user["password_hash"] or not db.verify_password(current, user["password_hash"]):
        return 401, {"success": False, "error": "Current password is incorrect."}
    if not 8 <= len(new) <= 128:
        return 400, {"success": False, "error": "New password must be 8-128 characters."}
    if db.verify_password(new, user["password_hash"]):
        return 400, {"success": False, "error": "New password must be different from the current one."}
    key = f"pwchange:{user['id']}"
    status, body = _send_code(user["email"], user["display_name"], enforce_cooldown=True, key=key)
    if status == 200:
        _pending[key] = {"pw_hash": db.hash_password(new)}
    return status, body


def password_change_confirm(user: dict, code: str, token: str):
    key = f"pwchange:{user['id']}"
    pending = _pending.get(key)
    if not pending:
        return 400, {"success": False, "error": "No password change in progress."}
    failure = _check_code(key, code)
    if failure:
        if failure[0] == 429:
            _pending.pop(key, None)
        return failure
    _pending.pop(key, None)
    db.set_password(user["id"], pending["pw_hash"], keep_token=token)
    return 200, {"success": True}


# ─── Demonstration access ───
# Off unless SOLAR_DEMO_MODE=1. One shared account with no password, so it can only be
# entered through /api/auth/demo; .invalid addresses can never receive an email code.
DEMO_EMAIL = "demo@solarsensing.invalid"


def demo_enabled() -> bool:
    return os.getenv("SOLAR_DEMO_MODE", "").strip() == "1"


def auth_demo():
    if not demo_enabled():
        return 404, {"success": False, "error": "Demo access is not enabled on this server."}
    user = db.get_or_create_passwordless(DEMO_EMAIL, "Demo Visitor")
    db.touch_login(user["id"])
    token = secrets.token_urlsafe(32)
    db.create_session(user["id"], token)
    return 200, {"success": True, "token": token, "user": _public_user(db.get_user(user["id"]))}


def _public_user(user: dict) -> dict:
    return {
        "demo": user["email"] == DEMO_EMAIL,
        "id": user["id"],
        "email": user["email"],
        "displayName": user["display_name"],
        "role": user["role"],
        "createdAt": user["created_at"],
        "lastLoginAt": user["last_login_at"],
    }


class InferenceHandler(BaseHTTPRequestHandler):
    timeout = 120  # drop connections that stall

    def _read_body(self, limit: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise BadRequest("Invalid Content-Length.")
        if length < 0:
            raise BadRequest("Invalid Content-Length.")
        if length > limit:
            # Drain so the browser can read the reply instead of seeing a reset connection.
            remaining = min(length, 2 * limit)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                remaining -= len(chunk)
            raise BadRequest("Request is too large.", 413)
        return self.rfile.read(length)

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With"
        )

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def _token(self) -> str:
        header = self.headers.get("Authorization", "")
        return header[7:].strip() if header.startswith("Bearer ") else ""

    def _user(self):
        user = db.get_user_by_token(self._token())
        if user and user["email"] == DEMO_EMAIL and not demo_enabled():
            return None  # switching demo mode off also ends demo sessions
        return user

    def _refuse_demo(self, user) -> bool:
        if user["email"] != DEMO_EMAIL:
            return False
        self._json(403, {"success": False, "error": "The demo account cannot be changed."})
        return True

    def do_DELETE(self):
        user = self._user()
        if not user:
            return self._json(401, {"success": False, "error": "Not signed in."})
        if self.path.startswith("/api/analyses/") and self.path.rsplit("/", 1)[-1].isdigit():
            ok = db.delete_analysis(user["id"], int(self.path.rsplit("/", 1)[-1]))
            return self._json(200 if ok else 404, {"success": ok})
        self._json(404, {"success": False})

    def _study(self):
        """Hayatabad study results: city summary, one location's boxes, or one capture."""
        if not self._user():
            return self._json(401, {"success": False, "error": "Not signed in."})
        parts = self.path.split("?", 1)[0].strip("/").split("/")[2:]  # after api/study
        if not parts:
            data = study.summary()
            if data:
                data = {**data, "annotatedYears": study.annotated_years()}
                return self._json(200, {"success": True, "study": data})
        elif len(parts) == 2 and parts[0] == "location":
            data = study.location(parts[1])
            if data:
                return self._json(200, {"success": True, "location": data})
        elif len(parts) == 3 and parts[0] in ("image", "annotated", "thumb"):
            if parts[0] == "thumb":
                data = study.thumbnail(parts[1], parts[2])
            else:
                find = study.image_path if parts[0] == "image" else study.annotated_path
                path = find(parts[1], parts[2])
                data = path.read_bytes() if path else None
            if data:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return
        self._json(404, {"success": False, "error": "No study data found."})

    def do_GET(self):
        if self.path == "/api/study" or self.path.startswith("/api/study/"):
            return self._study()
        if self.path in ("/api/me", "/api/analyses") or self.path.startswith("/api/analyses/"):
            user = self._user()
            if not user:
                return self._json(401, {"success": False, "error": "Not signed in."})
            if self.path == "/api/me":
                return self._json(200, {"success": True, "user": _public_user(user)})
            if self.path == "/api/analyses":
                return self._json(200, {"success": True, "analyses": db.list_analyses(user["id"])})
            tail = self.path.rsplit("/", 1)[-1]
            item = db.get_analysis(user["id"], int(tail)) if tail.isdigit() else None
            return self._json(200 if item else 404, {"success": bool(item), "analysis": item})

        if self.path in ("/api/health", "/health"):
            return self._json(200, {
                "status": "online",
                "device": str(inference.DEVICE),
                "modelsLoaded": inference.models_loaded(),
                "models": [inference.CNN_WEIGHTS.name, inference.RCNN_WEIGHTS.name]
                + ([inference.YOLO_WEIGHTS.name] if "yolo" in inference.available_models() else []),
                "demo": demo_enabled(),
                "available": inference.available_models(),
            })
        if not self.path.startswith("/api/") and self._serve_frontend():
            return
        self._json(404, {"success": False})

    def _serve_frontend(self) -> bool:
        """Serve a file from the web app folder; unknown paths get index.html (client routing)."""
        root = FRONTEND_DIST.resolve()
        index = root / "index.html"
        if not index.is_file():
            return False
        rel = self.path.split("?", 1)[0].split("#", 1)[0].lstrip("/")
        target = (root / rel).resolve() if rel else index
        if root not in target.parents and target != root or not target.is_file():
            target = index  # also blocks ../ escapes
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        # Pictures may be cached for a day; index.html must always be fresh.
        cache = "public, max-age=86400" if target.suffix in (".jpg", ".png") else "no-cache"
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)
        return True

    def _json(self, status: int, body: dict):
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/session":
            try:
                data = json.loads(self._read_body(4096).decode("utf-8"))
                user = db.get_user_by_token(str(data.get("token", "")))
                if user and user["email"] == DEMO_EMAIL and not demo_enabled():
                    user = None
            except Exception:
                user = None
            body = {"success": bool(user)}
            if user:
                body["user"] = _public_user(user)
            return self._json(200 if user else 401, body)

        if self.path == "/api/auth/demo":
            with _auth_lock:
                status, body = auth_demo()
            return self._json(status, body)

        if self.path == "/api/logout":
            if self._token():
                db.delete_session(self._token())
            return self._json(200, {"success": True})

        if self.path == "/api/me":
            user = self._user()
            if not user:
                return self._json(401, {"success": False, "error": "Not signed in."})
            if self._refuse_demo(user):
                return
            try:
                data = json.loads(self._read_body(4096).decode("utf-8"))
                name = " ".join(str(data.get("displayName", "")).split())[:60]
            except Exception:
                name = ""
            if not name:
                return self._json(400, {"success": False, "error": "Display name is required."})
            updated = db.update_display_name(user["id"], name)
            return self._json(200, {"success": True, "user": _public_user(updated)})

        if self.path in ("/api/auth/register", "/api/auth/login", "/api/otp/request", "/api/otp/verify"):
            try:
                data = json.loads(self._read_body(8192).decode("utf-8"))
                email = str(data.get("email", "")).strip().lower()
                with _auth_lock:
                    if self.path.endswith("register"):
                        status, body = auth_register(str(data.get("name", "")), email, str(data.get("password", "")))
                    elif self.path.endswith("login"):
                        status, body = auth_login(email, str(data.get("password", "")))
                    elif self.path.endswith("request"):
                        status, body = otp_resend(email)
                    else:
                        status, body = otp_verify(email, str(data.get("code", "")))
            except Exception:
                logging.exception("Auth request failed")
                status, body = 400, {"success": False, "error": "Invalid request."}
            return self._json(status, body)

        if self.path in ("/api/me/password/request", "/api/me/password/confirm"):
            user = self._user()
            if not user:
                return self._json(401, {"success": False, "error": "Not signed in."})
            if self._refuse_demo(user):
                return
            try:
                data = json.loads(self._read_body(8192).decode("utf-8"))
                with _auth_lock:
                    if self.path.endswith("request"):
                        status, body = password_change_request(
                            user, str(data.get("currentPassword", "")), str(data.get("newPassword", ""))
                        )
                    else:
                        status, body = password_change_confirm(user, str(data.get("code", "")), self._token())
            except Exception:
                logging.exception("Password change failed")
                status, body = 400, {"success": False, "error": "Invalid request."}
            return self._json(status, body)

        if self.path in ("/api/predict", "/predict"):
            return self._predict()
        self._json(404, {"success": False})

    def _predict(self):
        start_time = time.time()
        try:
            body = self._read_body(MAX_BODY_BYTES)
            user = self._user()
            if not user:
                return self._json(401, {"success": False, "error": "Your session has ended. Sign in again."})
            image, filename, models, gsd, min_conf = parse_predict_request(body)
            if "yolo" in models and "yolo" not in inference.available_models():
                raise BadRequest("The YOLO11 detector is not installed on this server.", 503)
            with _inference_lock:
                result = inference.analyse(image, models, gsd, min_conf)
        except BadRequest as error:
            return self._json(error.status, {"success": False, "error": str(error)})
        except Exception:
            logging.exception("Error during inference")
            return self._json(500, {"success": False, "error": "The model run failed. See the server log."})

        result["metrics"]["inferenceTimeMs"] = int((time.time() - start_time) * 1000)
        response = {
            "success": True,
            "model_source": "pytorch_trained_weights",
            "device": str(inference.DEVICE),
            "models": list(models),
            **result,
        }
        try:
            response["analysisId"] = db.save_analysis(
                user["id"], filename, response["model_source"],
                result["imageDimensions"], result["metrics"], models,
            )
        except Exception:
            logging.exception("Could not save analysis")
        self._json(200, response)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A browser that leaves a page mid-download is normal; do not log a traceback for it.
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def start_server(port: int = int(os.getenv("PORT", "8000"))):
    load_env()
    otp_service.__init__()  # re-read the SMTP settings that .env just provided
    db.init()
    inference.init_models()
    httpd = Server(("", port), InferenceHandler)
    logging.info("Solar Sensing inference API running on http://localhost:%s", port)
    if (FRONTEND_DIST / "index.html").is_file():
        logging.info("Serving the web app from %s on the same port.", FRONTEND_DIST)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logging.info("Stopping.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    start_server()
