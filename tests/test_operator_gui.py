"""Unit and integration tests for the Operator GUI endpoints, staged enrollment, test-connection, and live hot-reload."""

from __future__ import annotations

from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_phase5_webapp import (  # noqa: E402
    SyntheticDetector,
    SyntheticEmbedder,
    _build_test_app,
    _login,
    _make_colored_jpeg,
    _make_mp4_bytes,
)


def test_operator_gui_static_assets_and_camera_test_connection(tmp_path: Path) -> None:
    def capture_factory(url: str, proto: str):
        class _ProbeReader:
            def read(self):
                if "fail" in url:
                    return False, None
                bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
                bgr[:, :, 2] = 50
                return True, bgr

            def release(self):
                pass

        return _ProbeReader()

    app = _build_test_app(tmp_path, capture_factory=capture_factory)
    with TestClient(app) as client:
        # Static GUI assets load cleanly
        idx = client.get("/")
        assert idx.status_code == 200
        assert "Live Monitor" in idx.text
        assert "People Directory" in idx.text
        assert "Register Person" in idx.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        admin_csrf = _login(client, "admin", "AdminPass123!")
        ah = {"X-CSRF-Token": admin_csrf}

        # Admin can test draft LAN URL (and public IP is still rejected!)
        bad_pub = client.post(
            "/api/cameras/test-url",
            json={"url": "http://8.8.8.8/video", "protocol": "http_mjpeg"},
            headers=ah,
        )
        assert bad_pub.status_code == 400

        ok_draft = client.post(
            "/api/cameras/test-url",
            json={"url": "http://192.168.1.40:8080/video", "protocol": "http_mjpeg"},
            headers=ah,
        )
        assert ok_draft.status_code == 200
        assert ok_draft.json()["reachable"] is True
        assert ok_draft.json()["resolution"] == "1280x720"

        fail_draft = client.post(
            "/api/cameras/test-url",
            json={"url": "http://192.168.1.40:8080/fail", "protocol": "http_mjpeg"},
            headers=ah,
        )
        assert fail_draft.status_code == 200
        assert fail_draft.json()["reachable"] is False

        # Create saved source and verify both admin and operator can test it
        cam = client.post(
            "/api/cameras",
            json={"name": "Doorway Cam", "url": "http://192.168.1.40:8080/video", "protocol": "http_mjpeg"},
            headers=ah,
        ).json()["camera"]
        t_admin = client.post(f"/api/cameras/{cam['id']}/test", headers=ah)
        assert t_admin.status_code == 200
        assert t_admin.json()["reachable"] is True

        client.post("/api/auth/logout", headers=ah)
        op_csrf = _login(client, "op1", "OperatorPass123!")
        oh = {"X-CSRF-Token": op_csrf}
        # Operator can test an admin-saved source, but cannot test arbitrary draft URLs
        assert client.post(f"/api/cameras/{cam['id']}/test", headers=oh).status_code == 200
        assert client.post(
            "/api/cameras/test-url",
            json={"url": "http://192.168.1.40:8080/video", "protocol": "http_mjpeg"},
            headers=oh,
        ).status_code == 403


def test_guided_staged_enrollment_sample_thumbnails_and_live_hot_reload(tmp_path: Path) -> None:
    """Verify preview->sample_token->save, sample thumbnail serving, Checking/Unknown->Match hot-reload without restarting stream."""
    frame_mode = {"r": 50}  # Alice (R=50) initially unenrolled, then enrolled live; then Bob (R=100) stays Unknown

    class _DynamicReader:
        def read(self):
            time.sleep(0.025)
            bgr = np.zeros((320, 320, 3), dtype=np.uint8)
            bgr[:, :, 2] = frame_mode["r"]
            return True, bgr

        def release(self):
            pass

    app = _build_test_app(tmp_path, capture_factory=lambda u, p: _DynamicReader())
    alice_png = _make_colored_jpeg(50)
    no_face_png = _make_colored_jpeg(10)

    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        # Start live stream BEFORE Alice is enrolled
        cam = client.post(
            "/api/cameras",
            json={"name": "Live Doorway", "url": "http://127.0.0.1:9999/video", "protocol": "http_mjpeg"},
            headers=h,
        ).json()["camera"]
        assert client.post(f"/api/cameras/{cam['id']}/start", headers=h).status_code == 200

        # Wait until Alice's track settles into confirmed Unknown (after >=2 fresh checks)
        deadline = time.time() + 4.0
        saw_unknown = False
        while time.time() < deadline:
            st = client.get("/api/status").json()
            faces = st["camera"]["latest_faces"]
            if faces and faces[0]["display_state"] == "unknown" and faces[0]["label"] == "Unknown":
                saw_unknown = True
                break
            time.sleep(0.04)
        assert saw_unknown, "Expected unenrolled live face to settle into Unknown display_state"

        # Preview rejects bad image clearly, accepts good image and returns sample_token
        bad_prev = client.post("/api/enroll/preview", files={"file": ("empty.png", no_face_png, "image/png")}, headers=h)
        assert bad_prev.status_code == 422
        assert "No face detected" in bad_prev.json()["detail"]

        good_prev = client.post("/api/enroll/preview", files={"file": ("alice.png", alice_png, "image/png")}, headers=h)
        assert good_prev.status_code == 200
        tok1 = good_prev.json()["sample_token"]
        assert tok1
        assert good_prev.json()["face_size_px"][0] >= 24

        # Live camera preview also works and returns a second staged token!
        live_prev = client.post("/api/enroll/preview", data={"source": "live_camera"}, headers=h)
        assert live_prev.status_code == 200
        tok2 = live_prev.json()["sample_token"]

        # Create person & save staged samples WITHOUT restarting the stream
        pid = client.post("/api/people", json={"name": "Alice", "notes": "Demo"}, headers=h).json()["person"]["id"]
        save_resp = client.post(
            f"/api/people/{pid}/samples",
            data={"sample_tokens": [tok1, tok2]},
            headers=h,
        )
        assert save_resp.status_code == 201
        body = save_resp.json()
        assert body["gallery_embeddings"] == 2
        assert body["person"]["avatar_url"] is not None

        # Reusing consumed token fails cleanly
        assert client.post(
            f"/api/people/{pid}/samples",
            data={"sample_tokens": [tok1]},
            headers=h,
        ).status_code == 400

        # Sample thumbnail endpoint returns JPEG & never exposes raw path
        sample_url = body["added_samples"][0]["image_url"]
        assert "image_path" not in body["added_samples"][0]
        img_resp = client.get(sample_url)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/jpeg"

        # Live stream picks up Alice immediately WITHOUT restarting!
        deadline = time.time() + 4.0
        saw_alice = False
        while time.time() < deadline:
            st = client.get("/api/status").json()
            faces = st["camera"]["latest_faces"]
            if faces and faces[0]["display_state"] == "match" and faces[0]["label"] == "Alice":
                saw_alice = True
                break
            time.sleep(0.04)
        assert saw_alice, "Expected live stream to match newly registered Alice without restarting"

        # Switch live stream to Bob (unenrolled, R=100) -> remains Unknown!
        frame_mode["r"] = 100
        deadline = time.time() + 4.0
        saw_bob_unknown = False
        while time.time() < deadline:
            st = client.get("/api/status").json()
            faces = st["camera"]["latest_faces"]
            if faces and faces[0]["display_state"] == "unknown" and faces[0]["label"] == "Unknown":
                saw_bob_unknown = True
                break
            time.sleep(0.04)
        assert saw_bob_unknown, "Expected unenrolled Bob to remain Unknown"

        # Recent events surfaced in /api/status and searchable via /api/events?search=
        ev_search = client.get("/api/events?search=Alice")
        assert ev_search.status_code == 200
        assert any(e["identity_label"] == "Alice" for e in ev_search.json()["events"])

        assert client.post("/api/cameras/stop", headers=h).status_code == 200


def test_clip_keyframe_previews_and_event_search(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    alice_png = _make_colored_jpeg(50)
    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        pid = client.post("/api/people", json={"name": "Alice"}, headers=h).json()["person"]["id"]
        client.post(f"/api/people/{pid}/samples", files=[("files", ("a.png", alice_png, "image/png"))], headers=h)

        clip_bytes = _make_mp4_bytes([50, 50, 50, 100, 100, 100], tmp_path, fps=10.0)
        resp = client.post("/api/analyze/video", files={"file": ("entry_test.mp4", clip_bytes, "video/mp4")}, headers=h)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["keyframe_previews"]) >= 2
        assert data["keyframe_previews"][0]["preview_jpeg"].startswith("data:image/jpeg;base64,")

        s_resp = client.get("/api/events?search=entry_test")
        assert s_resp.status_code == 200
        assert len(s_resp.json()["events"]) >= 2
