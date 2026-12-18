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


def _make_two_face_split_jpeg() -> bytes:
    """Create a synthetic 640x640 JPEG with pixel(0,0) R=150 (2 faces) and distinct left/right face colors."""
    import cv2

    bgr = np.zeros((640, 640, 3), dtype=np.uint8)
    bgr[:, :320, 2] = 50   # Left face -> Alice embedding (mean_r < 80)
    bgr[:, 320:, 2] = 100  # Right face -> Bob embedding (80 <= mean_r < 140)
    # Trigger SyntheticDetector's 2-face mode at top-left pixel (keep small patch so JPEG preserves it)
    bgr[:16, :16, 2] = 150
    ok, enc = cv2.imencode(".png", bgr)
    assert ok
    return enc.tobytes()


def test_multi_face_picker_enrollment_and_favicon_and_camera_hints(tmp_path: Path) -> None:
    """Verify allow_multi_select returns numbered candidates, enrolls separate people cleanly, and serves favicon + actionable camera errors."""
    def capture_factory(url: str, proto: str):
        raise RuntimeError("Connection refused while opening DroidCam")

    app = _build_test_app(tmp_path, capture_factory=capture_factory)
    two_face_png = _make_two_face_split_jpeg()

    with TestClient(app) as client:
        # Favicon & dark palette markers
        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "svg" in fav.headers["content-type"]
        css = client.get("/static/styles.css").text
        assert "#0b1220" in css.lower()
        assert "#152238" in css.lower()
        assert "#e6edf7" in css.lower()
        assert "#5aa7ff" in css.lower()

        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        # Actionable camera error message
        probe = client.post(
            "/api/cameras/test-url",
            json={"url": "http://192.168.1.55:4747/video", "protocol": "http_mjpeg"},
            headers=h,
        )
        assert probe.status_code == 200
        assert probe.json()["reachable"] is False
        assert "DroidCam" in probe.json()["detail"] or "port" in probe.json()["detail"].lower()

        # Verify camera PATCH (Edit URL) preserves LAN validation and updates cleanly
        created_cam = client.post(
            "/api/cameras",
            json={"name": "Phone Cam", "url": "http://192.168.1.55:4747/video", "protocol": "http_mjpeg"},
            headers=h,
        ).json()["camera"]
        upd = client.patch(
            f"/api/cameras/{created_cam['id']}",
            json={"name": "Honor X9D", "url": "http://10.162.81.243:4747/video", "protocol": "http_mjpeg"},
            headers=h,
        )
        assert upd.status_code == 200
        assert upd.json()["camera"]["name"] == "Honor X9D"
        assert "10.162.81.243" in upd.json()["camera"]["url"]

        # Default preview (allow_multi_select=False) still rejects multi-face images cleanly
        strict_resp = client.post(
            "/api/enroll/preview",
            files={"file": ("two.png", two_face_png, "image/png")},
            headers=h,
        )
        assert strict_resp.status_code == 422
        assert "Multiple faces" in strict_resp.json()["detail"]

        # Guided multi-face picker (allow_multi_select=True) returns both left-to-right candidates
        pick_resp = client.post(
            "/api/enroll/preview",
            files={"file": ("two.png", two_face_png, "image/png")},
            data={"allow_multi_select": "true"},
            headers=h,
        )
        assert pick_resp.status_code == 200
        body = pick_resp.json()
        assert body["selection_required"] is True
        assert body["face_count"] == 2
        assert len(body["candidates"]) == 2
        c1, c2 = body["candidates"][0], body["candidates"][1]
        assert c1["index"] == 1 and c2["index"] == 2
        assert c1["bbox"][0] < c2["bbox"][0]
        assert c1["sample_token"] != c2["sample_token"]
        assert c1["aligned_crop_jpeg"].startswith("data:image/jpeg;base64,")

        # Enroll Candidate #1 as Alice and Candidate #2 as Bob from the same multi-face capture
        alice_id = client.post("/api/people", json={"name": "Alice"}, headers=h).json()["person"]["id"]
        bob_id = client.post("/api/people", json={"name": "Bob"}, headers=h).json()["person"]["id"]
        r_a = client.post(f"/api/people/{alice_id}/samples", data={"sample_tokens": [c1["sample_token"]]}, headers=h)
        r_b = client.post(f"/api/people/{bob_id}/samples", data={"sample_tokens": [c2["sample_token"]]}, headers=h)
        assert r_a.status_code == 201 and r_b.status_code == 201
        assert r_b.json()["gallery_embeddings"] == 2

        # Analyzing the same 2-face photo now identifies BOTH Alice and Bob separately!
        an = client.post("/api/analyze/photo", files={"file": ("two.png", two_face_png, "image/png")}, headers=h)
        assert an.status_code == 200
        labels = [f["label"] for f in an.json()["faces"]]
        assert set(labels) == {"Alice", "Bob"}


def test_desktop_launcher_scripts_syntax() -> None:
    """Ensure the Orange Pi desktop launcher scripts are present and valid bash."""
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/start_scrfd.sh", "scripts/install_desktop_launcher.sh"):
        script = repo_root / rel
        assert script.is_file(), f"Missing launcher script: {rel}"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

