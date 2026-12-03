"""Automated CPU tests for Phase 5 local web app: auth, RBAC, enrollment, uploads, disconnects, fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from scrfd_edge.embedder import EMBED_DIM
from scrfd_edge.webapp.app import create_app
from scrfd_edge.webapp.auth import AuthManager, hash_password
from scrfd_edge.webapp.db import Database
from scrfd_edge.webapp.network import redact_url, validate_lan_camera_url
from scrfd_edge.webapp.pipeline import BACKEND_CPU_ONNX, BACKEND_MALI_FP16, FallbackDetectorManager


def _make_raw_outputs_for_faces(faces: list[tuple[float, float, float, float, float]]) -> list[np.ndarray]:
    """Build valid 9-tensor SCRFD raw outputs decoding to the specified (cx, cy, half_w, half_h, score) faces."""
    # Strides 8 (80x80x2=12800), 16 (40x40x2=3200), 32 (20x20x2=800)
    scores_8 = np.zeros((12800, 1), dtype=np.float32)
    scores_16 = np.zeros((3200, 1), dtype=np.float32)
    scores_32 = np.zeros((800, 1), dtype=np.float32)
    bbox_8 = np.zeros((12800, 4), dtype=np.float32)
    bbox_16 = np.zeros((3200, 4), dtype=np.float32)
    bbox_32 = np.zeros((800, 4), dtype=np.float32)
    kps_8 = np.zeros((12800, 10), dtype=np.float32)
    kps_16 = np.zeros((3200, 10), dtype=np.float32)
    kps_32 = np.zeros((800, 10), dtype=np.float32)

    stride = 32
    grid_w = 20
    for idx, (cx, cy, hw, hh, score) in enumerate(faces):
        gx = max(0, min(grid_w - 1, int(cx // stride)))
        gy = max(0, min(grid_w - 1, int(cy // stride)))
        anchor_idx = (gy * grid_w + gx) * 2 + (idx % 2)
        ax, ay = gx * stride, gy * stride
        scores_32[anchor_idx, 0] = float(score)
        # distances in stride units: l, t, r, b
        bbox_32[anchor_idx] = [
            max(0.5, (ax - (cx - hw)) / stride),
            max(0.5, (ay - (cy - hh)) / stride),
            max(0.5, ((cx + hw) - ax) / stride),
            max(0.5, ((cy + hh) - ay) / stride),
        ]
        # 5 well-formed landmarks around center (dx, dy in stride units)
        pts = [
            (cx - 0.35 * hw, cy - 0.25 * hh),
            (cx + 0.35 * hw, cy - 0.25 * hh),
            (cx, cy + 0.05 * hh),
            (cx - 0.30 * hw, cy + 0.40 * hh),
            (cx + 0.30 * hw, cy + 0.40 * hh),
        ]
        for k, (px, py) in enumerate(pts):
            kps_32[anchor_idx, 2 * k] = (px - ax) / stride
            kps_32[anchor_idx, 2 * k + 1] = (py - ay) / stride

    return [scores_8, scores_16, scores_32, bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32]


class SyntheticDetector:
    """Color-coded synthetic SCRFD backend for deterministic CPU unit tests.

    Pixel [0, 0] RGB value encodes test scenario:
      R=10  -> 0 faces
      R=50  -> 1 high-conf face (Alice, score 0.90)
      R=100 -> 1 high-conf face (Bob, score 0.88)
      R=150 -> 2 faces (Alice + Bob)
      R=200 -> 1 uncertain low-conf face (score 0.35)
    """

    def __init__(self, backend_name: str = "synthetic-cpu", precision: str = "fp32", fail_after: int | None = None) -> None:
        self.backend_name = backend_name
        self.device_name = "Synthetic-Mali-G610" if "vulkan" in backend_name else "CPU"
        self.precision = precision
        self.fail_after = fail_after
        self.calls = 0

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("Simulated Vulkan device lost")
        code = int(rgb_uint8[0, 0, 0])
        if code < 30:
            return _make_raw_outputs_for_faces([])
        if code < 75:
            return _make_raw_outputs_for_faces([(200.0, 200.0, 80.0, 90.0, 0.90)])
        if code < 125:
            return _make_raw_outputs_for_faces([(420.0, 220.0, 80.0, 90.0, 0.88)])
        if code < 175:
            return _make_raw_outputs_for_faces([
                (180.0, 200.0, 75.0, 85.0, 0.91),
                (450.0, 210.0, 75.0, 85.0, 0.87),
            ])
        return _make_raw_outputs_for_faces([(260.0, 240.0, 70.0, 80.0, 0.35)])

    def close(self) -> None:
        pass


class SyntheticEmbedder:
    """Produces deterministic orthogonal 512-D embeddings based on dominant crop color."""

    input_size = (112, 112)
    embedding_dim = EMBED_DIM

    def embed(self, bgr_aligned_112: np.ndarray) -> np.ndarray:
        # Read mean red channel (BGR index 2) of aligned face crop
        mean_r = float(np.mean(bgr_aligned_112[:, :, 2]))
        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        if mean_r < 80:
            vec[0] = 1.0  # Alice
        elif mean_r < 140:
            vec[1] = 1.0  # Bob
        else:
            vec[2] = 1.0  # Unenrolled / Uncertain
        return vec


def _make_colored_jpeg(r_val: int, w: int = 320, h: int = 320, two_tone: bool = False) -> bytes:
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    if two_tone:
        # Left half R=50 (Alice), right half R=100 (Bob), top-left tag R=150 (two faces)
        bgr[:, : w // 2, 2] = 50
        bgr[:, w // 2 :, 2] = 100
        bgr[0:8, 0:8, 2] = 150
    else:
        bgr[:, :, 2] = r_val
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _make_mp4_bytes(r_values: list[int], tmp_path: Path, fps: float = 10.0) -> bytes:
    p = tmp_path / f"clip_{len(r_values)}_{r_values[0]}.mp4"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 320))
    for rv in r_values:
        bgr = np.zeros((320, 320, 3), dtype=np.uint8)
        bgr[:, :, 2] = rv
        writer.write(bgr)
    writer.release()
    return p.read_bytes()


def _build_test_app(
    tmp_path: Path,
    *,
    gpu_factory=None,
    cpu_factory=None,
    capture_factory=None,
    session_ttl_seconds: int = 3600,
):
    det_mgr = FallbackDetectorManager(
        onnx_det_path=tmp_path / "dummy.onnx",
        ncnn_param_path=tmp_path / "dummy.param",
        ncnn_bin_path=tmp_path / "dummy.bin",
        preferred_backend=BACKEND_MALI_FP16,
        gpu_factory=gpu_factory or (lambda prec: SyntheticDetector(f"ncnn-vulkan-{prec}", prec)),
        cpu_factory=cpu_factory or (lambda: SyntheticDetector("onnxruntime-cpu", "fp32")),
    )
    app = create_app(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        detector_manager=det_mgr,
        embedder=SyntheticEmbedder(),
        capture_factory=capture_factory,
        session_ttl_seconds=session_ttl_seconds,
        cookie_secure=False,
        allow_loopback_cameras=True,
        resolve_camera_dns=False,
        reconnect_base_delay_s=0.05,
    )
    app.state.auth.bootstrap_admin("admin", "AdminPass123!")
    app.state.auth.create_user("op1", "OperatorPass123!", "operator")
    return app


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["csrf_token"]


def test_auth_argon2id_csrf_rbac_and_session_expiry(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    # Verify Argon2id hash stored in SQLite
    admin_row = app.state.db.get_user_by_username("admin")
    assert admin_row is not None
    assert admin_row["password_hash"].startswith("$argon2id$")

    with TestClient(app) as client:
        # Unauthenticated blocked
        assert client.get("/api/events").status_code == 401
        assert client.get("/api/people").status_code == 401

        # Wrong password rejected
        assert client.post("/api/auth/login", json={"username": "admin", "password": "WrongPassword!"}).status_code == 401

        # Operator login & CSRF check
        op_csrf = _login(client, "op1", "OperatorPass123!")
        assert client.get("/api/events").status_code == 200

        # Mutating call without CSRF rejected
        assert client.post("/api/auth/logout").status_code == 403

        # Operator forbidden from admin routes even with valid CSRF
        headers = {"X-CSRF-Token": op_csrf}
        assert client.post("/api/people", json={"name": "Alice"}, headers=headers).status_code == 403
        assert client.post(
            "/api/cameras", json={"name": "Cam", "url": "http://192.168.1.50:8080/video", "protocol": "http_mjpeg"}, headers=headers
        ).status_code == 403
        assert client.patch("/api/settings", json={"det_conf_thresh": 0.35}, headers=headers).status_code == 403
        assert client.get("/api/users").status_code == 403

        # Sign out invalidates server-side session
        assert client.post("/api/auth/logout", headers=headers).status_code == 200
        assert client.get("/api/events").status_code == 401

        # Session expiration test: expire row manually in DB
        _login(client, "admin", "AdminPass123!")
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        app.state.db._conn.execute("UPDATE sessions SET expires_at = ?", (past,))
        app.state.db._conn.commit()
        assert client.get("/api/events").status_code == 401


def test_enrollment_validation_edit_delete_and_faiss_restart_sync(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    alice_png = _make_colored_jpeg(50)
    no_face_png = _make_colored_jpeg(10)
    two_face_png = _make_colored_jpeg(150, two_tone=True)

    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        # Reject 0 faces and >1 faces in preview
        r0 = client.post("/api/enroll/preview", files={"file": ("none.png", no_face_png, "image/png")}, headers=h)
        assert r0.status_code == 422
        r2 = client.post("/api/enroll/preview", files={"file": ("two.png", two_face_png, "image/png")}, headers=h)
        assert r2.status_code == 422

        # Accept 1 face preview
        r1 = client.post("/api/enroll/preview", files={"file": ("alice.png", alice_png, "image/png")}, headers=h)
        assert r1.status_code == 200
        assert r1.json()["face_count"] == 1
        assert r1.json()["preview_jpeg"].startswith("data:image/jpeg;base64,")

        # Create person and enroll multiple images
        p_resp = client.post("/api/people", json={"name": "Alice", "notes": "Staff"}, headers=h)
        assert p_resp.status_code == 201
        pid = p_resp.json()["person"]["id"]

        # Reject batch containing multi-face image atomically
        bad_batch = client.post(
            f"/api/people/{pid}/samples",
            files=[
                ("files", ("alice.png", alice_png, "image/png")),
                ("files", ("two.png", two_face_png, "image/png")),
            ],
            headers=h,
        )
        assert bad_batch.status_code == 422
        assert app.state.gallery_store.size == 0

        # Enroll 2 valid images
        ok_batch = client.post(
            f"/api/people/{pid}/samples",
            files=[
                ("files", ("alice1.png", alice_png, "image/png")),
                ("files", ("alice2.png", alice_png, "image/png")),
            ],
            headers=h,
        )
        assert ok_batch.status_code == 201
        assert ok_batch.json()["gallery_embeddings"] == 2

        # Photo recognition matches Alice
        an = client.post("/api/analyze/photo", files={"file": ("check.png", alice_png, "image/png")}, headers=h)
        assert an.status_code == 200
        assert an.json()["faces"][0]["label"] == "Alice"

        # Rename Alice -> Alice Smith and verify FAISS updates immediately
        rn = client.patch(f"/api/people/{pid}", json={"name": "Alice Smith"}, headers=h)
        assert rn.status_code == 200
        an2 = client.post("/api/analyze/photo", files={"file": ("check.png", alice_png, "image/png")}, headers=h)
        assert an2.json()["faces"][0]["label"] == "Alice Smith"

        # Delete person -> FAISS cleared and Alice now Unknown
        dl = client.delete(f"/api/people/{pid}", headers=h)
        assert dl.status_code == 200
        assert dl.json()["gallery_embeddings"] == 0
        an3 = client.post("/api/analyze/photo", files={"file": ("check.png", alice_png, "image/png")}, headers=h)
        assert an3.json()["faces"][0]["label"] == "Unknown"

    # Simulated restart on same data_dir preserves deleted FAISS state
    restarted = create_app(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        detector_manager=FallbackDetectorManager(
            onnx_det_path=tmp_path / "dummy.onnx",
            ncnn_param_path=tmp_path / "dummy.param",
            ncnn_bin_path=tmp_path / "dummy.bin",
            preferred_backend=BACKEND_CPU_ONNX,
            cpu_factory=lambda: SyntheticDetector("onnxruntime-cpu", "fp32"),
        ),
        embedder=SyntheticEmbedder(),
        cookie_secure=False,
    )
    assert restarted.state.gallery_store.size == 0
    restarted.state.db.close()


def test_invalid_uploads_clip_analysis_events_and_high_sensitivity(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    alice_png = _make_colored_jpeg(50)
    uncertain_png = _make_colored_jpeg(200)
    two_face_png = _make_colored_jpeg(150, two_tone=True)

    with TestClient(app) as client:
        admin_csrf = _login(client, "admin", "AdminPass123!")
        ah = {"X-CSRF-Token": admin_csrf}

        # Enroll Alice
        pid = client.post("/api/people", json={"name": "Alice"}, headers=ah).json()["person"]["id"]
        client.post(f"/api/people/{pid}/samples", files=[("files", ("a.png", alice_png, "image/png"))], headers=ah)

        # Tighten limits for test
        client.patch("/api/settings", json={"max_upload_mb": 1, "max_clip_duration_s": 5, "event_cooldown_s": 10.0}, headers=ah)

        # Switch to operator for media analysis & event review
        client.post("/api/auth/logout", headers=ah)
        op_csrf = _login(client, "op1", "OperatorPass123!")
        oh = {"X-CSRF-Token": op_csrf}

        # Invalid image & oversized image
        assert client.post("/api/analyze/photo", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")}, headers=oh).status_code == 400
        assert client.post("/api/analyze/photo", files={"file": ("big.jpg", b"x" * (1024 * 1024 + 10), "image/jpeg")}, headers=oh).status_code == 413

        # Invalid video & over-duration video (>5s = 60 frames @ 10 fps)
        assert client.post("/api/analyze/video", files={"file": ("bad.mp4", b"not-a-video", "video/mp4")}, headers=oh).status_code == 400
        long_mp4 = _make_mp4_bytes([50] * 65, tmp_path, fps=10.0)
        assert client.post("/api/analyze/video", files={"file": ("long.mp4", long_mp4, "video/mp4")}, headers=oh).status_code == 422

        # Valid 10-frame clip processed offline every frame by default (frame_step=1)
        valid_mp4 = _make_mp4_bytes([50, 50, 50, 50, 10, 10, 100, 100, 100, 100], tmp_path, fps=10.0)
        v_resp = client.post("/api/analyze/video", files={"file": ("clip.mp4", valid_mp4, "video/mp4")}, headers=oh)
        assert v_resp.status_code == 200, v_resp.text
        vdata = v_resp.json()
        assert vdata["processed_frames"] == 10
        assert vdata["face_frames"] == 8
        assert vdata["no_face_frames"] == 2
        # Cooldown collapses repeated frames per track into compact events (Alice + Unknown Bob)
        assert len(vdata["event_ids"]) == 2
        assert vdata["annotated_video_url"] is not None

        # Multi-face photo returns both faces independently
        mf = client.post("/api/analyze/photo", files={"file": ("two.png", two_face_png, "image/png")}, headers=oh)
        assert mf.status_code == 200
        assert mf.json()["face_count"] == 2
        labels = sorted(f["label"] for f in mf.json()["faces"])
        assert labels == ["Alice", "Unknown"]

        # Standard preset (det 0.50) misses uncertain face (score 0.35)
        u_std = client.post("/api/analyze/photo", files={"file": ("u.png", uncertain_png, "image/png")}, headers=oh)
        assert u_std.json()["face_count"] == 0

        # Operator reviews event (confirm & filter)
        ev_id = vdata["event_ids"][0]
        rev = client.post(
            f"/api/events/{ev_id}/review",
            json={"review_status": "confirmed", "review_note": "Verified at entry"},
            headers=oh,
        )
        assert rev.status_code == 200
        assert rev.json()["event"]["review_status"] == "confirmed"
        assert rev.json()["event"]["reviewed_by"] == "op1"

        # Default metadata-only: no snapshot stored
        assert client.get(f"/api/events/{ev_id}/snapshot").status_code == 404

        filtered = client.get("/api/events?source_type=video_clip&review_status=confirmed")
        assert filtered.status_code == 200
        assert len(filtered.json()["events"]) == 1

        # Admin enables high-sensitivity preset -> surfaces uncertain face conservatively as Unknown
        client.post("/api/auth/logout", headers=oh)
        admin_csrf = _login(client, "admin", "AdminPass123!")
        ah = {"X-CSRF-Token": admin_csrf}
        client.patch("/api/settings", json={"preset": "high_sensitivity", "store_snapshots": True, "max_snapshots": 1}, headers=ah)
        u_hs = client.post("/api/analyze/photo", files={"file": ("u.png", uncertain_png, "image/png")}, headers=ah)
        assert u_hs.json()["face_count"] == 1
        assert u_hs.json()["faces"][0]["uncertain"] is True
        assert u_hs.json()["faces"][0]["label"] == "Unknown"
        # Opt-in snapshot exists for latest event
        snap_ev_id = u_hs.json()["event_ids"][0]
        assert client.get(f"/api/events/{snap_ev_id}/snapshot").status_code == 200


def test_lan_url_policy_stream_disconnect_reconnect_and_gpu_fallback(tmp_path: Path) -> None:
    # 1. LAN URL validation & credential redaction
    assert validate_lan_camera_url("http://192.168.1.50:8080/video", resolve_dns=False)
    assert redact_url("rtsp://admin:SuperSecret@192.168.1.50:554/stream") == "rtsp://***@192.168.1.50:554/stream"
    for bad in ("http://8.8.8.8/video", "file:///etc/passwd", "http://169.254.169.254/latest", "ftp://192.168.1.5/a"):
        with pytest.raises(ValueError):
            validate_lan_camera_url(bad, resolve_dns=False)

    # 2. Simulated stream disconnect + automatic reconnect + runtime GPU -> CPU fallback
    attempts = {"count": 0}

    class FlakyStreamReader:
        def __init__(self, attempt_num: int) -> None:
            self.attempt_num = attempt_num
            self.frames_sent = 0

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.02)
            self.frames_sent += 1
            if self.attempt_num == 1 and self.frames_sent > 2:
                return False, None  # simulate stream drop!
            bgr = np.zeros((320, 320, 3), dtype=np.uint8)
            bgr[:, :, 2] = 50
            return True, bgr

        def release(self) -> None:
            pass

    def flaky_capture_factory(url: str, proto: str):
        attempts["count"] += 1
        return FlakyStreamReader(attempts["count"])

    # GPU fails after 2 inferences -> triggers automatic fallback to CPU ONNX FP32!
    app = _build_test_app(
        tmp_path,
        gpu_factory=lambda prec: SyntheticDetector(f"ncnn-vulkan-{prec}", prec, fail_after=2),
        capture_factory=flaky_capture_factory,
    )

    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        # Reject public camera URL via API
        assert client.post(
            "/api/cameras", json={"name": "Bad", "url": "http://8.8.8.8/video", "protocol": "http_mjpeg"}, headers=h
        ).status_code == 400

        # Add LAN camera with credentials -> redacted in response
        c_resp = client.post(
            "/api/cameras",
            json={"name": "Entry Honor X9D", "url": "http://user:pw123@192.168.1.99:8080/video", "protocol": "http_mjpeg"},
            headers=h,
        )
        assert c_resp.status_code == 201
        cam = c_resp.json()["camera"]
        assert "pw123" not in cam["url"]
        assert "***@192.168.1.99:8080" in cam["url"]

        # Start live camera and wait for disconnect -> reconnect + GPU -> CPU fallback
        assert client.post(f"/api/cameras/{cam['id']}/start", headers=h).status_code == 200
        deadline = time.time() + 4.0
        st: dict[str, Any] = {}
        while time.time() < deadline:
            st = client.get("/api/camera/status").json()
            if st["reconnect_count"] >= 1 and st["frames_processed"] >= 4 and st["fallback_active"]:
                break
            time.sleep(0.05)

        assert st["reconnect_count"] >= 1, f"Expected reconnect after drop, got: {st}"
        assert st["frames_processed"] >= 4, f"Expected frames after reconnect, got: {st}"
        assert st["fallback_active"] is True, f"Expected GPU->CPU fallback, got: {st}"
        assert st["actual_backend"] == "onnxruntime-cpu"
        assert "Simulated Vulkan device lost" in (st["fallback_reason"] or "")

        # Snapshot endpoint returns annotated JPEG & live status exposes latency stats
        assert st["processing_median_ms"] is not None
        assert st["processing_p95_ms"] is not None
        assert st["frame_resolution"] == "320x320"
        assert app.state.db.get_settings_dict()["detector_backend"] == BACKEND_CPU_ONNX
        snap = client.get("/api/camera/snapshot")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"

        assert client.post("/api/cameras/stop", headers=h).status_code == 200
