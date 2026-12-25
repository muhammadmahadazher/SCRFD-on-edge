"""Targeted regression tests for Phase 1 landmark-aware adaptive detection and Phase 2 quality-aware enrollment."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from scrfd_edge.decoder import Detection
from scrfd_edge.embedder import EMBED_DIM
from scrfd_edge.enrollment_quality import (
    assess_enrollment_sample,
    estimate_five_point_pose,
    select_quality_diverse_samples,
)
from scrfd_edge.tracking import compute_similarity_landmark_instability
from scrfd_edge.webapp.pipeline import (
    BoundedRetryController,
    PerTrackTemporalMemory,
    PipelineSettings,
    RecognitionPipeline,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_phase5_webapp import (  # noqa: E402
    SyntheticDetector,
    SyntheticEmbedder,
    _build_test_app,
    _login,
    _make_colored_jpeg,
)


def _det(x1: float, y1: float, x2: float, y2: float, score: float = 0.85, kps: np.ndarray | None = None) -> Detection:
    if kps is None:
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        w, h = x2 - x1, y2 - y1
        kps = np.array(
            [
                [cx - 0.22 * w, cy - 0.14 * h],
                [cx + 0.22 * w, cy - 0.14 * h],
                [cx, cy + 0.04 * h],
                [cx - 0.18 * w, cy + 0.24 * h],
                [cx + 0.18 * w, cy + 0.24 * h],
            ],
            dtype=np.float32,
        )
    return Detection(bbox=np.array([x1, y1, x2, y2], dtype=np.float32), score=float(score), landmarks=kps.astype(np.float32))


# ---------------------------------------------------------------------------
# Phase 1: Landmark instability, causality, no double-advancement, ambiguity, budget
# ---------------------------------------------------------------------------
def test_landmark_instability_similarity_invariance_and_jitter_sensitivity() -> None:
    base = np.array([[100, 100], [160, 100], [130, 130], [108, 162], [152, 162]], dtype=np.float64)
    # Apply pure translation + 27 deg rotation + 1.35x scale
    theta = np.deg2rad(27.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = (1.35 * (base @ rot.T)) + np.array([42.0, -19.0])
    assert compute_similarity_landmark_instability(base, transformed) < 1e-6

    # Non-rigid landmark jitter (e.g. eye/mouth localization drift) must yield clear positive instability
    jittered = base.copy()
    jittered[0] += np.array([6.0, -5.0])
    jittered[2] += np.array([-4.0, 7.0])
    instab = compute_similarity_landmark_instability(base, jittered)
    assert instab > 0.05


def test_provisional_peek_is_read_only_and_prevents_double_tracker_advancement() -> None:
    mem = PerTrackTemporalMemory()
    d0 = _det(100, 100, 220, 240, score=0.88)
    ids0 = mem.step([d0])
    assert mem.frame_idx == 1
    assert ids0[0][0] == 1

    # Peek multiple times before retry decision: frame_idx and track state MUST NOT mutate
    d1_jitter = _det(102, 101, 222, 241, score=0.72, kps=d0.landmarks + np.array([[8, -5], [0, 0], [-4, 6], [0, 0], [2, -3]], dtype=np.float32))
    p1 = mem.peek_landmark_instability([d1_jitter])
    p2 = mem.peek_landmark_instability([d1_jitter])
    assert mem.frame_idx == 1, "peek_landmark_instability must never advance frame_idx"
    assert p1[0][0] == 1 and p1[0][1] is not None and p1[0][1] > 0.05 and p1[0][2] is False
    assert p2[0][1] == pytest.approx(p1[0][1])

    # Now advance actual tracker ONCE on final detection
    ids1 = mem.step([d1_jitter])
    assert mem.frame_idx == 2
    assert ids1[0][0] == 1


def test_ambiguous_crossing_reacquisition_and_degenerate_landmarks_are_safe() -> None:
    mem = PerTrackTemporalMemory()
    left = _det(100, 100, 200, 220)
    right = _det(260, 100, 360, 220)
    mem.step([left, right])  # frame 0

    # Frame 1: two faces overlap/cross -> must be flagged ambiguous with instability=None
    c1 = _det(170, 100, 270, 220)
    c2 = _det(190, 102, 290, 222)
    peek_cross = mem.peek_landmark_instability([c1, c2])
    assert all(amb is True and inst is None for (_tid, inst, amb) in peek_cross)

    # Frame 1 actual: empty frame (lost) -> Frame 2 reacquisition across gap=2 -> instability must be None
    mem.step([])
    peek_reacq = mem.peek_landmark_instability([left])
    assert peek_reacq[0][0] == 1 and peek_reacq[0][1] is None and peek_reacq[0][2] is False

    # Degenerate landmarks (NaN / zero inter-ocular) must safely return None instead of crashing
    mem2 = PerTrackTemporalMemory()
    mem2.step([left])
    bad_kps = np.full((5, 2), np.nan, dtype=np.float32)
    peek_bad = mem2.peek_landmark_instability([_det(100, 100, 200, 220, kps=bad_kps)])
    assert peek_bad[0][1] is None


def test_causal_no_future_leakage_and_retry_budget_enforcement() -> None:
    ctrl = BoundedRetryController(
        window_frames=20,
        max_retries_per_window=3,
        min_gap_frames=2,
        enable_landmark_instability=True,
        instability_thresh=0.06,
        use_min_face_conf=True,
    )
    thumb = np.full((36, 64), 120, dtype=np.uint8)
    high_conf_det = [_det(100, 100, 220, 240, score=0.88)]

    reasons: list[str | None] = []
    for fidx in range(40):
        # Supply high landmark instability on every frame to stress budget cap!
        r = ctrl.evaluate(
            high_conf_det,
            raw_max_score=0.88,
            conf_thresh=0.45,
            uncertain_thresh=0.50,
            mean_luma=120.0,
            thumb=thumb,
            max_landmark_instability=0.14,
        )
        ctrl.observe_final_detections(high_conf_det)
        reasons.append(r)

    triggered_indices = [i for i, r in enumerate(reasons) if r is not None]
    assert all(r == "landmark_instability" for r in reasons if r is not None)
    # Sliding window of 20 frames must NEVER contain more than 3 retries (<=15% budget)
    for start in range(21):
        in_win = [i for i in triggered_indices if start <= i < start + 20]
        assert len(in_win) <= 3
    # Minimum gap between consecutive retries >= 2 frames
    for a, b in zip(triggered_indices, triggered_indices[1:]):
        assert (b - a) >= 2

    # Strict causality check: prefix [0..19] produces identical decisions regardless of frames [20..39]
    ctrl_short = BoundedRetryController(
        window_frames=20,
        max_retries_per_window=3,
        min_gap_frames=2,
        enable_landmark_instability=True,
        instability_thresh=0.06,
        use_min_face_conf=True,
    )
    short_reasons = []
    for _ in range(20):
        r = ctrl_short.evaluate(
            high_conf_det,
            raw_max_score=0.88,
            conf_thresh=0.45,
            uncertain_thresh=0.50,
            mean_luma=120.0,
            thumb=thumb,
            max_landmark_instability=0.14,
        )
        ctrl_short.observe_final_detections(high_conf_det)
        short_reasons.append(r)
    assert short_reasons == reasons[:20]


def test_pipeline_analyze_frame_advances_tracker_once_even_on_landmark_retry(tmp_path: Path) -> None:
    """Ensure analyze_frame advances PerTrackTemporalMemory exactly once whether 2.5G retry runs or not."""
    from scrfd_edge.webapp.pipeline import BACKEND_CPU_ONNX, FallbackDetectorManager

    sec_calls = {"n": 0}

    from test_phase5_webapp import _make_raw_outputs_for_faces

    class _CountingSecondary(SyntheticDetector):
        def infer_raw(self, rgb_uint8, nchw_float32):
            sec_calls["n"] += 1
            return _make_raw_outputs_for_faces([(200.0, 200.0, 80.0, 90.0, 0.96)])

    class _EmptyGallery:
        version = 1

        class _M:
            outcome = "unknown"
            label = "Unknown"
            person_id = None
            score = 0.0

        def query(self, emb, threshold=0.45):
            return self._M()

    dm = FallbackDetectorManager(
        onnx_det_path=tmp_path / "m.onnx",
        ncnn_param_path=tmp_path / "m.param",
        ncnn_bin_path=tmp_path / "m.bin",
        preferred_backend=BACKEND_CPU_ONNX,
        input_size="640x640",
        cpu_factory=lambda: SyntheticDetector(),
        secondary_factory=lambda: _CountingSecondary(),
    )
    pipe = RecognitionPipeline(detector_manager=dm, embedder=SyntheticEmbedder(), gallery_store=_EmptyGallery())
    tracker = PerTrackTemporalMemory()
    ctrl = BoundedRetryController(
        window_frames=10,
        max_retries_per_window=2,
        min_gap_frames=1,
        enable_landmark_instability=True,
        instability_thresh=0.0,  # force landmark trigger on frame 1
    )
    settings = PipelineSettings(enable_bounded_retry=True, det_conf_thresh=0.45, uncertain_det_thresh=0.50)

    bgr = np.zeros((320, 320, 3), dtype=np.uint8)
    bgr[:, :, 2] = 50  # 1 face

    pipe.analyze_frame(bgr, settings, tracker=tracker, live_embed_cadence=1, retry_controller=ctrl)
    assert tracker.frame_idx == 1
    r2 = pipe.analyze_frame(bgr, settings, tracker=tracker, live_embed_cadence=1, retry_controller=ctrl)
    assert tracker.frame_idx == 2, "Tracker must advance exactly once even when secondary detector runs"
    assert r2.retry_attempted is True
    assert r2.retry_reason == "landmark_instability"
    assert sec_calls["n"] == 1


# ---------------------------------------------------------------------------
# Phase 2: Enrollment quality assessment, duplicate handling & gallery compatibility
# ---------------------------------------------------------------------------
def _make_textured_face_crop(brightness: int = 140, blur_ksize: int = 0) -> np.ndarray:
    rng = np.random.default_rng(42)
    grad = np.linspace(-35, 35, 112, dtype=np.int16)[None, :, None]
    img = np.clip(np.full((112, 112, 3), brightness, dtype=np.int16) + grad, 0, 255).astype(np.uint8)
    # Add realistic facial-scale edges (eyes, nose, mouth, texture) so Laplacian sharpness & contrast are realistic
    cv2.rectangle(img, (20, 30), (46, 48), (max(0, brightness - 110),) * 3, -1)
    cv2.rectangle(img, (66, 30), (92, 48), (max(0, brightness - 110),) * 3, -1)
    cv2.line(img, (56, 44), (56, 74), (max(0, brightness - 85),) * 3, 2)
    cv2.ellipse(img, (56, 86), (20, 7), 0, 0, 180, (max(0, brightness - 95),) * 3, 2)
    noise = rng.integers(-16, 17, size=img.shape)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if blur_ksize >= 3:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    return img


def test_enrollment_quality_signals_and_duplicate_feedback() -> None:
    good_crop = _make_textured_face_crop(brightness=140, blur_ksize=0)
    good_det = _det(100, 100, 240, 260, score=0.90)
    e1 = np.zeros(EMBED_DIM, dtype=np.float32)
    e1[0] = 1.0

    # 1. Clean sharp well-lit frontal sample -> Good sample
    rep_good = assess_enrollment_sample(good_crop, good_det, good_crop, e1)
    assert rep_good.status == "good"
    assert "Good sample" in rep_good.headline
    assert rep_good.warnings == []

    # 2. Small face -> Move closer warning
    small_det = _det(100, 100, 140, 142, score=0.88)
    rep_small = assess_enrollment_sample(good_crop, small_det, good_crop, e1)
    assert rep_small.status == "warning"
    assert "small_face" in rep_small.warnings
    assert "Move closer" in rep_small.headline

    # 3. Dim lighting -> Improve lighting warning
    dim_crop = _make_textured_face_crop(brightness=26, blur_ksize=0)
    rep_dim = assess_enrollment_sample(dim_crop, good_det, dim_crop, e1)
    assert rep_dim.status == "warning"
    assert "poor_lighting_dark" in rep_dim.warnings
    assert "Improve lighting" in rep_dim.headline

    # 4. Blurry face -> Face too blurry warning
    blur_crop = _make_textured_face_crop(brightness=140, blur_ksize=15)
    rep_blur = assess_enrollment_sample(blur_crop, good_det, blur_crop, e1)
    assert rep_blur.status == "warning"
    assert "blurry" in rep_blur.warnings

    # 5. Redundant / duplicate embedding -> Similar sample already registered warning
    rep_dup = assess_enrollment_sample(good_crop, good_det, good_crop, e1, existing_embeddings=[e1])
    assert rep_dup.is_redundant is True
    assert "redundant_sample" in rep_dup.warnings
    assert "Similar sample already registered" in rep_dup.headline

    # 6. Diverse embedding (different angle) -> Good sample + helpful variety
    e2 = np.zeros(EMBED_DIM, dtype=np.float32)
    e2[0] = 0.78
    e2[1] = float(np.sqrt(1.0 - 0.78**2))
    rep_div = assess_enrollment_sample(good_crop, good_det, good_crop, e2, existing_embeddings=[e1])
    assert rep_div.status == "good"
    assert rep_div.is_redundant is False
    assert "variety" in rep_div.headline

    # 7. Quality-diverse selector prefers sharp diverse candidates over blurry duplicates
    e3 = np.zeros(EMBED_DIM, dtype=np.float32)
    e3[0] = 0.70
    e3[2] = float(np.sqrt(1.0 - 0.70**2))
    pool = [
        (rep_blur, e1),
        (rep_good, e1),
        (rep_good, e1),  # duplicate of index 1
        (rep_div, e2),
        (rep_good, e3),
    ]
    sel, stats = select_quality_diverse_samples(pool, k=3)
    assert len(sel) == 3
    assert 0 not in sel  # skipped blurry
    assert stats["skipped_redundant"] >= 1


def test_enroll_preview_returns_quality_and_preserves_existing_gallery(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    alice_png = _make_colored_jpeg(50)

    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        # First preview returns quality object and still stages borderline sample without blocking
        p1 = client.post("/api/enroll/preview", files={"file": ("a1.png", alice_png, "image/png")}, headers=h)
        assert p1.status_code == 200
        b1 = p1.json()
        assert "quality" in b1
        assert b1["quality"]["status"] in ("good", "warning")
        tok1 = b1["sample_token"]

        # Second identical staged preview detects redundancy cleanly via staged_tokens
        p2 = client.post(
            "/api/enroll/preview",
            files={"file": ("a2.png", alice_png, "image/png")},
            data={"staged_tokens": [tok1]},
            headers=h,
        )
        assert p2.status_code == 200
        assert p2.json()["quality"]["is_redundant"] is True
        assert "redundant_sample" in p2.json()["quality"]["warnings"]

        # Saving person with existing sample still succeeds (non-blocking warnings!) and matches in gallery
        pid = client.post("/api/people", json={"name": "Alice"}, headers=h).json()["person"]["id"]
        save = client.post(f"/api/people/{pid}/samples", data={"sample_tokens": [tok1]}, headers=h)
        assert save.status_code == 201
        assert save.json()["gallery_embeddings"] == 1

        # Previewing against existing person_id also detects duplicate against already-saved DB embedding!
        p3 = client.post(
            "/api/enroll/preview",
            files={"file": ("a3.png", alice_png, "image/png")},
            data={"person_id": str(pid)},
            headers=h,
        )
        assert p3.status_code == 200
        assert p3.json()["quality"]["is_redundant"] is True


def test_smart_enrollment_select_best_endpoint_and_discard_unselected(tmp_path: Path) -> None:
    """Smart Enrollment uses select_quality_diverse_samples, saves only confirmed picks, and discards rejected tokens."""
    from scrfd_edge.enrollment_quality import select_and_explain_samples

    # Verify select_and_explain_samples matches select_quality_diverse_samples indices identically
    good_crop = _make_textured_face_crop(brightness=140, blur_ksize=0)
    blur_crop = _make_textured_face_crop(brightness=140, blur_ksize=15)
    det = _det(100, 100, 240, 260, score=0.90)
    e1 = np.zeros(EMBED_DIM, dtype=np.float32); e1[0] = 1.0
    e2 = np.zeros(EMBED_DIM, dtype=np.float32); e2[1] = 1.0
    e3 = np.zeros(EMBED_DIM, dtype=np.float32); e3[2] = 1.0
    r_good = assess_enrollment_sample(good_crop, det, good_crop, e1)
    r_blur = assess_enrollment_sample(blur_crop, det, blur_crop, e1)
    cands = [(r_blur, e1), (r_good, e1), (r_good, e1), (r_good, e2), (r_good, e3)]
    sel_direct, _ = select_quality_diverse_samples(cands, k=3)
    sel_wrapped, decs, _ = select_and_explain_samples(cands, k=3)
    assert sel_wrapped == sel_direct
    assert len(decs) == 5
    assert sum(1 for d in decs if d["selected"]) == 3
    assert all(isinstance(d["reason"], str) and d["reason"] for d in decs)

    app = _build_test_app(tmp_path)
    # Stage 5 candidate images (distinct & duplicate colors for SyntheticEmbedder)
    imgs = [_make_colored_jpeg(v) for v in (40, 40, 65, 90, 120)]

    with TestClient(app) as client:
        csrf = _login(client, "admin", "AdminPass123!")
        h = {"X-CSRF-Token": csrf}

        tokens: list[str] = []
        for idx, raw in enumerate(imgs):
            resp = client.post(
                "/api/enroll/preview",
                files={"file": (f"cand_{idx}.png", raw, "image/png")},
                data={"staged_tokens": tokens},
                headers=h,
            )
            assert resp.status_code == 200
            tokens.append(resp.json()["sample_token"])

        sel_resp = client.post(
            "/api/enroll/select-best",
            json={"sample_tokens": tokens, "k": 3},
            headers=h,
        )
        assert sel_resp.status_code == 200
        body = sel_resp.json()
        assert body["k"] == 3
        assert body["candidate_count"] == 5
        assert len(body["selected_tokens"]) == 3
        assert len(body["unselected_tokens"]) == 2
        assert len(body["decisions"]) == 5
        assert all(d["reason"] for d in body["decisions"])

        # Save ONLY confirmed selected tokens and discard unselected tokens
        pid = client.post("/api/people", json={"name": "SmartAlice"}, headers=h).json()["person"]["id"]
        save = client.post(
            f"/api/people/{pid}/samples",
            data={
                "sample_tokens": body["selected_tokens"],
                "discard_tokens": body["unselected_tokens"],
            },
            headers=h,
        )
        assert save.status_code == 201
        assert len(save.json()["added_samples"]) == 3
        assert save.json()["gallery_embeddings"] == 3

        # Confirm only 3 sample JPEGs were persisted on disk (rejected candidates never written!)
        person_dir = tmp_path / "data" / "enrollment" / f"person_{pid}"
        assert len(list(person_dir.glob("*.jpg"))) == 3

        # Discarded tokens must no longer be usable
        reuse = client.post(
            "/api/enroll/select-best",
            json={"sample_tokens": body["unselected_tokens"], "k": 1},
            headers=h,
        )
        assert reuse.status_code == 400


def test_smart_enrollment_enforces_session_ownership_and_role(tmp_path: Path) -> None:
    """Staged tokens are strictly scoped to the owning admin session; operators and other admins cannot hijack them."""
    app = _build_test_app(tmp_path)
    img = _make_colored_jpeg(55)

    with TestClient(app) as client:
        csrf_admin1 = _login(client, "admin", "AdminPass123!")
        h1 = {"X-CSRF-Token": csrf_admin1}
        # Create second admin and an operator
        r_a2 = client.post(
            "/api/users",
            json={"username": "admin2", "password": "Admin2Pass123!", "role": "admin"},
            headers=h1,
        )
        assert r_a2.status_code == 201
        r_op = client.post(
            "/api/users",
            json={"username": "op_smart", "password": "OperatorPass123!", "role": "operator"},
            headers=h1,
        )
        assert r_op.status_code == 201

        tok = client.post("/api/enroll/preview", files={"file": ("a.png", img, "image/png")}, headers=h1).json()["sample_token"]

        # Same admin logging into a SEPARATE session must NOT be able to reuse session 1's staged token
        client.cookies.clear()
        csrf_admin1_sess2 = _login(client, "admin", "AdminPass123!")
        same_user_other_sess = client.post(
            "/api/enroll/select-best",
            json={"sample_tokens": [tok], "k": 1},
            headers={"X-CSRF-Token": csrf_admin1_sess2},
        )
        assert same_user_other_sess.status_code == 400
        pid_tmp = client.post(
            "/api/people",
            json={"name": "SessionCheck"},
            headers={"X-CSRF-Token": csrf_admin1_sess2},
        ).json()["person"]["id"]
        save_other_sess = client.post(
            f"/api/people/{pid_tmp}/samples",
            data={"sample_tokens": [tok]},
            headers={"X-CSRF-Token": csrf_admin1_sess2},
        )
        assert save_other_sess.status_code == 400

        # Log in as admin2 -> must NOT be able to access admin1's staged token
        csrf_admin2 = _login(client, "admin2", "Admin2Pass123!")
        cross = client.post(
            "/api/enroll/select-best",
            json={"sample_tokens": [tok], "k": 1},
            headers={"X-CSRF-Token": csrf_admin2},
        )
        assert cross.status_code == 400

        # Log in as operator -> must receive 403 Forbidden
        csrf_op = _login(client, "op_smart", "OperatorPass123!")
        forbid = client.post(
            "/api/enroll/select-best",
            json={"sample_tokens": [tok], "k": 1},
            headers={"X-CSRF-Token": csrf_op},
        )
        assert forbid.status_code == 403
