"""CPU-only unit tests for Phase 4: FAISS IndexFlatIP gallery, Unknown vs No face, and adaptive retries."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from scrfd_edge.adaptive import (
    MODE_ALWAYS_FP16,
    MODE_ALWAYS_INT8,
    MODE_INT8_CONF_LANDMARK_RETRY,
    MODE_INT8_CONF_RETRY,
    CausalFaceTracker,
    RetryPolicyConfig,
    calibrate_matched_retry_thresholds,
    compute_similarity_landmark_instability,
    evaluate_retry_decision,
    run_adaptive_video,
)
from scrfd_edge.align import ARCFACE_DST_112
from scrfd_edge.decoder import DEFAULT_NUM_ANCHORS, DEFAULT_STRIDES, Detection, generate_anchor_centers
from scrfd_edge.embedder import EMBED_DIM, l2_normalize
from scrfd_edge.gallery import (
    LABEL_NO_FACE,
    LABEL_UNKNOWN,
    OUTCOME_MATCH,
    OUTCOME_NO_FACE,
    OUTCOME_UNKNOWN,
    FaissFaceGallery,
    no_face_match,
)
from scrfd_edge.video import VideoSegment


def _make_empty_outputs() -> list[np.ndarray]:
    scores, bboxes, kps = [], [], []
    for s in DEFAULT_STRIDES:
        n = (640 // s) * (640 // s) * DEFAULT_NUM_ANCHORS
        scores.append(np.zeros((n, 1), dtype=np.float32))
        bboxes.append(np.zeros((n, 4), dtype=np.float32))
        kps.append(np.zeros((n, 10), dtype=np.float32))
    return scores + bboxes + kps


def _inject_face(
    raw: list[np.ndarray],
    stride_idx: int,
    anchor_idx: int,
    score: float,
    box_xyxy: tuple[float, float, float, float],
    kps_5x2: np.ndarray,
) -> None:
    stride = DEFAULT_STRIDES[stride_idx]
    centers = generate_anchor_centers((640, 640), stride=stride, num_anchors=DEFAULT_NUM_ANCHORS)
    cx, cy = centers[anchor_idx]
    x1, y1, x2, y2 = box_xyxy
    raw[stride_idx][anchor_idx, 0] = score
    raw[3 + stride_idx][anchor_idx, :] = np.array(
        [(cx - x1) / stride, (cy - y1) / stride, (x2 - cx) / stride, (y2 - cy) / stride],
        dtype=np.float32,
    )
    raw[6 + stride_idx][anchor_idx, :] = ((kps_5x2 - np.array([cx, cy], dtype=np.float32)) / stride).reshape(10)


class TestFaissFaceGallery:
    def test_match_above_threshold_and_unknown_below_threshold(self) -> None:
        rng = np.random.default_rng(42)
        emb_alice = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))
        emb_bob = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))
        emb_stranger = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))

        gallery = FaissFaceGallery(dim=EMBED_DIM)
        assert gallery.size == 0
        # Empty gallery returns Unknown (not No face)
        empty_res = gallery.query(emb_alice, threshold=0.45)
        assert empty_res.outcome == OUTCOME_UNKNOWN
        assert empty_res.label == LABEL_UNKNOWN
        assert empty_res.score is None

        gallery.add("alice", emb_alice * 5.0)  # deliberately unnormalized input
        gallery.add("bob", emb_bob)
        assert gallery.size == 2
        assert gallery.unique_identities == ["alice", "bob"]

        # Perturbed alice query matches alice above threshold
        query_alice = l2_normalize(emb_alice + rng.normal(0.0, 0.01, size=EMBED_DIM).astype(np.float32))
        res_match = gallery.query(query_alice, threshold=0.5)
        assert res_match.outcome == OUTCOME_MATCH
        assert res_match.label == "alice"
        assert res_match.score is not None and res_match.score > 0.9

        # Unenrolled stranger falls below threshold -> Unknown
        res_unknown = gallery.query(emb_stranger, threshold=0.5)
        assert res_unknown.outcome == OUTCOME_UNKNOWN
        assert res_unknown.label == LABEL_UNKNOWN
        assert res_unknown.score is not None and res_unknown.score < 0.5

        # Explicit No face outcome is distinct from Unknown
        nf = no_face_match()
        assert nf.outcome == OUTCOME_NO_FACE
        assert nf.label == LABEL_NO_FACE
        assert nf.score is None

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(99)
        emb1 = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))
        emb2 = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))

        g = FaissFaceGallery(dim=EMBED_DIM)
        g.add_batch(["person_a", "person_b"], np.stack([emb1, emb2], axis=0))
        g_dir = tmp_path / "local_gallery"
        g.save(g_dir)

        loaded = FaissFaceGallery.load(g_dir)
        assert loaded.size == 2
        assert loaded.labels == ["person_a", "person_b"]
        res = loaded.query(emb2, threshold=0.8)
        assert res.outcome == OUTCOME_MATCH
        assert res.label == "person_b"
        assert res.score == pytest.approx(1.0, abs=1e-5)


class TestLandmarkStabilityAndRetryDecisions:
    def test_similarity_instability_invariant_to_translation_rotation_and_scale(self) -> None:
        base = ARCFACE_DST_112.copy() + np.array([150.0, 120.0], dtype=np.float32)
        angle = math.radians(23.5)
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float32)
        transformed = (base * 1.85) @ rot.T + np.array([42.0, -17.0], dtype=np.float32)

        instability_clean = compute_similarity_landmark_instability(base, transformed)
        assert instability_clean < 1e-5

        # Adding non-rigid jitter to one landmark produces clearly positive instability
        jittered = transformed.copy()
        jittered[2] += np.array([6.0, -4.0], dtype=np.float32)
        instability_jitter = compute_similarity_landmark_instability(base, jittered)
        assert instability_jitter > 0.03

    def test_retry_decisions_reasons_and_budget_cap(self) -> None:
        base_kps = ARCFACE_DST_112.copy() * 2.0 + np.array([100.0, 80.0], dtype=np.float32)
        jittered_kps = base_kps.copy()
        jittered_kps[0, 0] += 8.0
        jittered_kps[2, 1] -= 6.0

        det_high_conf = Detection(bbox=np.array([80, 60, 260, 280], dtype=np.float32), score=0.90, landmarks=jittered_kps)
        det_low_conf = Detection(bbox=np.array([80, 60, 260, 280], dtype=np.float32), score=0.65, landmarks=jittered_kps)

        # Always INT8 never retries
        d_i8 = evaluate_retry_decision(RetryPolicyConfig(MODE_ALWAYS_INT8), [det_low_conf], base_kps, 0, None)
        assert d_i8.should_retry is False and d_i8.reason == "none"

        # Confidence-only triggers on low confidence, ignores landmark jitter when high confidence
        p_conf = RetryPolicyConfig(MODE_INT8_CONF_RETRY, conf_retry_thresh=0.75)
        assert evaluate_retry_decision(p_conf, [det_high_conf], base_kps, 0, None).should_retry is False
        d_low = evaluate_retry_decision(p_conf, [det_low_conf], base_kps, 0, None)
        assert d_low.should_retry is True and d_low.reason == "low_confidence"

        # Confidence + landmark triggers on landmark jitter even with high confidence
        p_combo = RetryPolicyConfig(
            MODE_INT8_CONF_LANDMARK_RETRY, conf_retry_thresh=0.75, landmark_instability_thresh=0.02
        )
        d_lm = evaluate_retry_decision(p_combo, [det_high_conf], base_kps, 0, None)
        assert d_lm.should_retry is True and d_lm.reason == "landmark_instability"

        # Combined trigger logs both reasons
        d_both = evaluate_retry_decision(p_combo, [det_low_conf], base_kps, 0, None)
        assert d_both.should_retry is True and d_both.reason == "low_confidence+landmark_instability"

        # Retry budget cap suppresses excess retries and records capped reason
        d_cap = evaluate_retry_decision(p_combo, [det_low_conf], base_kps, retries_used=5, max_retry_budget=5)
        assert d_cap.should_retry is False
        assert d_cap.capped is True
        assert d_cap.reason == "capped:low_confidence+landmark_instability"

    def test_causal_tracker_only_uses_past_frames(self) -> None:
        tracker = CausalFaceTracker(iou_threshold=0.3, max_missed_frames=2)
        k0 = ARCFACE_DST_112.copy() + 100.0
        d0 = Detection(bbox=np.array([100, 100, 220, 240], dtype=np.float32), score=0.9, landmarks=k0)
        assert tracker.match_previous([d0], frame_idx=0) == [(None, None)]
        ids0 = tracker.update([d0], frame_idx=0)
        assert ids0 == [1]

        d1 = Detection(bbox=np.array([104, 102, 224, 242], dtype=np.float32), score=0.88, landmarks=k0 + 4.0)
        m1 = tracker.match_previous([d1], frame_idx=1)
        assert m1[0][0] == 1
        np.testing.assert_allclose(m1[0][1], k0)

        # Expires after > max_missed_frames
        assert tracker.match_previous([d1], frame_idx=5) == [(None, None)]

    def test_calibrate_matched_retry_thresholds(self) -> None:
        scores = [0.60, 0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92]
        instabs = [None, 0.005, 0.004, 0.006, 0.050, 0.003, 0.040, 0.002, 0.001, 0.002]
        cal = calibrate_matched_retry_thresholds(scores, instabs, target_retry_rate=0.20, conf_share=0.5)
        assert cal["conf_only"]["tuning_retry_rate"] == pytest.approx(0.20)
        assert cal["conf_plus_landmark"]["tuning_retry_rate"] == pytest.approx(0.20)


class TestAdaptiveVideoFourModes:
    def test_four_modes_single_embedder_call_and_outcomes(self, tmp_path: Path) -> None:
        # Synthetic 9-frame video:
        # 0..2: enrolled alice (brightness 200; frame 1 has low INT8 score, frame 2 has INT8 landmark jitter)
        # 3..5: unenrolled stranger (brightness 100)
        # 6..8: no_face (brightness 10)
        vid_path = tmp_path / "eval.mp4"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 240))
        assert writer.isOpened()
        for i in range(9):
            val = 200 if i < 3 else (100 if i < 6 else 10)
            writer.write(np.full((240, 320, 3), val, dtype=np.uint8))
        writer.release()

        rng = np.random.default_rng(123)
        emb_alice = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))
        emb_bob = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))
        emb_stranger = l2_normalize(rng.standard_normal(EMBED_DIM).astype(np.float32))

        gallery = FaissFaceGallery(dim=EMBED_DIM)
        gallery.add("alice", emb_alice)
        gallery.add("bob", emb_bob)

        base_kps = ARCFACE_DST_112.copy() * 1.2 + np.array([180.0, 90.0], dtype=np.float32)
        jitter_kps = base_kps.copy()
        jitter_kps[2] += np.array([12.0, -8.0], dtype=np.float32)

        raw_good = _make_empty_outputs()
        _inject_face(raw_good, 1, 200, 0.90, (160, 70, 330, 260), base_kps)
        raw_low_conf = _make_empty_outputs()
        _inject_face(raw_low_conf, 1, 200, 0.65, (160, 70, 330, 260), base_kps)
        raw_jitter = _make_empty_outputs()
        _inject_face(raw_jitter, 1, 200, 0.89, (160, 70, 330, 260), jitter_kps)
        raw_empty = _make_empty_outputs()

        class MockDetector:
            def __init__(self, precision: str) -> None:
                self.precision = precision
                self.backend_name = f"mock-{precision}"
                self.seen_bright = 0

            def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
                mean_px = float(rgb_uint8[:240, :320].mean())
                if mean_px < 30.0:
                    return raw_empty
                if self.precision == "fp16":
                    return raw_good
                # INT8 returns low conf on 2nd enrolled frame and landmark jitter on 3rd
                if mean_px > 150.0:
                    self.seen_bright += 1
                    if self.seen_bright == 2:
                        return raw_low_conf
                    if self.seen_bright == 3:
                        return raw_jitter
                return raw_good

            def close(self) -> None:
                pass

        class MockEmbedder:
            input_size = (112, 112)
            embedding_dim = EMBED_DIM

            def __init__(self) -> None:
                self.calls = 0

            def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
                self.calls += 1
                return emb_alice if float(aligned_bgr.mean()) > 150.0 else emb_stranger

            def close(self) -> None:
                pass

        segments = [
            VideoSegment("alice_seg", 0, 2),
            VideoSegment("stranger_seg", 3, 5),
            VideoSegment("no_face", 6, 8),
        ]

        results = {}
        for mode in (MODE_ALWAYS_INT8, MODE_ALWAYS_FP16, MODE_INT8_CONF_RETRY, MODE_INT8_CONF_LANDMARK_RETRY):
            emb = MockEmbedder()
            res = run_adaptive_video(
                video_path=vid_path,
                policy=RetryPolicyConfig(
                    mode=mode,
                    conf_retry_thresh=0.75,
                    landmark_instability_thresh=0.05,
                ),
                det_int8=MockDetector("int8"),
                det_fp16=MockDetector("fp16"),
                embedder=emb,
                gallery=gallery,
                match_threshold=0.50,
                warmup=0,
                segments=segments,
                ground_truth_by_segment={"alice_seg": "alice"},
                unenrolled_segments=("stranger_seg",),
                no_face_segments=("no_face",),
            )
            results[mode] = res
            # Single embedder invocation per face frame (6 face frames, 0 on 3 no_face frames),
            # even when FP16 retries executed!
            assert res["embedder_invocations"] == 6
            assert emb.calls == 6
            assert res["outcomes"] == {OUTCOME_MATCH: 3, OUTCOME_UNKNOWN: 3, OUTCOME_NO_FACE: 3}
            assert res["evaluation"]["correct_rank1_identifications"] == 3
            assert res["evaluation"]["false_identifications_unenrolled"] == 0
            assert res["evaluation"]["no_face_outcomes_correct"] == 3
            assert res["wall_clock_throughput"]["wall_clock_fps"] > 0.0
            assert "p95_ms" in res["stage_timings_ms"]["end_to_end_frame"]

        assert results[MODE_ALWAYS_INT8]["retries"]["executed"] == 0
        assert results[MODE_ALWAYS_FP16]["retries"]["executed"] == 0
        assert results[MODE_INT8_CONF_RETRY]["retries"]["executed"] == 1
        assert results[MODE_INT8_CONF_RETRY]["retries"]["reasons"] == {"low_confidence": 1}
        assert results[MODE_INT8_CONF_LANDMARK_RETRY]["retries"]["executed"] == 2
        assert results[MODE_INT8_CONF_LANDMARK_RETRY]["retries"]["reasons"] == {
            "low_confidence": 1,
            "landmark_instability": 1,
        }
