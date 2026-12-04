"""CPU-only unit tests for FAISS IndexFlatIP gallery, Unknown vs No face, causal tracking, and landmark stability."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from scrfd_edge.align import ARCFACE_DST_112
from scrfd_edge.decoder import Detection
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
from scrfd_edge.tracking import CausalFaceTracker, compute_similarity_landmark_instability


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


class TestCausalTrackingAndLandmarkStability:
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
