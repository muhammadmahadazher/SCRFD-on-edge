"""Unit and regression tests for up-to-50% occlusion robustness and benchmark evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_cofw as bc
import benchmark_occlusion as bo
import benchmark_widerface as bw
from scrfd_edge.decoder import Detection
from scrfd_edge.embedder import l2_normalize
from scrfd_edge.gallery import LABEL_UNKNOWN, OUTCOME_MATCH, OUTCOME_UNKNOWN
from scrfd_edge.webapp.pipeline import (
    BoundedRetryController,
    PerTrackTemporalMemory,
    _filter_track_continuity_dets,
    assess_embedding_quality,
)


def _make_det(x1: float, y1: float, x2: float, y2: float, score: float = 0.85) -> Detection:
    w = x2 - x1
    h = y2 - y1
    kps = np.asarray(
        [
            [x1 + 0.30 * w, y1 + 0.35 * h],
            [x1 + 0.70 * w, y1 + 0.35 * h],
            [x1 + 0.50 * w, y1 + 0.55 * h],
            [x1 + 0.35 * w, y1 + 0.78 * h],
            [x1 + 0.65 * w, y1 + 0.78 * h],
        ],
        dtype=np.float32,
    )
    return Detection(
        bbox=np.asarray([x1, y1, x2, y2], dtype=np.float32),
        score=float(score),
        landmarks=kps,
    )


def _sharp_crop() -> np.ndarray:
    img = np.full((112, 112, 3), 120, dtype=np.uint8)
    for x in range(10, 102, 8):
        cv2.line(img, (x, 10), (x, 102), (220, 220, 220), 2)
    for y in range(10, 102, 8):
        cv2.line(img, (10, y), (102, y), (40, 40, 40), 2)
    return img


@dataclass
class _StubMatch:
    outcome: str
    label: str
    person_id: int | None
    score: float


class _StubGallery:
    def __init__(self, target_vec: np.ndarray, person_id: int = 1, label: str = "Alice") -> None:
        self.target = l2_normalize(target_vec)
        self.person_id = person_id
        self.label = label
        self.version = 1

    def query(self, emb: np.ndarray, *, threshold: float = 0.45) -> _StubMatch:
        sim = float(np.dot(l2_normalize(emb), self.target))
        if sim >= threshold:
            return _StubMatch(outcome=OUTCOME_MATCH, label=self.label, person_id=self.person_id, score=sim)
        return _StubMatch(outcome=OUTCOME_UNKNOWN, label=LABEL_UNKNOWN, person_id=None, score=sim)


def test_box_area_coverage_all_placements_and_bands() -> None:
    ref = (300.0, 200.0, 420.0, 360.0)
    for bname, target_cov, lo, hi in bo.COVERAGE_BANDS:
        if target_cov == 0.0:
            rect = bo.make_occluder_rect(ref, target_cov=0.0, placement="lower_face", frame_idx=0, total_frames=60, img_w=1280, img_h=720)
            assert bo.compute_box_area_coverage(rect, ref) == 0.0
            continue
        for pl in bo.PLACEMENTS:
            for fidx in (0, 15, 30):
                rect = bo.make_occluder_rect(
                    ref,
                    target_cov=target_cov,
                    placement=pl,
                    frame_idx=fidx,
                    total_frames=60,
                    img_w=1280,
                    img_h=720,
                )
                cov = bo.compute_box_area_coverage(rect, ref)
                assert lo < cov <= hi, f"{bname} {pl} f{fidx}: cov={cov:.4f} outside ({lo}, {hi}]"
                assert cov == pytest.approx(target_cov, abs=1e-4)


def test_deterministic_occluded_clip_copy_start_vs_become() -> None:
    frames = [np.full((720, 1280, 3), 100, dtype=np.uint8) for _ in range(40)]
    gts = [[{"bbox": [400.0, 200.0, 520.0, 360.0], "enrolled": True, "expected_label": "Alice"}] for _ in range(40)]

    occ_a1, gts_a1 = bo.generate_occluded_clip_copy(
        frames, gts, band_name=">40-50%", target_cov=0.45, placement="eye_region", temporal_mode="start_occluded", clip_seed=42
    )
    occ_a2, _ = bo.generate_occluded_clip_copy(
        frames, gts, band_name=">40-50%", target_cov=0.45, placement="eye_region", temporal_mode="start_occluded", clip_seed=42
    )
    assert np.array_equal(occ_a1[0], occ_a2[0])
    assert gts_a1[0][0]["occluded_active"] is True
    assert gts_a1[0][0]["box_area_coverage"] == pytest.approx(0.45, abs=1e-3)

    occ_b, gts_b = bo.generate_occluded_clip_copy(
        frames, gts, band_name=">40-50%", target_cov=0.45, placement="lower_face", temporal_mode="become_occluded", clip_seed=42
    )
    # First 25 frames clean, occluded from frame 25 onward
    assert gts_b[0][0]["occluded_active"] is False
    assert gts_b[24][0]["occluded_active"] is False
    assert np.array_equal(occ_b[0], frames[0])
    assert gts_b[25][0]["occluded_active"] is True
    assert gts_b[25][0]["box_area_coverage"] == pytest.approx(0.45, abs=1e-3)


def test_track_continuity_filter_zero_false_boxes_and_recovers_active_track() -> None:
    cand_on_track = _make_det(102, 102, 202, 222, score=0.31)
    cand_background = _make_det(800, 400, 900, 520, score=0.36)
    cand_strong = _make_det(500, 100, 600, 220, score=0.60)
    active_tb = np.asarray([100, 100, 200, 220], dtype=np.float32)

    # Empty scene (no active tracks): only >= base_conf passes; zero sub-threshold false boxes
    kept_empty = _filter_track_continuity_dets(
        [cand_on_track, cand_background, cand_strong],
        active_track_boxes=[],
        base_conf=0.45,
        continuity_conf=0.28,
    )
    assert len(kept_empty) == 1
    assert kept_empty[0].score == pytest.approx(0.60)

    # Active track present: recovers cand_on_track (0.31) while STILL rejecting background (0.36)
    kept_active = _filter_track_continuity_dets(
        [cand_on_track, cand_background, cand_strong],
        active_track_boxes=[active_tb],
        base_conf=0.45,
        continuity_conf=0.28,
    )
    assert len(kept_active) == 2
    scores = sorted(round(d.score, 2) for d in kept_active)
    assert scores == [0.31, 0.60]


def test_track_aware_retry_fires_on_missing_second_face_and_caps_padded_crop() -> None:
    ctrl = BoundedRetryController(window_frames=10, max_retries_per_window=2, min_gap_frames=2)
    thumb = np.full((90, 160), 120, dtype=np.uint8)
    face1 = _make_det(100, 100, 200, 220, score=0.85)
    tb1 = np.asarray([100, 100, 200, 220], dtype=np.float32)
    tb2 = np.asarray([700, 100, 800, 220], dtype=np.float32)

    # Baseline (track_aware=False) misses the fact that face 2 disappeared when face 1 is confident
    r_base = ctrl.evaluate(
        [face1], 0.85, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=120.0, thumb=thumb,
        active_track_boxes=[tb1, tb2], track_aware=False,
    )
    assert r_base is None

    # Track-aware mode detects missing second active track immediately
    r_ta = ctrl.evaluate(
        [face1], 0.85, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=120.0, thumb=thumb,
        active_track_boxes=[tb1, tb2], track_aware=True,
    )
    assert r_ta == "missing_active_track"

    # Padded crop budget strictly enforces min_gap and max_per_window
    ctrl.reset()
    assert ctrl.allow_padded_crop(max_per_window=2, min_gap=2) is True
    assert ctrl.allow_padded_crop(max_per_window=2, min_gap=2) is False  # same frame_idx blocked by min_gap


def test_embedding_quality_and_occlusion_track_memory_safety_invariants() -> None:
    sharp = _sharp_crop()
    blurry = np.full((112, 112, 3), 120, dtype=np.uint8)
    good_det = _make_det(200, 150, 340, 330, score=0.82)
    weak_det = _make_det(200, 150, 340, 330, score=0.46)

    assert assess_embedding_quality(good_det, sharp, 0.02)[0] is True
    assert assess_embedding_quality(weak_det, sharp, 0.02) == (False, "low_det_score")
    assert assess_embedding_quality(good_det, sharp, 0.15) == (False, "high_landmark_instability")
    assert assess_embedding_quality(good_det, blurry, 0.02) == (False, "blurry_crop")

    # Prepare deterministic embeddings
    rng = np.random.default_rng(7)
    alice_vec = l2_normalize(rng.normal(size=512).astype(np.float32))
    orth_vec = rng.normal(size=512).astype(np.float32)
    orth_vec = l2_normalize(orth_vec - np.dot(orth_vec, alice_vec) * alice_vec)
    # Degraded occluded embedding (cosine ~ 0.25 with Alice -> below 0.45 match_thresh)
    occ_vec = l2_normalize(0.25 * alice_vec + np.sqrt(1.0 - 0.25**2) * orth_vec)
    gallery = _StubGallery(alice_vec, person_id=1, label="Alice")

    tracker = PerTrackTemporalMemory()
    # 1. Confirm Alice reliably across 2 unbroken frames
    for _ in range(2):
        [(tid, _, _, is_reacq, is_cross)] = tracker.step([good_det])
        assert not is_reacq and not is_cross
        out, lbl, pid, sc, fresh, note = tracker.resolve_occlusion_aware_identity(
            tid,
            fresh_embedding=alice_vec,
            fresh_outcome=OUTCOME_MATCH,
            fresh_label="Alice",
            fresh_person_id=1,
            fresh_score=0.95,
            is_reliable=True,
            is_crossing=is_cross,
            is_reacquired=is_reacq,
            gallery_version=1,
            gallery_store=gallery,
            match_thresh=0.45,
        )
        assert out == OUTCOME_MATCH and lbl == "Alice" and fresh is True
        tracker.update_fresh_identity(tid, outcome=out, label=lbl, person_id=pid, match_score=sc, gallery_version=1, count_as_fresh=fresh)

    prev_fresh_count = tracker._tracks[tid].fresh_confirmation_count
    assert prev_fresh_count == 2

    # 2a. Rolling unbroken-track embedding fusion matches Alice at exact same match_thresh
    [(tid, _, _, is_reacq, is_cross)] = tracker.step([weak_det])
    out_f, lbl_f, _, _, fresh_f, note_f = tracker.resolve_occlusion_aware_identity(
        tid,
        fresh_embedding=occ_vec,
        fresh_outcome=OUTCOME_UNKNOWN,
        fresh_label=LABEL_UNKNOWN,
        fresh_person_id=None,
        fresh_score=0.25,
        is_reliable=False,
        is_crossing=is_cross,
        is_reacquired=is_reacq,
        gallery_version=1,
        gallery_store=gallery,
        match_thresh=0.45,
    )
    assert out_f == OUTCOME_MATCH and lbl_f == "Alice" and note_f == "track_emb_fusion"

    # 2b. When rolling mean also falls below threshold, occlusion_hold withholds overwrite with counts_as_fresh=False
    tracker._tracks[tid].recent_embeddings.clear()
    [(tid, _, _, is_reacq, is_cross)] = tracker.step([weak_det])
    out, lbl, pid, sc, fresh, note = tracker.resolve_occlusion_aware_identity(
        tid,
        fresh_embedding=occ_vec,
        fresh_outcome=OUTCOME_UNKNOWN,
        fresh_label=LABEL_UNKNOWN,
        fresh_person_id=None,
        fresh_score=0.25,
        is_reliable=False,
        is_crossing=is_cross,
        is_reacquired=is_reacq,
        gallery_version=1,
        gallery_store=gallery,
        match_thresh=0.45,
    )
    assert out == OUTCOME_MATCH and lbl == "Alice" and fresh is False and note == "occlusion_hold"
    tracker.update_fresh_identity(tid, outcome=out, label=lbl, person_id=pid, match_score=sc, gallery_version=1, count_as_fresh=fresh)
    assert tracker._tracks[tid].fresh_confirmation_count == prev_fresh_count  # NOT counted as fresh evidence

    # 3. SAFETY: Gallery change immediately invalidates confirmed identity
    [(tid, _, _, is_reacq, is_cross)] = tracker.step([weak_det])
    out_g, lbl_g, _, _, fresh_g, _ = tracker.resolve_occlusion_aware_identity(
        tid,
        fresh_embedding=occ_vec,
        fresh_outcome=OUTCOME_UNKNOWN,
        fresh_label=LABEL_UNKNOWN,
        fresh_person_id=None,
        fresh_score=0.25,
        is_reliable=False,
        is_crossing=is_cross,
        is_reacquired=is_reacq,
        gallery_version=2,  # gallery changed!
        gallery_store=gallery,
        match_thresh=0.45,
    )
    assert out_g == OUTCOME_UNKNOWN and lbl_g == LABEL_UNKNOWN and fresh_g is True

    # 4. SAFETY: Re-confirm Alice, then test crossing with a second co-existing face -> IMMEDIATELY wipes!
    for _ in range(2):
        [(tid, _, _, is_reacq, is_cross)] = tracker.step([good_det])
        tracker.resolve_occlusion_aware_identity(
            tid, fresh_embedding=alice_vec, fresh_outcome=OUTCOME_MATCH, fresh_label="Alice",
            fresh_person_id=1, fresh_score=0.95, is_reliable=True, is_crossing=is_cross,
            is_reacquired=is_reacq, gallery_version=2, gallery_store=gallery, match_thresh=0.45,
        )
    assert tracker._tracks[tid].confirmed_person_id == 1

    crossing_det = _make_det(240, 155, 380, 335, score=0.80)
    res_cross = tracker.step([good_det, crossing_det])
    assert res_cross[0][4] is True  # is_crossing
    assert tracker._tracks[res_cross[0][0]].confirmed_person_id is None

    # 5. SAFETY: Reacquisition after missed frame -> IMMEDIATELY wipes!
    tracker.reset()
    for _ in range(2):
        [(tid, _, _, is_reacq, is_cross)] = tracker.step([good_det])
        tracker.resolve_occlusion_aware_identity(
            tid, fresh_embedding=alice_vec, fresh_outcome=OUTCOME_MATCH, fresh_label="Alice",
            fresh_person_id=1, fresh_score=0.95, is_reliable=True, is_crossing=is_cross,
            is_reacquired=is_reacq, gallery_version=1, gallery_store=gallery, match_thresh=0.45,
        )
    assert tracker._tracks[tid].confirmed_person_id == 1
    tracker.step([])  # missed 1 frame
    [(tid_re, _, _, is_reacq, _)] = tracker.step([good_det])
    assert is_reacq is True
    assert tracker._tracks[tid_re].confirmed_person_id is None

    # 6. SAFETY: Unenrolled track NEVER gets held as a match
    tracker.reset()
    for _ in range(4):
        [(tid_u, _, _, is_reacq, is_cross)] = tracker.step([good_det])
        out_u, lbl_u, pid_u, _, _, _ = tracker.resolve_occlusion_aware_identity(
            tid_u, fresh_embedding=orth_vec, fresh_outcome=OUTCOME_UNKNOWN, fresh_label=LABEL_UNKNOWN,
            fresh_person_id=None, fresh_score=0.0, is_reliable=True, is_crossing=is_cross,
            is_reacquired=is_reacq, gallery_version=1, gallery_store=gallery, match_thresh=0.45,
        )
        assert out_u == OUTCOME_UNKNOWN and lbl_u == LABEL_UNKNOWN and pid_u is None


def test_single_person_broken_track_does_not_self_cross() -> None:
    """A single person's own expired/previous track fragment must not falsely trigger ambiguous_crossing."""
    tracker = PerTrackTemporalMemory()
    det_a = _make_det(100, 100, 220, 260, score=0.85)
    det_far = _make_det(260, 100, 380, 260, score=0.85)  # fast head jump -> new track ID

    [(tid1, _, _, _, cross1)] = tracker.step([det_a])
    assert cross1 is False
    # Jump far enough to create a new track ID, then jump back near det_a's old box
    [(tid2, _, _, _, cross2)] = tracker.step([det_far])
    assert tid2 != tid1
    [(tid3, _, _, _, cross3)] = tracker.step([_make_det(170, 100, 290, 260, score=0.85)])
    # tid1 (frame 0) and tid2 (frame 1) never co-existed on the same frame -> NOT a multi-person crossing!
    assert cross3 is False


def test_cofw_and_widerface_occlusion_helpers(tmp_path: Path) -> None:
    assert bc.classify_occlusion_band(0.0) == "0%"
    assert bc.classify_occlusion_band(0.08) == ">0-10%"
    assert bc.classify_occlusion_band(0.20) == ">10-25%"
    assert bc.classify_occlusion_band(0.35) == ">25-40%"
    assert bc.classify_occlusion_band(0.45) == ">40-50%"
    assert bc.classify_occlusion_band(0.60) == ">50%"

    assert bw.classify_face_size(np.asarray([0, 0, 20, 28], dtype=np.float32)) == "small_lt32"
    assert bw.classify_face_size(np.asarray([0, 0, 60, 72], dtype=np.float32)) == "medium_32_96"
    assert bw.classify_face_size(np.asarray([0, 0, 120, 140], dtype=np.float32)) == "large_ge96"

    bbx_file = tmp_path / "bbx.txt"
    bbx_file.write_text(
        "0--Parade/img1.jpg\n2\n"
        "10 20 100 120 0 0 0 0 2 0\n"
        "5 5 20 20 0 0 0 1 1 0\n",
        encoding="utf-8",
    )
    parsed = bw.parse_wider_bbx_attributes(bbx_file)
    assert len(parsed["0--Parade/img1.jpg"]) == 2
    totals: dict[str, int] = {}
    hits: dict[str, int] = {}
    bw.compute_attr_recall_update(
        np.asarray([[10, 20, 110, 140]], dtype=np.float32),
        np.asarray([0.80], dtype=np.float32),
        parsed["0--Parade/img1.jpg"],
        conf_thresh=0.45,
        totals=totals,
        hits=hits,
    )
    # Invalid box (flag=1) excluded; heavy large box matched!
    assert totals["occ:heavy"] == 1 and hits["occ:heavy"] == 1
    assert totals["occ_x_size:heavy__large_ge96"] == 1 and hits["occ_x_size:heavy__large_ge96"] == 1
    assert "occ:partial" not in totals
