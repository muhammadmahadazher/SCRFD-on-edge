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


def test_staggered_refresh_and_budget_prevents_clustering_and_prioritizes_new_and_uncertain() -> None:
    tracker = PerTrackTemporalMemory()
    # 4 co-entering faces separated horizontally across a 720p frame
    four_faces = [
        _make_det(60, 180, 160, 300, score=0.90),
        _make_det(360, 180, 460, 300, score=0.88),
        _make_det(660, 180, 760, 300, score=0.86),
        _make_det(960, 180, 1060, 300, score=0.84),
    ]

    seen_embed_tids: set[int] = set()
    # Frames 0..3: with budget=1, all 4 brand-new faces embed one per frame; deferred Tier 0 faces NEVER use cache
    for fidx in range(4):
        assigns = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(four_faces)]
        plan = tracker.plan_frame_refreshes(
            four_faces,
            assigns,
            cadence=3,
            gallery_version=1,
            uncertain_thresh=0.50,
            staggered=True,
            max_embeds_per_frame=1,
        )
        run_indices = [i for i, (run, _, _) in enumerate(plan) if run]
        assert len(run_indices) == 1
        ri = run_indices[0]
        tid = assigns[ri][0]
        assert tid is not None
        seen_embed_tids.add(tid)
        tracker.update_fresh_identity(
            tid,
            outcome=OUTCOME_MATCH,
            label=f"P{tid}",
            person_id=tid,
            match_score=0.85,
            gallery_version=1,
            stagger_cadence=3,
        )
        # All other uncached tracks on this frame must have allow_cache=False (no stale reuse)
        for i, (run, reason, allow_cache) in enumerate(plan):
            if i != ri and assigns[i][0] not in seen_embed_tids:
                assert run is False and allow_cache is False and reason == "budget_deferred_uncached"

    assert len(seen_embed_tids) == 4

    # Frames 4..12: stable tracks refresh at most 1 per frame, even with budget=2 when staggered=True
    for _ in range(9):
        assigns = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(four_faces)]
        plan = tracker.plan_frame_refreshes(
            four_faces,
            assigns,
            cadence=3,
            gallery_version=1,
            uncertain_thresh=0.50,
            staggered=True,
            max_embeds_per_frame=2,
        )
        run_indices = [i for i, (run, _, _) in enumerate(plan) if run]
        assert len(run_indices) <= 1  # stable_cap=1 prevents stable tracks from clustering!
        for ri in run_indices:
            tid = assigns[ri][0]
            assert tid is not None
            tracker.update_fresh_identity(
                tid, outcome=OUTCOME_MATCH, label=f"P{tid}", person_id=tid, match_score=0.85, gallery_version=1, stagger_cadence=3
            )

    # Uncertain track (score=0.38 < 0.50) MUST preempt a cadence_refresh stable track when budget=1
    faces_with_uncertain = list(four_faces)
    faces_with_uncertain[3] = _make_det(960, 180, 1060, 300, score=0.38)
    # Force track 0 to be due for cadence_refresh at the same time
    tids = [tid for tid, _, _, _, _ in tracker.step(faces_with_uncertain)]
    tracker._tracks[tids[0]].frames_since_embed = 5
    assigns = [(tid, None, False, False, False) for tid in tids]
    plan = tracker.plan_frame_refreshes(
        faces_with_uncertain,
        assigns,
        cadence=3,
        gallery_version=1,
        uncertain_thresh=0.50,
        staggered=True,
        max_embeds_per_frame=1,
    )
    assert plan[3][0] is True and plan[3][1] == "uncertain_detection"
    assert plan[0][0] is False and plan[0][1] == "budget_deferred_cached"


def test_budgeted_crossing_reacquisition_and_expiry_never_serve_stale_identity() -> None:
    tracker = PerTrackTemporalMemory()
    det_a = _make_det(150, 180, 270, 330, score=0.90)
    det_b = _make_det(700, 180, 820, 330, score=0.88)

    # Confirm both separated tracks across frames 0..1
    for fidx in range(2):
        assigns = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step([det_a, det_b])]
        plan = tracker.plan_frame_refreshes(
            [det_a, det_b], assigns, cadence=3, gallery_version=1, uncertain_thresh=0.50, staggered=True, max_embeds_per_frame=1
        )
        for i, (run, _, _) in enumerate(plan):
            if run:
                tid = assigns[i][0]
                assert tid is not None
                tracker.update_fresh_identity(
                    tid, outcome=OUTCOME_MATCH, label="Alice" if i == 0 else "Bob", person_id=i + 1, match_score=0.90, gallery_version=1, stagger_cadence=3
                )

    # Ambiguous crossing on Frame 2 under budget=1: BOTH caches wiped immediately; deferred track MUST NOT reuse stale cache!
    cross_a = _make_det(400, 180, 520, 330, score=0.90)
    cross_b = _make_det(450, 180, 570, 330, score=0.88)
    assigns_c = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step([cross_a, cross_b])]
    assert all(a[4] is True for a in assigns_c)  # both marked is_crossing
    plan_c = tracker.plan_frame_refreshes(
        [cross_a, cross_b], assigns_c, cadence=3, gallery_version=1, uncertain_thresh=0.50, staggered=True, max_embeds_per_frame=1
    )
    assert sum(1 for run, _, _ in plan_c if run) == 1
    deferred = [p for p in plan_c if not p[0]]
    assert len(deferred) == 1
    assert deferred[0] == (False, "budget_deferred_uncached", False)
    # Verify both tracks' cached identities were wiped
    for tid, _, _, _, _ in assigns_c:
        assert tid is not None and tracker.get_cached_identity(tid) is None

    # Anti-staleness expiry: if a cached track goes unrefreshed for >= max(cadence*3, 9) frames, cache expires to Tier 0!
    tracker.reset()
    assigns0 = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step([det_a])]
    tid0 = assigns0[0][0]
    assert tid0 is not None
    tracker.update_fresh_identity(tid0, outcome=OUTCOME_MATCH, label="Alice", person_id=1, match_score=0.90, gallery_version=1)
    tracker._tracks[tid0].frames_since_embed = 9
    assigns1 = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step([det_a])]
    plan1 = tracker.plan_frame_refreshes(
        [det_a], assigns1, cadence=3, gallery_version=1, uncertain_thresh=0.50, staggered=True, max_embeds_per_frame=1
    )
    assert plan1[0] == (True, "cache_expired", False)
    assert tracker.get_cached_identity(tid0) is None


def test_start_occluded_per_track_scoring() -> None:
    # 50 frames at 20 FPS (2s = 40 frames):
    # - Alice (enrolled): identified at frame 10 (<= 2s)
    # - Bob (enrolled): identified at frame 45 (> 2s, but identified_ever=True)
    # - Carol (enrolled): stays Unknown throughout
    # - Dave (unenrolled): falsely matched once at frame 5 -> ever_wrong_name=True
    n = 50
    gt_per_frame = [
        [
            {"bbox": [10, 10, 90, 110], "identity": "Alice", "enrolled": True, "occluded_active": True},
            {"bbox": [150, 10, 230, 110], "identity": "Bob", "enrolled": True, "occluded_active": True},
            {"bbox": [290, 10, 370, 110], "identity": "Carol", "enrolled": True, "occluded_active": True},
            {"bbox": [430, 10, 510, 110], "identity": "Dave", "enrolled": False, "occluded_active": True},
        ]
        for _ in range(n)
    ]
    preds_per_frame = []
    for f in range(n):
        preds_per_frame.append([
            {"bbox": [10, 10, 90, 110], "track_id": 1, "outcome": OUTCOME_MATCH if f >= 10 else OUTCOME_UNKNOWN, "label": "Alice" if f >= 10 else LABEL_UNKNOWN},
            {"bbox": [150, 10, 230, 110], "track_id": 2, "outcome": OUTCOME_MATCH if f >= 45 else OUTCOME_UNKNOWN, "label": "Bob" if f >= 45 else LABEL_UNKNOWN},
            {"bbox": [290, 10, 370, 110], "track_id": 3, "outcome": OUTCOME_UNKNOWN, "label": LABEL_UNKNOWN},
            {"bbox": [430, 10, 510, 110], "track_id": 4, "outcome": OUTCOME_MATCH if f == 5 else OUTCOME_UNKNOWN, "label": "Alice" if f == 5 else LABEL_UNKNOWN},
        ])
    rec = bo.score_clip_predictions(preds_per_frame, gt_per_frame, fps_nominal=20.0)
    agg = bo.aggregate_track_outcomes([rec])
    assert agg["enrolled_tracks"] == 3
    assert agg["enrolled_identified_within_2s"] == 1  # Alice
    assert agg["enrolled_identified_ever"] == 2  # Alice + Bob
    assert agg["enrolled_stayed_unknown"] == 1  # Carol
    assert agg["enrolled_ever_wrong_name"] == 0
    assert agg["unenrolled_tracks"] == 1
    assert agg["unenrolled_ever_wrong_name"] == 1  # Dave
    assert agg["total_ever_wrong_name"] == 1


def test_live_cadence_1_obeys_per_frame_and_time_based_cap_while_offline_embeds_all() -> None:
    """Regression test: live_embed_cadence=1 MUST NOT bypass live per-frame or time-based budgets."""
    from scrfd_edge.webapp.pipeline import PipelineSettings, RecognitionPipeline

    four_faces = [
        _make_det(60, 180, 160, 300, score=0.90),
        _make_det(360, 180, 460, 300, score=0.88),
        _make_det(660, 180, 760, 300, score=0.86),
        _make_det(960, 180, 1060, 300, score=0.84),
    ]

    # 1. Direct plan_frame_refreshes check at cadence=1 with per-frame cap=1
    tracker = PerTrackTemporalMemory()
    assigns = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(four_faces)]
    plan = tracker.plan_frame_refreshes(
        four_faces,
        assigns,
        cadence=1,
        gallery_version=1,
        uncertain_thresh=0.50,
        staggered=True,
        max_embeds_per_frame=1,
        budget_per_sec=9.0,
        burst_capacity=2,
        now_ts=10.0,
    )
    assert sum(1 for run, _, _ in plan if run) == 1
    # All 3 deferred uncached faces MUST have allow_cache=False (remain Unknown)
    deferred = [p for p in plan if not p[0]]
    assert len(deferred) == 3
    assert all(p == (False, "budget_deferred_uncached", False) for p in deferred)

    # 2. Full RecognitionPipeline.analyze_frame check: live (tracker != None) vs offline (tracker == None)
    class _StubDetMgr:
        input_size = (640, 384)
        needs_rgb_uint8 = False
        def has_secondary_detector(self) -> bool:
            return False

    class _StubEmbedder:
        input_size = (112, 112)
        def __init__(self) -> None:
            self.calls = 0
        def embed(self, crop: np.ndarray) -> np.ndarray:
            self.calls += 1
            v = np.zeros(512, dtype=np.float32)
            v[0] = 1.0
            return v

    emb = _StubEmbedder()
    gal = _StubGallery(np.ones(512, dtype=np.float32), person_id=1, label="Alice")
    pipe = RecognitionPipeline(detector_manager=_StubDetMgr(), embedder=emb, gallery_store=gal)  # type: ignore[arg-type]
    pipe.detect_faces = lambda *a, **kw: (four_faces, {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 10.0)  # type: ignore[method-assign]

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    live_settings = PipelineSettings(
        enable_staggered_refresh=True,
        live_max_embeds_per_frame=1,
        live_embed_budget_per_sec=9.0,
        live_embed_burst=2,
    )

    # Live mode with cadence=1 MUST still respect the cap (1 call, NOT 4!)
    res_live = pipe.analyze_frame(frame, live_settings, tracker=PerTrackTemporalMemory(), live_embed_cadence=1)
    assert res_live.arcface_calls == 1
    assert emb.calls == 1
    assert sum(1 for f in res_live.faces if f.refresh_reason == "budget_deferred_uncached" and f.label == LABEL_UNKNOWN) == 3

    # Offline mode (tracker=None) MUST still embed ALL 4 faces without live throttling!
    emb.calls = 0
    res_offline = pipe.analyze_frame(frame, live_settings, tracker=None, live_embed_cadence=1)
    assert res_offline.arcface_calls == 4
    assert emb.calls == 4


def test_shared_time_based_token_bucket_rate_burst_fairness_and_safety() -> None:
    """Verify 9/s shared token bucket gives Tier-0 burst, SCRFD-only frames, fair scheduling, and crossing safety."""
    tracker = PerTrackTemporalMemory()
    four_faces = [
        _make_det(60, 180, 160, 300, score=0.90),
        _make_det(360, 180, 460, 300, score=0.88),
        _make_det(660, 180, 760, 300, score=0.86),
        _make_det(960, 180, 1060, 300, score=0.42),  # chronically uncertain (<0.50) face!
    ]

    embeds_by_tid: dict[int, int] = {}
    calls_per_frame: list[int] = []
    t = 100.0
    # Simulate 60 frames = 3.0s at 20 FPS (dt=0.05s)
    for fidx in range(60):
        assigns = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(four_faces)]
        plan = tracker.plan_frame_refreshes(
            four_faces,
            assigns,
            cadence=3,
            gallery_version=1,
            uncertain_thresh=0.50,
            staggered=True,
            max_embeds_per_frame=1,
            budget_per_sec=9.0,
            burst_capacity=2,
            now_ts=t,
        )
        t += 0.05
        run_indices = [i for i, (run, _, _) in enumerate(plan) if run]
        assert len(run_indices) <= 1
        calls_per_frame.append(len(run_indices))
        for ri in run_indices:
            tid = assigns[ri][0]
            assert tid is not None
            embeds_by_tid[tid] = embeds_by_tid.get(tid, 0) + 1
            tracker.update_fresh_identity(
                tid, outcome=OUTCOME_UNKNOWN, label=LABEL_UNKNOWN, person_id=None, match_score=0.10, gallery_version=1, stagger_cadence=3
            )

    # 1. Burst lets all 4 brand-new entering faces run immediately in frames 0..3
    assert calls_per_frame[:4] == [1, 1, 1, 1]
    # 2. Steady-state (frames 4..59 = 2.8s) leaves >=45% SCRFD-only breathing frames and stays near 9/s
    steady = calls_per_frame[4:]
    zero_frames = sum(1 for c in steady if c == 0)
    assert zero_frames >= int(0.45 * len(steady))
    steady_rate = sum(steady) / (len(steady) * 0.05)
    assert 7.0 <= steady_rate <= 9.6
    # 3. Fairness: chronically uncertain track #4 MUST NOT starve the other 3 tracks
    assert len(embeds_by_tid) == 4
    assert min(embeds_by_tid.values()) >= 5
    assert max(embeds_by_tid.values()) <= 2 * min(embeds_by_tid.values())

    # 4. Crossing invalidation under drained token bucket: NEVER serves stale identity
    tracker._bucket_tokens = -0.5  # simulate drained bucket
    cross_a = _make_det(400, 180, 520, 330, score=0.90)
    cross_b = _make_det(450, 180, 570, 330, score=0.88)
    assigns_c = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step([cross_a, cross_b])]
    assert all(a[4] is True for a in assigns_c)
    plan_c = tracker.plan_frame_refreshes(
        [cross_a, cross_b],
        assigns_c,
        cadence=3,
        gallery_version=1,
        uncertain_thresh=0.50,
        staggered=True,
        max_embeds_per_frame=1,
        budget_per_sec=9.0,
        burst_capacity=2,
        now_ts=t,
    )
    for run, reason, allow_cache in plan_c:
        assert allow_cache is False
        if not run:
            assert reason == "budget_deferred_uncached"


def _make_textured_frame(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 225, size=(720, 1280, 3), dtype=np.uint8)


def test_secondary_r50_gallery_persistence_and_cascade(tmp_path: Path) -> None:
    """Separate R50 gallery rebuilds cleanly from SQLite and cascades on sample/person deletion."""
    from scrfd_edge.webapp.db import Database
    from scrfd_edge.webapp.gallery_store import ManagedGalleryStore

    db = Database(tmp_path / "app.db")
    store = ManagedGalleryStore(db, tmp_path / "gallery")
    assert store.size == 0
    assert store.secondary_size == 0

    p_alice = db.create_person("Alice")
    e_mbf = np.zeros(512, dtype=np.float32)
    e_mbf[0] = 1.0
    e_r50 = np.zeros(512, dtype=np.float32)
    e_r50[1] = 1.0  # intentionally orthogonal to MBF vector to prove separate spaces!

    s1 = db.add_enrollment_sample(int(p_alice["id"]), e_mbf, 0.92)
    db.set_secondary_embedding(int(s1["id"]), e_r50)
    store.rebuild_from_db()

    assert store.size == 1
    assert store.secondary_size == 1
    # Primary query matches e_mbf, NOT e_r50
    assert store.query(e_mbf, threshold=0.45).outcome == OUTCOME_MATCH
    assert store.query(e_r50, threshold=0.45).outcome == OUTCOME_UNKNOWN
    # Secondary query matches e_r50, NOT e_mbf
    m_sec = store.query_secondary(e_r50, threshold=0.42)
    assert m_sec.outcome == OUTCOME_MATCH
    assert m_sec.label == "Alice"
    assert m_sec.person_id == int(p_alice["id"])
    assert store.query_secondary(e_mbf, threshold=0.42).outcome == OUTCOME_UNKNOWN

    # Deleting person cascades to secondary_embeddings and bumps gallery version
    v_before = store.version
    db.delete_person(int(p_alice["id"]))
    store.rebuild_from_db()
    assert store.version > v_before
    assert store.size == 0
    assert store.secondary_size == 0
    db.close()


def test_r50_second_opinion_one_attempt_cap_recovery_and_unknown_preservation(tmp_path: Path) -> None:
    """Selective R50 triggers once after K fresh MBF Unknowns, recovers match, and leaves unresolved tracks Unknown."""
    import time
    from scrfd_edge.webapp.db import Database
    from scrfd_edge.webapp.gallery_store import ManagedGalleryStore
    from scrfd_edge.webapp.pipeline import PipelineSettings, RecognitionPipeline

    db = Database(tmp_path / "app.db")
    store = ManagedGalleryStore(db, tmp_path / "gallery")
    p_alice = db.create_person("Alice")
    e_mbf_alice = np.zeros(512, dtype=np.float32)
    e_mbf_alice[0] = 1.0
    e_r50_alice = np.zeros(512, dtype=np.float32)
    e_r50_alice[1] = 1.0
    s1 = db.add_enrollment_sample(int(p_alice["id"]), e_mbf_alice, 0.95)
    db.set_secondary_embedding(int(s1["id"]), e_r50_alice)
    store.rebuild_from_db()

    class _StubDetMgr:
        input_size = (640, 384)
        needs_rgb_uint8 = False
        def has_secondary_detector(self) -> bool:
            return False

    class _WeakMbfEmbedder:
        input_size = (112, 112)
        def __init__(self, sim: float) -> None:
            self.sim = sim
        def embed(self, crop: np.ndarray) -> np.ndarray:
            v = np.zeros(512, dtype=np.float32)
            v[0] = self.sim
            v[2] = float(np.sqrt(max(0.0, 1.0 - self.sim * self.sim)))
            return v

    class _MockR50Embedder:
        input_size = (112, 112)
        def __init__(self, sim: float) -> None:
            self.sim = sim
            self.calls = 0
        def embed(self, crop: np.ndarray) -> np.ndarray:
            self.calls += 1
            v = np.zeros(512, dtype=np.float32)
            v[1] = self.sim
            v[3] = float(np.sqrt(max(0.0, 1.0 - self.sim * self.sim)))
            return v

    det = _make_det(200, 180, 340, 360, score=0.88)
    frame = _make_textured_frame(11)
    settings = PipelineSettings(
        live_embed_cadence=1,
        live_max_embeds_per_frame=1,
        live_embed_budget_per_sec=0.0,
        enable_occlusion_track_memory=True,
        enable_r50_second_opinion=True,
        r50_match_thresh=0.42,
        r50_min_unknown_obs=3,
        r50_min_mbf_score=0.15,
        r50_cooldown_s=0.0,
        r50_result_max_age_s=2.0,
    )

    # Case A: MBF sim=0.35 (<0.45 Unknown, >=0.15 eligible), R50 sim=0.60 (>=0.42 match) -> recovers after 3 obs
    r50_good = _MockR50Embedder(sim=0.60)
    pipe = RecognitionPipeline(
        detector_manager=_StubDetMgr(),  # type: ignore[arg-type]
        embedder=_WeakMbfEmbedder(sim=0.35),
        gallery_store=store,
        secondary_embedder=r50_good,
    )
    pipe.detect_faces = lambda *a, **kw: ([det], {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 5.0)  # type: ignore[method-assign]
    tracker = PerTrackTemporalMemory()
    try:
        r1 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
        assert r1.r50_submitted == 0 and r1.faces[0].label == LABEL_UNKNOWN
        r2 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=1)
        assert r2.r50_submitted == 0 and r2.faces[0].label == LABEL_UNKNOWN
        r3 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=1)
        assert r3.r50_submitted == 1

        # Wait briefly for async R50 worker to finish
        deadline = time.monotonic() + 2.0
        while r50_good.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.03)

        r4 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
        assert r4.r50_applied == 1
        assert r4.faces[0].outcome == OUTCOME_MATCH
        assert r4.faces[0].label == "Alice"
        assert r4.faces[0].refresh_reason == "r50_second_opinion"
        assert r50_good.calls == 1
    finally:
        pipe.close()

    # Case B: Unresolved track (R50 sim=0.10 < 0.42) -> stays Unknown and NEVER retries a 2nd attempt!
    r50_miss = _MockR50Embedder(sim=0.10)
    pipe_u = RecognitionPipeline(
        detector_manager=_StubDetMgr(),  # type: ignore[arg-type]
        embedder=_WeakMbfEmbedder(sim=0.30),
        gallery_store=store,
        secondary_embedder=r50_miss,
    )
    pipe_u.detect_faces = lambda *a, **kw: ([det], {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 5.0)  # type: ignore[method-assign]
    tracker_u = PerTrackTemporalMemory()
    try:
        for _ in range(8):
            res = pipe_u.analyze_frame(frame, settings, tracker=tracker_u, live_embed_cadence=1)
            assert res.faces[0].outcome == OUTCOME_UNKNOWN
            time.sleep(0.02)
        assert r50_miss.calls == 1  # strictly ONE attempt per track!
    finally:
        pipe_u.close()

    # Case C: MBF sim=0.05 (< r50_min_mbf_score=0.15) -> R50 never fires
    r50_gated = _MockR50Embedder(sim=0.80)
    pipe_g = RecognitionPipeline(
        detector_manager=_StubDetMgr(),  # type: ignore[arg-type]
        embedder=_WeakMbfEmbedder(sim=0.05),
        gallery_store=store,
        secondary_embedder=r50_gated,
    )
    pipe_g.detect_faces = lambda *a, **kw: ([det], {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 5.0)  # type: ignore[method-assign]
    tracker_g = PerTrackTemporalMemory()
    try:
        for _ in range(5):
            pipe_g.analyze_frame(frame, settings, tracker=tracker_g, live_embed_cadence=1)
        assert r50_gated.calls == 0
    finally:
        pipe_g.close()
    db.close()


def test_r50_delayed_result_discard_invariants(tmp_path: Path) -> None:
    """Delayed async R50 results MUST be discarded on crossing, track loss, reacquisition, gallery change, expiry, and reset."""
    import threading
    import time
    from scrfd_edge.webapp.db import Database
    from scrfd_edge.webapp.gallery_store import ManagedGalleryStore
    from scrfd_edge.webapp.pipeline import PipelineSettings, RecognitionPipeline

    db = Database(tmp_path / "app.db")
    store = ManagedGalleryStore(db, tmp_path / "gallery")
    p_alice = db.create_person("Alice")
    e_mbf = np.zeros(512, dtype=np.float32)
    e_mbf[0] = 1.0
    e_r50 = np.zeros(512, dtype=np.float32)
    e_r50[1] = 1.0
    s1 = db.add_enrollment_sample(int(p_alice["id"]), e_mbf, 0.95)
    db.set_secondary_embedding(int(s1["id"]), e_r50)
    store.rebuild_from_db()

    class _StubDetMgr:
        input_size = (640, 384)
        needs_rgb_uint8 = False
        def has_secondary_detector(self) -> bool:
            return False

    class _WeakMbf:
        input_size = (112, 112)
        def embed(self, crop: np.ndarray) -> np.ndarray:
            v = np.zeros(512, dtype=np.float32)
            v[0] = 0.30
            v[2] = float(np.sqrt(1.0 - 0.09))
            return v

    class _GatedR50:
        input_size = (112, 112)
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()
        def embed(self, crop: np.ndarray) -> np.ndarray:
            self.started.set()
            self.release.wait(timeout=3.0)
            return e_r50.copy()

    frame = _make_textured_frame(23)
    det_a = _make_det(200, 180, 340, 360, score=0.90)
    det_cross = _make_det(230, 185, 370, 365, score=0.88)

    for scenario in ("crossing", "track_loss", "reacquisition", "gallery_change", "expiry", "tracker_reset"):
        r50 = _GatedR50()
        pipe = RecognitionPipeline(
            detector_manager=_StubDetMgr(),  # type: ignore[arg-type]
            embedder=_WeakMbf(),
            gallery_store=store,
            secondary_embedder=r50,
        )
        cur_dets = [det_a]
        pipe.detect_faces = lambda *a, **kw: (cur_dets, {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 5.0)  # type: ignore[method-assign]
        settings = PipelineSettings(
            live_embed_cadence=1,
            live_max_embeds_per_frame=1,
            live_embed_budget_per_sec=0.0,
            enable_occlusion_track_memory=True,
            enable_r50_second_opinion=True,
            r50_match_thresh=0.42,
            r50_min_unknown_obs=2,
            r50_min_mbf_score=0.15,
            r50_cooldown_s=0.0,
            r50_result_max_age_s=0.05 if scenario == "expiry" else 2.0,
        )
        tracker = PerTrackTemporalMemory(max_missed_frames=2)
        try:
            pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=1)
            r_sub = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=1)
            assert r_sub.r50_submitted == 1, f"scenario={scenario}"
            assert r50.started.wait(timeout=2.0), f"scenario={scenario}"

            # Trigger the invalidation condition WHILE R50 is still in flight!
            if scenario == "crossing":
                cur_dets = [det_a, det_cross]
                pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
                cur_dets = [det_a]
            elif scenario == "track_loss":
                cur_dets = []
                for _ in range(4):  # > max_missed_frames=2 -> track expires
                    pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
                cur_dets = [det_a]
            elif scenario == "reacquisition":
                cur_dets = []
                pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
                cur_dets = [det_a]  # next frame after gap -> is_reacquired=True!
            elif scenario == "gallery_change":
                store.rebuild_from_db()  # bumps gallery_store.version
            elif scenario == "expiry":
                time.sleep(0.08)  # > r50_result_max_age_s=0.05
            elif scenario == "tracker_reset":
                tracker.reset()

            # Release delayed R50 worker and wait for completion to enqueue
            r50.release.set()
            time.sleep(0.05)

            res_after = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3)
            assert res_after.r50_applied == 0, f"scenario={scenario} wrongly applied delayed R50!"
            assert res_after.r50_discarded >= 1, f"scenario={scenario} did not discard delayed R50!"
            assert all(f.outcome == OUTCOME_UNKNOWN for f in res_after.faces), f"scenario={scenario} leaked identity!"
        finally:
            r50.release.set()
            pipe.close()

    db.close()


def test_r50_foreground_first_fractional_token_urgent_mbf_and_failed_submit(tmp_path: Path) -> None:
    """Foreground-first R50 MUST reject fractional tokens (<1.0), defer when urgent MBF waits, and only charge after submit succeeds."""
    from scrfd_edge.webapp.db import Database
    from scrfd_edge.webapp.gallery_store import ManagedGalleryStore
    from scrfd_edge.webapp.pipeline import PipelineSettings, RecognitionPipeline

    tracker = PerTrackTemporalMemory()
    det = _make_det(200, 180, 340, 360, score=0.90)
    crop = _make_textured_frame(31)[:112, :112].copy()
    t0 = 100.0
    assigns = tracker.step([det])
    tid = assigns[0][0]
    tracker.update_fresh_identity(
        tid, outcome=OUTCOME_UNKNOWN, label=LABEL_UNKNOWN, person_id=None, match_score=0.30, gallery_version=1
    )
    for k in range(3):
        tracker.record_unknown_observation(tid, det=det, aligned_bgr=crop, mbf_score=0.30, now_ts=t0 + 0.05 * k)

    # Simulate active token bucket with a FRACTIONAL token (0.95 < 1.0)
    tracker._bucket_last_ts = t0 + 0.2
    tracker._bucket_tokens = 0.95

    cand_frac = tracker.build_r50_job_candidate(
        tid,
        gallery_version=1,
        min_obs=3,
        min_mbf_score=0.22,
        r50_match_thresh=0.42,
        cooldown_s=1.5,
        budget_per_sec=8.0,
        foreground_first=True,
        urgent_mbf_waiting=False,
        now_ts=t0 + 0.2,
    )
    assert cand_frac is None, "Foreground-first R50 MUST NOT admit on a fractional token (0.95 < 1.0)!"
    assert tracker._bucket_tokens == 0.95
    assert tracker._tracks[tid].r50_attempted_gallery_version == -1

    # Simulate FULL token (1.05 >= 1.0) but an urgent Tier-0 MBF refresh is waiting -> MUST defer!
    tracker._bucket_tokens = 1.05
    cand_urgent = tracker.build_r50_job_candidate(
        tid,
        gallery_version=1,
        min_obs=3,
        min_mbf_score=0.22,
        r50_match_thresh=0.42,
        cooldown_s=1.5,
        budget_per_sec=8.0,
        foreground_first=True,
        urgent_mbf_waiting=True,
        now_ts=t0 + 0.2,
    )
    assert cand_urgent is None, "Foreground-first R50 MUST defer when an urgent MBF refresh is waiting!"
    assert tracker._bucket_tokens == 1.05
    assert tracker._tracks[tid].r50_attempted_gallery_version == -1

    # Full token + calm frame -> candidate built WITHOUT mutating token or attempt flag yet!
    cand_ok = tracker.build_r50_job_candidate(
        tid,
        gallery_version=1,
        min_obs=3,
        min_mbf_score=0.22,
        r50_match_thresh=0.42,
        cooldown_s=1.5,
        budget_per_sec=8.0,
        foreground_first=True,
        urgent_mbf_waiting=False,
        now_ts=t0 + 0.2,
    )
    assert cand_ok is not None
    # Simulate failed worker.submit(): token and attempt cap remain untouched!
    assert tracker._bucket_tokens == 1.05
    assert tracker._tracks[tid].r50_attempted_gallery_version == -1

    # Commit ONLY after submit() succeeds -> charges 1.0 token (>=0.0, zero debt) and marks 1-attempt cap
    tracker.commit_r50_submission(tid, gallery_version=1, budget_per_sec=8.0, now_ts=cand_ok.submitted_ts)
    assert abs(tracker._bucket_tokens - 0.05) < 1e-6
    assert tracker._tracks[tid].r50_attempted_gallery_version == 1

    # Second attempt on same track/gallery MUST be rejected even with full tokens and elapsed cooldown
    tracker._bucket_tokens = 2.0
    cand_dup = tracker.build_r50_job_candidate(
        tid,
        gallery_version=1,
        min_obs=3,
        min_mbf_score=0.22,
        r50_match_thresh=0.42,
        cooldown_s=0.0,
        budget_per_sec=8.0,
        foreground_first=True,
        urgent_mbf_waiting=False,
        now_ts=t0 + 5.0,
    )
    assert cand_dup is None

    # End-to-end analyze_frame check: when worker.submit() fails, neither token nor attempt cap is consumed;
    # and when a brand-new face enters on the same frame, R50 defers to foreground MBF.
    db = Database(tmp_path / "app.db")
    store = ManagedGalleryStore(db, tmp_path / "gallery")
    p_alice = db.create_person("Alice")
    e_mbf = np.zeros(512, dtype=np.float32); e_mbf[0] = 1.0
    e_r50 = np.zeros(512, dtype=np.float32); e_r50[1] = 1.0
    s1 = db.add_enrollment_sample(int(p_alice["id"]), e_mbf, 0.95)
    db.set_secondary_embedding(int(s1["id"]), e_r50)
    store.rebuild_from_db()

    class _StubDetMgr:
        input_size = (640, 384)
        needs_rgb_uint8 = False
        def has_secondary_detector(self) -> bool:
            return False

    class _WeakMbf:
        input_size = (112, 112)
        def embed(self, c: np.ndarray) -> np.ndarray:
            v = np.zeros(512, dtype=np.float32)
            v[0] = 0.30
            v[2] = float(np.sqrt(1.0 - 0.09))
            return v

    class _MockR50:
        input_size = (112, 112)
        def embed(self, c: np.ndarray) -> np.ndarray:
            return e_r50.copy()

    pipe = RecognitionPipeline(
        detector_manager=_StubDetMgr(),  # type: ignore[arg-type]
        embedder=_WeakMbf(),
        gallery_store=store,
        secondary_embedder=_MockR50(),
    )
    det_a = _make_det(160, 180, 300, 360, score=0.90)
    det_b = _make_det(760, 180, 900, 360, score=0.90)
    cur_dets = [det_a]
    pipe.detect_faces = lambda *a, **kw: (cur_dets, {"actual_backend": "cpu", "actual_precision": "FP32", "fallback_active": False, "fallback_reason": None}, 5.0)  # type: ignore[method-assign]
    frame = _make_textured_frame(41)
    settings = PipelineSettings(
        live_embed_cadence=3,
        live_max_embeds_per_frame=1,
        live_embed_budget_per_sec=8.0,
        live_embed_burst=2,
        enable_occlusion_track_memory=True,
        enable_r50_second_opinion=True,
        r50_foreground_first=True,
        r50_match_thresh=0.42,
        r50_min_unknown_obs=3,
        r50_min_mbf_score=0.22,
        r50_cooldown_s=0.0,
        r50_result_max_age_s=2.0,
    )
    tr2 = PerTrackTemporalMemory()
    try:
        # Build 3 fresh MBF Unknown observations on track A while forcing fractional tokens (<1.0)
        for _ in range(3):
            tr2._bucket_tokens = 1.4  # after 1.0 MBF debit -> 0.4 fractional token left!
            r = pipe.analyze_frame(frame, settings, tracker=tr2, live_embed_cadence=1)
            assert r.r50_submitted == 0  # fractional token MUST NOT admit R50!
            assert tr2._bucket_tokens >= 0.0  # ZERO token debt!

        # Now track A is eligible; introduce brand-new track B on the same frame with full tokens -> R50 MUST defer!
        cur_dets = [det_a, det_b]
        tr2._bucket_tokens = 2.0
        r_new = pipe.analyze_frame(frame, settings, tracker=tr2, live_embed_cadence=3)
        assert r_new.r50_submitted == 0  # deferred to urgent entering track B!

        # Force worker.submit() failure on a calm frame -> token & attempt MUST NOT be charged
        cur_dets = [det_a]
        tr2._bucket_tokens = 2.0
        orig_sub = pipe._r50_worker.submit  # type: ignore[union-attr]
        pipe._r50_worker.submit = lambda job: False  # type: ignore[union-attr,method-assign]
        r_fail = pipe.analyze_frame(frame, settings, tracker=tr2, live_embed_cadence=3)
        assert r_fail.r50_submitted == 0
        assert tr2._bucket_tokens >= 1.9
        tid_a = r_fail.faces[0].track_id
        assert tid_a is not None and tr2._tracks[tid_a].r50_attempted_gallery_version == -1

        # Restore worker.submit(): a cadence_refresh frame starting at 1.5 tokens leaves 0.5 fractional token -> MUST defer!
        pipe._r50_worker.submit = orig_sub  # type: ignore[union-attr,method-assign]
        tr2._bucket_tokens = 1.5
        r_cad = pipe.analyze_frame(frame, settings, tracker=tr2, live_embed_cadence=3)
        assert r_cad.arcface_calls == 1
        assert r_cad.r50_submitted == 0
        assert tr2._bucket_tokens >= 0.0

        # Next calm cached frame (arcface_calls==0) with full token (1.5 >= 1.0) -> submits cleanly with zero token debt!
        tr2._bucket_tokens = 1.5
        r_sub = pipe.analyze_frame(frame, settings, tracker=tr2, live_embed_cadence=3)
        assert r_sub.arcface_calls == 0
        assert r_sub.r50_submitted == 1
        assert tr2._bucket_tokens >= 0.0
        assert tr2._tracks[tid_a].r50_attempted_gallery_version == store.version
    finally:
        pipe.close()
        db.close()




