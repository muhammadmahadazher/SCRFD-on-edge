#!/usr/bin/env python3
"""Phase 1 Benchmark: Landmark-Aware Adaptive Model Selection (SCRFD-500M -> SCRFD-2.5G, CPU FP32).

Evaluates five strategies on separate Tuning and Held-Out Evaluation clip splits:
  A — Always SCRFD-500M (640x384, CPU FP32)
  B — Always SCRFD-2.5G (640x384, CPU FP32)
  C — SCRFD-500M + Confidence-only bounded SCRFD-2.5G retry (target budget 15%)
  D — SCRFD-500M + Confidence + Similarity-Invariant Landmark-Instability bounded 2.5G retry (target 15%)
  E — Current published Standard pipeline (main @ 50dac69)

Methodology:
- Thresholds for C and D are calibrated EXCLUSIVELY on the Tuning Split, then FROZEN.
- Tuning and Held-Out Evaluation galleries use separate source clips and labels (note: manual
  audit disclosed that Intel actor T_Male in head-pose-face-detection-male.mp4 without glasses
  and Walker_A in face-demographics-walking-and-pause.mp4 with glasses share the same actor
  across different recordings).
- Reference boxes on video clips are model-generated reference pseudo-labels produced by
  high-capacity SCRFD-10G (640x640) on clean uncorrupted source frames (0 boxes verified on
  empty control clips), with clean-frame ArcFace/FAISS identity pseudo-labels. These are NOT
  independently human-annotated ground truth (distinct from WIDER FACE and COFW benchmarks) and
  are used strictly for offline scoring—never for runtime decisions.
- Missed detections are reported separately from detected-and-rejected Unknown faces so missed
  detections are never counted as successful recognition rejections.
- Causal detector outputs are cached for exact policy sweeps, and REAL Orange Pi inference latency
  (median, p95, end-to-end FPS, peak SoC temperature) is measured separately without caching.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from scrfd_edge.align import align_face  # noqa: E402
from scrfd_edge.backends import OnnxCpuBackend  # noqa: E402
from scrfd_edge.consistency import compute_box_iou  # noqa: E402
from scrfd_edge.decoder import Detection, decode_scrfd_outputs  # noqa: E402
from scrfd_edge.embedder import ArcFaceOnnxEmbedder  # noqa: E402
from scrfd_edge.gallery import FaissFaceGallery  # noqa: E402
from scrfd_edge.preprocess import compute_fast_luma_and_thumb, preprocess_image_nchw, remap_detections  # noqa: E402
from scrfd_edge.webapp.pipeline import (  # noqa: E402
    BACKEND_CPU_ONNX,
    BoundedRetryController,
    FallbackDetectorManager,
    PerTrackTemporalMemory,
    PipelineSettings,
    RecognitionPipeline,
)


def read_soc_temp_c() -> float | None:
    temps: list[float] = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            v = float(Path(p).read_text().strip())
            temps.append(v / 1000.0 if v > 1000.0 else v)
        except OSError:
            pass
    return round(max(temps), 1) if temps else None


def read_video_frames(path: Path, start: int, end: int, step: int = 1, resize_wh: tuple[int, int] = (1280, 720)) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames: list[np.ndarray] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start) % step == 0:
            if frame.shape[1] != resize_wh[0] or frame.shape[0] != resize_wh[1]:
                frame = cv2.resize(frame, resize_wh, interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def apply_dimming(frame: np.ndarray, gain: float = 0.25) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * float(gain), 0, 255).astype(np.uint8)


def apply_motion_blur_and_dim(frame: np.ndarray, gain: float = 0.35, ksize: int = 5) -> np.ndarray:
    out = cv2.GaussianBlur(frame, (ksize, ksize), 0)
    return np.clip(out.astype(np.float32) * float(gain), 0, 255).astype(np.uint8)


def apply_deterministic_occlusion(
    frame: np.ndarray,
    gt_boxes: list[np.ndarray],
    frame_idx: int,
    *,
    coverage: float = 0.38,
    region: str = "alternate",
) -> np.ndarray:
    """Apply deterministic box-area partial occlusion (eye-region or lower-face) to copies of eval frames."""
    out = frame.copy()
    H, W = out.shape[:2]
    for bi, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        occ_h = bh * coverage
        mode = region
        if mode == "alternate":
            mode = "eye" if ((frame_idx // 25 + bi) % 2 == 0) else "lower"
        if mode == "eye":
            oy1 = int(round(max(0.0, y1 + 0.14 * bh)))
            oy2 = int(round(min(H, oy1 + occ_h)))
        else:
            oy2 = int(round(min(H, y2)))
            oy1 = int(round(max(0.0, oy2 - occ_h)))
        ox1 = int(round(max(0.0, x1)))
        ox2 = int(round(min(W, x2)))
        if ox2 > ox1 and oy2 > oy1:
            # Neutral dark gray occluder (deterministic, realistic mask/sunglasses shade)
            out[oy1:oy2, ox1:ox2] = (34, 38, 44)
    return out


@dataclass
class GTBox:
    bbox: np.ndarray
    identity: str  # Enrolled name or "UNENROLLED:<tag>"
    is_enrolled: bool


@dataclass
class CachedFrame:
    clip_id: str
    category: str
    frame_idx: int
    gt_boxes: list[GTBox]
    mean_luma: float
    thumb: np.ndarray
    dets_500m: list[Detection]
    raw_max_500m: float
    embs_500m: list[np.ndarray]
    dets_25g: list[Detection]
    embs_25g: list[np.ndarray]


def run_detector_raw(
    backend: OnnxCpuBackend,
    bgr: np.ndarray,
    input_size: tuple[int, int],
    *,
    conf_thresh: float,
    nms_thresh: float = 0.40,
    apply_clahe: bool = False,
) -> tuple[list[Detection], float]:
    nchw, lb = preprocess_image_nchw(bgr, input_size, apply_clahe=apply_clahe)
    raw = backend.infer_raw(np.empty((0, 0, 3), dtype=np.uint8), nchw)
    raw_max = max((float(np.max(t)) for t in raw if t.shape[-1] == 1), default=0.0)
    dets = remap_detections(decode_scrfd_outputs(raw, input_size, conf_threshold=conf_thresh, nms_threshold=nms_thresh), lb)
    return dets, raw_max


def embed_dets(embedder: ArcFaceOnnxEmbedder, bgr: np.ndarray, dets: list[Detection]) -> list[np.ndarray]:
    embs: list[np.ndarray] = []
    for d in dets:
        crop, _ = align_face(bgr, d.landmarks, image_size=112)
        embs.append(embedder.embed(crop))
    return embs


class _BenchGalleryStore:
    """Thin adapter exposing FaissFaceGallery with the webapp GalleryStore.query() interface."""

    def __init__(self) -> None:
        self._gal = FaissFaceGallery()
        self._label_to_pid: dict[str, int] = {}
        self.version = 1

    def add_embedding(self, person_id: int, label: str, embedding: np.ndarray) -> None:
        self._label_to_pid[label] = int(person_id)
        self._gal.add(label, embedding)

    @dataclass(frozen=True)
    class _Match:
        outcome: str
        label: str
        person_id: int | None
        score: float | None

    def query(self, embedding: np.ndarray, *, threshold: float = 0.45) -> "_BenchGalleryStore._Match":
        gm = self._gal.query(embedding, threshold=threshold)
        pid = self._label_to_pid.get(gm.label) if gm.outcome == "match" else None
        return self._Match(outcome=gm.outcome, label=gm.label, person_id=pid, score=gm.score)


def build_split_galleries_and_clips(
    datasets_dir: Path,
    det_10g: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    *,
    stress_dir: Path | None = None,
) -> tuple[
    _BenchGalleryStore,
    list[dict[str, Any]],
    _BenchGalleryStore,
    list[dict[str, Any]],
]:
    """Build separate Tuning and Held-Out Evaluation clip splits + galleries.

    Note: Tuning and evaluation galleries use separate source clips and labels; manual audit
    disclosed Intel actor overlap between tuning clip T_Male (no glasses) and evaluation clip
    Walker_A (with glasses) across different recordings.
    """
    intel = datasets_dir / "intel_sample_videos"
    derf = datasets_dir / "derf_720p"
    stress = stress_dir if stress_dir is not None else (datasets_dir / "phase6_stress")
    if not stress.is_dir():
        stress = datasets_dir.parent / "phase6_stress"

    def enroll_from_video(
        gallery: FaissFaceGallery,
        person_id: int,
        label: str,
        vid_path: Path,
        frame_indices: list[int],
        *,
        x_range: tuple[float, float] | None = None,
    ) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(vid_path))
        added: list[np.ndarray] = []
        for fi in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, f = cap.read()
            if not ok:
                continue
            f720 = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_LINEAR)
            dets, _ = run_detector_raw(det_10g, f720, (640, 640), conf_thresh=0.55)
            if x_range is not None:
                dets = [d for d in dets if x_range[0] <= 0.5 * (d.bbox[0] + d.bbox[2]) <= x_range[1]]
            if not dets:
                continue
            best = max(dets, key=lambda d: float(d.score))
            crop, _ = align_face(f720, best.landmarks, image_size=112)
            emb = embedder.embed(crop)
            gallery.add_embedding(person_id=person_id, label=label, embedding=emb)
            added.append(emb)
        cap.release()
        assert added, f"Failed to enroll {label} from {vid_path}"
        return added

    # -------------------- TUNING GALLERY (separate calibration clips) --------------------
    tune_gallery = _BenchGalleryStore()
    enroll_from_video(tune_gallery, 1, "T_Female", intel / "head-pose-face-detection-female.mp4", [20, 45, 70])
    enroll_from_video(tune_gallery, 2, "T_Male", intel / "head-pose-face-detection-male.mp4", [20, 45, 70])

    tune_clips: list[dict[str, Any]] = [
        {
            "clip_id": "tune_normal_headpose",
            "category": "head_rotation",
            "frames": read_video_frames(intel / "head-pose-face-detection-female.mp4", 120, 220, step=1),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "tune_dim_headpose",
            "category": "dim",
            "frames": read_video_frames(intel / "head-pose-face-detection-male.mp4", 120, 220, step=1),
            "corrupt": "dim_025",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "tune_occ_headpose",
            "category": "occlusion",
            "frames": read_video_frames(intel / "head-pose-face-detection-female.mp4", 260, 360, step=1),
            "corrupt": "occ_38",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "tune_multiface",
            "category": "multi_face",
            "frames": read_video_frames(intel / "head-pose-face-detection-female-and-male.mp4", 120, 210, step=1),
            "corrupt": "dim_blur",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "tune_unenrolled_johnny",
            "category": "normal",
            "frames": read_video_frames(derf / "Johnny_1280x720_60.webm", 60, 180, step=2),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": True,
        },
        {
            "clip_id": "tune_empty_dim",
            "category": "empty",
            "frames": read_video_frames(stress / "empty_dark_020x.mp4", 0, 50, step=1),
            "corrupt": "none",
            "empty": True,
            "forced_unenrolled": False,
        },
    ]

    # -------------------- HELD-OUT EVALUATION GALLERY (separate clips; T_Male/Walker_A actor overlap disclosed) --------------------
    eval_gallery = _BenchGalleryStore()
    # Walkers A, B, D enrolled from SEPARATE clip face-demographics-walking.mp4 (Walker_C remains UNENROLLED!)
    enroll_from_video(eval_gallery, 10, "Walker_A", intel / "face-demographics-walking.mp4", [65, 80, 95])
    enroll_from_video(eval_gallery, 11, "Walker_B", intel / "face-demographics-walking.mp4", [265, 275, 285], x_range=(0, 640))
    enroll_from_video(eval_gallery, 12, "Walker_D", intel / "face-demographics-walking.mp4", [655, 670, 682])
    # Daniel enrolled from COMPLETELY SEPARATE clip vidyo4_720p_60fps.webm!
    enroll_from_video(eval_gallery, 13, "Daniel", derf / "vidyo4_720p_60fps.webm", [20, 60, 100])
    # Kristen enrolled from early frames (0..30); Sara (right side) remains UNENROLLED!
    enroll_from_video(eval_gallery, 14, "Kristen", derf / "KristenAndSara_1280x720_60.webm", [5, 20, 35], x_range=(0, 640))
    # FourPeople: enroll 2 people (left two seats) from frames 5..35; right 2 people remain UNENROLLED!
    enroll_from_video(eval_gallery, 15, "FourP_Left", derf / "FourPeople_1280x720_60.webm", [5, 20, 35], x_range=(0, 480))
    enroll_from_video(eval_gallery, 16, "FourP_MidLeft", derf / "FourPeople_1280x720_60.webm", [5, 20, 35], x_range=(480, 760))
    # Driver: enroll from clean early frontal frames (30..90), eval on separate turning/dim cabin segment!
    enroll_from_video(eval_gallery, 17, "Driver_1", intel / "driver-action-recognition.mp4", [30, 55, 80])

    eval_clips: list[dict[str, Any]] = [
        {
            "clip_id": "eval_doorway_normal",
            "category": "normal",
            "frames": read_video_frames(intel / "face-demographics-walking-and-pause.mp4", 40, 260, step=1),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_doorway_dim",
            "category": "dim",
            "frames": read_video_frames(intel / "face-demographics-walking-and-pause.mp4", 260, 440, step=1),
            "corrupt": "dim_025",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_doorway_occ",
            "category": "occlusion",
            "frames": read_video_frames(intel / "face-demographics-walking-and-pause.mp4", 660, 820, step=1),
            "corrupt": "occ_38",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_driver_rot_dim",
            "category": "head_rotation",
            "frames": read_video_frames(intel / "driver-action-recognition.mp4", 400, 820, step=3),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_vidyo1_multi",
            "category": "multi_face",
            "frames": read_video_frames(derf / "vidyo1_720p_60fps.webm", 0, 240, step=2),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_kristen_sara_dim",
            "category": "dim",
            "frames": read_video_frames(derf / "KristenAndSara_1280x720_60.webm", 200, 440, step=2),
            "corrupt": "dim_blur",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_fourpeople_multi_dim",
            "category": "multi_face",
            "frames": read_video_frames(derf / "FourPeople_1280x720_60.webm", 200, 440, step=2),
            "corrupt": "dim_025",
            "empty": False,
            "forced_unenrolled": False,
        },
        {
            "clip_id": "eval_classroom_small",
            "category": "distant_small",
            "frames": read_video_frames(intel / "classroom.mp4", 100, 400, step=3),
            "corrupt": "none",
            "empty": False,
            "forced_unenrolled": True,
        },
        {
            "clip_id": "eval_empty_scenes",
            "category": "empty",
            "frames": (
                read_video_frames(stress / "empty_dark_020x.mp4", 50, 105, step=1)
                + read_video_frames(intel / "face-demographics-walking-and-pause.mp4", 0, 35, step=1)
            ),
            "corrupt": "none",
            "empty": True,
            "forced_unenrolled": False,
        },
    ]

    return tune_gallery, tune_clips, eval_gallery, eval_clips


def cache_clip_outputs(
    clips: list[dict[str, Any]],
    gallery: FaissFaceGallery,
    det_10g: OnnxCpuBackend,
    det_500m: OnnxCpuBackend,
    det_25g: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    *,
    conf_thresh: float = 0.45,
    luma_thresh: float = 65.0,
) -> tuple[list[CachedFrame], list[tuple[str, str, np.ndarray]]]:
    """Cache causal per-frame 500M/2.5G outputs and clean-frame 10G/ArcFace model-generated reference pseudo-labels."""
    cached: list[CachedFrame] = []
    eval_bgrs: list[tuple[str, str, np.ndarray]] = []
    for clip in clips:
        cid = clip["clip_id"]
        cat = clip["category"]
        corrupt = clip["corrupt"]
        is_empty = clip["empty"]
        forced_unenrolled = clip["forced_unenrolled"]
        raw_frames: list[np.ndarray] = clip["frames"]

        for fi, clean_bgr in enumerate(raw_frames):
            gt_boxes: list[GTBox] = []
            if not is_empty:
                dets_gt, _ = run_detector_raw(det_10g, clean_bgr, (640, 640), conf_thresh=0.55)
                for gi, d in enumerate(dets_gt):
                    bw = float(d.bbox[2] - d.bbox[0])
                    bh = float(d.bbox[3] - d.bbox[1])
                    if min(bw, bh) < 18.0:
                        continue
                    if forced_unenrolled:
                        gt_boxes.append(GTBox(bbox=d.bbox.copy(), identity=f"UNENROLLED:{cid}_{gi}", is_enrolled=False))
                    else:
                        crop, _ = align_face(clean_bgr, d.landmarks, image_size=112)
                        emb = embedder.embed(crop)
                        m = gallery.query(emb, threshold=0.45)
                        if m.outcome == "match":
                            gt_boxes.append(GTBox(bbox=d.bbox.copy(), identity=m.label, is_enrolled=True))
                        else:
                            gt_boxes.append(GTBox(bbox=d.bbox.copy(), identity=f"UNENROLLED:{cid}_{gi}", is_enrolled=False))

            # Build actual input frame seen by all 5 evaluated detectors (NEVER sees clean GT)
            if corrupt == "dim_025":
                in_bgr = apply_dimming(clean_bgr, gain=0.25)
            elif corrupt == "dim_blur":
                in_bgr = apply_motion_blur_and_dim(clean_bgr, gain=0.32, ksize=5)
            elif corrupt == "occ_38":
                in_bgr = apply_deterministic_occlusion(clean_bgr, [g.bbox for g in gt_boxes], fi, coverage=0.38)
            else:
                in_bgr = clean_bgr

            mean_luma, thumb = compute_fast_luma_and_thumb(in_bgr)
            apply_clahe = bool(mean_luma < luma_thresh)

            dets_500, raw_max_500 = run_detector_raw(
                det_500m, in_bgr, (640, 384), conf_thresh=conf_thresh, apply_clahe=apply_clahe
            )
            embs_500 = embed_dets(embedder, in_bgr, dets_500)

            dets_25, _ = run_detector_raw(
                det_25g, in_bgr, (640, 384), conf_thresh=conf_thresh, apply_clahe=apply_clahe
            )
            embs_25 = embed_dets(embedder, in_bgr, dets_25)

            cached.append(
                CachedFrame(
                    clip_id=cid,
                    category=cat,
                    frame_idx=fi,
                    gt_boxes=gt_boxes,
                    mean_luma=mean_luma,
                    thumb=thumb,
                    dets_500m=dets_500,
                    raw_max_500m=raw_max_500,
                    embs_500m=embs_500,
                    dets_25g=dets_25,
                    embs_25g=embs_25,
                )
            )
            eval_bgrs.append((cid, cat, in_bgr))
    return cached, eval_bgrs


def evaluate_policy_on_cached(
    frames: list[CachedFrame],
    gallery: FaissFaceGallery,
    *,
    mode: str,
    conf_thresh: float = 0.45,
    match_thresh: float = 0.45,
    uncertain_thresh: float = 0.50,
    instability_thresh: float = 0.08,
    window_frames: int = 20,
    max_retries_per_window: int = 3,
    min_gap_frames: int = 2,
    live_embed_cadence: int = 3,
) -> dict[str, Any]:
    """Causally evaluate strategy A/B/C/D/E on cached detector outputs with zero future leakage."""
    tracker = PerTrackTemporalMemory()
    controller: BoundedRetryController | None = None
    symmetric_sel = False

    if mode == "C_conf_only":
        controller = BoundedRetryController(
            window_frames=window_frames,
            max_retries_per_window=max_retries_per_window,
            min_gap_frames=min_gap_frames,
            enable_landmark_instability=False,
            use_min_face_conf=True,
        )
        symmetric_sel = True
    elif mode == "D_conf_plus_landmark":
        controller = BoundedRetryController(
            window_frames=window_frames,
            max_retries_per_window=max_retries_per_window,
            min_gap_frames=min_gap_frames,
            enable_landmark_instability=True,
            instability_thresh=instability_thresh,
            use_min_face_conf=True,
        )
        symmetric_sel = True
    elif mode == "E_published_standard":
        controller = BoundedRetryController(
            window_frames=10,
            max_retries_per_window=2,
            min_gap_frames=2,
            enable_landmark_instability=False,
            use_min_face_conf=False,
        )
        symmetric_sel = False

    total_frames = len(frames)
    total_gt = 0
    total_tp_det = 0
    total_fp_det = 0
    total_enrolled_gt = 0
    total_enrolled_correct = 0
    total_enrolled_missed_det = 0
    total_enrolled_detected_unknown = 0
    total_enrolled_wrong = 0
    total_unenrolled_gt = 0
    total_unenrolled_missed_det = 0
    total_unenrolled_detected_rejected = 0
    total_unenrolled_false_id = 0
    retries_executed = 0
    retry_reasons: dict[str, int] = {}
    unique_tracks_seen: set[tuple[str, int]] = set()
    distinct_enrolled_ids: set[str] = set()
    distinct_unenrolled_ids: set[str] = set()

    # Track time-to-first-correct-identity per (clip_id, enrolled_identity)
    first_appear_fi: dict[tuple[str, str], int] = {}
    first_correct_fi: dict[tuple[str, str], int] = {}

    by_cat: dict[str, dict[str, int]] = {}
    prev_clip: str | None = None

    for cf in frames:
        if cf.clip_id != prev_clip:
            tracker.reset()
            if controller is not None:
                controller.reset()
            prev_clip = cf.clip_id

        cat_stat = by_cat.setdefault(
            cf.category,
            {
                "frames": 0,
                "gt": 0,
                "tp_det": 0,
                "fp_det": 0,
                "enrolled_gt": 0,
                "enrolled_correct": 0,
                "enrolled_wrong": 0,
                "unenrolled_gt": 0,
                "unenrolled_false_id": 0,
                "retries": 0,
            },
        )
        cat_stat["frames"] += 1

        # Select detections & embeddings strictly causally
        if mode == "A_always_500m":
            final_dets = cf.dets_500m
            final_embs = cf.embs_500m
        elif mode == "B_always_25g":
            final_dets = cf.dets_25g
            final_embs = cf.embs_25g
            retries_executed += 1
            cat_stat["retries"] += 1
        else:
            assert controller is not None
            final_dets = cf.dets_500m
            final_embs = cf.embs_500m
            prov_max_instab: float | None = None
            if controller.enable_landmark_instability and len(cf.dets_500m) > 0:
                prov = tracker.peek_landmark_instability(cf.dets_500m)
                insts = [ins for (_t, ins, amb) in prov if (ins is not None and not amb)]
                if insts:
                    prov_max_instab = max(insts)
            reason = controller.evaluate(
                cf.dets_500m,
                cf.raw_max_500m,
                conf_thresh=conf_thresh,
                uncertain_thresh=uncertain_thresh,
                mean_luma=cf.mean_luma,
                thumb=cf.thumb,
                max_landmark_instability=prov_max_instab,
            )
            if reason is not None:
                retries_executed += 1
                cat_stat["retries"] += 1
                retry_reasons[reason] = retry_reasons.get(reason, 0) + 1
                dets2 = cf.dets_25g
                if symmetric_sel:
                    prev_mean = float(np.mean([float(d.score) for d in cf.dets_500m])) if cf.dets_500m else 0.0
                    new_mean = float(np.mean([float(d.score) for d in dets2])) if dets2 else 0.0
                    if len(dets2) > len(cf.dets_500m) or (
                        len(dets2) > 0 and len(dets2) == len(cf.dets_500m) and new_mean >= prev_mean - 0.02
                    ):
                        final_dets = dets2
                        final_embs = cf.embs_25g
                else:
                    prev_max = max((float(d.score) for d in cf.dets_500m), default=0.0)
                    new_max = max((float(d.score) for d in dets2), default=0.0)
                    if (len(cf.dets_500m) == 0 and len(dets2) > 0) or (len(dets2) > 0 and new_max > prev_max + 0.05):
                        final_dets = dets2
                        final_embs = cf.embs_25g
            controller.observe_final_detections(final_dets)

        # Advance tracker EXACTLY ONCE per frame on final_dets
        assignments = tracker.step(final_dets)
        pred_labels: list[str] = []
        pred_outcomes: list[str] = []
        for det, emb, (tid, _instab, is_new, is_reacq, is_cross) in zip(final_dets, final_embs, assignments):
            unique_tracks_seen.add((cf.clip_id, tid))
            uncertain = bool(det.score < 0.50)
            need_refresh, _ = tracker.should_refresh_embedding(
                tid,
                cadence=live_embed_cadence,
                gallery_version=1,
                uncertain=uncertain,
                is_new=is_new,
                is_reacquired=is_reacq,
                is_crossing=is_cross,
            )
            if not need_refresh:
                cached_id = tracker.get_cached_identity(tid)
                if cached_id is not None:
                    pred_outcomes.append(cached_id[0])
                    pred_labels.append(cached_id[1])
                    continue
            m = gallery.query(emb, threshold=match_thresh)
            outcome = "match" if m.outcome == "match" else "unknown"
            label = m.label if outcome == "match" else "Unknown"
            tracker.update_fresh_identity(
                tid,
                outcome=outcome,
                label=label,
                person_id=m.person_id if outcome == "match" else None,
                match_score=m.score,
                gallery_version=1,
            )
            pred_outcomes.append(outcome)
            pred_labels.append(label)

        # Score against GT (strictly evaluation-only!)
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        # Greedy IoU >= 0.50 matching
        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(cf.gt_boxes):
            if g.is_enrolled:
                distinct_enrolled_ids.add(g.identity)
                key = (cf.clip_id, g.identity)
                if key not in first_appear_fi:
                    first_appear_fi[key] = cf.frame_idx
            else:
                distinct_unenrolled_ids.add(g.identity)
            for pi, d in enumerate(final_dets):
                iou = compute_box_iou(g.bbox, d.bbox)
                if iou >= 0.50:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda x: x[0], reverse=True)
        gt_to_pred: dict[int, int] = {}
        for iou, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            gt_to_pred[gi] = pi

        total_gt += len(cf.gt_boxes)
        total_tp_det += len(matched_gt)
        fp_here = len(final_dets) - len(matched_pred)
        total_fp_det += fp_here
        cat_stat["gt"] += len(cf.gt_boxes)
        cat_stat["tp_det"] += len(matched_gt)
        cat_stat["fp_det"] += fp_here

        for gi, g in enumerate(cf.gt_boxes):
            pi = gt_to_pred.get(gi)
            if g.is_enrolled:
                total_enrolled_gt += 1
                cat_stat["enrolled_gt"] += 1
                if pi is None:
                    total_enrolled_missed_det += 1
                else:
                    if pred_outcomes[pi] == "match" and pred_labels[pi] == g.identity:
                        total_enrolled_correct += 1
                        cat_stat["enrolled_correct"] += 1
                        key = (cf.clip_id, g.identity)
                        if key not in first_correct_fi:
                            first_correct_fi[key] = cf.frame_idx
                    elif pred_outcomes[pi] == "match":
                        total_enrolled_wrong += 1
                        cat_stat["enrolled_wrong"] += 1
                    else:
                        total_enrolled_detected_unknown += 1
            else:
                total_unenrolled_gt += 1
                cat_stat["unenrolled_gt"] += 1
                if pi is None:
                    total_unenrolled_missed_det += 1
                elif pred_outcomes[pi] != "match":
                    total_unenrolled_detected_rejected += 1
                else:
                    total_unenrolled_false_id += 1
                    cat_stat["unenrolled_false_id"] += 1

    ttfc_frames = [
        first_correct_fi[k] - first_appear_fi[k]
        for k in first_appear_fi
        if k in first_correct_fi
    ]
    false_id_total = total_enrolled_wrong + total_unenrolled_false_id
    false_id_denom = total_enrolled_gt + total_unenrolled_gt

    cat_summary = {}
    for cname, cs in sorted(by_cat.items()):
        cat_summary[cname] = {
            "frames": cs["frames"],
            "gt_faces": cs["gt"],
            "det_recall": round(cs["tp_det"] / max(1, cs["gt"]), 4) if cs["gt"] > 0 else None,
            "fppi": round(cs["fp_det"] / max(1, cs["frames"]), 4),
            "enrolled_gt": cs["enrolled_gt"],
            "correct_id_rate": round(cs["enrolled_correct"] / max(1, cs["enrolled_gt"]), 4) if cs["enrolled_gt"] > 0 else None,
            "false_ids": cs["enrolled_wrong"] + cs["unenrolled_false_id"],
            "retries": cs["retries"],
            "retry_rate_pct": round(100.0 * cs["retries"] / max(1, cs["frames"]), 2),
        }

    enrolled_detected = total_enrolled_gt - total_enrolled_missed_det
    unenrolled_detected = total_unenrolled_gt - total_unenrolled_missed_det
    return {
        "mode": mode,
        "frames": total_frames,
        "gt_faces": total_gt,
        "tp_detections": total_tp_det,
        "fp_detections": total_fp_det,
        "det_recall_iou50": round(total_tp_det / max(1, total_gt), 4),
        "fppi": round(total_fp_det / max(1, total_frames), 4),
        "enrolled_gt_faces": total_enrolled_gt,
        "enrolled_detected": enrolled_detected,
        "enrolled_missed_det": total_enrolled_missed_det,
        "enrolled_correct_ids": total_enrolled_correct,
        "correct_id_rate": round(total_enrolled_correct / max(1, total_enrolled_gt), 4),
        "correct_id_rate_of_detected": round(total_enrolled_correct / max(1, enrolled_detected), 4),
        "enrolled_detected_unknown": total_enrolled_detected_unknown,
        "enrolled_unknown_or_missed": total_enrolled_missed_det + total_enrolled_detected_unknown,
        "enrolled_wrong_ids": total_enrolled_wrong,
        "unenrolled_gt_faces": total_unenrolled_gt,
        "unenrolled_detected": unenrolled_detected,
        "unenrolled_missed_det": total_unenrolled_missed_det,
        "unenrolled_detected_rejected_unknown": total_unenrolled_detected_rejected,
        "unenrolled_rejection_rate_of_detected": round(
            total_unenrolled_detected_rejected / max(1, unenrolled_detected), 4
        ),
        "unenrolled_false_ids": total_unenrolled_false_id,
        "false_id_count": false_id_total,
        "false_id_denominator": false_id_denom,
        "false_id_detected_denominator": enrolled_detected + unenrolled_detected,
        "mean_ttfc_frames": round(float(np.mean(ttfc_frames)), 2) if ttfc_frames else None,
        "mean_ttfc_s_at_20fps": round(float(np.mean(ttfc_frames)) / 20.0, 3) if ttfc_frames else None,
        "tracks_identified_count": len(ttfc_frames),
        "tracks_expected_count": len(first_appear_fi),
        "unique_tracker_tracks": len(unique_tracks_seen),
        "distinct_enrolled_identities": len(distinct_enrolled_ids),
        "distinct_unenrolled_identities": len(distinct_unenrolled_ids),
        "retries_executed": retries_executed,
        "retry_rate_pct": round(100.0 * retries_executed / max(1, total_frames), 2),
        "retry_reasons": retry_reasons,
        "by_category": cat_summary,
    }


def calibrate_on_tuning(
    tune_frames: list[CachedFrame],
    tune_gallery: FaissFaceGallery,
    *,
    target_budget_pct: float = 15.0,
) -> dict[str, Any]:
    """Grid-search thresholds exclusively on Tuning Split to hit target budget (<= target_budget_pct)."""
    window = 20
    max_per_win = max(1, int(round(window * (target_budget_pct / 100.0))))

    # Calibrate C (confidence-only): pick uncertain_thresh maximizing det_recall + correct_id_rate within budget
    best_c = None
    for u_th in [0.48, 0.52, 0.56, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        res = evaluate_policy_on_cached(
            tune_frames,
            tune_gallery,
            mode="C_conf_only",
            uncertain_thresh=u_th,
            window_frames=window,
            max_retries_per_window=max_per_win,
            min_gap_frames=2,
        )
        # Prefer closest to target budget without wildly exceeding, and highest combined quality
        budget_pen = abs(res["retry_rate_pct"] - target_budget_pct)
        score = res["det_recall_iou50"] * 1.0 + res["correct_id_rate"] * 1.0 - 0.002 * budget_pen
        cand = {
            "uncertain_thresh": u_th,
            "window_frames": window,
            "max_retries_per_window": max_per_win,
            "tune_retry_rate_pct": res["retry_rate_pct"],
            "tune_det_recall": res["det_recall_iou50"],
            "tune_correct_id_rate": res["correct_id_rate"],
            "tune_score": round(score, 5),
        }
        if best_c is None or cand["tune_score"] > best_c["tune_score"]:
            best_c = cand

    # Calibrate D (confidence + landmark instability): joint grid on tuning split!
    best_d = None
    for u_th in [0.48, 0.52, 0.56, 0.60, 0.65, 0.70, 0.75]:
        for inst_th in [0.03, 0.045, 0.06, 0.08, 0.10, 0.13, 0.16]:
            res = evaluate_policy_on_cached(
                tune_frames,
                tune_gallery,
                mode="D_conf_plus_landmark",
                uncertain_thresh=u_th,
                instability_thresh=inst_th,
                window_frames=window,
                max_retries_per_window=max_per_win,
                min_gap_frames=2,
            )
            # Require landmark trigger to actually participate on tuning split!
            lm_used = res["retry_reasons"].get("landmark_instability", 0)
            if lm_used == 0:
                continue
            budget_pen = abs(res["retry_rate_pct"] - target_budget_pct)
            score = res["det_recall_iou50"] * 1.0 + res["correct_id_rate"] * 1.0 - 0.002 * budget_pen
            cand = {
                "uncertain_thresh": u_th,
                "instability_thresh": inst_th,
                "window_frames": window,
                "max_retries_per_window": max_per_win,
                "tune_retry_rate_pct": res["retry_rate_pct"],
                "tune_landmark_triggers": lm_used,
                "tune_det_recall": res["det_recall_iou50"],
                "tune_correct_id_rate": res["correct_id_rate"],
                "tune_score": round(score, 5),
            }
            if best_d is None or cand["tune_score"] > best_d["tune_score"]:
                best_d = cand

    return {"target_budget_pct": target_budget_pct, "C_conf_only": best_c, "D_conf_plus_landmark": best_d}


def measure_real_onboard_latency(
    eval_bgrs: list[tuple[str, str, np.ndarray]],
    eval_gallery: FaissFaceGallery,
    models_dir: Path,
    *,
    mode: str,
    uncertain_thresh: float = 0.50,
    instability_thresh: float = 0.08,
    window_frames: int = 20,
    max_retries_per_window: int = 3,
    max_frames: int = 240,
) -> dict[str, Any]:
    """Run REAL uncached Orange Pi CPU inference (6T det / 4T emb, spinning off) to measure true latency & FPS."""
    det_model = "scrfd_2.5g" if mode == "B_always_25g" else "scrfd_500m"
    dm = FallbackDetectorManager(
        onnx_det_path=models_dir / "scrfd_500m_bnkps_640x384.onnx",
        ncnn_param_path=models_dir / "missing.param",
        ncnn_bin_path=models_dir / "missing.bin",
        preferred_backend=BACKEND_CPU_ONNX,
        detector_model=det_model,
        input_size="640x384",
        cpu_threads=6,
        cpu_allow_spinning=False,
    )
    emb = ArcFaceOnnxEmbedder(models_dir / "w600k_mbf.onnx", intra_op_num_threads=4, allow_spinning=False)
    pipe = RecognitionPipeline(detector_manager=dm, embedder=emb, gallery_store=eval_gallery)
    tracker = PerTrackTemporalMemory()

    enable_retry = mode in ("C_conf_only", "D_conf_plus_landmark", "E_published_standard")
    symmetric_sel = mode in ("C_conf_only", "D_conf_plus_landmark")
    controller: BoundedRetryController | None = None
    if mode == "C_conf_only":
        controller = BoundedRetryController(
            window_frames=window_frames,
            max_retries_per_window=max_retries_per_window,
            min_gap_frames=2,
            enable_landmark_instability=False,
            use_min_face_conf=True,
        )
    elif mode == "D_conf_plus_landmark":
        controller = BoundedRetryController(
            window_frames=window_frames,
            max_retries_per_window=max_retries_per_window,
            min_gap_frames=2,
            enable_landmark_instability=True,
            instability_thresh=instability_thresh,
            use_min_face_conf=True,
        )
    elif mode == "E_published_standard":
        controller = BoundedRetryController(
            window_frames=10,
            max_retries_per_window=2,
            min_gap_frames=2,
            enable_landmark_instability=False,
            use_min_face_conf=False,
        )

    settings = PipelineSettings(
        det_conf_thresh=0.45,
        nms_thresh=0.40,
        match_thresh=0.45,
        uncertain_det_thresh=uncertain_thresh if mode in ("C_conf_only", "D_conf_plus_landmark") else 0.50,
        gated_low_light_clahe=True,
        enable_bounded_retry=enable_retry,
    )

    # Sample evenly across all held-out clips so timing reflects the full difficulty mix!
    step = max(1, len(eval_bgrs) // max_frames)
    sample_seq = eval_bgrs[::step][:max_frames]

    # Warmup 5 frames
    for _, _, f in sample_seq[:5]:
        pipe.analyze_frame(f, settings, tracker=None, live_embed_cadence=1)

    tracker.reset()
    if controller is not None:
        controller.reset()

    total_ms_list: list[float] = []
    det_ms_list: list[float] = []
    temps: list[float] = []
    retries = 0
    prev_cid: str | None = None

    t0 = time.perf_counter()
    for i, (cid, _cat, bgr) in enumerate(sample_seq):
        if cid != prev_cid:
            tracker.reset()
            if controller is not None:
                controller.reset()
            prev_cid = cid
        res = pipe.analyze_frame(
            bgr,
            settings,
            tracker=tracker,
            live_embed_cadence=3,
            retry_controller=controller,
            symmetric_secondary_selection=symmetric_sel,
        )
        total_ms_list.append(res.total_ms)
        det_ms_list.append(res.detect_ms)
        if res.retry_attempted or mode == "B_always_25g":
            retries += 1
        if i % 30 == 0:
            tc = read_soc_temp_c()
            if tc is not None:
                temps.append(tc)
    elapsed_s = time.perf_counter() - t0
    dm.close()

    return {
        "timed_frames": len(sample_seq),
        "elapsed_s": round(elapsed_s, 2),
        "e2e_fps": round(len(sample_seq) / max(1e-6, elapsed_s), 2),
        "total_median_ms": round(float(np.median(total_ms_list)), 2),
        "total_p95_ms": round(float(np.percentile(total_ms_list, 95)), 2),
        "detect_median_ms": round(float(np.median(det_ms_list)), 2),
        "detect_p95_ms": round(float(np.percentile(det_ms_list, 95)), 2),
        "timed_retries": retries,
        "timed_retry_rate_pct": round(100.0 * retries / max(1, len(sample_seq)), 2),
        "peak_soc_temp_c": max(temps) if temps else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1 Landmark-Aware Adaptive Model Selection Benchmark (CPU FP32)"
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path(os.environ.get("SCRFD_DATASETS_DIR", "datasets")),
        help="Root directory containing intel_sample_videos/ and derf_720p/ (or set SCRFD_DATASETS_DIR).",
    )
    parser.add_argument(
        "--stress-dir",
        type=Path,
        default=None,
        help="Optional directory containing empty_dark_020x.mp4 (defaults to <datasets-dir>/phase6_stress).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("SCRFD_MODELS_DIR", "models")),
        help="Directory containing SCRFD and ArcFace ONNX models (or set SCRFD_MODELS_DIR).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/adaptive_selection_results.json"),
        help="Output JSON path for benchmark metrics (default: results/adaptive_selection_results.json).",
    )
    parser.add_argument(
        "--reuse-timing-from",
        type=Path,
        default=None,
        help="Optional existing JSON whose measured onboard_timing block should be preserved without re-running the 200-frame timing pass.",
    )
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading ONNX models (10G pseudo-label ref, 500M primary, 2.5G secondary, ArcFace MBF)...")
    det_10g = OnnxCpuBackend(args.models_dir / "scrfd_10g_bnkps_640x640.onnx", intra_op_num_threads=6, allow_spinning=False)
    det_500m = OnnxCpuBackend(args.models_dir / "scrfd_500m_bnkps_640x384.onnx", intra_op_num_threads=6, allow_spinning=False)
    det_25g = OnnxCpuBackend(args.models_dir / "scrfd_2.5g_bnkps_640x384.onnx", intra_op_num_threads=6, allow_spinning=False)
    embedder = ArcFaceOnnxEmbedder(args.models_dir / "w600k_mbf.onnx", intra_op_num_threads=4, allow_spinning=False)

    print("[2/5] Building separate Tuning and Held-Out Evaluation clip splits (T_Male/Walker_A overlap disclosed)...")
    tune_gallery, tune_clips, eval_gallery, eval_clips = build_split_galleries_and_clips(
        args.datasets_dir, det_10g, embedder, stress_dir=args.stress_dir
    )

    print(f"  Caching Tuning Split ({sum(len(c['frames']) for c in tune_clips)} frames across {len(tune_clips)} clips)...")
    tune_cached, _ = cache_clip_outputs(tune_clips, tune_gallery, det_10g, det_500m, det_25g, embedder)
    print(f"  Caching Held-Out Split ({sum(len(c['frames']) for c in eval_clips)} frames across {len(eval_clips)} clips)...")
    eval_cached, eval_bgrs = cache_clip_outputs(eval_clips, eval_gallery, det_10g, det_500m, det_25g, embedder)

    det_10g.close()
    det_500m.close()
    det_25g.close()

    print("[3/5] Calibrating thresholds EXCLUSIVELY on Tuning Split (target 15% + budget curve 5/10/15/20/30%)...")
    cal_15 = calibrate_on_tuning(tune_cached, tune_gallery, target_budget_pct=15.0)
    print("  Frozen 15% tuning calibration:", json.dumps(cal_15, indent=2))

    # Evaluate A, B, C, D, E on FROZEN thresholds on Held-Out Evaluation Split
    print("[4/5] Evaluating A, B, C, D, E on Held-Out Split (frozen thresholds, zero retuning)...")
    c_cfg = cal_15["C_conf_only"]
    d_cfg = cal_15["D_conf_plus_landmark"]

    eval_modes = {
        "A_always_500m": evaluate_policy_on_cached(eval_cached, eval_gallery, mode="A_always_500m"),
        "B_always_25g": evaluate_policy_on_cached(eval_cached, eval_gallery, mode="B_always_25g"),
        "C_conf_only": evaluate_policy_on_cached(
            eval_cached,
            eval_gallery,
            mode="C_conf_only",
            uncertain_thresh=c_cfg["uncertain_thresh"],
            window_frames=c_cfg["window_frames"],
            max_retries_per_window=c_cfg["max_retries_per_window"],
        ),
        "D_conf_plus_landmark": evaluate_policy_on_cached(
            eval_cached,
            eval_gallery,
            mode="D_conf_plus_landmark",
            uncertain_thresh=d_cfg["uncertain_thresh"],
            instability_thresh=d_cfg["instability_thresh"],
            window_frames=d_cfg["window_frames"],
            max_retries_per_window=d_cfg["max_retries_per_window"],
        ),
        "E_published_standard": evaluate_policy_on_cached(
            eval_cached,
            eval_gallery,
            mode="E_published_standard",
            uncertain_thresh=0.50,
        ),
    }

    # Compute additional correct detections recovered per 100 secondary-detector calls vs A_always_500m
    base_tp = eval_modes["A_always_500m"]["tp_detections"]
    for mname, mres in eval_modes.items():
        extra_tp = mres["tp_detections"] - base_tp
        rc = mres["retries_executed"]
        mres["extra_tp_vs_500m"] = extra_tp
        mres["extra_tp_per_100_retries"] = round(100.0 * extra_tp / rc, 2) if rc > 0 else 0.0

    # Also run budget sweep (5%, 10%, 15%, 20%, 30%) calibrated strictly on tuning split!
    budget_curve: list[dict[str, Any]] = []
    for bpct in [5.0, 10.0, 15.0, 20.0, 30.0]:
        cal_b = cal_15 if bpct == 15.0 else calibrate_on_tuning(tune_cached, tune_gallery, target_budget_pct=bpct)
        bc = cal_b["C_conf_only"]
        bd = cal_b["D_conf_plus_landmark"]
        res_c = evaluate_policy_on_cached(
            eval_cached,
            eval_gallery,
            mode="C_conf_only",
            uncertain_thresh=bc["uncertain_thresh"],
            window_frames=bc["window_frames"],
            max_retries_per_window=bc["max_retries_per_window"],
        )
        res_d = evaluate_policy_on_cached(
            eval_cached,
            eval_gallery,
            mode="D_conf_plus_landmark",
            uncertain_thresh=bd["uncertain_thresh"],
            instability_thresh=bd["instability_thresh"],
            window_frames=bd["window_frames"],
            max_retries_per_window=bd["max_retries_per_window"],
        )
        budget_curve.append(
            {
                "target_budget_pct": bpct,
                "C_conf_only": {
                    "uncertain_thresh": bc["uncertain_thresh"],
                    "retry_rate_pct": res_c["retry_rate_pct"],
                    "retries_executed": res_c["retries_executed"],
                    "det_recall_iou50": res_c["det_recall_iou50"],
                    "correct_id_rate": res_c["correct_id_rate"],
                    "false_id_count": res_c["false_id_count"],
                },
                "D_conf_plus_landmark": {
                    "uncertain_thresh": bd["uncertain_thresh"],
                    "instability_thresh": bd["instability_thresh"],
                    "retry_rate_pct": res_d["retry_rate_pct"],
                    "retries_executed": res_d["retries_executed"],
                    "det_recall_iou50": res_d["det_recall_iou50"],
                    "correct_id_rate": res_d["correct_id_rate"],
                    "false_id_count": res_d["false_id_count"],
                    "landmark_triggers": res_d["retry_reasons"].get("landmark_instability", 0),
                },
            }
        )

    # Also run matched-threshold C vs D isolation at identical confidence threshold (d_cfg["uncertain_thresh"])
    # and identical retry cap (3/20, min_gap=2) — frozen settings, zero eval-set retuning!
    matched_thresh_c = evaluate_policy_on_cached(
        eval_cached,
        eval_gallery,
        mode="C_conf_only",
        uncertain_thresh=d_cfg["uncertain_thresh"],
        window_frames=d_cfg["window_frames"],
        max_retries_per_window=d_cfg["max_retries_per_window"],
    )
    matched_thresh_c["extra_tp_vs_500m"] = matched_thresh_c["tp_detections"] - base_tp
    matched_thresh_c["extra_tp_per_100_retries"] = (
        round(100.0 * matched_thresh_c["extra_tp_vs_500m"] / matched_thresh_c["retries_executed"], 2)
        if matched_thresh_c["retries_executed"] > 0
        else 0.0
    )
    matched_threshold_isolation = {
        "shared_uncertain_thresh": d_cfg["uncertain_thresh"],
        "shared_window_frames": d_cfg["window_frames"],
        "shared_max_retries_per_window": d_cfg["max_retries_per_window"],
        "d_instability_thresh": d_cfg["instability_thresh"],
        "C_conf_only_matched_thresh": matched_thresh_c,
        "D_conf_plus_landmark": eval_modes["D_conf_plus_landmark"],
    }

    # Step 5: Measure REAL uncached Orange Pi CPU inference latency & FPS for A, B, C, D, E
    prev_timing: dict[str, Any] = {}
    if args.reuse_timing_from is not None and args.reuse_timing_from.is_file():
        prev_data = json.loads(args.reuse_timing_from.read_text(encoding="utf-8"))
        for k, v in prev_data.get("held_out_results", {}).items():
            if isinstance(v, dict) and "onboard_timing" in v:
                prev_timing[k] = v["onboard_timing"]

    if len(prev_timing) == 5:
        print("[5/5] Preserving existing uncached 200-frame Orange Pi CPU timing sample from", args.reuse_timing_from)
        for mname, t_res in prev_timing.items():
            eval_modes[mname]["onboard_timing"] = t_res
    else:
        print("[5/5] Measuring REAL uncached Orange Pi CPU inference latency (6T det / 4T emb) for A, B, C, D, E...")
        timing_params = {
            "A_always_500m": {},
            "B_always_25g": {},
            "C_conf_only": {
                "uncertain_thresh": c_cfg["uncertain_thresh"],
                "window_frames": c_cfg["window_frames"],
                "max_retries_per_window": c_cfg["max_retries_per_window"],
            },
            "D_conf_plus_landmark": {
                "uncertain_thresh": d_cfg["uncertain_thresh"],
                "instability_thresh": d_cfg["instability_thresh"],
                "window_frames": d_cfg["window_frames"],
                "max_retries_per_window": d_cfg["max_retries_per_window"],
            },
            "E_published_standard": {},
        }
        for mname, kw in timing_params.items():
            t_res = measure_real_onboard_latency(eval_bgrs, eval_gallery, args.models_dir, mode=mname, max_frames=200, **kw)
            eval_modes[mname]["onboard_timing"] = t_res

    for mname, mres in eval_modes.items():
        t_res = mres["onboard_timing"]
        print(
            f"  {mname:22s}: recall={mres['det_recall_iou50']:.4f} ({mres['tp_detections']}/{mres['gt_faces']}) "
            f"id_rate={mres['correct_id_rate']:.4f} "
            f"un_det_rej={mres['unenrolled_detected_rejected_unknown']}/{mres['unenrolled_detected']} (missed={mres['unenrolled_missed_det']}) "
            f"false_ids={mres['false_id_count']} "
            f"retry={mres['retry_rate_pct']:5.2f}% ({mres['retries_executed']}) "
            f"FPS={t_res['e2e_fps']:5.2f}"
        )
    print(
        f"  [Matched-Threshold Isolation @ conf<{d_cfg['uncertain_thresh']}] "
        f"C_matched: tp={matched_thresh_c['tp_detections']} (recall={matched_thresh_c['det_recall_iou50']:.4f}), "
        f"retries={matched_thresh_c['retries_executed']} ({matched_thresh_c['retry_rate_pct']:.2f}%) | "
        f"D: tp={eval_modes['D_conf_plus_landmark']['tp_detections']} (recall={eval_modes['D_conf_plus_landmark']['det_recall_iou50']:.4f}), "
        f"retries={eval_modes['D_conf_plus_landmark']['retries_executed']} ({eval_modes['D_conf_plus_landmark']['retry_rate_pct']:.2f}%)"
    )

    output = {
        "metadata": {
            "hardware": "Orange Pi 5 Pro (RK3588S, 16 GB RAM, CPU ONNX FP32 6T det / 4T emb, spinning off)",
            "detector_primary": "SCRFD-500M (640x384)",
            "detector_secondary": "SCRFD-2.5G (640x384)",
            "reference_pseudo_labels": (
                "Model-generated reference pseudo-labels: SCRFD-10G (640x640) boxes and ArcFace/FAISS clean-frame "
                "identity assignments on uncorrupted source frames (0 boxes on empty controls); distinct from "
                "independently human-annotated WIDER FACE and COFW detection benchmarks."
            ),
            "embedder": "w600k_mbf.onnx (512-D MobileFaceNet ArcFace, cosine threshold=0.45)",
            "tuning_frames": len(tune_cached),
            "tuning_clips": [c["clip_id"] for c in tune_clips],
            "eval_frames": len(eval_cached),
            "eval_clips": [c["clip_id"] for c in eval_clips],
            "identity_disjoint_note": (
                "Tuning and evaluation galleries have distinct clip sources and labels; however, manual audit "
                "revealed Intel actor overlap between tuning clip T_Male (without glasses) and eval clip Walker_A "
                "(with glasses) across different recordings."
            ),
        },
        "tuning_calibration_15pct": cal_15,
        "held_out_results": eval_modes,
        "matched_threshold_isolation": matched_threshold_isolation,
        "budget_curve": budget_curve,
    }
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 1 benchmark results to {args.out_json}")


if __name__ == "__main__":
    main()
