#!/usr/bin/env python3
"""Deterministic controlled-occlusion benchmark & live 720p 20 FPS HTTPS streamed-replay evaluator.

Coverage is explicitly computed as box-area coverage:
    overlap_area(occluder_mask, ref_face_box) / area(ref_face_box)

Supports strictly disjoint Tuning vs Holdout splits (separate identities and separate source clips;
enrollment from separate clean source clips; includes unenrolled people absent from the gallery and
empty control clips). Resets tracking state between clips and gives the live app ONLY raw video frames.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import ssl
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scrfd_edge.backends import OnnxCpuBackend
from scrfd_edge.consistency import compute_box_iou
from scrfd_edge.decoder import decode_scrfd_outputs
from scrfd_edge.embedder import ArcFaceOnnxEmbedder
from scrfd_edge.gallery import OUTCOME_MATCH
from scrfd_edge.preprocess import preprocess_image_nchw, remap_detections
from scrfd_edge.webapp.db import Database
from scrfd_edge.webapp.gallery_store import ManagedGalleryStore
from scrfd_edge.webapp.pipeline import (
    BACKEND_CPU_ONNX,
    MODEL_SCRFD_25G,
    MODEL_SCRFD_500M,
    PRESET_QUALITY,
    PRESET_STANDARD,
    BoundedRetryController,
    FallbackDetectorManager,
    PerTrackTemporalMemory,
    PipelineSettings,
    RecognitionPipeline,
)

# Coverage bands: (band_name, target_box_area_coverage, lo_exclusive, hi_inclusive)
COVERAGE_BANDS: tuple[tuple[str, float, float, float], ...] = (
    ("0%", 0.00, -1.0, 0.00),
    (">0-10%", 0.07, 0.00, 0.10),
    (">10-25%", 0.18, 0.10, 0.25),
    (">25-40%", 0.33, 0.25, 0.40),
    (">40-50%", 0.45, 0.40, 0.50),
)

PLACEMENTS: tuple[str, ...] = ("lower_face", "eye_region", "one_sided", "moving")
TEMPORAL_MODES: tuple[str, ...] = ("start_occluded", "become_occluded")


def compute_box_area_coverage(occ_rect: tuple[float, float, float, float], ref_box: tuple[float, float, float, float]) -> float:
    """Exact overlap between occluder rectangle and reference face box divided by reference face box area."""
    rx1, ry1, rx2, ry2 = ref_box
    ox1, oy1, ox2, oy2 = occ_rect
    ref_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    if ref_area <= 1e-6:
        return 0.0
    ix1, iy1 = max(rx1, ox1), max(ry1, oy1)
    ix2, iy2 = min(rx2, ox2), min(ry2, oy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / ref_area)


def make_occluder_rect(
    ref_box: tuple[float, float, float, float],
    *,
    target_cov: float,
    placement: str,
    frame_idx: int,
    total_frames: int,
    img_w: int,
    img_h: int,
    side_right: bool = False,
) -> tuple[float, float, float, float]:
    """Construct a deterministic occluder rectangle achieving exact target box-area coverage inside ref_box."""
    if target_cov <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    x1, y1, x2, y2 = [float(v) for v in ref_box]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cov = max(0.0, min(0.95, float(target_cov)))
    pad_out = 0.06 * w  # slight natural overhang outside face box without changing in-box coverage

    if placement == "lower_face":
        occ_h = cov * h
        ox1, ox2 = x1 - pad_out, x2 + pad_out
        oy1, oy2 = y2 - occ_h, y2 + pad_out
    elif placement == "eye_region":
        occ_h = cov * h
        eye_cy = y1 + 0.34 * h
        oy1 = max(y1, min(y2 - occ_h, eye_cy - 0.5 * occ_h))
        oy2 = oy1 + occ_h
        ox1, ox2 = x1 - pad_out, x2 + pad_out
    elif placement == "one_sided":
        occ_w = cov * w
        if side_right:
            ox1, ox2 = x2 - occ_w, x2 + pad_out
        else:
            ox1, ox2 = x1 - pad_out, x1 + occ_w
        oy1, oy2 = y1 - pad_out, y2 + pad_out
    elif placement == "moving":
        # Vertical occluder strip of width cov*w sweeping smoothly across the face box width
        occ_w = cov * w
        phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * float(frame_idx) / max(12.0, float(total_frames))))
        ox1 = x1 + phase * (w - occ_w)
        ox2 = ox1 + occ_w
        oy1, oy2 = y1 - pad_out, y2 + pad_out
    else:
        raise ValueError(f"Unsupported occlusion placement: {placement!r}")

    ox1 = max(0.0, min(float(img_w), ox1))
    oy1 = max(0.0, min(float(img_h), oy1))
    ox2 = max(0.0, min(float(img_w), ox2))
    oy2 = max(0.0, min(float(img_h), oy2))
    return (ox1, oy1, ox2, oy2)


def draw_textured_occluder(
    bgr: np.ndarray,
    occ_rect: tuple[float, float, float, float],
    *,
    seed: int,
) -> None:
    """In-place realistic matte textured occluder (deterministic per clip, avoids pure-black synthetic edge)."""
    ix1, iy1, ix2, iy2 = int(round(occ_rect[0])), int(round(occ_rect[1])), int(round(occ_rect[2])), int(round(occ_rect[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return
    rng = np.random.default_rng(seed)
    # Natural matte charcoal / slate fabric tone with subtle spatial texture
    base = rng.integers(38, 68, size=(1, 1, 3), dtype=np.int16)
    gh = max(2, (iy2 - iy1) // 4)
    gw = max(2, (ix2 - ix1) // 4)
    noise = rng.normal(0.0, 9.0, size=(gh, gw, 3))
    tex = cv2.resize(noise, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_LINEAR)
    patch = np.clip(base + tex, 15, 110).astype(np.uint8)
    bgr[iy1:iy2, ix1:ix2] = patch


def _fit_720p(fr: np.ndarray) -> np.ndarray:
    if (fr.shape[1], fr.shape[0]) == (1280, 720):
        return fr
    return cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_LINEAR)


def _read_video_slice(path: Path, start_f: int, end_f: int, step: int = 1) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames: list[np.ndarray] = []
    idx = start_f
    while idx < end_f:
        ok, fr = cap.read()
        if not ok:
            break
        if (idx - start_f) % step == 0:
            frames.append(_fit_720p(fr))
        idx += 1
    cap.release()
    return frames


def _read_frames_by_indices(path: Path, indices: list[int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            out.append(_fit_720p(fr))
    cap.release()
    return out


def extract_clean_reference_boxes(
    frames: list[np.ndarray],
    ref_detector: OnnxCpuBackend,
    *,
    role_rule: str,
) -> list[list[dict[str, Any]]]:
    """Run strong reference detector (SCRFD 10G) on UNOCCLUDED source frames to get GT boxes & identities.

    Strictly offline dataset metadata — NEVER passed to the evaluated app.
    """
    empty_rgb = np.empty((0, 0, 3), dtype=np.uint8)
    per_frame: list[list[dict[str, Any]]] = []
    for fr in frames:
        nchw, lb = preprocess_image_nchw(fr, (640, 384))
        raw = ref_detector.infer_raw(empty_rgb, nchw)
        dets = remap_detections(decode_scrfd_outputs(raw, (640, 384), 0.45, 0.40), lb)
        gt_list: list[dict[str, Any]] = []
        if role_rule == "empty":
            per_frame.append([])
            continue
        if role_rule.startswith("single_enrolled:"):
            ident = role_rule.split(":", 1)[1]
            if dets:
                d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": ident, "enrolled": True})
        elif role_rule.startswith("single_unenrolled:"):
            ident = role_rule.split(":", 1)[1]
            if dets:
                d = max(dets, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": ident, "enrolled": False})
        elif role_rule.startswith("dual_lr:"):
            # dual_lr:LeftId:RightId (left enrolled, right unenrolled)
            _, left_id, right_id = role_rule.split(":")
            for d in dets:
                cx = 0.5 * float(d.bbox[0] + d.bbox[2])
                if cx < 640.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": left_id, "enrolled": True})
                else:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": right_id, "enrolled": False})
        elif role_rule.startswith("dual_lr_un_en:"):
            # dual_lr_un_en:LeftId:RightId (left unenrolled, right enrolled; split at x=360)
            _, left_id, right_id = role_rule.split(":")
            for d in dets:
                cx = 0.5 * float(d.bbox[0] + d.bbox[2])
                if cx < 360.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": left_id, "enrolled": False})
                else:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": right_id, "enrolled": True})
        elif role_rule == "all_unenrolled_classroom":
            # Sort left-to-right to assign stable Classroom_1..4 labels
            for k, d in enumerate(sorted(dets, key=lambda x: float(x.bbox[0]))):
                gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": f"Classroom_{k+1}", "enrolled": False})
        elif role_rule.startswith("triple_vidyo1:"):
            # triple_vidyo1:LeftEn:CenterEn:RightUn (3-person meeting room, split at x=520 and x=860)
            # Note: Left person in vidyo1 is the same person as Vidyo4 (enrolled from separate vidyo4 video!).
            _, left_id, mid_id, right_id = role_rule.split(":")
            for d in dets:
                cx = 0.5 * float(d.bbox[0] + d.bbox[2])
                if cx < 520.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": left_id, "enrolled": True})
                elif cx < 860.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": mid_id, "enrolled": True})
                else:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": right_id, "enrolled": False})
        elif role_rule.startswith("kristen_sara:"):
            _, left_id, right_id = role_rule.split(":")
            for d in dets:
                w = float(d.bbox[2] - d.bbox[0])
                if w < 80.0:
                    continue  # ignore small background conference banner faces
                cx = 0.5 * float(d.bbox[0] + d.bbox[2])
                if cx < 550.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": left_id, "enrolled": True})
                elif cx >= 800.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": right_id, "enrolled": False})
        elif role_rule.startswith("four_people:"):
            _, id1, id2, id3, id4 = role_rule.split(":")
            for d in dets:
                w = float(d.bbox[2] - d.bbox[0])
                if w < 48.0 or float(d.bbox[1]) < 175.0:
                    continue  # ignore tiny background banner thumbnail
                cx = 0.5 * float(d.bbox[0] + d.bbox[2])
                if cx < 450.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": id1, "enrolled": True})
                elif cx < 720.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": id2, "enrolled": True})
                elif cx < 1000.0:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": id3, "enrolled": True})
                else:
                    gt_list.append({"bbox": [float(v) for v in d.bbox], "identity": id4, "enrolled": False})
        per_frame.append(gt_list)
    return per_frame


def build_split_spec(split: str, videos_dir: Path) -> dict[str, Any]:
    """Strictly disjoint Tuning vs Holdout splits (zero identity or source-clip overlap)."""
    if split == "tuning":
        return {
            "split": "tuning",
            "distinct_people_enrolled": 1,
            "distinct_people_unenrolled": 1,
            "distinct_people_total": 2,
            "enroll": [
                {
                    "identity": "Subject_F",
                    "video": videos_dir / "head-pose-face-detection-female.mp4",
                    "indices": [0, 461, 922],
                    "crop_half": None,
                }
            ],
            "eval_clips": [
                {
                    "clip_id": "tune_dual_fm",
                    "source_video": videos_dir / "head-pose-face-detection-female-and-male.mp4",
                    "start_f": 0,
                    "end_f": 720,
                    "step": 8,  # 90 frames
                    "role_rule": "dual_lr:Subject_F:Subject_M",
                },
                {
                    "clip_id": "tune_solo_m_unenrolled",
                    "source_video": videos_dir / "head-pose-face-detection-male.mp4",
                    "start_f": 0,
                    "end_f": 480,
                    "step": 8,  # 60 frames
                    "role_rule": "single_unenrolled:Subject_M",
                },
            ],
        }
    if split == "holdout":
        return {
            "split": "holdout",
            "distinct_people_enrolled": 3,
            "distinct_people_unenrolled": 5,
            "distinct_people_total": 8,
            "enroll": [
                {
                    "identity": "Walker_A",
                    "video": videos_dir / "face-demographics-walking.mp4",
                    "indices": [65, 80, 95],
                    "crop_half": None,
                },
                {
                    "identity": "Walker_B",
                    "video": videos_dir / "face-demographics-walking.mp4",
                    "indices": [265, 275, 285],
                    "crop_half": "left",  # isolate Walker_B cleanly from Walker_C in enrollment clip
                },
                {
                    "identity": "Walker_D",
                    "video": videos_dir / "face-demographics-walking.mp4",
                    "indices": [655, 670, 682],
                    "crop_half": None,
                },
            ],
            "eval_clips": [
                {
                    "clip_id": "hold_walker_a",
                    "source_video": videos_dir / "face-demographics-walking-and-pause.mp4",
                    "start_f": 95,
                    "end_f": 205,
                    "step": 1,  # 110 frames
                    "role_rule": "single_enrolled:Walker_A",
                },
                {
                    "clip_id": "hold_walker_bc",
                    "source_video": videos_dir / "face-demographics-walking-and-pause.mp4",
                    "start_f": 395,
                    "end_f": 505,
                    "step": 1,  # 110 frames (Walker_B enrolled + Walker_C unenrolled!)
                    "role_rule": "dual_lr:Walker_B:Walker_C",
                },
                {
                    "clip_id": "hold_walker_d",
                    "source_video": videos_dir / "face-demographics-walking-and-pause.mp4",
                    "start_f": 915,
                    "end_f": 1015,
                    "step": 1,  # 100 frames
                    "role_rule": "single_enrolled:Walker_D",
                },
                {
                    "clip_id": "hold_classroom_4_unenrolled",
                    "source_video": videos_dir / "classroom.mp4",
                    "start_f": 0,
                    "end_f": 180,
                    "step": 2,  # 90 frames, 4 distinct unenrolled people
                    "role_rule": "all_unenrolled_classroom",
                },
                {
                    "clip_id": "hold_empty_corridor",
                    "source_video": videos_dir / "face-demographics-walking-and-pause.mp4",
                    "start_f": 560,
                    "end_f": 630,
                    "step": 1,  # 70 empty frames
                    "role_rule": "empty",
                },
            ],
        }
    if split == "extra_holdout":
        # Additional held-out validation split from driver-action-recognition.mp4 (4 brand-new unseen people)
        # Enrollment frames and evaluation clips are separated by >400-1000 frames (zero overlap with tuning/holdout).
        drv = videos_dir / "driver-action-recognition.mp4"
        return {
            "split": "extra_holdout",
            "distinct_people_enrolled": 2,
            "distinct_people_unenrolled": 2,
            "distinct_people_total": 4,
            "enroll": [
                {
                    "identity": "Driver_1",
                    "video": drv,
                    "indices": [0, 120, 240],
                    "crop_half": None,
                },
                {
                    "identity": "Driver_2",
                    "video": drv,
                    "indices": [6040, 6160, 6280],
                    "crop_half": None,
                },
            ],
            "eval_clips": [
                {
                    "clip_id": "extra_driver1_solo",
                    "source_video": drv,
                    "start_f": 1300,
                    "end_f": 1520,
                    "step": 2,  # 110 frames
                    "role_rule": "single_enrolled:Driver_1",
                },
                {
                    "clip_id": "extra_driver2_pass1_dual",
                    "source_video": drv,
                    "start_f": 6640,
                    "end_f": 6860,
                    "step": 2,  # 110 frames (Passenger_1 unenrolled left + Driver_2 enrolled right)
                    "role_rule": "dual_lr_un_en:Passenger_1:Driver_2",
                },
                {
                    "clip_id": "extra_driver3_unenrolled",
                    "source_video": drv,
                    "start_f": 10480,
                    "end_f": 10700,
                    "step": 2,  # 110 frames (unenrolled)
                    "role_rule": "single_unenrolled:Driver_3",
                },
            ],
        }
    if split == "fresh_derf":
        # Fresh unseen held-out validation split from public-domain Xiph Derf 720p videos
        # (vidyo1, vidyo3, vidyo4): 4 distinct brand-new people (3 enrolled, 1 unenrolled),
        # zero overlap with tuning/holdout. Vidyo4 is enrolled from vidyo4 (beanie) and also
        # appears cross-session without headwear as the left person in vidyo1.
        return {
            "split": "fresh_derf",
            "distinct_people_enrolled": 3,
            "distinct_people_unenrolled": 1,
            "distinct_people_total": 4,
            "enroll": [
                {
                    "identity": "Vidyo4",
                    "video": videos_dir / "vidyo4_720p_60fps.webm",
                    "indices": [0, 40, 80],
                    "crop_half": None,
                },
                {
                    "identity": "Vidyo3",
                    "video": videos_dir / "vidyo3_720p_60fps.webm",
                    "indices": [0, 10, 20],
                    "crop_half": None,
                },
                {
                    "identity": "Vidyo1_Center",
                    "video": videos_dir / "vidyo1_720p_60fps.webm",
                    "indices": [0, 40, 80],
                    "crop_half": None,
                    "crop_x_slice": (520, 860),
                },
            ],
            "eval_clips": [
                {
                    "clip_id": "fresh_vidyo4_solo",
                    "source_video": videos_dir / "vidyo4_720p_60fps.webm",
                    "start_f": 260,
                    "end_f": 590,
                    "step": 3,  # 110 frames
                    "role_rule": "single_enrolled:Vidyo4",
                },
                {
                    "clip_id": "fresh_vidyo3_whiteboard",
                    "source_video": videos_dir / "vidyo3_720p_60fps.webm",
                    "start_f": 260,
                    "end_f": 590,
                    "step": 3,  # 110 frames
                    "role_rule": "single_enrolled:Vidyo3",
                },
                {
                    "clip_id": "fresh_vidyo1_meeting_3p",
                    "source_video": videos_dir / "vidyo1_720p_60fps.webm",
                    "start_f": 260,
                    "end_f": 590,
                    "step": 3,  # 110 frames (Vidyo4 cross-session left + Vidyo1_Center mid + Vidyo1_Right unenrolled)
                    "role_rule": "triple_vidyo1:Vidyo4:Vidyo1_Center:Vidyo1_Right",
                },
            ],
        }
    if split == "fresh_derf2":
        # Brand-new unseen held-out split from public-domain Xiph Derf 720p videos
        # (KristenAndSara + FourPeople): 6 brand-new people (4 enrolled, 2 unenrolled), never used in any prior round.
        return {
            "split": "fresh_derf2",
            "distinct_people_enrolled": 4,
            "distinct_people_unenrolled": 2,
            "distinct_people_total": 6,
            "enroll": [
                {
                    "identity": "Kristen",
                    "video": videos_dir / "KristenAndSara_1280x720_60.webm",
                    "indices": [0, 40, 80],
                    "crop_half": None,
                    "crop_rect": (0, 520, 0, 720),
                },
                {
                    "identity": "FP1",
                    "video": videos_dir / "FourPeople_1280x720_60.webm",
                    "indices": [0, 60, 120],
                    "crop_half": None,
                    "crop_rect": (255, 440, 180, 720),
                },
                {
                    "identity": "FP2",
                    "video": videos_dir / "FourPeople_1280x720_60.webm",
                    "indices": [0, 60, 120],
                    "crop_half": None,
                    "crop_rect": (460, 690, 180, 720),
                },
                {
                    "identity": "FP3",
                    "video": videos_dir / "FourPeople_1280x720_60.webm",
                    "indices": [0, 60, 120],
                    "crop_half": None,
                    "crop_rect": (720, 960, 180, 720),
                },
            ],
            "eval_clips": [
                {
                    "clip_id": "fresh2_kristen_sara_2p",
                    "source_video": videos_dir / "KristenAndSara_1280x720_60.webm",
                    "start_f": 260,
                    "end_f": 590,
                    "step": 3,  # 110 frames (Kristen enrolled + Sara unenrolled)
                    "role_rule": "kristen_sara:Kristen:Sara",
                },
                {
                    "clip_id": "fresh2_four_people_4p",
                    "source_video": videos_dir / "FourPeople_1280x720_60.webm",
                    "start_f": 260,
                    "end_f": 590,
                    "step": 3,  # 110 frames (3 enrolled FP1..3 + 1 unenrolled FP4)
                    "role_rule": "four_people:FP1:FP2:FP3:FP4",
                },
            ],
        }
    raise ValueError(f"Unknown split {split!r}; choose 'tuning', 'holdout', 'extra_holdout', 'fresh_derf', or 'fresh_derf2'.")


def generate_occluded_clip_copy(
    clean_frames: list[np.ndarray],
    gt_per_frame: list[list[dict[str, Any]]],
    *,
    band_name: str,
    target_cov: float,
    placement: str,
    temporal_mode: str,
    clip_seed: int,
    clean_prefix_frames: int = 25,
) -> tuple[list[np.ndarray], list[list[dict[str, Any]]]]:
    """Produce deterministic occluded copy of frames and per-frame GT metadata (box-area coverage verified)."""
    out_frames: list[np.ndarray] = []
    out_gt: list[list[dict[str, Any]]] = []
    n = len(clean_frames)
    for fidx, (fr, gts) in enumerate(zip(clean_frames, gt_per_frame)):
        img = fr.copy()
        h, w = img.shape[:2]
        active_occ = (target_cov > 0.0) and (
            temporal_mode == "start_occluded" or (temporal_mode == "become_occluded" and fidx >= clean_prefix_frames)
        )
        frame_gt_meta = []
        for g_idx, g in enumerate(gts):
            cov_actual = 0.0
            if active_occ:
                rect = make_occluder_rect(
                    tuple(g["bbox"]),
                    target_cov=target_cov,
                    placement=placement,
                    frame_idx=fidx,
                    total_frames=n,
                    img_w=w,
                    img_h=h,
                    side_right=((clip_seed + g_idx) % 2 == 1),
                )
                cov_actual = compute_box_area_coverage(rect, tuple(g["bbox"]))
                draw_textured_occluder(img, rect, seed=clip_seed * 100 + g_idx)
            frame_gt_meta.append(
                {
                    **g,
                    "occluded_active": active_occ,
                    "box_area_coverage": round(cov_actual, 4),
                    "coverage_band": band_name if active_occ else "0%",
                }
            )
        out_frames.append(img)
        out_gt.append(frame_gt_meta)
    return out_frames, out_gt


def score_clip_predictions(
    preds_per_frame: list[list[dict[str, Any]]],
    gt_per_frame: list[list[dict[str, Any]]],
    *,
    occluded_only_eval: bool = False,
    fps_nominal: float = 20.0,
) -> dict[str, Any]:
    """Score per-frame predicted faces against GT boxes and identities."""
    gt_faces = 0
    det_hits = 0
    enrolled_gt_faces = 0
    enrolled_correct_id = 0
    enrolled_wrong_id = 0
    unenrolled_gt_faces = 0
    unenrolled_false_id = 0
    false_face_boxes = 0
    track_identity_map: dict[int, str] = {}
    track_swaps = 0
    first_correct_frame: int | None = None
    within_2s_frames = int(round(2.0 * fps_nominal))
    person_tracks: dict[str, dict[str, Any]] = {}

    for fidx, (preds, gts) in enumerate(zip(preds_per_frame, gt_per_frame)):
        eval_gts = [g for g in gts if (not occluded_only_eval or g["occluded_active"])]
        if occluded_only_eval and gts and not eval_gts:
            # Skip clean prefix frames when scoring become_occluded occluded phase
            continue

        used_preds: set[int] = set()
        for g in eval_gts:
            gt_faces += 1
            ident = str(g["identity"])
            pt = person_tracks.get(ident)
            if pt is None:
                pt = {
                    "identity": ident,
                    "enrolled": bool(g["enrolled"]),
                    "first_seen_frame": fidx,
                    "first_correct_frame": None,
                    "ever_wrong_name": False,
                }
                person_tracks[ident] = pt
            if g["enrolled"]:
                enrolled_gt_faces += 1
            else:
                unenrolled_gt_faces += 1

            g_box = np.asarray(g["bbox"], dtype=np.float32)
            best_pi = -1
            best_iou = 0.35
            for pi, p in enumerate(preds):
                if pi in used_preds:
                    continue
                iou = compute_box_iou(g_box, np.asarray(p["bbox"], dtype=np.float32))
                if iou >= best_iou:
                    best_iou = iou
                    best_pi = pi

            if best_pi >= 0:
                used_preds.add(best_pi)
                det_hits += 1
                p = preds[best_pi]
                tid = p.get("track_id")
                if tid is not None:
                    prev_id = track_identity_map.get(int(tid))
                    if prev_id is not None and prev_id != g["identity"]:
                        track_swaps += 1
                    track_identity_map[int(tid)] = g["identity"]

                if g["enrolled"]:
                    if p["outcome"] == OUTCOME_MATCH and p["label"] == g["identity"]:
                        enrolled_correct_id += 1
                        if first_correct_frame is None:
                            first_correct_frame = fidx
                        if pt["first_correct_frame"] is None:
                            pt["first_correct_frame"] = fidx
                    elif p["outcome"] == OUTCOME_MATCH and p["label"] != g["identity"]:
                        enrolled_wrong_id += 1
                        pt["ever_wrong_name"] = True
                else:
                    if p["outcome"] == OUTCOME_MATCH:
                        unenrolled_false_id += 1
                        pt["ever_wrong_name"] = True

        # Unmatched predictions on frames with no matching GT = false face boxes
        # (Only count as false box if IoU < 0.20 with ALL GT faces in the frame)
        for pi, p in enumerate(preds):
            if pi in used_preds:
                continue
            p_box = np.asarray(p["bbox"], dtype=np.float32)
            if not any(compute_box_iou(p_box, np.asarray(g["bbox"], dtype=np.float32)) >= 0.20 for g in gts):
                false_face_boxes += 1

    track_outcomes: list[dict[str, Any]] = []
    for pt in person_tracks.values():
        fcf = pt["first_correct_frame"]
        fsf = int(pt["first_seen_frame"])
        id_ever = fcf is not None
        id_2s = bool(fcf is not None and (int(fcf) - fsf) <= within_2s_frames)
        ever_wrong = bool(pt["ever_wrong_name"])
        stayed_unknown = (not id_ever) and (not ever_wrong)
        track_outcomes.append(
            {
                "identity": pt["identity"],
                "enrolled": pt["enrolled"],
                "first_seen_frame": fsf,
                "first_correct_frame": fcf,
                "identified_within_2s": id_2s,
                "identified_ever": id_ever,
                "ever_wrong_name": ever_wrong,
                "stayed_unknown": stayed_unknown,
            }
        )

    return {
        "frames_scored": len(preds_per_frame),
        "gt_faces": gt_faces,
        "det_hits": det_hits,
        "enrolled_gt_faces": enrolled_gt_faces,
        "enrolled_correct_id": enrolled_correct_id,
        "enrolled_wrong_id": enrolled_wrong_id,
        "unenrolled_gt_faces": unenrolled_gt_faces,
        "unenrolled_false_id": unenrolled_false_id,
        "false_face_boxes": false_face_boxes,
        "track_swaps": track_swaps,
        "first_correct_frame": first_correct_frame,
        "first_correct_ms": round(first_correct_frame * (1000.0 / fps_nominal), 1) if first_correct_frame is not None else None,
        "track_outcomes": track_outcomes,
    }


def aggregate_track_outcomes(records: list[dict[str, Any]]) -> dict[str, Any]:
    """True per-track metrics for people entering already occluded (start_occluded)."""
    enrolled_tracks = [t for r in records for t in r.get("track_outcomes", []) if t["enrolled"]]
    unenrolled_tracks = [t for r in records for t in r.get("track_outcomes", []) if not t["enrolled"]]
    n_en = len(enrolled_tracks)
    n_un = len(unenrolled_tracks)
    id_2s = sum(1 for t in enrolled_tracks if t["identified_within_2s"])
    id_ever = sum(1 for t in enrolled_tracks if t["identified_ever"])
    en_unk = sum(1 for t in enrolled_tracks if t["stayed_unknown"])
    en_wrong = sum(1 for t in enrolled_tracks if t["ever_wrong_name"])
    un_unk = sum(1 for t in unenrolled_tracks if t["stayed_unknown"])
    un_wrong = sum(1 for t in unenrolled_tracks if t["ever_wrong_name"])
    return {
        "enrolled_tracks": n_en,
        "enrolled_identified_within_2s": id_2s,
        "enrolled_identified_within_2s_rate": round(id_2s / n_en, 4) if n_en else None,
        "enrolled_identified_ever": id_ever,
        "enrolled_identified_ever_rate": round(id_ever / n_en, 4) if n_en else None,
        "enrolled_stayed_unknown": en_unk,
        "enrolled_stayed_unknown_rate": round(en_unk / n_en, 4) if n_en else None,
        "enrolled_ever_wrong_name": en_wrong,
        "unenrolled_tracks": n_un,
        "unenrolled_stayed_unknown": un_unk,
        "unenrolled_ever_wrong_name": un_wrong,
        "total_ever_wrong_name": en_wrong + un_wrong,
    }


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    gt_f = sum(r["gt_faces"] for r in records)
    dh = sum(r["det_hits"] for r in records)
    eg = sum(r["enrolled_gt_faces"] for r in records)
    ec = sum(r["enrolled_correct_id"] for r in records)
    ew = sum(r["enrolled_wrong_id"] for r in records)
    ug = sum(r["unenrolled_gt_faces"] for r in records)
    uf = sum(r["unenrolled_false_id"] for r in records)
    fb = sum(r["false_face_boxes"] for r in records)
    sw = sum(r["track_swaps"] for r in records)
    ttfs = [r["first_correct_frame"] for r in records if r["first_correct_frame"] is not None]
    return {
        "clips": len(records),
        "frames": sum(r["frames_scored"] for r in records),
        "gt_faces": gt_f,
        "det_hits": dh,
        "det_recall": round(dh / max(1, gt_f), 4),
        "enrolled_gt_faces": eg,
        "enrolled_correct_id": ec,
        "enrolled_correct_id_rate": round(ec / max(1, eg), 4) if eg > 0 else None,
        "enrolled_wrong_id": ew,
        "unenrolled_gt_faces": ug,
        "unenrolled_false_id": uf,
        "unenrolled_false_id_rate": round(uf / max(1, ug), 4) if ug > 0 else None,
        "false_face_boxes": fb,
        "track_swaps": sw,
        "median_first_correct_frame": round(float(np.median(ttfs)), 1) if ttfs else None,
    }


def _enroll_split(
    spec: dict[str, Any],
    db: Database,
    gal: ManagedGalleryStore,
    pipe: RecognitionPipeline,
) -> None:
    for e in spec["enroll"]:
        person = db.create_person(e["identity"])
        frames = _read_frames_by_indices(e["video"], e["indices"])
        for fr in frames:
            if e.get("crop_rect") is not None:
                x0, x1, y0, y1 = e["crop_rect"]
                fr = fr[y0:y1, x0:x1].copy()
            elif e.get("crop_x_slice") is not None:
                x0, x1 = e["crop_x_slice"]
                fr = fr[:, x0:x1].copy()
            elif e["crop_half"] == "left":
                fr = fr[:, : fr.shape[1] // 2].copy()
            elif e["crop_half"] == "right":
                fr = fr[:, fr.shape[1] // 2 :].copy()
            det, crop, vec = pipe.extract_single_enrollment_face(fr, conf_thresh=0.45)
            sample = db.add_enrollment_sample(person["id"], vec, float(det.score), None)
            r50_vec = pipe.compute_secondary_embedding(crop)
            if r50_vec is not None:
                db.set_secondary_embedding(int(sample["id"]), r50_vec)
    gal.rebuild_from_db()


def _filter_eval_clips(eval_clips: list[dict[str, Any]], clip_subset: str) -> list[dict[str, Any]]:
    if clip_subset == "all":
        return list(eval_clips)
    if clip_subset == "doorway":
        return [c for c in eval_clips if "classroom" not in c["clip_id"]]
    if clip_subset == "classroom":
        return [c for c in eval_clips if "classroom" in c["clip_id"]]
    raise ValueError(f"Unsupported clip_subset {clip_subset!r}; choose all, doorway, or classroom.")


def run_offline_evaluation(
    *,
    split: str,
    videos_dir: Path,
    models_dir: Path,
    settings: PipelineSettings,
    embed_model: str = "w600k_mbf.onnx",
    clip_subset: str = "all",
    bands: tuple[tuple[str, float, float, float], ...] = COVERAGE_BANDS,
    placements: tuple[str, ...] = PLACEMENTS,
    temporal_modes: tuple[str, ...] = TEMPORAL_MODES,
) -> dict[str, Any]:
    spec = build_split_spec(split, videos_dir)
    selected_clips = _filter_eval_clips(spec["eval_clips"], clip_subset)
    ref_det = OnnxCpuBackend(models_dir / "scrfd_10g_bnkps_640x384.onnx", intra_op_num_threads=4, allow_spinning=False)

    # Pre-load clean frames and clean reference GT boxes once
    base_clips: list[tuple[dict[str, Any], list[np.ndarray], list[list[dict[str, Any]]]]] = []
    for c in selected_clips:
        frs = _read_video_slice(c["source_video"], c["start_f"], c["end_f"], c["step"])
        gts = extract_clean_reference_boxes(frs, ref_det, role_rule=c["role_rule"])
        base_clips.append((c, frs, gts))
    ref_det.close()

    det_mgr = FallbackDetectorManager(
        onnx_det_path=models_dir / "scrfd_500m_bnkps_640x640.onnx",
        ncnn_param_path=models_dir / "scrfd_500m_bnkps_640x640.ncnn.param",
        ncnn_bin_path=models_dir / "scrfd_500m_bnkps_640x640.ncnn.bin",
        preferred_backend=BACKEND_CPU_ONNX,
        detector_model=settings.detector_model,
        input_size=settings.detector_input_size,
    )
    emb = ArcFaceOnnxEmbedder(models_dir / embed_model, intra_op_num_threads=4, allow_spinning=False)

    all_records: list[dict[str, Any]] = []
    all_lat_ms: list[float] = []
    total_retries = 0
    total_retry_helped = 0
    total_crop_ref = 0
    total_crop_helped = 0
    total_frames = 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        db = Database(td_p / "app.db")
        gal = ManagedGalleryStore(db, gallery_dir=td_p / "gal")
        pipe = RecognitionPipeline(detector_manager=det_mgr, embedder=emb, gallery_store=gal)
        _enroll_split(spec, db, gal, pipe)

        # Warmup
        pipe.analyze_frame(base_clips[0][1][0], settings)

        clip_seed = 100
        for bname, target_cov, _, _ in bands:
            use_placements = ("none",) if target_cov == 0.0 else placements
            use_tmodes = ("clean",) if target_cov == 0.0 else temporal_modes
            for pl in use_placements:
                for tmode in use_tmodes:
                    for cmeta, clean_frs, clean_gts in base_clips:
                        if cmeta["role_rule"] == "empty" and (target_cov > 0.0):
                            # Only run empty control once (at 0% band)
                            continue
                        clip_seed += 1
                        occ_frs, occ_gts = generate_occluded_clip_copy(
                            clean_frs,
                            clean_gts,
                            band_name=bname,
                            target_cov=target_cov,
                            placement="lower_face" if pl == "none" else pl,
                            temporal_mode="start_occluded" if tmode == "clean" else tmode,
                            clip_seed=clip_seed,
                        )
                        # Strictly reset tracker & retry state between clips!
                        tracker = PerTrackTemporalMemory()
                        ctrl = BoundedRetryController()
                        preds = []
                        for fr in occ_frs:
                            a = pipe.analyze_frame(
                                fr,
                                settings,
                                tracker=tracker,
                                live_embed_cadence=settings.live_embed_cadence,
                                retry_controller=ctrl,
                            )
                            all_lat_ms.append(a.total_ms)
                            total_frames += 1
                            if a.retry_attempted:
                                total_retries += 1
                            if a.retry_helped:
                                total_retry_helped += 1
                            if a.crop_refinement_attempted:
                                total_crop_ref += 1
                            if a.crop_refinement_helped:
                                total_crop_helped += 1
                            preds.append([f.to_dict() for f in a.faces])

                        rec = score_clip_predictions(
                            preds,
                            occ_gts,
                            occluded_only_eval=(tmode == "become_occluded"),
                        )
                        rec["clip_id"] = cmeta["clip_id"]
                        rec["coverage_band"] = bname
                        rec["placement"] = pl
                        rec["temporal_mode"] = tmode
                        all_records.append(rec)
        db.close()

    det_mgr.close()
    emb.close()

    by_band = {
        bname: aggregate_metrics([r for r in all_records if r["coverage_band"] == bname])
        for bname, _, _, _ in bands
    }
    by_placement_40_50 = {
        pl: aggregate_metrics([r for r in all_records if r["coverage_band"] == ">40-50%" and r["placement"] == pl])
        for pl in placements
    }
    by_tmode_40_50 = {
        tm: aggregate_metrics([r for r in all_records if r["coverage_band"] == ">40-50%" and r["temporal_mode"] == tm])
        for tm in temporal_modes
    }
    start_occ_tracks = {
        "overall_occluded": aggregate_track_outcomes(
            [r for r in all_records if r["coverage_band"] != "0%" and r["temporal_mode"] == "start_occluded"]
        ),
        "by_coverage_band": {
            bname: aggregate_track_outcomes(
                [r for r in all_records if r["coverage_band"] == bname and r["temporal_mode"] in ("start_occluded", "clean")]
            )
            for bname, _, _, _ in bands
        },
        "band_40_50_by_placement": {
            pl: aggregate_track_outcomes(
                [r for r in all_records if r["coverage_band"] == ">40-50%" and r["temporal_mode"] == "start_occluded" and r["placement"] == pl]
            )
            for pl in placements
        },
    }

    return {
        "mode": "offline",
        "coverage_definition": "box-area coverage (overlap(occluder, ref_face_box) / area(ref_face_box))",
        "split": split,
        "clip_subset": clip_subset,
        "distinct_people": {
            "enrolled": spec["distinct_people_enrolled"],
            "unenrolled": spec["distinct_people_unenrolled"],
            "total": spec["distinct_people_total"],
        },
        "source_eval_clips": len(selected_clips),
        "generated_clips_evaluated": len(all_records),
        "total_frames_evaluated": total_frames,
        "embed_model": embed_model,
        "detector_model": settings.detector_model,
        "med_ms": round(float(np.median(all_lat_ms)), 2) if all_lat_ms else 0.0,
        "p95_ms": round(float(np.percentile(all_lat_ms, 95)), 2) if all_lat_ms else 0.0,
        "est_fps": round(1000.0 / float(np.mean(all_lat_ms)), 2) if all_lat_ms else 0.0,
        "retry_rate_pct": round(100.0 * total_retries / max(1, total_frames), 2),
        "retry_helped": total_retry_helped,
        "crop_refinement_rate_pct": round(100.0 * total_crop_ref / max(1, total_frames), 2),
        "crop_refinement_helped": total_crop_helped,
        "by_coverage_band": by_band,
        "band_40_50_by_placement": by_placement_40_50,
        "band_40_50_by_temporal_mode": by_tmode_40_50,
        "start_occluded_per_track": start_occ_tracks,
        "empty_false_face_boxes": sum(r["false_face_boxes"] for r in all_records if r["clip_id"] == "hold_empty_corridor"),
    }


def run_live_https_replay(
    *,
    split: str,
    videos_dir: Path,
    models_dir: Path,
    settings_patch: dict[str, Any],
    embed_model: str = "w600k_mbf.onnx",
    clip_subset: str = "all",
    fps: float = 20.0,
    bands: tuple[tuple[str, float, float, float], ...] = COVERAGE_BANDS,
    placements: tuple[str, ...] = PLACEMENTS,
    temporal_modes: tuple[str, ...] = TEMPORAL_MODES,
) -> dict[str, Any]:
    """Stream occluded 720p clips at ~20 FPS into the ACTUAL live FastAPI app with HTTPS preview open.

    The live app receives ONLY raw JPEG video frames over HTTP MJPEG; tracking state resets between clips.
    """
    import socket
    import uvicorn
    from scrfd_edge.webapp.app import create_app
    from scrfd_edge.webapp.cli import generate_self_signed_cert

    spec = build_split_spec(split, videos_dir)
    selected_clips = _filter_eval_clips(spec["eval_clips"], clip_subset)
    ref_det = OnnxCpuBackend(models_dir / "scrfd_10g_bnkps_640x384.onnx", intra_op_num_threads=4, allow_spinning=False)
    base_clips = []
    for c in selected_clips:
        frs = _read_video_slice(c["source_video"], c["start_f"], c["end_f"], c["step"])
        gts = extract_clean_reference_boxes(frs, ref_det, role_rule=c["role_rule"])
        base_clips.append((c, frs, gts))
    ref_det.close()

    # Shared controllable MJPEG frame feeder: feeds one clip at exact pacing, records emitted frame index
    state_lock = threading.Lock()
    feed_jpegs: list[bytes] = []
    feed_t0_mono = [0.0]
    feed_t1_mono = [0.0]
    last_sent_idx = [0]
    feed_done = threading.Event()
    feed_active = threading.Event()
    stop_srv = threading.Event()

    class _FeedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path != "/video":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            with state_lock:
                local_jpegs = list(feed_jpegs)
            interval = 1.0 / fps
            t0 = time.perf_counter()
            feed_t0_mono[0] = t0
            last_sent_idx[0] = 0
            try:
                for k, jpg in enumerate(local_jpegs):
                    if stop_srv.is_set() or not feed_active.is_set():
                        break
                    target = t0 + k * interval
                    now = time.perf_counter()
                    if target > now:
                        time.sleep(target - now)
                    last_sent_idx[0] = k
                    hdr = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(hdr + jpg + b"\r\n")
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                feed_t1_mono[0] = time.perf_counter()
                feed_done.set()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FeedHandler)
    mjpeg_port = httpd.server_address[1]
    srv_t = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_t.start()
    stream_url = f"http://127.0.0.1:{mjpeg_port}/video"

    def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, cookie: str | None = None, csrf: str | None = None, ssl_ctx: ssl.SSLContext) -> tuple[dict, str | None]:
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if cookie:
            headers["Cookie"] = cookie
        if csrf:
            headers["X-CSRF-Token"] = csrf
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8")), resp.headers.get("Set-Cookie")

    all_records: list[dict[str, Any]] = []
    proc_only_records: list[dict[str, Any]] = []
    scene_stats: dict[str, dict[str, float]] = {
        "doorway_1_2_faces": {"elapsed_s": 0.0, "captured": 0.0, "processed": 0.0, "displayed": 0.0, "dropped": 0.0},
        "classroom_multi_face": {"elapsed_s": 0.0, "captured": 0.0, "processed": 0.0, "displayed": 0.0, "dropped": 0.0},
    }
    tot_captured = 0
    tot_processed = 0
    tot_displayed = 0
    tot_dropped = 0
    tot_https_frames = 0
    tot_https_errors = 0
    tot_elapsed_s = 0.0
    tot_retries = 0
    tot_retry_helped = 0
    all_p95s: list[float] = []
    all_meds: list[float] = []
    all_frame_lats_ms: list[float] = []
    all_arcface_calls_per_frame: list[int] = []
    arcface_trigger_reasons: dict[str, int] = {}
    non_embed_reasons: dict[str, int] = {}
    all_wait_frames: list[int] = []
    tier0_wait_frames: list[int] = []
    r50_submitted_total = 0
    r50_applied_total = 0
    r50_discarded_total = 0
    temps: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cert_path, key_path = generate_self_signed_cert(td_path / "certs" / "server.crt", td_path / "certs" / "server.key")
        live_emb = ArcFaceOnnxEmbedder(models_dir / embed_model, intra_op_num_threads=4, allow_spinning=False)
        live_sec_emb = None
        if (
            embed_model == "w600k_mbf.onnx"
            and bool(settings_patch.get("enable_r50_second_opinion", False))
            and (models_dir / "w600k_r50.onnx").is_file()
        ):
            live_sec_emb = ArcFaceOnnxEmbedder(models_dir / "w600k_r50.onnx", intra_op_num_threads=1, allow_spinning=False)
        app = create_app(
            data_dir=td_path / "data",
            models_dir=models_dir,
            embedder=live_emb,
            secondary_embedder=live_sec_emb,
            cookie_secure=True,
            allow_loopback_cameras=True,
            resolve_camera_dns=False,
        )
        app.state.auth.bootstrap_admin("admin", "OccReplay2026!")
        _enroll_split(spec, app.state.db, app.state.gallery_store, app.state.pipeline)

        # Hook lightweight read-only observer on live worker's analyze_frame to capture exact per-processed-frame outputs
        # without ever passing GT or extra metadata into the app! We identify which source clip frame index was
        # processed by comparing a tiny 16x9 downsampled thumbnail against the clip's transmitted frames.
        clip_obs_lock = threading.Lock()
        clip_obs_preds: list[tuple[int, list[dict[str, Any]]]] = []
        clip_thumbs: list[np.ndarray] = []
        last_matched_k = [0]
        orig_analyze = app.state.pipeline.analyze_frame

        def _observed_analyze(bgr_image: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            nonlocal r50_submitted_total, r50_applied_total, r50_discarded_total
            res = orig_analyze(bgr_image, *args, **kwargs)
            small = cv2.resize(bgr_image, (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16)
            with clip_obs_lock:
                r50_submitted_total += int(getattr(res, "r50_submitted", 0))
                r50_applied_total += int(getattr(res, "r50_applied", 0))
                r50_discarded_total += int(getattr(res, "r50_discarded", 0))
                thumbs = clip_thumbs
                if thumbs:
                    lo = max(0, last_matched_k[0] - 2)
                    hi = min(len(thumbs), last_matched_k[0] + 30)
                    best_k = lo
                    best_d = 1e9
                    for k in range(lo, hi):
                        d = float(np.mean(np.abs(small - thumbs[k])))
                        if d < best_d:
                            best_d = d
                            best_k = k
                    if best_d > 12.0:
                        for k in range(len(thumbs)):
                            d = float(np.mean(np.abs(small - thumbs[k])))
                            if d < best_d:
                                best_d = d
                                best_k = k
                    last_matched_k[0] = best_k
                    clip_obs_preds.append((best_k, [f.to_dict() for f in res.faces]))
                    all_frame_lats_ms.append(float(res.total_ms))
                    all_arcface_calls_per_frame.append(int(res.arcface_calls))
                    for f in res.faces:
                        tr = f.embed_trigger_reason or f.refresh_reason
                        if tr in ("cached", "budget_deferred_cached", "budget_deferred_uncached"):
                            non_embed_reasons[tr] = non_embed_reasons.get(tr, 0) + 1
                            if tr == "budget_deferred_uncached":
                                tier0_wait_frames.append(int(f.wait_frames))
                            if tr.startswith("budget_deferred"):
                                all_wait_frames.append(int(f.wait_frames))
                        else:
                            arcface_trigger_reasons[tr] = arcface_trigger_reasons.get(tr, 0) + 1
                            all_wait_frames.append(int(f.wait_frames))
                            if tr in ("new_track", "reacquired_track", "ambiguous_crossing", "gallery_changed", "cache_empty", "cache_expired"):
                                tier0_wait_frames.append(int(f.wait_frames))
            return res

        app.state.pipeline.analyze_frame = _observed_analyze  # type: ignore[assignment]

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        config = uvicorn.Config(app, host="127.0.0.1", port=port, ssl_certfile=str(cert_path), ssl_keyfile=str(key_path), log_level="warning")
        server = uvicorn.Server(config)
        st_thread = threading.Thread(target=server.run, daemon=True)
        st_thread.start()

        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        base_url = f"https://127.0.0.1:{port}"

        for _ in range(50):
            try:
                _http_json(f"{base_url}/api/health", ssl_ctx=ssl_ctx)
                break
            except Exception:
                time.sleep(0.2)

        login_body, set_cookie = _http_json(
            f"{base_url}/api/auth/login",
            method="POST",
            payload={"username": "admin", "password": "OccReplay2026!"},
            ssl_ctx=ssl_ctx,
        )
        cookie = (set_cookie or "").split(";", 1)[0]
        csrf = login_body["csrf_token"]

        _http_json(f"{base_url}/api/settings", method="PATCH", payload=settings_patch, cookie=cookie, csrf=csrf, ssl_ctx=ssl_ctx)
        cam_resp, _ = _http_json(
            f"{base_url}/api/cameras",
            method="POST",
            payload={"name": "720p Occlusion Replay", "url": stream_url, "protocol": "http_mjpeg"},
            cookie=cookie, csrf=csrf, ssl_ctx=ssl_ctx,
        )
        cam_id = int(cam_resp["camera"]["id"])

        clip_seed = 100
        for bname, target_cov, _, _ in bands:
            use_placements = ("none",) if target_cov == 0.0 else placements
            use_tmodes = ("clean",) if target_cov == 0.0 else temporal_modes
            for pl in use_placements:
                for tmode in use_tmodes:
                    for cmeta, clean_frs, clean_gts in base_clips:
                        if cmeta["role_rule"] == "empty" and target_cov > 0.0:
                            continue
                        clip_seed += 1
                        occ_frs, occ_gts = generate_occluded_clip_copy(
                            clean_frs,
                            clean_gts,
                            band_name=bname,
                            target_cov=target_cov,
                            placement="lower_face" if pl == "none" else pl,
                            temporal_mode="start_occluded" if tmode == "clean" else tmode,
                            clip_seed=clip_seed,
                        )
                        jpegs = []
                        thumbs_clip = []
                        for fr in occ_frs:
                            ok_e, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                            assert ok_e
                            jpegs.append(buf.tobytes())
                            thumbs_clip.append(cv2.resize(fr, (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16))

                        with state_lock:
                            feed_jpegs[:] = jpegs
                        feed_done.clear()
                        feed_active.set()
                        with clip_obs_lock:
                            clip_obs_preds.clear()
                            clip_thumbs[:] = thumbs_clip
                            last_matched_k[0] = 0
                        feed_t0_mono[0] = 0.0
                        feed_t1_mono[0] = 0.0
                        last_sent_idx[0] = 0

                        # Start camera (resets PerTrackTemporalMemory & BoundedRetryController cleanly!)
                        _http_json(f"{base_url}/api/cameras/{cam_id}/start", method="POST", cookie=cookie, csrf=csrf, ssl_ctx=ssl_ctx)

                        # Open active HTTPS MJPEG preview consumer for this clip
                        stop_prev = threading.Event()
                        c_prev_frames = 0
                        c_prev_errs = 0

                        def _consume() -> None:
                            nonlocal c_prev_frames, c_prev_errs
                            req = urllib.request.Request(f"{base_url}/api/camera/stream", headers={"Cookie": cookie})
                            try:
                                with urllib.request.urlopen(req, context=ssl_ctx, timeout=10) as resp:
                                    buf = bytearray()
                                    while not stop_prev.is_set():
                                        ch = resp.read(16384)
                                        if not ch:
                                            break
                                        buf.extend(ch)
                                        while True:
                                            marker = b"--frame\r\n"
                                            pos = buf.find(marker)
                                            if pos == -1:
                                                if len(buf) > 32:
                                                    del buf[:-16]
                                                break
                                            del buf[: pos + len(marker)]
                                            c_prev_frames += 1
                            except Exception:
                                if not stop_prev.is_set():
                                    c_prev_errs += 1

                        pt = threading.Thread(target=_consume, daemon=True)
                        pt.start()

                        feed_done.wait(timeout=len(jpegs) / fps + 15.0)
                        time.sleep(0.30)
                        elapsed = max(1e-3, (feed_t1_mono[0] - feed_t0_mono[0]) + (1.0 / fps))
                        st, _ = _http_json(f"{base_url}/api/camera/status", cookie=cookie, ssl_ctx=ssl_ctx)
                        stop_prev.set()
                        feed_active.clear()
                        _http_json(f"{base_url}/api/cameras/stop", method="POST", cookie=cookie, csrf=csrf, ssl_ctx=ssl_ctx)
                        pt.join(timeout=2.0)

                        tot_captured += int(st.get("frames_captured") or 0)
                        tot_processed += int(st.get("frames_processed") or 0)
                        tot_displayed += int(st.get("frames_displayed") or 0)
                        tot_dropped += int(st.get("dropped_frames") or 0)
                        scene_key = "classroom_multi_face" if "classroom" in cmeta["clip_id"] else "doorway_1_2_faces"
                        scene_stats[scene_key]["elapsed_s"] += elapsed
                        scene_stats[scene_key]["captured"] += int(st.get("frames_captured") or 0)
                        scene_stats[scene_key]["processed"] += int(st.get("frames_processed") or 0)
                        scene_stats[scene_key]["displayed"] += int(st.get("frames_displayed") or 0)
                        scene_stats[scene_key]["dropped"] += int(st.get("dropped_frames") or 0)
                        tot_retries += int(st.get("retry_attempts") or 0)
                        tot_retry_helped += int(st.get("retry_helped") or 0)
                        tot_https_frames += c_prev_frames
                        tot_https_errors += c_prev_errs
                        tot_elapsed_s += elapsed
                        if st.get("processing_p95_ms") is not None:
                            all_p95s.append(float(st["processing_p95_ms"]))
                        if st.get("processing_median_ms") is not None:
                            all_meds.append(float(st["processing_median_ms"]))
                        if st.get("soc_temp_c") is not None:
                            temps.append(float(st["soc_temp_c"]))

                        # Map observed processed frames to exact clip frame index (unprocessed/dropped frames get [])
                        aligned_preds: list[list[dict[str, Any]]] = [[] for _ in range(len(occ_gts))]
                        processed_indices: set[int] = set()
                        with clip_obs_lock:
                            obs_copy = list(clip_obs_preds)
                        for idx_est, faces_list in obs_copy:
                            clamped = max(0, min(len(occ_gts) - 1, idx_est))
                            aligned_preds[clamped] = faces_list
                            processed_indices.add(clamped)

                        rec = score_clip_predictions(
                            aligned_preds,
                            occ_gts,
                            occluded_only_eval=(tmode == "become_occluded"),
                            fps_nominal=fps,
                        )
                        rec["clip_id"] = cmeta["clip_id"]
                        rec["coverage_band"] = bname
                        rec["placement"] = pl
                        rec["temporal_mode"] = tmode
                        all_records.append(rec)

                        # Also compute metrics strictly on processed frames (separating queue drops from model quality)
                        sorted_idx = sorted(processed_indices)
                        rec_p = score_clip_predictions(
                            [aligned_preds[i] for i in sorted_idx],
                            [occ_gts[i] for i in sorted_idx],
                            occluded_only_eval=(tmode == "become_occluded"),
                            fps_nominal=fps,
                        )
                        rec_p["clip_id"] = cmeta["clip_id"]
                        rec_p["coverage_band"] = bname
                        rec_p["placement"] = pl
                        rec_p["temporal_mode"] = tmode
                        proc_only_records.append(rec_p)

        server.should_exit = True
        st_thread.join(timeout=5.0)
        live_emb.close()

    stop_srv.set()
    httpd.shutdown()
    httpd.server_close()

    by_band = {
        bname: aggregate_metrics([r for r in all_records if r["coverage_band"] == bname])
        for bname, _, _, _ in bands
    }
    by_placement_40_50 = {
        pl: aggregate_metrics([r for r in all_records if r["coverage_band"] == ">40-50%" and r["placement"] == pl])
        for pl in placements
    }
    by_tmode_40_50 = {
        tm: aggregate_metrics([r for r in all_records if r["coverage_band"] == ">40-50%" and r["temporal_mode"] == tm])
        for tm in temporal_modes
    }
    proc_by_band = {
        bname: aggregate_metrics([r for r in proc_only_records if r["coverage_band"] == bname])
        for bname, _, _, _ in bands
    }
    proc_by_placement_40_50 = {
        pl: aggregate_metrics([r for r in proc_only_records if r["coverage_band"] == ">40-50%" and r["placement"] == pl])
        for pl in placements
    }
    proc_by_tmode_40_50 = {
        tm: aggregate_metrics([r for r in proc_only_records if r["coverage_band"] == ">40-50%" and r["temporal_mode"] == tm])
        for tm in temporal_modes
    }
    streaming_by_scene = {
        k: {
            "elapsed_s": round(v["elapsed_s"], 2),
            "frames_captured": int(v["captured"]),
            "frames_processed": int(v["processed"]),
            "frames_displayed": int(v["displayed"]),
            "dropped_frames": int(v["dropped"]),
            "drop_rate_pct": round(100.0 * v["dropped"] / max(1.0, v["captured"]), 2),
            "unique_processed_fps": round(v["processed"] / max(1e-6, v["elapsed_s"]), 2),
            "unique_displayed_fps": round(v["displayed"] / max(1e-6, v["elapsed_s"]), 2),
        }
        for k, v in scene_stats.items()
        if v["captured"] > 0
    }

    start_occ_tracks = {
        "overall_occluded": aggregate_track_outcomes(
            [r for r in all_records if r["coverage_band"] != "0%" and r["temporal_mode"] == "start_occluded"]
        ),
        "by_coverage_band": {
            bname: aggregate_track_outcomes(
                [r for r in all_records if r["coverage_band"] == bname and r["temporal_mode"] in ("start_occluded", "clean")]
            )
            for bname, _, _, _ in bands
        },
        "band_40_50_by_placement": {
            pl: aggregate_track_outcomes(
                [r for r in all_records if r["coverage_band"] == ">40-50%" and r["temporal_mode"] == "start_occluded" and r["placement"] == pl]
            )
            for pl in placements
        },
    }
    arc_hist: dict[str, int] = {}
    for c in all_arcface_calls_per_frame:
        k = str(c) if c < 4 else "4+"
        arc_hist[k] = arc_hist.get(k, 0) + 1
    n_arc_frames = max(1, len(all_arcface_calls_per_frame))
    tot_arc_calls = int(sum(all_arcface_calls_per_frame))

    return {
        "mode": "live_https_replay",
        "coverage_definition": "box-area coverage (overlap(occluder, ref_face_box) / area(ref_face_box))",
        "split": split,
        "clip_subset": clip_subset,
        "distinct_people": {
            "enrolled": spec["distinct_people_enrolled"],
            "unenrolled": spec["distinct_people_unenrolled"],
            "total": spec["distinct_people_total"],
        },
        "source_eval_clips": len(selected_clips),
        "generated_clips_evaluated": len(all_records),
        "live_streaming": {
            "total_elapsed_s": round(tot_elapsed_s, 2),
            "frames_captured": tot_captured,
            "frames_processed": tot_processed,
            "frames_displayed": tot_displayed,
            "dropped_frames": tot_dropped,
            "drop_rate_pct": round(100.0 * tot_dropped / max(1, tot_captured), 2),
            "unique_processed_fps": round(tot_processed / max(1e-6, tot_elapsed_s), 2),
            "unique_displayed_fps": round(tot_displayed / max(1e-6, tot_elapsed_s), 2),
            "https_preview_frames_received": tot_https_frames,
            "https_preview_errors": tot_https_errors,
            "processing_median_ms": round(float(np.median(all_frame_lats_ms)), 2) if all_frame_lats_ms else None,
            "processing_p95_ms": round(float(np.percentile(all_frame_lats_ms, 95)), 2) if all_frame_lats_ms else None,
            "clip_p95_p95_ms": round(float(np.percentile(all_p95s, 95)), 2) if all_p95s else None,
            "arcface_calls_total": tot_arc_calls,
            "arcface_calls_per_sec": round(tot_arc_calls / max(1e-6, tot_elapsed_s), 2),
            "arcface_calls_per_frame_mean": round(tot_arc_calls / n_arc_frames, 3),
            "arcface_calls_per_frame_p95": round(float(np.percentile(all_arcface_calls_per_frame, 95)), 2) if all_arcface_calls_per_frame else 0.0,
            "arcface_calls_per_frame_max": int(max(all_arcface_calls_per_frame)) if all_arcface_calls_per_frame else 0,
            "arcface_burst_ge2_pct": round(100.0 * sum(1 for c in all_arcface_calls_per_frame if c >= 2) / n_arc_frames, 2),
            "arcface_burst_ge3_pct": round(100.0 * sum(1 for c in all_arcface_calls_per_frame if c >= 3) / n_arc_frames, 2),
            "arcface_calls_histogram": dict(sorted(arc_hist.items())),
            "arcface_trigger_reasons": dict(sorted(arcface_trigger_reasons.items(), key=lambda kv: -kv[1])),
            "non_embed_reasons": dict(sorted(non_embed_reasons.items(), key=lambda kv: -kv[1])),
            "max_wait_frames": int(max(all_wait_frames)) if all_wait_frames else 0,
            "p95_wait_frames": round(float(np.percentile(all_wait_frames, 95)), 2) if all_wait_frames else 0.0,
            "max_wait_tier0_frames": int(max(tier0_wait_frames)) if tier0_wait_frames else 0,
            "max_wait_ms": round(int(max(all_wait_frames)) * (1000.0 / fps), 1) if all_wait_frames else 0.0,
            "max_wait_tier0_ms": round(int(max(tier0_wait_frames)) * (1000.0 / fps), 1) if tier0_wait_frames else 0.0,
            "retry_attempts": tot_retries,
            "retry_helped": tot_retry_helped,
            "retry_rate_pct": round(100.0 * tot_retries / max(1, tot_processed), 2),
            "r50_submitted_total": r50_submitted_total,
            "r50_applied_total": r50_applied_total,
            "r50_discarded_total": r50_discarded_total,
            "soc_temp_median_c": round(float(np.median(temps)), 1) if temps else None,
            "soc_temp_max_c": round(float(np.max(temps)), 1) if temps else None,
            "by_scene_load": streaming_by_scene,
        },
        "by_coverage_band": by_band,
        "band_40_50_by_placement": by_placement_40_50,
        "band_40_50_by_temporal_mode": by_tmode_40_50,
        "start_occluded_per_track": start_occ_tracks,
        "processed_frames_only": {
            "by_coverage_band": proc_by_band,
            "band_40_50_by_placement": proc_by_placement_40_50,
            "band_40_50_by_temporal_mode": proc_by_tmode_40_50,
        },
        "empty_false_face_boxes": sum(r["false_face_boxes"] for r in all_records if r["clip_id"] == "hold_empty_corridor"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Controlled occlusion benchmark & live 720p 20 FPS HTTPS replay evaluator.")
    p.add_argument("--videos-dir", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--split", choices=("tuning", "holdout", "extra_holdout", "fresh_derf", "fresh_derf2"), default="tuning")
    p.add_argument("--clip-subset", choices=("all", "doorway", "classroom"), default="all")
    p.add_argument("--mode", choices=("offline", "live_https"), default="offline")
    p.add_argument(
        "--profile",
        choices=(
            "baseline",
            "a3_track_mem",
            "a5_standard",
            "standard",
            "quality",
            "a3_stagger_b1",
            "a5_stagger_b1",
            "a3_stagger_b2",
            "tb_8rps",
            "tb_9rps",
            "tb_10rps",
            "tb_8rps_no_r50",
            "tb_8rps_r50",
            "tb_8rps_curr_r50",
            "tb_8rps_fg_r50",
        ),
        default="standard",
    )
    p.add_argument("--embed-model", default="w600k_mbf.onnx")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    if args.profile == "baseline":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": False,
            "enable_staggered_refresh": False,
            "live_max_embeds_per_frame": 0,
        }
    elif args.profile == "a3_track_mem":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": False,
            "live_max_embeds_per_frame": 0,
        }
    elif args.profile == "a3_stagger_b1":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 1,
        }
    elif args.profile == "a5_stagger_b1":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": True,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 1,
        }
    elif args.profile == "a3_stagger_b2":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 2,
        }
    elif args.profile == "quality":
        patch = {
            "preset": PRESET_QUALITY,
            "detector_model": MODEL_SCRFD_25G,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": False,
            "enable_track_aware_retry": True,
            "enable_padded_crop_refinement": True,
            "enable_occlusion_track_memory": True,
        }
    elif args.profile in ("tb_8rps", "tb_9rps", "tb_10rps", "tb_8rps_no_r50"):
        rate = 8.0 if args.profile == "tb_8rps_no_r50" else float(args.profile.split("_")[1].replace("rps", ""))
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 1,
            "live_embed_budget_per_sec": rate,
            "live_embed_burst": 2,
            "enable_r50_second_opinion": False,
        }
    elif args.profile in ("tb_8rps_r50", "tb_8rps_curr_r50", "tb_8rps_fg_r50"):
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 1,
            "live_embed_budget_per_sec": 8.0,
            "live_embed_burst": 2,
            "enable_r50_second_opinion": True,
            "r50_match_thresh": 0.42,
            "r50_min_unknown_obs": 3,
            "r50_min_mbf_score": 0.22,
            "r50_cooldown_s": 1.5,
            "r50_result_max_age_s": 1.2,
            "r50_foreground_first": args.profile != "tb_8rps_curr_r50",
        }
    elif args.profile == "a5_standard":
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": True,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": False,
            "live_max_embeds_per_frame": 0,
            "enable_r50_second_opinion": False,
        }
    else:
        # standard default -> frozen 8/s shared token bucket (mobile-only Standard; R50 second opinion opt-in)
        patch = {
            "preset": PRESET_STANDARD,
            "detector_model": MODEL_SCRFD_500M,
            "detector_input_size": "640x384",
            "live_embed_cadence": 3,
            "det_conf_thresh": 0.45,
            "match_thresh": 0.45,
            "gated_low_light_clahe": True,
            "enable_bounded_retry": True,
            "enable_track_aware_retry": False,
            "enable_padded_crop_refinement": False,
            "enable_occlusion_track_memory": True,
            "enable_staggered_refresh": True,
            "live_max_embeds_per_frame": 1,
            "live_embed_budget_per_sec": 8.0,
            "live_embed_burst": 2,
            "enable_r50_second_opinion": False,
            "r50_match_thresh": 0.42,
            "r50_min_unknown_obs": 3,
            "r50_min_mbf_score": 0.22,
            "r50_cooldown_s": 1.5,
            "r50_result_max_age_s": 1.2,
            "r50_foreground_first": True,
        }

    if args.mode == "offline":
        settings = PipelineSettings(**patch)
        res = run_offline_evaluation(
            split=args.split,
            videos_dir=args.videos_dir,
            models_dir=args.models_dir,
            settings=settings,
            embed_model=args.embed_model,
            clip_subset=args.clip_subset,
        )
    else:
        res = run_live_https_replay(
            split=args.split,
            videos_dir=args.videos_dir,
            models_dir=args.models_dir,
            settings_patch=patch,
            embed_model=args.embed_model,
            clip_subset=args.clip_subset,
            fps=args.fps,
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
