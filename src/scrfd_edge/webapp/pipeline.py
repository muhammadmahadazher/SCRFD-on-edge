"""Unified multi-face recognition pipeline with CPU FP32 default, Mali Vulkan fallback, rectangular input, and live per-track ArcFace cadence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..align import align_face
from ..backends import NcnnVulkanBackend, OnnxCpuBackend, SCRFDBackend
from ..consistency import compute_box_iou
from ..decoder import Detection, decode_scrfd_outputs
from ..embedder import FaceEmbedder
from ..gallery import LABEL_NO_FACE, LABEL_UNKNOWN, OUTCOME_MATCH, OUTCOME_UNKNOWN
from ..tracking import CausalFaceTracker, compute_similarity_landmark_instability
from ..preprocess import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_LOW_LIGHT_LUMA_THRESH,
    compute_fast_luma_and_thumb,
    preprocess_image,
    preprocess_image_nchw,
    remap_detections,
)

BACKEND_MALI_FP16 = "mali_vulkan_fp16"
BACKEND_MALI_FP32 = "mali_vulkan_fp32"
BACKEND_CPU_ONNX = "cpu_onnx_fp32"
VALID_BACKENDS = (BACKEND_CPU_ONNX, BACKEND_MALI_FP16, BACKEND_MALI_FP32)

MODEL_SCRFD_500M = "scrfd_500m"
MODEL_SCRFD_25G = "scrfd_2.5g"
MODEL_SCRFD_10G = "scrfd_10g"
VALID_DETECTOR_MODELS = (MODEL_SCRFD_500M, MODEL_SCRFD_25G, MODEL_SCRFD_10G)

INPUT_SIZE_MAP: dict[str, tuple[int, int]] = {
    "640x640": (640, 640),
    "640x384": (640, 384),
    "480x288": (480, 288),
}
VALID_INPUT_SIZES = tuple(INPUT_SIZE_MAP.keys())

PRESET_STANDARD = "standard"
PRESET_HIGH_SENSITIVITY = "high_sensitivity"
PRESET_QUALITY = "quality"
PRESETS: dict[str, dict[str, Any]] = {
    PRESET_STANDARD: {
        "detector_model": MODEL_SCRFD_500M,
        "det_conf_thresh": 0.45,
        "match_thresh": 0.45,
        "uncertain_det_thresh": 0.50,
        "gated_low_light_clahe": True,
        "enable_bounded_retry": True,
        "description": "Calibrated ~20 FPS default (500M @ 0.45 WIDER 0.25-FPPI knee, gated low-light CLAHE, bounded 2.5G retry).",
    },
    PRESET_HIGH_SENSITIVITY: {
        "detector_model": MODEL_SCRFD_500M,
        "det_conf_thresh": 0.28,
        "match_thresh": 0.52,
        "uncertain_det_thresh": 0.50,
        "gated_low_light_clahe": True,
        "enable_bounded_retry": True,
        "description": "Surfaces uncertain/distant/dim faces (>=0.28) with gated low-light CLAHE and conservative match (>=0.52).",
    },
    PRESET_QUALITY: {
        "detector_model": MODEL_SCRFD_25G,
        "det_conf_thresh": 0.45,
        "match_thresh": 0.45,
        "uncertain_det_thresh": 0.50,
        "gated_low_light_clahe": True,
        "enable_bounded_retry": False,
        "description": "Higher-accuracy SCRFD 2.5G primary detector (+4.2 Medium / +8.2 Hard WIDER AP, ~16 FPS).",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_input_size(spec: str | tuple[int, int]) -> tuple[int, int]:
    if isinstance(spec, tuple):
        return (int(spec[0]), int(spec[1]))
    key = str(spec).lower().strip()
    if key not in INPUT_SIZE_MAP:
        raise ValueError(f"Unsupported detector_input_size {spec!r}; choose from {VALID_INPUT_SIZES}.")
    return INPUT_SIZE_MAP[key]


@dataclass
class PipelineSettings:
    detector_backend: str = BACKEND_CPU_ONNX
    detector_model: str = MODEL_SCRFD_500M
    detector_input_size: str = "640x384"
    live_embed_cadence: int = 3
    det_conf_thresh: float = 0.45
    match_thresh: float = 0.45
    uncertain_det_thresh: float = 0.50
    nms_thresh: float = 0.40
    gated_low_light_clahe: bool = True
    low_light_luma_thresh: float = DEFAULT_LOW_LIGHT_LUMA_THRESH
    enable_bounded_retry: bool = True
    preset: str = PRESET_STANDARD
    event_cooldown_s: float = 15.0
    store_snapshots: bool = False
    snapshot_retention_days: int = 7
    max_snapshots: int = 200
    max_upload_mb: int = 50
    max_clip_duration_s: int = 120


@dataclass
class FaceResult:
    track_id: int | None
    bbox: list[float]
    landmarks: list[list[float]]
    det_score: float
    outcome: str  # "match" | "unknown"
    label: str
    person_id: int | None
    match_score: float | None
    uncertain: bool
    landmark_instability: float | None = None
    embedding_fresh: bool = True
    refresh_reason: str = "every_frame"
    display_state: str = "unknown"  # "match" | "checking" | "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in self.landmarks],
            "det_score": round(float(self.det_score), 4),
            "outcome": self.outcome,
            "display_state": self.display_state,
            "label": self.label,
            "person_id": self.person_id,
            "match_score": round(float(self.match_score), 4) if self.match_score is not None else None,
            "uncertain": self.uncertain,
            "landmark_instability": (
                round(float(self.landmark_instability), 6) if self.landmark_instability is not None else None
            ),
            "embedding_fresh": self.embedding_fresh,
            "refresh_reason": self.refresh_reason,
        }


@dataclass
class FrameAnalysis:
    faces: list[FaceResult]
    backend_used: str
    precision_used: str
    fallback_active: bool
    fallback_reason: str | None
    detect_ms: float
    embed_total_ms: float
    total_ms: float
    arcface_calls: int = 0
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE
    detector_model: str = MODEL_SCRFD_500M
    clahe_applied: bool = False
    retry_attempted: bool = False
    retry_helped: bool = False
    retry_reason: str | None = None

    @property
    def has_faces(self) -> bool:
        return len(self.faces) > 0


@dataclass
class TrackTemporalState:
    track_id: int
    last_frame_idx: int
    last_bbox: np.ndarray
    last_landmarks: np.ndarray
    recent_labels: list[str] = field(default_factory=list)
    recent_match_scores: list[float] = field(default_factory=list)
    last_alert_ts: float = 0.0
    last_alert_key: str | None = None
    # Live-only per-track cached identity state
    cached_outcome: str | None = None
    cached_label: str | None = None
    cached_person_id: int | None = None
    cached_match_score: float | None = None
    cached_gallery_version: int = -1
    frames_since_embed: int = 0
    last_embed_frame_idx: int = -999999
    fresh_confirmation_count: int = 0

    def invalidate_cache(self) -> None:
        self.cached_outcome = None
        self.cached_label = None
        self.cached_person_id = None
        self.cached_match_score = None
        self.cached_gallery_version = -1
        self.frames_since_embed = 0


def _boxes_crossing_or_close(a: np.ndarray, b: np.ndarray, iou_thresh: float = 0.05, dist_ratio: float = 1.15) -> bool:
    if compute_box_iou(a, b) > iou_thresh:
        return True
    # Also treat horizontally close boxes with vertical overlap as an ambiguous crossing
    y_overlap = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    if y_overlap <= 0.0:
        return False
    wa = max(1.0, float(a[2] - a[0]))
    wb = max(1.0, float(b[2] - b[0]))
    cxa = 0.5 * float(a[0] + a[2])
    cxb = 0.5 * float(b[0] + b[2])
    return abs(cxa - cxb) < dist_ratio * 0.5 * (wa + wb)


class PerTrackTemporalMemory:
    """Maintains independent temporal evidence, crossing/gallery cache invalidation, and cooldown per track."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 8) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self._tracker = CausalFaceTracker(iou_threshold=self.iou_threshold, max_missed_frames=self.max_missed_frames)
        self._tracks: dict[int, TrackTemporalState] = {}
        self._frame_idx = 0

    def reset(self) -> None:
        self._tracker = CausalFaceTracker(iou_threshold=self.iou_threshold, max_missed_frames=self.max_missed_frames)
        self._tracks.clear()
        self._frame_idx = 0

    @property
    def frame_idx(self) -> int:
        return self._frame_idx

    def peek_landmark_instability(
        self,
        detections: Sequence[Detection],
        *,
        max_frame_gap: int = 1,
    ) -> list[tuple[int | None, float | None, bool]]:
        """Read-only causal provisional track match & similarity-invariant landmark instability.

        Does NOT mutate tracker state, track history, or frame_idx. Used strictly before the
        adaptive retry decision so the actual tracker advances exactly once on final detections.

        Returns per-detection tuples: (provisional_track_id, landmark_instability, is_ambiguous).
        Returns instability=None for new tracks, expired/lost tracks, reacquired tracks
        (frame gap > max_frame_gap), ambiguous crossings, or missing/degenerate landmarks.
        """
        fidx = self._frame_idx
        active_tracks: dict[int, TrackTemporalState] = {
            tid: st
            for tid, st in self._tracks.items()
            if st.last_frame_idx < fidx and (fidx - st.last_frame_idx) <= self.max_missed_frames
        }
        if not detections or not active_tracks:
            return [(None, None, False) for _ in detections]

        # Pairwise proximity/crossing check among current detections (read-only)
        det_crossing: list[bool] = [False] * len(detections)
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                if _boxes_crossing_or_close(detections[i].bbox, detections[j].bbox):
                    det_crossing[i] = True
                    det_crossing[j] = True

        used_tracks: set[int] = set()
        out: list[tuple[int | None, float | None, bool]] = []
        for idx, det in enumerate(detections):
            competing = [
                tid
                for tid, st in active_tracks.items()
                if compute_box_iou(det.bbox, st.last_bbox) >= 0.10
                or _boxes_crossing_or_close(det.bbox, st.last_bbox, iou_thresh=0.10, dist_ratio=0.95)
            ]
            is_ambiguous = bool(det_crossing[idx] or len(competing) >= 2)
            if is_ambiguous:
                out.append((None, None, True))
                continue

            best_tid: int | None = None
            best_iou = self.iou_threshold
            for tid, st in active_tracks.items():
                if tid in used_tracks:
                    continue
                iou = compute_box_iou(det.bbox, st.last_bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                out.append((None, None, False))
                continue

            used_tracks.add(best_tid)
            st = active_tracks[best_tid]
            frame_gap = fidx - st.last_frame_idx
            if frame_gap <= 0 or frame_gap > max(1, int(max_frame_gap)):
                # Reacquired after missing frames: natural pose change, not landmark jitter
                out.append((best_tid, None, False))
                continue

            prev_kps = np.asarray(st.last_landmarks, dtype=np.float64)
            curr_kps = np.asarray(det.landmarks, dtype=np.float64)
            if (
                prev_kps.shape != (5, 2)
                or curr_kps.shape != (5, 2)
                or not np.all(np.isfinite(prev_kps))
                or not np.all(np.isfinite(curr_kps))
            ):
                out.append((best_tid, None, False))
                continue
            inter_ocular = float(np.linalg.norm(curr_kps[1] - curr_kps[0]))
            if inter_ocular <= 1e-3:
                out.append((best_tid, None, False))
                continue

            instab = compute_similarity_landmark_instability(prev_kps, curr_kps)
            out.append((best_tid, float(instab), False))
        return out

    def step(
        self,
        detections: Sequence[Detection],
    ) -> list[tuple[int, float | None, bool, bool, bool]]:
        """Assign causal track IDs, expire lost tracks, and detect ambiguous face crossings.

        Returns per-detection tuples: (track_id, landmark_instability, is_new, is_reacquired, is_crossing).
        """
        fidx = self._frame_idx
        self._frame_idx += 1

        # Expire lost tracks BEFORE matching so lost tracks never retain stale cached identities
        expired_ids = [
            tid for tid, st in self._tracks.items() if (fidx - st.last_frame_idx) > self.max_missed_frames
        ]
        for tid in expired_ids:
            del self._tracks[tid]

        # Detect multi-track assignment ambiguity BEFORE tracker update
        ambiguous_prev_tracks: set[int] = set()
        det_has_ambiguous_match: list[bool] = []
        for det in detections:
            competing = [
                tid
                for tid, st in self._tracks.items()
                if compute_box_iou(det.bbox, st.last_bbox) >= 0.10
                or _boxes_crossing_or_close(det.bbox, st.last_bbox, iou_thresh=0.10, dist_ratio=0.95)
            ]
            if len(competing) >= 2:
                det_has_ambiguous_match.append(True)
                ambiguous_prev_tracks.update(competing)
            else:
                det_has_ambiguous_match.append(False)

        # Detect pairwise proximity/overlap between detections in the current frame
        det_crossing: list[bool] = [False] * len(detections)
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                if _boxes_crossing_or_close(detections[i].bbox, detections[j].bbox):
                    det_crossing[i] = True
                    det_crossing[j] = True

        prev_matches = self._tracker.match_previous(detections, fidx)
        track_ids = self._tracker.update(detections, fidx)

        results: list[tuple[int, float | None, bool, bool, bool]] = []
        for idx, (det, (prev_tid, prev_kps), tid) in enumerate(zip(detections, prev_matches, track_ids)):
            instab: float | None = None
            if prev_tid is not None and prev_kps is not None and prev_tid == tid:
                instab = compute_similarity_landmark_instability(prev_kps, det.landmarks)

            st = self._tracks.get(tid)
            is_new = st is None
            is_reacquired = False
            is_crossing = bool(det_crossing[idx] or det_has_ambiguous_match[idx] or tid in ambiguous_prev_tracks)

            if st is None:
                st = TrackTemporalState(
                    track_id=tid,
                    last_frame_idx=fidx,
                    last_bbox=det.bbox.copy(),
                    last_landmarks=det.landmarks.copy(),
                )
                self._tracks[tid] = st
            else:
                if (fidx - st.last_frame_idx) > 1:
                    is_reacquired = True
                st.last_frame_idx = fidx
                st.last_bbox = det.bbox.copy()
                st.last_landmarks = det.landmarks.copy()

            # Expire cached identity immediately on reacquisition or ambiguous crossing
            if is_reacquired or is_crossing:
                st.invalidate_cache()

            results.append((tid, instab, is_new, is_reacquired, is_crossing))

        # Also expire any other active track involved in an ambiguous crossing
        for tid in ambiguous_prev_tracks:
            st = self._tracks.get(tid)
            if st is not None:
                st.invalidate_cache()

        return results

    def should_refresh_embedding(
        self,
        track_id: int,
        *,
        cadence: int,
        gallery_version: int,
        uncertain: bool,
        is_new: bool,
        is_reacquired: bool,
        is_crossing: bool,
    ) -> tuple[bool, str]:
        if cadence <= 1:
            return True, "every_frame"
        st = self._tracks.get(track_id)
        if st is None or is_new:
            return True, "new_track"
        if is_reacquired:
            st.invalidate_cache()
            return True, "reacquired_track"
        if is_crossing:
            st.invalidate_cache()
            return True, "ambiguous_crossing"
        if uncertain:
            return True, "uncertain_detection"
        if st.cached_label is None or st.cached_outcome is None:
            return True, "cache_empty"
        if st.cached_gallery_version != gallery_version:
            st.invalidate_cache()
            return True, "gallery_changed"
        if st.frames_since_embed >= cadence:
            return True, "cadence_refresh"
        st.frames_since_embed += 1
        return False, "cached"

    def get_cached_identity(self, track_id: int) -> tuple[str, str, int | None, float | None] | None:
        st = self._tracks.get(track_id)
        if st is None or st.cached_outcome is None or st.cached_label is None:
            return None
        return (st.cached_outcome, st.cached_label, st.cached_person_id, st.cached_match_score)

    def get_fresh_confirmation_count(self, track_id: int) -> int:
        st = self._tracks.get(track_id)
        return int(st.fresh_confirmation_count) if st is not None else 0

    def update_fresh_identity(
        self,
        track_id: int,
        *,
        outcome: str,
        label: str,
        person_id: int | None,
        match_score: float | None,
        gallery_version: int,
    ) -> None:
        st = self._tracks.get(track_id)
        if st is None:
            return
        st.cached_outcome = outcome
        st.cached_label = label
        st.cached_person_id = person_id
        st.cached_match_score = match_score
        st.cached_gallery_version = int(gallery_version)
        st.frames_since_embed = 1
        st.last_embed_frame_idx = self._frame_idx - 1
        st.fresh_confirmation_count += 1
        st.recent_labels.append(label)
        if len(st.recent_labels) > 10:
            st.recent_labels.pop(0)
        if match_score is not None:
            st.recent_match_scores.append(float(match_score))
            if len(st.recent_match_scores) > 10:
                st.recent_match_scores.pop(0)

    def should_emit_alert(self, track_id: int, alert_key: str, now_ts: float, cooldown_s: float) -> bool:
        st = self._tracks.get(track_id)
        if st is None:
            return True
        if st.last_alert_key != alert_key:
            if st.last_alert_key is None or (st.last_alert_key == LABEL_UNKNOWN and alert_key != LABEL_UNKNOWN):
                st.last_alert_key = alert_key
                st.last_alert_ts = now_ts
                return True
        if (now_ts - st.last_alert_ts) >= max(0.0, float(cooldown_s)):
            st.last_alert_key = alert_key
            st.last_alert_ts = now_ts
            return True
        return False


class BoundedRetryController:
    """Rate-capped second-pass trigger using strictly runtime-available signals.

    Signals (evaluated only when budget permits):
    - track_lost: a face was detected 1-2 frames ago and primary just returned 0 detections
    - subthresh_candidate: primary raw score map contains a near-threshold candidate in [0.22, conf_thresh)
    - uncertain_box: primary returned an uncertain detection (< uncertain_thresh)
    - landmark_instability: (opt-in) a reliably associated face track exhibits normalized 5-landmark
      Procrustes instability >= instability_thresh relative to its strictly previous frame
    - dim_or_motion_probe: 0 detections with low luma or frame motion, rate-limited by probe_gap_frames
    """

    def __init__(
        self,
        *,
        window_frames: int = 10,
        max_retries_per_window: int = 2,
        min_gap_frames: int = 2,
        probe_gap_frames: int = 5,
        subthresh_floor: float = 0.22,
        motion_mad_thresh: float = 3.5,
        enable_landmark_instability: bool = False,
        instability_thresh: float = 0.08,
        use_min_face_conf: bool = False,
        enable_missing_face_rules: bool = True,
    ) -> None:
        self.window_frames = max(1, int(window_frames))
        self.max_retries_per_window = max(0, int(max_retries_per_window))
        self.min_gap_frames = max(1, int(min_gap_frames))
        self.probe_gap_frames = max(1, int(probe_gap_frames))
        self.subthresh_floor = float(subthresh_floor)
        self.motion_mad_thresh = float(motion_mad_thresh)
        self.enable_landmark_instability = bool(enable_landmark_instability)
        self.instability_thresh = float(instability_thresh)
        self.use_min_face_conf = bool(use_min_face_conf)
        self.enable_missing_face_rules = bool(enable_missing_face_rules)
        self.reset()

    def reset(self) -> None:
        self._frame_idx = 0
        self._frames_since_face = 0
        self._prev_thumb: np.ndarray | None = None
        self._last_retry_fidx = -999999
        self._last_probe_fidx = -999999
        self._recent_retries: deque[int] = deque()

    def evaluate(
        self,
        primary_dets: Sequence[Detection],
        raw_max_score: float,
        *,
        conf_thresh: float,
        uncertain_thresh: float,
        mean_luma: float,
        thumb: np.ndarray,
        luma_thresh: float = DEFAULT_LOW_LIGHT_LUMA_THRESH,
        max_landmark_instability: float | None = None,
    ) -> str | None:
        fidx = self._frame_idx
        self._frame_idx += 1

        motion_mad = 0.0
        if self._prev_thumb is not None and self._prev_thumb.shape == thumb.shape:
            motion_mad = float(np.mean(np.abs(thumb.astype(np.int16) - self._prev_thumb.astype(np.int16))))
        self._prev_thumb = thumb

        while self._recent_retries and (fidx - self._recent_retries[0]) >= self.window_frames:
            self._recent_retries.popleft()

        budget_ok = (
            self.max_retries_per_window > 0
            and len(self._recent_retries) < self.max_retries_per_window
            and (fidx - self._last_retry_fidx) >= self.min_gap_frames
        )

        reason: str | None = None
        if len(primary_dets) == 0:
            if budget_ok and self.enable_missing_face_rules:
                if 0 < self._frames_since_face <= 2:
                    reason = "track_lost"
                elif self.subthresh_floor <= raw_max_score < conf_thresh:
                    reason = "subthresh_candidate"
                elif (mean_luma < luma_thresh or motion_mad > self.motion_mad_thresh) and (
                    fidx - self._last_probe_fidx
                ) >= self.probe_gap_frames:
                    reason = "dim_or_motion_probe"
        else:
            ref_det = (
                min(float(d.score) for d in primary_dets)
                if self.use_min_face_conf
                else max(float(d.score) for d in primary_dets)
            )
            if ref_det < uncertain_thresh and budget_ok:
                reason = "uncertain_box"
            elif (
                self.enable_landmark_instability
                and budget_ok
                and max_landmark_instability is not None
                and float(max_landmark_instability) >= self.instability_thresh
            ):
                reason = "landmark_instability"

        if reason is not None:
            self._last_retry_fidx = fidx
            self._recent_retries.append(fidx)
            if reason == "dim_or_motion_probe":
                self._last_probe_fidx = fidx

        return reason

    def observe_final_detections(self, final_dets: Sequence[Detection]) -> None:
        if final_dets:
            self._frames_since_face = 1
        elif self._frames_since_face > 0:
            self._frames_since_face += 1


class FallbackDetectorManager:
    """Manages CPU ONNX FP32 default detector, Quality/Max-Accuracy models, Mali Vulkan fallback, and bounded 2.5G retry."""

    def __init__(
        self,
        *,
        onnx_det_path: Path,
        ncnn_param_path: Path,
        ncnn_bin_path: Path,
        preferred_backend: str = BACKEND_CPU_ONNX,
        detector_model: str = MODEL_SCRFD_500M,
        input_size: str = "640x384",
        gpu_factory: Callable[[str], SCRFDBackend] | None = None,
        cpu_factory: Callable[[], SCRFDBackend] | None = None,
        secondary_factory: Callable[[], SCRFDBackend] | None = None,
        cpu_threads: int = 4,
        cpu_allow_spinning: bool = False,
    ) -> None:
        self._onnx_det_path = Path(onnx_det_path)
        self._models_dir = self._onnx_det_path.parent
        self._ncnn_param_path = Path(ncnn_param_path)
        self._ncnn_bin_path = Path(ncnn_bin_path)
        self._cpu_threads = cpu_threads
        self._cpu_allow_spinning = cpu_allow_spinning
        self._custom_gpu_factory = gpu_factory
        self._custom_cpu_factory = cpu_factory
        self._custom_secondary_factory = secondary_factory

        self._lock = threading.Lock()
        self._preferred_backend = preferred_backend if preferred_backend in VALID_BACKENDS else BACKEND_CPU_ONNX
        self._requested_model = detector_model if detector_model in VALID_DETECTOR_MODELS else MODEL_SCRFD_500M
        self._actual_model = MODEL_SCRFD_500M
        self._input_size_key = input_size if input_size in INPUT_SIZE_MAP else "640x640"
        self._input_size: tuple[int, int] = INPUT_SIZE_MAP[self._input_size_key]
        self._active_backend: SCRFDBackend | None = None
        self._secondary_backend: SCRFDBackend | None = None
        self._secondary_input_size_key: str | None = None
        self._secondary_unavailable: bool = False
        self._actual_backend_key: str = BACKEND_CPU_ONNX
        self._actual_backend_label: str = "uninitialized"
        self._actual_precision: str = "FP32"
        self._fallback_active: bool = False
        self._fallback_reason: str | None = None
        self._fallback_switched_at: str | None = None

        self._initialize_backend(self._preferred_backend, self._input_size_key, self._requested_model)

    @property
    def input_size(self) -> tuple[int, int]:
        with self._lock:
            return self._input_size

    @property
    def detector_model(self) -> str:
        with self._lock:
            return self._actual_model

    @property
    def needs_rgb_uint8(self) -> bool:
        with self._lock:
            if self._active_backend is None:
                return True
            return bool(getattr(self._active_backend, "needs_rgb_uint8", True))

    def _resolve_onnx_path(self, size_key: str, model_key: str) -> tuple[Path, str, str]:
        prefix = f"{model_key}_bnkps"
        shaped = self._models_dir / f"{prefix}_{size_key}.onnx"
        if shaped.is_file():
            return shaped, size_key, model_key
        sq = self._models_dir / f"{prefix}_640x640.onnx"
        if sq.is_file():
            return sq, "640x640", model_key
        # Safe fallback to 500M when optional 2.5G/10G weights are not present locally
        shaped_500 = self._models_dir / f"scrfd_500m_bnkps_{size_key}.onnx"
        if shaped_500.is_file():
            return shaped_500, size_key, MODEL_SCRFD_500M
        return self._onnx_det_path, "640x640", MODEL_SCRFD_500M

    def _resolve_ncnn_paths(self, size_key: str) -> tuple[Path, Path, str]:
        p = self._models_dir / f"scrfd_500m_bnkps_{size_key}.ncnn.param"
        b = self._models_dir / f"scrfd_500m_bnkps_{size_key}.ncnn.bin"
        if p.is_file() and b.is_file():
            return p, b, size_key
        return self._ncnn_param_path, self._ncnn_bin_path, "640x640"

    def _create_gpu(self, precision: str, size_key: str) -> tuple[SCRFDBackend, str]:
        if self._custom_gpu_factory is not None:
            return self._custom_gpu_factory(precision), size_key
        p, b, actual_key = self._resolve_ncnn_paths(size_key)
        return (
            NcnnVulkanBackend(param_path=p, bin_path=b, precision=precision, device_substring="Mali-G610"),
            actual_key,
        )

    def _create_cpu(self, size_key: str, model_key: str) -> tuple[SCRFDBackend, str, str]:
        if self._custom_cpu_factory is not None:
            return self._custom_cpu_factory(), size_key, model_key
        onnx_path, actual_key, actual_model = self._resolve_onnx_path(size_key, model_key)
        return (
            OnnxCpuBackend(
                model_path=onnx_path,
                intra_op_num_threads=self._cpu_threads,
                allow_spinning=self._cpu_allow_spinning,
            ),
            actual_key,
            actual_model,
        )

    def _close_active_locked(self) -> None:
        if self._active_backend is not None:
            try:
                self._active_backend.close()
            except Exception:
                pass
            self._active_backend = None

    def _close_secondary_locked(self) -> None:
        if self._secondary_backend is not None:
            try:
                self._secondary_backend.close()
            except Exception:
                pass
            self._secondary_backend = None
            self._secondary_input_size_key = None

    def _activate_cpu_locked(
        self, size_key: str, model_key: str, *, fallback: bool, reason: str | None
    ) -> None:
        self._close_active_locked()
        cpu_det, actual_key, actual_model = self._create_cpu(size_key, model_key)
        self._active_backend = cpu_det
        self._input_size_key = actual_key
        self._input_size = INPUT_SIZE_MAP[actual_key]
        self._actual_model = actual_model
        self._actual_backend_key = BACKEND_CPU_ONNX
        self._actual_backend_label = getattr(cpu_det, "backend_name", "onnxruntime-cpu")
        self._actual_precision = "FP32"
        self._fallback_active = fallback
        self._fallback_reason = reason
        self._fallback_switched_at = _utc_now_iso() if fallback else None
        if self._secondary_input_size_key != actual_key:
            self._close_secondary_locked()
            self._secondary_unavailable = False

    def _initialize_backend(self, requested: str, size_key: str, model_key: str | None = None) -> None:
        with self._lock:
            self._preferred_backend = requested
            req_model = model_key if model_key is not None else self._requested_model
            self._requested_model = req_model if req_model in VALID_DETECTOR_MODELS else MODEL_SCRFD_500M
            if requested == BACKEND_CPU_ONNX or self._requested_model != MODEL_SCRFD_500M:
                self._activate_cpu_locked(size_key, self._requested_model, fallback=False, reason=None)
                return

            precision = "fp16" if requested == BACKEND_MALI_FP16 else "fp32"
            try:
                self._close_active_locked()
                gpu_det, actual_key = self._create_gpu(precision, size_key)
                self._active_backend = gpu_det
                self._input_size_key = actual_key
                self._input_size = INPUT_SIZE_MAP[actual_key]
                self._actual_model = MODEL_SCRFD_500M
                self._actual_backend_key = requested
                dev_name = getattr(gpu_det, "device_name", "Mali-G610")
                self._actual_backend_label = f"ncnn-vulkan ({dev_name})"
                self._actual_precision = precision.upper()
                self._fallback_active = False
                self._fallback_reason = None
                self._fallback_switched_at = None
            except Exception as exc:
                self._activate_cpu_locked(
                    size_key,
                    self._requested_model,
                    fallback=True,
                    reason=f"GPU init failed ({requested}): {exc}",
                )

    def set_preferred_backend(
        self,
        requested: str,
        *,
        input_size: str | None = None,
        detector_model: str | None = None,
    ) -> dict[str, Any]:
        if requested not in VALID_BACKENDS:
            raise ValueError(f"Unsupported detector backend {requested!r}; choose from {VALID_BACKENDS}.")
        size_key = input_size if input_size is not None else self._input_size_key
        if size_key not in INPUT_SIZE_MAP:
            raise ValueError(f"Unsupported detector_input_size {size_key!r}; choose from {VALID_INPUT_SIZES}.")
        model_key = detector_model if detector_model is not None else self._requested_model
        if model_key not in VALID_DETECTOR_MODELS:
            raise ValueError(f"Unsupported detector_model {model_key!r}; choose from {VALID_DETECTOR_MODELS}.")
        self._initialize_backend(requested, size_key, model_key)
        return self.status()

    def set_input_size(self, size_key: str) -> dict[str, Any]:
        if size_key not in INPUT_SIZE_MAP:
            raise ValueError(f"Unsupported detector_input_size {size_key!r}; choose from {VALID_INPUT_SIZES}.")
        self._initialize_backend(self._preferred_backend, size_key, self._requested_model)
        return self.status()

    def set_detector_model(self, model_key: str) -> dict[str, Any]:
        if model_key not in VALID_DETECTOR_MODELS:
            raise ValueError(f"Unsupported detector_model {model_key!r}; choose from {VALID_DETECTOR_MODELS}.")
        self._initialize_backend(self._preferred_backend, self._input_size_key, model_key)
        return self.status()

    def has_secondary_detector(self) -> bool:
        with self._lock:
            if self._actual_model != MODEL_SCRFD_500M:
                return False
            if self._custom_secondary_factory is not None:
                return True
            if self._secondary_backend is not None:
                return True
            if self._secondary_unavailable:
                return False
            sec_path = self._models_dir / f"scrfd_2.5g_bnkps_{self._input_size_key}.onnx"
            return sec_path.is_file()

    def infer_secondary_raw(self, nchw_float32: np.ndarray) -> list[np.ndarray] | None:
        """Lazily load and run the stronger SCRFD-2.5G model on the exact same preprocessed NCHW tensor."""
        with self._lock:
            if self._actual_model != MODEL_SCRFD_500M or self._secondary_unavailable:
                return None
            if self._secondary_backend is None:
                if self._custom_secondary_factory is not None:
                    self._secondary_backend = self._custom_secondary_factory()
                    self._secondary_input_size_key = self._input_size_key
                else:
                    sec_path = self._models_dir / f"scrfd_2.5g_bnkps_{self._input_size_key}.onnx"
                    if not sec_path.is_file():
                        self._secondary_unavailable = True
                        return None
                    self._secondary_backend = OnnxCpuBackend(
                        model_path=sec_path,
                        intra_op_num_threads=self._cpu_threads,
                        allow_spinning=self._cpu_allow_spinning,
                    )
                    self._secondary_input_size_key = self._input_size_key
            dummy_rgb = np.empty((0, 0, 3), dtype=np.uint8)
            return self._secondary_backend.infer_raw(dummy_rgb, nchw_float32)

    def status(self) -> dict[str, Any]:
        with self._lock:
            sec_avail = (
                self._actual_model == MODEL_SCRFD_500M
                and (
                    self._custom_secondary_factory is not None
                    or self._secondary_backend is not None
                    or (self._models_dir / f"scrfd_2.5g_bnkps_{self._input_size_key}.onnx").is_file()
                )
            )
            return {
                "preferred_backend": self._preferred_backend,
                "actual_backend_key": self._actual_backend_key,
                "actual_backend": self._actual_backend_label,
                "actual_precision": self._actual_precision,
                "detector_model": self._actual_model,
                "requested_detector_model": self._requested_model,
                "secondary_retry_available": sec_avail,
                "input_size": self._input_size_key,
                "fallback_active": self._fallback_active,
                "fallback_reason": self._fallback_reason,
                "fallback_switched_at": self._fallback_switched_at,
            }

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> tuple[list[np.ndarray], dict[str, Any]]:
        with self._lock:
            if self._active_backend is None:
                self._activate_cpu_locked(
                    self._input_size_key,
                    self._requested_model,
                    fallback=self._preferred_backend != BACKEND_CPU_ONNX,
                    reason="No active detector",
                )
            try:
                raw = self._active_backend.infer_raw(rgb_uint8, nchw_float32)
            except Exception as exc:
                if self._actual_backend_key != BACKEND_CPU_ONNX:
                    self._activate_cpu_locked(
                        self._input_size_key,
                        self._requested_model,
                        fallback=True,
                        reason=f"GPU inference error ({self._actual_backend_key}): {exc}",
                    )
                    raw = self._active_backend.infer_raw(rgb_uint8, nchw_float32)
                else:
                    raise
            meta = {
                "actual_backend": self._actual_backend_label,
                "actual_precision": self._actual_precision,
                "detector_model": self._actual_model,
                "input_size": self._input_size,
                "fallback_active": self._fallback_active,
                "fallback_reason": self._fallback_reason,
            }
            return raw, meta

    def close(self) -> None:
        with self._lock:
            self._close_active_locked()
            self._close_secondary_locked()


class RecognitionPipeline:
    """Shared multi-face SCRFD -> alignment -> ArcFace -> FAISS pipeline for live, photo, and clip flows."""

    def __init__(
        self,
        *,
        detector_manager: FallbackDetectorManager,
        embedder: FaceEmbedder,
        gallery_store: Any,
    ) -> None:
        self.detector_manager = detector_manager
        self.embedder = embedder
        self.gallery_store = gallery_store
        self._embed_lock = threading.Lock()

    def detect_faces(
        self,
        bgr_image: np.ndarray,
        *,
        conf_thresh: float = 0.45,
        nms_thresh: float = 0.40,
        uncertain_thresh: float = 0.50,
        gated_low_light_clahe: bool = False,
        low_light_luma_thresh: float = DEFAULT_LOW_LIGHT_LUMA_THRESH,
        enable_bounded_retry: bool = False,
        retry_controller: BoundedRetryController | None = None,
        provisional_tracker: PerTrackTemporalMemory | None = None,
        symmetric_secondary_selection: bool = False,
    ) -> tuple[list[Detection], dict[str, Any], float]:
        t0 = time.perf_counter()
        in_size = self.detector_manager.input_size

        mean_luma = 128.0
        thumb: np.ndarray | None = None
        if gated_low_light_clahe or (enable_bounded_retry and retry_controller is not None):
            mean_luma, thumb = compute_fast_luma_and_thumb(bgr_image)
        apply_clahe = bool(gated_low_light_clahe and mean_luma < low_light_luma_thresh)

        if self.detector_manager.needs_rgb_uint8:
            rgb_u8, nchw_f32, lb = preprocess_image(bgr_image, in_size, apply_clahe=apply_clahe)
        else:
            nchw_f32, lb = preprocess_image_nchw(bgr_image, in_size, apply_clahe=apply_clahe)
            rgb_u8 = np.empty((0, 0, 3), dtype=np.uint8)
        raw, meta = self.detector_manager.infer_raw(rgb_u8, nchw_f32)
        actual_size = meta.get("input_size", in_size)
        dets = remap_detections(
            decode_scrfd_outputs(raw, actual_size, conf_threshold=conf_thresh, nms_threshold=nms_thresh),
            lb,
        )

        retry_attempted = False
        retry_helped = False
        retry_reason: str | None = None
        provisional_max_instab: float | None = None
        if (
            enable_bounded_retry
            and retry_controller is not None
            and self.detector_manager.has_secondary_detector()
        ):
            raw_max = max((float(np.max(t)) for t in raw if t.shape[-1] == 1), default=0.0)
            if thumb is None:
                mean_luma, thumb = compute_fast_luma_and_thumb(bgr_image)
            if (
                retry_controller.enable_landmark_instability
                and provisional_tracker is not None
                and len(dets) > 0
            ):
                # Read-only causal match against strictly previous tracks (zero state mutation)
                provisional = provisional_tracker.peek_landmark_instability(dets)
                instabs = [inst for (_tid, inst, is_amb) in provisional if (inst is not None and not is_amb)]
                if instabs:
                    provisional_max_instab = max(instabs)
            reason = retry_controller.evaluate(
                dets,
                raw_max,
                conf_thresh=conf_thresh,
                uncertain_thresh=uncertain_thresh,
                mean_luma=mean_luma,
                thumb=thumb,
                luma_thresh=low_light_luma_thresh,
                max_landmark_instability=provisional_max_instab,
            )
            if reason is not None:
                raw2 = self.detector_manager.infer_secondary_raw(nchw_f32)
                if raw2 is not None:
                    retry_attempted = True
                    retry_reason = reason
                    sec_conf = max(0.35, min(conf_thresh, 0.45))
                    dets2 = remap_detections(
                        decode_scrfd_outputs(raw2, actual_size, conf_threshold=sec_conf, nms_threshold=nms_thresh),
                        lb,
                    )
                    if symmetric_secondary_selection:
                        # Identical candidate selection rule across confidence-only and landmark-aware policies:
                        # accept secondary detections whenever 2.5G recovers more faces or yields higher mean score
                        # (or preserves all faces when triggered by landmark instability).
                        prev_mean = float(np.mean([float(d.score) for d in dets])) if dets else 0.0
                        new_mean = float(np.mean([float(d.score) for d in dets2])) if dets2 else 0.0
                        if (
                            len(dets2) > len(dets)
                            or (len(dets2) > 0 and len(dets2) == len(dets) and new_mean >= prev_mean - 0.02)
                        ):
                            dets = dets2
                            retry_helped = True
                    else:
                        prev_max = max((float(d.score) for d in dets), default=0.0)
                        new_max = max((float(d.score) for d in dets2), default=0.0)
                        if (len(dets) == 0 and len(dets2) > 0) or (len(dets2) > 0 and new_max > prev_max + 0.05):
                            dets = dets2
                            retry_helped = True
            retry_controller.observe_final_detections(dets)

        meta = {
            **meta,
            "clahe_applied": apply_clahe,
            "retry_attempted": retry_attempted,
            "retry_helped": retry_helped,
            "retry_reason": retry_reason,
            "provisional_max_instability": provisional_max_instab,
        }
        det_ms = (time.perf_counter() - t0) * 1000.0
        return dets, meta, det_ms

    def extract_enrollment_candidates(
        self,
        bgr_image: np.ndarray,
        *,
        conf_thresh: float = 0.50,
        nms_thresh: float = 0.40,
        max_candidates: int = 6,
    ) -> list[tuple[Detection, np.ndarray, np.ndarray]]:
        """Detect, filter, sort left-to-right, align, and embed candidate faces for enrollment selection."""
        dets, _, _ = self.detect_faces(bgr_image, conf_thresh=conf_thresh, nms_thresh=nms_thresh)
        if len(dets) == 0:
            raise ValueError("No face detected in enrollment image. Ensure the face is clearly visible and well-lit.")
        valid_dets = []
        too_small: list[tuple[int, int]] = []
        for det in dets:
            bw = float(det.bbox[2] - det.bbox[0])
            bh = float(det.bbox[3] - det.bbox[1])
            if min(bw, bh) < 24.0:
                too_small.append((int(round(bw)), int(round(bh))))
            else:
                valid_dets.append(det)
        if not valid_dets:
            bw, bh = too_small[0]
            raise ValueError(
                f"Face is too small ({bw}x{bh} px); move closer or use a clearer photo."
            )
        # Sort left-to-right so candidate #1, #2, ... match operator's visual scan order
        valid_dets.sort(key=lambda d: float(d.bbox[0]))
        valid_dets = valid_dets[: max(1, int(max_candidates))]
        candidates: list[tuple[Detection, np.ndarray, np.ndarray]] = []
        for det in valid_dets:
            crop, _ = align_face(bgr_image, det.landmarks, image_size=int(self.embedder.input_size[0]))
            with self._embed_lock:
                embedding = self.embedder.embed(crop)
            candidates.append((det, crop, embedding))
        return candidates

    def extract_single_enrollment_face(
        self,
        bgr_image: np.ndarray,
        *,
        conf_thresh: float = 0.50,
        nms_thresh: float = 0.40,
    ) -> tuple[Detection, np.ndarray, np.ndarray]:
        """Require exactly ONE clear face for enrollment; reject 0, >1, or tiny faces explicitly."""
        dets, _, _ = self.detect_faces(bgr_image, conf_thresh=conf_thresh, nms_thresh=nms_thresh)
        if len(dets) == 0:
            raise ValueError("No face detected in enrollment image. Ensure the face is clearly visible and well-lit.")
        if len(dets) > 1:
            raise ValueError(f"Multiple faces detected ({len(dets)}); enrollment requires exactly one face.")
        det = dets[0]
        bw = float(det.bbox[2] - det.bbox[0])
        bh = float(det.bbox[3] - det.bbox[1])
        if min(bw, bh) < 24.0:
            raise ValueError(
                f"Face is too small ({int(round(bw))}x{int(round(bh))} px); move closer or use a clearer photo."
            )
        crop, _ = align_face(bgr_image, det.landmarks, image_size=int(self.embedder.input_size[0]))
        with self._embed_lock:
            embedding = self.embedder.embed(crop)
        return det, crop, embedding

    def analyze_frame(
        self,
        bgr_image: np.ndarray,
        settings: PipelineSettings,
        *,
        tracker: PerTrackTemporalMemory | None = None,
        live_embed_cadence: int = 1,
        retry_controller: BoundedRetryController | None = None,
        symmetric_secondary_selection: bool = False,
    ) -> FrameAnalysis:
        t_start = time.perf_counter()
        dets, meta, det_ms = self.detect_faces(
            bgr_image,
            conf_thresh=settings.det_conf_thresh,
            nms_thresh=settings.nms_thresh,
            uncertain_thresh=settings.uncertain_det_thresh,
            gated_low_light_clahe=settings.gated_low_light_clahe,
            low_light_luma_thresh=settings.low_light_luma_thresh,
            enable_bounded_retry=settings.enable_bounded_retry,
            retry_controller=retry_controller,
            provisional_tracker=tracker,
            symmetric_secondary_selection=symmetric_secondary_selection,
        )

        # (tid, instab, is_new, is_reacquired, is_crossing)
        track_assignments: list[tuple[int | None, float | None, bool, bool, bool]]
        if tracker is not None:
            track_assignments = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(dets)]
        else:
            track_assignments = [(None, None, True, False, False) for _ in dets]

        gallery_ver = int(getattr(self.gallery_store, "version", 0))
        effective_cadence = max(1, int(live_embed_cadence)) if tracker is not None else 1

        faces: list[FaceResult] = []
        arcface_calls = 0
        t_emb0 = time.perf_counter()
        for det, (tid, instab, is_new, is_reacq, is_cross) in zip(dets, track_assignments):
            uncertain = bool(det.score < settings.uncertain_det_thresh)
            need_refresh = True
            refresh_reason = "every_frame"
            if tracker is not None and tid is not None and effective_cadence > 1:
                need_refresh, refresh_reason = tracker.should_refresh_embedding(
                    tid,
                    cadence=effective_cadence,
                    gallery_version=gallery_ver,
                    uncertain=uncertain,
                    is_new=is_new,
                    is_reacquired=is_reacq,
                    is_crossing=is_cross,
                )

            if not need_refresh and tracker is not None and tid is not None:
                cached = tracker.get_cached_identity(tid)
                if cached is not None:
                    outcome, label, person_id, match_score = cached
                    conf_count = tracker.get_fresh_confirmation_count(tid)
                    if outcome == OUTCOME_MATCH:
                        d_state = "match"
                    elif uncertain or conf_count <= 1:
                        d_state = "checking"
                    else:
                        d_state = "unknown"
                    faces.append(
                        FaceResult(
                            track_id=tid,
                            bbox=[float(v) for v in det.bbox],
                            landmarks=[[float(x), float(y)] for x, y in det.landmarks],
                            det_score=float(det.score),
                            outcome=outcome,
                            label=label,
                            person_id=person_id,
                            match_score=match_score,
                            uncertain=uncertain,
                            landmark_instability=instab,
                            embedding_fresh=False,
                            refresh_reason="cached",
                            display_state=d_state,
                        )
                    )
                    continue
                need_refresh = True
                refresh_reason = "cache_empty"

            # Fresh alignment from full-resolution source frame + ArcFace + FAISS
            crop, _ = align_face(bgr_image, det.landmarks, image_size=int(self.embedder.input_size[0]))
            with self._embed_lock:
                emb = self.embedder.embed(crop)
            arcface_calls += 1

            effective_match_thresh = settings.match_thresh
            if uncertain and settings.preset == PRESET_HIGH_SENSITIVITY:
                effective_match_thresh = max(settings.match_thresh, 0.55)

            match = self.gallery_store.query(emb, threshold=effective_match_thresh)
            if match.outcome == OUTCOME_MATCH:
                outcome = OUTCOME_MATCH
                label = match.label
                person_id = match.person_id
                match_score = match.score
            else:
                outcome = OUTCOME_UNKNOWN
                label = LABEL_UNKNOWN
                person_id = None
                match_score = match.score

            if tracker is not None and tid is not None:
                tracker.update_fresh_identity(
                    tid,
                    outcome=outcome,
                    label=label,
                    person_id=person_id,
                    match_score=match_score,
                    gallery_version=gallery_ver,
                )
                conf_count = tracker.get_fresh_confirmation_count(tid)
                if outcome == OUTCOME_MATCH:
                    d_state = "match"
                elif uncertain or conf_count <= 1:
                    d_state = "checking"
                else:
                    d_state = "unknown"
            else:
                if outcome == OUTCOME_MATCH:
                    d_state = "match"
                elif uncertain:
                    d_state = "checking"
                else:
                    d_state = "unknown"

            faces.append(
                FaceResult(
                    track_id=tid,
                    bbox=[float(v) for v in det.bbox],
                    landmarks=[[float(x), float(y)] for x, y in det.landmarks],
                    det_score=float(det.score),
                    outcome=outcome,
                    label=label,
                    person_id=person_id,
                    match_score=match_score,
                    uncertain=uncertain,
                    landmark_instability=instab,
                    embedding_fresh=True,
                    refresh_reason=refresh_reason,
                    display_state=d_state,
                )
            )
        embed_total_ms = (time.perf_counter() - t_emb0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return FrameAnalysis(
            faces=faces,
            backend_used=meta["actual_backend"],
            precision_used=meta["actual_precision"],
            fallback_active=bool(meta["fallback_active"]),
            fallback_reason=meta["fallback_reason"],
            detect_ms=det_ms,
            embed_total_ms=embed_total_ms,
            total_ms=total_ms,
            arcface_calls=arcface_calls,
            input_size=meta.get("input_size", DEFAULT_INPUT_SIZE),
            detector_model=str(meta.get("detector_model", MODEL_SCRFD_500M)),
            clahe_applied=bool(meta.get("clahe_applied", False)),
            retry_attempted=bool(meta.get("retry_attempted", False)),
            retry_helped=bool(meta.get("retry_helped", False)),
            retry_reason=meta.get("retry_reason"),
        )


def draw_frame_analysis(
    bgr_image: np.ndarray,
    analysis: FrameAnalysis,
    *,
    header_text: str | None = None,
    show_header: bool = True,
) -> np.ndarray:
    """Render clean tracking boxes, track IDs, confirmed names, Checking/Unknown states, and subtle landmarks."""
    out = bgr_image.copy()
    h, w = out.shape[:2]
    placed_pills: list[tuple[int, int, int, int]] = []
    # Sort left-to-right for deterministic multi-face rendering
    ordered_faces = sorted(analysis.faces, key=lambda f: float(f.bbox[0]))
    for face in ordered_faces:
        x1 = max(0, min(w - 1, int(round(face.bbox[0]))))
        y1 = max(0, min(h - 1, int(round(face.bbox[1]))))
        x2 = max(x1 + 1, min(w - 1, int(round(face.bbox[2]))))
        y2 = max(y1 + 1, min(h - 1, int(round(face.bbox[3]))))

        d_state = face.display_state
        if d_state == "match" or (face.outcome == OUTCOME_MATCH and not face.uncertain):
            accent = (129, 185, 16)  # Green #10B981
            text_color = (230, 237, 247)
            state_label = face.label
        elif d_state == "checking" or face.uncertain:
            accent = (11, 158, 245)  # Amber #F59E0B
            text_color = (11, 18, 32)
            state_label = "Checking"
        else:
            accent = (58, 138, 245)  # Warm amber-orange for Unknown (distinct from Checking & Match)
            text_color = (11, 18, 32)
            state_label = LABEL_UNKNOWN

        # Clean 2px tracking box with crisp corner accents
        cv2.rectangle(out, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
        clen = max(8, min(18, (x2 - x1) // 5, (y2 - y1) // 5))
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(out, (cx, cy), (cx + dx * clen, cy), accent, 3, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * clen), accent, 3, cv2.LINE_AA)

        for lx, ly in face.landmarks:
            cv2.circle(out, (int(round(lx)), int(round(ly))), 2, (230, 237, 247), -1, cv2.LINE_AA)

        parts = []
        if face.track_id is not None:
            parts.append(f"#{face.track_id}")
        parts.append(state_label)
        if d_state == "match" and face.match_score is not None:
            parts.append(f"{face.match_score:.2f}")
        caption = "  ".join(parts)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.54
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(caption, font, font_scale, thickness)
        pad_x, pad_y = 8, 5
        pill_w = tw + pad_x * 2
        pill_h = th + baseline + pad_y * 2
        px1 = max(0, min(w - pill_w, x1))
        py1 = y1 - pill_h - 4 if (y1 - pill_h - 4) >= 4 else min(h - pill_h - 2, y1 + 4)

        # Nudge vertically if overlapping an already-placed multi-face pill
        for ox1, oy1, ox2, oy2 in placed_pills:
            if px1 < ox2 and (px1 + pill_w) > ox1 and py1 < oy2 and (py1 + pill_h) > oy1:
                alt_y = oy1 - pill_h - 4
                py1 = alt_y if alt_y >= 4 else min(h - pill_h - 2, oy2 + 4)

        px2 = min(w - 1, px1 + pill_w)
        py2 = min(h - 1, py1 + pill_h)
        placed_pills.append((px1, py1, px2, py2))

        cv2.rectangle(out, (px1, py1), (px2, py2), accent, -1)
        cv2.putText(
            out,
            caption,
            (px1 + pad_x, py1 + pad_y + th),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    if show_header and header_text:
        banner = header_text
        if analysis.fallback_active:
            banner = f"CPU FALLBACK | {banner}"
        (bw, bh), base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(out, (10, 10), (min(w - 10, 10 + bw + 18), 10 + bh + base + 12), (21, 34, 56), -1)
        bcolor = (11, 158, 245) if analysis.fallback_active else (230, 237, 247)
        cv2.putText(out, banner, (19, 10 + bh + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bcolor, 1, cv2.LINE_AA)
    return out
