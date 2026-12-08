"""Unified multi-face recognition pipeline with CPU FP32 default, Mali Vulkan fallback, rectangular input, and live per-track ArcFace cadence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..align import align_face
from ..backends import NcnnVulkanBackend, OnnxCpuBackend, SCRFDBackend
from ..consistency import compute_box_iou
from ..decoder import Detection, decode_scrfd_outputs, nms_boxes
from ..embedder import FaceEmbedder, l2_normalize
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
        "description": "Calibrated ~20 FPS default (500M @ 0.45, gated low-light CLAHE, bounded 2.5G retry, occlusion track memory, staggered fair 8/s token-bucket budget with burst=2 and 1-embed/frame cap; foreground-first async R50 second opinion available opt-in).",
    },
    PRESET_HIGH_SENSITIVITY: {
        "detector_model": MODEL_SCRFD_500M,
        "det_conf_thresh": 0.28,
        "match_thresh": 0.52,
        "uncertain_det_thresh": 0.50,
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
        "r50_match_thresh": 0.45,
        "r50_min_unknown_obs": 3,
        "r50_min_mbf_score": 0.22,
        "r50_cooldown_s": 1.5,
        "r50_result_max_age_s": 1.2,
        "r50_foreground_first": True,
        "description": "Surfaces uncertain/distant/dim faces (>=0.28) with gated low-light CLAHE, fair 8/s live budget, and conservative match (>=0.52).",
    },
    PRESET_QUALITY: {
        "detector_model": MODEL_SCRFD_25G,
        "det_conf_thresh": 0.45,
        "match_thresh": 0.45,
        "uncertain_det_thresh": 0.50,
        "gated_low_light_clahe": True,
        "enable_bounded_retry": False,
        "enable_track_aware_retry": True,
        "enable_padded_crop_refinement": True,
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
        "r50_foreground_first": True,
        "description": "Higher-accuracy SCRFD 2.5G primary detector with padded 720p small-face refinement, occlusion track memory, fair 8/s live budget, and selective async R50 second opinion (~14 FPS).",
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
    enable_track_aware_retry: bool = False
    enable_padded_crop_refinement: bool = False
    enable_occlusion_track_memory: bool = True
    enable_staggered_refresh: bool = True
    live_max_embeds_per_frame: int = 1
    live_embed_budget_per_sec: float = 8.0
    live_embed_burst: int = 2
    enable_r50_second_opinion: bool = False
    r50_match_thresh: float = 0.42
    r50_min_unknown_obs: int = 3
    r50_min_mbf_score: float = 0.22
    r50_cooldown_s: float = 1.5
    r50_result_max_age_s: float = 1.2
    r50_foreground_first: bool = True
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
    embed_trigger_reason: str | None = None
    wait_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in self.landmarks],
            "det_score": round(float(self.det_score), 4),
            "outcome": self.outcome,
            "label": self.label,
            "person_id": self.person_id,
            "match_score": round(float(self.match_score), 4) if self.match_score is not None else None,
            "uncertain": self.uncertain,
            "landmark_instability": (
                round(float(self.landmark_instability), 6) if self.landmark_instability is not None else None
            ),
            "embedding_fresh": self.embedding_fresh,
            "refresh_reason": self.refresh_reason,
            "embed_trigger_reason": self.embed_trigger_reason,
            "wait_frames": self.wait_frames,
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
    crop_refinement_attempted: bool = False
    crop_refinement_helped: bool = False
    r50_submitted: int = 0
    r50_applied: int = 0
    r50_discarded: int = 0

    @property
    def has_faces(self) -> bool:
        return len(self.faces) > 0


@dataclass
class TrackTemporalState:
    track_id: int
    last_frame_idx: int
    last_bbox: np.ndarray
    last_landmarks: np.ndarray
    first_frame_idx: int = 0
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
    frames_waiting_for_embed: int = 0
    stagger_phase_applied: bool = False
    last_embed_frame_idx: int = -999999
    fresh_confirmation_count: int = 0
    # Conservative occlusion-robust track identity memory (wiped on crossing/reacquisition/gallery change)
    confirmed_person_id: int | None = None
    confirmed_label: str | None = None
    confirmed_score: float | None = None
    confirmed_gallery_version: int = -1
    reliable_match_streak: int = 0
    occlusion_hold_frames: int = 0
    last_step_iou: float = 1.0
    recent_embeddings: list[np.ndarray] = field(default_factory=list)
    # Selective async R50 second-opinion state (wiped and epoch-bumped on any invalidation)
    track_epoch: int = 0
    unknown_obs_count: int = 0
    max_mbf_unknown_score: float = 0.0
    best_unknown_crop: np.ndarray | None = None
    best_unknown_crop_q: float = -1.0
    best_unknown_crop_ts: float = 0.0
    r50_attempted_gallery_version: int = -1
    r50_just_applied: bool = False

    def invalidate_cache(self) -> None:
        self.cached_outcome = None
        self.cached_label = None
        self.cached_person_id = None
        self.cached_match_score = None
        self.cached_gallery_version = -1
        self.frames_since_embed = 0
        self.frames_waiting_for_embed = 0
        self.stagger_phase_applied = False
        self.confirmed_person_id = None
        self.confirmed_label = None
        self.confirmed_score = None
        self.confirmed_gallery_version = -1
        self.reliable_match_streak = 0
        self.occlusion_hold_frames = 0
        self.recent_embeddings.clear()
        self.track_epoch += 1
        self.unknown_obs_count = 0
        self.max_mbf_unknown_score = 0.0
        self.best_unknown_crop = None
        self.best_unknown_crop_q = -1.0
        self.best_unknown_crop_ts = 0.0
        self.r50_attempted_gallery_version = -1
        self.r50_just_applied = False


@dataclass(frozen=True)
class R50SecondOpinionJob:
    track_id: int
    track_epoch: int
    reset_epoch: int
    gallery_version: int
    crop_bgr: np.ndarray
    r50_match_thresh: float
    submitted_ts: float


@dataclass(frozen=True)
class R50SecondOpinionResult:
    track_id: int
    track_epoch: int
    reset_epoch: int
    gallery_version: int
    gallery_version_at_query: int
    submitted_ts: float
    completed_ts: float
    outcome: str
    label: str
    person_id: int | None
    score: float | None


class R50SecondOpinionWorker:
    """Single-worker non-blocking background executor for bounded selective R50 second opinions.

    Strictly limits concurrency to at most ONE in-flight job globally so slow R50 inference
    never blocks or starves the live 20 FPS SCRFD + MBF loop.
    """

    def __init__(self, secondary_embedder: FaceEmbedder, gallery_store: Any) -> None:
        self._embedder = secondary_embedder
        self._gallery_store = gallery_store
        self._queue: queue.Queue[R50SecondOpinionJob | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._inflight: int = 0
        self._completed: deque[R50SecondOpinionResult] = deque()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="r50-second-opinion", daemon=True)
        self._thread.start()

    def can_accept(self) -> bool:
        with self._lock:
            return (not self._closed) and self._inflight == 0 and self._queue.empty()

    def submit(self, job: R50SecondOpinionJob) -> bool:
        with self._lock:
            if self._closed or self._inflight > 0:
                return False
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                return False
            self._inflight = 1
            return True

    def drain_results(self) -> list[R50SecondOpinionResult]:
        with self._lock:
            if not self._completed:
                return []
            out = list(self._completed)
            self._completed.clear()
            return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            try:
                emb = self._embedder.embed(job.crop_bgr)
                ver_now = int(getattr(self._gallery_store, "version", 0))
                if ver_now == job.gallery_version and hasattr(self._gallery_store, "query_secondary"):
                    match = self._gallery_store.query_secondary(emb, threshold=job.r50_match_thresh)
                    res = R50SecondOpinionResult(
                        track_id=job.track_id,
                        track_epoch=job.track_epoch,
                        reset_epoch=job.reset_epoch,
                        gallery_version=job.gallery_version,
                        gallery_version_at_query=ver_now,
                        submitted_ts=job.submitted_ts,
                        completed_ts=time.monotonic(),
                        outcome=match.outcome,
                        label=match.label,
                        person_id=match.person_id,
                        score=match.score,
                    )
                else:
                    res = R50SecondOpinionResult(
                        track_id=job.track_id,
                        track_epoch=job.track_epoch,
                        reset_epoch=job.reset_epoch,
                        gallery_version=job.gallery_version,
                        gallery_version_at_query=ver_now,
                        submitted_ts=job.submitted_ts,
                        completed_ts=time.monotonic(),
                        outcome=OUTCOME_UNKNOWN,
                        label=LABEL_UNKNOWN,
                        person_id=None,
                        score=None,
                    )
                with self._lock:
                    self._completed.append(res)
            except Exception:
                pass
            finally:
                with self._lock:
                    self._inflight = 0


def _merge_detections_nms(
    primary: Sequence[Detection],
    extra: Sequence[Detection],
    nms_thresh: float = 0.40,
) -> list[Detection]:
    combined = list(primary) + list(extra)
    if len(combined) <= 1:
        return combined
    boxes = np.stack([d.bbox for d in combined], axis=0).astype(np.float32)
    scores = np.asarray([float(d.score) for d in combined], dtype=np.float32)
    keep = nms_boxes(boxes, scores, iou_threshold=nms_thresh)
    return [combined[i] for i in keep]


def _filter_track_continuity_dets(
    candidates: Sequence[Detection],
    active_track_boxes: Sequence[np.ndarray],
    *,
    base_conf: float,
    continuity_conf: float = 0.28,
    min_iou: float = 0.30,
) -> list[Detection]:
    """Accept global detections >= base_conf, plus [continuity_conf, base_conf) ONLY on active tracks."""
    kept: list[Detection] = []
    for d in candidates:
        sc = float(d.score)
        if sc >= base_conf:
            kept.append(d)
        elif sc >= continuity_conf and active_track_boxes:
            if any(compute_box_iou(d.bbox, tb) >= min_iou for tb in active_track_boxes):
                kept.append(d)
    return kept


def assess_embedding_quality(
    det: Detection,
    aligned_bgr: np.ndarray,
    instab: float | None,
) -> tuple[bool, str]:
    """Classify whether a face detection + aligned crop is reliable for confirming/updating identity."""
    if float(det.score) < 0.58:
        return False, "low_det_score"
    if instab is not None and float(instab) > 0.08:
        return False, "high_landmark_instability"
    kps = np.asarray(det.landmarks, dtype=np.float32)
    if kps.shape != (5, 2):
        return False, "invalid_landmarks"
    # Geometric sanity: left_eye left of right_eye, eyes above nose above mouth
    iod = float(np.linalg.norm(kps[1] - kps[0]))
    if iod < 8.0 or kps[0, 0] >= kps[1, 0]:
        return False, "degenerate_eyes"
    eye_y = 0.5 * float(kps[0, 1] + kps[1, 1])
    mouth_y = 0.5 * float(kps[3, 1] + kps[4, 1])
    nose_y = float(kps[2, 1])
    if not (eye_y < nose_y < mouth_y):
        return False, "inverted_vertical_landmarks"
    eye_to_mouth = mouth_y - eye_y
    if not (0.45 * iod <= eye_to_mouth <= 2.2 * iod):
        return False, "distorted_aspect"
    # Aligned crop sharpness sanity
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharp < 12.0:
        return False, "blurry_crop"
    return True, "reliable"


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
        self._stagger_cursor = 0
        self._bucket_tokens: float = 0.0
        self._bucket_last_ts: float | None = None
        self._reset_epoch: int = 0
        self._r50_last_submit_ts: float = -1e9

    def reset(self) -> None:
        self._tracker = CausalFaceTracker(iou_threshold=self.iou_threshold, max_missed_frames=self.max_missed_frames)
        self._tracks.clear()
        self._frame_idx = 0
        self._stagger_cursor = 0
        self._bucket_tokens = 0.0
        self._bucket_last_ts = None
        self._reset_epoch += 1
        self._r50_last_submit_ts = -1e9

    def get_recent_track_boxes(self, max_age: int = 3) -> list[np.ndarray]:
        """Return boxes of active tracks seen within the last max_age frames (runtime-only)."""
        fidx = self._frame_idx
        return [
            st.last_bbox.copy()
            for st in self._tracks.values()
            if 0 < (fidx - st.last_frame_idx) <= max_age
        ]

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

        # Detect multi-track assignment ambiguity BEFORE tracker update.
        # Only count competing tracks if at least two of them actually co-existed on the
        # same frame (overlapping lifespans) so a single person's prior broken track fragment
        # cannot falsely trigger a crossing with itself.
        ambiguous_prev_tracks: set[int] = set()
        det_has_ambiguous_match: list[bool] = []
        for det in detections:
            competing = [
                tid
                for tid, st in self._tracks.items()
                if compute_box_iou(det.bbox, st.last_bbox) >= 0.10
                or _boxes_crossing_or_close(det.bbox, st.last_bbox, iou_thresh=0.10, dist_ratio=0.95)
            ]
            has_coexisting_pair = False
            if len(competing) >= 2:
                for ci in range(len(competing)):
                    sa = self._tracks[competing[ci]]
                    for cj in range(ci + 1, len(competing)):
                        sb = self._tracks[competing[cj]]
                        if max(sa.first_frame_idx, sb.first_frame_idx) <= min(sa.last_frame_idx, sb.last_frame_idx):
                            has_coexisting_pair = True
                            break
                    if has_coexisting_pair:
                        break
            if has_coexisting_pair:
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
                    first_frame_idx=fidx,
                )
                self._tracks[tid] = st
            else:
                if (fidx - st.last_frame_idx) > 1:
                    is_reacquired = True
                st.last_step_iou = float(compute_box_iou(det.bbox, st.last_bbox))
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

    def plan_frame_refreshes(
        self,
        dets: Sequence[Detection],
        track_assignments: Sequence[tuple[int | None, float | None, bool, bool, bool]],
        *,
        cadence: int,
        gallery_version: int,
        uncertain_thresh: float,
        staggered: bool = False,
        max_embeds_per_frame: int = 0,
        budget_per_sec: float = 0.0,
        burst_capacity: int = 2,
        now_ts: float | None = None,
    ) -> list[tuple[bool, str, bool]]:
        """Decide per-face (run_embed, refresh_reason, allow_cache) with fair scheduling and optional time/frame budgets.

        Safety invariants:
        - Live cadence == 1 still obeys active per-frame or time-based budgets (never bypasses the cap).
        - Crossing, reacquisition, lost-track, and gallery-change ALWAYS invalidate cached & confirmed state.
        - Tier 0 (new/reacquired/crossing/gallery_changed/cache_empty/cache_expired) NEVER reuses a stale identity;
          if deferred by budget, it outputs Unknown and is prioritized on the very next frame.
        - Time-based budget (budget_per_sec > 0) uses a shared token bucket with a short burst reserve for Tier 0
          (new/reacquired/crossing/gallery_changed) while keeping steady-state rate bounded and leaving SCRFD-only frames.
        - Chronically uncertain detections only preempt stable tracks if frames_since_embed >= 2 so they cannot starve peers.
        """
        budget_active = bool(staggered or max_embeds_per_frame > 0 or budget_per_sec > 0.0)
        if cadence <= 1 and not budget_active:
            return [(True, "every_frame", False) for _ in dets]

        # Scale anti-staleness expiry safely when a time-based budget paces multi-face scenes
        if budget_per_sec > 0.0:
            cycle_frames = int(math.ceil(2.5 * max(1, len(dets)) * (20.0 / max(1.0, float(budget_per_sec)))))
            max_defer_age = min(30, max(cadence * 4, cycle_frames, 15))
        else:
            max_defer_age = max(cadence * 3, 9)

        # Classify every detection without mutating frames_since_embed yet
        entries: list[tuple[int, bool, str, int]] = []  # (idx, need_refresh, reason, tier)
        for idx, (det, (tid, _instab, is_new, is_reacq, is_cross)) in enumerate(zip(dets, track_assignments)):
            uncertain = bool(det.score < uncertain_thresh)
            if tid is None:
                entries.append((idx, True, "every_frame", 0))
                continue
            st = self._tracks.get(tid)
            if st is None or is_new:
                entries.append((idx, True, "new_track", 0))
                continue
            if is_reacq:
                st.invalidate_cache()
                entries.append((idx, True, "reacquired_track", 0))
                continue
            if is_cross:
                st.invalidate_cache()
                entries.append((idx, True, "ambiguous_crossing", 0))
                continue
            if st.cached_gallery_version != -1 and st.cached_gallery_version != gallery_version:
                st.invalidate_cache()
                entries.append((idx, True, "gallery_changed", 0))
                continue
            if st.cached_label is None or st.cached_outcome is None:
                entries.append((idx, True, "cache_empty", 0))
                continue
            if budget_active and st.frames_since_embed >= max_defer_age:
                st.invalidate_cache()
                entries.append((idx, True, "cache_expired", 0))
                continue
            if uncertain:
                entries.append((idx, True, "uncertain_detection", 1))
                continue
            if cadence <= 1:
                entries.append((idx, True, "every_frame", 2))
                continue
            if st.frames_since_embed >= cadence:
                entries.append((idx, True, "cadence_refresh", 2))
                continue
            entries.append((idx, False, "cached", 99))

        # Fast legacy path when staggering, per-frame cap, and time-based budget are all disabled
        if not budget_active:
            plan: list[tuple[bool, str, bool]] = []
            for idx, need, reason, _tier in entries:
                tid = track_assignments[idx][0]
                if not need and tid is not None:
                    st = self._tracks.get(tid)
                    if st is not None:
                        st.frames_since_embed += 1
                    plan.append((False, "cached", True))
                else:
                    plan.append((True, reason, False))
            return plan

        # Refill shared time-based token bucket once per frame if enabled
        burst_cap = max(1, int(burst_capacity))
        if budget_per_sec > 0.0:
            now = time.monotonic() if now_ts is None else float(now_ts)
            if self._bucket_last_ts is None:
                self._bucket_tokens = float(burst_cap)
                self._bucket_last_ts = now
            else:
                dt = max(0.0, min(1.0, now - self._bucket_last_ts))
                self._bucket_tokens = min(float(burst_cap), self._bucket_tokens + dt * float(budget_per_sec))
                self._bucket_last_ts = now

        cap = int(max_embeds_per_frame) if max_embeds_per_frame > 0 else len(dets)
        stable_cap = 1 if staggered else cap

        refresh_candidates: list[tuple[int, int, int, float, int, str]] = []
        uncertain_age_bonus = max(cadence + 2, 5)
        for idx, need, reason, tier in entries:
            if not need:
                continue
            tid = track_assignments[idx][0]
            st = self._tracks.get(tid) if tid is not None else None
            wait_age = int(st.frames_waiting_for_embed) if st is not None else 0
            stale_age = int(st.frames_since_embed) if st is not None else 0
            # Tier 0 (uncached/new/crossing/reacquired/gallery_changed) ALWAYS preempts cached tracks.
            # Among cached tracks (Tier 1 uncertain + Tier 2 stable), use fair priority aging:
            # uncertain tracks get an age bonus (+cadence+2) so they refresh sooner without starving peers.
            if tier == 0:
                sched_group = 0
                priority_score = -(wait_age * 10 + stale_age)
            else:
                sched_group = 1
                bonus = uncertain_age_bonus if tier == 1 else 0
                priority_score = -(stale_age + bonus)
            refresh_candidates.append((sched_group, priority_score, -wait_age, -float(dets[idx].score), idx, reason))
        refresh_candidates.sort()

        selected: set[int] = set()
        stable_selected = 0
        # Tier 0 (new/reacquired/crossing/gallery_changed) gets short burst headroom down to -(burst_cap - 1)
        urgent_floor = 1.0 - float(burst_cap)
        for sched_group, _p, _w, _sc, idx, reason in refresh_candidates:
            if len(selected) >= cap:
                break
            is_stable = reason in ("cadence_refresh", "every_frame")
            if is_stable and stable_selected >= stable_cap:
                continue
            if budget_per_sec > 0.0:
                min_tokens = urgent_floor if sched_group == 0 else 1.0
                if self._bucket_tokens < min_tokens:
                    continue
                self._bucket_tokens -= 1.0
            selected.add(idx)
            if is_stable:
                stable_selected += 1

        plan = []
        for idx, need, reason, tier in entries:
            tid = track_assignments[idx][0]
            st = self._tracks.get(tid) if tid is not None else None
            if not need:
                if st is not None:
                    st.frames_since_embed += 1
                plan.append((False, "cached", True))
            elif idx in selected:
                plan.append((True, reason, False))
            else:
                # Deferred by per-frame cap, time-based budget, or stable-refresh staggering
                if st is not None:
                    st.frames_waiting_for_embed += 1
                    st.frames_since_embed += 1
                if tier == 0:
                    # NEVER serve stale identity for uncached/crossing/reacquired/gallery-changed tracks!
                    plan.append((False, "budget_deferred_uncached", False))
                else:
                    plan.append((False, "budget_deferred_cached", True))
        return plan

    def update_fresh_identity(
        self,
        track_id: int,
        *,
        outcome: str,
        label: str,
        person_id: int | None,
        match_score: float | None,
        gallery_version: int,
        count_as_fresh: bool = True,
        stagger_cadence: int = 0,
    ) -> None:
        st = self._tracks.get(track_id)
        if st is None:
            return
        st.cached_outcome = outcome
        st.cached_label = label
        st.cached_person_id = person_id
        st.cached_match_score = match_score
        st.cached_gallery_version = int(gallery_version)
        st.frames_waiting_for_embed = 0
        if stagger_cadence > 1 and not st.stagger_phase_applied:
            # Spread initial cadence phase across [0, 1, ..., cadence-1] so co-entering tracks
            # never refresh on the same frame once stable.
            slot = self._stagger_cursor % int(stagger_cadence)
            self._stagger_cursor += 1
            # slot=0 -> frames_since_embed=1 (refresh in cadence frames)
            # slot=1 -> frames_since_embed=0 (refresh in cadence+1 frames)
            # slot=2 -> frames_since_embed=2 (refresh in cadence-1 frames, >=2)
            if slot == 0:
                st.frames_since_embed = 1
            elif slot == 1:
                st.frames_since_embed = 0
            else:
                st.frames_since_embed = min(int(stagger_cadence) - 1, 2)
            st.stagger_phase_applied = True
        else:
            st.frames_since_embed = 1
        st.last_embed_frame_idx = self._frame_idx - 1
        if count_as_fresh:
            st.fresh_confirmation_count += 1
        st.recent_labels.append(label)
        if len(st.recent_labels) > 10:
            st.recent_labels.pop(0)
        if match_score is not None:
            st.recent_match_scores.append(float(match_score))
            if len(st.recent_match_scores) > 10:
                st.recent_match_scores.pop(0)
        if outcome == OUTCOME_MATCH:
            st.unknown_obs_count = 0
            st.max_mbf_unknown_score = 0.0
            st.best_unknown_crop = None
            st.best_unknown_crop_q = -1.0
            st.best_unknown_crop_ts = 0.0

    def record_unknown_observation(
        self,
        track_id: int,
        *,
        det: Detection,
        aligned_bgr: np.ndarray,
        mbf_score: float | None,
        now_ts: float | None = None,
        max_crop_age_s: float = 1.2,
    ) -> None:
        """Record a fresh MBF Unknown observation and retain the sharpest recent aligned crop."""
        st = self._tracks.get(track_id)
        if st is None:
            return
        now = time.monotonic() if now_ts is None else float(now_ts)
        st.unknown_obs_count += 1
        if mbf_score is not None:
            st.max_mbf_unknown_score = max(st.max_mbf_unknown_score, float(mbf_score))
        # Expire any stale crop older than max_crop_age_s so R50 never evaluates an ancient frame
        if st.best_unknown_crop is not None and (now - st.best_unknown_crop_ts) > max(0.1, float(max_crop_age_s)):
            st.best_unknown_crop = None
            st.best_unknown_crop_q = -1.0
            st.best_unknown_crop_ts = 0.0
        kps = np.asarray(det.landmarks, dtype=np.float32)
        geom_ok = False
        if kps.shape == (5, 2):
            iod = float(np.linalg.norm(kps[1] - kps[0]))
            eye_y = 0.5 * float(kps[0, 1] + kps[1, 1])
            mouth_y = 0.5 * float(kps[3, 1] + kps[4, 1])
            nose_y = float(kps[2, 1])
            geom_ok = (
                iod >= 8.0
                and kps[0, 0] < kps[1, 0]
                and (eye_y < nose_y < mouth_y)
                and (0.45 * iod <= (mouth_y - eye_y) <= 2.2 * iod)
            )
        gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if geom_ok and sharp >= 12.0:
            qscore = float(det.score) + min(sharp, 200.0) / 1000.0
            if st.best_unknown_crop is None or qscore > st.best_unknown_crop_q:
                st.best_unknown_crop = aligned_bgr.copy()
                st.best_unknown_crop_q = qscore
                st.best_unknown_crop_ts = now

    def build_r50_job_candidate(
        self,
        track_id: int,
        *,
        gallery_version: int,
        min_obs: int,
        min_mbf_score: float,
        r50_match_thresh: float,
        cooldown_s: float,
        budget_per_sec: float,
        foreground_first: bool = True,
        urgent_mbf_waiting: bool = False,
        max_crop_age_s: float = 1.2,
        now_ts: float | None = None,
    ) -> R50SecondOpinionJob | None:
        """Pure admission check + job construction; mutates ZERO token/attempt state until commit_r50_submission()."""
        st = self._tracks.get(track_id)
        if st is None:
            return None
        if st.cached_outcome == OUTCOME_MATCH:
            return None
        if st.r50_attempted_gallery_version == int(gallery_version):
            return None
        if st.unknown_obs_count < max(1, int(min_obs)):
            return None
        if st.max_mbf_unknown_score < float(min_mbf_score):
            return None
        if st.best_unknown_crop is None:
            return None
        now = time.monotonic() if now_ts is None else float(now_ts)
        if foreground_first and (now - st.best_unknown_crop_ts) > max(0.1, float(max_crop_age_s)):
            return None
        if (now - self._r50_last_submit_ts) < max(0.0, float(cooldown_s)):
            return None
        if foreground_first and urgent_mbf_waiting:
            return None
        if float(budget_per_sec) > 0.0 and self._bucket_last_ts is not None:
            # Foreground-first requires a FULL shared token (>= 1.0) so R50 NEVER creates token debt
            min_required = 1.0 if foreground_first else 0.0
            if self._bucket_tokens < min_required:
                return None
        return R50SecondOpinionJob(
            track_id=track_id,
            track_epoch=st.track_epoch,
            reset_epoch=self._reset_epoch,
            gallery_version=int(gallery_version),
            crop_bgr=st.best_unknown_crop.copy(),
            r50_match_thresh=float(r50_match_thresh),
            submitted_ts=now,
        )

    def commit_r50_submission(
        self,
        track_id: int,
        *,
        gallery_version: int,
        budget_per_sec: float,
        now_ts: float,
    ) -> None:
        """Charge the shared token and mark the 1-attempt cap ONLY AFTER worker.submit() succeeds."""
        st = self._tracks.get(track_id)
        if st is not None:
            st.r50_attempted_gallery_version = int(gallery_version)
        self._r50_last_submit_ts = float(now_ts)
        if float(budget_per_sec) > 0.0 and self._bucket_last_ts is not None:
            self._bucket_tokens -= 1.0

    def try_build_r50_job(
        self,
        track_id: int,
        *,
        gallery_version: int,
        min_obs: int,
        min_mbf_score: float,
        r50_match_thresh: float,
        cooldown_s: float,
        budget_per_sec: float,
        foreground_first: bool = True,
        urgent_mbf_waiting: bool = False,
        max_crop_age_s: float = 1.2,
        now_ts: float | None = None,
    ) -> R50SecondOpinionJob | None:
        """Legacy helper: builds and commits immediately (prefer build_r50_job_candidate + commit_r50_submission)."""
        job = self.build_r50_job_candidate(
            track_id,
            gallery_version=gallery_version,
            min_obs=min_obs,
            min_mbf_score=min_mbf_score,
            r50_match_thresh=r50_match_thresh,
            cooldown_s=cooldown_s,
            budget_per_sec=budget_per_sec,
            foreground_first=foreground_first,
            urgent_mbf_waiting=urgent_mbf_waiting,
            max_crop_age_s=max_crop_age_s,
            now_ts=now_ts,
        )
        if job is not None:
            self.commit_r50_submission(
                track_id,
                gallery_version=gallery_version,
                budget_per_sec=budget_per_sec,
                now_ts=job.submitted_ts,
            )
        return job

    def apply_r50_result(
        self,
        res: R50SecondOpinionResult,
        *,
        active_crossings: set[int],
        active_reacquisitions: set[int],
        current_gallery_version: int,
        max_age_s: float,
        now_ts: float | None = None,
    ) -> str:
        """Validate all safety invariants on a delayed R50 result; apply or discard cleanly.

        Returns one of: 'applied', 'r50_unknown', 'already_matched',
        'discard:tracker_reset', 'discard:gallery_changed', 'discard:expired',
        'discard:track_lost', 'discard:track_invalidated'.
        """
        if res.reset_epoch != self._reset_epoch:
            return "discard:tracker_reset"
        if res.gallery_version != int(current_gallery_version) or res.gallery_version_at_query != res.gallery_version:
            return "discard:gallery_changed"
        now = time.monotonic() if now_ts is None else float(now_ts)
        if (now - res.submitted_ts) > max(0.0, float(max_age_s)):
            return "discard:expired"
        st = self._tracks.get(res.track_id)
        if st is None:
            return "discard:track_lost"
        if (
            st.track_epoch != res.track_epoch
            or res.track_id in active_crossings
            or res.track_id in active_reacquisitions
        ):
            return "discard:track_invalidated"
        if res.outcome != OUTCOME_MATCH or res.person_id is None:
            return "r50_unknown"
        if st.cached_outcome == OUTCOME_MATCH:
            return "already_matched"
        st.cached_outcome = OUTCOME_MATCH
        st.cached_label = res.label
        st.cached_person_id = res.person_id
        st.cached_match_score = res.score
        st.cached_gallery_version = int(current_gallery_version)
        st.confirmed_person_id = res.person_id
        st.confirmed_label = res.label
        st.confirmed_score = res.score
        st.confirmed_gallery_version = int(current_gallery_version)
        st.reliable_match_streak = max(st.reliable_match_streak, 2)
        st.occlusion_hold_frames = 0
        st.frames_since_embed = 1
        st.frames_waiting_for_embed = 0
        st.unknown_obs_count = 0
        st.max_mbf_unknown_score = 0.0
        st.best_unknown_crop = None
        st.best_unknown_crop_q = -1.0
        st.best_unknown_crop_ts = 0.0
        st.r50_just_applied = True
        st.recent_labels.append(res.label)
        if len(st.recent_labels) > 10:
            st.recent_labels.pop(0)
        if res.score is not None:
            st.recent_match_scores.append(float(res.score))
            if len(st.recent_match_scores) > 10:
                st.recent_match_scores.pop(0)
        return "applied"

    def resolve_occlusion_aware_identity(
        self,
        track_id: int,
        *,
        fresh_embedding: np.ndarray,
        fresh_outcome: str,
        fresh_label: str,
        fresh_person_id: int | None,
        fresh_score: float | None,
        is_reliable: bool,
        is_crossing: bool,
        is_reacquired: bool,
        gallery_version: int,
        gallery_store: Any,
        match_thresh: float,
        max_hold_frames: int = 60,
    ) -> tuple[str, str, int | None, float | None, bool, str | None]:
        """Conservative track-level identity resolution around occlusion.

        Safety invariants:
        - Crossing, reacquisition, lost track, or gallery change wipes all history first.
        - Never lowers match_thresh to confirm a new identity (zero false-ID relaxation).
        - Withholds degraded embeddings from overwriting a reliably confirmed unbroken track
          unless the fresh embedding matches a DIFFERENT person above match_thresh.
        - On unbroken tracks without a single-frame match, tries L2-normalized rolling mean
          of recent fresh embeddings from the same track at the exact same match_thresh.
        Returns: (outcome, label, person_id, match_score, counts_as_fresh, note).
        """
        st = self._tracks.get(track_id)
        if st is None or is_crossing or is_reacquired:
            return fresh_outcome, fresh_label, fresh_person_id, fresh_score, True, None

        if st.confirmed_gallery_version != -1 and st.confirmed_gallery_version != gallery_version:
            st.invalidate_cache()

        # Maintain rolling buffer of recent fresh embeddings on this unbroken track.
        # On an already-confirmed track, avoid polluting the buffer with degraded embeddings.
        if st.confirmed_person_id is None or is_reliable or fresh_outcome == OUTCOME_MATCH:
            st.recent_embeddings.append(l2_normalize(fresh_embedding))
            if len(st.recent_embeddings) > 5:
                st.recent_embeddings.pop(0)

        # Case 1: Fresh single-frame match above conservative match_thresh
        if fresh_outcome == OUTCOME_MATCH and fresh_person_id is not None:
            st.occlusion_hold_frames = 0
            if is_reliable and fresh_score is not None and float(fresh_score) >= max(match_thresh, 0.48):
                if st.confirmed_person_id == fresh_person_id:
                    st.reliable_match_streak += 1
                    st.confirmed_score = max(float(st.confirmed_score or 0.0), float(fresh_score))
                else:
                    st.reliable_match_streak = 1
                    st.confirmed_person_id = fresh_person_id
                    st.confirmed_label = fresh_label
                    st.confirmed_score = float(fresh_score)
                    st.confirmed_gallery_version = int(gallery_version)
            return fresh_outcome, fresh_label, fresh_person_id, fresh_score, True, None

        # Case 2: Single frame fell below match_thresh -> try unbroken-track multi-frame mean at SAME threshold
        if len(st.recent_embeddings) >= 2:
            mean_vec = l2_normalize(np.mean(np.stack(st.recent_embeddings, axis=0), axis=0))
            fused_match = gallery_store.query(mean_vec, threshold=match_thresh)
            if fused_match.outcome == OUTCOME_MATCH and fused_match.person_id is not None:
                st.occlusion_hold_frames = 0
                return (
                    OUTCOME_MATCH,
                    fused_match.label,
                    fused_match.person_id,
                    fused_match.score,
                    True,
                    "track_emb_fusion",
                )

        # Case 3: Reliably confirmed unbroken track hit by occlusion/degradation -> withhold overwrite conservatively
        if (
            st.confirmed_person_id is not None
            and st.confirmed_label is not None
            and st.reliable_match_streak >= 2
            and st.confirmed_gallery_version == gallery_version
            and st.last_step_iou >= 0.40
            and st.occlusion_hold_frames < max_hold_frames
            and (not is_reliable or (fresh_score is not None and float(fresh_score) >= 0.15))
        ):
            st.occlusion_hold_frames += 1
            return (
                OUTCOME_MATCH,
                st.confirmed_label,
                st.confirmed_person_id,
                st.confirmed_score,
                False,
                "occlusion_hold",
            )

        return fresh_outcome, fresh_label, fresh_person_id, fresh_score, True, None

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

    Signals (evaluated only when the primary detector missed or returned uncertain faces):
    - track_lost: a face was detected 1-2 frames ago and primary just returned 0 detections
    - subthresh_candidate: primary raw score map contains a near-threshold candidate in [0.22, conf_thresh)
    - uncertain_box: primary returned only uncertain detections (< uncertain_thresh)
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
    ) -> None:
        self.window_frames = max(1, int(window_frames))
        self.max_retries_per_window = max(1, int(max_retries_per_window))
        self.min_gap_frames = max(1, int(min_gap_frames))
        self.probe_gap_frames = max(1, int(probe_gap_frames))
        self.subthresh_floor = float(subthresh_floor)
        self.motion_mad_thresh = float(motion_mad_thresh)
        self.reset()

    def reset(self) -> None:
        self._frame_idx = 0
        self._frames_since_face = 0
        self._prev_thumb: np.ndarray | None = None
        self._last_retry_fidx = -999999
        self._last_probe_fidx = -999999
        self._recent_retries: deque[int] = deque()
        self._last_crop_fidx = -999999
        self._recent_crops: deque[int] = deque()

    def allow_padded_crop(self, max_per_window: int = 2, min_gap: int = 2) -> bool:
        fidx = self._frame_idx
        while self._recent_crops and (fidx - self._recent_crops[0]) >= self.window_frames:
            self._recent_crops.popleft()
        if len(self._recent_crops) < max_per_window and (fidx - self._last_crop_fidx) >= min_gap:
            self._last_crop_fidx = fidx
            self._recent_crops.append(fidx)
            return True
        return False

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
        active_track_boxes: Sequence[np.ndarray] = (),
        track_aware: bool = False,
    ) -> str | None:
        fidx = self._frame_idx
        self._frame_idx += 1

        motion_mad = 0.0
        if self._prev_thumb is not None and self._prev_thumb.shape == thumb.shape:
            motion_mad = float(np.mean(np.abs(thumb.astype(np.int16) - self._prev_thumb.astype(np.int16))))
        self._prev_thumb = thumb

        while self._recent_retries and (fidx - self._recent_retries[0]) >= self.window_frames:
            self._recent_retries.popleft()

        eff_max = max(self.max_retries_per_window, 3) if track_aware else self.max_retries_per_window
        budget_ok = (
            len(self._recent_retries) < eff_max
            and (fidx - self._last_retry_fidx) >= self.min_gap_frames
        )

        # Track-aware missing-track check works even when OTHER faces in the frame were detected!
        has_missing_track = False
        if track_aware and active_track_boxes:
            for tb in active_track_boxes:
                if not any(compute_box_iou(d.bbox, tb) >= 0.25 for d in primary_dets):
                    has_missing_track = True
                    break

        reason: str | None = None
        if budget_ok:
            if len(primary_dets) == 0:
                if 0 < self._frames_since_face <= (3 if track_aware else 2) or has_missing_track:
                    reason = "track_lost"
                elif (0.16 if track_aware else self.subthresh_floor) <= raw_max_score < conf_thresh:
                    reason = "subthresh_candidate"
                elif (mean_luma < luma_thresh or motion_mad > self.motion_mad_thresh) and (
                    fidx - self._last_probe_fidx
                ) >= self.probe_gap_frames:
                    reason = "dim_or_motion_probe"
            elif has_missing_track:
                reason = "missing_active_track"
            else:
                if track_aware:
                    if min(float(d.score) for d in primary_dets) < uncertain_thresh:
                        reason = "weak_box"
                else:
                    if max(float(d.score) for d in primary_dets) < uncertain_thresh:
                        reason = "uncertain_box"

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
        secondary_embedder: FaceEmbedder | None = None,
    ) -> None:
        self.detector_manager = detector_manager
        self.embedder = embedder
        self.gallery_store = gallery_store
        self.secondary_embedder = secondary_embedder
        self._embed_lock = threading.Lock()
        self._secondary_embed_lock = threading.Lock()
        self._r50_worker: R50SecondOpinionWorker | None = (
            R50SecondOpinionWorker(secondary_embedder, gallery_store)
            if secondary_embedder is not None
            else None
        )

    def close(self) -> None:
        if self._r50_worker is not None:
            self._r50_worker.close()

    def compute_secondary_embedding(self, aligned_bgr: np.ndarray) -> np.ndarray | None:
        """Compute an embedding in the optional secondary model space (e.g. w600k_r50) for enrollment."""
        if self.secondary_embedder is None:
            return None
        with self._secondary_embed_lock:
            return self.secondary_embedder.embed(aligned_bgr)

    def _run_padded_crop_refinement(
        self,
        bgr_image: np.ndarray,
        dets: list[Detection],
        active_track_boxes: Sequence[np.ndarray],
        *,
        in_size: tuple[int, int],
        conf_thresh: float,
        nms_thresh: float,
        apply_clahe: bool,
        retry_controller: BoundedRetryController | None,
    ) -> tuple[list[Detection], bool, bool]:
        """Run a bounded padded full-res crop pass for ONE small/medium weak or missing track."""
        if not active_track_boxes:
            return dets, False, False

        # Pick highest-priority small/medium (<96px min side) missing or weak (<0.62) active track
        target_box: np.ndarray | None = None
        for tb in active_track_boxes:
            bw = float(tb[2] - tb[0])
            bh = float(tb[3] - tb[1])
            if min(bw, bh) >= 96.0 or min(bw, bh) < 12.0:
                continue
            matched = [d for d in dets if compute_box_iou(d.bbox, tb) >= 0.25]
            if not matched:
                target_box = tb
                break
            if max(float(d.score) for d in matched) < 0.62 and target_box is None:
                target_box = tb

        if target_box is None:
            return dets, False, False
        if retry_controller is not None and not retry_controller.allow_padded_crop(max_per_window=2, min_gap=2):
            return dets, False, False

        h_img, w_img = bgr_image.shape[:2]
        bw = float(target_box[2] - target_box[0])
        bh = float(target_box[3] - target_box[1])
        cx = 0.5 * float(target_box[0] + target_box[2])
        cy = 0.5 * float(target_box[1] + target_box[3])
        crop_w = max(280.0, bw * 3.2)
        crop_h = max(168.0, bh * 2.8)
        x1 = max(0, int(round(cx - 0.5 * crop_w)))
        y1 = max(0, int(round(cy - 0.5 * crop_h)))
        x2 = min(w_img, int(round(cx + 0.5 * crop_w)))
        y2 = min(h_img, int(round(cy + 0.5 * crop_h)))
        if (x2 - x1) < 32 or (y2 - y1) < 32:
            return dets, False, False

        crop_bgr = bgr_image[y1:y2, x1:x2]
        if self.detector_manager.needs_rgb_uint8:
            rgb_c, nchw_c, lb_c = preprocess_image(crop_bgr, in_size, apply_clahe=apply_clahe)
        else:
            nchw_c, lb_c = preprocess_image_nchw(crop_bgr, in_size, apply_clahe=apply_clahe)
            rgb_c = np.empty((0, 0, 3), dtype=np.uint8)
        raw_c, meta_c = self.detector_manager.infer_raw(rgb_c, nchw_c)
        actual_size_c = meta_c.get("input_size", in_size)
        crop_dets_local = remap_detections(
            decode_scrfd_outputs(raw_c, actual_size_c, conf_threshold=min(conf_thresh, 0.30), nms_threshold=nms_thresh),
            lb_c,
        )
        offset_box = np.asarray([x1, y1, x1, y1], dtype=np.float32)
        offset_kps = np.asarray([x1, y1], dtype=np.float32)
        crop_dets_full = [
            Detection(
                bbox=(d.bbox + offset_box).astype(np.float32),
                score=float(d.score),
                landmarks=(d.landmarks + offset_kps).astype(np.float32),
            )
            for d in crop_dets_local
        ]
        # Accept detections overlapping the targeted track (>=0.32), or high-conf (>=max(conf_thresh, 0.50))
        filtered_crop = _filter_track_continuity_dets(
            crop_dets_full,
            [target_box],
            base_conf=max(conf_thresh, 0.50),
            continuity_conf=0.32,
            min_iou=0.25,
        )
        if not filtered_crop:
            return dets, True, False

        prev_scores_on_target = [float(d.score) for d in dets if compute_box_iou(d.bbox, target_box) >= 0.25]
        prev_best = max(prev_scores_on_target, default=0.0)
        new_best = max((float(d.score) for d in filtered_crop if compute_box_iou(d.bbox, target_box) >= 0.25), default=0.0)
        merged = _merge_detections_nms(dets, filtered_crop, nms_thresh=nms_thresh)
        helped = (len(merged) > len(dets)) or (new_best > prev_best + 0.05)
        if helped:
            return merged, True, True
        return dets, True, False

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
        enable_track_aware_retry: bool = False,
        enable_padded_crop_refinement: bool = False,
        active_track_boxes: Sequence[np.ndarray] = (),
        retry_controller: BoundedRetryController | None = None,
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
        if enable_track_aware_retry and active_track_boxes:
            raw_dets = remap_detections(
                decode_scrfd_outputs(raw, actual_size, conf_threshold=min(conf_thresh, 0.28), nms_threshold=nms_thresh),
                lb,
            )
            dets = _filter_track_continuity_dets(
                raw_dets,
                active_track_boxes,
                base_conf=conf_thresh,
                continuity_conf=0.28,
                min_iou=0.30,
            )
        else:
            dets = remap_detections(
                decode_scrfd_outputs(raw, actual_size, conf_threshold=conf_thresh, nms_threshold=nms_thresh),
                lb,
            )

        retry_attempted = False
        retry_helped = False
        retry_reason: str | None = None
        if (
            enable_bounded_retry
            and retry_controller is not None
            and self.detector_manager.has_secondary_detector()
        ):
            raw_max = max((float(np.max(t)) for t in raw if t.shape[-1] == 1), default=0.0)
            if thumb is None:
                mean_luma, thumb = compute_fast_luma_and_thumb(bgr_image)
            reason = retry_controller.evaluate(
                dets,
                raw_max,
                conf_thresh=conf_thresh,
                uncertain_thresh=uncertain_thresh,
                mean_luma=mean_luma,
                thumb=thumb,
                luma_thresh=low_light_luma_thresh,
                active_track_boxes=active_track_boxes if enable_track_aware_retry else (),
                track_aware=enable_track_aware_retry,
            )
            if reason is not None:
                raw2 = self.detector_manager.infer_secondary_raw(nchw_f32)
                if raw2 is not None:
                    retry_attempted = True
                    retry_reason = reason
                    sec_conf = max(0.35, min(conf_thresh, 0.45))
                    if enable_track_aware_retry and active_track_boxes:
                        raw_dets2 = remap_detections(
                            decode_scrfd_outputs(
                                raw2, actual_size, conf_threshold=min(sec_conf, 0.28), nms_threshold=nms_thresh
                            ),
                            lb,
                        )
                        dets2 = _filter_track_continuity_dets(
                            raw_dets2,
                            active_track_boxes,
                            base_conf=sec_conf,
                            continuity_conf=0.28,
                            min_iou=0.30,
                        )
                        if dets2:
                            merged = _merge_detections_nms(dets, dets2, nms_thresh=nms_thresh)
                            score_improved = any(
                                float(d2.score)
                                > max((float(d1.score) for d1 in dets if compute_box_iou(d1.bbox, d2.bbox) >= 0.30), default=0.0)
                                + 0.05
                                for d2 in dets2
                            )
                            if len(merged) > len(dets) or score_improved:
                                dets = merged
                                retry_helped = True
                    else:
                        dets2 = remap_detections(
                            decode_scrfd_outputs(raw2, actual_size, conf_threshold=sec_conf, nms_threshold=nms_thresh),
                            lb,
                        )
                        prev_max = max((float(d.score) for d in dets), default=0.0)
                        new_max = max((float(d.score) for d in dets2), default=0.0)
                        if (len(dets) == 0 and len(dets2) > 0) or (len(dets2) > 0 and new_max > prev_max + 0.05):
                            dets = dets2
                            retry_helped = True

        crop_attempted = False
        crop_helped = False
        if enable_padded_crop_refinement and active_track_boxes:
            dets, crop_attempted, crop_helped = self._run_padded_crop_refinement(
                bgr_image,
                dets,
                active_track_boxes,
                in_size=in_size,
                conf_thresh=conf_thresh,
                nms_thresh=nms_thresh,
                apply_clahe=apply_clahe,
                retry_controller=retry_controller,
            )

        if retry_controller is not None:
            retry_controller.observe_final_detections(dets)

        meta = {
            **meta,
            "clahe_applied": apply_clahe,
            "retry_attempted": retry_attempted,
            "retry_helped": retry_helped,
            "retry_reason": retry_reason,
            "crop_refinement_attempted": crop_attempted,
            "crop_refinement_helped": crop_helped,
        }
        det_ms = (time.perf_counter() - t0) * 1000.0
        return dets, meta, det_ms

    def extract_single_enrollment_face(
        self,
        bgr_image: np.ndarray,
        *,
        conf_thresh: float = 0.50,
        nms_thresh: float = 0.40,
    ) -> tuple[Detection, np.ndarray, np.ndarray]:
        """Require exactly ONE face for enrollment; reject 0 or >1 faces explicitly."""
        dets, _, _ = self.detect_faces(bgr_image, conf_thresh=conf_thresh, nms_thresh=nms_thresh)
        if len(dets) == 0:
            raise ValueError("No face detected in enrollment image.")
        if len(dets) > 1:
            raise ValueError(f"Multiple faces detected ({len(dets)}); enrollment requires exactly one face.")
        det = dets[0]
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
    ) -> FrameAnalysis:
        t_start = time.perf_counter()
        active_track_boxes = tracker.get_recent_track_boxes(max_age=3) if tracker is not None else []
        dets, meta, det_ms = self.detect_faces(
            bgr_image,
            conf_thresh=settings.det_conf_thresh,
            nms_thresh=settings.nms_thresh,
            uncertain_thresh=settings.uncertain_det_thresh,
            gated_low_light_clahe=settings.gated_low_light_clahe,
            low_light_luma_thresh=settings.low_light_luma_thresh,
            enable_bounded_retry=settings.enable_bounded_retry,
            enable_track_aware_retry=settings.enable_track_aware_retry,
            enable_padded_crop_refinement=settings.enable_padded_crop_refinement,
            active_track_boxes=active_track_boxes,
            retry_controller=retry_controller,
        )

        # (tid, instab, is_new, is_reacquired, is_crossing)
        track_assignments: list[tuple[int | None, float | None, bool, bool, bool]]
        if tracker is not None:
            track_assignments = [(tid, instab, is_new, is_reacq, is_cross) for tid, instab, is_new, is_reacq, is_cross in tracker.step(dets)]
        else:
            track_assignments = [(None, None, True, False, False) for _ in dets]

        gallery_ver = int(getattr(self.gallery_store, "version", 0))
        effective_cadence = max(1, int(live_embed_cadence)) if tracker is not None else 1

        # Drain and validate any completed async R50 second-opinion results BEFORE refresh planning
        r50_applied = 0
        r50_discarded = 0
        r50_submitted = 0
        if tracker is not None and self._r50_worker is not None:
            active_crossings = {tid for tid, _inst, _n, _r, is_c in track_assignments if tid is not None and is_c}
            active_reacqs = {tid for tid, _inst, _n, is_r, _c in track_assignments if tid is not None and is_r}
            now_r50 = time.monotonic()
            for r50_res in self._r50_worker.drain_results():
                status = tracker.apply_r50_result(
                    r50_res,
                    active_crossings=active_crossings,
                    active_reacquisitions=active_reacqs,
                    current_gallery_version=gallery_ver,
                    max_age_s=settings.r50_result_max_age_s,
                    now_ts=now_r50,
                )
                if status == "applied":
                    r50_applied += 1
                elif status.startswith("discard:"):
                    r50_discarded += 1

        refresh_plan: list[tuple[bool, str, bool]]
        if tracker is not None and (
            effective_cadence > 1
            or settings.enable_staggered_refresh
            or settings.live_max_embeds_per_frame > 0
            or settings.live_embed_budget_per_sec > 0.0
        ):
            refresh_plan = tracker.plan_frame_refreshes(
                dets,
                track_assignments,
                cadence=effective_cadence,
                gallery_version=gallery_ver,
                uncertain_thresh=settings.uncertain_det_thresh,
                staggered=settings.enable_staggered_refresh,
                max_embeds_per_frame=settings.live_max_embeds_per_frame,
                budget_per_sec=settings.live_embed_budget_per_sec,
                burst_capacity=settings.live_embed_burst,
            )
        else:
            refresh_plan = [(True, "every_frame", False) for _ in dets]

        faces: list[FaceResult] = []
        arcface_calls = 0
        urgent_mbf_waiting = any(
            (not run and reason == "budget_deferred_uncached")
            or (
                is_new
                or is_reacq
                or is_cross
                or reason in ("new_track", "reacquired_track", "ambiguous_crossing", "gallery_changed", "cache_empty", "cache_expired")
            )
            for (_tid, _inst, is_new, is_reacq, is_cross), (run, reason, _ac) in zip(track_assignments, refresh_plan)
        )
        t_emb0 = time.perf_counter()
        for det, (tid, instab, is_new, is_reacq, is_cross), (need_refresh, refresh_reason, allow_cache) in zip(
            dets, track_assignments, refresh_plan
        ):
            uncertain = bool(det.score < settings.uncertain_det_thresh)
            track_wait = int(tracker._tracks[tid].frames_waiting_for_embed) if (tracker is not None and tid is not None and tid in tracker._tracks) else 0
            trigger_reason = refresh_reason

            if not need_refresh:
                if allow_cache and tracker is not None and tid is not None:
                    cached = tracker.get_cached_identity(tid)
                    if cached is not None:
                        outcome, label, person_id, match_score = cached
                        st_cached = tracker._tracks.get(tid)
                        if st_cached is not None and st_cached.r50_just_applied:
                            refresh_reason = "r50_second_opinion"
                            st_cached.r50_just_applied = False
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
                                refresh_reason=refresh_reason,
                                embed_trigger_reason=trigger_reason,
                                wait_frames=track_wait,
                            )
                        )
                        continue
                if not allow_cache:
                    # Budget-deferred uncached/crossing/reacquired face: NEVER reuse stale identity
                    faces.append(
                        FaceResult(
                            track_id=tid,
                            bbox=[float(v) for v in det.bbox],
                            landmarks=[[float(x), float(y)] for x, y in det.landmarks],
                            det_score=float(det.score),
                            outcome=OUTCOME_UNKNOWN,
                            label=LABEL_UNKNOWN,
                            person_id=None,
                            match_score=None,
                            uncertain=uncertain,
                            landmark_instability=instab,
                            embedding_fresh=False,
                            refresh_reason=refresh_reason,
                            embed_trigger_reason=trigger_reason,
                            wait_frames=track_wait,
                        )
                    )
                    continue
                need_refresh = True
                refresh_reason = "cache_empty"
                trigger_reason = "cache_empty"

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

            counts_as_fresh = True
            if (
                settings.enable_occlusion_track_memory
                and tracker is not None
                and tid is not None
            ):
                is_reliable, _qual_reason = assess_embedding_quality(det, crop, instab)
                outcome, label, person_id, match_score, counts_as_fresh, occ_note = (
                    tracker.resolve_occlusion_aware_identity(
                        tid,
                        fresh_embedding=emb,
                        fresh_outcome=outcome,
                        fresh_label=label,
                        fresh_person_id=person_id,
                        fresh_score=match_score,
                        is_reliable=is_reliable,
                        is_crossing=is_cross,
                        is_reacquired=is_reacq,
                        gallery_version=gallery_ver,
                        gallery_store=self.gallery_store,
                        match_thresh=effective_match_thresh,
                    )
                )
                if occ_note is not None:
                    refresh_reason = occ_note

            if tracker is not None and tid is not None:
                tracker.update_fresh_identity(
                    tid,
                    outcome=outcome,
                    label=label,
                    person_id=person_id,
                    match_score=match_score,
                    gallery_version=gallery_ver,
                    count_as_fresh=counts_as_fresh,
                    stagger_cadence=effective_cadence if settings.enable_staggered_refresh else 0,
                )
                if (
                    outcome == OUTCOME_UNKNOWN
                    and (not is_cross)
                    and (not is_reacq)
                    and settings.enable_r50_second_opinion
                    and self._r50_worker is not None
                    and getattr(self.gallery_store, "secondary_size", 0) > 0
                ):
                    tracker.record_unknown_observation(
                        tid,
                        det=det,
                        aligned_bgr=crop,
                        mbf_score=match_score,
                        max_crop_age_s=settings.r50_result_max_age_s,
                    )
                    if (not settings.r50_foreground_first) and self._r50_worker.can_accept():
                        r50_job = tracker.build_r50_job_candidate(
                            tid,
                            gallery_version=gallery_ver,
                            min_obs=settings.r50_min_unknown_obs,
                            min_mbf_score=settings.r50_min_mbf_score,
                            r50_match_thresh=settings.r50_match_thresh,
                            cooldown_s=settings.r50_cooldown_s,
                            budget_per_sec=settings.live_embed_budget_per_sec,
                            foreground_first=False,
                            urgent_mbf_waiting=False,
                            max_crop_age_s=settings.r50_result_max_age_s,
                        )
                        if r50_job is not None and self._r50_worker.submit(r50_job):
                            tracker.commit_r50_submission(
                                tid,
                                gallery_version=gallery_ver,
                                budget_per_sec=settings.live_embed_budget_per_sec,
                                now_ts=r50_job.submitted_ts,
                            )
                            r50_submitted += 1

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
                    embedding_fresh=counts_as_fresh,
                    refresh_reason=refresh_reason,
                    embed_trigger_reason=trigger_reason,
                    wait_frames=track_wait,
                )
            )

        # Foreground-first R50 admission: after foreground MBF finishes, admit at most ONE eligible
        # unbroken Unknown track ONLY when no urgent MBF refresh is waiting, a full shared token (>=1.0)
        # is available, and the 1-worker executor is idle. Charge token & mark attempt ONLY after submit() succeeds.
        if (
            tracker is not None
            and settings.enable_r50_second_opinion
            and settings.r50_foreground_first
            and self._r50_worker is not None
            and getattr(self.gallery_store, "secondary_size", 0) > 0
            and (not urgent_mbf_waiting)
            and self._r50_worker.can_accept()
        ):
            # Prioritize highest peak MBF similarity among eligible active unbroken tracks on this frame
            fg_candidates: list[tuple[float, int]] = []
            for tid, _inst, _is_new, is_reacq, is_cross in track_assignments:
                if tid is None or is_cross or is_reacq:
                    continue
                st_c = tracker._tracks.get(tid)
                if st_c is None or st_c.cached_outcome == OUTCOME_MATCH:
                    continue
                if st_c.r50_attempted_gallery_version == gallery_ver:
                    continue
                if st_c.unknown_obs_count >= settings.r50_min_unknown_obs and st_c.max_mbf_unknown_score >= settings.r50_min_mbf_score:
                    fg_candidates.append((-float(st_c.max_mbf_unknown_score), tid))
            fg_candidates.sort()
            for _neg_sc, cand_tid in fg_candidates:
                r50_job = tracker.build_r50_job_candidate(
                    cand_tid,
                    gallery_version=gallery_ver,
                    min_obs=settings.r50_min_unknown_obs,
                    min_mbf_score=settings.r50_min_mbf_score,
                    r50_match_thresh=settings.r50_match_thresh,
                    cooldown_s=settings.r50_cooldown_s,
                    budget_per_sec=settings.live_embed_budget_per_sec,
                    foreground_first=True,
                    urgent_mbf_waiting=urgent_mbf_waiting,
                    max_crop_age_s=settings.r50_result_max_age_s,
                )
                if r50_job is not None and self._r50_worker.submit(r50_job):
                    tracker.commit_r50_submission(
                        cand_tid,
                        gallery_version=gallery_ver,
                        budget_per_sec=settings.live_embed_budget_per_sec,
                        now_ts=r50_job.submitted_ts,
                    )
                    r50_submitted += 1
                    break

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
            crop_refinement_attempted=bool(meta.get("crop_refinement_attempted", False)),
            crop_refinement_helped=bool(meta.get("crop_refinement_helped", False)),
            r50_submitted=r50_submitted,
            r50_applied=r50_applied,
            r50_discarded=r50_discarded,
        )


def draw_frame_analysis(
    bgr_image: np.ndarray,
    analysis: FrameAnalysis,
    *,
    header_text: str | None = None,
) -> np.ndarray:
    """Render boxes, 5 landmarks, identity/Unknown labels, track IDs, and backend status onto a frame."""
    out = bgr_image.copy()
    for face in analysis.faces:
        x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
        if face.outcome == OUTCOME_MATCH and not face.uncertain:
            color = (60, 210, 90)
        elif face.uncertain:
            color = (0, 190, 255)
        else:
            color = (50, 90, 240)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        for lx, ly in face.landmarks:
            cv2.circle(out, (int(round(lx)), int(round(ly))), 2, (255, 220, 40), -1)

        parts = []
        if face.track_id is not None:
            parts.append(f"#{face.track_id}")
        parts.append(face.label)
        if face.uncertain:
            parts.append("[uncertain]")
        elif not face.embedding_fresh:
            parts.append("[cached]")
        if face.match_score is not None:
            parts.append(f"sim={face.match_score:.2f}")
        parts.append(f"det={face.det_score:.2f}")
        caption = " ".join(parts)
        ty = max(18, y1 - 8)
        cv2.putText(out, caption, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, caption, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    if not analysis.faces:
        cv2.putText(out, LABEL_NO_FACE, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, LABEL_NO_FACE, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)

    banner = header_text or f"{analysis.backend_used} [{analysis.precision_used}] {analysis.total_ms:.1f}ms"
    if analysis.fallback_active:
        banner = f"CPU FALLBACK | {banner}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (18, 24, 34), -1)
    bcolor = (0, 190, 255) if analysis.fallback_active else (225, 235, 245)
    cv2.putText(out, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bcolor, 1, cv2.LINE_AA)
    return out
