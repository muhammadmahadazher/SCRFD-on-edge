"""Unified multi-face recognition pipeline with Mali Vulkan FP16 default and automatic CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..adaptive import CausalFaceTracker, compute_similarity_landmark_instability
from ..align import align_face
from ..backends import NcnnVulkanBackend, OnnxCpuBackend, SCRFDBackend
from ..decoder import Detection, decode_scrfd_outputs
from ..embedder import ArcFaceOnnxEmbedder, FaceEmbedder
from ..gallery import LABEL_NO_FACE, LABEL_UNKNOWN, OUTCOME_MATCH, OUTCOME_NO_FACE, OUTCOME_UNKNOWN
from ..preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections

BACKEND_MALI_FP16 = "mali_vulkan_fp16"
BACKEND_MALI_FP32 = "mali_vulkan_fp32"
BACKEND_CPU_ONNX = "cpu_onnx_fp32"
VALID_BACKENDS = (BACKEND_MALI_FP16, BACKEND_CPU_ONNX, BACKEND_MALI_FP32)

PRESET_STANDARD = "standard"
PRESET_HIGH_SENSITIVITY = "high_sensitivity"
PRESETS: dict[str, dict[str, Any]] = {
    PRESET_STANDARD: {
        "det_conf_thresh": 0.50,
        "match_thresh": 0.45,
        "uncertain_det_thresh": 0.50,
        "description": "Balanced detection (0.50) and identity confirmation (0.45).",
    },
    PRESET_HIGH_SENSITIVITY: {
        "det_conf_thresh": 0.28,
        "match_thresh": 0.52,
        "uncertain_det_thresh": 0.50,
        "description": "Surfaces uncertain/distant/dim faces (>=0.28) while keeping identity confirmation conservative (>=0.52).",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PipelineSettings:
    detector_backend: str = BACKEND_CPU_ONNX
    det_conf_thresh: float = 0.50
    match_thresh: float = 0.45
    uncertain_det_thresh: float = 0.50
    nms_thresh: float = 0.40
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

    @property
    def has_faces(self) -> bool:
        return len(self.faces) > 0


@dataclass
class TrackTemporalState:
    track_id: int
    last_frame_idx: int
    last_landmarks: np.ndarray
    recent_labels: list[str] = field(default_factory=list)
    recent_match_scores: list[float] = field(default_factory=list)
    last_alert_ts: float = 0.0
    last_alert_key: str | None = None


class PerTrackTemporalMemory:
    """Maintains independent temporal evidence and cooldown state per tracked face."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 8) -> None:
        self._tracker = CausalFaceTracker(iou_threshold=iou_threshold, max_missed_frames=max_missed_frames)
        self._tracks: dict[int, TrackTemporalState] = {}
        self._frame_idx = 0

    def reset(self) -> None:
        self._tracker = CausalFaceTracker(iou_threshold=0.3, max_missed_frames=8)
        self._tracks.clear()
        self._frame_idx = 0

    def step(
        self,
        detections: Sequence[Detection],
    ) -> list[tuple[int, float | None]]:
        """Assign causal track IDs and compute per-track landmark instability vs previous frame."""
        fidx = self._frame_idx
        self._frame_idx += 1

        prev_matches = self._tracker.match_previous(detections, fidx)
        track_ids = self._tracker.update(detections, fidx)

        results: list[tuple[int, float | None]] = []
        for det, (prev_tid, prev_kps), tid in zip(detections, prev_matches, track_ids):
            instab: float | None = None
            if prev_tid is not None and prev_kps is not None and prev_tid == tid:
                instab = compute_similarity_landmark_instability(prev_kps, det.landmarks)
            st = self._tracks.get(tid)
            if st is None:
                self._tracks[tid] = TrackTemporalState(
                    track_id=tid,
                    last_frame_idx=fidx,
                    last_landmarks=det.landmarks.copy(),
                )
            else:
                st.last_frame_idx = fidx
                st.last_landmarks = det.landmarks.copy()
            results.append((tid, instab))

        # Prune stale tracks
        stale = [tid for tid, st in self._tracks.items() if (fidx - st.last_frame_idx) > 60]
        for tid in stale:
            del self._tracks[tid]
        return results

    def record_identity(self, track_id: int, label: str, score: float | None) -> None:
        st = self._tracks.get(track_id)
        if st is None:
            return
        st.recent_labels.append(label)
        if len(st.recent_labels) > 10:
            st.recent_labels.pop(0)
        if score is not None:
            st.recent_match_scores.append(float(score))
            if len(st.recent_match_scores) > 10:
                st.recent_match_scores.pop(0)

    def should_emit_alert(self, track_id: int, alert_key: str, now_ts: float, cooldown_s: float) -> bool:
        st = self._tracks.get(track_id)
        if st is None:
            return True
        if st.last_alert_key != alert_key:
            # Allow immediate alert if identity changed from Unknown -> Matched person
            if st.last_alert_key is None or (st.last_alert_key == LABEL_UNKNOWN and alert_key != LABEL_UNKNOWN):
                st.last_alert_key = alert_key
                st.last_alert_ts = now_ts
                return True
        if (now_ts - st.last_alert_ts) >= max(0.0, float(cooldown_s)):
            st.last_alert_key = alert_key
            st.last_alert_ts = now_ts
            return True
        return False


class FallbackDetectorManager:
    """Manages Mali Vulkan FP16 default detector, CPU ONNX selectable detector, and automatic GPU->CPU fallback."""

    def __init__(
        self,
        *,
        onnx_det_path: Path,
        ncnn_param_path: Path,
        ncnn_bin_path: Path,
        preferred_backend: str = BACKEND_CPU_ONNX,
        gpu_factory: Callable[[str], SCRFDBackend] | None = None,
        cpu_factory: Callable[[], SCRFDBackend] | None = None,
        cpu_threads: int = 4,
        cpu_allow_spinning: bool = False,
    ) -> None:
        self._onnx_det_path = Path(onnx_det_path)
        self._ncnn_param_path = Path(ncnn_param_path)
        self._ncnn_bin_path = Path(ncnn_bin_path)
        self._cpu_threads = cpu_threads
        self._cpu_allow_spinning = cpu_allow_spinning
        self._gpu_factory = gpu_factory or self._default_gpu_factory
        self._cpu_factory = cpu_factory or self._default_cpu_factory

        self._lock = threading.Lock()
        self._preferred_backend = preferred_backend if preferred_backend in VALID_BACKENDS else BACKEND_MALI_FP16
        self._active_backend: SCRFDBackend | None = None
        self._actual_backend_key: str = BACKEND_CPU_ONNX
        self._actual_backend_label: str = "uninitialized"
        self._actual_precision: str = "fp32"
        self._fallback_active: bool = False
        self._fallback_reason: str | None = None
        self._fallback_switched_at: str | None = None

        self._initialize_backend(self._preferred_backend)

    def _default_gpu_factory(self, precision: str) -> SCRFDBackend:
        return NcnnVulkanBackend(
            param_path=self._ncnn_param_path,
            bin_path=self._ncnn_bin_path,
            precision=precision,
            device_substring="Mali-G610",
        )

    def _default_cpu_factory(self) -> SCRFDBackend:
        return OnnxCpuBackend(
            model_path=self._onnx_det_path,
            intra_op_num_threads=self._cpu_threads,
            allow_spinning=self._cpu_allow_spinning,
        )

    def _close_active_locked(self) -> None:
        if self._active_backend is not None:
            try:
                self._active_backend.close()
            except Exception:
                pass
            self._active_backend = None

    def _activate_cpu_locked(self, *, fallback: bool, reason: str | None) -> None:
        self._close_active_locked()
        cpu_det = self._cpu_factory()
        self._active_backend = cpu_det
        self._actual_backend_key = BACKEND_CPU_ONNX
        self._actual_backend_label = getattr(cpu_det, "backend_name", "onnxruntime-cpu")
        self._actual_precision = "FP32"
        self._fallback_active = fallback
        self._fallback_reason = reason
        self._fallback_switched_at = _utc_now_iso() if fallback else None

    def _initialize_backend(self, requested: str) -> None:
        with self._lock:
            self._preferred_backend = requested
            if requested == BACKEND_CPU_ONNX:
                self._activate_cpu_locked(fallback=False, reason=None)
                return

            precision = "fp16" if requested == BACKEND_MALI_FP16 else "fp32"
            try:
                self._close_active_locked()
                gpu_det = self._gpu_factory(precision)
                self._active_backend = gpu_det
                self._actual_backend_key = requested
                dev_name = getattr(gpu_det, "device_name", "Mali-G610")
                self._actual_backend_label = f"ncnn-vulkan ({dev_name})"
                self._actual_precision = precision.upper()
                self._fallback_active = False
                self._fallback_reason = None
                self._fallback_switched_at = None
            except Exception as exc:
                self._activate_cpu_locked(
                    fallback=True,
                    reason=f"GPU init failed ({requested}): {exc}",
                )

    def set_preferred_backend(self, requested: str) -> dict[str, Any]:
        if requested not in VALID_BACKENDS:
            raise ValueError(f"Unsupported detector backend {requested!r}; choose from {VALID_BACKENDS}.")
        self._initialize_backend(requested)
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "preferred_backend": self._preferred_backend,
                "actual_backend_key": self._actual_backend_key,
                "actual_backend": self._actual_backend_label,
                "actual_precision": self._actual_precision,
                "fallback_active": self._fallback_active,
                "fallback_reason": self._fallback_reason,
                "fallback_switched_at": self._fallback_switched_at,
            }

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> tuple[list[np.ndarray], dict[str, Any]]:
        with self._lock:
            if self._active_backend is None:
                self._activate_cpu_locked(fallback=self._preferred_backend != BACKEND_CPU_ONNX, reason="No active detector")
            try:
                raw = self._active_backend.infer_raw(rgb_uint8, nchw_float32)
            except Exception as exc:
                if self._actual_backend_key != BACKEND_CPU_ONNX:
                    self._activate_cpu_locked(
                        fallback=True,
                        reason=f"GPU inference error ({self._actual_backend_key}): {exc}",
                    )
                    raw = self._active_backend.infer_raw(rgb_uint8, nchw_float32)
                else:
                    raise
            meta = {
                "actual_backend": self._actual_backend_label,
                "actual_precision": self._actual_precision,
                "fallback_active": self._fallback_active,
                "fallback_reason": self._fallback_reason,
            }
            return raw, meta

    def close(self) -> None:
        with self._lock:
            self._close_active_locked()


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
        conf_thresh: float = 0.50,
        nms_thresh: float = 0.40,
    ) -> tuple[list[Detection], dict[str, Any], float]:
        t0 = time.perf_counter()
        rgb_u8, nchw_f32, lb = preprocess_image(bgr_image, DEFAULT_INPUT_SIZE)
        raw, meta = self.detector_manager.infer_raw(rgb_u8, nchw_f32)
        dets = remap_detections(
            decode_scrfd_outputs(raw, DEFAULT_INPUT_SIZE, conf_threshold=conf_thresh, nms_threshold=nms_thresh),
            lb,
        )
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
    ) -> FrameAnalysis:
        t_start = time.perf_counter()
        dets, meta, det_ms = self.detect_faces(
            bgr_image,
            conf_thresh=settings.det_conf_thresh,
            nms_thresh=settings.nms_thresh,
        )

        track_assignments: list[tuple[int | None, float | None]]
        if tracker is not None:
            track_assignments = [(tid, instab) for tid, instab in tracker.step(dets)]
        else:
            track_assignments = [(None, None) for _ in dets]

        faces: list[FaceResult] = []
        t_emb0 = time.perf_counter()
        for det, (tid, instab) in zip(dets, track_assignments):
            crop, _ = align_face(bgr_image, det.landmarks, image_size=int(self.embedder.input_size[0]))
            with self._embed_lock:
                emb = self.embedder.embed(crop)

            uncertain = bool(det.score < settings.uncertain_det_thresh)
            # In high-sensitivity mode, keep identity confirmation conservative for uncertain faces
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
                tracker.record_identity(tid, label, match_score)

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
            color = (60, 210, 90)  # green
        elif face.uncertain:
            color = (0, 190, 255)  # amber for uncertain high-sensitivity detection
        else:
            color = (50, 90, 240)  # red-orange for Unknown

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        for lx, ly in face.landmarks:
            cv2.circle(out, (int(round(lx)), int(round(ly))), 2, (255, 220, 40), -1)

        parts = []
        if face.track_id is not None:
            parts.append(f"#{face.track_id}")
        parts.append(face.label)
        if face.uncertain:
            parts.append("[uncertain]")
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
