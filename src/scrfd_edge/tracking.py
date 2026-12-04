"""Causal IoU face tracker and similarity-invariant 5-landmark temporal stability helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .consistency import compute_box_iou
from .decoder import Detection


def compute_similarity_landmark_instability(
    prev_kps: np.ndarray,
    curr_kps: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute dimensionless 5-landmark temporal instability after removing translation, rotation, and scale.

    Uses exact closed-form 2D similarity Procrustes (no reflection, no shear) mapping
    prev_kps -> curr_kps, then divides the RMS residual by the current inter-ocular distance.
    Pure translation, rotation, and isotropic zoom yield 0.0.
    """
    p_raw = np.asarray(prev_kps, dtype=np.float64)
    q_raw = np.asarray(curr_kps, dtype=np.float64)
    if p_raw.shape != (5, 2) or q_raw.shape != (5, 2):
        raise ValueError(f"Expected (5, 2) landmarks, got {p_raw.shape} and {q_raw.shape}.")

    p_mean = p_raw.mean(axis=0, keepdims=True)
    q_mean = q_raw.mean(axis=0, keepdims=True)
    p = p_raw - p_mean
    q = q_raw - q_mean

    denom = float(np.sum(p * p))
    if denom <= eps:
        return 0.0

    # Optimal 2D similarity [[a, -b], [b, a]] = s * R(theta) minimizing ||s*p*R^T - q||_F^2
    a = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1])) / denom
    b = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / denom

    aligned_x = a * p[:, 0] - b * p[:, 1]
    aligned_y = b * p[:, 0] + a * p[:, 1]
    aligned_p = np.stack([aligned_x, aligned_y], axis=-1) + q_mean

    rms_px = float(np.sqrt(np.mean(np.sum((aligned_p - q_raw) ** 2, axis=1))))
    # Normalize by inter-ocular distance (left_eye=0, right_eye=1) for scale invariance
    inter_ocular = float(np.linalg.norm(q_raw[1] - q_raw[0]))
    if inter_ocular <= eps:
        inter_ocular = float(np.sqrt(np.mean(np.sum(q * q, axis=1))))
    return rms_px / max(inter_ocular, eps)


@dataclass
class _TrackState:
    track_id: int
    bbox: np.ndarray
    landmarks: np.ndarray
    last_frame_idx: int


class CausalFaceTracker:
    """Causal IoU face tracker using only current and past frames."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 5) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def _prune(self, frame_idx: int) -> None:
        expired = [
            tid
            for tid, tr in self._tracks.items()
            if (frame_idx - tr.last_frame_idx) > self.max_missed_frames
        ]
        for tid in expired:
            del self._tracks[tid]

    def match_previous(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
    ) -> list[tuple[int | None, np.ndarray | None]]:
        """Read-only causal match of current detections to tracks from strictly earlier frames."""
        self._prune(frame_idx)
        used_tracks: set[int] = set()
        matches: list[tuple[int | None, np.ndarray | None]] = []

        for det in detections:
            best_tid: int | None = None
            best_iou = self.iou_threshold
            for tid, tr in self._tracks.items():
                if tid in used_tracks or tr.last_frame_idx >= frame_idx:
                    continue
                iou = compute_box_iou(det.bbox, tr.bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                used_tracks.add(best_tid)
                matches.append((best_tid, self._tracks[best_tid].landmarks.copy()))
            else:
                matches.append((None, None))
        return matches

    def update(self, detections: Sequence[Detection], frame_idx: int) -> list[int]:
        """Update track states with final selected detections for frame_idx."""
        matched = self.match_previous(detections, frame_idx)
        assigned_ids: list[int] = []
        for det, (tid, _prev_kps) in zip(detections, matched):
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            self._tracks[tid] = _TrackState(
                track_id=tid,
                bbox=det.bbox.astype(np.float32, copy=True),
                landmarks=det.landmarks.astype(np.float32, copy=True),
                last_frame_idx=frame_idx,
            )
            assigned_ids.append(tid)
        return assigned_ids
