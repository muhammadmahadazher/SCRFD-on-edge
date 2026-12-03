"""Causal temporal landmark-stability tracking and 4-mode adaptive-precision recognition."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .align import align_face
from .backends import SCRFDBackend
from .consistency import compute_box_iou
from .decoder import Detection, decode_scrfd_outputs
from .embedder import FaceEmbedder
from .gallery import (
    OUTCOME_MATCH,
    OUTCOME_NO_FACE,
    OUTCOME_UNKNOWN,
    FaissFaceGallery,
    GalleryMatch,
    no_face_match,
)
from .preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections
from .video import VideoSegment, summarize_latencies_ms
from .visualize import annotate_detections

MODE_ALWAYS_INT8 = "always_int8"
MODE_ALWAYS_FP16 = "always_fp16"
MODE_INT8_CONF_RETRY = "int8_conf_retry"
MODE_INT8_CONF_LANDMARK_RETRY = "int8_conf_landmark_retry"

ALL_MODES: tuple[str, ...] = (
    MODE_ALWAYS_INT8,
    MODE_ALWAYS_FP16,
    MODE_INT8_CONF_RETRY,
    MODE_INT8_CONF_LANDMARK_RETRY,
)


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


@dataclass(frozen=True)
class RetryPolicyConfig:
    """Configuration for one of the 4 comparable adaptive-precision modes."""

    mode: str
    conf_retry_thresh: float = 0.78
    landmark_instability_thresh: float = 0.015
    max_retries: int | None = None
    max_retry_rate: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ALL_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; choose from {ALL_MODES}.")
        if self.max_retries is not None and self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.max_retry_rate is not None and not (0.0 <= self.max_retry_rate <= 1.0):
            raise ValueError("max_retry_rate must be in [0.0, 1.0]")


@dataclass(frozen=True)
class RetryDecision:
    """Decision record for whether to run FP16 retry on a frame."""

    should_retry: bool
    raw_triggered: bool
    capped: bool
    reason: str
    instability: float | None = None


def evaluate_retry_decision(
    policy: RetryPolicyConfig,
    int8_detections: Sequence[Detection],
    prev_landmarks: np.ndarray | None,
    retries_used: int,
    max_retry_budget: int | None,
) -> RetryDecision:
    """Evaluate causal retry decision on INT8 detections, enforcing retry caps and logging reasons."""
    if policy.mode in (MODE_ALWAYS_INT8, MODE_ALWAYS_FP16):
        return RetryDecision(should_retry=False, raw_triggered=False, capped=False, reason="none", instability=None)

    if not int8_detections:
        return RetryDecision(should_retry=False, raw_triggered=False, capped=False, reason="none", instability=None)

    top_det = int8_detections[0]
    reasons: list[str] = []
    if float(top_det.score) < policy.conf_retry_thresh:
        reasons.append("low_confidence")

    instability: float | None = None
    if policy.mode == MODE_INT8_CONF_LANDMARK_RETRY and prev_landmarks is not None:
        instability = compute_similarity_landmark_instability(prev_landmarks, top_det.landmarks)
        if instability > policy.landmark_instability_thresh:
            reasons.append("landmark_instability")

    if not reasons:
        return RetryDecision(
            should_retry=False,
            raw_triggered=False,
            capped=False,
            reason="none",
            instability=instability,
        )

    raw_reason = "+".join(reasons)
    if max_retry_budget is not None and retries_used >= max_retry_budget:
        return RetryDecision(
            should_retry=False,
            raw_triggered=True,
            capped=True,
            reason=f"capped:{raw_reason}",
            instability=instability,
        )

    return RetryDecision(
        should_retry=True,
        raw_triggered=True,
        capped=False,
        reason=raw_reason,
        instability=instability,
    )


def calibrate_matched_retry_thresholds(
    tuning_scores: Sequence[float],
    tuning_instabilities: Sequence[float | None],
    target_retry_rate: float = 0.15,
    conf_share: float = 0.5,
) -> dict[str, Any]:
    """Tune thresholds on a separate tuning clip so both retry policies match target_retry_rate.

    - For `int8_conf_retry`: sets conf_retry_thresh to the `target_retry_rate` quantile of scores.
    - For `int8_conf_landmark_retry`: allocates `conf_share * target_retry_rate` to low confidence
      and selects `landmark_instability_thresh` on the remaining frames so combined retry rate
      matches `target_retry_rate` on the tuning clip.
    """
    if not (0.0 < target_retry_rate < 1.0):
        raise ValueError("target_retry_rate must be in (0.0, 1.0).")
    if len(tuning_scores) != len(tuning_instabilities):
        raise ValueError("tuning_scores and tuning_instabilities must have equal length.")
    if not tuning_scores:
        raise ValueError("Tuning clip produced zero face frames for calibration.")

    scores_arr = np.asarray(tuning_scores, dtype=np.float64)
    n = len(scores_arr)
    target_k = max(1, int(round(target_retry_rate * n)))

    # Policy 3 (confidence-only): pick threshold strictly above the k-th smallest score
    sorted_scores = np.sort(scores_arr)
    if target_k >= n:
        conf_only_thresh = float(sorted_scores[-1] + 1e-4)
    else:
        conf_only_thresh = float(0.5 * (sorted_scores[target_k - 1] + sorted_scores[target_k]))

    # Policy 4 (confidence + landmark stability): combine conservative conf threshold + instability threshold
    conf_k = max(0, min(target_k - 1, int(round(conf_share * target_k))))
    if conf_k == 0:
        combo_conf_thresh = float(sorted_scores[0] - 1e-4)
    else:
        combo_conf_thresh = float(0.5 * (sorted_scores[conf_k - 1] + sorted_scores[conf_k]))

    remaining_k = max(1, target_k - conf_k)
    remaining_instab = sorted(
        [
            float(inst)
            for s, inst in zip(tuning_scores, tuning_instabilities)
            if s >= combo_conf_thresh and inst is not None
        ],
        reverse=True,
    )
    if not remaining_instab:
        combo_instab_thresh = float("inf")
    elif remaining_k >= len(remaining_instab):
        combo_instab_thresh = max(0.0, float(remaining_instab[-1] - 1e-6))
    else:
        combo_instab_thresh = float(0.5 * (remaining_instab[remaining_k - 1] + remaining_instab[remaining_k]))

    conf_only_hits = int(np.sum(scores_arr < conf_only_thresh))
    combo_hits = sum(
        1
        for s, inst in zip(tuning_scores, tuning_instabilities)
        if (s < combo_conf_thresh) or (inst is not None and inst > combo_instab_thresh)
    )
    return {
        "target_retry_rate": round(target_retry_rate, 4),
        "tuning_face_frames": n,
        "conf_only": {
            "conf_retry_thresh": round(conf_only_thresh, 6),
            "tuning_retry_rate": round(conf_only_hits / n, 4),
        },
        "conf_plus_landmark": {
            "conf_retry_thresh": round(combo_conf_thresh, 6),
            "landmark_instability_thresh": round(combo_instab_thresh, 6)
            if math.isfinite(combo_instab_thresh)
            else None,
            "tuning_retry_rate": round(combo_hits / n, 4),
        },
    }


def _segment_for_frame(frame_idx: int, segments: Sequence[VideoSegment]) -> str | None:
    for seg in segments:
        if seg.start_frame <= frame_idx <= seg.end_frame:
            return seg.name
    return None


def _run_detector_once(
    bgr: np.ndarray,
    backend: SCRFDBackend,
    conf_thresh: float,
    nms_thresh: float,
) -> tuple[list[Detection], float]:
    rgb_u8, nchw_f32, lb = preprocess_image(bgr, DEFAULT_INPUT_SIZE)
    t0 = time.perf_counter()
    raw = backend.infer_raw(rgb_u8, nchw_f32)
    det_ms = (time.perf_counter() - t0) * 1000.0
    dets = remap_detections(
        decode_scrfd_outputs(raw, DEFAULT_INPUT_SIZE, conf_threshold=conf_thresh, nms_threshold=nms_thresh),
        lb,
    )
    return dets, det_ms


def run_adaptive_video(
    video_path: Path,
    policy: RetryPolicyConfig,
    det_int8: SCRFDBackend | None,
    det_fp16: SCRFDBackend | None,
    embedder: FaceEmbedder,
    gallery: FaissFaceGallery,
    match_threshold: float = 0.45,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    warmup: int = 3,
    frame_step: int = 1,
    start_frame: int = 0,
    max_frames: int | None = None,
    segments: Sequence[VideoSegment] = (),
    ground_truth_by_segment: dict[str, str | None] | None = None,
    unenrolled_segments: Sequence[str] = (),
    no_face_segments: Sequence[str] = ("no_face",),
    output_video: Path | None = None,
    iou_track_thresh: float = 0.3,
) -> dict[str, Any]:
    """Run one of the 4 comparable modes on a prerecorded MP4 with fixed gallery and settings.

    Guarantees:
    - Causal tracking (current and past frames only).
    - Embedder runs at most ONCE per detected face AFTER final detector choice (INT8 or FP16).
    - Zero embedder / FAISS calls on No face frames.
    - Wall-clock throughput measured separately from per-stage timings.
    """
    if policy.mode != MODE_ALWAYS_FP16 and det_int8 is None:
        raise ValueError(f"Mode {policy.mode} requires det_int8.")
    if policy.mode != MODE_ALWAYS_INT8 and det_fp16 is None:
        raise ValueError(f"Mode {policy.mode} requires det_fp16.")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    writer: cv2.VideoWriter | None = None
    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Estimate selected frame count for fractional retry budget cap
        est_selected = max(1, ((max(1, source_frame_count) - start_frame) + frame_step - 1) // frame_step)
        if max_frames is not None:
            est_selected = min(est_selected, max_frames)

        retry_budget: int | None = policy.max_retries
        if policy.max_retry_rate is not None:
            rate_cap = int(math.floor(policy.max_retry_rate * est_selected))
            retry_budget = rate_cap if retry_budget is None else min(retry_budget, rate_cap)

        if output_video is not None:
            output_video.parent.mkdir(parents=True, exist_ok=True)
            out_fps = (source_fps / float(frame_step)) if source_fps > 0.0 else 30.0
            writer = cv2.VideoWriter(
                str(output_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                out_fps,
                (frame_w, frame_h),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open output video writer: {output_video}")

        tracker = CausalFaceTracker(iou_threshold=iou_track_thresh)
        unenrolled_set = set(unenrolled_segments)
        no_face_set = set(no_face_segments)

        # Stage timing accumulators (separate from wall-clock throughput)
        int8_det_times: list[float] = []
        fp16_det_times: list[float] = []
        det_total_times: list[float] = []
        align_times: list[float] = []
        embed_times: list[float] = []
        faiss_times: list[float] = []
        frame_times: list[float] = []

        # Retry & outcome counters
        retries_executed = 0
        retries_suppressed_by_cap = 0
        retry_reason_counts: dict[str, int] = {}
        outcome_counts = {OUTCOME_MATCH: 0, OUTCOME_UNKNOWN: 0, OUTCOME_NO_FACE: 0}

        # Identification evaluation counters (populated when ground_truth_by_segment is provided)
        enrolled_eval_frames = 0
        correct_rank1_identifications = 0
        unenrolled_eval_frames = 0
        false_identifications_unenrolled = 0
        no_face_eval_frames = 0
        no_face_correct = 0
        no_face_false_positives = 0

        # Calibration telemetry (INT8 scores & causal landmark instabilities on face frames)
        int8_face_scores: list[float] = []
        int8_face_instabilities: list[float | None] = []
        embedder_invocations = 0

        seg_stats: dict[str, dict[str, Any]] = {
            seg.name: {
                "frames": 0,
                "retries": 0,
                "match": 0,
                "unknown": 0,
                "no_face": 0,
                "top1_match_scores": [],
            }
            for seg in segments
        }

        warmed_up = False
        wall_start: float | None = None
        processed_frames = 0
        face_frames = 0
        frame_idx = -1

        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frame_idx += 1

            if frame_idx < start_frame:
                continue
            if (frame_idx - start_frame) % frame_step != 0:
                continue
            if max_frames is not None and processed_frames >= max_frames:
                break

            if not warmed_up:
                rgb_w, nchw_w, _ = preprocess_image(frame_bgr, DEFAULT_INPUT_SIZE)
                dummy_crop = np.zeros((embedder.input_size[1], embedder.input_size[0], 3), dtype=np.uint8)
                for _ in range(max(0, warmup)):
                    if det_int8 is not None and policy.mode != MODE_ALWAYS_FP16:
                        _ = det_int8.infer_raw(rgb_w, nchw_w)
                    if det_fp16 is not None and policy.mode != MODE_ALWAYS_INT8:
                        _ = det_fp16.infer_raw(rgb_w, nchw_w)
                    _ = embedder.embed(dummy_crop)
                warmed_up = True
                wall_start = time.perf_counter()

            t_frame_0 = time.perf_counter()
            seg_name = _segment_for_frame(frame_idx, segments)

            # 1. Detector selection & causal adaptive retry
            retried = False
            decision = RetryDecision(False, False, False, "none", None)
            frame_det_ms = 0.0

            if policy.mode == MODE_ALWAYS_FP16:
                assert det_fp16 is not None
                final_dets, d16 = _run_detector_once(frame_bgr, det_fp16, conf_thresh, nms_thresh)
                fp16_det_times.append(d16)
                frame_det_ms = d16
                used_prec = "fp16"
            else:
                assert det_int8 is not None
                int8_dets, d8 = _run_detector_once(frame_bgr, det_int8, conf_thresh, nms_thresh)
                int8_det_times.append(d8)
                frame_det_ms = d8
                used_prec = "int8"

                prev_kps: np.ndarray | None = None
                if int8_dets:
                    matched = tracker.match_previous(int8_dets, frame_idx)
                    prev_kps = matched[0][1]
                    int8_face_scores.append(float(int8_dets[0].score))
                    inst_obs = (
                        compute_similarity_landmark_instability(prev_kps, int8_dets[0].landmarks)
                        if prev_kps is not None
                        else None
                    )
                    int8_face_instabilities.append(inst_obs)

                decision = evaluate_retry_decision(
                    policy=policy,
                    int8_detections=int8_dets,
                    prev_landmarks=prev_kps,
                    retries_used=retries_executed,
                    max_retry_budget=retry_budget,
                )
                if decision.capped:
                    retries_suppressed_by_cap += 1
                    retry_reason_counts[decision.reason] = retry_reason_counts.get(decision.reason, 0) + 1

                if decision.should_retry:
                    assert det_fp16 is not None
                    fp16_dets, d16 = _run_detector_once(frame_bgr, det_fp16, conf_thresh, nms_thresh)
                    fp16_det_times.append(d16)
                    frame_det_ms += d16
                    final_dets = fp16_dets
                    retried = True
                    retries_executed += 1
                    used_prec = "fp16(retry)"
                    retry_reason_counts[decision.reason] = retry_reason_counts.get(decision.reason, 0) + 1
                else:
                    final_dets = int8_dets

            det_total_times.append(frame_det_ms)

            # Update causal tracker with FINAL selected detections
            if final_dets:
                tracker.update(final_dets, frame_idx)

            # 2. Single embedder + FAISS execution AFTER final detector result is selected
            if not final_dets:
                match_res: GalleryMatch = no_face_match()
            else:
                face_frames += 1
                top_det = final_dets[0]

                t_a0 = time.perf_counter()
                crop_bgr, _ = align_face(frame_bgr, top_det.landmarks, image_size=int(embedder.input_size[0]))
                align_times.append((time.perf_counter() - t_a0) * 1000.0)

                t_e0 = time.perf_counter()
                emb = embedder.embed(crop_bgr)
                embed_times.append((time.perf_counter() - t_e0) * 1000.0)
                embedder_invocations += 1

                t_f0 = time.perf_counter()
                match_res = gallery.query(emb, threshold=match_threshold)
                faiss_times.append((time.perf_counter() - t_f0) * 1000.0)

            frame_ms = (time.perf_counter() - t_frame_0) * 1000.0
            frame_times.append(frame_ms)
            processed_frames += 1
            outcome_counts[match_res.outcome] += 1

            # 3. Segment & ground-truth evaluation accounting
            if seg_name is not None:
                sb = seg_stats[seg_name]
                sb["frames"] += 1
                if retried:
                    sb["retries"] += 1
                sb[match_res.outcome] += 1
                if match_res.score is not None:
                    sb["top1_match_scores"].append(float(match_res.score))

                if seg_name in no_face_set:
                    no_face_eval_frames += 1
                    if match_res.outcome == OUTCOME_NO_FACE:
                        no_face_correct += 1
                    else:
                        no_face_false_positives += 1
                elif seg_name in unenrolled_set:
                    unenrolled_eval_frames += 1
                    if match_res.outcome == OUTCOME_MATCH:
                        false_identifications_unenrolled += 1
                elif ground_truth_by_segment and seg_name in ground_truth_by_segment:
                    gt_lbl = ground_truth_by_segment[seg_name]
                    if gt_lbl is not None:
                        enrolled_eval_frames += 1
                        if match_res.outcome == OUTCOME_MATCH and match_res.label == gt_lbl:
                            correct_rank1_identifications += 1

            if writer is not None:
                ann = annotate_detections(frame_bgr, final_dets, label_prefix=f"{match_res.label}:")
                score_txt = f"{match_res.score:.2f}" if match_res.score is not None else "n/a"
                hud = f"{policy.mode} | {used_prec} | {match_res.label} ({score_txt}) | {frame_ms:.1f}ms"
                cv2.rectangle(ann, (6, 6), (min(frame_w - 6, 12 + len(hud) * 8), 32), (0, 0, 0), -1)
                cv2.putText(ann, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                writer.write(ann)

        wall_elapsed_s = (time.perf_counter() - wall_start) if wall_start is not None else 0.0
        wall_clock_fps = round(processed_frames / wall_elapsed_s, 3) if wall_elapsed_s > 0.0 else 0.0

        seg_summary: dict[str, Any] = {}
        for name, sb in seg_stats.items():
            sc = sb["top1_match_scores"]
            seg_summary[name] = {
                "frames": sb["frames"],
                "retries": sb["retries"],
                "match": sb["match"],
                "unknown": sb["unknown"],
                "no_face": sb["no_face"],
                "mean_similarity": round(float(np.mean(sc)), 6) if sc else None,
            }

        return {
            "mode": policy.mode,
            "video": str(video_path),
            "source_fps": round(source_fps, 3),
            "processed_frames": processed_frames,
            "face_frames": face_frames,
            "embedder_invocations": embedder_invocations,
            "policy": {
                "conf_retry_thresh": policy.conf_retry_thresh,
                "landmark_instability_thresh": policy.landmark_instability_thresh,
                "max_retries": policy.max_retries,
                "max_retry_rate": policy.max_retry_rate,
                "effective_retry_budget": retry_budget,
            },
            "gallery_size": gallery.size,
            "gallery_identities": gallery.unique_identities,
            "match_threshold": match_threshold,
            "retries": {
                "executed": retries_executed,
                "suppressed_by_cap": retries_suppressed_by_cap,
                "rate_over_all_frames": round(retries_executed / processed_frames, 4) if processed_frames else 0.0,
                "rate_over_face_frames": round(retries_executed / face_frames, 4) if face_frames else 0.0,
                "reasons": retry_reason_counts,
            },
            "outcomes": outcome_counts,
            "evaluation": {
                "enrolled_eval_frames": enrolled_eval_frames,
                "correct_rank1_identifications": correct_rank1_identifications if enrolled_eval_frames > 0 else None,
                "unenrolled_eval_frames": unenrolled_eval_frames,
                "false_identifications_unenrolled": false_identifications_unenrolled
                if unenrolled_eval_frames > 0
                else None,
                "no_face_eval_frames": no_face_eval_frames,
                "no_face_outcomes_correct": no_face_correct if no_face_eval_frames > 0 else None,
                "no_face_false_positives": no_face_false_positives if no_face_eval_frames > 0 else None,
            },
            "wall_clock_throughput": {
                "elapsed_s": round(wall_elapsed_s, 3),
                "wall_clock_fps": wall_clock_fps,
            },
            "stage_timings_ms": {
                "int8_detect": summarize_latencies_ms(int8_det_times),
                "fp16_detect": summarize_latencies_ms(fp16_det_times),
                "detector_total": summarize_latencies_ms(det_total_times),
                "align": summarize_latencies_ms(align_times),
                "embed": summarize_latencies_ms(embed_times),
                "faiss_search": summarize_latencies_ms(faiss_times),
                "end_to_end_frame": summarize_latencies_ms(frame_times),
            },
            "segments": seg_summary,
            "calibration_telemetry": {
                "int8_face_scores": [round(s, 6) for s in int8_face_scores],
                "int8_face_instabilities": [
                    round(v, 6) if v is not None else None for v in int8_face_instabilities
                ],
            },
            "annotated_video": str(output_video) if output_video is not None else None,
        }
    finally:
        cap.release()
        if writer is not None:
            writer.release()
