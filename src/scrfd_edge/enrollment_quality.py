"""Lightweight computer-vision enrollment quality & diversity assessment (no extra neural network).

Evaluates candidate enrollment face samples using six fast CPU signals:
  1. Face bounding-box size (pixels)
  2. SCRFD detection confidence
  3. Sharpness (variance of Laplacian on 112x112 grayscale aligned crop)
  4. Facial-region brightness & contrast (mean & std luminance)
  5. Approximate pose from existing 5 facial landmarks (roll degrees & horizontal nose-eye yaw asymmetry)
  6. Sample redundancy / diversity via cosine similarity against existing or staged embeddings

Borderline conditions are reported as actionable warnings rather than hard rejections so
legitimate enrollment is never blocked and existing registered users remain unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .decoder import Detection
from .embedder import l2_normalize


@dataclass(frozen=True)
class EnrollmentQualityConfig:
    min_good_face_px: float = 64.0
    min_good_det_conf: float = 0.62
    min_sharpness_laplacian: float = 45.0
    min_mean_luma: float = 52.0
    max_mean_luma: float = 220.0
    min_contrast_std: float = 24.0
    max_roll_deg: float = 18.0
    max_yaw_asym: float = 0.36
    redundant_cosine_thresh: float = 0.90


DEFAULT_QUALITY_CONFIG = EnrollmentQualityConfig()


@dataclass(frozen=True)
class EnrollmentQualityReport:
    status: str  # "good" | "warning"
    headline: str
    feedback: list[str]
    warnings: list[str]
    quality_score: float  # 0.0 .. 1.0 lightweight composite for ranking/telemetry
    is_redundant: bool
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "headline": self.headline,
            "feedback": list(self.feedback),
            "warnings": list(self.warnings),
            "quality_score": round(float(self.quality_score), 4),
            "is_redundant": bool(self.is_redundant),
            "metrics": dict(self.metrics),
        }


def estimate_five_point_pose(landmarks: np.ndarray) -> tuple[float, float]:
    """Estimate head roll (degrees) and yaw asymmetry proxy [0..1] from 5 SCRFD landmarks.

    Landmarks order: [left_eye, right_eye, nose, left_mouth, right_mouth].
    """
    kps = np.asarray(landmarks, dtype=np.float64)
    if kps.shape != (5, 2) or not np.all(np.isfinite(kps)):
        return 0.0, 0.0
    le, re, nose = kps[0], kps[1], kps[2]
    dx = float(re[0] - le[0])
    dy = float(re[1] - le[1])
    roll_deg = float(math.degrees(math.atan2(dy, max(abs(dx), 1e-6)))) if abs(dx) > 1e-6 else 0.0
    if dx < 0:
        roll_deg = float(math.degrees(math.atan2(dy, dx)))
    # Project nose along eye axis for roll-invariant horizontal asymmetry
    eye_vec = re - le
    eye_dist = float(np.linalg.norm(eye_vec))
    if eye_dist <= 1e-6:
        return roll_deg, 0.0
    eye_unit = eye_vec / eye_dist
    proj = float(np.dot(nose - le, eye_unit))
    d_left = abs(proj)
    d_right = abs(eye_dist - proj)
    yaw_asym = abs(d_left - d_right) / max(d_left + d_right, 1e-6)
    return roll_deg, float(min(1.0, max(0.0, yaw_asym)))


def compute_sharpness_and_lighting(
    bgr_image: np.ndarray,
    bbox: np.ndarray,
    aligned_crop_112: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute Laplacian sharpness variance, mean face luminance, and luminance contrast std."""
    if aligned_crop_112 is not None and aligned_crop_112.size > 0:
        gray_crop = (
            cv2.cvtColor(aligned_crop_112, cv2.COLOR_BGR2GRAY)
            if aligned_crop_112.ndim == 3
            else aligned_crop_112
        )
    else:
        H, W = bgr_image.shape[:2]
        x1 = max(0, min(W - 1, int(round(float(bbox[0])))))
        y1 = max(0, min(H - 1, int(round(float(bbox[1])))))
        x2 = max(x1 + 1, min(W, int(round(float(bbox[2])))))
        y2 = max(y1 + 1, min(H, int(round(float(bbox[3])))))
        roi = bgr_image[y1:y2, x1:x2]
        gray_raw = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        gray_crop = cv2.resize(gray_raw, (112, 112), interpolation=cv2.INTER_AREA)

    lap = cv2.Laplacian(gray_crop, cv2.CV_64F)
    sharpness = float(lap.var())
    mean_luma = float(np.mean(gray_crop))
    contrast_std = float(np.std(gray_crop))
    return sharpness, mean_luma, contrast_std


def assess_enrollment_sample(
    bgr_image: np.ndarray,
    detection: Detection,
    aligned_crop_112: np.ndarray,
    embedding: np.ndarray | None = None,
    *,
    existing_embeddings: Sequence[np.ndarray] = (),
    config: EnrollmentQualityConfig = DEFAULT_QUALITY_CONFIG,
) -> EnrollmentQualityReport:
    """Assess face sample quality & diversity with human-understandable guidance."""
    t0 = time.perf_counter()

    bw = float(detection.bbox[2] - detection.bbox[0])
    bh = float(detection.bbox[3] - detection.bbox[1])
    face_min_px = min(bw, bh)
    det_score = float(detection.score)

    sharpness, mean_luma, contrast_std = compute_sharpness_and_lighting(
        bgr_image, detection.bbox, aligned_crop_112
    )
    roll_deg, yaw_asym = estimate_five_point_pose(detection.landmarks)

    max_cos: float | None = None
    if embedding is not None and existing_embeddings:
        u = l2_normalize(embedding)
        sims = [float(np.dot(u, l2_normalize(e))) for e in existing_embeddings]
        if sims:
            max_cos = max(sims)

    warnings: list[str] = []
    feedback: list[str] = []

    if face_min_px < config.min_good_face_px:
        warnings.append("small_face")
        feedback.append("Move closer")
    if mean_luma < config.min_mean_luma:
        warnings.append("poor_lighting_dark")
        feedback.append("Improve lighting (face is dim)")
    elif mean_luma > config.max_mean_luma:
        warnings.append("poor_lighting_bright")
        feedback.append("Improve lighting (overexposed)")
    elif contrast_std < config.min_contrast_std:
        warnings.append("low_contrast")
        feedback.append("Improve lighting (low contrast)")

    if sharpness < config.min_sharpness_laplacian:
        warnings.append("blurry")
        feedback.append("Face too blurry — hold still")
    if det_score < config.min_good_det_conf:
        warnings.append("low_confidence")
        feedback.append("Hold still")

    if abs(roll_deg) > config.max_roll_deg or yaw_asym > config.max_yaw_asym:
        warnings.append("angled_pose")
        feedback.append("Try a more frontal angle")

    is_redundant = bool(max_cos is not None and max_cos >= config.redundant_cosine_thresh)
    if is_redundant:
        warnings.append("redundant_sample")
        feedback.append("Similar sample already registered — try a different angle")

    # Lightweight normalized composite score in [0, 1] for deterministic ranking
    s_size = min(1.0, max(0.0, (face_min_px - 24.0) / max(1.0, config.min_good_face_px * 1.5 - 24.0)))
    s_conf = min(1.0, max(0.0, (det_score - 0.35) / 0.55))
    s_sharp = min(1.0, max(0.0, sharpness / (config.min_sharpness_laplacian * 2.5)))
    luma_dist = abs(mean_luma - 130.0) / 110.0
    s_light = min(1.0, max(0.0, 1.0 - luma_dist)) * min(1.0, contrast_std / 42.0)
    s_pose = min(1.0, max(0.0, 1.0 - 0.65 * (yaw_asym / 0.55) - 0.35 * (abs(roll_deg) / 30.0)))
    quality_score = float(0.24 * s_size + 0.20 * s_conf + 0.24 * s_sharp + 0.16 * s_light + 0.16 * s_pose)

    if not warnings:
        status = "good"
        if max_cos is not None and max_cos < config.redundant_cosine_thresh:
            headline = "Good sample — adds helpful variety"
        else:
            headline = "Good sample"
        feedback = [headline]
    else:
        status = "warning"
        # Pick the most actionable primary headline
        if is_redundant and len(warnings) == 1:
            headline = "Similar sample already registered — try a different angle"
        elif "small_face" in warnings:
            headline = "Move closer"
        elif "poor_lighting_dark" in warnings or "poor_lighting_bright" in warnings or "low_contrast" in warnings:
            headline = "Improve lighting"
        elif "blurry" in warnings:
            headline = "Face too blurry"
        elif "low_confidence" in warnings:
            headline = "Hold still"
        elif "angled_pose" in warnings:
            headline = "Try a different angle"
        else:
            headline = feedback[0]

    assess_ms = (time.perf_counter() - t0) * 1000.0
    return EnrollmentQualityReport(
        status=status,
        headline=headline,
        feedback=feedback,
        warnings=warnings,
        quality_score=quality_score,
        is_redundant=is_redundant,
        metrics={
            "face_min_px": round(face_min_px, 1),
            "det_score": round(det_score, 4),
            "sharpness_laplacian": round(sharpness, 1),
            "mean_luma": round(mean_luma, 1),
            "contrast_std": round(contrast_std, 1),
            "pose_roll_deg": round(roll_deg, 1),
            "pose_yaw_asym": round(yaw_asym, 3),
            "max_existing_cosine": round(max_cos, 4) if max_cos is not None else None,
            "assess_ms": round(assess_ms, 3),
        },
    )


def select_quality_diverse_samples(
    candidates: Sequence[tuple[EnrollmentQualityReport, np.ndarray]],
    k: int,
    *,
    redundant_cosine_thresh: float = 0.90,
    diversity_weight: float = 0.35,
) -> tuple[list[int], dict[str, int]]:
    """Greedily select k high-quality, non-redundant enrollment samples from a candidate pool.

    Completely independent of evaluation queries: uses only candidate CV quality and
    pairwise normalized embedding diversity. Falls back gracefully if fewer than k
    non-redundant candidates exist so enrollment always succeeds.
    """
    n = len(candidates)
    k_eff = min(max(1, int(k)), n)
    if n == 0:
        return [], {"skipped_low_quality": 0, "skipped_redundant": 0}

    unit_embs = [l2_normalize(emb) for _, emb in candidates]
    selected: list[int] = []
    skipped_redundant = 0
    skipped_low_quality = 0

    # Pick highest-quality anchor sample first
    first_idx = max(range(n), key=lambda i: candidates[i][0].quality_score)
    selected.append(first_idx)

    while len(selected) < k_eff:
        best_idx: int | None = None
        best_val = -1e9
        best_fallback_idx: int | None = None
        best_fallback_val = -1e9

        for i in range(n):
            if i in selected:
                continue
            q = candidates[i][0].quality_score
            max_sim = max(float(np.dot(unit_embs[i], unit_embs[j])) for j in selected)
            # Diversity-adjusted utility favors sharp, well-lit samples with distinct viewpoints
            util = q - diversity_weight * max(0.0, max_sim - 0.55)
            if util > best_fallback_val:
                best_fallback_val = util
                best_fallback_idx = i
            if max_sim >= redundant_cosine_thresh:
                continue
            if util > best_val:
                best_val = util
                best_idx = i

        if best_idx is not None:
            selected.append(best_idx)
        elif best_fallback_idx is not None:
            selected.append(best_fallback_idx)
        else:
            break

    # Count candidates that were low-quality or redundant relative to the selected set
    sel_set = set(selected)
    for i in range(n):
        if i in sel_set:
            continue
        rep = candidates[i][0]
        max_sim = max(float(np.dot(unit_embs[i], unit_embs[j])) for j in selected)
        if max_sim >= redundant_cosine_thresh:
            skipped_redundant += 1
        elif rep.status == "warning":
            skipped_low_quality += 1

    return selected, {
        "skipped_low_quality": skipped_low_quality,
        "skipped_redundant": skipped_redundant,
    }


def _describe_quality_strengths(rep: EnrollmentQualityReport) -> str:
    m = rep.metrics
    tags: list[str] = []
    if float(m.get("sharpness_laplacian", 0.0)) >= DEFAULT_QUALITY_CONFIG.min_sharpness_laplacian * 1.4:
        tags.append("sharp")
    luma = float(m.get("mean_luma", 0.0))
    contrast = float(m.get("contrast_std", 0.0))
    if (
        DEFAULT_QUALITY_CONFIG.min_mean_luma <= luma <= DEFAULT_QUALITY_CONFIG.max_mean_luma
        and contrast >= DEFAULT_QUALITY_CONFIG.min_contrast_std
    ):
        tags.append("well-lit")
    if (
        abs(float(m.get("pose_roll_deg", 0.0))) <= 12.0
        and float(m.get("pose_yaw_asym", 0.0)) <= 0.25
    ):
        tags.append("frontal")
    if float(m.get("face_min_px", 0.0)) >= DEFAULT_QUALITY_CONFIG.min_good_face_px * 1.25:
        tags.append("clear size")
    return ", ".join(tags[:3]) if tags else "balanced quality"


def select_and_explain_samples(
    candidates: Sequence[tuple[EnrollmentQualityReport, np.ndarray]],
    k: int = 3,
    *,
    redundant_cosine_thresh: float = 0.90,
    diversity_weight: float = 0.35,
) -> tuple[list[int], list[dict[str, Any]], dict[str, int]]:
    """Run select_quality_diverse_samples() and produce operator-facing explanations per candidate."""
    selected, stats = select_quality_diverse_samples(
        candidates,
        k=k,
        redundant_cosine_thresh=redundant_cosine_thresh,
        diversity_weight=diversity_weight,
    )
    if not candidates:
        return [], [], stats

    unit_embs = [l2_normalize(emb) for _, emb in candidates]
    rank_map = {idx: rank for rank, idx in enumerate(selected, start=1)}

    decisions: list[dict[str, Any]] = []
    for i, (rep, _emb) in enumerate(candidates):
        rank = rank_map.get(i)
        is_sel = rank is not None
        strengths = _describe_quality_strengths(rep)
        if is_sel:
            prior = [j for j in selected if rank_map[j] < rank]
            max_sim = (
                max(float(np.dot(unit_embs[i], unit_embs[j])) for j in prior)
                if prior
                else None
            )
            if rank == 1:
                reason = f"Highest-quality anchor ({strengths})"
            elif max_sim is not None and max_sim < 0.82:
                reason = f"High utility + distinct angle ({strengths}; cos {max_sim:.2f})"
            elif max_sim is not None:
                reason = f"Strong quality + viewpoint variety ({strengths}; cos {max_sim:.2f})"
            else:
                reason = f"Selected ({strengths})"
        else:
            max_sim = max(float(np.dot(unit_embs[i], unit_embs[j])) for j in selected)
            if max_sim >= redundant_cosine_thresh:
                reason = f"Near-duplicate of selected sample (cos {max_sim:.2f})"
            elif rep.status == "warning":
                reason = f"Lower quality — {rep.headline.lower()}"
            else:
                reason = f"Lower combined quality + diversity rank (cos {max_sim:.2f})"

        decisions.append(
            {
                "index": i,
                "selected": is_sel,
                "rank": rank,
                "quality_score": round(float(rep.quality_score), 4),
                "headline": rep.headline,
                "status": rep.status,
                "reason": reason,
                "max_similarity_to_selected": round(max_sim, 4) if max_sim is not None else None,
            }
        )

    return selected, decisions, stats
