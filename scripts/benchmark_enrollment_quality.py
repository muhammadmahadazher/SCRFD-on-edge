#!/usr/bin/env python3
"""Phase 2 Benchmark: Strengthened 5-Baseline Quality- and Diversity-Aware Enrollment Ablation.

Compares FIVE equal-budget (K=3) enrollment strategies from IDENTICAL candidate pools
(strictly independent of held-out evaluation queries) at fixed cosine threshold 0.45:

  A — First three valid photographs (indices [0, 1, 2], unguided initial burst)
  B — Three uniformly random photographs (100 deterministic seeded trials; mean, std, 95% empirical interval)
  C — Three evenly spaced photographs across the candidate pool
  D — Three highest-quality photographs WITHOUT diversity scoring (pure CV quality_score)
  E — Combined quality + embedding-diversity selection (select_quality_diverse_samples)

Evaluated on TWO candidate-pool conditions using the exact same 7 visually verified distinct
enrolled identities, 3 distinct unenrolled identities, and identical held-out evaluation queries:
  1. mixed_quality_stress: controlled stress test with synthetic blur/dimming on early frames
  2. unmodified_frames:    original unmodified source video frames (no synthetic blur/dimming)

Identity Audit Note:
  Manual visual and embedding inspection of the initial PR #11 pilot revealed that Intel's
  `head-pose-face-detection-male.mp4` (`HeadPose_Male`) and `face-demographics-walking*.mp4`
  (`Walker_A`) depict the SAME actor (without vs. with glasses; clean cross-clip ArcFace
  cosine = 0.6921). That duplicate identity label accounted for 44/44 (100%) of the original
  wrong identifications under unguided enrollment. In this verified benchmark, `HeadPose_Male`
  is replaced by the visually distinct `FourP_Left` identity so all 7 enrolled and 3 unenrolled
  identities are confirmed distinct (all cross-identity clean cosines < 0.35).
"""

from __future__ import annotations

import argparse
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
from scrfd_edge.decoder import Detection, decode_scrfd_outputs  # noqa: E402
from scrfd_edge.embedder import ArcFaceOnnxEmbedder  # noqa: E402
from scrfd_edge.enrollment_quality import (  # noqa: E402
    EnrollmentQualityReport,
    assess_enrollment_sample,
    select_quality_diverse_samples,
)
from scrfd_edge.gallery import FaissFaceGallery  # noqa: E402
from scrfd_edge.preprocess import preprocess_image_nchw, remap_detections  # noqa: E402


def detect_best_face(
    det_backend: OnnxCpuBackend,
    bgr: np.ndarray,
    *,
    conf_thresh: float = 0.45,
    x_range: tuple[float, float] | None = None,
) -> Detection | None:
    nchw, lb = preprocess_image_nchw(bgr, (640, 384))
    raw = det_backend.infer_raw(np.empty((0, 0, 3), dtype=np.uint8), nchw)
    dets = remap_detections(
        decode_scrfd_outputs(raw, (640, 384), conf_threshold=conf_thresh, nms_threshold=0.40),
        lb,
    )
    if x_range is not None:
        dets = [d for d in dets if x_range[0] <= 0.5 * (d.bbox[0] + d.bbox[2]) <= x_range[1]]
    dets = [d for d in dets if min(float(d.bbox[2] - d.bbox[0]), float(d.bbox[3] - d.bbox[1])) >= 24.0]
    if not dets:
        return None
    return max(dets, key=lambda d: float(d.score))


def read_frames_sequential_720(vid_path: Path, target_indices: list[int]) -> dict[int, np.ndarray]:
    """Read requested frame indices in a single linear pass (avoids slow VP9/H.264 random seeks)."""
    if not target_indices:
        return {}
    needed = set(int(i) for i in target_indices)
    max_idx = max(needed)
    cap = cv2.VideoCapture(str(vid_path))
    out: dict[int, np.ndarray] = {}
    cur = 0
    while cur <= max_idx:
        if cur in needed:
            ok, f = cap.read()
            if not ok:
                break
            if f.shape[1] != 1280 or f.shape[0] != 720:
                f = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_LINEAR)
            out[cur] = f
        else:
            ok = cap.grab()
            if not ok:
                break
        cur += 1
    cap.release()
    return out


def extract_pool_candidates_from_frames(
    det_backend: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    frames_map: dict[int, np.ndarray],
    frame_specs: list[tuple[int, str]],
    *,
    x_range: tuple[float, float] | None = None,
    apply_degradations: bool = True,
) -> list[tuple[EnrollmentQualityReport, np.ndarray]]:
    pool: list[tuple[EnrollmentQualityReport, np.ndarray]] = []
    for fidx, degrade in frame_specs:
        f = frames_map.get(fidx)
        if f is None:
            continue
        f = f.copy()
        if apply_degradations:
            if degrade == "blur":
                f = cv2.GaussianBlur(f, (9, 9), 0)
            elif degrade == "dim":
                f = np.clip(f.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
        det = detect_best_face(det_backend, f, conf_thresh=0.40, x_range=x_range)
        if det is None:
            continue
        crop, _ = align_face(f, det.landmarks, image_size=112)
        emb = embedder.embed(crop)
        rep = assess_enrollment_sample(f, det, crop, emb)
        pool.append((rep, emb))
    return pool


def extract_eval_queries_from_frames(
    det_backend: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    frames_map: dict[int, np.ndarray],
    frame_indices: list[int],
    *,
    x_range: tuple[float, float] | None = None,
    dim_gain: float | None = None,
) -> list[np.ndarray]:
    embs: list[np.ndarray] = []
    for fidx in frame_indices:
        f = frames_map.get(fidx)
        if f is None:
            continue
        if dim_gain is not None:
            f = np.clip(f.astype(np.float32) * dim_gain, 0, 255).astype(np.uint8)
        det = detect_best_face(det_backend, f, conf_thresh=0.45, x_range=x_range)
        if det is None:
            continue
        crop, _ = align_face(f, det.landmarks, image_size=112)
        embs.append(embedder.embed(crop))
    return embs


def evenly_spaced_indices(n: int, k: int = 3) -> list[int]:
    if n <= k:
        return list(range(n))
    idxs = [int(round(v)) for v in np.linspace(0, n - 1, k)]
    # Ensure strict uniqueness if n is tiny
    seen: list[int] = []
    for x in idxs:
        if x not in seen:
            seen.append(x)
    for x in range(n):
        if len(seen) >= k:
            break
        if x not in seen:
            seen.append(x)
    return seen[:k]


def quality_only_indices(pool: list[tuple[EnrollmentQualityReport, np.ndarray]], k: int = 3) -> list[int]:
    ranked = sorted(range(len(pool)), key=lambda i: pool[i][0].quality_score, reverse=True)
    return ranked[: min(k, len(pool))]


def evaluate_gallery(
    gal: FaissFaceGallery,
    enrolled_queries: dict[str, list[np.ndarray]],
    unenrolled_queries: dict[str, list[np.ndarray]],
    *,
    threshold: float = 0.45,
) -> dict[str, Any]:
    enr_total = 0
    enr_correct = 0
    enr_wrong = 0
    enr_unknown = 0
    per_id: dict[str, dict[str, Any]] = {}

    for name, q_list in enrolled_queries.items():
        c = w = u = 0
        wrong_targets: dict[str, int] = {}
        for emb in q_list:
            m = gal.query(emb, threshold=threshold)
            if m.outcome == "match":
                if m.label == name:
                    c += 1
                else:
                    w += 1
                    wrong_targets[m.label] = wrong_targets.get(m.label, 0) + 1
            else:
                u += 1
        n = len(q_list)
        enr_total += n
        enr_correct += c
        enr_wrong += w
        enr_unknown += u
        per_id[name] = {
            "queries": n,
            "correct": c,
            "correct_rate": round(c / max(1, n), 4),
            "unknown": u,
            "wrong_name": w,
            "wrong_targets": wrong_targets,
        }

    un_total = 0
    un_rejected = 0
    un_false = 0
    per_unenrolled: dict[str, dict[str, Any]] = {}
    for uname, q_list in unenrolled_queries.items():
        rej = fa = 0
        for emb in q_list:
            m = gal.query(emb, threshold=threshold)
            if m.outcome == "match":
                fa += 1
            else:
                rej += 1
        n = len(q_list)
        un_total += n
        un_rejected += rej
        un_false += fa
        per_unenrolled[uname] = {
            "queries": n,
            "rejected": rej,
            "false_accepts": fa,
            "rejection_rate": round(rej / max(1, n), 4),
        }

    macro_acc = float(np.mean([v["correct_rate"] for v in per_id.values()])) if per_id else 0.0
    return {
        "gallery_size": gal.size,
        "enrolled_queries": enr_total,
        "enrolled_correct": enr_correct,
        "correct_id_rate": round(enr_correct / max(1, enr_total), 4),
        "macro_avg_accuracy": round(macro_acc, 4),
        "enrolled_wrong_name": enr_wrong,
        "enrolled_unknown": enr_unknown,
        "enrolled_unknown_rate": round(enr_unknown / max(1, enr_total), 4),
        "unenrolled_queries": un_total,
        "unenrolled_false_accepts": un_false,
        "unenrolled_rejected": un_rejected,
        "unenrolled_rejection_rate": round(un_rejected / max(1, un_total), 4),
        "per_identity": per_id,
        "per_unenrolled": per_unenrolled,
    }


def evaluate_pool_condition(
    condition_name: str,
    pools: dict[str, list[tuple[EnrollmentQualityReport, np.ndarray]]],
    enrolled_queries: dict[str, list[np.ndarray]],
    unenrolled_queries: dict[str, list[np.ndarray]],
    *,
    k: int = 3,
    random_trials: int = 100,
    threshold: float = 0.45,
) -> dict[str, Any]:
    names = list(pools.keys())

    def build_and_eval(indices_by_id: dict[str, list[int]]) -> dict[str, Any]:
        gal = FaissFaceGallery()
        for nm in names:
            for idx in indices_by_id[nm]:
                gal.add(nm, pools[nm][idx][1])
        return evaluate_gallery(gal, enrolled_queries, unenrolled_queries, threshold=threshold)

    # A: First 3 valid photographs
    idx_A = {nm: list(range(min(k, len(pools[nm])))) for nm in names}
    res_A = build_and_eval(idx_A)

    # B: Uniformly random 3 photographs across 100 deterministic seeded trials
    trial_micro: list[float] = []
    trial_macro: list[float] = []
    trial_wrong: list[int] = []
    trial_unk: list[int] = []
    trial_un_fa: list[int] = []
    trial_un_rej: list[float] = []
    per_id_trial_rates: dict[str, list[float]] = {nm: [] for nm in names}

    for seed in range(random_trials):
        rng = np.random.default_rng(seed)
        idx_R: dict[str, list[int]] = {}
        for nm in names:
            n_p = len(pools[nm])
            idx_R[nm] = sorted(int(x) for x in rng.choice(n_p, size=min(k, n_p), replace=False))
        r = build_and_eval(idx_R)
        trial_micro.append(float(r["correct_id_rate"]))
        trial_macro.append(float(r["macro_avg_accuracy"]))
        trial_wrong.append(int(r["enrolled_wrong_name"]))
        trial_unk.append(int(r["enrolled_unknown"]))
        trial_un_fa.append(int(r["unenrolled_false_accepts"]))
        trial_un_rej.append(float(r["unenrolled_rejection_rate"]))
        for nm in names:
            per_id_trial_rates[nm].append(float(r["per_identity"][nm]["correct_rate"]))

    res_B = {
        "trials": random_trials,
        "gallery_size": sum(min(k, len(pools[nm])) for nm in names),
        "enrolled_queries": res_A["enrolled_queries"],
        "correct_id_rate": round(float(np.mean(trial_micro)), 4),
        "correct_id_rate_std": round(float(np.std(trial_micro, ddof=1)), 4),
        "correct_id_rate_ci95": [
            round(float(np.percentile(trial_micro, 2.5)), 4),
            round(float(np.percentile(trial_micro, 97.5)), 4),
        ],
        "macro_avg_accuracy": round(float(np.mean(trial_macro)), 4),
        "macro_avg_accuracy_std": round(float(np.std(trial_macro, ddof=1)), 4),
        "macro_avg_accuracy_ci95": [
            round(float(np.percentile(trial_macro, 2.5)), 4),
            round(float(np.percentile(trial_macro, 97.5)), 4),
        ],
        "enrolled_wrong_name_mean": round(float(np.mean(trial_wrong)), 2),
        "enrolled_wrong_name_ci95": [
            round(float(np.percentile(trial_wrong, 2.5)), 2),
            round(float(np.percentile(trial_wrong, 97.5)), 2),
        ],
        "enrolled_unknown_mean": round(float(np.mean(trial_unk)), 2),
        "unenrolled_queries": res_A["unenrolled_queries"],
        "unenrolled_false_accepts_mean": round(float(np.mean(trial_un_fa)), 2),
        "unenrolled_rejection_rate": round(float(np.mean(trial_un_rej)), 4),
        "per_identity_mean_rate": {nm: round(float(np.mean(v)), 4) for nm, v in per_id_trial_rates.items()},
        "per_identity_std_rate": {nm: round(float(np.std(v, ddof=1)), 4) for nm, v in per_id_trial_rates.items()},
    }

    # C: Evenly spaced 3 photographs
    idx_C = {nm: evenly_spaced_indices(len(pools[nm]), k=k) for nm in names}
    res_C = build_and_eval(idx_C)

    # D: Top-3 highest-quality photographs WITHOUT diversity scoring
    idx_D = {nm: quality_only_indices(pools[nm], k=k) for nm in names}
    res_D = build_and_eval(idx_D)

    # E: Combined quality + embedding-diversity selection (select_quality_diverse_samples)
    idx_E: dict[str, list[int]] = {}
    sel_stats_E: dict[str, Any] = {}
    skipped_low_q = 0
    skipped_red = 0
    for nm in names:
        t0 = time.perf_counter()
        sel_idxs, st = select_quality_diverse_samples(pools[nm], k=k)
        sel_ms = (time.perf_counter() - t0) * 1000.0
        idx_E[nm] = sel_idxs
        skipped_low_q += st["skipped_low_quality"]
        skipped_red += st["skipped_redundant"]
        sel_stats_E[nm] = {
            "pool_size": len(pools[nm]),
            "A_indices": idx_A[nm],
            "C_indices": idx_C[nm],
            "D_indices": idx_D[nm],
            "E_indices": sel_idxs,
            "select_ms": round(sel_ms, 3),
            **st,
        }
    res_E = build_and_eval(idx_E)

    # Summarize pool quality stats
    total_cands = sum(len(p) for p in pools.values())
    warn_cands = sum(1 for p in pools.values() for rep, _ in p if rep.status == "warning")
    assess_ms = [float(rep.metrics["assess_ms"]) for p in pools.values() for rep, _ in p]

    return {
        "condition": condition_name,
        "pool_summary": {
            "total_candidates": total_cands,
            "warning_candidates_flagged": warn_cands,
            "E_skipped_low_quality": skipped_low_q,
            "E_skipped_redundant": skipped_red,
            "assess_overhead_median_ms": round(float(np.median(assess_ms)), 3) if assess_ms else 0.0,
            "assess_overhead_p95_ms": round(float(np.percentile(assess_ms, 95)), 3) if assess_ms else 0.0,
        },
        "strategies": {
            "A_first_3": res_A,
            "B_random_3_100trials": res_B,
            "C_evenly_spaced_3": res_C,
            "D_quality_only_3": res_D,
            "E_quality_diverse_3": res_E,
        },
        "selection_details": sel_stats_E,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Strengthened 5-Baseline Enrollment Benchmark")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path(os.environ.get("SCRFD_DATASETS_DIR", "datasets")),
        help="Root directory containing intel_sample_videos/ and derf_720p/ (or set SCRFD_DATASETS_DIR).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("SCRFD_MODELS_DIR", "models")),
        help="Directory containing SCRFD and ArcFace ONNX models (or set SCRFD_MODELS_DIR).",
    )
    parser.add_argument("--random-trials", type=int, default=100, help="Deterministic seeded random trials.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/enrollment_quality_results.json"),
        help="Output JSON path for benchmark metrics (default: results/enrollment_quality_results.json).",
    )
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    intel = args.datasets_dir / "intel_sample_videos"
    derf = args.datasets_dir / "derf_720p"

    det_500m = OnnxCpuBackend(args.models_dir / "scrfd_500m_bnkps_640x384.onnx", intra_op_num_threads=6, allow_spinning=False)
    embedder = ArcFaceOnnxEmbedder(args.models_dir / "w600k_mbf.onnx", intra_op_num_threads=4, allow_spinning=False)

    # 7 visually verified DISTINCT enrolled identities (HeadPose_Male removed because it is the same
    # physical Intel actor as Walker_A; replaced with distinct FourP_Left).
    enrolled_specs = [
        {
            "name": "HeadPose_Female",
            "pool_vid": intel / "head-pose-face-detection-female.mp4",
            "pool_frames": [(15, "blur"), (16, "none"), (17, "none"), (18, "dim"), (45, "none"), (90, "none"), (150, "none"), (210, "none"), (280, "none"), (340, "none")],
            "pool_x": None,
            "eval_vid": intel / "head-pose-face-detection-female.mp4",
            "eval_frames": list(range(450, 1450, 12)),
            "eval_x": None,
        },
        {
            "name": "FourP_Left",
            "pool_vid": derf / "FourPeople_1280x720_60.webm",
            "pool_frames": [(5, "dim"), (7, "none"), (8, "none"), (9, "blur"), (30, "none"), (65, "none"), (105, "none"), (145, "none"), (185, "none"), (220, "none")],
            "pool_x": (0, 480),
            "eval_vid": derf / "FourPeople_1280x720_60.webm",
            "eval_frames": list(range(260, 590, 8)),
            "eval_x": (0, 480),
        },
        {
            "name": "Walker_A",
            "pool_vid": intel / "face-demographics-walking.mp4",
            "pool_frames": [(48, "blur"), (50, "none"), (51, "none"), (52, "dim"), (60, "none"), (70, "none"), (82, "none"), (95, "none"), (108, "none"), (118, "none")],
            "pool_x": None,
            "eval_vid": intel / "face-demographics-walking-and-pause.mp4",
            "eval_frames": list(range(70, 210, 4)),
            "eval_x": None,
        },
        {
            "name": "Walker_D",
            "pool_vid": intel / "face-demographics-walking.mp4",
            "pool_frames": [(635, "dim"), (638, "none"), (639, "none"), (640, "blur"), (650, "none"), (660, "none"), (670, "none"), (682, "none"), (692, "none"), (705, "none")],
            "pool_x": None,
            "eval_vid": intel / "face-demographics-walking-and-pause.mp4",
            "eval_frames": list(range(920, 1060, 4)),
            "eval_x": None,
        },
        {
            "name": "Daniel",
            "pool_vid": derf / "vidyo4_720p_60fps.webm",
            "pool_frames": [(10, "blur"), (12, "none"), (13, "none"), (14, "dim"), (40, "none"), (100, "none"), (180, "none"), (260, "none"), (360, "none"), (460, "none")],
            "pool_x": None,
            "eval_vid": derf / "vidyo1_720p_60fps.webm",
            "eval_frames": list(range(0, 560, 10)),
            "eval_x": (0, 450),
        },
        {
            "name": "Kristen",
            "pool_vid": derf / "KristenAndSara_1280x720_60.webm",
            "pool_frames": [(5, "dim"), (7, "none"), (8, "none"), (9, "blur"), (30, "none"), (65, "none"), (105, "none"), (145, "none"), (185, "none"), (220, "none")],
            "pool_x": (0, 640),
            "eval_vid": derf / "KristenAndSara_1280x720_60.webm",
            "eval_frames": list(range(260, 590, 8)),
            "eval_x": (0, 640),
        },
        {
            "name": "Driver_1",
            "pool_vid": intel / "driver-action-recognition.mp4",
            "pool_frames": [(10, "blur"), (12, "none"), (13, "none"), (14, "dim"), (45, "none"), (90, "none"), (140, "none"), (200, "none"), (260, "none"), (320, "none")],
            "pool_x": None,
            "eval_vid": intel / "driver-action-recognition.mp4",
            "eval_frames": list(range(400, 1600, 20)),
            "eval_x": None,
        },
    ]

    unenrolled_specs = [
        ("Johnny", derf / "Johnny_1280x720_60.webm", list(range(20, 560, 10)), (380, 760)),
        ("Sara", derf / "KristenAndSara_1280x720_60.webm", list(range(260, 590, 8)), (750, 1280)),
        ("Vidyo1_Right", derf / "vidyo1_720p_60fps.webm", list(range(0, 560, 10)), (650, 1280)),
    ]

    # Single sequential decode per video path (fast linear pass)
    needed_by_vid: dict[Path, set[int]] = {}
    for sp in enrolled_specs:
        needed_by_vid.setdefault(sp["pool_vid"], set()).update(fi for fi, _ in sp["pool_frames"])
        needed_by_vid.setdefault(sp["eval_vid"], set()).update(sp["eval_frames"])
    for _un, upath, uframes, _ux in unenrolled_specs:
        needed_by_vid.setdefault(upath, set()).update(uframes)

    print(f"[Phase 2] Linearly reading frames from {len(needed_by_vid)} source videos...")
    video_frames_cache: dict[Path, dict[int, np.ndarray]] = {}
    for vpath, fset in needed_by_vid.items():
        video_frames_cache[vpath] = read_frames_sequential_720(vpath, sorted(fset))

    print("[Phase 2] Extracting cached embeddings for BOTH candidate pools + held-out queries...")
    pools_mixed: dict[str, list[tuple[EnrollmentQualityReport, np.ndarray]]] = {}
    pools_unmod: dict[str, list[tuple[EnrollmentQualityReport, np.ndarray]]] = {}
    enrolled_queries: dict[str, list[np.ndarray]] = {}

    for sp in enrolled_specs:
        nm = sp["name"]
        pfm = video_frames_cache[sp["pool_vid"]]
        pools_mixed[nm] = extract_pool_candidates_from_frames(
            det_500m, embedder, pfm, sp["pool_frames"], x_range=sp["pool_x"], apply_degradations=True
        )
        pools_unmod[nm] = extract_pool_candidates_from_frames(
            det_500m, embedder, pfm, sp["pool_frames"], x_range=sp["pool_x"], apply_degradations=False
        )
        assert len(pools_mixed[nm]) >= 3 and len(pools_unmod[nm]) >= 3

        efm = video_frames_cache[sp["eval_vid"]]
        q_clean = extract_eval_queries_from_frames(det_500m, embedder, efm, sp["eval_frames"], x_range=sp["eval_x"])
        q_dim = extract_eval_queries_from_frames(
            det_500m, embedder, efm, sp["eval_frames"][::3], x_range=sp["eval_x"], dim_gain=0.35
        )
        enrolled_queries[nm] = q_clean + q_dim

    unenrolled_queries: dict[str, list[np.ndarray]] = {}
    for uname, upath, uframes, ux in unenrolled_specs:
        unenrolled_queries[uname] = extract_eval_queries_from_frames(
            det_500m, embedder, video_frames_cache[upath], uframes, x_range=ux
        )

    det_500m.close()

    print(f"[Phase 2] Evaluating 5 strategies (A–E, K=3, {args.random_trials} random trials) on BOTH pools...")
    cond_mixed = evaluate_pool_condition(
        "mixed_quality_stress",
        pools_mixed,
        enrolled_queries,
        unenrolled_queries,
        k=3,
        random_trials=args.random_trials,
        threshold=0.45,
    )
    cond_unmod = evaluate_pool_condition(
        "unmodified_frames",
        pools_unmod,
        enrolled_queries,
        unenrolled_queries,
        k=3,
        random_trials=args.random_trials,
        threshold=0.45,
    )

    results = {
        "metadata": {
            "match_threshold": 0.45,
            "gallery_samples_per_identity": 3,
            "enrolled_identities": len(enrolled_specs),
            "enrolled_names": [sp["name"] for sp in enrolled_specs],
            "unenrolled_identities": len(unenrolled_specs),
            "unenrolled_names": [u[0] for u in unenrolled_specs],
            "enrolled_queries_total": sum(len(v) for v in enrolled_queries.values()),
            "unenrolled_queries_total": sum(len(v) for v in unenrolled_queries.values()),
            "random_trials": args.random_trials,
            "identity_audit_note": (
                "Manual visual + embedding audit confirmed Intel HeadPose_Male and Walker_A are the same actor "
                "(without vs. with glasses; clean cross-clip ArcFace cosine = 0.6921), accounting for 44/44 of "
                "the original wrong IDs. Replaced duplicate HeadPose_Male with distinct FourP_Left; all 10 "
                "identities verified distinct (cross-identity clean cosines < 0.35)."
            ),
        },
        "conditions": {
            "mixed_quality_stress": cond_mixed,
            "unmodified_frames": cond_unmod,
        },
    }

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for cname, cres in results["conditions"].items():
        print(f"\n=== CONDITION: {cname} (pool_cands={cres['pool_summary']['total_candidates']}, warn={cres['pool_summary']['warning_candidates_flagged']}) ===")
        for skey, sv in cres["strategies"].items():
            if skey == "B_random_3_100trials":
                print(
                    f"  {skey:22s}: micro={sv['correct_id_rate']*100:5.2f}% ± {sv['correct_id_rate_std']*100:4.2f}% "
                    f"(95% [{sv['correct_id_rate_ci95'][0]*100:5.2f}%, {sv['correct_id_rate_ci95'][1]*100:5.2f}%]) "
                    f"macro={sv['macro_avg_accuracy']*100:5.2f}% "
                    f"wrong={sv['enrolled_wrong_name_mean']:4.2f} unk={sv['enrolled_unknown_mean']:5.1f} "
                    f"un_fa={sv['unenrolled_false_accepts_mean']:4.2f} un_rej={sv['unenrolled_rejection_rate']*100:5.2f}%"
                )
            else:
                print(
                    f"  {skey:22s}: micro={sv['correct_id_rate']*100:5.2f}% ({sv['enrolled_correct']}/{sv['enrolled_queries']}) "
                    f"macro={sv['macro_avg_accuracy']*100:5.2f}% "
                    f"wrong={sv['enrolled_wrong_name']:2d} unk={sv['enrolled_unknown']:3d} "
                    f"un_fa={sv['unenrolled_false_accepts']:2d} un_rej={sv['unenrolled_rejection_rate']*100:5.2f}%"
                )
    print(f"\nSaved strengthened Phase 2 enrollment results to {args.out_json}")


if __name__ == "__main__":
    main()
