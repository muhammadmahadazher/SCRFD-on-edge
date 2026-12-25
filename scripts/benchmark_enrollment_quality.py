#!/usr/bin/env python3
"""Phase 2 Benchmark: Quality- and Diversity-Aware Multi-Sample Enrollment (A vs B vs C).

Compares three enrollment strategies from IDENTICAL candidate pools (independent of evaluation queries):
  A — Single-image enrollment (K=1, first valid capture)
  B — Ordinary multi-sample enrollment (K=3, first 3 valid captures — typical burst capture)
  C — Quality & diversity-aware multi-sample enrollment (K=3, selected via lightweight CV quality + cosine diversity)

Fixed across all three modes:
  - Detector: SCRFD-500M (640x384, CPU FP32)
  - Embedder: w600k_mbf.onnx (512-D ArcFace MobileFaceNet)
  - Match threshold: cosine >= 0.45
  - Held-out evaluation query frames (strictly separate from enrollment candidate pools)
"""

from __future__ import annotations

import argparse
import json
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
    dets = remap_detections(decode_scrfd_outputs(raw, (640, 384), conf_threshold=conf_thresh, nms_threshold=0.40), lb)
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


def extract_pool_candidates(
    det_backend: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    vid_path: Path,
    frame_specs: list[tuple[int, str]],
    *,
    x_range: tuple[float, float] | None = None,
) -> list[tuple[EnrollmentQualityReport, np.ndarray]]:
    """Build a realistic mixed-quality candidate pool (burst duplicates, slight dim/blur, diverse angles)."""
    frames_map = read_frames_sequential_720(vid_path, [fi for fi, _ in frame_specs])
    pool: list[tuple[EnrollmentQualityReport, np.ndarray]] = []
    for fidx, degrade in frame_specs:
        f = frames_map.get(fidx)
        if f is None:
            continue
        f = f.copy()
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


def extract_eval_queries(
    det_backend: OnnxCpuBackend,
    embedder: ArcFaceOnnxEmbedder,
    vid_path: Path,
    frame_indices: list[int],
    *,
    x_range: tuple[float, float] | None = None,
    dim_gain: float | None = None,
) -> list[np.ndarray]:
    frames_map = read_frames_sequential_720(vid_path, frame_indices)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Quality-Aware Multi-Sample Enrollment Benchmark")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path("/home/hal/.gemini/antigravity-cli/brain/a509afd8-aa8e-4dba-97f9-1463c3051216/scratch/datasets"),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("/home/hal/SCRFD-on-edge-phase6/models"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/hal/.gemini/antigravity-cli/brain/a509afd8-aa8e-4dba-97f9-1463c3051216/scratch/research_phase2/enrollment_quality_results.json"),
    )
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    intel = args.datasets_dir / "intel_sample_videos"
    derf = args.datasets_dir / "derf_720p"

    det_500m = OnnxCpuBackend(args.models_dir / "scrfd_500m_bnkps_640x384.onnx", intra_op_num_threads=6, allow_spinning=False)
    embedder = ArcFaceOnnxEmbedder(args.models_dir / "w600k_mbf.onnx", intra_op_num_threads=4, allow_spinning=False)

    # 7 enrolled identities with SEPARATE candidate enrollment pools vs held-out evaluation query ranges/clips.
    # Each candidate pool models realistic live enrollment: an initial burst (with slight blur/dim/redundant
    # consecutive frames) followed by diverse clearer angles in the same 15-frame candidate window.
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
            "name": "HeadPose_Male",
            "pool_vid": intel / "head-pose-face-detection-male.mp4",
            "pool_frames": [(15, "dim"), (16, "none"), (17, "none"), (18, "blur"), (45, "none"), (95, "none"), (160, "none"), (230, "none"), (310, "none"), (370, "none")],
            "pool_x": None,
            "eval_vid": intel / "head-pose-face-detection-male.mp4",
            "eval_frames": list(range(450, 1450, 12)),
            "eval_x": None,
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

    # 3 distinct unenrolled impostors (never in gallery!)
    unenrolled_specs = [
        ("Johnny", derf / "Johnny_1280x720_60.webm", list(range(20, 560, 10)), (380, 760)),
        ("Sara", derf / "KristenAndSara_1280x720_60.webm", list(range(260, 590, 8)), (750, 1280)),
        ("Vidyo1_Right", derf / "vidyo1_720p_60fps.webm", list(range(0, 560, 10)), (650, 1280)),
    ]

    print("[Phase 2] Extracting candidate pools and held-out evaluation queries...")
    gal_A = FaissFaceGallery()
    gal_B = FaissFaceGallery()
    gal_C = FaissFaceGallery()

    assess_ms_all: list[float] = []
    total_pool_candidates = 0
    total_warning_candidates = 0
    total_skipped_redundant = 0
    total_skipped_low_q = 0
    per_identity_selection: dict[str, Any] = {}

    enrolled_queries: list[tuple[str, np.ndarray]] = []
    for sp in enrolled_specs:
        pool = extract_pool_candidates(det_500m, embedder, sp["pool_vid"], sp["pool_frames"], x_range=sp["pool_x"])
        assert len(pool) >= 3, f"Pool too small for {sp['name']}: {len(pool)}"
        total_pool_candidates += len(pool)
        for rep, _ in pool:
            assess_ms_all.append(float(rep.metrics["assess_ms"]))
            if rep.status == "warning":
                total_warning_candidates += 1

        # A: Single-image (first valid candidate)
        gal_A.add(sp["name"], pool[0][1])

        # B: Ordinary multi-sample (first 3 valid candidates — typical unguided burst)
        for idx in range(3):
            gal_B.add(sp["name"], pool[idx][1])

        # C: Quality & diversity-aware multi-sample (K=3 from exact same candidate pool)
        t_sel0 = time.perf_counter()
        sel_indices, sel_stats = select_quality_diverse_samples(pool, k=3)
        sel_ms = (time.perf_counter() - t_sel0) * 1000.0
        for idx in sel_indices:
            gal_C.add(sp["name"], pool[idx][1])
        total_skipped_redundant += sel_stats["skipped_redundant"]
        total_skipped_low_q += sel_stats["skipped_low_quality"]

        per_identity_selection[sp["name"]] = {
            "pool_size": len(pool),
            "B_indices": [0, 1, 2],
            "C_indices": sel_indices,
            "B_mean_quality": round(float(np.mean([pool[i][0].quality_score for i in range(3)])), 3),
            "C_mean_quality": round(float(np.mean([pool[i][0].quality_score for i in sel_indices])), 3),
            "select_ms": round(sel_ms, 3),
            **sel_stats,
        }

        q_embs = extract_eval_queries(det_500m, embedder, sp["eval_vid"], sp["eval_frames"], x_range=sp["eval_x"])
        # Also include dimmed evaluation queries (0.35x) on a subset to test cross-condition generalization
        q_embs_dim = extract_eval_queries(
            det_500m, embedder, sp["eval_vid"], sp["eval_frames"][::3], x_range=sp["eval_x"], dim_gain=0.35
        )
        for e in q_embs + q_embs_dim:
            enrolled_queries.append((sp["name"], e))

    unenrolled_queries: list[tuple[str, np.ndarray]] = []
    for uname, upath, uframes, ux in unenrolled_specs:
        q_embs = extract_eval_queries(det_500m, embedder, upath, uframes, x_range=ux)
        for e in q_embs:
            unenrolled_queries.append((uname, e))

    det_500m.close()

    def eval_gallery(gal: FaissFaceGallery, label: str, samples_per_id: int) -> dict[str, Any]:
        enr_correct = 0
        enr_wrong = 0
        enr_unknown = 0
        for gt_name, emb in enrolled_queries:
            m = gal.query(emb, threshold=0.45)
            if m.outcome == "match":
                if m.label == gt_name:
                    enr_correct += 1
                else:
                    enr_wrong += 1
            else:
                enr_unknown += 1

        un_rejected = 0
        un_false_id = 0
        for _uname, emb in unenrolled_queries:
            m = gal.query(emb, threshold=0.45)
            if m.outcome == "match":
                un_false_id += 1
            else:
                un_rejected += 1

        n_enr = len(enrolled_queries)
        n_un = len(unenrolled_queries)
        return {
            "strategy": label,
            "samples_per_identity": samples_per_id,
            "gallery_total_embeddings": gal.size,
            "enrolled_queries": n_enr,
            "enrolled_correct": enr_correct,
            "correct_id_rate": round(enr_correct / max(1, n_enr), 4),
            "enrolled_unknown": enr_unknown,
            "enrolled_unknown_rate": round(enr_unknown / max(1, n_enr), 4),
            "enrolled_wrong_ids": enr_wrong,
            "unenrolled_queries": n_un,
            "unenrolled_rejected": un_rejected,
            "unenrolled_rejection_rate": round(un_rejected / max(1, n_un), 4),
            "unenrolled_false_ids": un_false_id,
            "total_false_ids": enr_wrong + un_false_id,
            "false_id_denominator": n_enr + n_un,
        }

    results = {
        "metadata": {
            "match_threshold": 0.45,
            "enrolled_identities": len(enrolled_specs),
            "unenrolled_identities": len(unenrolled_specs),
            "total_pool_candidates": total_pool_candidates,
            "warning_candidates_flagged": total_warning_candidates,
            "C_skipped_low_quality": total_skipped_low_q,
            "C_skipped_redundant": total_skipped_redundant,
            "assess_overhead_median_ms": round(float(np.median(assess_ms_all)), 3) if assess_ms_all else 0.0,
            "assess_overhead_p95_ms": round(float(np.percentile(assess_ms_all, 95)), 3) if assess_ms_all else 0.0,
        },
        "strategies": {
            "A_single_image": eval_gallery(gal_A, "A_single_image", 1),
            "B_ordinary_multi_3": eval_gallery(gal_B, "B_ordinary_multi_3", 3),
            "C_quality_diverse_3": eval_gallery(gal_C, "C_quality_diverse_3", 3),
        },
        "per_identity_selection": per_identity_selection,
    }
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["metadata"], indent=2))
    for k, v in results["strategies"].items():
        print(
            f"  {k:22s}: correct_id={v['correct_id_rate']*100:5.2f}% ({v['enrolled_correct']}/{v['enrolled_queries']}) "
            f"enr_unknown={v['enrolled_unknown_rate']*100:5.2f}% "
            f"false_ids={v['total_false_ids']}/{v['false_id_denominator']} "
            f"un_rej={v['unenrolled_rejection_rate']*100:5.2f}%"
        )
    print(f"Saved Phase 2 enrollment results to {args.out_json}")


if __name__ == "__main__":
    main()
