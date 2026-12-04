#!/usr/bin/env python3
"""Reproducible official WIDER FACE validation benchmark (Easy/Medium/Hard AP + Recall@FPPI + CPU latency).

Matches the official WIDER FACE MATLAB evaluation protocol (eval_tools/wider_eval.m + image_evaluation.m)
while adding matched False-Positives-Per-Image (FPPI) operating-point recall and threshold calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

FPPI_TARGETS = (0.01, 0.05, 0.10, 0.25, 0.50)
FIXED_THRESHOLDS = (0.50, 0.45, 0.40, 0.35, 0.28)
OCCLUSION_LABELS = {0: "none", 1: "partial", 2: "heavy"}
SIZE_BINS = ("small_lt32", "medium_32_96", "large_ge96")


def classify_face_size(box_xyxy: np.ndarray) -> str:
    w = max(0.0, float(box_xyxy[2] - box_xyxy[0]))
    h = max(0.0, float(box_xyxy[3] - box_xyxy[1]))
    s = min(w, h)
    if s < 32.0:
        return "small_lt32"
    if s < 96.0:
        return "medium_32_96"
    return "large_ge96"


def parse_wider_bbx_attributes(bbx_gt_txt: Path) -> dict[str, list[dict[str, int | list[float]]]]:
    """Parse wider_face_val_bbx_gt.txt for per-face invalid and occlusion (0=none, 1=partial, 2=heavy) flags."""
    if not bbx_gt_txt.is_file():
        return {}
    lines = [ln.strip() for ln in bbx_gt_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict[str, list[dict[str, int | list[float]]]] = {}
    i = 0
    n = len(lines)
    while i < n:
        rel_path = lines[i]
        i += 1
        if i >= n:
            break
        cnt = int(lines[i])
        i += 1
        boxes: list[dict[str, int | list[float]]] = []
        # WIDER FACE files with 0 faces still contain one dummy line "0 0 0 0 0 0 0 0 0 0"
        step = max(1, cnt)
        for j in range(step):
            if i + j >= n:
                break
            parts = lines[i + j].split()
            if cnt == 0 or len(parts) < 10:
                continue
            x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            invalid = int(parts[7])
            occlusion = int(parts[8])
            boxes.append({"box_xyxy": [x, y, x + w, y + h], "invalid": invalid, "occlusion": occlusion})
        i += step
        out[rel_path] = boxes
    return out


def compute_attr_recall_update(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    attr_boxes: list[dict[str, int | list[float]]],
    *,
    conf_thresh: float,
    iou_thresh: float = 0.5,
    totals: dict[str, int],
    hits: dict[str, int],
) -> None:
    """Accumulate recall counts by annotated WIDER occlusion and face-size bins (valid faces only)."""
    valid = [b for b in attr_boxes if int(b["invalid"]) == 0]
    if not valid:
        return
    gt_xyxy = np.asarray([b["box_xyxy"] for b in valid], dtype=np.float32).reshape(-1, 4)
    keep = pred_scores >= conf_thresh
    p_boxes = pred_boxes[keep]
    p_scores = pred_scores[keep]
    matched_gt = np.zeros((len(valid),), dtype=bool)
    if p_boxes.shape[0] > 0:
        order = np.argsort(-p_scores, kind="mergesort")
        ious = compute_iou_matrix(p_boxes[order], gt_xyxy)
        for i in range(ious.shape[0]):
            row = ious[i]
            # Greedy match against unmatched valid GT faces
            unmatched = ~matched_gt
            if not np.any(unmatched):
                break
            masked = np.where(unmatched, row, -1.0)
            best_j = int(np.argmax(masked))
            if float(masked[best_j]) >= iou_thresh:
                matched_gt[best_j] = True

    for j, b in enumerate(valid):
        occ_name = OCCLUSION_LABELS.get(int(b["occlusion"]), "other")
        size_name = classify_face_size(gt_xyxy[j])
        keys = (
            f"occ:{occ_name}",
            f"size:{size_name}",
            f"occ_x_size:{occ_name}__{size_name}",
            "all_valid",
        )
        for k in keys:
            totals[k] = totals.get(k, 0) + 1
            if matched_gt[j]:
                hits[k] = hits.get(k, 0) + 1


def finalize_attr_recall(totals: dict[str, int], hits: dict[str, int]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(totals.keys()):
        tot = int(totals[k])
        hit = int(hits.get(k, 0))
        out[k] = {"gt_faces": tot, "recalled": hit, "recall": round(hit / max(1, tot), 4)}
    return out


def _extract_mat_ground_truth(eval_gt_dir: Path) -> dict[str, Any]:
    """Load official wider_face_{easy,medium,hard}_val.mat into a portable JSON-ready structure."""
    import scipy.io

    val_mat = scipy.io.loadmat(str(eval_gt_dir / "wider_face_val.mat"))
    easy_mat = scipy.io.loadmat(str(eval_gt_dir / "wider_easy_val.mat"))
    med_mat = scipy.io.loadmat(str(eval_gt_dir / "wider_medium_val.mat"))
    hard_mat = scipy.io.loadmat(str(eval_gt_dir / "wider_hard_val.mat"))

    event_list = val_mat["event_list"]
    file_list = val_mat["file_list"]
    face_bbx_list = val_mat["face_bbx_list"]
    gt_easy = easy_mat["gt_list"]
    gt_med = med_mat["gt_list"]
    gt_hard = hard_mat["gt_list"]

    images: list[dict[str, Any]] = []
    for e_idx in range(len(event_list)):
        event_name = str(event_list[e_idx][0][0])
        files = file_list[e_idx][0]
        bbxs = face_bbx_list[e_idx][0]
        e_keep = gt_easy[e_idx][0]
        m_keep = gt_med[e_idx][0]
        h_keep = gt_hard[e_idx][0]

        for f_idx in range(len(files)):
            fname = str(files[f_idx][0][0])
            raw_boxes = np.asarray(bbxs[f_idx][0], dtype=np.float32).reshape(-1, 4)
            # Convert [x, y, w, h] -> [x1, y1, x2, y2]
            xyxy = raw_boxes.copy()
            if xyxy.shape[0] > 0:
                xyxy[:, 2] = xyxy[:, 0] + xyxy[:, 2]
                xyxy[:, 3] = xyxy[:, 1] + xyxy[:, 3]

            def _to_0based(cell: Any) -> list[int]:
                arr = np.asarray(cell).reshape(-1)
                if arr.size == 0:
                    return []
                return [int(v) - 1 for v in arr.tolist()]

            images.append(
                {
                    "rel_path": f"{event_name}/{fname}.jpg",
                    "boxes_xyxy": xyxy.tolist(),
                    "easy_idx": _to_0based(e_keep[f_idx][0]),
                    "medium_idx": _to_0based(m_keep[f_idx][0]),
                    "hard_idx": _to_0based(h_keep[f_idx][0]),
                }
            )
    return {"num_images": len(images), "images": images}


def load_or_build_gt(wider_dir: Path) -> dict[str, Any]:
    cache_json = wider_dir / "wider_val_gt_cache.json"
    if cache_json.is_file():
        return json.loads(cache_json.read_text(encoding="utf-8"))
    gt_dir = wider_dir / "eval_tools" / "ground_truth"
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"Expected WIDER FACE ground_truth dir at {gt_dir}")
    gt = _extract_mat_ground_truth(gt_dir)
    cache_json.write_text(json.dumps(gt), encoding="utf-8")
    return gt


def compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute (P, G) IoU matrix matching official WIDER FACE boxoverlap.m."""
    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return np.zeros((pred_boxes.shape[0], gt_boxes.shape[0]), dtype=np.float32)
    xx1 = np.maximum(pred_boxes[:, 0:1], gt_boxes[None, :, 0])
    yy1 = np.maximum(pred_boxes[:, 1:2], gt_boxes[None, :, 1])
    xx2 = np.minimum(pred_boxes[:, 2:3], gt_boxes[None, :, 2])
    yy2 = np.minimum(pred_boxes[:, 3:4], gt_boxes[None, :, 3])
    w = np.maximum(0.0, xx2 - xx1 + 1.0)
    h = np.maximum(0.0, yy2 - yy1 + 1.0)
    inter = w * h
    area_p = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0] + 1.0) * np.maximum(
        0.0, pred_boxes[:, 3] - pred_boxes[:, 1] + 1.0
    )
    area_g = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0] + 1.0) * np.maximum(
        0.0, gt_boxes[:, 3] - gt_boxes[:, 1] + 1.0
    )
    denom = area_p[:, None] + area_g[None, :] - inter
    return np.where(denom > 0.0, inter / denom, 0.0).astype(np.float32)


def evaluate_image_wider(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    valid_indices: set[int],
    iou_thresh: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one image under official WIDER FACE ignore rules.

    Returns arrays aligned to sorted predictions:
      scores_sorted, is_tp (bool), is_ignored (bool).
    """
    n_pred = int(pred_boxes.shape[0])
    if n_pred == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=bool),
        )
    order = np.argsort(-pred_scores, kind="mergesort")
    p_boxes = pred_boxes[order]
    p_scores = pred_scores[order]

    is_tp = np.zeros((n_pred,), dtype=bool)
    is_ignored = np.zeros((n_pred,), dtype=bool)

    n_gt = int(gt_boxes.shape[0])
    if n_gt == 0:
        return p_scores, is_tp, is_ignored

    ious = compute_iou_matrix(p_boxes, gt_boxes)
    gt_matched = np.zeros((n_gt,), dtype=bool)
    valid_mask = np.zeros((n_gt,), dtype=bool)
    for idx in valid_indices:
        if 0 <= idx < n_gt:
            valid_mask[idx] = True

    for i in range(n_pred):
        row = ious[i]
        best_j = int(np.argmax(row))
        best_iou = float(row[best_j])
        if best_iou < iou_thresh:
            continue
        if not valid_mask[best_j]:
            # Exact match to official eval_tools/evaluation.m image_evaluation():
            # max-overlap GT is ignored (ignore(idx) == 0) -> proposal_list(h) = -1
            is_ignored[i] = True
        elif not gt_matched[best_j]:
            gt_matched[best_j] = True
            is_tp[i] = True
        # Else duplicate match to an already matched valid GT -> stays FP (proposal_list = +1, is_tp = False)

    return p_scores, is_tp, is_ignored


def compute_voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Exact VOC/WIDER continuous interpolated Average Precision."""
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def summarize_setting(
    all_scores: list[np.ndarray],
    all_tp: list[np.ndarray],
    all_ignored: list[np.ndarray],
    total_valid_gt: int,
    num_images: int,
) -> dict[str, Any]:
    if not all_scores or total_valid_gt <= 0:
        return {"ap": 0.0, "total_valid_gt": total_valid_gt, "recall_at_fppi": {}, "at_thresholds": {}}

    scores = np.concatenate(all_scores)
    tp = np.concatenate(all_tp)
    ignored = np.concatenate(all_ignored)

    keep = ~ignored
    scores = scores[keep]
    tp = tp[keep]

    if scores.size == 0:
        return {"ap": 0.0, "total_valid_gt": total_valid_gt, "recall_at_fppi": {}, "at_thresholds": {}}

    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    tp_f = tp[order].astype(np.float64)
    fp_f = (~tp[order]).astype(np.float64)

    cum_tp = np.cumsum(tp_f)
    cum_fp = np.cumsum(fp_f)
    recall = cum_tp / float(total_valid_gt)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    fppi = cum_fp / float(max(1, num_images))

    # Official WIDER FACE uses 1000 score thresholds (0.001..1.0); also compute exact continuous AP
    exact_ap = compute_voc_ap(recall, precision)
    # 1000-bin official PR curve
    thresh_bins = np.linspace(1.0, 0.0, 1000, endpoint=False)
    # Since scores are sorted descending, searchsorted on -scores finds count with score >= t
    neg_scores = -scores
    counts = np.searchsorted(neg_scores, -thresh_bins, side="right")
    bin_rec = np.zeros_like(thresh_bins)
    bin_prec = np.zeros_like(thresh_bins)
    valid_c = counts > 0
    if np.any(valid_c):
        idxs = counts[valid_c] - 1
        bin_rec[valid_c] = recall[idxs]
        bin_prec[valid_c] = precision[idxs]
    official_1000_ap = compute_voc_ap(bin_rec, bin_prec)

    recall_at_fppi: dict[str, dict[str, float]] = {}
    for target in FPPI_TARGETS:
        ok = np.where(fppi <= target)[0]
        if ok.size == 0:
            recall_at_fppi[f"{target:.2f}"] = {
                "recall": 0.0,
                "precision": 1.0,
                "actual_fppi": 0.0,
                "threshold": 1.0,
            }
        else:
            last = int(ok[-1])
            recall_at_fppi[f"{target:.2f}"] = {
                "recall": round(float(recall[last]), 4),
                "precision": round(float(precision[last]), 4),
                "actual_fppi": round(float(fppi[last]), 4),
                "threshold": round(float(scores[last]), 4),
            }

    at_thresholds: dict[str, dict[str, float]] = {}
    for thr in FIXED_THRESHOLDS:
        cnt = int(np.searchsorted(neg_scores, -thr, side="right"))
        if cnt == 0:
            at_thresholds[f"{thr:.2f}"] = {"recall": 0.0, "precision": 1.0, "fppi": 0.0, "tp": 0, "fp": 0}
        else:
            idx = cnt - 1
            at_thresholds[f"{thr:.2f}"] = {
                "recall": round(float(recall[idx]), 4),
                "precision": round(float(precision[idx]), 4),
                "fppi": round(float(fppi[idx]), 4),
                "tp": int(cum_tp[idx]),
                "fp": int(cum_fp[idx]),
            }

    return {
        "ap": round(official_1000_ap, 4),
        "ap_exact": round(exact_ap, 4),
        "total_valid_gt": int(total_valid_gt),
        "recall_at_fppi": recall_at_fppi,
        "at_thresholds": at_thresholds,
    }


def parse_size(spec: str) -> tuple[int, int]:
    w_s, h_s = spec.lower().split("x", 1)
    return int(w_s), int(h_s)


def run_benchmark(
    *,
    wider_dir: Path,
    model_path: Path,
    input_size: tuple[int, int],
    threads: int = 4,
    allow_spinning: bool = False,
    min_score: float = 0.02,
    nms_thresh: float = 0.40,
    max_images: int = 0,
) -> dict[str, Any]:
    import cv2
    from scrfd_edge.backends import OnnxCpuBackend
    from scrfd_edge.decoder import decode_scrfd_outputs
    from scrfd_edge.preprocess import preprocess_image_nchw, remap_detections

    gt = load_or_build_gt(wider_dir)
    attr_map = parse_wider_bbx_attributes(wider_dir / "wider_face_split" / "wider_face_val_bbx_gt.txt")
    images = gt["images"]
    if max_images > 0:
        images = images[:max_images]
    img_root = wider_dir / "WIDER_val" / "images"

    backend = OnnxCpuBackend(model_path, intra_op_num_threads=threads, allow_spinning=allow_spinning)
    empty_rgb = np.empty((0, 0, 3), dtype=np.uint8)

    # Warmup on first image
    first_img = cv2.imread(str(img_root / images[0]["rel_path"]), cv2.IMREAD_COLOR)
    if first_img is None:
        raise FileNotFoundError(f"Missing WIDER FACE image: {img_root / images[0]['rel_path']}")
    for _ in range(3):
        nchw0, _ = preprocess_image_nchw(first_img, input_size)
        backend.infer_raw(empty_rgb, nchw0)

    settings = ("easy", "medium", "hard")
    scores_by = {s: [] for s in settings}
    tp_by = {s: [] for s in settings}
    ign_by = {s: [] for s in settings}
    gt_counts = {s: 0 for s in settings}
    attr_thresholds = (0.45, 0.50)
    attr_totals: dict[str, dict[str, int]] = {f"{t:.2f}": {} for t in attr_thresholds}
    attr_hits: dict[str, dict[str, int]] = {f"{t:.2f}": {} for t in attr_thresholds}
    infer_ms: list[float] = []
    e2e_ms: list[float] = []

    t_start = time.perf_counter()
    for idx, entry in enumerate(images):
        im = cv2.imread(str(img_root / entry["rel_path"]), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Missing WIDER FACE image: {img_root / entry['rel_path']}")

        t0 = time.perf_counter()
        nchw, lb = preprocess_image_nchw(im, input_size)
        t_inf0 = time.perf_counter()
        raw = backend.infer_raw(empty_rgb, nchw)
        t_inf1 = time.perf_counter()
        dets = remap_detections(decode_scrfd_outputs(raw, input_size, min_score, nms_thresh), lb)
        t1 = time.perf_counter()

        infer_ms.append((t_inf1 - t_inf0) * 1000.0)
        e2e_ms.append((t1 - t0) * 1000.0)

        if dets:
            p_boxes = np.stack([d.bbox for d in dets], axis=0).astype(np.float32)
            p_scores = np.asarray([d.score for d in dets], dtype=np.float32)
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_scores = np.zeros((0,), dtype=np.float32)

        gt_boxes = np.asarray(entry["boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
        for s in settings:
            valid_idx = set(entry[f"{s}_idx"])
            gt_counts[s] += len(valid_idx)
            sc, tp, ign = evaluate_image_wider(p_boxes, p_scores, gt_boxes, valid_idx)
            if sc.size > 0:
                scores_by[s].append(sc)
                tp_by[s].append(tp)
                ign_by[s].append(ign)

        if attr_map:
            attr_boxes = attr_map.get(entry["rel_path"], [])
            for thr in attr_thresholds:
                tk = f"{thr:.2f}"
                compute_attr_recall_update(
                    p_boxes,
                    p_scores,
                    attr_boxes,
                    conf_thresh=thr,
                    totals=attr_totals[tk],
                    hits=attr_hits[tk],
                )

        if (idx + 1) % 500 == 0 or (idx + 1) == len(images):
            elapsed = time.perf_counter() - t_start
            print(
                f"[{model_path.name} {input_size[0]}x{input_size[1]}] {idx + 1}/{len(images)} "
                f"({elapsed:.1f}s, med_infer={np.median(infer_ms):.1f}ms)",
                flush=True,
            )

    backend.close()
    total_s = time.perf_counter() - t_start
    return {
        "model": model_path.name,
        "input_size": f"{input_size[0]}x{input_size[1]}",
        "threads": threads,
        "allow_spinning": allow_spinning,
        "min_score": min_score,
        "nms_thresh": nms_thresh,
        "num_images": len(images),
        "wall_time_s": round(total_s, 2),
        "infer_median_ms": round(float(np.median(infer_ms)), 2),
        "infer_p95_ms": round(float(np.percentile(infer_ms, 95)), 2),
        "e2e_median_ms": round(float(np.median(e2e_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
        "metrics": {
            s: summarize_setting(scores_by[s], tp_by[s], ign_by[s], gt_counts[s], len(images))
            for s in settings
        },
        "occlusion_size_breakdown": {
            tk: finalize_attr_recall(attr_totals[tk], attr_hits[tk]) for tk in attr_totals
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark SCRFD models on official WIDER FACE val set.")
    p.add_argument("--wider-dir", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--input-size", default="640x384")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--allow-spinning", action="store_true")
    p.add_argument("--min-score", type=float, default=0.02)
    p.add_argument("--nms-thresh", type=float, default=0.40)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--build-gt-cache-only", action="store_true")
    args = p.parse_args()

    if args.build_gt_cache_only:
        gt = load_or_build_gt(args.wider_dir)
        print(f"Built WIDER FACE GT cache: {gt['num_images']} images.")
        return 0

    res = run_benchmark(
        wider_dir=args.wider_dir,
        model_path=args.model,
        input_size=parse_size(args.input_size),
        threads=args.threads,
        allow_spinning=args.allow_spinning,
        min_score=args.min_score,
        nms_thresh=args.nms_thresh,
        max_images=args.max_images,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "metrics"}, indent=2))
    for s in ("easy", "medium", "hard"):
        m = res["metrics"][s]
        print(
            f"  {s:6s}: AP={m['ap']:.4f} (exact={m['ap_exact']:.4f}) | "
            f"R@0.05={m['recall_at_fppi'].get('0.05', {}).get('recall')} "
            f"R@0.10={m['recall_at_fppi'].get('0.10', {}).get('recall')} "
            f"R@0.25={m['recall_at_fppi'].get('0.25', {}).get('recall')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
