#!/usr/bin/env python3
"""Reproducible real-occlusion benchmark on COFW (Caltech Occluded Faces in the Wild, 507 test images).

Evaluates detection recall and 5-landmark geometric error (NME normalized by inter-ocular distance)
broken down by COFW's exact annotated landmark-occlusion fraction (0%, >0-10%, >10-25%, >25-40%, >40-50%, >50%).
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

# COFW 29-landmark indices corresponding to SCRFD's 5 canonical landmarks (0-based):
# 16: left_eye_center (viewer left), 17: right_eye_center (viewer right),
# 20: nose_tip, 22: left_mouth_corner, 23: right_mouth_corner
COFW_5PT_INDICES = (16, 17, 20, 22, 23)

OCCLUSION_BANDS = (
    ("0%", 0.0, 0.0),
    (">0-10%", 0.0, 0.10),
    (">10-25%", 0.10, 0.25),
    (">25-40%", 0.25, 0.40),
    (">40-50%", 0.40, 0.50),
    (">50%", 0.50, 1.01),
)


def classify_occlusion_band(frac: float) -> str:
    if frac <= 0.0:
        return "0%"
    for name, lo, hi in OCCLUSION_BANDS[1:]:
        if lo < frac <= hi:
            return name
    return ">50%"


def extract_cofw_mat_cache(mat_path: Path, cache_dir: Path) -> dict[str, Any]:
    """Extract COFW_test_color.mat (MATLAB v7.3 HDF5) into portable local JPGs + JSON annotations."""
    import cv2
    import h5py

    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    with h5py.File(str(mat_path), "r") as f:
        ist = f["IsT"]
        bboxes = np.array(f["bboxesT"], dtype=np.float64)  # (4, N) [x, y, w, h]
        phis = np.array(f["phisT"], dtype=np.float64)      # (87, N): 29 x, 29 y, 29 occ
        n = ist.shape[1]
        for idx in range(n):
            raw = np.array(f[ist[0, idx]])
            # MATLAB HDF5 stores (C, W, H) for RGB or (W, H) for grayscale
            if raw.ndim == 3 and raw.shape[0] == 3:
                rgb = np.transpose(raw, (2, 1, 0))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif raw.ndim == 2:
                gray = raw.T
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                raise ValueError(f"Unexpected COFW image shape {raw.shape} at idx {idx}")

            h, w = int(bgr.shape[0]), int(bgr.shape[1])
            rel = f"images/cofw_{idx:04d}.jpg"
            cv2.imwrite(str(cache_dir / rel), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            bx, by, bw, bh = [float(v) for v in bboxes[:, idx]]
            # Convert 1-based [x, y, w, h] to 0-based [x1, y1, x2, y2] clamped to image
            x1 = max(0.0, bx - 1.0)
            y1 = max(0.0, by - 1.0)
            x2 = min(float(w), x1 + bw)
            y2 = min(float(h), y1 + bh)

            xs = phis[:29, idx] - 1.0
            ys = phis[29:58, idx] - 1.0
            occ = phis[58:87, idx]
            occ_frac = float(np.mean(occ > 0.5))

            kps5 = [[float(xs[k]), float(ys[k])] for k in COFW_5PT_INDICES]
            kps5_occ = [int(occ[k] > 0.5) for k in COFW_5PT_INDICES]
            # Also compute tight landmark bounding box (helpful since COFW bboxesT is sometimes shifted)
            lm_box = [
                max(0.0, float(np.min(xs))),
                max(0.0, float(np.min(ys))),
                min(float(w), float(np.max(xs))),
                min(float(h), float(np.max(ys))),
            ]

            entries.append(
                {
                    "id": idx,
                    "rel_path": rel,
                    "width": w,
                    "height": h,
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "landmark_bbox_xyxy": [round(v, 2) for v in lm_box],
                    "kps5": [[round(px, 2), round(py, 2)] for px, py in kps5],
                    "kps5_occ": kps5_occ,
                    "occ_landmark_count": int(np.sum(occ > 0.5)),
                    "occ_landmark_frac": round(occ_frac, 4),
                    "occ_band": classify_occlusion_band(occ_frac),
                }
            )

    meta = {"dataset": "COFW_test_color", "num_images": len(entries), "entries": entries}
    (cache_dir / "cofw_test_gt.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1 + 1.0) * max(0.0, yy2 - yy1 + 1.0)
    aa = max(0.0, float(a[2] - a[0] + 1.0)) * max(0.0, float(a[3] - a[1] + 1.0))
    ab = max(0.0, float(b[2] - b[0] + 1.0)) * max(0.0, float(b[3] - b[1] + 1.0))
    denom = aa + ab - inter
    return inter / denom if denom > 0.0 else 0.0


def evaluate_cofw(
    *,
    cache_dir: Path,
    model_path: Path,
    input_size: tuple[int, int] = (640, 384),
    conf_thresh: float = 0.45,
    nms_thresh: float = 0.40,
    threads: int = 4,
    allow_spinning: bool = False,
) -> dict[str, Any]:
    import cv2
    from scrfd_edge.backends import OnnxCpuBackend
    from scrfd_edge.decoder import decode_scrfd_outputs
    from scrfd_edge.preprocess import preprocess_image_nchw, remap_detections

    gt = json.loads((cache_dir / "cofw_test_gt.json").read_text(encoding="utf-8"))
    entries = gt["entries"]
    backend = OnnxCpuBackend(model_path, intra_op_num_threads=threads, allow_spinning=allow_spinning)
    empty_rgb = np.empty((0, 0, 3), dtype=np.uint8)

    # Warmup
    im0 = cv2.imread(str(cache_dir / entries[0]["rel_path"]), cv2.IMREAD_COLOR)
    for _ in range(3):
        nchw0, _ = preprocess_image_nchw(im0, input_size)
        backend.infer_raw(empty_rgb, nchw0)

    band_stats: dict[str, dict[str, Any]] = {}
    for bname, _, _ in OCCLUSION_BANDS:
        band_stats[bname] = {
            "images": 0,
            "recalled_iou50": 0,
            "recalled_iou30": 0,
            "nme_all5": [],
            "nme_visible5": [],
            "nme_occluded5": [],
        }

    infer_ms: list[float] = []
    for entry in entries:
        im = cv2.imread(str(cache_dir / entry["rel_path"]), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(cache_dir / entry["rel_path"])
        nchw, lb = preprocess_image_nchw(im, input_size)
        t0 = time.perf_counter()
        raw = backend.infer_raw(empty_rgb, nchw)
        infer_ms.append((time.perf_counter() - t0) * 1000.0)
        dets = remap_detections(decode_scrfd_outputs(raw, input_size, conf_thresh, nms_thresh), lb)

        gt_box = np.asarray(entry["bbox_xyxy"], dtype=np.float32)
        lm_box = np.asarray(entry["landmark_bbox_xyxy"], dtype=np.float32)
        gt_kps5 = np.asarray(entry["kps5"], dtype=np.float32)
        kps5_occ = entry["kps5_occ"]
        iod = max(1.0, float(np.linalg.norm(gt_kps5[1] - gt_kps5[0])))

        band = entry["occ_band"]
        st = band_stats[band]
        st["images"] += 1

        # Match best detection against COFW annotated face box (or landmark box if tighter)
        best_det = None
        best_iou = 0.0
        for d in dets:
            iou = max(box_iou(d.bbox, gt_box), box_iou(d.bbox, lm_box))
            if iou > best_iou:
                best_iou = iou
                best_det = d

        if best_det is not None and best_iou >= 0.30:
            st["recalled_iou30"] += 1
            if best_iou >= 0.50:
                st["recalled_iou50"] += 1
            errs = np.linalg.norm(best_det.landmarks - gt_kps5, axis=1) / iod
            st["nme_all5"].append(float(np.mean(errs)))
            vis_errs = [float(errs[k]) for k in range(5) if kps5_occ[k] == 0]
            occ_errs = [float(errs[k]) for k in range(5) if kps5_occ[k] == 1]
            if vis_errs:
                st["nme_visible5"].append(float(np.mean(vis_errs)))
            if occ_errs:
                st["nme_occluded5"].append(float(np.mean(occ_errs)))

    backend.close()

    summary_bands = {}
    tot_img = 0
    tot_50 = 0
    tot_30 = 0
    all_nme = []
    for bname, _, _ in OCCLUSION_BANDS:
        st = band_stats[bname]
        n = st["images"]
        tot_img += n
        tot_50 += st["recalled_iou50"]
        tot_30 += st["recalled_iou30"]
        all_nme.extend(st["nme_all5"])
        summary_bands[bname] = {
            "images": n,
            "recalled_iou50": st["recalled_iou50"],
            "recall_iou50": round(st["recalled_iou50"] / max(1, n), 4),
            "recalled_iou30": st["recalled_iou30"],
            "recall_iou30": round(st["recalled_iou30"] / max(1, n), 4),
            "nme_all5_mean": round(float(np.mean(st["nme_all5"])), 4) if st["nme_all5"] else None,
            "nme_visible5_mean": round(float(np.mean(st["nme_visible5"])), 4) if st["nme_visible5"] else None,
            "nme_occluded5_mean": round(float(np.mean(st["nme_occluded5"])), 4) if st["nme_occluded5"] else None,
        }

    return {
        "dataset": "COFW_test_color (real occlusions, 29-landmark occlusion fraction)",
        "model": model_path.name,
        "input_size": f"{input_size[0]}x{input_size[1]}",
        "conf_thresh": conf_thresh,
        "nms_thresh": nms_thresh,
        "num_images": tot_img,
        "overall_recall_iou50": round(tot_50 / max(1, tot_img), 4),
        "overall_recall_iou30": round(tot_30 / max(1, tot_img), 4),
        "overall_nme_all5_mean": round(float(np.mean(all_nme)), 4) if all_nme else None,
        "infer_median_ms": round(float(np.median(infer_ms)), 2),
        "by_occlusion_band": summary_bands,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark SCRFD on COFW real occlusion test set.")
    p.add_argument("--mat-path", type=Path, default=None)
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--extract-cache-only", action="store_true")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--input-size", default="640x384")
    p.add_argument("--conf-thresh", type=float, default=0.45)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    if args.extract_cache_only:
        assert args.mat_path is not None
        meta = extract_cofw_mat_cache(args.mat_path, args.cache_dir)
        print(f"Extracted COFW cache: {meta['num_images']} images")
        return 0

    assert args.model is not None
    w_s, h_s = args.input_size.lower().split("x", 1)
    res = evaluate_cofw(
        cache_dir=args.cache_dir,
        model_path=args.model,
        input_size=(int(w_s), int(h_s)),
        conf_thresh=args.conf_thresh,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
