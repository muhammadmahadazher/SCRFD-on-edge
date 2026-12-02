"""Cross-precision (INT8 vs FP16) alignment and embedding consistency checks (Phase 3)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .align import align_face
from .backends import SCRFDBackend, create_backend
from .decoder import Detection, decode_scrfd_outputs
from .embedder import ArcFaceOnnxEmbedder, FaceEmbedder, cosine_similarity
from .preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections
from .video import VideoSegment, parse_segment_spec, summarize_latencies_ms


@dataclass
class EmbeddedFaceResult:
    """Single detected, aligned, and embedded face with separate stage timings."""

    detection: Detection
    aligned_crop_bgr: np.ndarray
    embedding: np.ndarray
    align_ms: float
    embed_ms: float


def compute_box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def detect_and_embed_frame(
    bgr_image: np.ndarray,
    detector: SCRFDBackend,
    embedder: FaceEmbedder,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    max_detections: int | None = None,
) -> tuple[list[EmbeddedFaceResult], float]:
    """Run SCRFD detection on bgr_image, then align and embed every detected face.

    When zero faces are detected (no-face path), neither align_face nor embedder.embed
    is called and an empty list is returned.
    """
    rgb_u8, nchw_f32, lb = preprocess_image(bgr_image, DEFAULT_INPUT_SIZE)
    t_det_0 = time.perf_counter()
    raw_outputs = detector.infer_raw(rgb_u8, nchw_f32)
    det_ms = (time.perf_counter() - t_det_0) * 1000.0

    dets_model = decode_scrfd_outputs(
        raw_outputs,
        input_size=DEFAULT_INPUT_SIZE,
        conf_threshold=conf_thresh,
        nms_threshold=nms_thresh,
        max_detections=max_detections,
    )
    detections = remap_detections(dets_model, lb)
    if not detections:
        return [], det_ms

    results: list[EmbeddedFaceResult] = []
    image_size = int(embedder.input_size[0])
    for det in detections:
        t_align_0 = time.perf_counter()
        crop_bgr, _ = align_face(bgr_image, det.landmarks, image_size=image_size)
        align_ms = (time.perf_counter() - t_align_0) * 1000.0

        t_emb_0 = time.perf_counter()
        emb = embedder.embed(crop_bgr)
        embed_ms = (time.perf_counter() - t_emb_0) * 1000.0

        results.append(
            EmbeddedFaceResult(
                detection=det,
                aligned_crop_bgr=crop_bgr,
                embedding=emb,
                align_ms=align_ms,
                embed_ms=embed_ms,
            )
        )
    return results, det_ms


def _compare_pair_metrics(
    int8_faces: Sequence[EmbeddedFaceResult],
    fp16_faces: Sequence[EmbeddedFaceResult],
) -> dict[str, Any]:
    """Compare top-1 face detection, 5-landmark geometry, and embedding cosine similarity."""
    if not int8_faces or not fp16_faces:
        return {
            "paired": False,
            "int8_num_embeddings": len(int8_faces),
            "fp16_num_embeddings": len(fp16_faces),
            "cosine_similarity": None,
            "box_iou": None,
            "kps_mean_l2_px": None,
            "kps_max_l2_px": None,
        }

    f_i8 = int8_faces[0]
    f_f16 = fp16_faces[0]
    cos_sim = cosine_similarity(f_i8.embedding, f_f16.embedding)
    iou = compute_box_iou(f_i8.detection.bbox, f_f16.detection.bbox)
    dists = np.linalg.norm(f_i8.detection.landmarks - f_f16.detection.landmarks, axis=1)

    return {
        "paired": True,
        "int8_num_embeddings": len(int8_faces),
        "fp16_num_embeddings": len(fp16_faces),
        "int8_top1_score": round(float(f_i8.detection.score), 6),
        "fp16_top1_score": round(float(f_f16.detection.score), 6),
        "int8_embedding_norm": round(float(np.linalg.norm(f_i8.embedding)), 6),
        "fp16_embedding_norm": round(float(np.linalg.norm(f_f16.embedding)), 6),
        "cosine_similarity": round(cos_sim, 6),
        "box_iou": round(iou, 6),
        "kps_mean_l2_px": round(float(dists.mean()), 4),
        "kps_max_l2_px": round(float(dists.max()), 4),
    }


def _warmup_pair(
    bgr_image: np.ndarray,
    det_int8: SCRFDBackend,
    det_fp16: SCRFDBackend,
    embedder: FaceEmbedder,
    warmup: int,
) -> None:
    if warmup <= 0:
        return
    rgb_u8, nchw_f32, _ = preprocess_image(bgr_image, DEFAULT_INPUT_SIZE)
    dummy_crop = np.zeros((embedder.input_size[1], embedder.input_size[0], 3), dtype=np.uint8)
    for _ in range(warmup):
        _ = det_int8.infer_raw(rgb_u8, nchw_f32)
        _ = det_fp16.infer_raw(rgb_u8, nchw_f32)
        _ = embedder.embed(dummy_crop)


def _segment_for_frame(frame_idx: int, segments: Sequence[VideoSegment]) -> str | None:
    for seg in segments:
        if seg.start_frame <= frame_idx <= seg.end_frame:
            return seg.name
    return None


def run_consistency_check(
    det_int8: SCRFDBackend,
    det_fp16: SCRFDBackend,
    embedder: FaceEmbedder,
    face_image: Path | None = None,
    no_face_image: Path | None = None,
    video_path: Path | None = None,
    frame_indices: Sequence[int] | None = None,
    segments: Sequence[VideoSegment] = (),
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    warmup: int = 3,
    still_runs: int = 10,
    crops_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 3 INT8 vs FP16 alignment and embedding consistency checks."""
    if crops_dir is not None:
        crops_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "purpose": "cross_precision_embedding_consistency_check",
        "conf_thresh": conf_thresh,
        "nms_thresh": nms_thresh,
        "warmup_runs": warmup,
        "embedder": {
            "input_size_wh": list(embedder.input_size),
            "embedding_dim": int(embedder.embedding_dim),
            "runtime_version": getattr(embedder, "runtime_version", None),
        },
        "still_face": None,
        "no_face_control": None,
        "video_frames": None,
    }

    warmed = False

    if face_image is not None:
        bgr = cv2.imread(str(face_image))
        if bgr is None:
            raise RuntimeError(f"Failed to decode face image: {face_image}")
        _warmup_pair(bgr, det_int8, det_fp16, embedder, warmup)
        warmed = True

        i8_det_ms, i8_align_ms, i8_emb_ms = [], [], []
        f16_det_ms, f16_align_ms, f16_emb_ms = [], [], []
        i8_res: list[EmbeddedFaceResult] = []
        f16_res: list[EmbeddedFaceResult] = []

        for _ in range(max(1, still_runs)):
            i8_res, d8 = detect_and_embed_frame(bgr, det_int8, embedder, conf_thresh, nms_thresh)
            f16_res, d16 = detect_and_embed_frame(bgr, det_fp16, embedder, conf_thresh, nms_thresh)
            i8_det_ms.append(d8)
            f16_det_ms.append(d16)
            if i8_res:
                i8_align_ms.append(i8_res[0].align_ms)
                i8_emb_ms.append(i8_res[0].embed_ms)
            if f16_res:
                f16_align_ms.append(f16_res[0].align_ms)
                f16_emb_ms.append(f16_res[0].embed_ms)

        saved_crops: dict[str, str | None] = {"int8": None, "fp16": None}
        if crops_dir is not None:
            if i8_res:
                p_i8 = crops_dir / f"{face_image.stem}_int8_aligned.png"
                cv2.imwrite(str(p_i8), i8_res[0].aligned_crop_bgr)
                saved_crops["int8"] = str(p_i8)
            if f16_res:
                p_f16 = crops_dir / f"{face_image.stem}_fp16_aligned.png"
                cv2.imwrite(str(p_f16), f16_res[0].aligned_crop_bgr)
                saved_crops["fp16"] = str(p_f16)

        report["still_face"] = {
            "image": str(face_image),
            "image_shape_hwc": list(bgr.shape),
            "timed_runs": max(1, still_runs),
            "comparison": _compare_pair_metrics(i8_res, f16_res),
            "saved_crops": saved_crops,
            "timings": {
                "int8_detect_ms": summarize_latencies_ms(i8_det_ms),
                "fp16_detect_ms": summarize_latencies_ms(f16_det_ms),
                "int8_align_ms": summarize_latencies_ms(i8_align_ms),
                "fp16_align_ms": summarize_latencies_ms(f16_align_ms),
                "int8_embed_ms": summarize_latencies_ms(i8_emb_ms),
                "fp16_embed_ms": summarize_latencies_ms(f16_emb_ms),
            },
        }

    if no_face_image is not None:
        bgr_neg = cv2.imread(str(no_face_image))
        if bgr_neg is None:
            raise RuntimeError(f"Failed to decode no-face control image: {no_face_image}")
        if not warmed:
            _warmup_pair(bgr_neg, det_int8, det_fp16, embedder, warmup)
            warmed = True

        i8_neg, d8_neg = detect_and_embed_frame(bgr_neg, det_int8, embedder, conf_thresh, nms_thresh)
        f16_neg, d16_neg = detect_and_embed_frame(bgr_neg, det_fp16, embedder, conf_thresh, nms_thresh)
        report["no_face_control"] = {
            "image": str(no_face_image),
            "int8_num_embeddings": len(i8_neg),
            "fp16_num_embeddings": len(f16_neg),
            "int8_detect_ms": round(d8_neg, 3),
            "fp16_detect_ms": round(d16_neg, 3),
            "passed": len(i8_neg) == 0 and len(f16_neg) == 0,
        }

    if video_path is not None and frame_indices:
        target_set = sorted({int(i) for i in frame_indices if int(i) >= 0})
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        per_frame: list[dict[str, Any]] = []
        all_align_ms: list[float] = []
        all_embed_ms: list[float] = []
        seg_cosines: dict[str, list[float]] = {}
        seg_no_face_counts: dict[str, dict[str, int]] = {}

        try:
            max_idx = max(target_set)
            idx = -1
            while idx < max_idx:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                idx += 1
                if idx not in target_set:
                    continue

                if not warmed:
                    _warmup_pair(frame_bgr, det_int8, det_fp16, embedder, warmup)
                    warmed = True

                i8_res, d8 = detect_and_embed_frame(frame_bgr, det_int8, embedder, conf_thresh, nms_thresh)
                f16_res, d16 = detect_and_embed_frame(frame_bgr, det_fp16, embedder, conf_thresh, nms_thresh)
                pair = _compare_pair_metrics(i8_res, f16_res)
                seg_name = _segment_for_frame(idx, segments)

                crop_paths: dict[str, str | None] = {"int8": None, "fp16": None}
                if crops_dir is not None:
                    if i8_res:
                        p = crops_dir / f"frame_{idx:04d}_int8_aligned.png"
                        cv2.imwrite(str(p), i8_res[0].aligned_crop_bgr)
                        crop_paths["int8"] = str(p)
                    if f16_res:
                        p = crops_dir / f"frame_{idx:04d}_fp16_aligned.png"
                        cv2.imwrite(str(p), f16_res[0].aligned_crop_bgr)
                        crop_paths["fp16"] = str(p)

                for r in (i8_res[:1] + f16_res[:1]):
                    all_align_ms.append(r.align_ms)
                    all_embed_ms.append(r.embed_ms)

                if seg_name is not None:
                    if pair["paired"]:
                        seg_cosines.setdefault(seg_name, []).append(float(pair["cosine_similarity"]))
                    seg_entry = seg_no_face_counts.setdefault(
                        seg_name, {"frames": 0, "int8_embeddings": 0, "fp16_embeddings": 0}
                    )
                    seg_entry["frames"] += 1
                    seg_entry["int8_embeddings"] += len(i8_res)
                    seg_entry["fp16_embeddings"] += len(f16_res)

                per_frame.append(
                    {
                        "frame_idx": idx,
                        "segment": seg_name,
                        "comparison": pair,
                        "saved_crops": crop_paths,
                        "int8_detect_ms": round(d8, 3),
                        "fp16_detect_ms": round(d16, 3),
                        "int8_align_ms": round(i8_res[0].align_ms, 3) if i8_res else None,
                        "fp16_align_ms": round(f16_res[0].align_ms, 3) if f16_res else None,
                        "int8_embed_ms": round(i8_res[0].embed_ms, 3) if i8_res else None,
                        "fp16_embed_ms": round(f16_res[0].embed_ms, 3) if f16_res else None,
                    }
                )
        finally:
            cap.release()

        paired_cos = [f["comparison"]["cosine_similarity"] for f in per_frame if f["comparison"]["paired"]]
        seg_summary: dict[str, Any] = {}
        for seg_name, counts in seg_no_face_counts.items():
            cos_list = seg_cosines.get(seg_name, [])
            seg_summary[seg_name] = {
                **counts,
                "paired_frames": len(cos_list),
                "cosine_min": round(float(min(cos_list)), 6) if cos_list else None,
                "cosine_median": round(float(np.median(cos_list)), 6) if cos_list else None,
                "cosine_mean": round(float(np.mean(cos_list)), 6) if cos_list else None,
            }

        report["video_frames"] = {
            "video": str(video_path),
            "frame_indices": target_set,
            "paired_frames": len(paired_cos),
            "overall_paired_cosine": {
                "min": round(float(min(paired_cos)), 6) if paired_cos else None,
                "median": round(float(np.median(paired_cos)), 6) if paired_cos else None,
                "mean": round(float(np.mean(paired_cos)), 6) if paired_cos else None,
                "max": round(float(max(paired_cos)), 6) if paired_cos else None,
            },
            "alignment_latency_ms": summarize_latencies_ms(all_align_ms),
            "embedding_latency_ms": summarize_latencies_ms(all_embed_ms),
            "segments": seg_summary,
            "frames": per_frame,
        }

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrfd-compare-embeddings",
        description="Check alignment & ArcFace embedding consistency across SCRFD INT8 and FP16.",
    )
    parser.add_argument("--int8-model", required=True, type=Path, help="Path to SCRFD INT8 .rknn model.")
    parser.add_argument("--fp16-model", required=True, type=Path, help="Path to SCRFD FP16 .rknn model.")
    parser.add_argument("--embed-model", required=True, type=Path, help="Path to ArcFace ONNX model (w600k_mbf.onnx).")
    parser.add_argument("--face-image", type=Path, default=None, help="Positive face still image path.")
    parser.add_argument("--no-face-image", type=Path, default=None, help="No-face control image path.")
    parser.add_argument("--video", type=Path, default=None, help="Optional prerecorded MP4 video path.")
    parser.add_argument(
        "--frame-indices",
        type=str,
        default="0,32,64,95,96,128,160,191,200,240,280",
        help="Comma-separated frame indices to sample from --video.",
    )
    parser.add_argument(
        "--segments",
        type=str,
        default="normal:0-95,dimmed:96-191,no_face:192-287",
        help="Optional segment bounds for --video frames.",
    )
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Detection confidence threshold (default: 0.5).")
    parser.add_argument("--nms-thresh", type=float, default=0.4, help="NMS IoU threshold (default: 0.4).")
    parser.add_argument("--core-mask", default="0", choices=("auto", "0", "1", "2", "0_1", "0_1_2", "all"))
    parser.add_argument("--warmup", type=int, default=3, help="Untimed warm-up runs (default: 3).")
    parser.add_argument("--still-runs", type=int, default=10, help="Timed runs for --face-image (default: 10).")
    parser.add_argument("--crops-dir", type=Path, default=None, help="Directory to save aligned 112x112 face crops.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    detector_factory: Callable[..., SCRFDBackend] = create_backend,
    embedder_factory: Callable[[Path], FaceEmbedder] = ArcFaceOnnxEmbedder,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.face_image is None and args.no_face_image is None and args.video is None:
        parser.error("Provide at least one of --face-image, --no-face-image, or --video.")

    parsed_indices = [int(x.strip()) for x in args.frame_indices.split(",") if x.strip()] if args.video else None
    parsed_segments = parse_segment_spec(args.segments) if (args.video and args.segments) else ()

    det_int8 = detector_factory(precision="int8", model_path=args.int8_model, core_mask=args.core_mask)
    det_fp16 = detector_factory(precision="fp16", model_path=args.fp16_model, core_mask=args.core_mask)
    embedder = embedder_factory(args.embed_model)
    try:
        report = run_consistency_check(
            det_int8=det_int8,
            det_fp16=det_fp16,
            embedder=embedder,
            face_image=args.face_image,
            no_face_image=args.no_face_image,
            video_path=args.video,
            frame_indices=parsed_indices,
            segments=parsed_segments,
            conf_thresh=args.conf_thresh,
            nms_thresh=args.nms_thresh,
            warmup=args.warmup,
            still_runs=args.still_runs,
            crops_dir=args.crops_dir,
        )
    finally:
        det_int8.close()
        det_fp16.close()
        embedder.close()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
