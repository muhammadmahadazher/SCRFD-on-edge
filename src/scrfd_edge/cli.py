"""Reproducible CLI for running SCRFD-500M (INT8, FP16, or ONNX CPU) on a saved image."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2

from .backends import SCRFDBackend, create_backend
from .decoder import Detection, decode_scrfd_outputs
from .preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections
from .visualize import annotate_detections


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrfd-edge",
        description="Run SCRFD-500M (5 landmarks) on a saved image with INT8/FP16 RKNN or ONNX CPU.",
    )
    parser.add_argument(
        "--precision",
        required=True,
        choices=("int8", "fp16", "onnx"),
        help="Explicit inference precision/backend: 'int8' (RKNN), 'fp16' (RKNN), or 'onnx' (CPU reference).",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to local .rknn (for int8/fp16) or fixed 640x640 .onnx (for onnx) model file.",
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to input image file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save annotated output image (boxes + 5 landmarks + scores).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON results (detections + timings).",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=0.5,
        help="Confidence threshold for keeping detections (default: 0.5).",
    )
    parser.add_argument(
        "--nms-thresh",
        type=float,
        default=0.4,
        help="IoU threshold for greedy NMS (default: 0.4).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of untimed warm-up iterations before measurement (default: 2).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of timed iterations for model and full pipeline latency (default: 10).",
    )
    parser.add_argument(
        "--core-mask",
        default="0",
        choices=("auto", "0", "1", "2", "0_1", "0_1_2", "all"),
        help="RK3588 NPU core mask for RKNN backends (default: 0).",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=None,
        help="Optional cap on returned detections after NMS.",
    )
    return parser


def _summarize_ms(samples: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.mean(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def run_single_image(
    backend: SCRFDBackend,
    image_path: Path,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    warmup: int = 2,
    runs: int = 10,
    output_path: Path | None = None,
    max_detections: int | None = None,
) -> dict:
    """Run warm-up + timed model-only and full image-processing passes on a saved image."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"OpenCV failed to decode image: {image_path}")

    # Precompute once for warm-up and pure model inference timing
    rgb_u8, nchw_f32, letterbox = preprocess_image(bgr, DEFAULT_INPUT_SIZE)

    for _ in range(max(0, warmup)):
        _ = backend.infer_raw(rgb_u8, nchw_f32)

    # 1. Pure model inference timings (excludes preprocess and decode/remap)
    model_times_ms: list[float] = []
    raw_outputs = None
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        raw_outputs = backend.infer_raw(rgb_u8, nchw_f32)
        model_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Full image-processing timings (preprocess + model inference + decode + coordinate remap)
    full_times_ms: list[float] = []
    detections: list[Detection] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        r_u8, n_f32, lb = preprocess_image(bgr, DEFAULT_INPUT_SIZE)
        raw = backend.infer_raw(r_u8, n_f32)
        dets_model = decode_scrfd_outputs(
            raw,
            input_size=DEFAULT_INPUT_SIZE,
            conf_threshold=conf_thresh,
            nms_threshold=nms_thresh,
            max_detections=max_detections,
        )
        detections = remap_detections(dets_model, lb)
        full_times_ms.append((time.perf_counter() - t0) * 1000.0)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = annotate_detections(bgr, detections, label_prefix=f"{backend.precision}:")
        ok = cv2.imwrite(str(output_path), annotated)
        if not ok:
            raise RuntimeError(f"Failed to write annotated image: {output_path}")

    meta = getattr(backend, "metadata", None)
    return {
        "precision": backend.precision,
        "backend": backend.backend_name,
        "runtime_version": getattr(meta, "runtime_version", None),
        "driver_version": getattr(meta, "driver_version", None),
        "image": str(image_path),
        "image_shape_hwc": list(bgr.shape),
        "input_size_wh": list(DEFAULT_INPUT_SIZE),
        "conf_thresh": conf_thresh,
        "nms_thresh": nms_thresh,
        "warmup_runs": warmup,
        "timed_runs": max(1, runs),
        "output_shapes": [list(o.shape) for o in (raw_outputs or [])],
        "num_detections": len(detections),
        "detections": [d.to_dict() for d in detections],
        "timing_model_inference": _summarize_ms(model_times_ms),
        "timing_full_pipeline": _summarize_ms(full_times_ms),
        "annotated_image": str(output_path) if output_path is not None else None,
    }


def main(
    argv: Sequence[str] | None = None,
    backend_factory: Callable[..., SCRFDBackend] = create_backend,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if not (0.0 <= args.conf_thresh <= 1.0):
        parser.error("--conf-thresh must be in [0.0, 1.0]")
    if not (0.0 <= args.nms_thresh <= 1.0):
        parser.error("--nms-thresh must be in [0.0, 1.0]")
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    backend = backend_factory(
        precision=args.precision,
        model_path=args.model,
        core_mask=args.core_mask,
    )
    try:
        report = run_single_image(
            backend=backend,
            image_path=args.image,
            conf_thresh=args.conf_thresh,
            nms_thresh=args.nms_thresh,
            warmup=args.warmup,
            runs=args.runs,
            output_path=args.output,
            max_detections=args.max_detections,
        )
    finally:
        backend.close()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
