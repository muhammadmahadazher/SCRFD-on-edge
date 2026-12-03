#!/usr/bin/env python3
"""Separate GPU FP16-to-FP32 adaptive-retry benchmark (keeps NPU INT8-to-FP16 benchmark intact).

Evaluates four comparable modes at matched retry budgets using separate tuning and evaluation clips:
  1. always_fp16 (Mali-G610 Vulkan FP16)
  2. always_fp32 (CPU ONNX FP32 or Mali-G610 Vulkan FP32)
  3. fp16_conf_retry (FP16 primary + confidence-based FP32 retry)
  4. fp16_conf_landmark_retry (FP16 primary + confidence & temporal landmark-stability FP32 retry)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrfd_edge.adaptive import (
    MODE_ALWAYS_FP16,
    MODE_ALWAYS_INT8,
    MODE_INT8_CONF_LANDMARK_RETRY,
    MODE_INT8_CONF_RETRY,
    RetryPolicyConfig,
    calibrate_matched_retry_thresholds,
    run_adaptive_video,
)
from scrfd_edge.backends import NcnnVulkanBackend, OnnxCpuBackend, SCRFDBackend
from scrfd_edge.embedder import ArcFaceOnnxEmbedder
from scrfd_edge.gallery import FaissFaceGallery, enroll_directory_into_gallery, enroll_image_into_gallery
from scrfd_edge.video import parse_segment_spec

MODE_LABELS = {
    MODE_ALWAYS_INT8: "always_fp16",
    MODE_ALWAYS_FP16: "always_fp32",
    MODE_INT8_CONF_RETRY: "fp16_conf_retry",
    MODE_INT8_CONF_LANDMARK_RETRY: "fp16_conf_landmark_retry",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run-gpu-fp16-fp32-benchmark",
        description="Evaluate Mali Vulkan FP16 -> FP32 adaptive retries with separate tune/eval clips.",
    )
    p.add_argument("--ncnn-param", required=True, type=Path, help="PNNX-converted SCRFD .ncnn.param path.")
    p.add_argument("--ncnn-bin", type=Path, default=None, help="Optional .ncnn.bin path (defaults to param stem).")
    p.add_argument("--fp32-backend", choices=("cpu_onnx", "mali_vulkan"), default="cpu_onnx")
    p.add_argument("--onnx-model", type=Path, default=None, help="SCRFD ONNX model for cpu_onnx FP32 retry.")
    p.add_argument("--embed-model", required=True, type=Path, help="ArcFace ONNX CPU embedder.")
    p.add_argument("--tune-video", required=True, type=Path, help="Separate MP4 clip for tuning retry thresholds.")
    p.add_argument("--eval-video", required=True, type=Path, help="Separate MP4 clip for evaluation.")
    p.add_argument(
        "--allow-same-clip-smoke",
        action="store_true",
        help="Allow tune==eval only for hardware smoke tests (marks scientific evaluation pending).",
    )
    p.add_argument("--enroll", action="append", default=[], help="'label=path/to/img.png' (repeatable, local).")
    p.add_argument("--enroll-dir", type=Path, default=None)
    p.add_argument("--match-thresh", type=float, default=0.45)
    p.add_argument("--conf-thresh", type=float, default=0.50)
    p.add_argument("--nms-thresh", type=float, default=0.40)
    p.add_argument("--target-retry-rate", type=float, default=0.15)
    p.add_argument("--max-retry-rate", type=float, default=0.25)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--frame-step", type=int, default=1)
    p.add_argument("--segments", type=str, default="normal:0-95,dimmed:96-191,no_face:192-287")
    p.add_argument("--gt-segments", type=str, default="")
    p.add_argument("--unenrolled-segments", type=str, default="")
    p.add_argument("--json-out", type=Path, default=None)
    return p


def _parse_kv(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _summarize_mode(label: str, raw: dict[str, Any]) -> dict[str, Any]:
    ev = raw["evaluation"]
    enrolled_frames = int(ev.get("enrolled_eval_frames") or 0)
    # Missed faces on segments expected to have a face (enrolled + unenrolled)
    expected_face_frames = enrolled_frames + int(ev.get("unenrolled_eval_frames") or 0)
    detected_face_frames = int(raw["face_frames"]) - int(ev.get("no_face_false_positives") or 0)
    missed_faces = max(0, expected_face_frames - detected_face_frames) if expected_face_frames > 0 else None
    return {
        "mode": label,
        "processed_frames": raw["processed_frames"],
        "face_frames": raw["face_frames"],
        "missed_faces": missed_faces,
        "correct_rank1_identifications": ev.get("correct_rank1_identifications"),
        "false_identifications_unenrolled": ev.get("false_identifications_unenrolled"),
        "no_face_outcomes_correct": ev.get("no_face_outcomes_correct"),
        "retry_rate_over_face_frames": raw["retries"]["rate_over_face_frames"],
        "retries_executed": raw["retries"]["executed"],
        "retry_reasons": raw["retries"]["reasons"],
        "end_to_end_fps": raw["wall_clock_throughput"]["wall_clock_fps"],
        "end_to_end_median_ms": raw["stage_timings_ms"]["end_to_end_frame"]["median_ms"],
        "end_to_end_p95_ms": raw["stage_timings_ms"]["end_to_end_frame"]["p95_ms"],
        "detector_p95_ms": raw["stage_timings_ms"]["detector_total"]["p95_ms"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tune_video.resolve() == args.eval_video.resolve() and not args.allow_same_clip_smoke:
        raise SystemExit(
            "Error: --tune-video and --eval-video must be separate clips "
            "(or pass --allow-same-clip-smoke for a smoke test only)."
        )

    det_fp16: SCRFDBackend = NcnnVulkanBackend(param_path=args.ncnn_param, bin_path=args.ncnn_bin, precision="fp16")
    det_fp32: SCRFDBackend
    if args.fp32_backend == "mali_vulkan":
        det_fp32 = NcnnVulkanBackend(param_path=args.ncnn_param, bin_path=args.ncnn_bin, precision="fp32")
    else:
        if args.onnx_model is None:
            raise SystemExit("--onnx-model is required when --fp32-backend=cpu_onnx.")
        det_fp32 = OnnxCpuBackend(model_path=args.onnx_model, intra_op_num_threads=4)

    embedder = ArcFaceOnnxEmbedder(args.embed_model)
    try:
        gallery = FaissFaceGallery(dim=int(embedder.embedding_dim))
        if args.enroll_dir is not None:
            enroll_directory_into_gallery(gallery, args.enroll_dir, det_fp32, embedder, args.conf_thresh, args.nms_thresh)
        for spec in args.enroll:
            lbl, path_s = spec.split("=", 1)
            enroll_image_into_gallery(gallery, lbl.strip(), Path(path_s.strip()), det_fp32, embedder, args.conf_thresh, args.nms_thresh)

        segments = parse_segment_spec(args.segments) if args.segments else ()
        gt_map = _parse_kv(args.gt_segments) if args.gt_segments else None
        unenrolled = [s.strip() for s in args.unenrolled_segments.split(",") if s.strip()]

        # Tune retry thresholds on tune_video using FP16 primary
        tune_res = run_adaptive_video(
            video_path=args.tune_video,
            policy=RetryPolicyConfig(mode=MODE_ALWAYS_INT8),
            det_int8=det_fp16,
            det_fp16=None,
            embedder=embedder,
            gallery=gallery,
            match_threshold=args.match_thresh,
            conf_thresh=args.conf_thresh,
            nms_thresh=args.nms_thresh,
            warmup=args.warmup,
            frame_step=args.frame_step,
        )
        cal = calibrate_matched_retry_thresholds(
            tuning_scores=tune_res["calibration_telemetry"]["int8_face_scores"],
            tuning_instabilities=tune_res["calibration_telemetry"]["int8_face_instabilities"],
            target_retry_rate=args.target_retry_rate,
        )

        combo_instab = cal["conf_plus_landmark"]["landmark_instability_thresh"]
        policies = [
            RetryPolicyConfig(mode=MODE_ALWAYS_INT8),
            RetryPolicyConfig(mode=MODE_ALWAYS_FP16),
            RetryPolicyConfig(
                mode=MODE_INT8_CONF_RETRY,
                conf_retry_thresh=float(cal["conf_only"]["conf_retry_thresh"]),
                max_retry_rate=args.max_retry_rate,
            ),
            RetryPolicyConfig(
                mode=MODE_INT8_CONF_LANDMARK_RETRY,
                conf_retry_thresh=float(cal["conf_plus_landmark"]["conf_retry_thresh"]),
                landmark_instability_thresh=float(combo_instab) if combo_instab is not None else 0.015,
                max_retry_rate=args.max_retry_rate,
            ),
        ]

        modes_out: dict[str, Any] = {}
        for pol in policies:
            res = run_adaptive_video(
                video_path=args.eval_video,
                policy=pol,
                det_int8=det_fp16,
                det_fp16=det_fp32,
                embedder=embedder,
                gallery=gallery,
                match_threshold=args.match_thresh,
                conf_thresh=args.conf_thresh,
                nms_thresh=args.nms_thresh,
                warmup=args.warmup,
                frame_step=args.frame_step,
                segments=segments,
                ground_truth_by_segment=gt_map,
                unenrolled_segments=unenrolled,
            )
            lbl = MODE_LABELS[pol.mode]
            modes_out[lbl] = _summarize_mode(lbl, res)

        multi_person_ready = len(gallery.unique_identities) >= 2 and bool(unenrolled) and (
            args.tune_video.resolve() != args.eval_video.resolve()
        )
        report = {
            "benchmark_type": "gpu_fp16_to_fp32_adaptive_retry",
            "primary_backend": f"{det_fp16.backend_name} ({getattr(det_fp16, 'device_name', 'Mali')})",
            "retry_backend": det_fp32.backend_name,
            "tune_video": str(args.tune_video),
            "eval_video": str(args.eval_video),
            "gallery_identities": gallery.unique_identities,
            "multi_person_lighting_distance_eval_status": (
                "evaluated" if multi_person_ready else "pending (provide >=2 consenting enrolled + >=1 unenrolled clips across lighting/distances)"
            ),
            "calibration": cal,
            "modes": modes_out,
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        det_fp16.close()
        det_fp32.close()


if __name__ == "__main__":
    raise SystemExit(main())
