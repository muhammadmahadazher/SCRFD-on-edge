#!/usr/bin/env python3
"""Run and compare all 4 adaptive-precision face recognition modes on prerecorded MP4 inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrfd_edge.adaptive import (
    ALL_MODES,
    MODE_ALWAYS_INT8,
    MODE_INT8_CONF_LANDMARK_RETRY,
    MODE_INT8_CONF_RETRY,
    RetryPolicyConfig,
    calibrate_matched_retry_thresholds,
    run_adaptive_video,
)
from scrfd_edge.backends import SCRFDBackend, create_backend
from scrfd_edge.embedder import ArcFaceOnnxEmbedder, FaceEmbedder
from scrfd_edge.gallery import (
    FaissFaceGallery,
    enroll_directory_into_gallery,
    enroll_image_into_gallery,
)
from scrfd_edge.video import parse_segment_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run-adaptive-benchmark",
        description="Compare always_int8, always_fp16, int8_conf_retry, and int8_conf_landmark_retry on MP4 inputs.",
    )
    parser.add_argument("--int8-model", required=True, type=Path)
    parser.add_argument("--fp16-model", required=True, type=Path)
    parser.add_argument("--embed-model", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path, help="Prerecorded MP4 test video.")
    parser.add_argument(
        "--tune-video",
        type=Path,
        default=None,
        help="Optional separate MP4 clip used to tune matched retry-rate thresholds.",
    )
    parser.add_argument(
        "--enroll",
        action="append",
        default=[],
        help="Enroll identity via 'label=path/to/image.png' (repeatable; kept local).",
    )
    parser.add_argument(
        "--enroll-dir",
        type=Path,
        default=None,
        help="Optional local directory structured as <enroll_dir>/<identity>/*.png|jpg.",
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=None,
        help="Optional path to load (or save if enrolling) a local FAISS gallery.",
    )
    parser.add_argument("--match-thresh", type=float, default=0.45, help="FAISS cosine match threshold (default: 0.45).")
    parser.add_argument("--conf-thresh", type=float, default=0.50, help="SCRFD detection confidence threshold.")
    parser.add_argument("--nms-thresh", type=float, default=0.40, help="SCRFD NMS IoU threshold.")
    parser.add_argument("--core-mask", default="0", choices=("auto", "0", "1", "2", "0_1", "0_1_2", "all"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--segments",
        type=str,
        default="normal:0-95,dimmed:96-191,no_face:192-287",
        help="Segment definitions for --video.",
    )
    parser.add_argument(
        "--gt-segments",
        type=str,
        default="",
        help="Optional ground-truth segment labels, e.g. 'normal=astronaut,dimmed=astronaut'.",
    )
    parser.add_argument(
        "--unenrolled-segments",
        type=str,
        default="",
        help="Optional comma-separated segment names containing an unenrolled person.",
    )
    parser.add_argument("--target-retry-rate", type=float, default=0.15, help="Matched retry rate when tuning.")
    parser.add_argument("--conf-retry-thresh", type=float, default=0.78)
    parser.add_argument("--combo-conf-retry-thresh", type=float, default=0.75)
    parser.add_argument("--landmark-instability-thresh", type=float, default=0.008)
    parser.add_argument("--max-retry-rate", type=float, default=0.25, help="Hard cap on retry fraction.")
    parser.add_argument("--save-videos-dir", type=Path, default=None, help="Optional dir for annotated MP4s.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON benchmark report path.")
    parser.add_argument("--include-telemetry", action="store_true", help="Include raw per-frame calibration arrays.")
    return parser


def _parse_kv_map(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(
    argv: Sequence[str] | None = None,
    detector_factory: Callable[..., SCRFDBackend] = create_backend,
    embedder_factory: Callable[[Path], FaceEmbedder] = ArcFaceOnnxEmbedder,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    det_int8 = detector_factory(precision="int8", model_path=args.int8_model, core_mask=args.core_mask)
    det_fp16 = detector_factory(precision="fp16", model_path=args.fp16_model, core_mask=args.core_mask)
    embedder = embedder_factory(args.embed_model)

    try:
        if args.gallery_dir is not None and (args.gallery_dir / "index.faiss").is_file() and not args.enroll and not args.enroll_dir:
            gallery = FaissFaceGallery.load(args.gallery_dir)
        else:
            gallery = FaissFaceGallery(dim=int(embedder.embedding_dim))
            if args.enroll_dir is not None:
                enroll_directory_into_gallery(
                    gallery, args.enroll_dir, det_fp16, embedder, args.conf_thresh, args.nms_thresh
                )
            for item in args.enroll:
                label, path_str = item.split("=", 1)
                enroll_image_into_gallery(
                    gallery, label.strip(), Path(path_str.strip()), det_fp16, embedder, args.conf_thresh, args.nms_thresh
                )
            if args.gallery_dir is not None:
                gallery.save(args.gallery_dir)

        segments = parse_segment_spec(args.segments) if args.segments else ()
        gt_map = _parse_kv_map(args.gt_segments) if args.gt_segments else None
        unenrolled_list = [s.strip() for s in args.unenrolled_segments.split(",") if s.strip()]

        calibration: dict[str, Any] | None = None
        conf_only_thresh = args.conf_retry_thresh
        combo_conf_thresh = args.combo_conf_retry_thresh
        combo_instab_thresh = args.landmark_instability_thresh

        if args.tune_video is not None:
            tune_res = run_adaptive_video(
                video_path=args.tune_video,
                policy=RetryPolicyConfig(mode=MODE_ALWAYS_INT8),
                det_int8=det_int8,
                det_fp16=None,
                embedder=embedder,
                gallery=gallery,
                match_threshold=args.match_thresh,
                conf_thresh=args.conf_thresh,
                nms_thresh=args.nms_thresh,
                warmup=args.warmup,
                frame_step=args.frame_step,
            )
            tel = tune_res["calibration_telemetry"]
            calibration = calibrate_matched_retry_thresholds(
                tel["int8_face_scores"],
                tel["int8_face_instabilities"],
                target_retry_rate=args.target_retry_rate,
            )
            conf_only_thresh = float(calibration["conf_only"]["conf_retry_thresh"])
            combo_conf_thresh = float(calibration["conf_plus_landmark"]["conf_retry_thresh"])
            if calibration["conf_plus_landmark"]["landmark_instability_thresh"] is not None:
                combo_instab_thresh = float(calibration["conf_plus_landmark"]["landmark_instability_thresh"])

        policies = [
            RetryPolicyConfig(mode=ALL_MODES[0]),
            RetryPolicyConfig(mode=ALL_MODES[1]),
            RetryPolicyConfig(
                mode=MODE_INT8_CONF_RETRY,
                conf_retry_thresh=conf_only_thresh,
                max_retry_rate=args.max_retry_rate,
            ),
            RetryPolicyConfig(
                mode=MODE_INT8_CONF_LANDMARK_RETRY,
                conf_retry_thresh=combo_conf_thresh,
                landmark_instability_thresh=combo_instab_thresh,
                max_retry_rate=args.max_retry_rate,
            ),
        ]

        mode_results: dict[str, Any] = {}
        for pol in policies:
            out_vid = (args.save_videos_dir / f"adaptive_{pol.mode}.mp4") if args.save_videos_dir else None
            res = run_adaptive_video(
                video_path=args.video,
                policy=pol,
                det_int8=det_int8,
                det_fp16=det_fp16,
                embedder=embedder,
                gallery=gallery,
                match_threshold=args.match_thresh,
                conf_thresh=args.conf_thresh,
                nms_thresh=args.nms_thresh,
                warmup=args.warmup,
                frame_step=args.frame_step,
                start_frame=args.start_frame,
                max_frames=args.max_frames,
                segments=segments,
                ground_truth_by_segment=gt_map,
                unenrolled_segments=unenrolled_list,
                output_video=out_vid,
            )
            if not args.include_telemetry:
                res.pop("calibration_telemetry", None)
            mode_results[pol.mode] = res

        summary = {
            "video": str(args.video),
            "tune_video": str(args.tune_video) if args.tune_video else None,
            "gallery_size": gallery.size,
            "gallery_identities": gallery.unique_identities,
            "match_threshold": args.match_thresh,
            "conf_thresh": args.conf_thresh,
            "nms_thresh": args.nms_thresh,
            "frame_step": args.frame_step,
            "calibration": calibration,
            "modes": mode_results,
        }
    finally:
        det_int8.close()
        det_fp16.close()
        embedder.close()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
