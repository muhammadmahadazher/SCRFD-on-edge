"""Local MP4 video processing, latency percentiles, and per-segment detection metrics."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .backends import SCRFDBackend
from .decoder import Detection, decode_scrfd_outputs
from .preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections
from .visualize import annotate_detections


@dataclass(frozen=True)
class VideoSegment:
    """Inclusive frame-index range [start_frame, end_frame] for segment-level reporting."""

    name: str
    start_frame: int
    end_frame: int


def summarize_latencies_ms(samples: Sequence[float]) -> dict[str, float]:
    """Compute mean, median, p95, min, and max latency in milliseconds."""
    if not samples:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def parse_segment_spec(spec: str) -> list[VideoSegment]:
    """Parse 'name:start-end,name2:start2-end2' inclusive frame-range specification."""
    segments: list[VideoSegment] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid segment spec {part!r}; expected 'name:start-end'.")
        name, bounds = part.split(":", 1)
        if "-" not in bounds:
            raise ValueError(f"Invalid segment range {bounds!r}; expected 'start-end'.")
        s_str, e_str = bounds.split("-", 1)
        start_f = int(s_str.strip())
        end_f = int(e_str.strip())
        if start_f < 0 or end_f < start_f:
            raise ValueError(f"Invalid frame bounds [{start_f}, {end_f}] for segment {name!r}.")
        segments.append(VideoSegment(name=name.strip(), start_frame=start_f, end_frame=end_f))
    if not segments:
        raise ValueError("Segment specification produced zero segments.")
    return segments


def load_segments_from_json(json_path: Path, source_fps: float, total_frames: int) -> list[VideoSegment]:
    """Load segment definitions from JSON (supports frame ranges or second ranges)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    raw_list: Any = data.get("segments", data) if isinstance(data, dict) else data
    if not isinstance(raw_list, list):
        raise ValueError(f"Expected a list of segments or {{'segments': [...]}} in {json_path}")

    segments: list[VideoSegment] = []
    for item in raw_list:
        name = str(item["name"])
        if "start_frame" in item and "end_frame" in item:
            start_f = int(item["start_frame"])
            end_f = int(item["end_frame"])
        elif "start_frame" in item and "end_frame_exclusive" in item:
            start_f = int(item["start_frame"])
            end_f = int(item["end_frame_exclusive"]) - 1
        elif "start_sec" in item and "end_sec" in item:
            fps = source_fps if source_fps > 0 else 30.0
            start_f = int(round(float(item["start_sec"]) * fps))
            end_f = max(start_f, int(round(float(item["end_sec"]) * fps)) - 1)
        else:
            raise ValueError(f"Segment entry {item!r} must specify frame or second bounds.")

        if total_frames > 0:
            end_f = min(end_f, total_frames - 1)
        segments.append(VideoSegment(name=name, start_frame=start_f, end_frame=end_f))
    return segments


def _assign_segment(frame_idx: int, segments: Sequence[VideoSegment]) -> str | None:
    for seg in segments:
        if seg.start_frame <= frame_idx <= seg.end_frame:
            return seg.name
    return None


def _draw_video_hud(
    frame_bgr: np.ndarray,
    precision: str,
    frame_idx: int,
    num_dets: int,
    det_ms: float,
    segment_name: str | None,
) -> np.ndarray:
    seg_tag = f" | seg:{segment_name}" if segment_name else ""
    text = f"{precision.upper()} | f:{frame_idx} | faces:{num_dets} | det:{det_ms:.1f}ms{seg_tag}"
    cv2.rectangle(frame_bgr, (6, 6), (min(frame_bgr.shape[1] - 6, 12 + len(text) * 9), 32), (0, 0, 0), -1)
    cv2.putText(
        frame_bgr,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


def run_video(
    backend: SCRFDBackend,
    video_path: Path,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    warmup: int = 3,
    frame_step: int = 1,
    start_frame: int = 0,
    max_frames: int | None = None,
    output_path: Path | None = None,
    segments: Sequence[VideoSegment] | None = None,
    segments_json: Path | None = None,
    max_detections: int | None = None,
) -> dict:
    """Run SCRFD-500M on a local MP4 video, saving an annotated MP4 and detailed metrics."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if frame_step < 1:
        raise ValueError("--frame-step must be >= 1")
    if start_frame < 0:
        raise ValueError("--start-frame must be >= 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    writer: cv2.VideoWriter | None = None
    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        resolved_segments: list[VideoSegment] = []
        if segments is not None:
            resolved_segments = list(segments)
        elif segments_json is not None:
            resolved_segments = load_segments_from_json(segments_json, source_fps, source_frame_count)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            out_fps = (source_fps / float(frame_step)) if source_fps > 0.0 else 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (frame_w, frame_h))
            if not writer.isOpened():
                raise RuntimeError(f"OpenCV VideoWriter failed to open output video: {output_path}")

        detector_latencies_ms: list[float] = []
        full_latencies_ms: list[float] = []
        total_detections = 0
        frames_with_detections = 0
        warmed_up = False
        frames_read = 0
        processed_frames = 0
        selected_indices: list[int] = []

        # Per-segment accumulators preserving segment declaration order
        seg_buckets: dict[str, dict[str, Any]] = {
            seg.name: {
                "start_frame": seg.start_frame,
                "end_frame": seg.end_frame,
                "frames_processed": 0,
                "frames_with_detections": 0,
                "total_detections": 0,
                "max_detections_in_frame": 0,
                "top1_scores": [],
                "detector_latencies_ms": [],
                "full_latencies_ms": [],
            }
            for seg in resolved_segments
        }

        frame_idx = -1
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frame_idx += 1
            frames_read += 1

            if frame_idx < start_frame:
                continue
            if (frame_idx - start_frame) % frame_step != 0:
                continue
            if max_frames is not None and processed_frames >= max_frames:
                break

            if not warmed_up:
                rgb_w, nchw_w, _ = preprocess_image(frame_bgr, DEFAULT_INPUT_SIZE)
                for _ in range(max(0, warmup)):
                    _ = backend.infer_raw(rgb_w, nchw_w)
                warmed_up = True

            t_full_0 = time.perf_counter()
            rgb_u8, nchw_f32, lb = preprocess_image(frame_bgr, DEFAULT_INPUT_SIZE)

            t_det_0 = time.perf_counter()
            raw_outputs = backend.infer_raw(rgb_u8, nchw_f32)
            det_ms = (time.perf_counter() - t_det_0) * 1000.0

            dets_model = decode_scrfd_outputs(
                raw_outputs,
                input_size=DEFAULT_INPUT_SIZE,
                conf_threshold=conf_thresh,
                nms_threshold=nms_thresh,
                max_detections=max_detections,
            )
            detections: list[Detection] = remap_detections(dets_model, lb)
            full_ms = (time.perf_counter() - t_full_0) * 1000.0

            processed_frames += 1
            selected_indices.append(frame_idx)
            detector_latencies_ms.append(det_ms)
            full_latencies_ms.append(full_ms)

            n_det = len(detections)
            total_detections += n_det
            if n_det > 0:
                frames_with_detections += 1

            seg_name = _assign_segment(frame_idx, resolved_segments)
            if seg_name is not None:
                b = seg_buckets[seg_name]
                b["frames_processed"] += 1
                b["total_detections"] += n_det
                if n_det > 0:
                    b["frames_with_detections"] += 1
                    b["max_detections_in_frame"] = max(b["max_detections_in_frame"], n_det)
                    b["top1_scores"].append(float(detections[0].score))
                b["detector_latencies_ms"].append(det_ms)
                b["full_latencies_ms"].append(full_ms)

            if writer is not None:
                annotated = annotate_detections(frame_bgr, detections, label_prefix=f"{backend.precision}:")
                annotated = _draw_video_hud(annotated, backend.precision, frame_idx, n_det, det_ms, seg_name)
                writer.write(annotated)

        total_full_s = sum(full_latencies_ms) / 1000.0
        total_det_s = sum(detector_latencies_ms) / 1000.0
        measured_processing_fps = round(processed_frames / total_full_s, 3) if total_full_s > 0 else 0.0
        measured_detector_fps = round(processed_frames / total_det_s, 3) if total_det_s > 0 else 0.0

        segment_report: dict[str, dict[str, Any]] = {}
        for name, b in seg_buckets.items():
            scores = b["top1_scores"]
            segment_report[name] = {
                "start_frame": b["start_frame"],
                "end_frame": b["end_frame"],
                "frames_processed": b["frames_processed"],
                "frames_with_detections": b["frames_with_detections"],
                "total_detections": b["total_detections"],
                "max_detections_in_frame": b["max_detections_in_frame"],
                "mean_top1_score": round(float(np.mean(scores)), 6) if scores else None,
                "detector_latency_ms": summarize_latencies_ms(b["detector_latencies_ms"]),
                "full_pipeline_latency_ms": summarize_latencies_ms(b["full_latencies_ms"]),
            }

        meta = getattr(backend, "metadata", None)
        return {
            "mode": "video",
            "precision": backend.precision,
            "backend": backend.backend_name,
            "runtime_version": getattr(meta, "runtime_version", None),
            "driver_version": getattr(meta, "driver_version", None),
            "video": str(video_path),
            "frame_shape_hwc": [frame_h, frame_w, 3],
            "input_size_wh": list(DEFAULT_INPUT_SIZE),
            "conf_thresh": conf_thresh,
            "nms_thresh": nms_thresh,
            "warmup_runs": warmup,
            "frame_selection": {
                "start_frame": start_frame,
                "frame_step": frame_step,
                "max_frames": max_frames,
                "first_processed_frame": selected_indices[0] if selected_indices else None,
                "last_processed_frame": selected_indices[-1] if selected_indices else None,
            },
            "source_fps": round(source_fps, 3),
            "source_frame_count": source_frame_count if source_frame_count > 0 else frames_read,
            "processed_frames": processed_frames,
            "measured_processing_fps": measured_processing_fps,
            "measured_detector_fps": measured_detector_fps,
            "total_detections": total_detections,
            "frames_with_detections": frames_with_detections,
            "detector_latency_ms": summarize_latencies_ms(detector_latencies_ms),
            "full_pipeline_latency_ms": summarize_latencies_ms(full_latencies_ms),
            "segments": segment_report,
            "annotated_video": str(output_path) if output_path is not None else None,
        }
    finally:
        cap.release()
        if writer is not None:
            writer.release()
