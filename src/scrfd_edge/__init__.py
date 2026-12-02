"""SCRFD-500M edge face detection with 5 landmarks for Orange Pi 5 Pro (RK3588S)."""

from .decoder import LANDMARK_NAMES, Detection, decode_scrfd_outputs, nms_boxes
from .preprocess import LetterboxInfo, preprocess_image, remap_detections
from .video import VideoSegment, parse_segment_spec, run_video, summarize_latencies_ms

__all__ = [
    "LANDMARK_NAMES",
    "Detection",
    "LetterboxInfo",
    "VideoSegment",
    "decode_scrfd_outputs",
    "nms_boxes",
    "parse_segment_spec",
    "preprocess_image",
    "remap_detections",
    "run_video",
    "summarize_latencies_ms",
]
