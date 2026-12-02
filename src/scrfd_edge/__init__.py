"""SCRFD-500M edge face detection, 5-landmark alignment, and ArcFace embeddings on RK3588S."""

from .align import ARCFACE_DST_112, align_face, estimate_alignment_matrix, transform_landmarks
from .consistency import compute_box_iou, detect_and_embed_frame, run_consistency_check
from .decoder import LANDMARK_NAMES, Detection, decode_scrfd_outputs, nms_boxes
from .embedder import (
    EMBED_DIM,
    EMBED_INPUT_SIZE,
    ArcFaceOnnxEmbedder,
    cosine_similarity,
    l2_normalize,
    preprocess_aligned_face,
)
from .preprocess import LetterboxInfo, preprocess_image, remap_detections
from .video import VideoSegment, parse_segment_spec, run_video, summarize_latencies_ms

__all__ = [
    "ARCFACE_DST_112",
    "EMBED_DIM",
    "EMBED_INPUT_SIZE",
    "LANDMARK_NAMES",
    "ArcFaceOnnxEmbedder",
    "Detection",
    "LetterboxInfo",
    "VideoSegment",
    "align_face",
    "compute_box_iou",
    "cosine_similarity",
    "decode_scrfd_outputs",
    "detect_and_embed_frame",
    "estimate_alignment_matrix",
    "l2_normalize",
    "nms_boxes",
    "parse_segment_spec",
    "preprocess_aligned_face",
    "preprocess_image",
    "remap_detections",
    "run_consistency_check",
    "run_video",
    "summarize_latencies_ms",
    "transform_landmarks",
]
