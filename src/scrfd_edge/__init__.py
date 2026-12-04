"""SCRFD-on-edge face detection, 5-landmark alignment, ArcFace embeddings, CPU FAISS gallery, and local web app."""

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
from .gallery import (
    LABEL_NO_FACE,
    LABEL_UNKNOWN,
    OUTCOME_MATCH,
    OUTCOME_NO_FACE,
    OUTCOME_UNKNOWN,
    FaissFaceGallery,
    GalleryMatch,
    no_face_match,
)
from .preprocess import LetterboxInfo, preprocess_image, preprocess_image_nchw, remap_detections
from .tracking import CausalFaceTracker, compute_similarity_landmark_instability
from .video import VideoSegment, parse_segment_spec, run_video, summarize_latencies_ms

__all__ = [
    "ARCFACE_DST_112",
    "EMBED_DIM",
    "EMBED_INPUT_SIZE",
    "LABEL_NO_FACE",
    "LABEL_UNKNOWN",
    "LANDMARK_NAMES",
    "OUTCOME_MATCH",
    "OUTCOME_NO_FACE",
    "OUTCOME_UNKNOWN",
    "ArcFaceOnnxEmbedder",
    "CausalFaceTracker",
    "Detection",
    "FaissFaceGallery",
    "GalleryMatch",
    "LetterboxInfo",
    "VideoSegment",
    "align_face",
    "compute_box_iou",
    "compute_similarity_landmark_instability",
    "cosine_similarity",
    "decode_scrfd_outputs",
    "detect_and_embed_frame",
    "estimate_alignment_matrix",
    "l2_normalize",
    "nms_boxes",
    "no_face_match",
    "parse_segment_spec",
    "preprocess_aligned_face",
    "preprocess_image",
    "preprocess_image_nchw",
    "remap_detections",
    "run_consistency_check",
    "run_video",
    "summarize_latencies_ms",
    "transform_landmarks",
]
