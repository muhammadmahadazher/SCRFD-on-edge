"""SCRFD-500M edge face detection with 5 landmarks for Orange Pi 5 Pro (RK3588S)."""

from .decoder import LANDMARK_NAMES, Detection, decode_scrfd_outputs, nms_boxes
from .preprocess import LetterboxInfo, preprocess_image, remap_detections

__all__ = [
    "LANDMARK_NAMES",
    "Detection",
    "LetterboxInfo",
    "decode_scrfd_outputs",
    "nms_boxes",
    "preprocess_image",
    "remap_detections",
]
