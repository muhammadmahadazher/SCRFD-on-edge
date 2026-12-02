"""Image preprocessing and coordinate remapping for fixed 640x640 SCRFD-500M."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_INPUT_SIZE = (640, 640)  # (width, height)
NORM_MEAN = 127.5
NORM_STD = 128.0


@dataclass(frozen=True)
class LetterboxInfo:
    """Geometry needed to map coordinates between model canvas and original image."""

    orig_width: int
    orig_height: int
    input_width: int
    input_height: int
    resized_width: int
    resized_height: int
    scale_x: float
    scale_y: float
    pad_x: int = 0
    pad_y: int = 0


def preprocess_image(
    bgr_image: np.ndarray,
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray, LetterboxInfo]:
    """Letterbox-resize a BGR image to fixed input_size with InsightFace SCRFD contract.

    Contract:
    - Aspect-preserving resize to fit within (input_width, input_height), top-left anchored
      with zero padding on the right/bottom.
    - Color conversion BGR -> RGB.
    - Returns:
      - rgb_uint8: (H, W, 3) uint8 RGB canvas (for RKNN with baked mean/std).
      - nchw_float32: (1, 3, H, W) float32 tensor normalized by (pixel - 127.5) / 128.0
        (for ONNX Runtime CPU reference).
      - info: LetterboxInfo for exact inverse coordinate remapping.
    """
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image array (H, W, 3).")

    orig_h, orig_w = int(bgr_image.shape[0]), int(bgr_image.shape[1])
    in_w, in_h = int(input_size[0]), int(input_size[1])
    if orig_h <= 0 or orig_w <= 0 or in_w <= 0 or in_h <= 0:
        raise ValueError("Image and input dimensions must be positive.")

    im_ratio = float(orig_h) / float(orig_w)
    model_ratio = float(in_h) / float(in_w)
    if im_ratio > model_ratio:
        new_h = in_h
        new_w = max(1, int(round(new_h / im_ratio)))
    else:
        new_w = in_w
        new_h = max(1, int(round(new_w * im_ratio)))

    new_w = min(new_w, in_w)
    new_h = min(new_h, in_h)

    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas_bgr = np.zeros((in_h, in_w, 3), dtype=np.uint8)
    canvas_bgr[:new_h, :new_w, :] = resized

    rgb_uint8 = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    nchw_float32 = (rgb_uint8.astype(np.float32) - NORM_MEAN) / NORM_STD
    nchw_float32 = np.transpose(nchw_float32, (2, 0, 1))[np.newaxis, ...]
    nchw_float32 = np.ascontiguousarray(nchw_float32, dtype=np.float32)

    info = LetterboxInfo(
        orig_width=orig_w,
        orig_height=orig_h,
        input_width=in_w,
        input_height=in_h,
        resized_width=new_w,
        resized_height=new_h,
        scale_x=float(new_w) / float(orig_w),
        scale_y=float(new_h) / float(orig_h),
        pad_x=0,
        pad_y=0,
    )
    return rgb_uint8, nchw_float32, info


def remap_boxes(boxes: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map [x1, y1, x2, y2] boxes from model canvas back to original image pixels."""
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    out = boxes.astype(np.float32, copy=True)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - info.pad_x) / info.scale_x, 0.0, float(info.orig_width))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - info.pad_y) / info.scale_y, 0.0, float(info.orig_height))
    return out


def remap_landmarks(landmarks: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map (N, 5, 2) landmarks from model canvas back to original image pixels."""
    if landmarks.size == 0:
        return landmarks.reshape(0, 5, 2).astype(np.float32)
    out = landmarks.astype(np.float32, copy=True)
    out[:, :, 0] = np.clip((out[:, :, 0] - info.pad_x) / info.scale_x, 0.0, float(info.orig_width))
    out[:, :, 1] = np.clip((out[:, :, 1] - info.pad_y) / info.scale_y, 0.0, float(info.orig_height))
    return out


def remap_detections(detections: list, info: LetterboxInfo) -> list:
    """Return new Detection instances with boxes and 5 landmarks remapped to original image coords."""
    if not detections:
        return []
    from .decoder import Detection

    boxes = np.stack([d.bbox for d in detections], axis=0)
    kps = np.stack([d.landmarks for d in detections], axis=0)
    boxes_orig = remap_boxes(boxes, info)
    kps_orig = remap_landmarks(kps, info)
    return [
        Detection(
            bbox=boxes_orig[i],
            score=float(detections[i].score),
            landmarks=kps_orig[i],
        )
        for i in range(len(detections))
    ]
