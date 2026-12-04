"""SCRFD-500M anchor generation, box/5-landmark decoding, confidence filtering, and NMS."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

# Canonical InsightFace 5-point facial landmark order (viewer perspective for frontal faces)
LANDMARK_NAMES: tuple[str, ...] = (
    "left_eye",
    "right_eye",
    "nose",
    "left_mouth",
    "right_mouth",
)

DEFAULT_STRIDES: tuple[int, ...] = (8, 16, 32)
DEFAULT_NUM_ANCHORS = 2


@dataclass(frozen=True)
class Detection:
    """Single face detection in pixel coordinates."""

    bbox: np.ndarray  # shape (4,) float32: [x1, y1, x2, y2]
    score: float
    landmarks: np.ndarray  # shape (5, 2) float32 in LANDMARK_NAMES order

    def to_dict(self) -> dict:
        return {
            "score": round(float(self.score), 6),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox.tolist()],
            "landmarks": {
                name: [round(float(self.landmarks[idx, 0]), 2), round(float(self.landmarks[idx, 1]), 2)]
                for idx, name in enumerate(LANDMARK_NAMES)
            },
        }


@lru_cache(maxsize=32)
def generate_anchor_centers(
    input_size: tuple[int, int] = (640, 640),
    stride: int = 8,
    num_anchors: int = DEFAULT_NUM_ANCHORS,
) -> np.ndarray:
    """Generate (fh * fw * num_anchors, 2) anchor center coordinates (cx, cy) in pixels."""
    in_w, in_h = int(input_size[0]), int(input_size[1])
    if in_w % stride != 0 or in_h % stride != 0:
        raise ValueError(f"Input size {(in_w, in_h)} must be divisible by stride {stride}.")
    fw = in_w // stride
    fh = in_h // stride
    centers = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * float(stride)
    centers = centers.reshape(-1, 2)
    if num_anchors > 1:
        centers = np.stack([centers] * num_anchors, axis=1).reshape(-1, 2)
    return centers


def distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode [left, top, right, bottom] distances from anchor centers into [x1, y1, x2, y2]."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode 5 landmark (dx, dy) offsets from anchor centers into (N, 5, 2) coordinates."""
    n = points.shape[0]
    offsets = distance.reshape(n, 5, 2)
    kps = points[:, np.newaxis, :] + offsets
    return kps.astype(np.float32)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.4) -> list[int]:
    """Greedy IoU Non-Maximum Suppression returning kept indices sorted by descending score."""
    if boxes.size == 0 or scores.size == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        denom = areas[i] + areas[rest] - inter
        iou = np.where(denom > 0.0, inter / denom, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def _group_outputs_by_stride(
    raw_outputs: Sequence[np.ndarray],
    input_size: tuple[int, int],
    strides: Sequence[int],
    num_anchors: int,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map the 9 SCRFD output tensors into {stride: (scores, bboxes, kps)} robustly."""
    if len(raw_outputs) != len(strides) * 3:
        raise ValueError(
            f"Expected {len(strides) * 3} SCRFD output tensors (scores/bboxes/kps x {len(strides)} strides), "
            f"got {len(raw_outputs)}."
        )

    in_w, in_h = int(input_size[0]), int(input_size[1])
    expected_counts = {s: (in_h // s) * (in_w // s) * num_anchors for s in strides}
    grouped: dict[int, dict[str, np.ndarray]] = {s: {} for s in strides}

    for arr in raw_outputs:
        tensor = np.asarray(arr, dtype=np.float32)
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim == 1:
            n, c = int(tensor.shape[0]), 1
            tensor = tensor.reshape(n, 1)
        elif tensor.ndim == 2:
            n, c = int(tensor.shape[0]), int(tensor.shape[1])
        else:
            raise ValueError(f"Unsupported SCRFD output tensor shape: {arr.shape}")

        matched_stride = next((s for s, cnt in expected_counts.items() if cnt == n), None)
        if matched_stride is None:
            raise ValueError(
                f"Output tensor with shape {arr.shape} (N={n}) does not match expected anchor counts "
                f"{expected_counts} for input_size={input_size}."
            )

        if c == 1:
            key = "scores"
        elif c == 4:
            key = "bboxes"
        elif c == 10:
            key = "kps"
        else:
            raise ValueError(f"Unexpected SCRFD output channel dimension {c} for shape {arr.shape}.")

        if key in grouped[matched_stride]:
            raise ValueError(f"Duplicate {key} tensor for stride {matched_stride}.")
        grouped[matched_stride][key] = tensor

    result: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in strides:
        entry = grouped[s]
        if not {"scores", "bboxes", "kps"}.issubset(entry.keys()):
            raise ValueError(f"Incomplete SCRFD outputs for stride {s}: found {sorted(entry.keys())}.")
        result[s] = (entry["scores"].reshape(-1), entry["bboxes"], entry["kps"])
    return result


def decode_scrfd_outputs(
    raw_outputs: Sequence[np.ndarray],
    input_size: tuple[int, int] = (640, 640),
    conf_threshold: float = 0.5,
    nms_threshold: float = 0.4,
    strides: Sequence[int] = DEFAULT_STRIDES,
    num_anchors: int = DEFAULT_NUM_ANCHORS,
    max_detections: int | None = None,
) -> list[Detection]:
    """Decode raw 9-tensor SCRFD-500M outputs into NMS-filtered detections in model-canvas coordinates."""
    grouped = _group_outputs_by_stride(raw_outputs, input_size, strides, num_anchors)

    all_scores: list[np.ndarray] = []
    all_boxes: list[np.ndarray] = []
    all_kps: list[np.ndarray] = []

    for stride in strides:
        scores, bbox_preds, kps_preds = grouped[stride]
        keep_mask = scores >= conf_threshold
        if not np.any(keep_mask):
            continue

        centers = generate_anchor_centers(input_size=input_size, stride=stride, num_anchors=num_anchors)
        sel_centers = centers[keep_mask]
        sel_scores = scores[keep_mask]
        sel_boxes = distance2bbox(sel_centers, bbox_preds[keep_mask] * float(stride))
        sel_kps = distance2kps(sel_centers, kps_preds[keep_mask] * float(stride))

        all_scores.append(sel_scores)
        all_boxes.append(sel_boxes)
        all_kps.append(sel_kps)

    if not all_scores:
        return []

    scores_cat = np.concatenate(all_scores, axis=0)
    boxes_cat = np.concatenate(all_boxes, axis=0)
    kps_cat = np.concatenate(all_kps, axis=0)

    keep_indices = nms_boxes(boxes_cat, scores_cat, iou_threshold=nms_threshold)
    if max_detections is not None and max_detections > 0:
        keep_indices = keep_indices[:max_detections]

    return [
        Detection(
            bbox=boxes_cat[idx].astype(np.float32),
            score=float(scores_cat[idx]),
            landmarks=kps_cat[idx].astype(np.float32),
        )
        for idx in keep_indices
    ]
