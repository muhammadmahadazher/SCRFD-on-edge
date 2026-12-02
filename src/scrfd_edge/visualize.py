"""Visualization helpers for SCRFD bounding boxes, scores, and 5 facial landmarks."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .decoder import LANDMARK_NAMES, Detection

# BGR colors for canonical 5-point landmark order:
# left_eye, right_eye, nose, left_mouth, right_mouth
LANDMARK_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 128, 0),   # left_eye: blue-ish
    (0, 255, 255),   # right_eye: yellow
    (0, 255, 0),     # nose: green
    (255, 0, 255),   # left_mouth: magenta
    (0, 128, 255),   # right_mouth: orange
)


def annotate_detections(
    bgr_image: np.ndarray,
    detections: Sequence[Detection],
    label_prefix: str = "",
) -> np.ndarray:
    """Return a copy of bgr_image annotated with face boxes, scores, and 5 landmarks."""
    canvas = bgr_image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox.tolist()]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)

        tag = f"{label_prefix}{det.score:.3f}" if label_prefix else f"{det.score:.3f}"
        text_y = max(18, y1 - 6)
        cv2.putText(
            canvas,
            tag,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

        for idx, _name in enumerate(LANDMARK_NAMES):
            kx = int(round(float(det.landmarks[idx, 0])))
            ky = int(round(float(det.landmarks[idx, 1])))
            color = LANDMARK_COLORS_BGR[idx % len(LANDMARK_COLORS_BGR)]
            cv2.circle(canvas, (kx, ky), 3, color, -1, cv2.LINE_AA)

    return canvas
