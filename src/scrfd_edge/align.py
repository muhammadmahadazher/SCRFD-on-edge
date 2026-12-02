"""Five-landmark similarity alignment for 112x112 ArcFace-compatible face embeddings."""

from __future__ import annotations

import cv2
import numpy as np

# Standard InsightFace ArcFace 112x112 5-point reference template matching LANDMARK_NAMES:
# (left_eye, right_eye, nose, left_mouth, right_mouth)
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def get_reference_landmarks(image_size: int = 112) -> np.ndarray:
    """Return canonical 5-point target landmarks scaled for square image_size."""
    if image_size <= 0 or image_size % 112 != 0:
        raise ValueError(f"image_size must be a positive multiple of 112, got {image_size}.")
    scale = float(image_size) / 112.0
    return (ARCFACE_DST_112 * scale).astype(np.float32)


def estimate_alignment_matrix(landmarks_5x2: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Estimate a 2x3 similarity transform mapping 5 detected landmarks to the ArcFace template."""
    src = np.asarray(landmarks_5x2, dtype=np.float32)
    if src.shape != (5, 2):
        raise ValueError(f"Expected landmarks of shape (5, 2), got {src.shape}.")
    if not np.all(np.isfinite(src)):
        raise ValueError("Landmarks contain non-finite values.")

    dst = get_reference_landmarks(image_size=image_size)
    matrix, _inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        raise RuntimeError("Failed to estimate 2D similarity transform from landmarks.")
    return matrix.astype(np.float32)


def transform_landmarks(landmarks_5x2: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    """Project (5, 2) landmarks through a 2x3 affine matrix."""
    src = np.asarray(landmarks_5x2, dtype=np.float32)
    if src.shape != (5, 2):
        raise ValueError(f"Expected landmarks of shape (5, 2), got {src.shape}.")
    ones = np.ones((5, 1), dtype=np.float32)
    hom = np.concatenate([src, ones], axis=1)  # (5, 3)
    return (hom @ affine_2x3.T).astype(np.float32)


def align_face(
    bgr_image: np.ndarray,
    landmarks_5x2: np.ndarray,
    image_size: int = 112,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a detected face in bgr_image to an aligned (image_size, image_size, 3) BGR crop."""
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image array (H, W, 3).")
    matrix = estimate_alignment_matrix(landmarks_5x2, image_size=image_size)
    aligned = cv2.warpAffine(
        bgr_image,
        matrix,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return aligned, matrix
