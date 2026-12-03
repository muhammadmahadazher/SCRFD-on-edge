"""Face embedding preprocessing, L2 normalization, cosine similarity, and ONNX CPU embedder."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

EMBED_INPUT_SIZE = (112, 112)  # (width, height)
EMBED_NORM_MEAN = 127.5
EMBED_NORM_STD = 127.5
EMBED_DIM = 512


class FaceEmbedder(Protocol):
    """Minimal protocol implemented by real ONNX Runtime and synthetic test embedders."""

    input_size: tuple[int, int]
    embedding_dim: int

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


def preprocess_aligned_face(
    aligned_bgr: np.ndarray,
    input_size: tuple[int, int] = EMBED_INPUT_SIZE,
) -> np.ndarray:
    """Convert a 112x112 aligned BGR crop to ArcFace ONNX NCHW float32 RGB tensor.

    Contract verified against InsightFace buffalo_sc w600k_mbf.onnx:
    - Size: 112x112
    - Color order: RGB (BGR -> RGB)
    - Normalization: (pixel - 127.5) / 127.5 -> [-1.0, 1.0]
    - Layout: NCHW [1, 3, 112, 112] float32
    """
    if aligned_bgr is None or aligned_bgr.ndim != 3 or aligned_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel aligned BGR crop (H, W, 3).")
    in_w, in_h = int(input_size[0]), int(input_size[1])
    if aligned_bgr.shape[1] != in_w or aligned_bgr.shape[0] != in_h:
        aligned_bgr = cv2.resize(aligned_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    blob = (rgb.astype(np.float32) - EMBED_NORM_MEAN) / EMBED_NORM_STD
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(blob, dtype=np.float32)


def l2_normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D embedding vector to unit length, rejecting zero/non-finite vectors."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot L2-normalize an empty embedding vector.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return (arr / norm).astype(np.float32)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1D embedding vectors."""
    a = l2_normalize(emb_a)
    b = l2_normalize(emb_b)
    if a.shape != b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.shape} vs {b.shape}.")
    sim = float(np.dot(a, b))
    return float(np.clip(sim, -1.0, 1.0))


class ArcFaceOnnxEmbedder:
    """ONNX Runtime CPU face embedder for InsightFace w600k_mbf.onnx (512-D L2-normalized)."""

    def __init__(
        self,
        model_path: str | Path,
        intra_op_num_threads: int | None = None,
        allow_spinning: bool | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = str(Path(model_path).resolve())
        sess_opts = ort.SessionOptions()
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
            sess_opts.inter_op_num_threads = 1
        if allow_spinning is not None:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        self.runtime_version = ort.__version__

        in_shape = inp.shape
        if len(in_shape) != 4 or in_shape[1] != 3:
            raise ValueError(f"Unexpected embedding model input shape: {in_shape}")
        in_h = int(in_shape[2]) if isinstance(in_shape[2], int) else EMBED_INPUT_SIZE[1]
        in_w = int(in_shape[3]) if isinstance(in_shape[3], int) else EMBED_INPUT_SIZE[0]
        self.input_size = (in_w, in_h)

        out_shape = out.shape
        self.embedding_dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else EMBED_DIM

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        blob = preprocess_aligned_face(aligned_bgr, input_size=self.input_size)
        raw = self._session.run([self._output_name], {self._input_name: blob})[0]
        return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1))

    def close(self) -> None:
        self._session = None
