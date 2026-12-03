"""Local CPU FAISS IndexFlatIP gallery for L2-normalized 512-D face embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import faiss
import numpy as np

from .align import align_face
from .backends import SCRFDBackend
from .decoder import decode_scrfd_outputs
from .embedder import EMBED_DIM, FaceEmbedder, l2_normalize
from .preprocess import DEFAULT_INPUT_SIZE, preprocess_image, remap_detections

OUTCOME_MATCH = "match"
OUTCOME_UNKNOWN = "unknown"
OUTCOME_NO_FACE = "no_face"

LABEL_UNKNOWN = "Unknown"
LABEL_NO_FACE = "No face"


@dataclass(frozen=True)
class GalleryMatch:
    """Structured recognition result distinguishing Match, Unknown, and No face."""

    outcome: str  # "match" | "unknown" | "no_face"
    label: str
    score: float | None = None
    matched_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "label": self.label,
            "score": round(float(self.score), 6) if self.score is not None else None,
            "matched_index": self.matched_index,
        }


def no_face_match() -> GalleryMatch:
    """Return canonical No face outcome when detection finds zero faces."""
    return GalleryMatch(outcome=OUTCOME_NO_FACE, label=LABEL_NO_FACE, score=None, matched_index=None)


class FaissFaceGallery:
    """CPU FAISS IndexFlatIP 1:N cosine-similarity gallery for unit-norm 512-D embeddings."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        if dim <= 0:
            raise ValueError(f"Gallery dimension must be positive, got {dim}.")
        self.dim = int(dim)
        self._index = faiss.IndexFlatIP(self.dim)
        self._labels: list[str] = []

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def unique_identities(self) -> list[str]:
        return sorted(set(self._labels))

    def add(self, label: str, embedding: np.ndarray) -> int:
        """L2-normalize and insert a single embedding with its identity label."""
        clean_label = str(label).strip()
        if not clean_label or clean_label in (LABEL_UNKNOWN, LABEL_NO_FACE):
            raise ValueError(f"Invalid identity label: {label!r}.")
        unit = l2_normalize(embedding)
        if unit.shape != (self.dim,):
            raise ValueError(f"Expected {self.dim}-D embedding, got shape {unit.shape}.")
        vec = np.ascontiguousarray(unit.reshape(1, self.dim), dtype=np.float32)
        self._index.add(vec)
        self._labels.append(clean_label)
        return self.size - 1

    def add_batch(self, labels: Sequence[str], embeddings: np.ndarray) -> None:
        """L2-normalize and insert a batch of embeddings with matching labels."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {arr.shape}.")
        if len(labels) != arr.shape[0]:
            raise ValueError(f"Label count ({len(labels)}) != embedding count ({arr.shape[0]}).")
        for lbl, emb in zip(labels, arr):
            self.add(lbl, emb)

    def query(self, embedding: np.ndarray, threshold: float = 0.45) -> GalleryMatch:
        """Search gallery for top-1 cosine match; returns Match if >= threshold else Unknown."""
        unit = l2_normalize(embedding)
        if unit.shape != (self.dim,):
            raise ValueError(f"Expected {self.dim}-D query embedding, got shape {unit.shape}.")
        if self.size == 0:
            return GalleryMatch(outcome=OUTCOME_UNKNOWN, label=LABEL_UNKNOWN, score=None, matched_index=None)

        q = np.ascontiguousarray(unit.reshape(1, self.dim), dtype=np.float32)
        scores, indices = self._index.search(q, 1)
        best_idx = int(indices[0, 0])
        best_score = float(np.clip(scores[0, 0], -1.0, 1.0))

        if best_idx < 0 or best_score < threshold:
            return GalleryMatch(
                outcome=OUTCOME_UNKNOWN,
                label=LABEL_UNKNOWN,
                score=best_score,
                matched_index=best_idx if best_idx >= 0 else None,
            )
        return GalleryMatch(
            outcome=OUTCOME_MATCH,
            label=self._labels[best_idx],
            score=best_score,
            matched_index=best_idx,
        )

    def save(self, gallery_dir: Path) -> None:
        """Persist FAISS index and identity labels locally (keep out of Git)."""
        gallery_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(gallery_dir / "index.faiss"))
        meta = {"dim": self.dim, "labels": self._labels}
        (gallery_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, gallery_dir: Path) -> "FaissFaceGallery":
        """Load a previously saved local FAISS gallery."""
        idx_path = gallery_dir / "index.faiss"
        meta_path = gallery_dir / "metadata.json"
        if not idx_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Gallery files missing in {gallery_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        gallery = cls(dim=int(meta["dim"]))
        gallery._index = faiss.read_index(str(idx_path))
        gallery._labels = [str(lbl) for lbl in meta["labels"]]
        if gallery._index.ntotal != len(gallery._labels):
            raise ValueError("FAISS index entry count does not match metadata label count.")
        return gallery


def enroll_image_into_gallery(
    gallery: FaissFaceGallery,
    label: str,
    image_path: Path,
    detector: SCRFDBackend,
    embedder: FaceEmbedder,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
) -> int:
    """Detect the top-1 face in image_path, align, embed, and insert into gallery."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"Failed to read enrollment image: {image_path}")
    rgb_u8, nchw_f32, lb = preprocess_image(bgr, DEFAULT_INPUT_SIZE)
    raw = detector.infer_raw(rgb_u8, nchw_f32)
    dets = remap_detections(
        decode_scrfd_outputs(raw, DEFAULT_INPUT_SIZE, conf_threshold=conf_thresh, nms_threshold=nms_thresh),
        lb,
    )
    if not dets:
        raise RuntimeError(f"No face detected in enrollment image: {image_path}")
    crop, _ = align_face(bgr, dets[0].landmarks, image_size=int(embedder.input_size[0]))
    emb = embedder.embed(crop)
    return gallery.add(label, emb)


def enroll_directory_into_gallery(
    gallery: FaissFaceGallery,
    enroll_dir: Path,
    detector: SCRFDBackend,
    embedder: FaceEmbedder,
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
) -> dict[str, int]:
    """Enroll images structured as enroll_dir/<identity_name>/*.{png,jpg,jpeg}."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    counts: dict[str, int] = {}
    for person_dir in sorted(p for p in enroll_dir.iterdir() if p.is_dir()):
        label = person_dir.name
        enrolled = 0
        for img_path in sorted(p for p in person_dir.iterdir() if p.is_file() and p.suffix.lower() in exts):
            enroll_image_into_gallery(gallery, label, img_path, detector, embedder, conf_thresh, nms_thresh)
            enrolled += 1
        if enrolled > 0:
            counts[label] = enrolled
    return counts
