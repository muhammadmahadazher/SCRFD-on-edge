"""Thread-safe FAISS IndexFlatIP gallery synchronized with SQLite across edits and restarts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import numpy as np

from ..embedder import EMBED_DIM
from ..gallery import FaissFaceGallery, LABEL_UNKNOWN, OUTCOME_MATCH, OUTCOME_UNKNOWN
from .db import Database


@dataclass(frozen=True)
class ResolvedGalleryMatch:
    outcome: str  # "match" | "unknown"
    label: str
    person_id: int | None
    score: float | None


class ManagedGalleryStore:
    """Rebuilds and persists CPU FAISS IndexFlatIP from SQLite whenever enrollment changes."""

    def __init__(self, db: Database, gallery_dir: Path, dim: int = EMBED_DIM) -> None:
        self.db = db
        self.gallery_dir = Path(gallery_dir)
        self.dim = int(dim)
        self._lock = threading.RLock()
        self._gallery = FaissFaceGallery(dim=self.dim)
        self._person_ids: list[int] = []
        self._secondary_gallery = FaissFaceGallery(dim=self.dim)
        self._secondary_person_ids: list[int] = []
        self._version: int = 0
        self.rebuild_from_db()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def size(self) -> int:
        with self._lock:
            return self._gallery.size

    @property
    def secondary_size(self) -> int:
        with self._lock:
            return self._secondary_gallery.size

    @property
    def unique_identities(self) -> list[str]:
        with self._lock:
            return self._gallery.unique_identities

    def rebuild_from_db(self) -> int:
        """Deterministically rebuild primary and separate secondary FAISS indexes from SQLite."""
        rows = self.db.load_active_embeddings()
        new_gallery = FaissFaceGallery(dim=self.dim)
        person_ids: list[int] = []
        for person_id, person_name, emb in rows:
            new_gallery.add(person_name, emb)
            person_ids.append(person_id)

        sec_rows = (
            self.db.load_active_secondary_embeddings()
            if hasattr(self.db, "load_active_secondary_embeddings")
            else []
        )
        new_sec_gallery = FaissFaceGallery(dim=self.dim)
        sec_person_ids: list[int] = []
        for person_id, person_name, emb in sec_rows:
            new_sec_gallery.add(person_name, emb)
            sec_person_ids.append(person_id)

        with self._lock:
            self._gallery = new_gallery
            self._person_ids = person_ids
            self._secondary_gallery = new_sec_gallery
            self._secondary_person_ids = sec_person_ids
            self._version += 1
            self.gallery_dir.mkdir(parents=True, exist_ok=True)
            self._gallery.save(self.gallery_dir)
            if self._secondary_gallery.size > 0:
                sec_dir = self.gallery_dir / "secondary_r50"
                sec_dir.mkdir(parents=True, exist_ok=True)
                self._secondary_gallery.save(sec_dir)
            return self._gallery.size

    def query(self, embedding: np.ndarray, threshold: float = 0.45) -> ResolvedGalleryMatch:
        with self._lock:
            match = self._gallery.query(embedding, threshold=threshold)
            if match.outcome == OUTCOME_MATCH and match.matched_index is not None:
                pid = self._person_ids[match.matched_index]
                return ResolvedGalleryMatch(
                    outcome=OUTCOME_MATCH,
                    label=match.label,
                    person_id=pid,
                    score=match.score,
                )
            return ResolvedGalleryMatch(
                outcome=OUTCOME_UNKNOWN,
                label=LABEL_UNKNOWN,
                person_id=None,
                score=match.score,
            )

    def query_secondary(self, embedding: np.ndarray, threshold: float = 0.42) -> ResolvedGalleryMatch:
        """Query the strictly separate secondary-model (e.g. w600k_r50) FAISS index."""
        with self._lock:
            if self._secondary_gallery.size == 0:
                return ResolvedGalleryMatch(
                    outcome=OUTCOME_UNKNOWN,
                    label=LABEL_UNKNOWN,
                    person_id=None,
                    score=None,
                )
            match = self._secondary_gallery.query(embedding, threshold=threshold)
            if match.outcome == OUTCOME_MATCH and match.matched_index is not None:
                pid = self._secondary_person_ids[match.matched_index]
                return ResolvedGalleryMatch(
                    outcome=OUTCOME_MATCH,
                    label=match.label,
                    person_id=pid,
                    score=match.score,
                )
            return ResolvedGalleryMatch(
                outcome=OUTCOME_UNKNOWN,
                label=LABEL_UNKNOWN,
                person_id=None,
                score=match.score,
            )
