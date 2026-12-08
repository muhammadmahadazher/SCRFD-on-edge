"""SQLite WAL persistence for users, sessions, people, embeddings, cameras, settings, and events."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

import numpy as np

from .network import redact_url
from .pipeline import BACKEND_CPU_ONNX, MODEL_SCRFD_500M, PRESET_STANDARD, PipelineSettings

DEFAULT_SETTINGS: dict[str, Any] = {
    "detector_backend": BACKEND_CPU_ONNX,
    "detector_model": MODEL_SCRFD_500M,
    "detector_input_size": "640x384",
    "live_embed_cadence": 3,
    "det_conf_thresh": 0.45,
    "match_thresh": 0.45,
    "uncertain_det_thresh": 0.50,
    "nms_thresh": 0.40,
    "gated_low_light_clahe": True,
    "low_light_luma_thresh": 65.0,
    "enable_bounded_retry": True,
    "enable_track_aware_retry": False,
    "enable_padded_crop_refinement": False,
    "enable_occlusion_track_memory": True,
    "enable_staggered_refresh": True,
    "live_max_embeds_per_frame": 1,
    "live_embed_budget_per_sec": 8.0,
    "live_embed_burst": 2,
    "enable_r50_second_opinion": False,
    "r50_match_thresh": 0.42,
    "r50_min_unknown_obs": 3,
    "r50_min_mbf_score": 0.22,
    "r50_cooldown_s": 1.5,
    "r50_result_max_age_s": 1.2,
    "r50_foreground_first": True,
    "preset": PRESET_STANDARD,
    "event_cooldown_s": 15.0,
    "store_snapshots": False,
    "snapshot_retention_days": 7,
    "max_snapshots": 200,
    "max_upload_mb": 50,
    "max_clip_duration_s": 120,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite store for all local application state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'operator')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    csrf_token TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);

                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    notes TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS enrollment_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    embedding_blob BLOB NOT NULL,
                    image_path TEXT,
                    det_score REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_samples_person ON enrollment_samples(person_id);

                CREATE TABLE IF NOT EXISTS secondary_embeddings (
                    sample_id INTEGER PRIMARY KEY REFERENCES enrollment_samples(id) ON DELETE CASCADE,
                    model_key TEXT NOT NULL DEFAULT 'w600k_r50',
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cameras (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    url TEXT NOT NULL,
                    protocol TEXT NOT NULL DEFAULT 'rtsp',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    occurred_at TEXT NOT NULL,
                    source_type TEXT NOT NULL CHECK(source_type IN ('live_camera', 'photo', 'video_clip')),
                    source_id TEXT,
                    source_name TEXT NOT NULL,
                    track_id INTEGER,
                    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
                    identity_label TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK(outcome IN ('match', 'unknown', 'no_face')),
                    det_score REAL,
                    match_score REAL,
                    uncertain INTEGER NOT NULL DEFAULT 0,
                    backend_used TEXT NOT NULL,
                    precision_used TEXT NOT NULL,
                    fallback_active INTEGER NOT NULL DEFAULT 0,
                    clip_timestamp_s REAL,
                    review_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(review_status IN ('pending', 'confirmed', 'dismissed')),
                    reviewed_by TEXT,
                    reviewed_at TEXT,
                    review_note TEXT,
                    snapshot_path TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_events_time ON events(occurred_at DESC);
                CREATE INDEX IF NOT EXISTS idx_events_outcome ON events(outcome);
                CREATE INDEX IF NOT EXISTS idx_events_source ON events(source_type, source_name);
                """
            )
            for k, v in DEFAULT_SETTINGS.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO settings(key, value_json) VALUES (?, ?)",
                    (k, json.dumps(v)),
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Users & Sessions ---
    def count_users(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
            return int(row["c"])

    def create_user(self, username: str, password_hash: str, role: str) -> dict[str, Any]:
        clean = username.strip()
        if not clean:
            raise ValueError("Username cannot be empty.")
        if role not in ("admin", "operator"):
            raise ValueError(f"Invalid role: {role!r}")
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO users(username, password_hash, role, is_active, created_at, updated_at) "
                "VALUES (?, ?, ?, 1, ?, ?)",
                (clean, password_hash, role, now, now),
            )
            self._conn.commit()
            return self.get_user_by_id(int(cur.lastrowid))  # type: ignore[return-value]

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, username, role, is_active, created_at, updated_at FROM users ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def update_user_password(self, username: str, password_hash: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE username = ?",
                (password_hash, utc_now_iso(), username.strip()),
            )
            self._conn.commit()

    def create_session(self, token_hash: str, user_id: int, csrf_token: str, expires_at: str) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(token_hash, user_id, csrf_token, expires_at, created_at, last_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (token_hash, int(user_id), csrf_token, expires_at, now, now),
            )
            self._conn.commit()

    def get_session(self, token_hash: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.token_hash, s.user_id, s.csrf_token, s.expires_at, s.created_at, s.last_seen_at,
                       u.username, u.role, u.is_active
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if not row:
                return None
            rec = dict(row)
            if rec["expires_at"] <= now or not rec["is_active"]:
                self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                self._conn.commit()
                return None
            self._conn.execute("UPDATE sessions SET last_seen_at = ? WHERE token_hash = ?", (now, token_hash))
            self._conn.commit()
            return rec

    def delete_session(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            self._conn.commit()

    def prune_expired_sessions(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (utc_now_iso(),))
            self._conn.commit()
            return int(cur.rowcount)

    # --- Settings ---
    def get_settings_dict(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM settings").fetchall()
            out = dict(DEFAULT_SETTINGS)
            for r in rows:
                out[r["key"]] = json.loads(r["value_json"])
            return out

    def get_pipeline_settings(self) -> PipelineSettings:
        d = self.get_settings_dict()
        return PipelineSettings(
            detector_backend=str(d["detector_backend"]),
            detector_model=str(d.get("detector_model", MODEL_SCRFD_500M)),
            detector_input_size=str(d.get("detector_input_size", "640x384")),
            live_embed_cadence=int(d.get("live_embed_cadence", 3)),
            det_conf_thresh=float(d["det_conf_thresh"]),
            match_thresh=float(d["match_thresh"]),
            uncertain_det_thresh=float(d["uncertain_det_thresh"]),
            nms_thresh=float(d["nms_thresh"]),
            gated_low_light_clahe=bool(d.get("gated_low_light_clahe", True)),
            low_light_luma_thresh=float(d.get("low_light_luma_thresh", 65.0)),
            enable_bounded_retry=bool(d.get("enable_bounded_retry", True)),
            enable_track_aware_retry=bool(d.get("enable_track_aware_retry", False)),
            enable_padded_crop_refinement=bool(d.get("enable_padded_crop_refinement", False)),
            enable_occlusion_track_memory=bool(d.get("enable_occlusion_track_memory", True)),
            enable_staggered_refresh=bool(d.get("enable_staggered_refresh", True)),
            live_max_embeds_per_frame=int(d.get("live_max_embeds_per_frame", 1)),
            live_embed_budget_per_sec=float(d.get("live_embed_budget_per_sec", 8.0)),
            live_embed_burst=int(d.get("live_embed_burst", 2)),
            enable_r50_second_opinion=bool(d.get("enable_r50_second_opinion", False)),
            r50_match_thresh=float(d.get("r50_match_thresh", 0.42)),
            r50_min_unknown_obs=int(d.get("r50_min_unknown_obs", 3)),
            r50_min_mbf_score=float(d.get("r50_min_mbf_score", 0.22)),
            r50_cooldown_s=float(d.get("r50_cooldown_s", 1.5)),
            r50_result_max_age_s=float(d.get("r50_result_max_age_s", 1.2)),
            r50_foreground_first=bool(d.get("r50_foreground_first", True)),
            preset=str(d["preset"]),
            event_cooldown_s=float(d["event_cooldown_s"]),
            store_snapshots=bool(d["store_snapshots"]),
            snapshot_retention_days=int(d["snapshot_retention_days"]),
            max_snapshots=int(d["max_snapshots"]),
            max_upload_mb=int(d["max_upload_mb"]),
            max_clip_duration_s=int(d["max_clip_duration_s"]),
        )

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for k, v in updates.items():
                if k in DEFAULT_SETTINGS:
                    self._conn.execute(
                        "INSERT INTO settings(key, value_json) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                        (k, json.dumps(v)),
                    )
            self._conn.commit()
            return self.get_settings_dict()

    # --- People & Enrollment Samples ---
    def create_person(self, name: str, notes: str = "") -> dict[str, Any]:
        clean = name.strip()
        if not clean or clean in ("Unknown", "No face"):
            raise ValueError(f"Invalid person name: {name!r}")
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO people(name, notes, is_active, created_at, updated_at) VALUES (?, ?, 1, ?, ?)",
                (clean, notes.strip(), now, now),
            )
            self._conn.commit()
            return self.get_person(int(cur.lastrowid))  # type: ignore[return-value]

    def get_person(self, person_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM people WHERE id = ?", (int(person_id),)).fetchone()
            if not row:
                return None
            rec = dict(row)
            samples = self._conn.execute(
                "SELECT id, person_id, image_path, det_score, created_at FROM enrollment_samples "
                "WHERE person_id = ? ORDER BY id ASC",
                (int(person_id),),
            ).fetchall()
            rec["samples"] = [dict(s) for s in samples]
            rec["sample_count"] = len(samples)
            return rec

    def list_people(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*, COUNT(s.id) AS sample_count
                FROM people p
                LEFT JOIN enrollment_samples s ON s.person_id = p.id
                GROUP BY p.id
                ORDER BY p.name ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_person(
        self,
        person_id: int,
        *,
        name: str | None = None,
        notes: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_person(person_id)
            if not existing:
                return None
            new_name = existing["name"] if name is None else name.strip()
            if not new_name or new_name in ("Unknown", "No face"):
                raise ValueError(f"Invalid person name: {name!r}")
            new_notes = existing["notes"] if notes is None else notes.strip()
            new_active = existing["is_active"] if is_active is None else (1 if is_active else 0)
            self._conn.execute(
                "UPDATE people SET name = ?, notes = ?, is_active = ?, updated_at = ? WHERE id = ?",
                (new_name, new_notes, new_active, utc_now_iso(), int(person_id)),
            )
            self._conn.commit()
            return self.get_person(person_id)

    def delete_person(self, person_id: int) -> list[str]:
        """Delete a person and return local sample image paths to remove from disk."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT image_path FROM enrollment_samples WHERE person_id = ? AND image_path IS NOT NULL",
                (int(person_id),),
            ).fetchall()
            paths = [str(r["image_path"]) for r in rows if r["image_path"]]
            cur = self._conn.execute("DELETE FROM people WHERE id = ?", (int(person_id),))
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Person {person_id} not found")
            return paths

    def add_enrollment_sample(
        self,
        person_id: int,
        embedding: np.ndarray,
        det_score: float,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        blob = np.ascontiguousarray(embedding, dtype=np.float32).tobytes()
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO enrollment_samples(person_id, embedding_blob, image_path, det_score, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(person_id), blob, image_path, float(det_score), now),
            )
            self._conn.execute("UPDATE people SET updated_at = ? WHERE id = ?", (now, int(person_id)))
            self._conn.commit()
            row = self._conn.execute(
                "SELECT id, person_id, image_path, det_score, created_at FROM enrollment_samples WHERE id = ?",
                (int(cur.lastrowid),),
            ).fetchone()
            return dict(row)

    def delete_enrollment_sample(self, person_id: int, sample_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT image_path FROM enrollment_samples WHERE id = ? AND person_id = ?",
                (int(sample_id), int(person_id)),
            ).fetchone()
            if not row:
                raise KeyError(f"Sample {sample_id} not found for person {person_id}")
            img_path = row["image_path"]
            self._conn.execute("DELETE FROM enrollment_samples WHERE id = ?", (int(sample_id),))
            self._conn.commit()
            return str(img_path) if img_path else None

    def load_active_embeddings(self) -> list[tuple[int, str, np.ndarray]]:
        """Load all (person_id, person_name, embedding_512) rows for active people."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.id AS person_id, p.name AS person_name, s.embedding_blob
                FROM enrollment_samples s
                JOIN people p ON p.id = s.person_id
                WHERE p.is_active = 1
                ORDER BY p.id ASC, s.id ASC
                """
            ).fetchall()
            out: list[tuple[int, str, np.ndarray]] = []
            for r in rows:
                emb = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
                out.append((int(r["person_id"]), str(r["person_name"]), emb))
            return out

    def set_secondary_embedding(
        self,
        sample_id: int,
        embedding: np.ndarray,
        model_key: str = "w600k_r50",
    ) -> None:
        """Persist a secondary-model embedding (e.g. w600k_r50) tied to an enrollment sample."""
        blob = np.ascontiguousarray(embedding, dtype=np.float32).tobytes()
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO secondary_embeddings(sample_id, model_key, embedding_blob, created_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(sample_id) DO UPDATE SET model_key = excluded.model_key, "
                "embedding_blob = excluded.embedding_blob, created_at = excluded.created_at",
                (int(sample_id), str(model_key), blob, now),
            )
            self._conn.commit()

    def load_active_secondary_embeddings(self, model_key: str = "w600k_r50") -> list[tuple[int, str, np.ndarray]]:
        """Load all (person_id, person_name, embedding_512) rows for active people in the secondary model space."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.id AS person_id, p.name AS person_name, se.embedding_blob
                FROM secondary_embeddings se
                JOIN enrollment_samples s ON s.id = se.sample_id
                JOIN people p ON p.id = s.person_id
                WHERE p.is_active = 1 AND se.model_key = ?
                ORDER BY p.id ASC, s.id ASC
                """,
                (str(model_key),),
            ).fetchall()
            out: list[tuple[int, str, np.ndarray]] = []
            for r in rows:
                emb = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
                out.append((int(r["person_id"]), str(r["person_name"]), emb))
            return out

    # --- Cameras ---
    def create_camera(self, name: str, url: str, protocol: str = "rtsp") -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO cameras(name, url, protocol, is_active, created_at, updated_at) "
                "VALUES (?, ?, ?, 0, ?, ?)",
                (name.strip(), url.strip(), protocol.strip(), now, now),
            )
            self._conn.commit()
            return self.get_camera(int(cur.lastrowid), redact=True)  # type: ignore[return-value]

    def get_camera(self, camera_id: int, *, redact: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cameras WHERE id = ?", (int(camera_id),)).fetchone()
            if not row:
                return None
            rec = dict(row)
            if redact:
                rec["url"] = redact_url(rec["url"])
            return rec

    def list_cameras(self, *, redact: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM cameras ORDER BY id ASC").fetchall()
            out = []
            for r in rows:
                rec = dict(r)
                if redact:
                    rec["url"] = redact_url(rec["url"])
                out.append(rec)
            return out

    def update_camera(
        self,
        camera_id: int,
        *,
        name: str | None = None,
        url: str | None = None,
        protocol: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_camera(camera_id, redact=False)
            if not existing:
                return None
            self._conn.execute(
                "UPDATE cameras SET name = ?, url = ?, protocol = ?, updated_at = ? WHERE id = ?",
                (
                    existing["name"] if name is None else name.strip(),
                    existing["url"] if url is None else url.strip(),
                    existing["protocol"] if protocol is None else protocol.strip(),
                    utc_now_iso(),
                    int(camera_id),
                ),
            )
            self._conn.commit()
            return self.get_camera(camera_id, redact=True)

    def delete_camera(self, camera_id: int) -> None:
        with self._lock:
            cur = self._conn.execute("DELETE FROM cameras WHERE id = ?", (int(camera_id),))
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Camera {camera_id} not found")

    def set_active_camera_flag(self, camera_id: int | None) -> None:
        with self._lock:
            self._conn.execute("UPDATE cameras SET is_active = 0")
            if camera_id is not None:
                self._conn.execute("UPDATE cameras SET is_active = 1 WHERE id = ?", (int(camera_id),))
            self._conn.commit()

    # --- Events ---
    def create_event(
        self,
        *,
        source_type: str,
        source_name: str,
        identity_label: str,
        outcome: str,
        backend_used: str,
        precision_used: str,
        fallback_active: bool = False,
        source_id: str | None = None,
        track_id: int | None = None,
        person_id: int | None = None,
        det_score: float | None = None,
        match_score: float | None = None,
        uncertain: bool = False,
        clip_timestamp_s: float | None = None,
        snapshot_path: str | None = None,
        occurred_at: str | None = None,
    ) -> dict[str, Any]:
        ts = occurred_at or utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO events(
                    occurred_at, source_type, source_id, source_name, track_id,
                    person_id, identity_label, outcome, det_score, match_score,
                    uncertain, backend_used, precision_used, fallback_active,
                    clip_timestamp_s, review_status, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    ts,
                    source_type,
                    source_id,
                    source_name,
                    track_id,
                    person_id,
                    identity_label,
                    outcome,
                    det_score,
                    match_score,
                    1 if uncertain else 0,
                    backend_used,
                    precision_used,
                    1 if fallback_active else 0,
                    clip_timestamp_s,
                    snapshot_path,
                ),
            )
            self._conn.commit()
            return self.get_event(int(cur.lastrowid))  # type: ignore[return-value]

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM events WHERE id = ?", (int(event_id),)).fetchone()
            if not row:
                return None
            rec = dict(row)
            rec["uncertain"] = bool(rec["uncertain"])
            rec["fallback_active"] = bool(rec["fallback_active"])
            rec["has_snapshot"] = bool(rec["snapshot_path"])
            return rec

    def list_events(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        source_type: str | None = None,
        source_name: str | None = None,
        outcome: str | None = None,
        review_status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if start_time:
            clauses.append("occurred_at >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("occurred_at <= ?")
            params.append(end_time)
        if source_type:
            clauses.append("source_type = ?")
            params.append(source_type)
        if source_name:
            clauses.append("source_name = ?")
            params.append(source_name)
        if outcome:
            clauses.append("outcome = ?")
            params.append(outcome)
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status)

        sql = (
            f"SELECT * FROM events WHERE {' AND '.join(clauses)} "
            "ORDER BY occurred_at DESC, id DESC LIMIT ? OFFSET ?"
        )
        params.extend([max(1, min(int(limit), 500)), max(0, int(offset))])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                rec = dict(r)
                rec["uncertain"] = bool(rec["uncertain"])
                rec["fallback_active"] = bool(rec["fallback_active"])
                rec["has_snapshot"] = bool(rec["snapshot_path"])
                out.append(rec)
            return out

    def review_event(
        self,
        event_id: int,
        *,
        review_status: str,
        reviewed_by: str,
        review_note: str | None = None,
    ) -> dict[str, Any] | None:
        if review_status not in ("confirmed", "dismissed", "pending"):
            raise ValueError(f"Invalid review_status: {review_status!r}")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE events SET review_status = ?, reviewed_by = ?, reviewed_at = ?, review_note = ? WHERE id = ?",
                (review_status, reviewed_by, utc_now_iso(), (review_note or "").strip() or None, int(event_id)),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            return self.get_event(event_id)

    def prune_snapshots(self, *, retention_days: int, max_snapshots: int) -> list[str]:
        """Clear snapshot_path for expired or excess snapshots and return disk paths to unlink."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(0, int(retention_days)))).isoformat()
        removed_paths: list[str] = []
        with self._lock:
            old_rows = self._conn.execute(
                "SELECT id, snapshot_path FROM events WHERE snapshot_path IS NOT NULL AND occurred_at < ?",
                (cutoff,),
            ).fetchall()
            for r in old_rows:
                removed_paths.append(str(r["snapshot_path"]))
                self._conn.execute("UPDATE events SET snapshot_path = NULL WHERE id = ?", (int(r["id"]),))

            if max_snapshots >= 0:
                excess_rows = self._conn.execute(
                    """
                    SELECT id, snapshot_path FROM events
                    WHERE snapshot_path IS NOT NULL
                    ORDER BY occurred_at DESC, id DESC
                    LIMIT -1 OFFSET ?
                    """,
                    (int(max_snapshots),),
                ).fetchall()
                for r in excess_rows:
                    removed_paths.append(str(r["snapshot_path"]))
                    self._conn.execute("UPDATE events SET snapshot_path = NULL WHERE id = ?", (int(r["id"]),))
            self._conn.commit()
        return removed_paths
