"""FastAPI web application for staffed entry monitoring and voluntary attendance."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any, Callable
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from ..embedder import ArcFaceOnnxEmbedder, FaceEmbedder
from ..gallery import LABEL_NO_FACE, OUTCOME_NO_FACE
from .auth import AuthManager, SESSION_COOKIE_NAME
from .camera_worker import FrameStreamReader, LiveCameraWorker, save_opt_in_snapshot
from .db import Database
from .gallery_store import ManagedGalleryStore
from .network import validate_lan_camera_url
from .pipeline import (
    BACKEND_CPU_ONNX,
    MODEL_SCRFD_500M,
    PRESETS,
    VALID_BACKENDS,
    VALID_DETECTOR_MODELS,
    VALID_INPUT_SIZES,
    FallbackDetectorManager,
    PerTrackTemporalMemory,
    RecognitionPipeline,
    draw_frame_analysis,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class LoginRequest(BaseModel):
    username: str
    password: str


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(pattern="^(admin|operator)$")


class PersonCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=500)


class PersonUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    notes: str | None = Field(default=None, max_length=500)
    is_active: bool | None = None


class CameraCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=7, max_length=1024)
    protocol: str = Field(default="rtsp", pattern="^(rtsp|http_mjpeg|http_snapshot)$")


class CameraUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    url: str | None = Field(default=None, min_length=7, max_length=1024)
    protocol: str | None = Field(default=None, pattern="^(rtsp|http_mjpeg|http_snapshot)$")


class SettingsUpdateRequest(BaseModel):
    detector_backend: str | None = None
    detector_model: str | None = None
    detector_input_size: str | None = None
    live_embed_cadence: int | None = Field(default=None, ge=1, le=15)
    preset: str | None = None
    det_conf_thresh: float | None = Field(default=None, ge=0.05, le=0.99)
    match_thresh: float | None = Field(default=None, ge=0.05, le=0.99)
    uncertain_det_thresh: float | None = Field(default=None, ge=0.05, le=0.99)
    nms_thresh: float | None = Field(default=None, ge=0.05, le=0.95)
    gated_low_light_clahe: bool | None = None
    low_light_luma_thresh: float | None = Field(default=None, ge=10.0, le=180.0)
    enable_bounded_retry: bool | None = None
    enable_track_aware_retry: bool | None = None
    enable_padded_crop_refinement: bool | None = None
    enable_occlusion_track_memory: bool | None = None
    enable_staggered_refresh: bool | None = None
    live_max_embeds_per_frame: int | None = Field(default=None, ge=0, le=16)
    live_embed_budget_per_sec: float | None = Field(default=None, ge=0.0, le=60.0)
    live_embed_burst: int | None = Field(default=None, ge=1, le=8)
    enable_r50_second_opinion: bool | None = None
    r50_match_thresh: float | None = Field(default=None, ge=0.05, le=0.99)
    r50_min_unknown_obs: int | None = Field(default=None, ge=1, le=20)
    r50_min_mbf_score: float | None = Field(default=None, ge=0.0, le=0.99)
    r50_cooldown_s: float | None = Field(default=None, ge=0.0, le=30.0)
    r50_result_max_age_s: float | None = Field(default=None, ge=0.1, le=10.0)
    r50_foreground_first: bool | None = None
    event_cooldown_s: float | None = Field(default=None, ge=0.0, le=3600.0)
    store_snapshots: bool | None = None
    snapshot_retention_days: int | None = Field(default=None, ge=0, le=365)
    max_snapshots: int | None = Field(default=None, ge=0, le=10000)
    max_upload_mb: int | None = Field(default=None, ge=1, le=500)
    max_clip_duration_s: int | None = Field(default=None, ge=5, le=600)


class EventReviewRequest(BaseModel):
    review_status: str = Field(pattern="^(confirmed|dismissed|pending)$")
    review_note: str | None = Field(default=None, max_length=500)


def _encode_jpeg_b64(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG preview.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(256 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Upload exceeds limit of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    return b"".join(chunks)


def _decode_uploaded_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or unsupported image file.",
        )
    return img


def create_app(
    *,
    data_dir: Path | str = Path("data"),
    models_dir: Path | str = Path("models"),
    detector_manager: FallbackDetectorManager | None = None,
    embedder: FaceEmbedder | None = None,
    secondary_embedder: FaceEmbedder | None = None,
    capture_factory: Callable[[str, str], FrameStreamReader] | None = None,
    session_ttl_seconds: int = 8 * 3600,
    cookie_secure: bool | None = None,
    allow_loopback_cameras: bool = True,
    resolve_camera_dns: bool = True,
    reconnect_base_delay_s: float = 1.0,
) -> FastAPI:
    data_path = Path(data_dir).resolve()
    models_path = Path(models_dir).resolve()
    data_path.mkdir(parents=True, exist_ok=True)
    enrollment_dir = data_path / "enrollment"
    snapshots_dir = data_path / "snapshots"
    gallery_dir = data_path / "gallery"
    media_out_dir = data_path / "media_outputs"
    for d in (enrollment_dir, snapshots_dir, gallery_dir, media_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    db = Database(data_path / "app.db")
    auth = AuthManager(db, session_ttl_seconds=session_ttl_seconds)
    gallery_store = ManagedGalleryStore(db, gallery_dir=gallery_dir)

    owns_detector = detector_manager is None
    if detector_manager is None:
        init_settings = db.get_pipeline_settings()
        detector_manager = FallbackDetectorManager(
            onnx_det_path=models_path / "scrfd_500m_bnkps_640x640.onnx",
            ncnn_param_path=models_path / "scrfd_500m_bnkps_640x640.ncnn.param",
            ncnn_bin_path=models_path / "scrfd_500m_bnkps_640x640.ncnn.bin",
            preferred_backend=init_settings.detector_backend or BACKEND_CPU_ONNX,
            detector_model=init_settings.detector_model or MODEL_SCRFD_500M,
            input_size=init_settings.detector_input_size or "640x384",
        )

    using_default_embedder = embedder is None
    if embedder is None:
        embedder = ArcFaceOnnxEmbedder(
            models_path / "w600k_mbf.onnx",
            intra_op_num_threads=4,
            allow_spinning=False,
        )

    if secondary_embedder is None and using_default_embedder:
        r50_path = models_path / "w600k_r50.onnx"
        if r50_path.is_file():
            secondary_embedder = ArcFaceOnnxEmbedder(
                r50_path,
                intra_op_num_threads=1,
                allow_spinning=False,
            )

    pipeline = RecognitionPipeline(
        detector_manager=detector_manager,
        embedder=embedder,
        gallery_store=gallery_store,
        secondary_embedder=secondary_embedder,
    )
    camera_worker = LiveCameraWorker(
        db=db,
        pipeline=pipeline,
        snapshots_dir=snapshots_dir,
        capture_factory=capture_factory,
        reconnect_base_delay_s=reconnect_base_delay_s,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.prune_expired_sessions()
        yield
        camera_worker.stop()
        pipeline.close()
        if owns_detector:
            detector_manager.close()
        db.close()

    app = FastAPI(title="SCRFD-on-Edge Entry Monitoring & Attendance", lifespan=lifespan)
    app.state.db = db
    app.state.auth = auth
    app.state.gallery_store = gallery_store
    app.state.pipeline = pipeline
    app.state.camera_worker = camera_worker
    app.state.media_out_dir = media_out_dir

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.is_file():
            return HTMLResponse("<h1>SCRFD-on-Edge Web App</h1><p>UI static files missing.</p>")
        return HTMLResponse(idx_file.read_text(encoding="utf-8"))

    # --- Auth & Users ---
    @app.get("/api/auth/me")
    def auth_me(request: Request) -> dict[str, Any]:
        sess = auth.get_session_from_request(request)
        if sess is None:
            return {
                "authenticated": False,
                "needs_bootstrap": db.count_users() == 0,
                "user": None,
                "csrf_token": None,
            }
        return {
            "authenticated": True,
            "needs_bootstrap": False,
            "user": {"id": sess.user_id, "username": sess.username, "role": sess.role},
            "csrf_token": sess.csrf_token,
            "expires_at": sess.expires_at,
        }

    @app.post("/api/auth/login")
    def auth_login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
        res = auth.authenticate_and_create_session(payload.username, payload.password)
        if res is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
        raw_token, sess = res
        is_https = cookie_secure if cookie_secure is not None else (request.url.scheme == "https")
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=raw_token,
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=auth.session_ttl_seconds,
            path="/",
        )
        return {
            "authenticated": True,
            "user": {"id": sess.user_id, "username": sess.username, "role": sess.role},
            "csrf_token": sess.csrf_token,
            "expires_at": sess.expires_at,
        }

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        sess = auth.require_session(request)
        auth.require_csrf(request, sess)
        auth.logout_request(request)
        response.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return {"authenticated": False}

    @app.get("/api/users")
    def list_users(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",))
        return {"users": db.list_users()}

    @app.post("/api/users", status_code=status.HTTP_201_CREATED)
    def create_user(payload: CreateUserRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            u = auth.create_user(payload.username, payload.password, payload.role)
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {
            "user": {
                "id": u["id"],
                "username": u["username"],
                "role": u["role"],
                "is_active": bool(u["is_active"]),
                "created_at": u["created_at"],
            }
        }

    # --- Status & Settings ---
    @app.get("/api/status")
    def system_status(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        return {
            "detector": detector_manager.status(),
            "camera": camera_worker.status(),
            "gallery": {
                "embedding_count": gallery_store.size,
                "identities": gallery_store.unique_identities,
                "identity_count": len(gallery_store.unique_identities),
            },
            "settings": db.get_settings_dict(),
            "presets": PRESETS,
            "available_backends": list(VALID_BACKENDS),
            "available_input_sizes": list(VALID_INPUT_SIZES),
        }

    @app.get("/api/settings")
    def get_settings(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        return {
            "settings": db.get_settings_dict(),
            "presets": PRESETS,
            "available_backends": list(VALID_BACKENDS),
            "available_models": list(VALID_DETECTOR_MODELS),
            "detector": detector_manager.status(),
        }

    @app.patch("/api/settings")
    def update_settings(payload: SettingsUpdateRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        updates = payload.model_dump(exclude_none=True)
        if "preset" in updates:
            preset_name = updates["preset"]
            if preset_name not in PRESETS:
                raise HTTPException(status_code=400, detail=f"Unknown preset {preset_name!r}.")
            # Apply preset defaults unless explicitly overridden in same request
            for k in (
                "detector_model",
                "det_conf_thresh",
                "match_thresh",
                "uncertain_det_thresh",
                "gated_low_light_clahe",
                "enable_bounded_retry",
                "enable_track_aware_retry",
                "enable_padded_crop_refinement",
                "enable_occlusion_track_memory",
                "enable_staggered_refresh",
                "live_max_embeds_per_frame",
                "live_embed_budget_per_sec",
                "live_embed_burst",
                "enable_r50_second_opinion",
                "r50_match_thresh",
                "r50_min_unknown_obs",
                "r50_min_mbf_score",
                "r50_cooldown_s",
                "r50_result_max_age_s",
                "r50_foreground_first",
            ):
                if k in PRESETS[preset_name]:
                    updates.setdefault(k, PRESETS[preset_name][k])
        if "detector_input_size" in updates and updates["detector_input_size"] not in VALID_INPUT_SIZES:
            raise HTTPException(status_code=400, detail=f"Invalid detector_input_size {updates['detector_input_size']!r}.")
        if "detector_model" in updates and updates["detector_model"] not in VALID_DETECTOR_MODELS:
            raise HTTPException(status_code=400, detail=f"Invalid detector_model {updates['detector_model']!r}.")
        if "detector_backend" in updates:
            req_backend = updates["detector_backend"]
            if req_backend not in VALID_BACKENDS:
                raise HTTPException(status_code=400, detail=f"Invalid detector_backend {req_backend!r}.")
            detector_manager.set_preferred_backend(
                req_backend,
                input_size=updates.get("detector_input_size"),
                detector_model=updates.get("detector_model"),
            )
        elif "detector_input_size" in updates or "detector_model" in updates:
            if "detector_input_size" in updates:
                detector_manager.set_input_size(updates["detector_input_size"])
            if "detector_model" in updates:
                detector_manager.set_detector_model(updates["detector_model"])

        new_settings = db.update_settings(updates)
        camera_worker.invalidate_settings_cache()
        if "snapshot_retention_days" in updates or "max_snapshots" in updates:
            removed = db.prune_snapshots(
                retention_days=int(new_settings["snapshot_retention_days"]),
                max_snapshots=int(new_settings["max_snapshots"]),
            )
            for p in removed:
                Path(p).unlink(missing_ok=True)
        return {"settings": new_settings, "detector": detector_manager.status()}

    # --- People & Enrollment ---
    @app.get("/api/people")
    def list_people(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        return {"people": db.list_people(), "gallery_embeddings": gallery_store.size}

    @app.get("/api/people/{person_id}")
    def get_person(person_id: int, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        person = db.get_person(person_id)
        if not person:
            raise HTTPException(status_code=404, detail="Person not found.")
        return {"person": person}

    @app.post("/api/enroll/preview")
    async def enroll_preview(
        request: Request,
        file: UploadFile | None = File(default=None),
        source: str = Form(default="upload"),
    ) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        settings = db.get_pipeline_settings()

        if source == "live_camera":
            bgr = camera_worker.get_latest_raw_frame()
            if bgr is None:
                raise HTTPException(status_code=400, detail="No live camera frame available.")
        else:
            if file is None:
                raise HTTPException(status_code=400, detail="Image file is required.")
            data = await _read_bounded_upload(file, settings.max_upload_mb * 1024 * 1024)
            bgr = _decode_uploaded_image(data)

        try:
            det, crop, _ = pipeline.extract_single_enrollment_face(
                bgr,
                conf_thresh=max(0.40, settings.det_conf_thresh),
                nms_thresh=settings.nms_thresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        preview = bgr.copy()
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        cv2.rectangle(preview, (x1, y1), (x2, y2), (60, 210, 90), 2)
        for lx, ly in det.landmarks:
            cv2.circle(preview, (int(round(lx)), int(round(ly))), 3, (255, 220, 40), -1)

        return {
            "face_count": 1,
            "det_score": round(float(det.score), 4),
            "bbox": [round(float(v), 2) for v in det.bbox],
            "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in det.landmarks],
            "preview_jpeg": _encode_jpeg_b64(preview),
            "aligned_crop_jpeg": _encode_jpeg_b64(crop),
        }

    @app.post("/api/people", status_code=status.HTTP_201_CREATED)
    def create_person(payload: PersonCreateRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            person = db.create_person(payload.name, payload.notes)
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"person": person}

    @app.patch("/api/people/{person_id}")
    def update_person(person_id: int, payload: PersonUpdateRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            person = db.update_person(
                person_id, name=payload.name, notes=payload.notes, is_active=payload.is_active
            )
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not person:
            raise HTTPException(status_code=404, detail="Person not found.")
        gallery_store.rebuild_from_db()
        return {"person": person, "gallery_embeddings": gallery_store.size}

    @app.delete("/api/people/{person_id}")
    def delete_person(person_id: int, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            paths = db.delete_person(person_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for p in paths:
            Path(p).unlink(missing_ok=True)
        gallery_store.rebuild_from_db()
        return {"deleted": True, "person_id": person_id, "gallery_embeddings": gallery_store.size}

    @app.post("/api/people/{person_id}/samples", status_code=status.HTTP_201_CREATED)
    async def add_person_samples(
        person_id: int,
        request: Request,
        files: list[UploadFile] | None = File(default=None),
        source: str = Form(default="upload"),
    ) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        person = db.get_person(person_id)
        if not person:
            raise HTTPException(status_code=404, detail="Person not found.")
        settings = db.get_pipeline_settings()

        images: list[tuple[str, np.ndarray]] = []
        if source == "live_camera":
            bgr = camera_worker.get_latest_raw_frame()
            if bgr is None:
                raise HTTPException(status_code=400, detail="No live camera frame available.")
            images.append(("live_capture", bgr))
        else:
            if not files:
                raise HTTPException(status_code=400, detail="At least one enrollment image is required.")
            for upload in files:
                data = await _read_bounded_upload(upload, settings.max_upload_mb * 1024 * 1024)
                images.append((upload.filename or "upload.jpg", _decode_uploaded_image(data)))

        # Validate ALL images first so a multi-image enroll is atomic (rejects 0 or >1 faces)
        extracted: list[tuple[str, Any, np.ndarray, np.ndarray]] = []
        for fname, bgr in images:
            try:
                det, crop, emb = pipeline.extract_single_enrollment_face(
                    bgr,
                    conf_thresh=max(0.40, settings.det_conf_thresh),
                    nms_thresh=settings.nms_thresh,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"{fname}: {exc}",
                ) from exc
            extracted.append((fname, det, crop, emb))

        person_dir = enrollment_dir / f"person_{person_id}"
        person_dir.mkdir(parents=True, exist_ok=True)
        added = []
        for _, det, crop, emb in extracted:
            sample_file = person_dir / f"sample_{uuid.uuid4().hex[:12]}.jpg"
            cv2.imwrite(str(sample_file), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            sample = db.add_enrollment_sample(
                person_id=person_id,
                embedding=emb,
                det_score=float(det.score),
                image_path=str(sample_file),
            )
            r50_emb = pipeline.compute_secondary_embedding(crop)
            if r50_emb is not None:
                db.set_secondary_embedding(int(sample["id"]), r50_emb)
            added.append(sample)

        gallery_store.rebuild_from_db()
        return {
            "person": db.get_person(person_id),
            "added_samples": added,
            "gallery_embeddings": gallery_store.size,
        }

    @app.delete("/api/people/{person_id}/samples/{sample_id}")
    def delete_person_sample(person_id: int, sample_id: int, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            img_path = db.delete_enrollment_sample(person_id, sample_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if img_path:
            Path(img_path).unlink(missing_ok=True)
        gallery_store.rebuild_from_db()
        return {"deleted": True, "sample_id": sample_id, "gallery_embeddings": gallery_store.size}

    # --- Cameras & Live Feed ---
    @app.get("/api/cameras")
    def list_cameras(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        return {"cameras": db.list_cameras(redact=True), "live": camera_worker.status()}

    @app.post("/api/cameras", status_code=status.HTTP_201_CREATED)
    def create_camera(payload: CameraCreateRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        try:
            validated_url = validate_lan_camera_url(
                payload.url,
                allow_loopback=allow_loopback_cameras,
                resolve_dns=resolve_camera_dns,
            )
            cam = db.create_camera(payload.name, validated_url, payload.protocol)
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"camera": cam}

    @app.patch("/api/cameras/{camera_id}")
    def update_camera(camera_id: int, payload: CameraUpdateRequest, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        validated_url = None
        if payload.url is not None:
            try:
                validated_url = validate_lan_camera_url(
                    payload.url,
                    allow_loopback=allow_loopback_cameras,
                    resolve_dns=resolve_camera_dns,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            cam = db.update_camera(camera_id, name=payload.name, url=validated_url, protocol=payload.protocol)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found.")
        return {"camera": cam}

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: int, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        if camera_worker.status().get("camera_id") == camera_id:
            camera_worker.stop()
        try:
            db.delete_camera(camera_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "camera_id": camera_id}

    @app.post("/api/cameras/{camera_id}/start")
    def start_camera(camera_id: int, request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        cam = db.get_camera(camera_id, redact=False)
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found.")
        # Re-validate LAN endpoint before connecting
        try:
            validate_lan_camera_url(
                cam["url"], allow_loopback=allow_loopback_cameras, resolve_dns=resolve_camera_dns
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"live": camera_worker.start(cam)}

    @app.post("/api/cameras/stop")
    def stop_camera(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin",), check_csrf=True)
        return {"live": camera_worker.stop()}

    @app.get("/api/camera/status")
    def camera_status(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        return camera_worker.status()

    @app.post("/api/camera/reset-stats")
    def camera_reset_stats(request: Request) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"), check_csrf=True)
        return camera_worker.reset_stats()

    @app.get("/api/camera/snapshot")
    def camera_snapshot(request: Request) -> Response:
        auth.require_role(request, ("admin", "operator"))
        jpg = camera_worker.get_latest_annotated_jpeg()
        if jpg is None:
            raise HTTPException(status_code=404, detail="No live annotated frame available yet.")
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/camera/stream")
    def camera_stream(request: Request) -> StreamingResponse:
        auth.require_role(request, ("admin", "operator"))
        return StreamingResponse(
            camera_worker.iter_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # --- Uploaded Photo & Recorded Clip Analysis (shared pipeline) ---
    @app.post("/api/analyze/photo")
    async def analyze_photo(
        request: Request,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"), check_csrf=True)
        settings = db.get_pipeline_settings()
        data = await _read_bounded_upload(file, settings.max_upload_mb * 1024 * 1024)
        bgr = _decode_uploaded_image(data)

        analysis = pipeline.analyze_frame(bgr, settings, tracker=None)
        annotated = draw_frame_analysis(bgr, analysis)
        source_name = (file.filename or "uploaded_photo.jpg")[:120]

        event_ids: list[int] = []
        snap_path: str | None = None
        if settings.store_snapshots:
            snap_path = save_opt_in_snapshot(
                db,
                snapshots_dir,
                annotated,
                prefix="photo",
                retention_days=settings.snapshot_retention_days,
                max_snapshots=settings.max_snapshots,
            )

        if analysis.faces:
            for face in analysis.faces:
                ev = db.create_event(
                    source_type="photo",
                    source_name=source_name,
                    person_id=face.person_id,
                    identity_label=face.label,
                    outcome=face.outcome,
                    det_score=face.det_score,
                    match_score=face.match_score,
                    uncertain=face.uncertain,
                    backend_used=analysis.backend_used,
                    precision_used=analysis.precision_used,
                    fallback_active=analysis.fallback_active,
                    snapshot_path=snap_path,
                )
                event_ids.append(int(ev["id"]))
        else:
            ev = db.create_event(
                source_type="photo",
                source_name=source_name,
                identity_label=LABEL_NO_FACE,
                outcome=OUTCOME_NO_FACE,
                backend_used=analysis.backend_used,
                precision_used=analysis.precision_used,
                fallback_active=analysis.fallback_active,
                snapshot_path=snap_path,
            )
            event_ids.append(int(ev["id"]))

        return {
            "source_name": source_name,
            "face_count": len(analysis.faces),
            "faces": [f.to_dict() for f in analysis.faces],
            "backend_used": analysis.backend_used,
            "precision_used": analysis.precision_used,
            "fallback_active": analysis.fallback_active,
            "fallback_reason": analysis.fallback_reason,
            "detect_ms": round(analysis.detect_ms, 2),
            "embed_total_ms": round(analysis.embed_total_ms, 2),
            "total_ms": round(analysis.total_ms, 2),
            "annotated_preview": _encode_jpeg_b64(annotated),
            "event_ids": event_ids,
        }

    @app.post("/api/analyze/video")
    async def analyze_video(
        request: Request,
        file: UploadFile = File(...),
        frame_step: int = Form(default=1),
        save_annotated: bool = Form(default=True),
    ) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"), check_csrf=True)
        if frame_step < 1 or frame_step > 60:
            raise HTTPException(status_code=400, detail="frame_step must be between 1 and 60.")

        settings = db.get_pipeline_settings()
        data = await _read_bounded_upload(file, settings.max_upload_mb * 1024 * 1024)
        source_name = (file.filename or "uploaded_clip.mp4")[:120]
        suffix = Path(source_name).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        job_id = uuid.uuid4().hex[:12]
        out_video_path: Path | None = (media_out_dir / f"clip_{job_id}.mp4") if save_annotated else None

        try:
            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Invalid or unreadable video clip.")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or fps > 240.0:
                fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if width <= 0 or height <= 0:
                cap.release()
                raise HTTPException(status_code=400, detail="Video clip has invalid frame dimensions.")

            est_duration_s = (total_frames / fps) if total_frames > 0 else 0.0
            if est_duration_s > float(settings.max_clip_duration_s):
                cap.release()
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        f"Video duration ({est_duration_s:.1f}s) exceeds limit of "
                        f"{settings.max_clip_duration_s}s."
                    ),
                )

            writer = None
            if out_video_path is not None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_video_path), fourcc, max(1.0, fps / frame_step), (width, height))

            tracker = PerTrackTemporalMemory()
            timeline: list[dict[str, Any]] = []
            event_ids: list[int] = []
            det_times: list[float] = []
            e2e_times: list[float] = []
            processed_frames = 0
            face_frames = 0
            total_face_detections = 0
            last_meta: dict[str, Any] = detector_manager.status()
            first_annotated_b64: str | None = None

            t_wall0 = time.perf_counter()
            raw_idx = 0
            max_frames_allowed = int(settings.max_clip_duration_s * fps) + 2
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if raw_idx >= max_frames_allowed:
                    cap.release()
                    if writer is not None:
                        writer.release()
                    if out_video_path is not None:
                        out_video_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=f"Video duration exceeds limit of {settings.max_clip_duration_s}s.",
                    )

                if raw_idx % frame_step == 0:
                    ts_s = round(raw_idx / fps, 3)
                    analysis = pipeline.analyze_frame(frame, settings, tracker=tracker)
                    processed_frames += 1
                    det_times.append(analysis.detect_ms)
                    e2e_times.append(analysis.total_ms)
                    last_meta = {
                        "actual_backend": analysis.backend_used,
                        "actual_precision": analysis.precision_used,
                        "fallback_active": analysis.fallback_active,
                        "fallback_reason": analysis.fallback_reason,
                    }

                    if analysis.faces:
                        face_frames += 1
                        total_face_detections += len(analysis.faces)

                    annotated = draw_frame_analysis(
                        frame,
                        analysis,
                        header_text=(
                            f"t={ts_s:.2f}s | {analysis.backend_used} [{analysis.precision_used}]"
                        ),
                    )
                    if writer is not None:
                        writer.write(annotated)
                    if first_annotated_b64 is None or (analysis.faces and len(timeline) == 0):
                        first_annotated_b64 = _encode_jpeg_b64(annotated)

                    if analysis.faces:
                        timeline.append(
                            {
                                "frame_index": raw_idx,
                                "timestamp_s": ts_s,
                                "faces": [f.to_dict() for f in analysis.faces],
                            }
                        )
                        for face in analysis.faces:
                            tid = face.track_id if face.track_id is not None else -1
                            alert_key = f"person:{face.person_id}" if face.person_id is not None else face.label
                            if tracker.should_emit_alert(tid, alert_key, ts_s, settings.event_cooldown_s):
                                snap_path: str | None = None
                                if settings.store_snapshots:
                                    snap_path = save_opt_in_snapshot(
                                        db,
                                        snapshots_dir,
                                        annotated,
                                        prefix=f"clip_{job_id}",
                                        retention_days=settings.snapshot_retention_days,
                                        max_snapshots=settings.max_snapshots,
                                    )
                                ev = db.create_event(
                                    source_type="video_clip",
                                    source_id=job_id,
                                    source_name=source_name,
                                    track_id=face.track_id,
                                    person_id=face.person_id,
                                    identity_label=face.label,
                                    outcome=face.outcome,
                                    det_score=face.det_score,
                                    match_score=face.match_score,
                                    uncertain=face.uncertain,
                                    backend_used=analysis.backend_used,
                                    precision_used=analysis.precision_used,
                                    fallback_active=analysis.fallback_active,
                                    clip_timestamp_s=ts_s,
                                    snapshot_path=snap_path,
                                )
                                event_ids.append(int(ev["id"]))
                raw_idx += 1

            wall_s = max(1e-6, time.perf_counter() - t_wall0)
            cap.release()
            if writer is not None:
                writer.release()

            if processed_frames == 0:
                if out_video_path is not None:
                    out_video_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="Video clip contained zero decodable frames.")

            if not event_ids:
                ev = db.create_event(
                    source_type="video_clip",
                    source_id=job_id,
                    source_name=source_name,
                    identity_label=LABEL_NO_FACE,
                    outcome=OUTCOME_NO_FACE,
                    backend_used=str(last_meta["actual_backend"]),
                    precision_used=str(last_meta["actual_precision"]),
                    fallback_active=bool(last_meta["fallback_active"]),
                    clip_timestamp_s=0.0,
                )
                event_ids.append(int(ev["id"]))

            return {
                "job_id": job_id,
                "source_name": source_name,
                "source_fps": round(fps, 3),
                "total_frames_in_clip": raw_idx,
                "frame_step": frame_step,
                "processed_frames": processed_frames,
                "face_frames": face_frames,
                "no_face_frames": processed_frames - face_frames,
                "total_face_detections": total_face_detections,
                "wall_clock_elapsed_s": round(wall_s, 3),
                "wall_clock_fps": round(processed_frames / wall_s, 3),
                "detect_median_ms": round(float(np.median(det_times)), 2),
                "detect_p95_ms": round(float(np.percentile(det_times, 95)), 2),
                "e2e_median_ms": round(float(np.median(e2e_times)), 2),
                "e2e_p95_ms": round(float(np.percentile(e2e_times, 95)), 2),
                "backend_used": last_meta["actual_backend"],
                "precision_used": last_meta["actual_precision"],
                "fallback_active": last_meta["fallback_active"],
                "fallback_reason": last_meta["fallback_reason"],
                "annotated_video_url": f"/api/media/result/{job_id}" if out_video_path is not None else None,
                "preview_jpeg": first_annotated_b64,
                "event_ids": event_ids,
                "timeline": timeline,
            }
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/api/media/result/{job_id}")
    def get_annotated_clip(job_id: str, request: Request) -> FileResponse:
        auth.require_role(request, ("admin", "operator"))
        if not job_id.isalnum() or len(job_id) > 24:
            raise HTTPException(status_code=400, detail="Invalid job ID.")
        fpath = media_out_dir / f"clip_{job_id}.mp4"
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail="Annotated clip not found.")
        return FileResponse(path=str(fpath), media_type="video/mp4", filename=f"annotated_{job_id}.mp4")

    # --- Event History & Review ---
    @app.get("/api/events")
    def list_events(
        request: Request,
        start_time: str | None = Query(default=None),
        end_time: str | None = Query(default=None),
        source_type: str | None = Query(default=None),
        source_name: str | None = Query(default=None),
        outcome: str | None = Query(default=None),
        review_status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        auth.require_role(request, ("admin", "operator"))
        events = db.list_events(
            start_time=start_time,
            end_time=end_time,
            source_type=source_type,
            source_name=source_name,
            outcome=outcome,
            review_status=review_status,
            limit=limit,
            offset=offset,
        )
        # Never expose raw local filesystem paths over API
        for ev in events:
            ev.pop("snapshot_path", None)
        return {"events": events, "count": len(events)}

    @app.post("/api/events/{event_id}/review")
    def review_event(event_id: int, payload: EventReviewRequest, request: Request) -> dict[str, Any]:
        sess = auth.require_role(request, ("admin", "operator"), check_csrf=True)
        ev = db.review_event(
            event_id,
            review_status=payload.review_status,
            reviewed_by=sess.username,
            review_note=payload.review_note,
        )
        if not ev:
            raise HTTPException(status_code=404, detail="Event not found.")
        ev.pop("snapshot_path", None)
        return {"event": ev}

    @app.get("/api/events/{event_id}/snapshot")
    def get_event_snapshot(event_id: int, request: Request) -> FileResponse:
        auth.require_role(request, ("admin", "operator"))
        ev = db.get_event(event_id)
        if not ev or not ev.get("snapshot_path"):
            raise HTTPException(status_code=404, detail="No snapshot stored for this event.")
        snap = Path(ev["snapshot_path"])
        if not snap.is_file():
            raise HTTPException(status_code=404, detail="Snapshot file no longer exists.")
        return FileResponse(path=str(snap), media_type="image/jpeg")

    return app
