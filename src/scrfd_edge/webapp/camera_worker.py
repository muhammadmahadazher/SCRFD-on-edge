"""Single-active-camera live worker with bounded latest-frame queue and automatic reconnect."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import glob
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Protocol
import urllib.request

import cv2
import numpy as np

from .db import Database
from .network import redact_url
from .pipeline import (
    BoundedRetryController,
    PerTrackTemporalMemory,
    PipelineSettings,
    RecognitionPipeline,
    draw_frame_analysis,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FrameStreamReader(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]:
        ...

    def release(self) -> None:
        ...


class HttpSnapshotReader:
    """Polls an HTTP JPEG snapshot URL (e.g. Honor X9D IP Webcam /shot.jpg)."""

    def __init__(self, url: str, timeout_s: float = 3.0) -> None:
        self._url = url
        self._timeout_s = timeout_s
        self._closed = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._closed:
            return False, None
        try:
            req = urllib.request.Request(self._url, headers={"User-Agent": "SCRFD-on-edge/1.0"})
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = resp.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return False, None
            return True, frame
        except Exception:
            return False, None

    def release(self) -> None:
        self._closed = True


class HttpMjpegReader:
    """Pure-Python HTTP MJPEG reader for LAN IP cameras and Android IP Webcam (/video)."""

    def __init__(self, url: str, timeout_s: float = 4.0) -> None:
        self._url = url
        self._timeout_s = timeout_s
        req = urllib.request.Request(url, headers={"User-Agent": "SCRFD-on-edge/1.0"})
        self._resp = urllib.request.urlopen(req, timeout=timeout_s)
        self._buf = bytearray()
        self._closed = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._closed or self._resp is None:
            return False, None
        try:
            while not self._closed:
                start = self._buf.find(b"\xff\xd8")
                if start != -1:
                    end = self._buf.find(b"\xff\xd9", start + 2)
                    if end != -1:
                        jpg = bytes(self._buf[start : end + 2])
                        del self._buf[: end + 2]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            return True, frame
                        continue
                chunk = self._resp.read(16384)
                if not chunk:
                    return False, None
                self._buf.extend(chunk)
                if len(self._buf) > 4 * 1024 * 1024:
                    # Guard against malformed stream without JPEG markers
                    self._buf.clear()
                    return False, None
        except Exception:
            return False, None
        return False, None

    def release(self) -> None:
        self._closed = True
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None


class OpenCvStreamReader:
    """OpenCV VideoCapture wrapper for RTSP or HTTP video streams."""

    def __init__(self, url: str) -> None:
        self._cap = cv2.VideoCapture(url)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"Failed to open stream: {redact_url(url)}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def default_capture_factory(url: str, protocol: str) -> FrameStreamReader:
    proto = (protocol or "rtsp").lower()
    if proto == "http_snapshot":
        return HttpSnapshotReader(url)
    if proto == "http_mjpeg":
        return HttpMjpegReader(url)
    return OpenCvStreamReader(url)


def save_opt_in_snapshot(
    db: Database,
    snapshots_dir: Path,
    bgr_image: np.ndarray,
    *,
    prefix: str,
    retention_days: int,
    max_snapshots: int,
) -> str:
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    fname = f"{prefix}_{ts_tag}.jpg"
    fpath = snapshots_dir / fname
    cv2.imwrite(str(fpath), bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    removed = db.prune_snapshots(retention_days=retention_days, max_snapshots=max_snapshots)
    for old_path in removed:
        try:
            Path(old_path).unlink(missing_ok=True)
        except OSError:
            pass
    return str(fpath)


class LiveCameraWorker:
    """Manages one active live camera with a bounded latest-frame queue and automatic reconnect."""

    def __init__(
        self,
        *,
        db: Database,
        pipeline: RecognitionPipeline,
        snapshots_dir: Path,
        capture_factory: Callable[[str, str], FrameStreamReader] | None = None,
        reconnect_base_delay_s: float = 1.0,
        reconnect_max_delay_s: float = 8.0,
    ) -> None:
        self.db = db
        self.pipeline = pipeline
        self.snapshots_dir = Path(snapshots_dir)
        self._capture_factory = capture_factory or default_capture_factory
        self._reconnect_base_delay_s = float(reconnect_base_delay_s)
        self._reconnect_max_delay_s = float(reconnect_max_delay_s)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._preview_queue: queue.Queue[tuple[np.ndarray, Any, str]] = queue.Queue(maxsize=1)
        self._capture_thread: threading.Thread | None = None
        self._process_thread: threading.Thread | None = None
        self._preview_thread: threading.Thread | None = None
        self._tracker = PerTrackTemporalMemory()
        self._retry_controller = BoundedRetryController()
        self._cached_settings: PipelineSettings | None = None
        self._settings_fetched_at: float = 0.0
        self._settings_ttl_s: float = 0.25

        self._camera_id: int | None = None
        self._camera_name: str | None = None
        self._camera_url: str | None = None
        self._camera_protocol: str = "rtsp"

        self._status: str = "disconnected"
        self._reconnect_count: int = 0
        self._next_retry_at: float | None = None
        self._connected_since: str | None = None
        self._reconnecting_since: str | None = None
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=15)
        self._frames_captured: int = 0
        self._frames_processed: int = 0
        self._frames_displayed: int = 0
        self._dropped_frames: int = 0
        self._arcface_calls_total: int = 0
        self._retry_attempts: int = 0
        self._retry_helped: int = 0
        self._clahe_frames: int = 0
        self._capture_timestamps: deque[float] = deque(maxlen=120)
        self._fps_timestamps: deque[float] = deque(maxlen=120)
        self._display_timestamps: deque[float] = deque(maxlen=120)
        self._arcface_events: deque[tuple[float, int]] = deque(maxlen=120)
        self._total_latencies_ms: deque[float] = deque(maxlen=500)
        self._detect_latencies_ms: deque[float] = deque(maxlen=500)
        self._frame_resolution: str | None = None
        self._last_frame_at: str | None = None
        self._last_error: str | None = None
        self._latest_raw_bgr: np.ndarray | None = None
        self._latest_annotated_jpeg: bytes | None = None
        self._latest_faces: list[dict[str, Any]] = []
        self._frame_seq: int = 0
        self._frame_cond = threading.Condition()

    def start(self, camera: dict[str, Any]) -> dict[str, Any]:
        """Start monitoring the given camera (stopping any previously active camera)."""
        self.stop()
        with self._lock:
            self._stop_event.clear()
            while not self._frame_queue.empty():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break
            while not self._preview_queue.empty():
                try:
                    self._preview_queue.get_nowait()
                except queue.Empty:
                    break
            self._tracker.reset()
            self._retry_controller.reset()
            self._cached_settings = None
            self._settings_fetched_at = 0.0
            self._camera_id = int(camera["id"])
            self._camera_name = str(camera["name"])
            self._camera_url = str(camera["url"])
            self._camera_protocol = str(camera.get("protocol") or "rtsp")
            self._status = "connecting"
            self._reconnect_count = 0
            self._next_retry_at = None
            self._connected_since = None
            self._reconnecting_since = None
            self._frames_captured = 0
            self._frames_processed = 0
            self._frames_displayed = 0
            self._dropped_frames = 0
            self._arcface_calls_total = 0
            self._retry_attempts = 0
            self._retry_helped = 0
            self._clahe_frames = 0
            self._capture_timestamps.clear()
            self._fps_timestamps.clear()
            self._display_timestamps.clear()
            self._arcface_events.clear()
            self._total_latencies_ms.clear()
            self._detect_latencies_ms.clear()
            self._frame_resolution = None
            self._last_frame_at = None
            self._last_error = None
            self._latest_raw_bgr = None
            self._latest_annotated_jpeg = None
            self._latest_faces = []
            self.db.set_active_camera_flag(self._camera_id)

            self._capture_thread = threading.Thread(
                target=self._capture_loop, name="scrfd-cam-capture", daemon=True
            )
            self._process_thread = threading.Thread(
                target=self._process_loop, name="scrfd-cam-infer", daemon=True
            )
            self._preview_thread = threading.Thread(
                target=self._preview_loop, name="scrfd-cam-preview", daemon=True
            )
            self._capture_thread.start()
            self._process_thread.start()
            self._preview_thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            cap_t = self._capture_thread
            proc_t = self._process_thread
            prev_t = self._preview_thread
            self._capture_thread = None
            self._process_thread = None
            self._preview_thread = None
        with self._frame_cond:
            self._latest_annotated_jpeg = None
            self._frame_cond.notify_all()
        if cap_t is not None and cap_t.is_alive():
            cap_t.join(timeout=3.0)
        if proc_t is not None and proc_t.is_alive():
            proc_t.join(timeout=3.0)
        if prev_t is not None and prev_t.is_alive():
            prev_t.join(timeout=3.0)
        with self._lock:
            self._status = "disconnected"
            self._camera_id = None
            self._camera_name = None
            self._camera_url = None
            self._next_retry_at = None
            self._connected_since = None
            self._reconnecting_since = None
            self._fps_timestamps.clear()
            self._latest_faces = []
            self.db.set_active_camera_flag(None)
            return self.status()

    @staticmethod
    def _format_camera_error(exc: Exception) -> str:
        err_txt = str(exc)
        low = err_txt.lower()
        if "refused" in low:
            return (
                "Camera unavailable (connection refused). Open DroidCam or IP Webcam on the phone "
                "and verify the IP/port on the same Wi-Fi network."
            )
        if "no route" in low or "unreachable" in low or "name or service" in low:
            return (
                "Camera host unreachable. Check that the phone IP hasn't changed and both devices share the same LAN."
            )
        if "timed out" in low or "timeout" in low:
            return (
                "Camera connection timed out. Keep the phone awake, confirm DroidCam is streaming, and verify the IP."
            )
        return f"Stream error: {err_txt}"

    def test_connection(self, url: str, protocol: str = "rtsp", *, timeout_s: float = 3.5) -> dict[str, Any]:
        """Probe a camera URL by reading a single decodable frame without disrupting any active stream."""
        t0 = time.perf_counter()
        result: dict[str, Any] = {
            "reachable": False,
            "protocol": protocol,
            "url": redact_url(url),
            "latency_ms": None,
            "resolution": None,
            "detail": "Connection timed out.",
        }

        def _probe() -> None:
            reader: FrameStreamReader | None = None
            try:
                reader = self._capture_factory(url, protocol)
                ok, frame = reader.read()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if not ok or frame is None or frame.size == 0:
                    result["latency_ms"] = elapsed_ms
                    result["detail"] = "Connected to stream, but failed to decode a video frame."
                    return
                h, w = frame.shape[:2]
                result["reachable"] = True
                result["latency_ms"] = elapsed_ms
                result["resolution"] = f"{w}x{h}"
                result["detail"] = f"Stream reachable ({w}x{h}, {elapsed_ms:.0f} ms)."
            except Exception as exc:
                result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                result["detail"] = self._format_camera_error(exc)
            finally:
                if reader is not None:
                    try:
                        reader.release()
                    except Exception:
                        pass

        probe_thread = threading.Thread(target=_probe, name="scrfd-cam-probe", daemon=True)
        probe_thread.start()
        probe_thread.join(timeout=max(0.5, float(timeout_s)))
        if probe_thread.is_alive():
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            result["detail"] = (
                f"Timed out after {timeout_s:.1f}s waiting for a frame. "
                "Keep the phone screen awake, verify DroidCam is streaming, and check the IP/port."
            )
        return result

    def _enqueue_latest(self, frame: np.ndarray) -> None:
        """Bounded latest-frame queue: drop stale unprocessed frame instead of building latency."""
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
                with self._lock:
                    self._dropped_frames += 1
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            with self._lock:
                self._dropped_frames += 1

    def _capture_loop(self) -> None:
        delay = self._reconnect_base_delay_s
        while not self._stop_event.is_set():
            with self._lock:
                url = self._camera_url
                proto = self._camera_protocol
            if not url:
                break

            reader: FrameStreamReader | None = None
            try:
                reader = self._capture_factory(url, proto)
                with self._lock:
                    self._status = "connected"
                    self._last_error = None
                    self._next_retry_at = None
                    self._reconnecting_since = None
                    if self._connected_since is None:
                        self._connected_since = _utc_now_iso()
                delay = self._reconnect_base_delay_s

                while not self._stop_event.is_set():
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        raise RuntimeError("Stream interrupted or returned empty frame.")
                    with self._lock:
                        self._frames_captured += 1
                        self._capture_timestamps.append(time.perf_counter())
                        self._latest_raw_bgr = frame
                    self._enqueue_latest(frame)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                with self._lock:
                    self._status = "reconnecting"
                    self._reconnect_count += 1
                    self._last_error = self._format_camera_error(exc)
                    self._connected_since = None
                    if self._reconnecting_since is None:
                        self._reconnecting_since = _utc_now_iso()
                    self._next_retry_at = time.perf_counter() + delay
                self._stop_event.wait(timeout=delay)
                delay = min(self._reconnect_max_delay_s, delay * 2.0)
            finally:
                if reader is not None:
                    try:
                        reader.release()
                    except Exception:
                        pass

    def invalidate_settings_cache(self) -> None:
        with self._lock:
            self._cached_settings = None
            self._settings_fetched_at = 0.0

    def _get_cached_settings(self) -> PipelineSettings:
        now = time.perf_counter()
        with self._lock:
            if self._cached_settings is not None and (now - self._settings_fetched_at) < self._settings_ttl_s:
                return self._cached_settings
        fresh = self.db.get_pipeline_settings()
        with self._lock:
            self._cached_settings = fresh
            self._settings_fetched_at = now
        return fresh

    def _enqueue_preview(self, frame: np.ndarray, analysis: Any, header: str) -> None:
        """Non-blocking latest-frame handoff to the preview JPEG encoder thread."""
        if self._preview_queue.full():
            try:
                self._preview_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._preview_queue.put_nowait((frame, analysis, header))
        except queue.Full:
            pass

    def _preview_loop(self) -> None:
        """Dedicated preview annotation + JPEG encoding thread (~5.9ms off the inference critical path)."""
        while not self._stop_event.is_set() or not self._preview_queue.empty():
            try:
                frame, analysis, header = self._preview_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                annotated = draw_frame_analysis(frame, analysis, header_text=header, show_header=False)
                ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    with self._frame_cond:
                        self._latest_annotated_jpeg = buf.tobytes()
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
                    with self._lock:
                        self._frames_displayed += 1
                        self._display_timestamps.append(time.perf_counter())
            except Exception:
                pass

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                settings = self._get_cached_settings()
                analysis = self.pipeline.analyze_frame(
                    frame,
                    settings,
                    tracker=self._tracker,
                    live_embed_cadence=settings.live_embed_cadence,
                    retry_controller=self._retry_controller,
                )
                now_mono = time.perf_counter()

                with self._lock:
                    self._frames_processed += 1
                    self._arcface_calls_total += int(analysis.arcface_calls)
                    if analysis.retry_attempted:
                        self._retry_attempts += 1
                    if analysis.retry_helped:
                        self._retry_helped += 1
                    if analysis.clahe_applied:
                        self._clahe_frames += 1
                    self._fps_timestamps.append(now_mono)
                    self._arcface_events.append((now_mono, int(analysis.arcface_calls)))
                    self._total_latencies_ms.append(float(analysis.total_ms))
                    self._detect_latencies_ms.append(float(analysis.detect_ms))
                    self._frame_resolution = f"{frame.shape[1]}x{frame.shape[0]}"
                    self._last_frame_at = _utc_now_iso()
                    fps = self._compute_rate_locked(self._fps_timestamps)
                    cam_id = self._camera_id
                    cam_name = self._camera_name or "Live Camera"
                    self._latest_faces = [f.to_dict() for f in analysis.faces]

                header = (
                    f"{cam_name} | {analysis.detector_model} {analysis.backend_used} [{analysis.precision_used}] | "
                    f"{fps:.1f} FPS ({analysis.total_ms:.0f}ms)"
                )
                self._enqueue_preview(frame, analysis, header)

                # Per-track cooldown-gated event logging: count ONLY fresh embeddings as confirmation evidence
                now_wall = time.time()
                annotated_for_snap: np.ndarray | None = None
                for face in analysis.faces:
                    if not face.embedding_fresh:
                        continue
                    tid = face.track_id if face.track_id is not None else -1
                    alert_key = f"person:{face.person_id}" if face.person_id is not None else face.label
                    if self._tracker.should_emit_alert(tid, alert_key, now_wall, settings.event_cooldown_s):
                        snap_path: str | None = None
                        if settings.store_snapshots:
                            if annotated_for_snap is None:
                                annotated_for_snap = draw_frame_analysis(frame, analysis, header_text=header)
                            snap_path = save_opt_in_snapshot(
                                self.db,
                                self.snapshots_dir,
                                annotated_for_snap,
                                prefix=f"live_cam{cam_id or 0}",
                                retention_days=settings.snapshot_retention_days,
                                max_snapshots=settings.max_snapshots,
                            )
                        ev = self.db.create_event(
                            source_type="live_camera",
                            source_id=str(cam_id) if cam_id is not None else None,
                            source_name=cam_name,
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
                            snapshot_path=snap_path,
                        )
                        with self._lock:
                            self._recent_events.appendleft(
                                {
                                    "id": ev["id"],
                                    "occurred_at": ev["occurred_at"],
                                    "source_type": ev["source_type"],
                                    "source_name": ev["source_name"],
                                    "track_id": ev["track_id"],
                                    "person_id": ev["person_id"],
                                    "identity_label": ev["identity_label"],
                                    "outcome": ev["outcome"],
                                    "det_score": ev["det_score"],
                                    "match_score": ev["match_score"],
                                    "uncertain": ev["uncertain"],
                                    "has_snapshot": ev["has_snapshot"],
                                }
                            )
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Inference error: {exc}"

    @staticmethod
    def _compute_rate_locked(ts_deque: deque[float]) -> float:
        if len(ts_deque) < 2:
            return 0.0
        span = ts_deque[-1] - ts_deque[0]
        if span <= 1e-6:
            return 0.0
        return (len(ts_deque) - 1) / span

    def _compute_arcface_rate_locked(self) -> float:
        if len(self._arcface_events) < 2:
            return 0.0
        span = self._arcface_events[-1][0] - self._arcface_events[0][0]
        if span <= 1e-6:
            return 0.0
        total_calls = sum(c for _, c in list(self._arcface_events)[1:])
        return total_calls / span

    @staticmethod
    def _read_soc_temp_c() -> float | None:
        temps: list[float] = []
        for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                v = float(Path(p).read_text().strip())
                temps.append(v / 1000.0 if v > 1000.0 else v)
            except OSError:
                pass
        return round(max(temps), 1) if temps else None

    def get_latest_raw_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()

    def get_latest_annotated_jpeg(self) -> bytes | None:
        with self._frame_cond:
            return self._latest_annotated_jpeg

    def iter_mjpeg(self, timeout_s: float = 1.0):
        last_seq = -1
        while not self._stop_event.is_set():
            with self._frame_cond:
                if self._frame_seq == last_seq and not self._stop_event.is_set():
                    self._frame_cond.wait(timeout=timeout_s)
                if self._stop_event.is_set():
                    break
                if self._latest_annotated_jpeg is None:
                    continue
                if self._frame_seq == last_seq:
                    continue
                last_seq = self._frame_seq
                frame_bytes = self._latest_annotated_jpeg
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

    def reset_stats(self) -> dict[str, Any]:
        with self._lock:
            self._frames_captured = 0
            self._frames_processed = 0
            self._frames_displayed = 0
            self._dropped_frames = 0
            self._arcface_calls_total = 0
            self._retry_attempts = 0
            self._retry_helped = 0
            self._clahe_frames = 0
            self._capture_timestamps.clear()
            self._fps_timestamps.clear()
            self._display_timestamps.clear()
            self._arcface_events.clear()
            self._total_latencies_ms.clear()
            self._detect_latencies_ms.clear()
            return self.status()

    def status(self) -> dict[str, Any]:
        det_status = self.pipeline.detector_manager.status()
        with self._lock:
            tot = list(self._total_latencies_ms)
            det = list(self._detect_latencies_ms)
            proc_fps = round(self._compute_rate_locked(self._fps_timestamps), 2)
            inc_fps = round(self._compute_rate_locked(self._capture_timestamps), 2)
            disp_fps = round(self._compute_rate_locked(self._display_timestamps), 2)
            arc_rate = round(self._compute_arcface_rate_locked(), 2)
            drop_pct = round(100.0 * self._dropped_frames / max(1, self._frames_captured), 2)
            retry_rate_pct = round(100.0 * self._retry_attempts / max(1, self._frames_processed), 2)
            retry_help_pct = (
                round(100.0 * self._retry_helped / max(1, self._retry_attempts), 2) if self._retry_attempts else 0.0
            )
            return {
                "status": self._status,
                "camera_id": self._camera_id,
                "camera_name": self._camera_name,
                "camera_url": redact_url(self._camera_url or ""),
                "protocol": self._camera_protocol if self._camera_id is not None else None,
                "frame_resolution": self._frame_resolution,
                "incoming_fps": inc_fps,
                "processed_fps": proc_fps,
                "displayed_fps": disp_fps,
                "scrfd_passes_per_sec": proc_fps,
                "arcface_calls_per_sec": arc_rate,
                "arcface_calls_total": self._arcface_calls_total,
                "retry_attempts": self._retry_attempts,
                "retry_helped": self._retry_helped,
                "retry_rate_pct": retry_rate_pct,
                "retry_help_rate_pct": retry_help_pct,
                "clahe_frames": self._clahe_frames,
                "processing_median_ms": round(float(np.median(tot)), 2) if tot else None,
                "processing_p95_ms": round(float(np.percentile(tot, 95)), 2) if tot else None,
                "detect_median_ms": round(float(np.median(det)), 2) if det else None,
                "detect_p95_ms": round(float(np.percentile(det, 95)), 2) if det else None,
                "frames_captured": self._frames_captured,
                "frames_processed": self._frames_processed,
                "frames_displayed": self._frames_displayed,
                "dropped_frames": self._dropped_frames,
                "drop_rate_pct": drop_pct,
                "reconnect_count": self._reconnect_count,
                "next_retry_in_s": (
                    round(max(0.0, self._next_retry_at - time.perf_counter()), 1)
                    if self._next_retry_at is not None and self._status == "reconnecting"
                    else None
                ),
                "connected_since": self._connected_since,
                "reconnecting_since": self._reconnecting_since,
                "soc_temp_c": self._read_soc_temp_c(),
                "last_frame_at": self._last_frame_at,
                "last_error": self._last_error,
                "latest_faces": list(self._latest_faces),
                "recent_events": list(self._recent_events),
                **det_status,
            }
