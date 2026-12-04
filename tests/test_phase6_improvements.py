"""Phase 6 unit and regression tests: fast preprocessing, gated CLAHE, bounded 2nd-pass retry, Quality Mode, and WIDER eval."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

from scrfd_edge.decoder import Detection
from scrfd_edge.embedder import preprocess_aligned_face
from scrfd_edge.preprocess import (
    compute_fast_luma_and_thumb,
    preprocess_image,
    preprocess_image_nchw,
)
from scrfd_edge.webapp.db import Database
from scrfd_edge.webapp.gallery_store import ManagedGalleryStore
from scrfd_edge.webapp.pipeline import (
    BACKEND_CPU_ONNX,
    MODEL_SCRFD_25G,
    MODEL_SCRFD_500M,
    PRESET_QUALITY,
    PRESET_STANDARD,
    PRESETS,
    BoundedRetryController,
    FallbackDetectorManager,
    PerTrackTemporalMemory,
    PipelineSettings,
    RecognitionPipeline,
)
from scrfd_edge.webapp.camera_worker import LiveCameraWorker

# Reuse synthetic helpers from Phase 5 test module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_phase5_webapp import SyntheticEmbedder, _make_raw_outputs_for_faces  # noqa: E402


class _ScriptedDetector:
    """Deterministic detector returning pre-configured face lists per call."""

    def __init__(self, script: list[list[tuple[float, float, float, float, float]]], *, needs_rgb: bool = False) -> None:
        self._script = script
        self.calls = 0
        self.backend_name = "scripted-cpu"
        self.precision = "fp32"
        self.needs_rgb_uint8 = needs_rgb

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return _make_raw_outputs_for_faces(self._script[idx])

    def close(self) -> None:
        pass


def test_fast_preprocess_nchw_bit_exact_and_gated_clahe_non_mutating() -> None:
    rng = np.random.default_rng(42)
    bgr = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    bgr_copy = bgr.copy()

    rgb_u8, nchw_ref, lb_ref = preprocess_image(bgr, (640, 384))
    nchw_fast, lb_fast = preprocess_image_nchw(bgr, (640, 384))

    assert lb_ref == lb_fast
    assert rgb_u8.shape == (384, 640, 3)
    assert nchw_fast.shape == (1, 3, 384, 640)
    assert float(np.max(np.abs(nchw_ref - nchw_fast))) == 0.0

    # Low-light frame: CLAHE lifts contrast without mutating input frame
    dark = rng.integers(5, 35, size=(720, 1280, 3), dtype=np.uint8)
    dark_orig = dark.copy()
    luma, thumb = compute_fast_luma_and_thumb(dark)
    assert luma < 65.0
    assert thumb.ndim == 2
    nchw_dark, _ = preprocess_image_nchw(dark, (640, 384), apply_clahe=False)
    nchw_clahe, _ = preprocess_image_nchw(dark, (640, 384), apply_clahe=True)
    assert np.array_equal(dark, dark_orig), "CLAHE preprocessing must never mutate caller BGR buffer"
    assert np.std(nchw_clahe) > np.std(nchw_dark)
    assert np.array_equal(bgr, bgr_copy)

    # ArcFace 112x112 blobFromImage matches exact [-1, 1] RGB normalization
    crop = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    blob = preprocess_aligned_face(crop)
    expected = np.transpose((crop[:, :, ::-1].astype(np.float32) - 127.5) / 127.5, (2, 0, 1))[None, ...]
    assert float(np.max(np.abs(blob - expected))) < 1e-6


def test_bounded_retry_controller_signals_and_sliding_window_cap() -> None:
    ctrl = BoundedRetryController(window_frames=10, max_retries_per_window=2, min_gap_frames=2, probe_gap_frames=5)
    bright_thumb = np.full((90, 160), 140, dtype=np.uint8)
    dark_thumb = np.full((90, 160), 25, dtype=np.uint8)
    dummy_det = Detection(
        bbox=np.array([100, 100, 200, 220], dtype=np.float32),
        score=0.85,
        landmarks=np.zeros((5, 2), dtype=np.float32),
    )

    # 1. Bright static empty frames -> 0 retries!
    for _ in range(8):
        r = ctrl.evaluate([], 0.05, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=140.0, thumb=bright_thumb)
        assert r is None
        ctrl.observe_final_detections([])

    # 2. Confident face present -> 0 retries; then sudden disappearance -> track_lost!
    assert ctrl.evaluate([dummy_det], 0.85, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=140.0, thumb=bright_thumb) is None
    ctrl.observe_final_detections([dummy_det])

    r_lost = ctrl.evaluate([], 0.05, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=140.0, thumb=bright_thumb)
    assert r_lost == "track_lost"
    ctrl.observe_final_detections([])

    # 3. Immediate next frame blocked by min_gap_frames=2 even with subthreshold score
    r_gap = ctrl.evaluate([], 0.35, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=140.0, thumb=bright_thumb)
    assert r_gap is None
    ctrl.observe_final_detections([])

    # 4. Frame +2 triggers subthresh_candidate (2nd retry in window)
    r_sub = ctrl.evaluate([], 0.35, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=140.0, thumb=bright_thumb)
    assert r_sub == "subthresh_candidate"
    ctrl.observe_final_detections([])

    # 5. Next 7 frames are strictly capped by max_retries_per_window=2 even in dark scenes
    for _ in range(7):
        r_cap = ctrl.evaluate([], 0.35, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=25.0, thumb=dark_thumb)
        assert r_cap is None
        ctrl.observe_final_detections([])

    # 6. Once sliding window advances past 10 frames, dim_or_motion_probe fires
    r_dim = ctrl.evaluate([], 0.08, conf_thresh=0.45, uncertain_thresh=0.50, mean_luma=25.0, thumb=dark_thumb)
    assert r_dim == "dim_or_motion_probe"


def test_pipeline_bounded_second_pass_recovers_missed_face_and_logs_telemetry(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db")
    gallery = ManagedGalleryStore(db, gallery_dir=tmp_path / "gallery")
    primary = _ScriptedDetector(
        [
            [(220.0, 200.0, 80.0, 90.0, 0.88)],  # frame 0: primary detects face
            [],                                   # frame 1: primary completely misses face!
            [(220.0, 200.0, 80.0, 90.0, 0.87)],  # frame 2: primary detects again
        ]
    )
    secondary = _ScriptedDetector(
        [
            [(220.0, 200.0, 80.0, 90.0, 0.78)],  # recovers frame 1 miss!
        ]
    )
    det_mgr = FallbackDetectorManager(
        onnx_det_path=tmp_path / "missing_500m.onnx",
        ncnn_param_path=tmp_path / "missing.param",
        ncnn_bin_path=tmp_path / "missing.bin",
        preferred_backend=BACKEND_CPU_ONNX,
        input_size="640x640",
        cpu_factory=lambda: primary,
        secondary_factory=lambda: secondary,
    )
    pipe = RecognitionPipeline(detector_manager=det_mgr, embedder=SyntheticEmbedder(), gallery_store=gallery)
    tracker = PerTrackTemporalMemory()
    ctrl = BoundedRetryController()
    settings = PipelineSettings(det_conf_thresh=0.45, enable_bounded_retry=True, gated_low_light_clahe=True)
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    a0 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3, retry_controller=ctrl)
    assert len(a0.faces) == 1
    assert not a0.retry_attempted
    assert secondary.calls == 0

    a1 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3, retry_controller=ctrl)
    assert len(a1.faces) == 1
    assert a1.retry_attempted is True
    assert a1.retry_helped is True
    assert a1.retry_reason == "track_lost"
    assert secondary.calls == 1

    a2 = pipe.analyze_frame(frame, settings, tracker=tracker, live_embed_cadence=3, retry_controller=ctrl)
    assert len(a2.faces) == 1
    assert not a2.retry_attempted
    assert secondary.calls == 1
    db.close()


def test_quality_preset_and_async_preview_worker_telemetry(tmp_path: Path) -> None:
    assert PRESET_STANDARD in PRESETS
    assert PRESET_QUALITY in PRESETS
    assert PRESETS[PRESET_QUALITY]["detector_model"] == MODEL_SCRFD_25G
    assert PRESETS[PRESET_QUALITY]["enable_bounded_retry"] is False

    db = Database(tmp_path / "app.db")
    gallery = ManagedGalleryStore(db, gallery_dir=tmp_path / "gallery")
    primary = _ScriptedDetector(
        [
            [(220.0, 200.0, 80.0, 90.0, 0.90)],
            [],
            [(220.0, 200.0, 80.0, 90.0, 0.90)],
        ]
    )
    secondary = _ScriptedDetector([[(220.0, 200.0, 80.0, 90.0, 0.80)]])
    det_mgr = FallbackDetectorManager(
        onnx_det_path=tmp_path / "missing_500m.onnx",
        ncnn_param_path=tmp_path / "missing.param",
        ncnn_bin_path=tmp_path / "missing.bin",
        preferred_backend=BACKEND_CPU_ONNX,
        detector_model=MODEL_SCRFD_500M,
        input_size="640x640",
        cpu_factory=lambda: primary,
        secondary_factory=lambda: secondary,
    )
    pipe = RecognitionPipeline(detector_manager=det_mgr, embedder=SyntheticEmbedder(), gallery_store=gallery)

    class _LoopReader:
        def __init__(self) -> None:
            self.n = 0

        def read(self):
            self.n += 1
            time.sleep(0.02)
            return True, np.full((360, 640, 3), 120, dtype=np.uint8)

        def release(self) -> None:
            pass

    cam = db.create_camera("Test Cam", "http://192.168.1.10:4747/video", "http_mjpeg")
    worker = LiveCameraWorker(
        db=db,
        pipeline=pipe,
        snapshots_dir=tmp_path / "snaps",
        capture_factory=lambda url, proto: _LoopReader(),
    )
    worker.start(cam)
    try:
        deadline = time.time() + 3.0
        st = {}
        while time.time() < deadline:
            st = worker.status()
            if st["frames_processed"] >= 5 and st["frames_displayed"] >= 2 and st["retry_helped"] >= 1:
                break
            time.sleep(0.03)
        assert st["frames_processed"] >= 5
        assert st["frames_displayed"] >= 2
        assert st["frames_displayed"] <= st["frames_processed"]
        assert st["retry_attempts"] >= 1
        assert st["retry_helped"] >= 1
        assert st["retry_rate_pct"] > 0.0
        assert worker.get_latest_annotated_jpeg() is not None
        worker.invalidate_settings_cache()
    finally:
        worker.stop()
        db.close()


def test_widerface_benchmark_ignore_rules_and_fppi_calibration() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_widerface.py"
    spec = importlib.util.spec_from_file_location("benchmark_widerface", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # GT has 2 faces: idx 0 is VALID, idx 1 is IGNORE (e.g. hard-only face in easy split)
    gt_boxes = np.array([[10, 10, 50, 50], [100, 100, 130, 130]], dtype=np.float32)
    # Predictions: [0] matches valid GT, [1] matches ignore GT (should be ignored, NOT FP!), [2] is true FP
    pred_boxes = np.array([[10, 10, 50, 50], [100, 100, 130, 130], [300, 300, 340, 340]], dtype=np.float32)
    pred_scores = np.array([0.92, 0.80, 0.30], dtype=np.float32)

    sc, tp, ign = mod.evaluate_image_wider(pred_boxes, pred_scores, gt_boxes, valid_indices={0})
    assert tp.tolist() == [True, False, False]
    assert ign.tolist() == [False, True, False]

    summary = mod.summarize_setting([sc], [tp], [ign], total_valid_gt=1, num_images=2)
    assert summary["ap"] >= 0.99
    assert summary["at_thresholds"]["0.50"]["tp"] == 1
    assert summary["at_thresholds"]["0.50"]["fp"] == 0
    assert summary["recall_at_fppi"]["0.10"]["recall"] == 1.0
    assert summary["recall_at_fppi"]["0.10"]["threshold"] >= 0.90
