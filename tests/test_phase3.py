"""CPU-only unit tests for Phase 3: 5-landmark alignment, embedding normalization, and no-face path."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from scrfd_edge.align import (
    ARCFACE_DST_112,
    align_face,
    estimate_alignment_matrix,
    transform_landmarks,
)
from scrfd_edge.consistency import detect_and_embed_frame, main as compare_main
from scrfd_edge.decoder import DEFAULT_NUM_ANCHORS, DEFAULT_STRIDES, generate_anchor_centers
from scrfd_edge.embedder import (
    EMBED_DIM,
    EMBED_INPUT_SIZE,
    cosine_similarity,
    l2_normalize,
    preprocess_aligned_face,
)


def _make_empty_outputs() -> list[np.ndarray]:
    scores, bboxes, kps = [], [], []
    for s in DEFAULT_STRIDES:
        n = (640 // s) * (640 // s) * DEFAULT_NUM_ANCHORS
        scores.append(np.zeros((n, 1), dtype=np.float32))
        bboxes.append(np.zeros((n, 4), dtype=np.float32))
        kps.append(np.zeros((n, 10), dtype=np.float32))
    return scores + bboxes + kps


def _inject_face(
    raw: list[np.ndarray],
    stride_idx: int,
    anchor_idx: int,
    score: float,
    box_xyxy: tuple[float, float, float, float],
    kps_5x2: np.ndarray,
) -> None:
    stride = DEFAULT_STRIDES[stride_idx]
    centers = generate_anchor_centers((640, 640), stride=stride, num_anchors=DEFAULT_NUM_ANCHORS)
    cx, cy = centers[anchor_idx]
    x1, y1, x2, y2 = box_xyxy
    raw[stride_idx][anchor_idx, 0] = score
    raw[3 + stride_idx][anchor_idx, :] = np.array(
        [(cx - x1) / stride, (cy - y1) / stride, (x2 - cx) / stride, (y2 - cy) / stride],
        dtype=np.float32,
    )
    raw[6 + stride_idx][anchor_idx, :] = ((kps_5x2 - np.array([cx, cy], dtype=np.float32)) / stride).reshape(10)


class TestLandmarkAlignment:
    def test_similarity_matrix_maps_rotated_scaled_landmarks_to_template(self) -> None:
        # Apply a known rotation (18 deg), scale (2.2x), and translation to ARCFACE_DST_112
        angle = math.radians(18.0)
        scale = 2.2
        tx, ty = 140.0, 95.0
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float32)
        src_kps = (ARCFACE_DST_112 * scale) @ rot.T + np.array([tx, ty], dtype=np.float32)

        matrix = estimate_alignment_matrix(src_kps, image_size=112)
        assert matrix.shape == (2, 3)

        projected = transform_landmarks(src_kps, matrix)
        np.testing.assert_allclose(projected, ARCFACE_DST_112, atol=1e-2)

    def test_align_face_warps_markers_to_expected_112x112_positions(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        src_kps = ARCFACE_DST_112 * 2.0 + np.array([180.0, 100.0], dtype=np.float32)
        for x, y in src_kps:
            cv2.circle(img, (int(round(x)), int(round(y))), 6, (0, 255, 0), -1)

        crop, matrix = align_face(img, src_kps, image_size=112)
        assert crop.shape == (112, 112, 3)
        assert crop.dtype == np.uint8
        assert matrix.shape == (2, 3)

        # Each template landmark position should sample the green marker
        for tx, ty in ARCFACE_DST_112:
            pixel = crop[int(round(ty)), int(round(tx))]
            assert int(pixel[1]) > 200

    def test_align_rejects_invalid_landmarks(self) -> None:
        with pytest.raises(ValueError):
            estimate_alignment_matrix(np.zeros((4, 2), dtype=np.float32))
        bad = ARCFACE_DST_112.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            estimate_alignment_matrix(bad)


class TestEmbeddingPreprocessingAndNormalization:
    def test_preprocess_aligned_face_rgb_order_and_range(self) -> None:
        # Pure blue in BGR -> (0, 0, 255) in RGB -> (-1.0, -1.0, +1.0) after (x - 127.5) / 127.5
        crop_bgr = np.zeros((112, 112, 3), dtype=np.uint8)
        crop_bgr[:, :, 0] = 255

        blob = preprocess_aligned_face(crop_bgr, EMBED_INPUT_SIZE)
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32
        assert blob[0, 0, 0, 0] == pytest.approx(-1.0, abs=1e-5)  # R
        assert blob[0, 1, 0, 0] == pytest.approx(-1.0, abs=1e-5)  # G
        assert blob[0, 2, 0, 0] == pytest.approx(1.0, abs=1e-5)   # B

    def test_l2_normalize_unit_length_and_error_handling(self) -> None:
        rng = np.random.default_rng(7)
        raw = rng.standard_normal(EMBED_DIM).astype(np.float32) * 10.0
        unit = l2_normalize(raw)
        assert unit.shape == (EMBED_DIM,)
        assert float(np.linalg.norm(unit)) == pytest.approx(1.0, abs=1e-6)

        with pytest.raises(ValueError):
            l2_normalize(np.zeros(EMBED_DIM, dtype=np.float32))
        with pytest.raises(ValueError):
            l2_normalize(np.array([], dtype=np.float32))
        with pytest.raises(ValueError):
            l2_normalize(np.array([1.0, np.nan, 2.0], dtype=np.float32))

    def test_cosine_similarity_properties(self) -> None:
        v = np.array([3.0, 4.0, 0.0], dtype=np.float32)
        ortho = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        assert cosine_similarity(v, 5.0 * v) == pytest.approx(1.0, abs=1e-6)
        assert cosine_similarity(v, -v) == pytest.approx(-1.0, abs=1e-6)
        assert cosine_similarity(v, ortho) == pytest.approx(0.0, abs=1e-6)

        with pytest.raises(ValueError):
            cosine_similarity(np.ones(4, dtype=np.float32), np.ones(5, dtype=np.float32))


class TestNoFacePathAndConsistencyCLI:
    def test_no_face_path_skips_embedder_and_returns_zero_embeddings(self) -> None:
        empty_raw = _make_empty_outputs()

        class EmptyDetector:
            precision = "int8"
            backend_name = "mock-empty"

            def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
                return empty_raw

            def close(self) -> None:
                pass

        class FailIfCalledEmbedder:
            input_size = (112, 112)
            embedding_dim = 512
            calls = 0

            def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
                self.calls += 1
                raise AssertionError("Embedder must not be called when zero faces are detected")

            def close(self) -> None:
                pass

        img = np.full((480, 640, 3), 64, dtype=np.uint8)
        embedder = FailIfCalledEmbedder()
        results, det_ms = detect_and_embed_frame(img, EmptyDetector(), embedder, conf_thresh=0.5, nms_thresh=0.4)
        assert results == []
        assert det_ms >= 0.0
        assert embedder.calls == 0

    def test_compare_cli_end_to_end_stills_and_video(self, tmp_path: Path) -> None:
        face_img = tmp_path / "sample_face.png"
        no_face_img = tmp_path / "sample_no_face.png"
        vid_path = tmp_path / "demo.mp4"
        m_i8 = tmp_path / "int8.rknn"
        m_f16 = tmp_path / "fp16.rknn"
        m_emb = tmp_path / "w600k_mbf.onnx"
        crops_dir = tmp_path / "crops"
        json_out = tmp_path / "phase3.json"

        for p in (m_i8, m_f16, m_emb):
            p.write_bytes(b"mock")

        # Bright image = face, dark image = no-face
        cv2.imwrite(str(face_img), np.full((480, 640, 3), 200, dtype=np.uint8))
        cv2.imwrite(str(no_face_img), np.full((480, 640, 3), 10, dtype=np.uint8))

        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 240))
        assert writer.isOpened()
        for i in range(6):
            val = 200 if i < 2 else (80 if i < 4 else 10)
            writer.write(np.full((240, 320, 3), val, dtype=np.uint8))
        writer.release()

        raw_i8 = _make_empty_outputs()
        raw_f16 = _make_empty_outputs()
        raw_empty = _make_empty_outputs()
        kps = ARCFACE_DST_112 * 1.5 + np.array([200.0, 100.0], dtype=np.float32)
        _inject_face(raw_i8, 1, 200, 0.89, (180, 80, 360, 290), kps + 0.5)
        _inject_face(raw_f16, 1, 200, 0.90, (180, 80, 360, 290), kps)

        class MockDetector:
            def __init__(self, precision: str, model_path: Path, core_mask: str = "0") -> None:
                self.precision = precision
                self.backend_name = f"mock-{precision}"
                self._face_raw = raw_i8 if precision == "int8" else raw_f16

            def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
                return self._face_raw if float(rgb_uint8[:200, :200].mean()) > 30.0 else raw_empty

            def close(self) -> None:
                pass

        class MockEmbedder:
            input_size = (112, 112)
            embedding_dim = 512
            runtime_version = "mock-1.0"

            def __init__(self, model_path: Path) -> None:
                self.calls = 0

            def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
                self.calls += 1
                assert aligned_bgr.shape == (112, 112, 3)
                vec = np.arange(1, 513, dtype=np.float32) + float(aligned_bgr.mean()) * 1e-4
                return l2_normalize(vec)

            def close(self) -> None:
                pass

        rc = compare_main(
            [
                "--int8-model",
                str(m_i8),
                "--fp16-model",
                str(m_f16),
                "--embed-model",
                str(m_emb),
                "--face-image",
                str(face_img),
                "--no-face-image",
                str(no_face_img),
                "--video",
                str(vid_path),
                "--frame-indices",
                "0,2,4",
                "--segments",
                "normal:0-1,dimmed:2-3,no_face:4-5",
                "--warmup",
                "1",
                "--still-runs",
                "2",
                "--crops-dir",
                str(crops_dir),
                "--json-out",
                str(json_out),
            ],
            detector_factory=MockDetector,
            embedder_factory=MockEmbedder,
        )
        assert rc == 0
        payload = json.loads(json_out.read_text(encoding="utf-8"))

        assert payload["still_face"]["comparison"]["paired"] is True
        assert payload["still_face"]["comparison"]["cosine_similarity"] > 0.999
        assert Path(payload["still_face"]["saved_crops"]["int8"]).is_file()
        assert Path(payload["still_face"]["saved_crops"]["fp16"]).is_file()
        assert payload["no_face_control"]["passed"] is True
        assert payload["no_face_control"]["int8_num_embeddings"] == 0
        assert payload["no_face_control"]["fp16_num_embeddings"] == 0

        vf = payload["video_frames"]
        assert vf["paired_frames"] == 2
        assert vf["segments"]["normal"]["paired_frames"] == 1
        assert vf["segments"]["dimmed"]["paired_frames"] == 1
        assert vf["segments"]["no_face"]["int8_embeddings"] == 0
        assert vf["segments"]["no_face"]["fp16_embeddings"] == 0
