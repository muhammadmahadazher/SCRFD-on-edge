"""CPU-only unit tests for SCRFD-500M preprocessing, decoding, remapping, NMS, landmarks, and CLI.

Runs without Rockchip hardware or pretrained model weights using synthetic tensors and images.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scrfd_edge.cli import build_parser, main as cli_main
from scrfd_edge.decoder import (
    DEFAULT_NUM_ANCHORS,
    DEFAULT_STRIDES,
    LANDMARK_NAMES,
    decode_scrfd_outputs,
    distance2bbox,
    distance2kps,
    generate_anchor_centers,
    nms_boxes,
)
from scrfd_edge.preprocess import (
    DEFAULT_INPUT_SIZE,
    LetterboxInfo,
    preprocess_image,
    remap_boxes,
    remap_detections,
    remap_landmarks,
)


def _make_empty_scrfd_outputs(input_size=(640, 640)) -> list[np.ndarray]:
    """Create 9 zero-initialized SCRFD output tensors matching det_500m.onnx layout."""
    w, h = input_size
    scores, bboxes, kps = [], [], []
    for s in DEFAULT_STRIDES:
        n = (h // s) * (w // s) * DEFAULT_NUM_ANCHORS
        scores.append(np.zeros((n, 1), dtype=np.float32))
        bboxes.append(np.zeros((n, 4), dtype=np.float32))
        kps.append(np.zeros((n, 10), dtype=np.float32))
    return scores + bboxes + kps


def _inject_synthetic_face(
    raw_outputs: list[np.ndarray],
    stride_idx: int,
    anchor_idx: int,
    score: float,
    box_xyxy: tuple[float, float, float, float],
    landmarks_5x2: np.ndarray,
    input_size=(640, 640),
) -> None:
    """Encode an exact ground-truth face box + 5 landmarks at a specific stride and anchor index."""
    stride = DEFAULT_STRIDES[stride_idx]
    centers = generate_anchor_centers(input_size=input_size, stride=stride, num_anchors=DEFAULT_NUM_ANCHORS)
    cx, cy = centers[anchor_idx]

    x1, y1, x2, y2 = box_xyxy
    raw_outputs[stride_idx][anchor_idx, 0] = score
    raw_outputs[3 + stride_idx][anchor_idx, :] = np.array(
        [(cx - x1) / stride, (cy - y1) / stride, (x2 - cx) / stride, (y2 - cy) / stride],
        dtype=np.float32,
    )
    offsets = (landmarks_5x2 - np.array([cx, cy], dtype=np.float32)) / float(stride)
    raw_outputs[6 + stride_idx][anchor_idx, :] = offsets.reshape(10)


class TestAnchorAndDecoding:
    def test_anchor_counts_for_640x640(self) -> None:
        c8 = generate_anchor_centers((640, 640), stride=8, num_anchors=2)
        c16 = generate_anchor_centers((640, 640), stride=16, num_anchors=2)
        c32 = generate_anchor_centers((640, 640), stride=32, num_anchors=2)
        assert c8.shape == (12800, 2)
        assert c16.shape == (3200, 2)
        assert c32.shape == (800, 2)
        # First cell (row=0, col=0) has 2 anchors at (0, 0); next col has (8, 0)
        np.testing.assert_allclose(c8[0], [0.0, 0.0])
        np.testing.assert_allclose(c8[1], [0.0, 0.0])
        np.testing.assert_allclose(c8[2], [8.0, 0.0])

    def test_distance2bbox_and_distance2kps(self) -> None:
        pts = np.array([[100.0, 200.0]], dtype=np.float32)
        dist_box = np.array([[20.0, 30.0, 40.0, 50.0]], dtype=np.float32)
        box = distance2bbox(pts, dist_box)
        np.testing.assert_allclose(box, [[80.0, 170.0, 140.0, 250.0]])

        kps_offsets = np.array([[-15, -10, 15, -10, 0, 5, -12, 20, 12, 20]], dtype=np.float32)
        kps = distance2kps(pts, kps_offsets)
        assert kps.shape == (1, 5, 2)
        expected = np.array([[[85, 190], [115, 190], [100, 205], [88, 220], [112, 220]]], dtype=np.float32)
        np.testing.assert_allclose(kps, expected)

    def test_decode_box_and_five_landmark_ordering(self) -> None:
        raw = _make_empty_scrfd_outputs()
        gt_box = (120.0, 80.0, 280.0, 280.0)
        gt_kps = np.array(
            [
                [160.0, 150.0],  # left_eye
                [240.0, 150.0],  # right_eye
                [200.0, 195.0],  # nose
                [170.0, 235.0],  # left_mouth
                [230.0, 235.0],  # right_mouth
            ],
            dtype=np.float32,
        )
        _inject_synthetic_face(raw, stride_idx=1, anchor_idx=500, score=0.92, box_xyxy=gt_box, landmarks_5x2=gt_kps)

        dets = decode_scrfd_outputs(raw, conf_threshold=0.5, nms_threshold=0.4)
        assert len(dets) == 1
        det = dets[0]
        assert det.score == pytest.approx(0.92, abs=1e-5)
        np.testing.assert_allclose(det.bbox, gt_box, atol=1e-3)
        np.testing.assert_allclose(det.landmarks, gt_kps, atol=1e-3)

        # Verify canonical 5-landmark ordering semantics
        assert LANDMARK_NAMES == ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")
        d = det.to_dict()["landmarks"]
        assert d["left_eye"][0] < d["right_eye"][0]
        assert d["left_eye"][1] < d["nose"][1] < d["left_mouth"][1]
        assert d["left_mouth"][0] < d["right_mouth"][0]

    def test_decode_robust_to_shuffled_outputs_and_batch_dim(self) -> None:
        raw = _make_empty_scrfd_outputs()
        gt_box = (300.0, 200.0, 460.0, 420.0)
        gt_kps = np.array(
            [[340, 270], [420, 270], [380, 320], [350, 370], [410, 370]], dtype=np.float32
        )
        _inject_synthetic_face(raw, stride_idx=2, anchor_idx=120, score=0.88, box_xyxy=gt_box, landmarks_5x2=gt_kps)

        # Permute tensor order and add leading batch dim=1 (as RKNN outputs can do)
        perm = [8, 2, 5, 0, 6, 3, 7, 4, 1]
        shuffled = [raw[i][np.newaxis, ...] for i in perm]
        dets = decode_scrfd_outputs(shuffled, conf_threshold=0.5, nms_threshold=0.4)
        assert len(dets) == 1
        np.testing.assert_allclose(dets[0].bbox, gt_box, atol=1e-3)
        np.testing.assert_allclose(dets[0].landmarks, gt_kps, atol=1e-3)


class TestConfidenceFilteringAndNMS:
    def test_confidence_filtering(self) -> None:
        raw = _make_empty_scrfd_outputs()
        kps = np.array([[50, 50], [70, 50], [60, 60], [52, 72], [68, 72]], dtype=np.float32)
        _inject_synthetic_face(raw, 0, 10, 0.49, (30, 30, 90, 90), kps)
        _inject_synthetic_face(raw, 1, 20, 0.50, (200, 200, 280, 280), kps + 180)
        _inject_synthetic_face(raw, 2, 30, 0.85, (400, 400, 520, 520), kps + 380)

        dets = decode_scrfd_outputs(raw, conf_threshold=0.5, nms_threshold=0.4)
        assert [round(d.score, 2) for d in dets] == [0.85, 0.50]

        # Negative / empty case when all below threshold
        dets_high = decode_scrfd_outputs(raw, conf_threshold=0.95, nms_threshold=0.4)
        assert dets_high == []

    def test_nms_suppresses_overlap_and_preserves_distinct(self) -> None:
        boxes = np.array(
            [
                [100.0, 100.0, 200.0, 200.0],  # high score
                [105.0, 105.0, 205.0, 205.0],  # heavy overlap -> suppressed
                [350.0, 350.0, 450.0, 450.0],  # distinct face -> kept
            ],
            dtype=np.float32,
        )
        scores = np.array([0.95, 0.80, 0.70], dtype=np.float32)
        keep = nms_boxes(boxes, scores, iou_threshold=0.4)
        assert keep == [0, 2]

    def test_decode_end_to_end_nms_across_strides(self) -> None:
        raw = _make_empty_scrfd_outputs()
        kps_a = np.array([[130, 140], [170, 140], [150, 165], [135, 190], [165, 190]], dtype=np.float32)
        # Same face detected on stride 8 (lower score) and stride 16 (higher score)
        _inject_synthetic_face(raw, 0, 100, 0.72, (100, 100, 200, 220), kps_a)
        _inject_synthetic_face(raw, 1, 100, 0.91, (102, 101, 202, 221), kps_a)
        # Second distant face on stride 32
        kps_b = kps_a + np.array([300.0, 250.0], dtype=np.float32)
        _inject_synthetic_face(raw, 2, 100, 0.83, (400, 350, 500, 470), kps_b)

        dets = decode_scrfd_outputs(raw, conf_threshold=0.5, nms_threshold=0.4)
        assert len(dets) == 2
        assert dets[0].score == pytest.approx(0.91, abs=1e-5)
        assert dets[1].score == pytest.approx(0.83, abs=1e-5)


class TestPreprocessAndRemapping:
    @pytest.mark.parametrize(
        "orig_hw,expected_resized_wh",
        [
            ((720, 1280), (640, 360)),   # 16:9 landscape
            ((1280, 720), (360, 640)),   # 9:16 portrait
            ((640, 640), (640, 640)),    # square
        ],
    )
    def test_letterbox_preprocess_and_exact_coord_remap(
        self, orig_hw: tuple[int, int], expected_resized_wh: tuple[int, int]
    ) -> None:
        h, w = orig_hw
        # Solid blue in BGR -> becomes (0, 0, 255) in RGB after swap
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = 255

        rgb_u8, nchw_f32, info = preprocess_image(img, DEFAULT_INPUT_SIZE)
        assert rgb_u8.shape == (640, 640, 3)
        assert rgb_u8.dtype == np.uint8
        assert nchw_f32.shape == (1, 3, 640, 640)
        assert nchw_f32.dtype == np.float32
        assert (info.resized_width, info.resized_height) == expected_resized_wh

        # Check BGR->RGB swap and (pixel - 127.5) / 128.0 normalization in active region
        assert tuple(rgb_u8[0, 0]) == (0, 0, 255)
        assert nchw_f32[0, 0, 0, 0] == pytest.approx((0.0 - 127.5) / 128.0, abs=1e-5)
        assert nchw_f32[0, 2, 0, 0] == pytest.approx((255.0 - 127.5) / 128.0, abs=1e-5)

        # Round-trip box + 5 landmarks from original space -> model space -> original space
        orig_box = np.array([[w * 0.2, h * 0.15, w * 0.6, h * 0.75]], dtype=np.float32)
        orig_kps = np.array(
            [
                [
                    [w * 0.30, h * 0.35],
                    [w * 0.50, h * 0.35],
                    [w * 0.40, h * 0.50],
                    [w * 0.33, h * 0.62],
                    [w * 0.47, h * 0.62],
                ]
            ],
            dtype=np.float32,
        )
        model_box = orig_box.copy()
        model_box[:, [0, 2]] *= info.scale_x
        model_box[:, [1, 3]] *= info.scale_y
        model_kps = orig_kps.copy()
        model_kps[:, :, 0] *= info.scale_x
        model_kps[:, :, 1] *= info.scale_y

        np.testing.assert_allclose(remap_boxes(model_box, info), orig_box, atol=1e-3)
        np.testing.assert_allclose(remap_landmarks(model_kps, info), orig_kps, atol=1e-3)

    def test_remap_clips_to_image_bounds(self) -> None:
        info = LetterboxInfo(
            orig_width=320,
            orig_height=240,
            input_width=640,
            input_height=640,
            resized_width=640,
            resized_height=480,
            scale_x=2.0,
            scale_y=2.0,
        )
        boxes = np.array([[-20.0, -10.0, 700.0, 520.0]], dtype=np.float32)
        remapped = remap_boxes(boxes, info)
        np.testing.assert_allclose(remapped, [[0.0, 0.0, 320.0, 240.0]])


class TestCLI:
    def test_parser_requires_explicit_precision_and_validates_choices(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["--precision", "int8", "--model", "m.rknn", "--image", "a.jpg", "--warmup", "1", "--runs", "3"]
        )
        assert args.precision == "int8"
        assert args.warmup == 1
        assert args.runs == 3

        with pytest.raises(SystemExit):
            parser.parse_args(["--precision", "bf16", "--model", "m.rknn", "--image", "a.jpg"])

        with pytest.raises(SystemExit):
            parser.parse_args(["--model", "m.rknn", "--image", "a.jpg"])

    def test_cli_end_to_end_with_mock_backend(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        img_path = tmp_path / "sample.png"
        model_path = tmp_path / "dummy.rknn"
        out_img = tmp_path / "annotated.png"
        out_json = tmp_path / "result.json"

        cv2.imwrite(str(img_path), np.full((360, 640, 3), 128, dtype=np.uint8))
        model_path.write_bytes(b"mock-rknn")

        raw = _make_empty_scrfd_outputs()
        gt_kps = np.array(
            [[220, 120], [280, 120], [250, 155], [228, 190], [272, 190]], dtype=np.float32
        )
        _inject_synthetic_face(raw, 1, 200, 0.94, (190, 80, 310, 220), gt_kps)

        class MockBackend:
            def __init__(self, precision: str, model_path: Path, core_mask: str = "0") -> None:
                self.precision = precision
                self.backend_name = f"mock-{precision}"
                self.calls = 0
                self.closed = False

            def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
                self.calls += 1
                assert rgb_uint8.shape == (640, 640, 3)
                assert nchw_float32.shape == (1, 3, 640, 640)
                return raw

            def close(self) -> None:
                self.closed = True

        created: list[MockBackend] = []

        def factory(precision: str, model_path: Path, core_mask: str = "0") -> MockBackend:
            b = MockBackend(precision=precision, model_path=model_path, core_mask=core_mask)
            created.append(b)
            return b

        rc = cli_main(
            [
                "--precision",
                "fp16",
                "--model",
                str(model_path),
                "--image",
                str(img_path),
                "--output",
                str(out_img),
                "--json-out",
                str(out_json),
                "--warmup",
                "1",
                "--runs",
                "3",
            ],
            backend_factory=factory,
        )
        assert rc == 0
        assert len(created) == 1
        assert created[0].closed is True
        # 1 warmup + 3 model-only + 3 full-pipeline = 7 calls
        assert created[0].calls == 7
        assert out_img.is_file()
        assert out_json.is_file()

        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["precision"] == "fp16"
        assert payload["num_detections"] == 1
        assert payload["detections"][0]["score"] == pytest.approx(0.94, abs=1e-4)
        assert list(payload["detections"][0]["landmarks"].keys()) == list(LANDMARK_NAMES)
        assert "mean_ms" in payload["timing_model_inference"]
        assert "mean_ms" in payload["timing_full_pipeline"]
        assert json.loads(capsys.readouterr().out)["num_detections"] == 1

    def test_video_cli_mutually_exclusive_with_image(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "--precision",
                "int8",
                "--model",
                "m.rknn",
                "--video",
                "demo.mp4",
                "--frame-step",
                "2",
                "--segments",
                "normal:0-5,dimmed:6-11,no_face:12-17",
            ]
        )
        assert args.video == Path("demo.mp4")
        assert args.image is None
        assert args.frame_step == 2

        with pytest.raises(SystemExit):
            parser.parse_args(["--precision", "int8", "--model", "m.rknn", "--image", "a.png", "--video", "v.mp4"])

    def test_video_cli_end_to_end_segments_and_metrics(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from scrfd_edge.video import summarize_latencies_ms

        stats = summarize_latencies_ms([10.0, 20.0, 30.0, 40.0, 100.0])
        assert stats["median_ms"] == pytest.approx(30.0)
        assert stats["p95_ms"] == pytest.approx(88.0)

        vid_path = tmp_path / "synthetic_demo.mp4"
        model_path = tmp_path / "dummy.rknn"
        out_vid = tmp_path / "annotated.mp4"
        out_json = tmp_path / "video_report.json"
        model_path.write_bytes(b"mock-rknn")

        # Create a 12-frame 24 FPS synthetic MP4 with 3 brightness-coded segments:
        # frames 0..3: normal (bright 200), frames 4..7: dimmed (60), frames 8..11: no_face (10)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 24.0, (320, 240))
        assert writer.isOpened()
        for idx in range(12):
            val = 200 if idx < 4 else (60 if idx < 8 else 10)
            writer.write(np.full((240, 320, 3), val, dtype=np.uint8))
        writer.release()

        raw_face = _make_empty_scrfd_outputs()
        gt_kps = np.array(
            [[220, 120], [280, 120], [250, 155], [228, 190], [272, 190]], dtype=np.float32
        )
        _inject_synthetic_face(raw_face, 1, 200, 0.91, (190, 80, 310, 220), gt_kps)
        raw_empty = _make_empty_scrfd_outputs()

        class MockVideoBackend:
            def __init__(self, precision: str, model_path: Path, core_mask: str = "0") -> None:
                self.precision = precision
                self.backend_name = f"mock-{precision}"
                self.calls = 0
                self.closed = False

            def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
                self.calls += 1
                # Return a face on normal/dimmed brightness, empty on dark no_face frames
                mean_pix = float(rgb_uint8[:240, :320, :].mean())
                return raw_face if mean_pix > 30.0 else raw_empty

            def close(self) -> None:
                self.closed = True

        rc = cli_main(
            [
                "--precision",
                "int8",
                "--model",
                str(model_path),
                "--video",
                str(vid_path),
                "--output",
                str(out_vid),
                "--json-out",
                str(out_json),
                "--warmup",
                "1",
                "--frame-step",
                "2",
                "--segments",
                "normal:0-3,dimmed:4-7,no_face:8-11",
            ],
            backend_factory=MockVideoBackend,
        )
        assert rc == 0
        assert out_vid.is_file()
        assert out_json.is_file()

        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["mode"] == "video"
        assert payload["source_fps"] == pytest.approx(24.0, abs=0.5)
        assert payload["processed_frames"] == 6  # frames 0, 2, 4, 6, 8, 10
        assert payload["measured_processing_fps"] > 0.0
        assert "median_ms" in payload["detector_latency_ms"]
        assert "p95_ms" in payload["detector_latency_ms"]

        segs = payload["segments"]
        assert segs["normal"]["frames_processed"] == 2
        assert segs["normal"]["total_detections"] == 2
        assert segs["dimmed"]["frames_processed"] == 2
        assert segs["dimmed"]["total_detections"] == 2
        assert segs["no_face"]["frames_processed"] == 2
        assert segs["no_face"]["total_detections"] == 0

        # Verify annotated video can be opened and has exactly 6 written frames
        cap = cv2.VideoCapture(str(out_vid))
        written = 0
        while cap.isOpened():
            ok, _ = cap.read()
            if not ok:
                break
            written += 1
        cap.release()
        assert written == 6
        assert json.loads(capsys.readouterr().out)["processed_frames"] == 6
