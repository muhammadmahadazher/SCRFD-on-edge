# SCRFD-on-Edge — Adaptive-Precision Face Recognition on RK3588

[![CI (CPU Unit Tests)](https://github.com/muhammadmahadazher/SCRFD-on-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammadmahadazher/SCRFD-on-edge/actions/workflows/ci.yml)
![Target](https://img.shields.io/badge/Hardware-Orange%20Pi%205%20Pro%20(RK3588S)-orange)
![Runtime](https://img.shields.io/badge/RKNN%20Lite2-2.3.2%20%7C%20RKNPU%200.9.8-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

Edge-first face detection and recognition pipeline built for the **Orange Pi 5 Pro (Rockchip RK3588S, 6 TOPS NPU, 16 GB RAM)** using **SCRFD-500M with 5 facial landmarks** in both **INT8** and **FP16** precision on Rockchip's RKNPU, paired with a planned **face embedding + CPU FAISS 1:N gallery** backend.

---

## Research Question: Landmark-Guided Adaptive FP16 Retries

On edge NPUs, **INT8 quantization** cuts inference latency and memory bandwidth compared to FP16, and performs nearly identically to FP32 on clear frontal faces. However, under hard edge conditions (small faces, off-angle pose, motion blur, or partial occlusion), INT8 quantization noise can degrade **five-point facial landmark geometry**—which directly corrupts downstream affine face alignment and cosine similarity in the embedding space.

> **Core hypothesis:** By running **SCRFD-500M INT8** as the fast default and triggering a selective **SCRFD-500M FP16 retry** only when detection confidence or five-landmark geometric consistency indicates uncertainty, an edge device can approach **FP16 alignment accuracy** at near-**INT8 average latency**.

---

## System Architecture

```mermaid
flowchart LR
    A["Smartphone Video Stream<br/>(RTSP / HTTP)<br/><i>Planned — NOT TESTED</i>"] --> B["Letterbox 640x640<br/>BGR->RGB Preprocess<br/><b>Implemented (Phase 1)</b>"]
    B --> C["SCRFD-500M INT8<br/>RK3588 NPU<br/><b>PASS (42.3 ms)</b>"]
    C --> D{"Landmark-Guided<br/>Retry Policy<br/><i>Planned (Phase 3)</i>"}
    D -- "Low conf / unstable 5-kps" --> E["SCRFD-500M FP16<br/>RK3588 NPU<br/><b>PASS (58.0 ms)</b>"]
    D -- "High quality" --> F["5-Point Affine<br/>Face Alignment<br/><i>Planned (Phase 2)</i>"]
    E --> F
    F --> G["Face Embedding Model<br/>(ArcFace / MobileFaceNet)<br/><i>Planned (Phase 2)</i>"]
    G --> H["CPU FAISS 1:N Gallery<br/>(512-D IndexFlatIP)<br/><i>Smoke-tested Phase 0;<br/>Integration Planned</i>"]
```

---

## Milestone & Hardware Readiness Status

| Milestone / Component | Status | Evidence / Notes |
| --- | --- | --- |
| **Phase 0 — Board & Environment** | **PASS** | Orange Pi 5 Pro (RK3588S), Armbian Resolute, kernel `6.1.172-vendor-rk35xx`, isolated Python `3.12.16`, OpenCV `5.1.0`, ONNX Runtime `1.32.0`, FAISS `1.16.0`, RKNN Lite2 `2.3.2` + RKNPU `0.9.8` |
| **Phase 0 — RKNN NPU Smoke Test (MobileNetV2)** | **PASS** | Official `mobilenet_v2_for_rk3588.rknn` (`v2.3.2`); `224×224` mean `13.41 ms` (`NPU_CORE_0`), Top-1 `[155] Shih-Tzu` |
| **Phase 1 — SCRFD-500M ONNX CPU Reference** | **PASS** | Fixed `640×640` `det_500m.onnx`; 1 face (`0.8011`) on positive image, `0` on negative image |
| **Phase 1 — SCRFD-500M RKNN INT8 (On-Board)** | **PASS** | RK3588 `NPU_CORE_0`: `IoU=0.9866` vs ONNX, mean landmark diff `0.661 px`, `0` false positives on negative image |
| **Phase 1 — SCRFD-500M RKNN FP16 (On-Board)** | **PASS** | RK3588 `NPU_CORE_0`: `IoU=0.9994` vs ONNX, mean landmark diff `0.028 px`, `0` false positives on negative image |
| **Phase 1 — CPU Unit Tests & PR CI** | **PASS** | Synthetic pytest checks (decoding, remapping, confidence filter, NMS, 5-landmark order, image & video CLI) |
| **Phase 2 — Prerecorded Demo Stills (`sample_face.png` / `sample_no_face.png`)** | **PASS** | Both INT8 (`0.8001`) and FP16 (`0.7993`) verified box + 5 landmarks on face sample and `0` detections on control |
| **Phase 2 — Prerecorded MP4 (`demo_input.mp4`, 288 frames)** | **PASS** | INT8 `20.13 FPS` (`41.18 ms` med / `43.50 ms` p95), FP16 `15.73 FPS` (`57.73 ms` med / `58.04 ms` p95); `96/96` normal, `96/96` dimmed, `0/96` no-face |
| **Live Phone Stream Input** | **NOT TESTED** | No smartphone stream URL supplied yet |
| **Phase 3 — Face Alignment & Embedding** | **PLANNED** | 5-point similarity transform + face embedding model on NPU/CPU |
| **Phase 4 — Adaptive INT8→FP16 Retry Policy & Live 1:N FAISS** | **PLANNED** | Landmark-guided uncertainty trigger & live streaming 1:N matching against 512-D CPU FAISS gallery |

---

## Measured On-Board Performance (Orange Pi 5 Pro, RK3588S)

### Phase 1 — SCRFD-500M (640×640, 5 Landmarks, `NPU_CORE_0`)

Measured on `rknn_retinaface_test.jpg` (`640×427`) and `dog_no_face.jpg` (`224×224`, negative control) using `scripts/run_scrfd.py` with `librknnrt 2.3.2` and RKNPU driver `0.9.8` after warm-up:

| Backend / Precision | Positive Score | vs ONNX Box IoU | vs ONNX 5-KPS Error (mean / max) | Negative Detections | Model Inference Mean (ms) | Full Pipeline Mean (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ONNX CPU (`onnxruntime 1.32.0`)** | `0.8011` | `1.0000` (ref) | `0.000 / 0.000 px` | `0` | `146.98` *(median `162.74`)* | `146.27` *(median `179.92`)* |
| **RKNN INT8 (`NPU_CORE_0`)** | `0.7980` | `0.9866` | `0.661 / 0.948 px` | `0` | **`42.30`** *(median `41.74`)* | **`51.30`** *(median `50.09`)* |
| **RKNN FP16 (`NPU_CORE_0`)** | `0.8013` | `0.9994` | `0.028 / 0.045 px` | `0` | **`57.98`** *(median `57.88`)* | **`64.78`** *(median `63.81`)* |

*Full pipeline latency covers letterbox resize, BGR→RGB preprocessing, model inference, 9-head SCRFD decoding, NMS, and coordinate remapping back to original image pixels.*

### Phase 2 — Prerecorded Demo Video (`demo_input.mp4`, 640×480, Source `24.0 FPS`, 288 Frames, `NPU_CORE_0`)

Run with identical thresholds (`conf=0.50`, `nms=0.40`), `core_mask=0`, `warmup=3`, and `frame_step=1` (all `288` frames: `normal` `0–95`, `dimmed` `96–191`, `no_face` `192–287`):

| Precision | Source FPS | Measured Processing FPS (Full / Detector-Only) | Detector Latency (Med / p95 ms) | Full Pipeline Latency (Med / p95 ms) | `normal` (`0–95`) | `dimmed` (`96–191`) | `no_face` (`192–287`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RKNN INT8** | `24.0` | **`20.13`** / `24.73` | **`41.18`** / **`43.50`** | `49.98` / `58.89` | `96/96` (`0.8222`) | `96/96` (`0.7899`) | `0/96` |
| **RKNN FP16** | `24.0` | **`15.73`** / `17.23` | **`57.73`** / **`58.04`** | `63.16` / `65.73` | `96/96` (`0.8223`) | `96/96` (`0.7892`) | `0/96` |

*Source FPS (`24.0`) is the container playback rate of `demo_input.mp4` and is reported separately from measured on-board processing FPS.*

### Phase 0 — MobileNetV2 NPU Smoke Test (Separate Baseline)

Recorded separately during Phase 0 bring-up (`mobilenet_v2_for_rk3588.rknn`, `NPU_CORE_0`, 2 warm-up + 10 timed runs):
- `1×3×224×224`: mean **`13.41 ms`** (median `13.06 ms`, Top-1 `[155] Shih-Tzu`)
- `1×3×160×160`: mean **`8.43 ms`** (median `8.48 ms`)
- `1×3×256×256`: mean **`17.42 ms`** (median `17.44 ms`)

---

## Quick Start

### 1. Run CPU-Only Unit Tests (Any Machine, No Hardware or Weights Needed)

```bash
git clone https://github.com/muhammadmahadazher/SCRFD-on-edge.git
cd SCRFD-on-edge
python3 -m venv .venv-test && source .venv-test/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Supply Permitted Models Locally

Weights and compiled `.rknn` files are excluded from Git. Follow [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md) to fetch InsightFace `det_500m.onnx` (`buffalo_sc.zip`, `v0.7`) and export both `scrfd_500m_bnkps_int8_rk3588.rknn` and `scrfd_500m_bnkps_fp16_rk3588.rknn` from the same fixed `640×640` ONNX using `scripts/convert_scrfd_rknn.py` in an isolated `rknn-toolkit2==2.3.2` environment.

### 3. Run SCRFD-500M on the Orange Pi 5 Pro

Using your board's Python 3.12 runtime environment (`~/cv-project/.venv` with `rknn-toolkit-lite2==2.3.2` and `librknnrt 2.3.2`):

```bash
# INT8 on RK3588 NPU core 0
~/cv-project/.venv/bin/python scripts/run_scrfd.py \
  --precision int8 \
  --model models/scrfd_500m_bnkps_int8_rk3588.rknn \
  --image path/to/face.jpg \
  --output outputs/face_int8.jpg \
  --json-out outputs/face_int8.json \
  --warmup 3 --runs 20 --core-mask 0

# FP16 on RK3588 NPU core 0
~/cv-project/.venv/bin/python scripts/run_scrfd.py \
  --precision fp16 \
  --model models/scrfd_500m_bnkps_fp16_rk3588.rknn \
  --image path/to/face.jpg \
  --output outputs/face_fp16.jpg \
  --json-out outputs/face_fp16.json \
  --warmup 3 --runs 20 --core-mask 0

# ONNX CPU reference
~/cv-project/.venv/bin/python scripts/run_scrfd.py \
  --precision onnx \
  --model models/scrfd_500m_bnkps_640x640.onnx \
  --image path/to/face.jpg \
  --output outputs/face_onnx.jpg

# Local MP4 video (INT8 or FP16) with per-segment metrics
~/cv-project/.venv/bin/python scripts/run_scrfd.py \
  --precision int8 \
  --model models/scrfd_500m_bnkps_int8_rk3588.rknn \
  --video demo_pack/demo_input.mp4 \
  --conf-thresh 0.50 --nms-thresh 0.40 --core-mask 0 --warmup 3 --frame-step 1 \
  --segments "normal:0-95,dimmed:96-191,no_face:192-287" \
  --output outputs/demo_int8.mp4 \
  --json-out outputs/demo_int8.json
```

---

## Repository Layout

```text
├── .github/workflows/ci.yml      # Pull-request CPU-only pytest workflow
├── AGENTS.md                     # Branching, PR, CI, and hardware-test policy
├── docs/MODEL_PROVENANCE.md      # Source SHA-256, conversion config, preprocessing contract
├── scripts/
│   ├── convert_scrfd_rknn.py     # Fixed 640x640 ONNX + RKNN INT8/FP16 converter
│   └── run_scrfd.py              # Reproducible single-image CLI entrypoint
├── src/scrfd_edge/
│   ├── backends.py               # ONNX CPU and RKNNLite INT8/FP16 backends
│   ├── cli.py                    # CLI argument parsing, warm-up, separate timings
│   ├── decoder.py                # Multi-stride box & 5-landmark decoding + NMS
│   ├── preprocess.py             # Letterbox 640x640 preprocessing & coordinate remap
│   ├── video.py                  # Local MP4 runner, p95/median timings, segment stats
│   └── visualize.py              # Box, score, and color-coded 5-landmark drawing
└── tests/test_scrfd.py           # Synthetic CPU-only unit tests
```

## Contributing

See [AGENTS.md](AGENTS.md) for the required PR, CI, and Orange Pi hardware verification workflow.
