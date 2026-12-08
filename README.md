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
    C --> D{"Landmark-Guided<br/>Retry Policy<br/><i>Planned (Phase 4)</i>"}
    D -- "Low conf / unstable 5-kps" --> E["SCRFD-500M FP16<br/>RK3588 NPU<br/><b>PASS (58.0 ms)</b>"]
    D -- "High quality" --> F["5-Point Similarity<br/>Face Alignment (112x112)<br/><b>PASS (0.34–0.95 ms)</b>"]
    E --> F
    F --> G["ArcFace Embedding<br/>(w600k_mbf.onnx, CPU)<br/><b>PASS (~19 ms, 512-D)</b>"]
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
| **Phase 3 — 5-Landmark Alignment & CPU Embeddings (`w600k_mbf.onnx`)** | **PASS** | `sample_face.png` INT8 vs FP16 cosine **`0.9982`**, `sample_no_face.png` `0` embeddings; `demo_input.mp4` paired cosine `0.9951–0.9984` (consistency check); 23 CPU tests passing |
| **Live CPU Web App (`main`)** | **PASS** | FastAPI + SQLite + CPU FAISS 1:N (`640×384`, 4T CPU FP32, cadence `3`, `0.45` WIDER knee, gated CLAHE, bounded `2.5G` retry + `Quality Mode`); `20.17 FPS` physical Honor X9D (PR #5 `df45d4b`) and `19.83 FPS` Phase 6 720p streamed replay (`180s`, HTTPS preview) |
| **Phase 4 — NPU Adaptive INT8→FP16 Retry Experiment (PR #4)** | **PENDING (PR #4)** | RK3588 NPU INT8→FP16 adaptive-retry experiment and hardware validation gate remain isolated in PR #4 |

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

### Phase 3 — Alignment & Embedding Cross-Precision Consistency (`w600k_mbf.onnx` CPU)

Cross-precision consistency check comparing L2-normalized 512-D ArcFace embeddings (`w600k_mbf.onnx` on `CPUExecutionProvider`, `112×112` RGB `(x - 127.5) / 127.5`) produced from INT8- vs FP16-aligned crops on the Orange Pi 5 Pro (`NPU_CORE_0`, `conf=0.50`, `nms=0.40`):

| Input | Paired Frames / Embeddings | Paired Cosine Similarity (INT8 vs FP16) | 5-KPS Delta (mean / max) | Alignment Latency (Median) | CPU Embedding Latency (Median) |
| --- | --- | ---: | ---: | ---: | ---: |
| `sample_face.png` (10 runs) | `1` INT8 / `1` FP16 | **`0.998204`** | `0.245 / 0.424 px` | `0.946–0.955 ms` | `18.739–19.041 ms` |
| `sample_no_face.png` (control) | `0` INT8 / `0` FP16 | `N/A` (no-face **PASS**) | — | — | — |
| `demo_input.mp4` `normal` (`0, 32, 64, 95`) | `4 / 4` paired | min `0.995143` · med **`0.997724`** · max `0.998386` | `0.260–0.420 px` | `0.341 ms` *(all video)* | `19.933 ms` *(all video)* |
| `demo_input.mp4` `dimmed` (`96, 128, 160, 191`) | `4 / 4` paired | min `0.995512` · med **`0.996795`** · max `0.997707` | `0.398–0.507 px` | *(included above)* | *(included above)* |
| `demo_input.mp4` `no_face` (`200, 240, 280`) | `0` INT8 / `0` FP16 | `N/A` (no-face **PASS**) | — | — | — |

*Note: Because `demo_input.mp4` applies synthetic zoom/dimming to one public-domain photograph, these paired cosine similarities measure cross-precision pipeline consistency between INT8 and FP16 detectors rather than multi-identity recognition accuracy.*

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

# Phase 3: INT8 vs FP16 alignment & CPU ArcFace embedding consistency check
~/cv-project/.venv/bin/python scripts/compare_embeddings.py \
  --int8-model models/scrfd_500m_bnkps_int8_rk3588.rknn \
  --fp16-model models/scrfd_500m_bnkps_fp16_rk3588.rknn \
  --embed-model models/w600k_mbf.onnx \
  --face-image demo_pack/sample_face.png \
  --no-face-image demo_pack/sample_no_face.png \
  --video demo_pack/demo_input.mp4 \
  --crops-dir outputs/phase3/crops \
  --json-out outputs/phase3/consistency_report.json
```

---

## Repository Layout

```text
├── .github/workflows/ci.yml      # Pull-request CPU-only pytest workflow
├── AGENTS.md                     # Branching, PR, CI, and hardware-test policy
├── docs/MODEL_PROVENANCE.md      # Source SHA-256, conversion config, preprocessing contract
├── scripts/
│   ├── compare_embeddings.py     # Phase 3 INT8 vs FP16 alignment & embedding consistency CLI
│   ├── convert_scrfd_rknn.py     # Fixed 640x640 ONNX + RKNN INT8/FP16 converter
│   └── run_scrfd.py              # Reproducible single-image & MP4 video CLI entrypoint
├── src/scrfd_edge/
│   ├── align.py                  # 5-landmark similarity alignment to 112x112 ArcFace template
│   ├── backends.py               # ONNX CPU and RKNNLite INT8/FP16 backends
│   ├── cli.py                    # CLI argument parsing, warm-up, separate timings
│   ├── consistency.py            # Cross-precision INT8 vs FP16 embedding consistency runner
│   ├── decoder.py                # Multi-stride box & 5-landmark decoding + NMS
│   ├── embedder.py               # ArcFace ONNX CPU embedder, L2 norm, cosine similarity
│   ├── preprocess.py             # Letterbox 640x640 preprocessing & coordinate remap
│   ├── video.py                  # Local MP4 runner, p95/median timings, segment stats
│   └── visualize.py              # Box, score, and color-coded 5-landmark drawing
└── tests/
    ├── test_phase3.py            # Synthetic CPU tests: alignment, L2 norm, no-face path, CLI
    └── test_scrfd.py             # Synthetic CPU tests: SCRFD decode, remap, NMS, image/video CLI
```

## Contributing

## Local Web App: Staffed Entry Monitoring & Voluntary Attendance (CPU-Only Ready)

An isolated local **FastAPI + SQLite + CPU FAISS** web application runs directly from a fresh checkout on CPU without requiring the RK3588 NPU or `rknnlite`. It supports one active LAN camera plus uploaded photos and recorded clips using the unified multi-face recognition pipeline (`SCRFD` → 5-landmark similarity alignment → `ArcFace` CPU ONNX → `FAISS IndexFlatIP`).

- **Tested Standard preset (default, ~20 FPS):** **4-thread CPU ONNX FP32 with worker spinning disabled** (`cpu_onnx_fp32`: `intra_op_num_threads=4`, `inter_op_num_threads=1`, `session.intra_op.allow_spinning=0` for SCRFD and ArcFace), **`SCRFD-500M` at `640×384`** (`det_conf_thresh=0.45`, frozen from the WIDER FACE `0.25 FPPI` knee; `match_thresh=0.45`), **live-only staggered fair recognition scheduling with a frozen `8.0` embeddings/sec token-bucket budget (`live_embed_budget_per_sec=8.0`, `live_embed_burst=2`, `live_max_embeds_per_frame=1`, `cadence=3`)** (prioritizes new, crossing, reacquired, gallery-changed, and uncertain tracks over stable cadence refreshes, preserves SCRFD-only breathing frames in crowded scenes, enforces caps even when `live_embed_cadence=1`, and never reuses stale identities if a crossing/reacquired/uncached face is deferred; offline analysis and enrollment always embed every frame), **opt-in foreground-first 1-thread async `w600k_r50` second opinion** (`enable_r50_second_opinion=False` in Standard default, `True` in Quality Mode or opt-in Settings toggle; `r50_foreground_first=True`, `r50_match_thresh=0.42`, `r50_min_unknown_obs=3`, `r50_min_mbf_score=0.22`, `r50_cooldown_s=1.5`, `r50_result_max_age_s=1.2`, separate R50 FAISS index, admits only on a full shared token `>= 1.0` when no urgent MBF refresh is waiting, charges token and marks the 1-attempt cap only after submission succeeds, and discards delayed results immediately on crossing, track loss, reacquisition, gallery change, expiry, or tracker reset; gracefully disabled when `w600k_r50.onnx` is absent), **detection-canvas-only gated low-light CLAHE** (`mean_luma < 65`, preserving the original 720p source frame for ArcFace alignment), **bounded 2nd-pass `SCRFD-2.5G` retry** (`enable_bounded_retry=True`, `enable_track_aware_retry=False` in live Standard), **conservative occlusion track memory** (`enable_occlusion_track_memory=True`, rolling L2-normalized embedding averaging and occlusion hold on unbroken confirmed tracks at fixed `match_thresh`, immediately wiped on crossings, reacquisition, lost tracks, or gallery changes), `cv2.dnn.blobFromImage` tensor preprocessing, and an asynchronous latest-frame JPEG preview encoder thread.
- **Additional presets & backends:** **Quality Mode** (`preset="quality"`, standalone `SCRFD-2.5G` `640×384` @ `0.45` + gated CLAHE + bounded full-res 720p padded small-face crop refinement `enable_padded_crop_refinement=True` + occlusion track memory + staggered 1-embed/frame live budget; optional `w600k_r50.onnx` embedder with rebuilt gallery for max occlusion accuracy), **High Sensitivity** (`0.28` detect / conservative `0.52` match), and optional **Mali-G610 MC4 PanVK Vulkan FP16/FP32** with automatic GPU → CPU fallback.
- **Security & privacy:** Argon2id password hashing, expiring server-side sessions, CSRF headers on all state-changing routes, `admin` vs `operator` RBAC, self-signed LAN HTTPS (`openssl`), admin-configured private LAN-only camera endpoints (credentials masked in API/logs), metadata-only events by default with opt-in retention-bounded snapshots, and local-only storage (`data/`, `models/`, `certs/`, `*.db`, `*.faiss`) excluded from Git.

### Official WIDER FACE Validation Benchmark (3,226 Images, 4T CPU FP32, Spinning Off)

Measured on the Orange Pi 5 Pro using `scripts/benchmark_widerface.py` (matching official `eval_tools/evaluation.m` ignore rules; weights & datasets kept strictly local, provenance in [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md)):

| Detector & Shape | Infer Med / p95 (ms) | Easy AP | Medium AP | Hard AP | Easy Recall @ 0.05 FPPI | Medium Recall @ 0.05 FPPI | Hard Recall @ 0.05 FPPI | Medium Recall @ 0.25 FPPI (`conf`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SCRFD 500M `640×384`** (default) | **31.99 / 43.41** | 0.8932 | 0.8601 | 0.6172 | 0.7905 | 0.7060 | 0.3793 | 0.7808 (`0.456`) |
| **SCRFD 500M `640×640`** (paper ref) | 31.56 / 57.24 | 0.9080 | 0.8829 | 0.6914 | 0.8040 | 0.7332 | 0.4160 | 0.8119 (`0.455`) |
| **SCRFD 2.5G `640×384`** (Quality Mode / 2nd pass) | **50.49 / 55.75** | **0.9301** | **0.9023** | **0.6993** | **0.8511** | **0.7771** | **0.4410** | **0.8415** (`0.450`) |
| **SCRFD 2.5G `640×640`** (paper ref) | 84.14 / 94.35 | 0.9376 | 0.9190 | 0.7690 | 0.8565 | 0.7982 | 0.4842 | 0.8652 (`0.448`) |
| **SCRFD 10G `640×384`** (reference) | 164.56 / 170.62 | **0.9487** | **0.9273** | **0.7676** | **0.8885** | **0.8236** | **0.4838** | **0.8832** (`0.459`) |

### Live Streaming Performance (Orange Pi 5 Pro, 720p Feed + Active HTTPS Preview)

Physical-phone capture and controlled streamed-replay results are reported separately:

| Test Harness & Mode (`1280×720`, `640×384`, 4T CPU FP32, cadence `3`) | Duration | Incoming FPS | Unique Processed FPS | Unique Displayed FPS (HTTPS) | Drop Rate | Total Med / p95 (ms) | Retry Rate | SoC Temp (Med / Peak) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Physical Honor X9D DroidCam** — PR #5 baseline (`df45d4b`, `500M @ 0.50`) | 151.0 s | 20.41 | **20.17** | **20.16** (`3,045` f, `0` err) | 1.17% | 31.6–62.0 ms p95 | 0.0% | 56.4 / 60.1 °C |
| **Streamed 720p Replay** — Phase 6 Standard (`500M @ 0.45`, CLAHE, bounded `2.5G`) | 180.1 s | 20.01 | **19.83** | **19.84** (`3,572` f, `0` err) | **0.83%** | **30.0 / 83.3 ms** | **0.87%** | **62.8 / 65.6 °C** |
| **Streamed 720p Doorway Soak** — Occlusion-Robust Standard (`A3` + `8/s` token bucket, mobile-only default) | 60.0 s | 20.00 | **19.85** | **19.85** (`1,191` f, `0` err) | **0.67%** | **26.7 / 58.2 ms** | 1.01% | **56.4 °C** |
| **Streamed 720p Doorway Soak** — Standard + Opt-in Foreground-First 1T Async `R50` | 60.0 s | 20.00 | **19.85** | **19.85** (`1,191` f, `0` err) | **0.67%** | **26.2 / 54.0 ms** | 1.01% | **55.5 °C** |
| **Streamed 720p Replay** — Phase 6 Quality Mode (`SCRFD 2.5G @ 0.45`, CLAHE) | 60.1 s | 20.01 | **14.78** | **14.80** (`889` f, `0` err) | 26.12% | 56.3 / 106.8 ms | 0.0% | 79.5 / 82.2 °C |

*Note: Physical-phone live validation on the consolidated Standard/Quality presets and occlusion-robust updates is pending for the final Honor X9D test round; the `20.17 FPS` row reflects the verified PR #5 (`df45d4b`) physical Honor X9D soak.*

### Occlusion Robustness Evaluation (Up to 50% Coverage — Real & Controlled Separate)

Real-occlusion benchmarks (WIDER FACE & COFW) and deterministic controlled box-area occlusion video replays (`intel-iot-devkit/sample-videos`, strictly disjoint Tuning `2` people / `3` clips vs Holdout `8` people / `5` source clips) are reported strictly separately.

#### 1. Real Occlusions — WIDER FACE Validation (`3,226` images, `39,123` valid GT faces, `640×384 @ 0.45`)

| Annotated Occlusion × Face Size | GT Faces | SCRFD 500M Recall | SCRFD 2.5G Recall | Delta |
| --- | ---: | ---: | ---: | ---: |
| `none` × `large (>=96px)` / `medium (32–96px)` / `small (<32px)` | 1,678 / 6,004 / 15,752 | 96.07% / 90.89% / 35.88% | **97.56% / 94.30% / 43.68%** | +1.49 / +3.41 / +7.80 |
| `partial` × `large` / `medium` / `small` | 104 / 698 / 6,297 | 85.58% / 64.18% / 12.07% | **94.23% / 77.08% / 17.18%** | **+8.65 / +12.90 / +5.11** |
| `heavy` × `large` / `medium` / `small` | 114 / 998 / 7,478 | 59.65% / 39.08% / 5.96% | **70.18% / 53.91% / 9.01%** | **+10.53 / +14.83 / +3.05** |

#### 2. Real Occlusions — COFW Test (`507` color images, 29-landmark occlusion fraction, `640×384 @ 0.45`)

| Detector | Overall Recall @ IoU 0.50 | `>40–50%` Recall (`n=31`) | `>50%` Recall (`n=49`) | Mean 5-KPS NME (Overall / `>40–50%` / `>50%`) | Infer Med (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SCRFD 500M** | 99.41% (`504/507`) | 100.00% (`31/31`) | 97.96% (`48/49`) | `0.0752` / `0.0842` / `0.0841` | 19.30 |
| **SCRFD 2.5G** | **99.61%** (`505/507`) | **100.00%** (`31/31`) | **100.00%** (`49/49`) | **`0.0686` / `0.0802` / `0.0717`** | 51.32 |

#### 3. Controlled Box-Area Occlusion Holdout (`8` disjoint unseen people: `3` enrolled + `5` unenrolled; `5` source clips → `133` generated clips, `13,600` frames)

*Coverage is measured as **box-area coverage** (`overlap(occluder, ref_face_box) / area(ref_face_box)`) across `lower_face`, `eye_region`, `one_sided`, and `moving` placements in both `start_occluded` and `become_occluded` modes.*

| Holdout Evaluation Mode & Candidate | Throughput | `>40–50%` Det Recall | `>40–50%` Enrolled ID (`start` / `become`) | Unenrolled False ID | False Boxes | Swaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Offline** — Baseline (`origin/main` Standard) | 25.76 est FPS | 95.5% | 40.2% (`39.2%` / `41.4%`) | **0.00%** | 0 | 0 |
| **Offline** — Candidate Standard (`500M` + track-aware retry + track memory) | **24.72 est FPS** | **99.6%** (`+4.1`) | **71.8%** (`+31.6`; `62.6%` / `83.9%`) | **0.00%** | 0 | 0 |
| **Offline** — Quality Mode (`2.5G` + `w600k_mbf` + padded crop + track memory) | 13.82 est FPS | **100.0%** | **78.1%** (`+37.9`; `69.1%` / `89.8%`) | **0.00%** | 0 | 0 |
| **Offline** — Quality Mode + `w600k_r50` (`2.5G` + rebuilt R50 gallery) | 5.76 est FPS | **100.0%** | **85.4%** (`+45.2`; `82.0%` / `90.0%`) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces, `97` clips, `10,635` f)** — Baseline (`A0`) | 17.30 disp FPS (`13.5%` drop, `85.5 ms` p95) | 88.3% / 98.6% | 31.2% / 34.5% (`eye` 2.6% / `lower` 26.4%) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces)** — `A3` (track memory only) | 17.01 disp FPS (`14.9%` drop, `83.8 ms` p95) | 87.5% / 98.7% | **62.2% / 69.2%** (`eye` 37.5% / `lower` 51.0%) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces)** — `A5` (prior PR #8: `A3` + track-aware `2.5G` retry) | 16.76 disp FPS (`16.2%` drop, `90.7 ms` p95) | 85.7% / 99.9% | 55.0% / 62.5% (`eye` 35.6% / `lower` 38.6%) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces)** — `15d8875` (`A3` + per-frame `b=1`) | 17.30 disp FPS (`13.5%` drop, `66.6 ms` p95) | 88.3% / 98.6% | 59.9% / 66.4% (`eye` 35.6% / `lower` 50.3%; `become` 82.3%) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces)** — **Standard (`8/s` fair, mobile-only default)** | **17.72 disp FPS** (`11.4%` drop, `67.3 ms` p95, `6.5` ArcFace/s) | **90.7%** / 98.7% (`92.0%` all-bands) | 61.4% (`start_occ <=2s`: `7/12` `40–50%`, `41/48` all-occ) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Doorway (1–2 faces)** — Opt-in FG-First `R50` (`12` sub, `9` app, `0` disc) | 17.58 disp FPS (`12.1%` drop, **`65.7 ms` p95**, `6.5` ArcFace/s) | **90.9%** (`92.1%` all-bands) | **77.0%** (`+15.6 pp`; `start_occ <=2s`: **`10/12` = 83.3%** `40–50%`, **`46/48` = 95.8%** all-occ) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Classroom (4 faces, `33` clips, `2,970` f)** — Baseline (`A0`) | 10.98 disp FPS (`45.1%` drop, `144.5 ms` p95, `15.4` ArcFace/s) | 51.4% / 93.4% (`58.4%` all-bands) | — *(4 unenrolled)* | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Classroom (4 faces)** — `15d8875` (`A3` + per-frame `b=1`) | 13.12 disp FPS (`34.4%` drop, `75.8 ms` p95, `13.1` ArcFace/s) | 60.8% / 93.8% (`68.3%` all-bands) | — *(4 unenrolled)* | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Classroom (4 faces)** — **Standard (`8/s` fair, mobile-only default)** | 15.89 disp FPS (`20.5%` drop, `73.7 ms` p95, `7.0` ArcFace/s) | **79.1%** / 93.7% (`84.3%` all-bands) | — *(4 unenrolled)* | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Classroom (4 faces)** — Opt-in FG-First `R50` (`0` R50 calls) | **16.27 disp FPS** (`18.7%` drop, **`71.9 ms` p95**, `7.0` ArcFace/s) | **86.6%** all-bands | — *(4 unenrolled)* | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Extra Holdout (`driver-action-recognition`, 4 unseen people, `99` clips)** — **Standard (`8/s` fair)** | **17.30 disp FPS** (`13.5%` drop, `75.3 ms` p95, `6.5` ArcFace/s) | **84.4%** (`87.8%` all-bands) | 29.2% (`start_occ <=2s`: `3/8` `40–50%`, `23/32` all-occ) | **0.00%** | — | 0 |
| **Live 20 FPS HTTPS — Extra Holdout (4 unseen people)** — Opt-in FG-First `R50` (`11` sub, `4` app, `0` disc) | 17.09 disp FPS (`14.5%` drop, **`73.1 ms` p95**, `6.4` ArcFace/s) | 83.2% (`87.6%` all-bands) | **33.7%** (`+4.5 pp`; `start_occ <=2s`: **`4/8` = 50.0%** `40–50%`, `eye 1/2`) | **0.00%** | — | 0 |
| **Live 20 FPS HTTPS — Fresh Unseen Derf (`vidyo1,3,4`, 4 brand-new people: 3 en / 1 un, `99` clips)** — **Standard (`8/s` fair)** | 16.30 disp FPS (`18.5%` drop, `80.9 ms` p95, `6.0` ArcFace/s) | 83.6% (`84.2%` all-bands) | 50.1% (`start_occ <=2s`: **`13/16` = 81.2%** `40–50%`, `58/64` all-occ) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Fresh Unseen Derf (4 brand-new people)** — Opt-in FG-First `R50` (`5` sub, `1` app, `2` disc) | **16.77 disp FPS** (`16.2%` drop, **`78.7 ms` p95**, `6.1` ArcFace/s) | **86.5%** all-bands | **62.1%** (`+12.0 pp`; `start_occ <=2s`: **`13/16` = 81.2%** `40–50%`, `58/64` all-occ) | **0.00%** | 0 | 0 |
| **Live 20 FPS HTTPS — Fresh Unseen Derf 2 (`KristenAndSara` + `FourPeople`, 6 brand-new people: 4 en / 2 un, `66` clips)** — **Standard (`8/s` fair)** | **16.32 disp FPS** (`18.4%` drop, `78.2 ms` p95, `7.3` ArcFace/s) | 86.1% (`85.9%` all-bands) | **67.6%** (`start_occ <=2s`: **`11/16` = 68.8%** `40–50%`, **`57/64` = 89.1%** all-occ; `lower 4/4`, `eye 0/4 [1 ever]`) | **0.00%** | — | 0 |
| **Live 20 FPS HTTPS — Fresh Unseen Derf 2 (6 brand-new people)** — Opt-in FG-First `R50` (`1` sub, `0` app, `1` disc) | 16.31 disp FPS (`18.4%` drop, **`77.5 ms` p95**, `7.2` ArcFace/s) | **86.6%** (`85.6%` all-bands) | 66.0% (`start_occ <=2s`: `10/16` = 62.5% `40–50%`, `55/64` = 85.9% all-occ; `lower 4/4`, `eye 0/4 [1 ever]`) | **0.00%** | — | 0 |

*Note: Foreground-first R50 eliminates fractional-token debt (`0` discards on Doorway & Driver) and yields large gains on 1–2 face doorway scenes (`7/12 → 10/12 = 83.3%` `<=2s` in `>40–50%`, `61.4% → 77.0%` frame ID, `0` wrong IDs), while in crowded 2–4 face fresh scenes (`fresh_derf` + `fresh_derf2`: `10` unseen people, `165` clips) foreground MBF consumes most of the `8/s` budget so R50 only applies `1` recovery (`113/128` vs `115/128` `<=2s` all-occ; `23/32` vs `24/32` `<=2s` in `>40–50%`). Accordingly, the frozen `8/s` mobile-only path is retained as the `Standard` default (`19.85 FPS` continuous doorway soak, `0` wrong IDs across `42,661` live frames), with foreground-first async `R50` kept cleanly available as an opt-in setting and in `Quality Mode`.*

#### Reproducible Benchmark Commands

```bash
# 1. WIDER FACE validation with occlusion x size breakdown
.venv-app/bin/python scripts/benchmark_widerface.py \
  --wider-dir /path/to/widerface --model models/scrfd_500m_bnkps_640x384.onnx \
  --input-size 640x384 --out-json outputs/wider_500m_occ.json

# 2. COFW real-occlusion test (507 images; extract COFW_test_color.mat once via --mat-path)
.venv-app/bin/python scripts/benchmark_cofw.py \
  --cache-dir /path/to/cofw/cache --model models/scrfd_500m_bnkps_640x384.onnx \
  --input-size 640x384 --conf-thresh 0.45 --out-json outputs/cofw_500m.json

# 3. Controlled box-area occlusion replay (offline or actual live 720p 20 FPS HTTPS app)
.venv-app/bin/python scripts/benchmark_occlusion.py \
  --videos-dir /path/to/intel_sample_videos --models-dir models \
  --split holdout --mode live_https --profile standard --fps 20.0 \
  --out-json outputs/live_https_holdout_standard.json
```

### Setup & Launch (Fresh Checkout, CPU-Only — No NPU Required)

```bash
# 1. Create isolated Python 3.12 virtualenv and install webapp + ONNX CPU + FAISS
python3.12 -m venv .venv-app
.venv-app/bin/pip install -e ".[webapp,onnx]"

# 2. Place local models under ./models/ (gitignored; see docs/MODEL_PROVENANCE.md):
#    - scrfd_500m_bnkps_640x384.onnx (required for default 640x384 Standard preset)
#    - scrfd_500m_bnkps_640x640.onnx (fallback / square reference)
#    - scrfd_2.5g_bnkps_640x384.onnx (optional; enables bounded 2nd-pass retry & Quality Mode)
#    - w600k_mbf.onnx (ArcFace MobileFaceNet CPU embedder)
#    - w600k_r50.onnx (optional; enables bounded 1-thread async R50 second opinion with separate FAISS index)

# 3. Bootstrap the first local admin account (local shell only)
.venv-app/bin/python scripts/run_webapp.py bootstrap-admin --username admin

# 4. Generate a self-signed LAN HTTPS certificate (auto-generated on serve if omitted)
.venv-app/bin/python scripts/run_webapp.py generate-cert

# 5. Start the HTTPS server on the LAN (default port 8443)
.venv-app/bin/python scripts/run_webapp.py serve --host 0.0.0.0 --port 8443
```

Connect a LAN camera or Android *DroidCam* / *IP Webcam* feed (`http://<phone-lan-ip>:4747/video` or `/shot.jpg`, or LAN RTSP) from **Cameras & Settings → LAN Camera Sources** as an `admin`.

### Pending RK3588 NPU Adaptive-Retry Experiment

The Phase 4 RK3588 NPU INT8→FP16 adaptive-retry experiment (`scripts/run_adaptive_benchmark.py`, `src/scrfd_edge/adaptive.py`) and its hardware validation gate remain isolated in **PR #4** (`feat/phase4-faiss-adaptive-retry`).

See [AGENTS.md](AGENTS.md) for the required PR, CI, and Orange Pi hardware verification workflow.
