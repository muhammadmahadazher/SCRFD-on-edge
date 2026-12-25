# SCRFD-on-Edge — Local Multi-Face Recognition Console for Orange Pi 5 Pro

[![CI (CPU Unit Tests)](https://github.com/muhammadmahadazher/SCRFD-on-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammadmahadazher/SCRFD-on-edge/actions/workflows/ci.yml)
![Target](https://img.shields.io/badge/Hardware-Orange%20Pi%205%20Pro%20(RK3588S)-orange)
![Demo Path](https://img.shields.io/badge/Supported%20Demo-CPU%20ONNX%20FP32%20(6T%20Det%20%2F%204T%20Emb)-5AA7FF)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![License](https://img.shields.io/badge/License-Apache%202.0-22C55E)

An offline, local-first **real-time face detection, tracking, and multi-person recognition console** running on the **Orange Pi 5 Pro (RK3588S, CPU-only supported demo path)**. Everything—video ingest, **SCRFD-500M** detection, 5-point similarity alignment, **ArcFace MobileFaceNet** embeddings, **FAISS** 1:N search, SQLite registry, and the dark HTTPS operator web console—runs locally on the board with zero cloud dependencies.

![SCRFD-on-Edge Operator Console running on 720p public test footage with two matched identities and one Unknown track](docs/assets/operator-console-preview.png)
*Sanitized preview captured in Chromium (`1440×900`) on public native-720p conference footage: two enrolled identities matched live in green, one unenrolled person clearly held as `Unknown` in amber.*

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Phone / LAN Camera<br/>(DroidCam HTTP MJPEG / RTSP)"] --> B["Bounded Latest-Frame<br/>Capture Queue"]
    B --> C["SCRFD-500M CPU ONNX<br/>640×384 · 6 Threads"]
    C --> D["IoU Tracker &<br/>Crossing-Safe Cache"]
    D --> E["5-Point Similarity<br/>Align (112×112)"]
    E --> F["ArcFace MobileFaceNet<br/>w600k_mbf · 4 Threads"]
    F --> G["Local FAISS IndexFlatIP<br/>+ SQLite Registry"]
    G --> H["HTTPS Live Monitor<br/>& Operator Console"]
```

- **Supported Demo Path (CPU-Only, Ready Today):** ONNX Runtime FP32 with spinning disabled (`allow_spinning=0`), **6 threads** for `SCRFD-500M` (`640×384`) and **4 threads** for `w600k_mbf`, live per-track refresh cadence `3`, crossing/reacquisition cache invalidation, gated low-light CLAHE, and optional rate-capped `SCRFD-2.5G` retry. No RKNN NPU driver or kernel patch is required.

---

## One-Time Setup & Double-Click Desktop Launcher (`"Start SCRFD"`)

### 1. Install Dependencies & Local Models

```bash
git clone https://github.com/muhammadmahadazher/SCRFD-on-edge.git
cd SCRFD-on-edge

# Create Python 3.12 virtualenv with FastAPI, ONNX Runtime CPU, OpenCV, and FAISS
python3.12 -m venv .venv-app
.venv-app/bin/pip install -e ".[webapp,onnx]"
```

Place the permitted ONNX weights locally under `./models/` (gitignored; see [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md) for exact hashes and export steps):
- `models/scrfd_500m_bnkps_640x384.onnx` *(required for default Standard preset)*
- `models/w600k_mbf.onnx` *(required ArcFace MobileFaceNet embedder)*
- `models/scrfd_2.5g_bnkps_640x384.onnx` *(optional: enables bounded 2nd-pass retry & Quality Mode)*

### 2. Create the Local Admin Account & Install `"Start SCRFD"`

```bash
# Bootstrap the first local admin account (stored in ~/.local/share/scrfd-on-edge by default)
PYTHONPATH=src .venv-app/bin/python scripts/run_webapp.py bootstrap-admin \
  --data-dir "$HOME/.local/share/scrfd-on-edge" \
  --username admin

# Install the double-click "Start SCRFD" desktop shortcut & applications menu entry
bash scripts/install_desktop_launcher.sh
```

> **One-time GNOME desktop note:** `install_desktop_launcher.sh` automatically enables GNOME's **Desktop Icons NG (`ding@rastersoft.com`)** extension (when installed) and marks `Start SCRFD.desktop` as trusted so the icon appears directly on your desktop wallpaper and in the Applications menu. Launch by **double-clicking the `Start SCRFD` icon on the desktop wallpaper** (or searching **Start SCRFD** in GNOME Activities)—do not double-click `.desktop` files inside the GNOME Files (Nautilus) folder window, as modern Nautilus blocks executing `.desktop` files from folder views. If GNOME still asks once, right-click **Start SCRFD** on the desktop and choose **Allow Launching**.

### What Double-Clicking **Start SCRFD** Does
1. Checks if the local HTTPS server (`https://127.0.0.1:8443`) is already running — **a second double-click reuses the running server** without restarting or losing active streams.
2. Verifies required local ONNX models and pops up an actionable desktop error dialog if any model is missing.
3. Starts the server in the background while **preserving your existing SQLite database, FAISS gallery, and saved DroidCam sources**, waits until the HTTPS endpoint is ready, and opens the operator console in Chromium (`--allow-insecure-localhost`).

*(You can also launch directly from a terminal with `bash scripts/start_scrfd.sh`.)*

---

## Live Demo Walkthrough (DroidCam + Multi-Person Enrollment)

1. **Connect a Phone Camera (DroidCam / IP Webcam):**
   - Start **DroidCam** on your phone on the same Wi-Fi LAN and note its stream URL (typically `http://<phone-ip>:4747/video`, 720p).
   - In **Live Monitor**, click **Connect Camera**, give it a name, paste the LAN URL, and save.
   - Click **Test Connection** (shows detected resolution and latency, or actionable troubleshooting tips if DroidCam/port is unreachable), then click **Start Feed**.
2. **Register Multiple People While the Feed Stays Live:**
   - Unenrolled faces appear with a track ID and amber **`Unknown`** badge (or **`Checking`** while collecting initial evidence).
   - Click **`+ Register Person`** right on the Live Monitor toolbar (no need to stop the feed).
   - Enter the person's name and click **Capture from Live Stream** (or upload photos / use browser webcam).
   - **Multi-Face Picker:** If multiple people are visible in the live frame, the console automatically displays a numbered preview (`Face #1`, `Face #2`, …) with aligned face crops so you can click the exact face belonging to that person—or dismiss and capture a single-face frame.
   - Click **Save & Activate**. The live FAISS gallery hot-reloads immediately without restarting the stream, and the person's green label follows their track right away.
3. **Add More Samples Later & Verify Offline:**
   - Open **People** to search registered people, inspect saved aligned crops, or click **`+ Samples`** to add extra angles while streaming.
   - Open **Photos & Clips** for camera-free photo/MP4 testing, and **Event History** to search and review confirmed or unknown detections.

---

## Verified On-Board Results (Orange Pi 5 Pro, CPU `6T Det / 4T Emb`)

One-person, multi-person, and physical phone tests are reported separately. All runs used the live HTTPS operator console open in Chromium with the default `SCRFD-500M (640×384)` + `w600k_mbf` CPU FP32 configuration (`allow_spinning=0`).

### 1. Repeatable 720p @ 20 FPS Replay (Chromium Open, Full HTTPS Pipeline)

| Scenario (1280×720 @ ~20 FPS, `6T det / 4T emb`) | Duration | Displayed FPS (Worker / Effective) | Dropped Frames | Latency (Med / p95) | Time to First Correct Label | Wrong Names / Unenrolled False IDs | Track Swaps |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **One-Person Doorway** *(3 enrolled walkers + 1 unenrolled)* | `60.1 s` | **`19.87`** / `19.14` | `69 / 1,220` (`5.66%`) | `31.6 / 86.6 ms` | `0.212 s` – `0.586 s` | **`0`** / **`0`** | **`0`** |
| **Multi-Person (3 Simultaneous Faces)** *(2 enrolled together + crossing + exit/re-entry + 1 unenrolled)* | `29.9 s` | **`15.60`** / `15.56` | `155 / 623` (`24.88%`) | `37.6 / 120.7 ms` | Initial: **`0.548 s`** (both)<br/>Re-entry: **`0.161 s`** (both) | **`0`** / **`0`** | `1` IoU ID swap during full 2D overlap (**`0`** identity swaps)* |

*\*When the two enrolled people passed directly through each other (`100%` 2D box overlap), the pure-IoU tracker swapped their numeric track ID once; the crossing-invalidation guard immediately cleared cached labels and re-embedded both faces on separation, resulting in **`0` wrong names** and **`0` identity swaps**.*

### 2. Workflow, UI, Reconnect & Launcher Verification (Pi + Real Chromium)

| Check | Result | Details |
| --- | --- | --- |
| **Desktop (`1440×900`) & Phone (`390×844`) UI** | **PASS** | `#0B1220` / `#152238` / `#E6EDF7` / `#5AA7FF` dark console, fullscreen video toggle, left-accented track cards with confidence bars, `390/390 px` mobile zero horizontal overflow, **`0`** console errors, **`0`** HTTP `>=400` responses |
| **Live Multi-Face Enrollment & `+ Samples`** | **PASS** | Enrolled 2 people via Live Multi-Face Picker + added extra sample while stream stayed active (0 restarts; instant FAISS hot-reload); one-click `Register` on Unknown tracks auto-captures live frame |
| **Automatic Reconnect & Inline `Edit Camera URL`** | **PASS** | Stream drop triggered amber `Reconnecting` overlay with friendly DroidCam hints + inline `Edit Camera URL` / `Stop Feed` buttons; `Save & Reconnect` recovered automatically to `Connected` |
| **Physical Desktop Double-Click `"Start SCRFD"`** | **PASS** | Verified on Orange Pi GNOME desktop (`ding@rastersoft.com`): 1st double-click started HTTPS server (`pid=17726`, ~1s) & opened Chromium; 2nd double-click reused exact running server; all people, samples, FAISS embeddings, and saved DroidCam persisted across restart |

### 3. Physical Honor X9D DroidCam Live Acceptance

| Physical Phone Run (`1280×720` DroidCam → Pi HTTPS Console) | Duration / Frames | Displayed FPS (Worker / Effective) | Dropped Frames | Latency (Med / p95) | Time to First Correct Label | Wrong Names / Notes |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **PR #9 Sequential Volunteers Baseline (`f094a9a`, merged at `766f91f`)** | `60.0 s` (`1,206` f) | **`19.40`** / `19.25` | `50 / 1,206` (`4.15%`) | `32.4 / 69.1 ms` | **`0.149 s`** clean re-entry overlay (`0.934 s` DOM) | **`0`** wrong names, **`0`** preview errors |
| **Release Live Acceptance (`Start SCRFD` + Honor X9D 720p, `6T det / 4T emb`)** | `4,854` cap / `3,911` disp | **`19.60`** *(steady 1-person)*<br/>**`17.21`** *(mixed 24.2 FPS session)* | `28 / 676` *(steady)*<br/>`943 / 4,854` *(full session)* | `29.2 / 89.5 ms` *(steady)*<br/>`40.5 / 118.9 ms` *(mixed)* | **`0.076 s` – `0.204 s`** (`Volunteer_1`)<br/>**`0.093 s`** live-enrolled (`Maya`) | **`0`** wrong names; unenrolled held `Unknown`; live enrollment + `5` reconnects + restart persistence verified |

---

## Original Contributions & Attribution

To keep scientific attribution clear for academic review:

- **Pretrained Backbone & Official Models (External Prior Work):** Face detection uses pretrained **SCRFD-500M / SCRFD-2.5G** models from Guo et al. (*"Sample and Computation Redistribution for Efficient Face Detection"*, ICLR 2022; [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)), paired with pretrained MobileFaceNet ArcFace (`w600k_mbf.onnx`) embeddings and CPU FAISS `IndexFlatIP` nearest-neighbor search.
- **Our Implemented Edge Engineering Contributions:** End-to-end local Orange Pi 5 Pro CPU deployment (`6T` detector / `4T` embedder FP32 with spinning disabled), bounded latest-frame capture & async JPEG preview streaming, causal IoU tracking with crossing/reacquisition cache invalidation, live hot-reloading SQLite + FAISS registry, double-click `"Start SCRFD"` desktop launcher, and responsive HTTPS operator console with Multi-Face Picker and inline camera URL recovery.
- **Our Proposed Adaptive Model Selection & Quality-Aware Enrollment Contributions:**
  1. **Landmark-Aware Adaptive Model Selection (`SCRFD-500M` → `SCRFD-2.5G`, CPU FP32):** Causal read-only provisional track matching (`peek_landmark_instability`) using exact 2D similarity-Procrustes 5-landmark temporal instability $I_t$ inside `BoundedRetryController`. On our 1,250-frame offline evaluation against `SCRFD-10G`/ArcFace model-generated reference pseudo-labels, tuning-calibrated **D (`conf<0.75, I≥0.03`, `147` retries)** recovered `+2` additional reference detections over **C (`conf<0.85`, `167` retries)** (`2,659` vs `2,657` / `2,813`, `0` enrolled ID change). Matched-threshold isolation at identical `conf<0.75` (`C_matched`: `2,658` TPs in `130` retries vs `D`: `2,659` TPs in `147` retries) shows landmark instability alone adds only `+1` detection—so published **Standard (E)** is retained as the default ~20 FPS preset while `D` remains an opt-in research capability.
  2. **Quality- & Diversity-Aware Multi-Sample Enrollment & Optional Smart Enrollment GUI (`src/scrfd_edge/enrollment_quality.py`, `POST /api/enroll/select-best`):** Six non-neural CV checks (face size, detection confidence, Laplacian sharpness, brightness/contrast, 5-landmark pose, and cosine redundancy `>= 0.90`) adding **`0.40 ms`** median overhead per sample. Across `7` visually verified distinct enrolled + `3` unenrolled identities (`445 + 152` queries, `K = 3`, fixed cosine `>= 0.45`, `0` wrong IDs and `100%` unenrolled rejection across all modes), quality + diversity selection reached **`84.94%` micro / `85.12%` macro** on both mixed-quality and unmodified pools—beating unguided first-3 bursts (`72.13%–72.36%`), 100-trial random sampling (`83.24%–83.44%`, 95% `[76.96%, 85.96%]`), evenly spaced (`84.27%–84.49%`), and macro quality-only (`84.64%`). Integrated into the Register Person modal as optional **Smart Enrollment (`Select Best 3`)** with visual explanations and operator overrides while preserving Manual Enrollment and the Multi-Face Picker.
- **Remaining Limitations:** On-board RK3588 NPU adaptive INT8/FP16 evaluation remains blocked by a board voltage-regulator probe error (PR #4); Phase 1 video evaluation uses `SCRFD-10G`/ArcFace model-generated reference pseudo-labels (distinct from human-annotated WIDER FACE below).

Full mathematical formulation, ablation tables, budget sweeps, and light-themed publication charts are documented in **[docs/ADAPTIVE_DETECTION_RESULTS.md](docs/ADAPTIVE_DETECTION_RESULTS.md)**.

---

## Research Benchmarks & Experimental Branches

### Official WIDER FACE Validation Benchmark (3,226 Images, Orange Pi 5 Pro CPU FP32)

Evaluated via `scripts/benchmark_widerface.py` using official `eval_tools/evaluation.m` ignore rules (`4T` CPU, spinning disabled):

| Detector & Input Shape | Infer Med / p95 (ms) | Easy AP | Medium AP | Hard AP | Medium Recall @ 0.25 FPPI (`conf`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SCRFD-500M `640×384`** *(Standard default)* | **32.0 / 43.4** | `0.8932` | `0.8601` | `0.6172` | `0.7808` (`0.456`) |
| **SCRFD-500M `640×640`** *(reference)* | `31.6 / 57.2` | `0.9080` | `0.8829` | `0.6914` | `0.8119` (`0.455`) |
| **SCRFD-2.5G `640×384`** *(Quality Mode / retry)* | **50.5 / 55.8** | `0.9301` | `0.9023` | `0.6993` | `0.8415` (`0.450`) |
| **SCRFD-10G `640×384`** *(reference)* | `164.6 / 170.6` | `0.9487` | `0.9273` | `0.7676` | `0.8832` (`0.459`) |

*Earlier Phase 1–3 RK3588 single-core (`NPU_CORE_0`) bring-up benchmarks measured `SCRFD-500M 640×640` at `42.3 ms` (INT8) / `58.0 ms` (FP16) with `0.9951–0.9984` paired INT8-vs-FP16 ArcFace cosine consistency.*

### RK3588 NPU Adaptive Retry Experiment (PR #4 — Draft / Blocked on Hardware)

- **Current Status:** **Draft (`feat/phase4-faiss-adaptive-retry`, PR #4)** — kept **out of the supported CPU demo setup**.
- **Verified:** All CPU unit tests (`30 passed`) and hosted GitHub Actions CI pass.
- **Hardware Blocker:** On-board 4-mode RKNN validation (`INT8`, `FP16`, `Adaptive`, `CPU`) is currently blocked on the board's NPU voltage regulator: the RK3588 kernel logs `rk860-regulator 2-0042: Failed to get chip ID!` leaving `platform fdab0000.npu: deferred probe pending` (sysfs rebind returns `-EIO` / `-ENXIO`, so `/dev/dri/renderD*` RKNPU does not enumerate). PR #4 remains open in draft until hardware NPU access is restored.

### Occlusion Robustness Research Track (PR #8 — Separate Draft)

- **PR #8 (`feat/occlusion-robustness-50pct`)** explores 0–50% controlled-occlusion benchmarks, token-bucket recognition scheduling, landmark alignment diagnostics, and optional R50/FROM second-opinion studies. It remains intentionally separate from this demo release.

---

## Development & CPU Unit Tests

Run the entire CPU-only test suite on any Linux/macOS/Windows machine (no hardware or model weights needed):

```bash
python3 -m venv .venv-test && source .venv-test/bin/activate
pip install -e ".[dev,webapp]"
pytest -v
```

### Repository Layout

```text
├── .github/workflows/ci.yml           # Pull-request CPU-only pytest CI
├── docs/
│   ├── ADAPTIVE_DETECTION_RESULTS.md  # Phase 1 adaptive model selection & Phase 2 enrollment study
│   ├── MODEL_PROVENANCE.md            # Model SHA-256 hashes, licenses, and export steps
│   └── assets/                        # Sanitized console preview & publication charts
├── scripts/
│   ├── start_scrfd.sh                 # Double-click launcher (server health, reuse, Chromium)
│   ├── install_desktop_launcher.sh    # Installs "Start SCRFD" desktop & menu entries
│   ├── run_webapp.py                  # Webapp CLI (bootstrap-admin, create-user, serve)
│   ├── benchmark_adaptive_selection.py # Phase 1 five-mode adaptive model-selection benchmark
│   ├── benchmark_enrollment_quality.py # Phase 2 5-baseline enrollment quality & diversity benchmark
│   ├── plot_research_charts.py        # Reproducible light-themed publication chart generator
│   ├── benchmark_widerface.py         # Reproducible WIDER FACE validation benchmark
│   └── run_scrfd.py                   # Standalone image & MP4 CLI
├── src/scrfd_edge/
│   ├── webapp/                        # FastAPI backend, SQLite DB, FAISS gallery, live worker & dark UI
│   ├── enrollment_quality.py          # Lightweight CV enrollment quality & cosine-diversity module
│   ├── align.py, decoder.py, embedder.py, gallery.py, tracking.py, preprocess.py, backends.py
└── tests/                             # 51 synthetic CPU unit & regression tests
```

## References

- **SCRFD:** J. Guo, J. Deng, A. Lattas, and S. Zafeiriou, *"Sample and Computation Redistribution for Efficient Face Detection,"* ICLR 2022 ([arXiv:2105.04714](https://arxiv.org/abs/2105.04714), [InsightFace Official Implementation](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)).
- **ArcFace:** J. Deng, J. Guo, N. Xue, and S. Zafeiriou, *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition,"* CVPR 2019.

## Security & Local Privacy

- All data (`data/`, `models/`, `certs/`, `*.db`, `*.faiss`, recordings) stays strictly local and is excluded from Git.
- Operator accounts use Argon2id password hashing, expiring server-side sessions, CSRF protection, `admin` vs `operator` RBAC, LAN-only camera URL validation, and self-signed HTTPS (`openssl`). Events default to metadata-only (snapshots are opt-in with retention limits).
