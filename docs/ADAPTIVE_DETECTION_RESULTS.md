# Adaptive Model Selection & Quality-Aware Enrollment on Orange Pi 5 Pro (CPU FP32)

> **Scope & Terminology Note:** All experiments in this report evaluate **CPU FP32 adaptive model selection** between **SCRFD-500M** (`640×384`, primary detector) and **SCRFD-2.5G** (`640×384`, higher-capacity secondary detector) on the **Orange Pi 5 Pro (RK3588S, 16 GB RAM, ONNX Runtime CPU `6T` detector / `4T` ArcFace embedder, spinning disabled)**. This is **adaptive model selection** on CPU FP32—not RKNN INT8/FP16 adaptive precision (on-board NPU evaluation remains blocked in draft PR #4 by `rk860-regulator 2-0042` / `fdab0000.npu` deferred probe).

---

## 1. Research Questions

1. **Landmark-Aware Adaptive Detector Selection (Phase 1):** *Can temporal facial landmark instability—computed strictly causally across consecutive tracked frames after compensating for translation, rotation, and scale—improve the selection of difficult frames for higher-capacity face detection (`SCRFD-2.5G`) under a constrained 15% computational retry budget?*
2. **Quality- and Diversity-Aware Multi-Sample Enrollment (Phase 2):** *Can lightweight, non-neural computer vision quality signals combined with cosine embedding diversity improve held-out identification accuracy and reduce false identifications at equal gallery size (`K = 3` samples per person)?*

---

## 2. Mathematical Definition of Temporal Landmark Instability

Let $P_{t-1} = \{p_{t-1,k}\}_{k=1}^{5} \subset \mathbb{R}^2$ and $P_t = \{p_{t,k}\}_{k=1}^{5} \subset \mathbb{R}^2$ denote the five SCRFD facial landmarks (left eye, right eye, nose tip, left mouth corner, right mouth corner) for a reliably associated face track at strictly consecutive frames $t-1$ and $t$.

Because rigid head translation, in-plane head roll, and approaching/receding scale changes are natural motion rather than localization error, we remove global 2D similarity motion via exact closed-form Procrustes alignment (no reflection, no shear) on centered coordinates $\tilde{P}_{t-1} = P_{t-1} - \bar{p}_{t-1}$ and $\tilde{P}_t = P_t - \bar{p}_t$:

$$
a = \frac{\sum_{k=1}^{5} \left(\tilde{p}_{t-1,k}^{(x)} \tilde{p}_{t,k}^{(x)} + \tilde{p}_{t-1,k}^{(y)} \tilde{p}_{t,k}^{(y)}\right)}{\sum_{k=1}^{5} \|\tilde{p}_{t-1,k}\|_2^2}, \qquad
b = \frac{\sum_{k=1}^{5} \left(\tilde{p}_{t-1,k}^{(x)} \tilde{p}_{t,k}^{(y)} - \tilde{p}_{t-1,k}^{(y)} \tilde{p}_{t,k}^{(x)}\right)}{\sum_{k=1}^{5} \|\tilde{p}_{t-1,k}\|_2^2}
$$

The aligned previous landmarks are $\hat{p}_{t-1,k} = \begin{bmatrix} a & -b \\ b & a \end{bmatrix} \tilde{p}_{t-1,k} + \bar{p}_t$. We define the **dimensionless normalized temporal landmark instability** as the RMS residual divided by the current inter-ocular distance:

$$
I_t = \frac{\sqrt{\frac{1}{5}\sum_{k=1}^{5} \left\| \hat{p}_{t-1,k} - p_{t,k} \right\|_2^2}}{\max\!\left(\left\| p_{t,\text{right\_eye}} - p_{t,\text{left\_eye}} \right\|_2,\; \epsilon\right)}
$$

By construction, pure 2D translation, rotation, and isotropic scale yield $I_t = 0$, whereas non-rigid landmark localization jitter (e.g., under dim light, partial occlusion, motion blur, or multi-face interference) produces $I_t > 0$.

---

## 3. Adaptive Decision Workflow & Causal Safety

```mermaid
flowchart LR
    F["Incoming Frame t"] --> P["Primary Detector<br/>SCRFD-500M (640×384)"]
    P --> R["Read-Only Provisional Match<br/>peek_landmark_instability()<br/>(zero tracker mutation)"]
    R --> G{"BoundedRetryController<br/>Budget ≤ 15% (3/20 frames)<br/>min_gap ≥ 2"}
    G -- "No trigger or budget full" --> U["Advance Causal Tracker ONCE<br/>step(final_dets)"]
    G -- "Missing-face rule OR<br/>min_conf < τ_c OR<br/>I_t ≥ τ_I" --> S["Secondary Detector<br/>SCRFD-2.5G (640×384)"]
    S --> SEL["Symmetric Candidate Selection<br/>(more faces or mean_score ≥ prev - 0.02)"]
    SEL --> U
    U --> REC["5-Point Align (112×112) →<br/>ArcFace w600k_mbf → FAISS (cos ≥ 0.45)"]
```

**Causal & edge-case guarantees** (verified in `tests/test_adaptive_and_enrollment.py`):
- **Read-only provisional lookup:** `PerTrackTemporalMemory.peek_landmark_instability()` inspects only tracks with `last_frame_idx < fidx` and never mutates `frame_idx`, track history, or identity caches.
- **Single tracker advancement:** `tracker.step(final_dets)` executes **exactly once per frame** after final detections are chosen.
- **Safe exclusions:** New tracks, lost/expired tracks, reacquired tracks (`frame_gap > 1`), ambiguous crossings/overlapping boxes, and non-finite/degenerate landmarks safely return `instability = None` so they never trigger spurious landmark retries.

---

## 4. Phase 1 Experimental Methodology & Dataset Splits

- **Strict Identity-Disjoint Split (Zero Leakage):**
  - **Tuning Split (calibration ONLY):** `500` frames across `6` clips (`3` distinct identities: `T_Female`, `T_Male`, unenrolled `Johnny` + dimmed empty scenes) covering head rotation, `0.25×` dim lighting, `38%` box-area occlusion, 2-face dim+blur, unenrolled normal, and empty dark scenes.
  - **Held-Out Evaluation Split (frozen thresholds, zero retuning):** `1,250` frames across `9` clips (`2,813` GT faces; `7` enrolled + `25` unenrolled tracks; `33–35` causal tracks) from Intel sample videos and Derf 720p sequences (`face-demographics-walking-and-pause` normal/dim/occluded with separate enrollment from `face-demographics-walking`, `driver-action-recognition`, `vidyo1` enrolled from separate `vidyo4`, `KristenAndSara` dim+blur, `FourPeople` dim, `classroom` distant/small, and `90` verified empty frames).
- **Reference Ground Truth:** Derived from high-capacity `SCRFD-10G (640×640)` on **clean uncorrupted source frames** (and explicitly `0` GT boxes on empty control clips). GT is used strictly for offline scoring—never for runtime decisions.
- **Controlled C vs. D Comparison:** Strategies **C** and **D** share identical missing-face recovery rules (`track_lost`, `subthresh_candidate`, `dim_or_motion_probe`), preprocessing (gated CLAHE `luma < 65`), recognition settings (`w600k_mbf`, cosine `>= 0.45`, cadence `3`), symmetric candidate selection, and sliding-window budget (`3/20 = 15%`, `min_gap = 2`). The **only** algorithmic difference is enabling `landmark_instability` in **D**.
- **Frozen 15% Tuning Calibration:**
  - **C (Confidence-Only):** `uncertain_thresh = 0.85` (tuning retry rate `14.2%`).
  - **D (Confidence + Landmark Instability):** `uncertain_thresh = 0.75`, `instability_thresh = 0.03` (tuning retry rate `7.8%`, `8` landmark triggers).
- **Real On-Board Timing:** While cached causal detector outputs enable exact policy sweeps across budgets (`5%–30%`), **all latency, FPS, and SoC temperature numbers below are measured separately via uncached real ONNX CPU execution on the Orange Pi 5 Pro (`6T` det / `4T` emb, `200` evenly sampled held-out frames)**.

---

## 5. Phase 1 Results — Five-Mode Ablation Table (Held-Out Split)

*Test set size: `1,250` frames (`9` clips), `2,813` GT faces (`826` enrolled, `1,987` unenrolled), `7` enrolled identities + `25` unenrolled tracks. Reproducible command: `PYTHONPATH=src python scripts/benchmark_adaptive_selection.py`.*

| Mode | Det Recall (`IoU≥0.50`) | FPPI | Extra TPs / 100 Retries | Correct ID Rate (`n=826`) | Unenrolled Rejection (`n=1,987`) | False IDs (`n=2,813`) | Mean TTFC (f / s@20) | Executed Retries | Real Pi Latency (Med / p95) | Real Pi E2E FPS | Peak SoC Temp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A — Always SCRFD-500M** | `93.89%` (`2,641`) | `0.0152` | — | `95.28%` (`787`) | `99.85%` | `3 / 2,813` | `0.43 f` / `0.021 s` | `0` (`0.00%`) | `42.6 / 98.2 ms` | **`21.04`** | `65.6 °C` |
| **B — Always SCRFD-2.5G** | **`98.08%`** (`2,759`) | **`0.0056`** | `+9.44` | `94.79%` (`783`) | **`99.95%`** | **`1 / 2,813`** | `0.71 f` / `0.036 s` | `1,250` (`100.0%`) | `77.0 / 140.1 ms` | `12.17` | `72.1 °C` |
| **C — Conf-Only Retry (15% target)** | `94.45%` (`2,657`) | `0.0160` | `+9.58` | `95.28%` (`787`) | `99.85%` | `3 / 2,813` | `0.43 f` / `0.021 s` | `167` (`13.36%`) | `79.9 / 151.9 ms` | `13.04` | `71.2 °C` |
| **D — Conf + Landmark Retry (15% target)** | **`94.53%`** (`2,659`) | **`0.0152`** | **`+12.24`** | **`95.28%`** (`787`) | `99.85%` | `3 / 2,813` | `0.43 f` / `0.021 s` | **`147`** (`11.76%`) | **`61.8 / 125.6 ms`** | **`15.79`** | `72.1 °C` |
| **E — Published Standard (`main @ 50dac69`)** | `93.92%` (`2,642`) | `0.0152` | `+3.03` | `95.28%` (`787`) | `99.85%` | `3 / 2,813` | `0.43 f` / `0.021 s` | `33` (`2.64%`) | **`43.7 / 103.8 ms`** | **`19.20`** | `72.1 °C` |

> **Realized Retry Count Disclosure:** Under frozen tuning thresholds, **D** executed **`147` retries (`11.76%`)** (`94` `uncertain_box`, `28` `landmark_instability`, `22` `dim_or_motion_probe`, `2` `subthresh_candidate`, `1` `track_lost`) versus **`167` retries (`13.36%`)** for **C** (`-20` calls, `-1.60 pp`). Because realized retry counts differed, this is **not** an exact equal-count tie—rather, **D strictly Pareto-dominated C** by recovering more faces (`2,659` vs `2,657`), achieving higher recovery efficiency (`+12.24` vs `+9.58` extra TPs per 100 secondary calls), lower FPPI (`0.0152` vs `0.0160`), cutting normal-scene retries by `59%` (`7` vs `17`), and running **`+2.75 FPS` faster** (`15.79` vs `13.04 FPS`) on the Pi.

### Detection Recall by Difficulty Category (Held-Out Split)

| Category | Frames | GT Faces | A (500M) | E (Std) | C (Conf) | D (Conf+LM) | B (2.5G) | D Retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal** | `220` | `188` | `99.47%` | `99.47%` | `99.47%` | `99.47%` | `100.00%` | `3.18%` *(vs C `7.73%`)* |
| **Dim Light** | `300` | `671` | `98.66%` | `98.81%` | `98.81%` | `98.81%` | `99.70%` | `14.00%` |
| **Distant / Small** | `100` | `400` | `99.50%` | `99.50%` | `99.50%` | `99.50%` | `100.00%` | `15.00%` |
| **Head Rotation** | `140` | `161` | `86.96%` | `86.96%` | `86.96%` | `86.96%` | `86.96%` | `10.00%` |
| **Occlusion (`38%`)** | `160` | `423` | `93.38%` | `93.38%` | `93.62%` | `93.62%` | `95.27%` | `15.00%` |
| **Multi-Face** | `240` | `970` | `88.56%` | `88.56%` | `90.00%` | **`90.21%`** | `98.87%` | `15.00%` |
| **Empty Control** | `90` | `0` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `10.00%` |

![Detection Recall vs On-Board Processing Speed](assets/chart_recall_vs_fps.png)

![Detection Recall and Correct ID Rate vs Executed Retry Budget](assets/chart_accuracy_vs_budget.png)

![Detection Recall by Difficulty Category](assets/chart_category_breakdown.png)

### Promotion Decision (Why Published Standard `E` Remains Default)

- **D** clearly outperformed **C** on detection efficiency (`+12.24` vs `+9.58` extra TPs/100 calls) and on-board speed (`15.79` vs `13.04 FPS`) while maintaining equal/higher recall and ID accuracy across every swept budget (`5%, 10%, 15%, 20%, 30%`).
- However, compared to the **current published Standard baseline (`E`)**, promoting `D` at `15%` budget would trade **`3.41 FPS`** (`19.20 → 15.79 FPS`) and **`+21.8 ms` p95 latency** (`103.8 → 125.6 ms`) on multi-category workloads for **`+0.61 pp`** detection recall (`93.92% → 94.53%`) and **`+0.00 pp`** end-to-end enrolled identification gain (`95.28%` tie).
- **Decision:** Retain published **Standard (`E`)** as the default production preset to preserve ~20 FPS real-time performance, and retain **Landmark-Aware Adaptive Model Selection (`D`)** as a verified opt-in research capability and reproducible benchmark.

---

## 6. Phase 2 Results — Quality- & Diversity-Aware Multi-Sample Enrollment

Using six lightweight, non-neural CV signals (`src/scrfd_edge/enrollment_quality.py`: face bounding-box size, detection confidence, Laplacian sharpness variance, face-ROI brightness/contrast, 5-landmark roll & yaw-asymmetry proxy, and cosine redundancy `>= 0.90` against existing/staged embeddings), we compared three enrollment strategies on **identical mixed-quality candidate pools** (`7` enrolled + `3` unenrolled identities, `501` enrolled + `152` unenrolled = `653` held-out queries, fixed `SCRFD-500M` + `w600k_mbf` + cosine `>= 0.45`, selection strictly independent of evaluation queries).

*Reproducible command: `PYTHONPATH=src python scripts/benchmark_enrollment_quality.py`.*

| Enrollment Strategy | Samples / ID (`K`) | Correct ID Rate (`n=501`) | Enrolled Unknown Rate | Unenrolled Rejection (`n=152`) | False IDs (`n=653`) | Overhead / Sample (Med / p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A — Single-Image Enrollment** | `1` | `66.07%` (`331`) | `24.55%` (`123`) | `100.00%` | `47 / 653` | `0.00 ms` |
| **B — Ordinary Multi-Sample (Unguided Burst)** | `3` | `68.06%` (`341`) | `23.15%` (`116`) | `100.00%` | `44 / 653` | `0.00 ms` |
| **C — Quality & Diversity-Aware Multi-Sample** | `3` | **`85.03%`** (`426`) | **`14.77%`** (`74`) | **`100.00%`** | **`1 / 653`** | **`0.42 / 0.46 ms`** |

- **Key Gain:** At the exact same gallery budget (`K = 3`, `21` total FAISS vectors), quality + diversity selection improved held-out identification accuracy by **`+16.97 pp`** over ordinary multi-sample enrollment (`68.06% → 85.03%`) and reduced false identifications by **`97.7%`** (`44 → 1` out of `653` queries) while flagging `41/67` warning candidates (`24` low-quality + `17` redundant skipped) at just **`0.42 ms`** median overhead per sample.
- **Operator UX Integration:** Integrated directly into `POST /api/enroll/preview` and the Register Person GUI (including Multi-Face Picker cards) as **non-blocking, human-understandable guidance** (`Good sample`, `Move closer`, `Improve lighting`, `Face too blurry`, `Hold still`, `Similar sample already registered — try a different angle`) so legitimate enrollments are never blocked and existing galleries remain 100% compatible.

![Quality and Diversity-Aware Enrollment Ablation](assets/chart_enrollment_ablation.png)

---

## 7. Phase 3 Live 720p @ 20 FPS Streamed HTTPS Verification (Orange Pi 5 Pro)

Verified end-to-end on `feat/adaptive-detection-quality-enrollment` through the actual FastAPI HTTPS server with Chromium open (`1440×900`, `6T` detector / `4T` embedder CPU FP32, spinning disabled, published Standard default retained):

| Live 720p @ 20 FPS Replay Scenario | Incoming Frames | Processed / Displayed | Dropped Frames | All-Incoming Coverage | Displayed FPS (Worker / Eff.) | Latency (Med / p95) | Outcome & Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1. Single-Person Doorway (`60.0 s`)** | `1,208` | `1,127` / `1,127` | `80` (`6.62%`) | `93.3%` | **`19.49`** / `18.78` | `34.1 / 99.9 ms` | `Walker_A` (`0.315 s`), `Walker_B` (`0.668 s`), `Walker_D` (`0.470 s`); `0` wrong IDs; peak `68.4 °C` |
| **2. Multi-Person Crossing (`20.1 s`, 3 faces)** | `424` | `309` / `309` | `114` (`26.89%`) | `72.9%` | **`15.84`** / `15.38` | `58.6 / 117.6 ms` | Matched `Daniel` & `Marcus`, unenrolled stayed `Unknown`; **`0` wrong names** |
| **3. Unknown-Person Only (`10.0 s`)** | `242` | `88` / `88` | `152` | `36.4%` *(fresh checks)* | — | — | **`0` false IDs** across `61` live polls (`100%` rejected) |
| **4. Live Registration + Fresh Re-Entry** | live | live | — | — | — | — | 1st capture: **`Good sample`**; 2nd duplicate capture: **`Similar sample already registered — try a different angle`**; instant FAISS reload matched `Daniel` in **`0.368 s`** on re-entry (`0` stream restarts) |
| **5. Empty-Scene Control (`10.0 s`)** | `217` | `186` / `185` | `30` (`13.82%`) | `85.7%` | **`18.20`** | p95 `119.0 ms` | **`0` false face boxes**, **`0` false IDs** |

*Browser health across all five live replay scenarios: **`0` console errors** and **`0` HTTP `>=400` responses**.*

---

## 8. Limitations & Honest Conclusion

1. **NPU Hardware Blocker (Draft PR #4):** RK3588 NPU adaptive INT8/FP16 evaluation remains unmeasured due to board voltage-regulator probe failure (`rk860-regulator 2-0042` / `fdab0000.npu` deferred probe); all results here strictly evaluate CPU FP32 adaptive model selection (`SCRFD-500M` → `SCRFD-2.5G`).
2. **Oracle GT Boxes for Video Clips:** Per-frame video GT boxes are derived from `SCRFD-10G (640×640)` on uncorrupted source frames rather than manual frame-by-frame human annotation (human-annotated WIDER FACE 3,226-image benchmarks are reported separately in `README.md`).
3. **Adaptive Selection Ceiling vs. Enrollment Leverage:** On our multi-category held-out split, landmark-aware adaptive detector selection (`D`) clearly improved secondary-detector efficiency over confidence-only retries (`+12.24` vs `+9.58` extra TPs/100 calls; `15.79` vs `13.04 FPS`), proving the signal is genuinely informative. However, because `SCRFD-500M` + temporal recognition memory already achieves `95.28%` enrolled identification on detected faces, the largest end-to-end recognition gain (`+16.97 pp` accuracy, `-97.7%` false IDs) came from **Phase 2's lightweight quality- and diversity-aware enrollment** at virtually zero compute cost (`0.42 ms`).
