# Adaptive Model Selection & Quality-Aware Enrollment on Orange Pi 5 Pro (CPU FP32)

> **Scope & Terminology Note:** All experiments in this report evaluate **CPU FP32 adaptive model selection** between **SCRFD-500M** (`640×384`, primary detector) and **SCRFD-2.5G** (`640×384`, higher-capacity secondary detector) on the **Orange Pi 5 Pro (RK3588S, 16 GB RAM, ONNX Runtime CPU `6T` detector / `4T` ArcFace embedder, spinning disabled)**. This is **adaptive model selection** on CPU FP32—not RKNN INT8/FP16 adaptive precision (on-board NPU evaluation remains blocked in draft PR #4 by `rk860-regulator 2-0042` / `fdab0000.npu` deferred probe).

---

## 1. Research Questions

1. **Landmark-Aware Adaptive Detector Selection (Phase 1):** *Can temporal facial landmark instability—computed strictly causally across consecutive tracked frames after compensating for translation, rotation, and scale—improve the selection of difficult frames for higher-capacity face detection (`SCRFD-2.5G`) under a constrained 15% computational retry budget?*
2. **Quality- and Diversity-Aware Multi-Sample Enrollment (Phase 2):** *Can lightweight, non-neural computer vision quality signals combined with cosine embedding diversity improve held-out identification accuracy at equal gallery size (`K = 3` samples per person) compared to unguided bursts, uniform random sampling, evenly spaced sampling, and quality-only selection?*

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

Pure 2D translation, rotation, and isotropic scale yield $I_t = 0$, whereas non-rigid landmark localization jitter produces $I_t > 0$.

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
- **Single tracker advancement:** `tracker.step(final_dets)` executes **exactly once per frame** after final detections are selected.
- **Safe exclusions:** New tracks, lost/expired tracks, reacquired tracks (`frame_gap > 1`), ambiguous crossings/overlapping boxes, and non-finite/degenerate landmarks safely return `instability = None`.

---

## 4. Phase 1 Experimental Methodology & Reference Pseudo-Labels

- **Model-Generated Reference Pseudo-Labels (Important Distinction):**
  - Per-frame video reference boxes are **model-generated reference pseudo-labels** produced by high-capacity `SCRFD-10G (640×640)` on **clean uncorrupted source frames** (and explicitly `0` boxes on empty control clips), with clean-frame `ArcFace/FAISS` reference identity assignments.
  - These are **NOT independently human-annotated ground truth** and must be distinguished from independently human-annotated **WIDER FACE** (`3,226` validation images, reported in `README.md`) and **COFW** benchmarks. Reference pseudo-labels are used strictly for offline scoring—never for runtime decisions.
- **Tuning vs. Held-Out Evaluation Splits:**
  - **Tuning Split (calibration ONLY):** `500` frames across `6` clips (`T_Female`, `T_Male`, unenrolled `Johnny`, plus dimmed empty controls).
  - **Held-Out Evaluation Split (frozen thresholds, zero retuning):** `1,250` frames across `9` clips (`2,813` reference faces: `826` enrolled, `1,987` unenrolled) spanning normal, dim (`0.25×`), `38%` box-area occlusion, head rotation, multi-face, distant/small (`classroom`), and `90` empty frames.
  - *Split-overlap disclosure:* Although tuning and evaluation galleries use separate source clips and labels, manual visual/embedding audit revealed that tuning clip `T_Male` (`head-pose-face-detection-male.mp4`, no glasses) and evaluation clip `Walker_A` (`face-demographics-walking-and-pause.mp4`, with glasses) share the same Intel actor across different recordings.
- **Offline Policy Evaluation vs. Separate On-Board Timing Sample:**
  - Detection and identification metrics below come from **causal offline evaluation over all `1,250` held-out frames** using cached per-frame `SCRFD-500M` and `SCRFD-2.5G` outputs.
  - Processing speed, median/p95 latency, and peak SoC temperature are measured **separately without caching** on a **`200`-frame evenly sampled subset** running real ONNX Runtime CPU (`6T` det / `4T` emb, spinning off) on the Orange Pi 5 Pro.
- **Frozen 15% Tuning Calibration:**
  - **C (Confidence-Only):** `uncertain_thresh = 0.85`, `window = 20`, `max_retries = 3`, `min_gap = 2` (tuning retry rate `14.2%`).
  - **D (Confidence + Landmark Instability):** `uncertain_thresh = 0.75`, `instability_thresh = 0.03`, `window = 20`, `max_retries = 3`, `min_gap = 2` (tuning retry rate `7.8%`, `8` landmark triggers).
  - **Matched-Threshold Isolation Control (`C_matched`):** To isolate landmark instability cleanly without the confidence-threshold difference (`0.85` vs `0.75`), we additionally evaluate confidence-only **C** at the **exact same frozen confidence threshold (`0.75`) and retry cap (`3/20`)** as **D**.

---

## 5. Phase 1 Results — Five-Mode Ablation & Matched-Threshold Isolation

*Offline evaluation set: `1,250` frames (`9` clips), `2,813` SCRFD-10G reference pseudo-label faces (`826` enrolled, `1,987` unenrolled). Unenrolled recognition rejections are computed strictly over **detected** unenrolled faces—missed detections are reported separately and never counted as successful rejections. Reproducible command: `PYTHONPATH=src python scripts/benchmark_adaptive_selection.py --datasets-dir <datasets_dir> --models-dir <models_dir> --out-json results/adaptive_selection_results.json`.*

| Mode *(Thresholds)* | Det Recall (`IoU≥0.50`, `n=2,813`) | FPPI | Extra TPs vs. A (/100 calls) | Enrolled Correct ID (`n=826`) | Unenrolled Detected & Rejected *(Missed Det)* | False IDs (`n=2,813`) | Executed Retries (`n=1,250`) | Pi Timing Sample (`n=200`, Med / p95 / FPS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A — Always SCRFD-500M** | `93.89%` (`2,641`) | `0.0152` | — | `95.28%` (`787`) | `1,812 / 1,815` (`99.83%`) *(`172` missed)* | `3` | `0` (`0.00%`) | `42.6 / 98.2 ms` · **`21.04 FPS`** |
| **B — Always SCRFD-2.5G** | **`98.08%`** (`2,759`) | **`0.0056`** | `+118` (`+9.44`) | `94.79%` (`783`) | `1,932 / 1,933` (`99.95%`) *(`54` missed)* | **`1`** | `1,250` (`100.0%`) | `77.0 / 140.1 ms` · `12.17 FPS` |
| **C — Conf-Only (`conf<0.85`, 15% cap)** | `94.45%` (`2,657`) | `0.0160` | `+16` (`+9.58`) | `95.28%` (`787`) | `1,828 / 1,831` (`99.84%`) *(`156` missed)* | `3` | `167` (`13.36%`) | `79.9 / 151.9 ms` · `13.04 FPS` |
| **D — Conf+LM (`conf<0.75, I≥0.03`, 15% cap)** | `94.53%` (`2,659`) | `0.0152` | `+18` (`+12.24`) | `95.28%` (`787`) | `1,830 / 1,833` (`99.84%`) *(`154` missed)* | `3` | `147` (`11.76%`) | `61.8 / 125.6 ms` · `15.79 FPS` |
| **E — Published Standard (`main @ 50dac69`)** | `93.92%` (`2,642`) | `0.0152` | `+1` (`+3.03`) | `95.28%` (`787`) | `1,813 / 1,816` (`99.83%`) *(`171` missed)* | `3` | `33` (`2.64%`) | `43.7 / 103.8 ms` · **`19.20 FPS`** |
| *Isolation Control: **C_matched (`conf<0.75`, 15% cap)*** | *`94.49%` (`2,658`)* | *`0.0152`* | *`+17` (`+13.08`)* | *`95.28%` (`787`)* | *`1,829 / 1,832` (`99.84%`) (`155` missed)* | *`3`* | *`130` (`10.40%`)* | *offline policy isolation* |

*Peak SoC temperature during the separate 200-frame Pi timing runs ranged from `65.6 °C` (A) to `71.2–72.1 °C` (B–E). Mean time-to-first-correct-identity across the 7 enrolled tracks was `0.43` frames (`0.021 s` @ 20 FPS) for A, C, D, E and `0.71` frames (`0.036 s`) for B.*

### Critical Interpretation of Unequal Retries & Matched-Threshold Isolation

1. **Modest Absolute Gain & Unequal Retry Counts (`C` vs. `D`):** At the 15% target budget under frozen tuning-calibrated thresholds, **D** (`conf < 0.75`, `I ≥ 0.03`) executed **`147` retries (`11.76%`)** vs. **`167` retries (`13.36%`)** for **C** (`conf < 0.85`)—an **unequal realized retry count (`-20` calls)**—and recovered only **`+2` additional reference detections** over **C** (`2,659` vs. `2,657` out of `2,813`, `+0.08 pp`), with identical enrolled identification (`787/826 = 95.28%`) and identical false IDs (`3/2,813`).
2. **Matched-Threshold Isolation (`C_matched` vs. `D` at identical `conf < 0.75` and `3/20` cap):** When the confidence threshold is held strictly identical at `0.75` to isolate landmark instability alone, confidence-only **`C_matched`** already achieves **`2,658` TPs (`94.49%`, `+17` over 500M)** in **`130` retries (`10.40%`, `+13.08` extra TPs/100 calls)**. Enabling landmark instability (`D`) adds `28` landmark-triggered frames (`+17` net extra retries: `130 → 147`) and recovers only **`+1` additional reference detection** (`2,658 → 2,659`, `+0.04 pp`, `+12.24` extra TPs/100 calls, `0` enrolled ID change).
3. **Honest Conclusion (No Overclaiming):** Most of **D**'s lower retry rate and higher timing FPS relative to tuning-calibrated **C** came from **D's stricter confidence threshold (`0.75` vs. `0.85`)**, not from landmark instability independently outperforming confidence. On this sample size (`1,250` frames, `+1` to `+2` detections), we make **no claim of statistical significance or universal superiority** for landmark-instability retries.
4. **Promotion Decision:** Retain published **Standard (`E`)** as the default production preset (`19.20 FPS` on the 200-frame Pi timing sample vs. `15.79 FPS` for `D`, with identical `95.28%` enrolled ID rate), and keep landmark-aware adaptive model selection as a reproducible, opt-in research capability.

### Detection Recall by Difficulty Category (Offline 1,250-Frame Evaluation)

| Category | Frames | Ref Faces | A (500M) | E (Std) | C (`0.85`) | D (`0.75+LM`) | B (2.5G) | D Retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal** | `220` | `188` | `99.47%` | `99.47%` | `99.47%` | `99.47%` | `100.00%` | `3.18%` *(C `7.73%`)* |
| **Dim Light (`0.25×`)** | `300` | `671` | `98.66%` | `98.81%` | `98.81%` | `98.81%` | `99.70%` | `14.00%` |
| **Distant / Small** | `100` | `400` | `99.50%` | `99.50%` | `99.50%` | `99.50%` | `100.00%` | `15.00%` |
| **Head Rotation** | `140` | `161` | `86.96%` | `86.96%` | `86.96%` | `86.96%` | `86.96%` | `10.00%` |
| **Occlusion (`38%`)** | `160` | `423` | `93.38%` | `93.38%` | `93.62%` | `93.62%` | `95.27%` | `15.00%` |
| **Multi-Face** | `240` | `970` | `88.56%` | `88.56%` | `90.00%` | `90.21%` | `98.87%` | `15.00%` |
| **Empty Control** | `90` | `0` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `0.000 FPPI` | `10.00%` |

![Detection Recall vs On-Board Processing Speed](assets/chart_recall_vs_fps.png)

![Detection Recall and Correct ID Rate vs Executed Retry Budget](assets/chart_accuracy_vs_budget.png)

![Detection Recall by Difficulty Category](assets/chart_category_breakdown.png)

---

## 6. Phase 2 Results — Strengthened 5-Baseline Quality- & Diversity-Aware Enrollment

### Identity Audit & Root Cause of the Original `44` Wrong Identifications

Manual visual inspection of aligned candidate/query contact sheets and clean pairwise ArcFace cosine matrices uncovered a critical dataset defect in our initial pilot: Intel's `head-pose-face-detection-male.mp4` (`HeadPose_Male`, no glasses) and `face-demographics-walking*.mp4` (`Walker_A`, with glasses) depict the **same physical actor** (clean cross-clip ArcFace cosine = **`0.6921`**, well above the `0.45` threshold). Enrolling both clips under two different names caused **44 / 44 (100%)** of the original wrong identifications in `B_ordinary_multi_3`: `Walker_A`'s unguided initial burst (`f=48, 50, 51`) consisted of tiny, blurry far-away walking crops (`q = 0.39–0.41`), so close-up `Walker_A` test frames scored higher similarity to `HeadPose_Male`'s sharp close-up enrollment crops than to `Walker_A`'s own distant crops.

In the verified benchmark below, duplicate `HeadPose_Male` is replaced with the visually distinct **`FourP_Left`** identity so all **7 enrolled** (`HeadPose_Female`, `FourP_Left`, `Walker_A`, `Walker_D`, `Daniel`, `Kristen`, `Driver_1`) and **3 unenrolled** (`Johnny`, `Sara`, `Vidyo1_Right`) identities are confirmed distinct (all cross-identity clean cosines `< 0.35`). With duplicate labels removed, **all five strategies produce `0` wrong names and `0` unenrolled false accepts**.

### Five-Baseline Ablation on Both Candidate Pools (`K = 3`, Gallery Size = `21`, Cosine `≥ 0.45`)

Evaluated across `445` enrolled + `152` unenrolled held-out queries (`SCRFD-500M` + `w600k_mbf`, selection strictly independent of evaluation queries; `0.40 ms` median / `0.44 ms` p95 quality-assessment overhead per sample). Reproducible commands: `PYTHONPATH=src python scripts/benchmark_enrollment_quality.py --datasets-dir <datasets_dir> --models-dir <models_dir> --out-json results/enrollment_quality_results.json` and `python scripts/plot_research_charts.py --phase1-json results/adaptive_selection_results.json --phase2-json results/enrollment_quality_results.json --out-dir docs/assets`.

#### Condition 1 — Controlled Mixed-Quality Stress Pools (`67` candidates, synthetic blur/dim on early burst)

| Strategy (`K = 3`, `21` gallery vectors) | Micro Correct ID (`n=445`) | Macro-Avg ID Acc (7 IDs) | Enrolled Wrong Name | Enrolled Unknown | Unenrolled False Accept (`n=152`) | Unenrolled Rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A — First 3 Valid Photos** | `72.13%` (`321`) | `65.85%` | `0` | `124` | `0` | `100.00%` |
| **B — Random 3 (`100` seeded trials)** | `83.44% ± 2.36%`<br/>*(95% `[77.51%, 85.84%]`)* | `82.75% ± 3.48%`<br/>*(95% `[73.26%, 85.78%]`)* | `0.00` | `73.7` | `0.00` | `100.00%` |
| **C — Evenly Spaced 3** | `84.49%` (`376`) | `84.57%` | `0` | `69` | `0` | `100.00%` |
| **D — Quality-Only 3** *(no diversity)* | **`84.94%`** (`378`) | `84.64%` | `0` | **`67`** | `0` | `100.00%` |
| **E — Quality + Diversity 3** *(ours)* | **`84.94%`** (`378`) | **`85.12%`** | `0` | **`67`** | `0` | `100.00%` |

#### Condition 2 — Original Unmodified Candidate Frames (`68` candidates, synthetic blur/dimming DISABLED)

| Strategy (`K = 3`, `21` gallery vectors) | Micro Correct ID (`n=445`) | Macro-Avg ID Acc (7 IDs) | Enrolled Wrong Name | Enrolled Unknown | Unenrolled False Accept (`n=152`) | Unenrolled Rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A — First 3 Valid Photos** | `72.36%` (`322`) | `66.03%` | `0` | `123` | `0` | `100.00%` |
| **B — Random 3 (`100` seeded trials)** | `83.24% ± 2.43%`<br/>*(95% `[76.96%, 85.96%]`)* | `82.42% ± 3.73%`<br/>*(95% `[72.03%, 85.75%]`)* | `0.00` | `74.6` | `0.00` | `100.00%` |
| **C — Evenly Spaced 3** | `84.27%` (`375`) | `83.67%` | `0` | `70` | `0` | `100.00%` |
| **D — Quality-Only 3** *(no diversity)* | **`84.94%`** (`378`) | `84.64%` | `0` | **`67`** | `0` | `100.00%` |
| **E — Quality + Diversity 3** *(ours)* | **`84.94%`** (`378`) | **`85.12%`** | `0` | **`67`** | `0` | `100.00%` |

#### Per-Identity Correct Identification Rates (Unmodified Pools; Mixed-Quality Pools Identical for D & E)

| Identity (`n` queries) | A: First 3 | B: Random 3 (Mean ± SD) | C: Evenly Spaced 3 | D: Quality-Only 3 | E: Quality + Diversity 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `HeadPose_Female` (`112`) | `96.43%` | `95.13% ± 2.07%` | `96.43%` | **`96.43%`** | `92.86%` |
| `FourP_Left` (`56`) | `100.00%` | `100.00% ± 0.00%` | `100.00%` | `100.00%` | `100.00%` |
| `Walker_A` (`47`) | `65.96%` | `96.11% ± 11.19%` | `100.00%` | **`100.00%`** | **`100.00%`** |
| `Walker_D` (`39`) | `7.69%` | `85.56% ± 24.41%` | `89.74%` | **`97.44%`** | **`97.44%`** |
| `Daniel` (`58`, cross-clip `vidyo4→1`) | `15.52%` | `21.14% ± 1.65%` | `18.97%` | `15.52%` | **`22.41%`** |
| `Kristen` (`56`) | `100.00%` | `98.98% ± 4.96%` | `100.00%` | `100.00%` | `100.00%` |
| `Driver_1` (`77`) | `76.62%` | `80.04% ± 2.79%` | `80.52%` | **`83.12%`** | **`83.12%`** |
| **Macro-Average (7 IDs)** | `66.03%` | `82.42% ± 3.73%` | `83.67%` | `84.64%` | **`85.12%`** |

### Honest Assessment of Generalization & Independent Contributions

1. **Generalization Against Stronger Baselines:** Even on **100% unmodified source frames**, an unguided initial burst (`A: First 3`) scores only `72.36%` micro / `66.03%` macro because walking-approach and profile-entry frames (`Walker_A`, `Walker_D`, `Driver_1`) are naturally degraded. Stronger temporal/random baselines (`B: Random 3` at `83.24%–83.44%`; `C: Evenly Spaced 3` at `84.27%–84.49%`) recover **most** of the gap over `A`. Relative to those stronger baselines, **`D` and `E` still achieve the best overall accuracy (`84.94%` micro, `85.12%` macro for `E`)** deterministically and identically across both pools, eliminating random-sampling downside risk (where the bottom of `B`'s 95% interval falls to `76.96%` micro / `72.03%` macro).
2. **Independent Contribution of Quality (`D` vs. `B`/`C`):** Quality scoring alone accounts for the **majority of the improvement over stronger baselines**: `+1.50 to +1.70 pp` micro (`+1.89 to +2.22 pp` macro) over random sampling and `+0.45 to +0.67 pp` micro (`+0.07 to +0.97 pp` macro) over evenly spaced sampling—most clearly on `Walker_D` (`89.74% → 97.44%` on unmodified pools) and `Driver_1` (`80.52% → 83.12%`). Quality selection is also completely insensitive to the early-frame synthetic blur/dimming perturbation (`84.94%` identical on both pools).
3. **Independent Contribution of Diversity (`E` vs. `D`):** Embedding-diversity selection yields a **small, mixed, identity-dependent effect**: it ties `D` on micro accuracy (`378/445 = 84.94%` on both pools) and lifts macro accuracy by **`+0.48 pp`** (`84.64% → 85.12%`)—helping cross-clip `Daniel` (`15.52% → 22.41%`, `+4` queries) by preventing quality-only collapse onto 3 near-identical frames (`[2,0,1]` → `[2,5,9]`), while trading `-4` queries on `HeadPose_Female` (`96.43% → 92.86%`).

![Strengthened 5-Baseline Enrollment Ablation](assets/chart_enrollment_ablation.png)

---

## 7. Smart Enrollment GUI Integration & Live Verification

The exact `select_quality_diverse_samples()` algorithm evaluated above is integrated into the operator console as an optional **Smart Enrollment** workflow (`POST /api/enroll/select-best`, strictly enforcing admin RBAC, CSRF, and per-session staged-token ownership) alongside the preserved **Manual Enrollment** and **Multi-Face Picker** flows:

1. Operator opens **Register Person** and selects **Manual Enrollment** or **Smart Enrollment (`Best 3`)**.
2. Operator uploads or captures 5–10 candidate frames while immediate quality badges flag blur, dim lighting, small faces, or near-duplicates.
3. Clicking **`Select Best 3`** runs server-side `select_and_explain_samples()`, visually highlights the top 3 selected cards (`Selected #1 / #2 / #3`), dims excluded cards (`Excluded`), and explains every choice using sharpness, lighting, pose, and cosine diversity.
4. Operator may override any card (`Include` / `Exclude`) before saving; **`Register & Activate`** persists **only** the confirmed selected samples into SQLite + FAISS and discards unselected staging tokens immediately without restarting the live stream.

![Smart Enrollment GUI showing 3 selected and 3 excluded candidate samples with quality and diversity explanations](assets/smart-enrollment-preview.png)
*Sanitized Chromium capture (`1440×900`) on public Derf `vidyo4` footage: 6 staged candidates (blur, dim, near-duplicate, and diverse sharp angles) automatically narrowed to the 3 highest-utility samples with operator override controls. Live Chromium verification confirmed: unenrolled face shown as `Unknown` → Smart Enrollment selected 3 of 6 → operator `Exclude`/`Include` override worked → exactly `3` sample JPEGs written to SQLite/FAISS (excluded candidates discarded) → immediate live match in **`0.513 s`** without restarting the stream → Manual Enrollment preserved → 15 s 720p doorway replay regression held **`19.82` displayed FPS** (`3` dropped frames) with **`0` console errors** and **`0` HTTP `>=400` responses**.*

---

## 8. Limitations & Honest Conclusion

1. **NPU Hardware Blocker (Draft PR #4):** RK3588 NPU adaptive INT8/FP16 evaluation remains unmeasured due to board voltage-regulator probe failure (`rk860-regulator 2-0042` / `fdab0000.npu` deferred probe); all results here strictly evaluate CPU FP32 adaptive model selection (`SCRFD-500M` → `SCRFD-2.5G`).
2. **Model-Generated Video Reference Pseudo-Labels:** Phase 1 video-sequence scoring uses `SCRFD-10G (640×640)` boxes and clean-frame `ArcFace` identity pseudo-labels rather than manual frame-by-frame human annotations (independently human-annotated WIDER FACE 3,226-image benchmarks are reported separately in `README.md`).
3. **Honest Takeaway for Defense:**
   - **Phase 1 (Negative/Null Isolation Finding):** Landmark-aware adaptive detection (`D`) is causally safe and cleanly implemented, but matched-threshold isolation (`conf < 0.75`, `3/20` cap) shows landmark instability adds only `+1` reference detection (`2,658 → 2,659`) for `+17` extra retries (`130 → 147`) and `0` ID gain. Retaining published **Standard (`E`)** preserves ~20 FPS live responsiveness.
   - **Phase 2 (Practical & Verified Contribution):** Lightweight CV quality scoring (`0.40 ms`/sample) paired with optional embedding-diversity selection reliably prevents poor unguided enrollment bursts (`72.36% → 84.94%` on unmodified pools, zero random-trial downside variance, `0` false IDs) and ships directly inside the operator console's optional **Smart Enrollment** workflow.
