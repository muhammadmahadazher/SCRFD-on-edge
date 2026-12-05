# Model Provenance, Conversion Settings & Preprocessing Contract

Pretrained weights, compiled `.rknn`/`.onnx` models, runtime `.so` binaries, calibration images, and local virtual environments are intentionally excluded from this public repository (`.gitignore`). This document records the exact upstream sources, checksums, and commands to reproduce every Phase 1 artifact locally.

---

## 1. Source Model Provenance

| Artifact | Upstream Source & Pinned Revision | Size | SHA-256 |
| --- | --- | ---: | --- |
| `buffalo_sc.zip` | `deepinsight/insightface` release `v0.7` (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip`) | 16.1 MiB | `57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72` |
| `det_500m.onnx` (raw dynamic) | Extracted from `buffalo_sc.zip` (SCRFD-500M with 5 landmarks) | 2,524,817 B | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| `scrfd_500m_bnkps_640x640.onnx` | Fixed static input `[1, 3, 640, 640]` exported by `scripts/convert_scrfd_rknn.py` (shared input for ONNX CPU ref, INT8, and FP16) | 2,524,817 B | `98cb7b00f99874543cde21b4f63a960b4d2f63bbfa7f68cc36381de817e93673` |
| `scrfd_500m_bnkps_640x384.onnx` | Fixed static `[1, 3, 384, 640]` exported from `det_500m.onnx` via `scripts/export_scrfd_shape.py` | 2,525,799 B | `516acaeb64bc820660cc7d1c2df4dda3f1bc9915b8dbd507b6672e3fb424f3ff` |
| `scrfd_500m_bnkps_int8_rk3588.rknn` | Exported with `rknn-toolkit2==2.3.2` (ARM64) for `rk3588` | 1,408,382 B | `46020eaa0e05ec03855909e6fe03b41d3178652b78dd0a3f08b2e6a24ca2d529` |
| `scrfd_500m_bnkps_fp16_rk3588.rknn` | Exported with `rknn-toolkit2==2.3.2` (ARM64) for `rk3588` | 2,160,124 B | `9d66d38180b3c32cce7e9a2a8f6bc90ef968ee00651bb126b032096ea3ab7683` |
| `det_2.5g.onnx` (raw dynamic) | Extracted from `deepinsight/insightface` `v0.7` `buffalo_m.zip` (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip`, CRC32 `e0f35cc4`, SCRFD-2.5G with 5 landmarks) | 3,292,009 B | `041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9` |
| `scrfd_2.5g_bnkps_640x384.onnx` | Fixed static `[1, 3, 384, 640]` exported from `det_2.5g.onnx` via `scripts/export_scrfd_shape.py` | 3,292,998 B | `d7f383031e215500b34e55e77f36af0b834f605cb96d89635bb1eabea026f147` |
| `scrfd_2.5g_bnkps_640x640.onnx` | Fixed static `[1, 3, 640, 640]` exported from `det_2.5g.onnx` via `scripts/export_scrfd_shape.py` | 3,293,014 B | `4e21e0c39adb37ed06085826d65d401e210036e2c3060a863c6cacc62b9ee36b` |
| `det_10g.onnx` (raw dynamic) | Extracted from `deepinsight/insightface` `v0.7` `buffalo_l.zip` (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip`, CRC32 `df529b9e`, SCRFD-10G with 5 landmarks) | 16,923,827 B | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| `scrfd_10g_bnkps_640x384.onnx` | Fixed static `[1, 3, 384, 640]` exported from `det_10g.onnx` via `scripts/export_scrfd_shape.py` | 16,924,841 B | `e6ad118f0acf68d2782c0dab065148036d6e627ff123341fc564af84909945ec` |
| `scrfd_10g_bnkps_640x640.onnx` | Fixed static `[1, 3, 640, 640]` exported from `det_10g.onnx` via `scripts/export_scrfd_shape.py` | 16,924,857 B | `60c655f5829ced8c4f87ec38c4a0bb065ca03ee9baccae7ea894cdc4fa93767e` |
| `w600k_mbf.onnx` (ArcFace MobileFaceNet) | Extracted from the same `buffalo_sc.zip` (`v0.7`), no re-download | 13,616,099 B | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| `w600k_r50.onnx` (ArcFace ResNet-50) | Extracted from `deepinsight/insightface` `v0.7` `buffalo_l.zip` (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip`, CRC32 `707f504c`) | 174,383,860 B | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |

> **License notice:** Upstream InsightFace models in `buffalo_sc.zip`, `buffalo_m.zip`, and `buffalo_l.zip` (`v0.7`) are distributed by InsightFace for non-commercial research purposes; verify license terms before redistribution and supply model files locally rather than committing them to Git.

---

## 2. Conversion Environment & Settings

- **Converter:** `rknn-toolkit2==2.3.2` from pinned `airockchip/rknn-toolkit2` tag `v2.3.2` (commit `42aa1d426c0a9e0869b6374edba009f7208a1926`), installed in an isolated `.venv-convert` environment (`Python 3.12.16`, `onnx==1.16.1`, `numpy==1.26.4`, `protobuf==4.25.4`, `torch==2.2.0`, `setuptools==80.10.2`), keeping the Phase 0 runtime environment (`~/cv-project/.venv`) untouched.
- **Target platform:** `rk3588` (`optimization_level=3`).
- **Baked input normalization (both builds):**
  - `mean_values = [[127.5, 127.5, 127.5]]`
  - `std_values = [[128.0, 128.0, 128.0]]`
  - `inputs = ["input.1"]`, `input_size_list = [[1, 3, 640, 640]]`
- **INT8 build:** `do_quantization=True`, `quantized_dtype="asymmetric_quantized-8"`, `quantized_algorithm="normal"`, `quantized_method="channel"`.
- **FP16 build:** `do_quantization=False`, `float_dtype="float16"`.

### INT8 Calibration & Verification Images (Permitted Open-Source Samples)

All calibration images were letterboxed to `640×640` using the exact runtime preprocessing contract:

1. `deepinsight/insightface` commit `c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52` (`python-package/insightface/data/images/`): `t1.jpg`, `Tom_Hanks_54745.png`, `mask_black.jpg`, `mask_blue.jpg`, `mask_green.jpg`, `mask_white.jpg`.
2. `airockchip/rknn_model_zoo` commit `837db8e992815ff8647eadb709f07067f4bc3a71` (`examples/RetinaFace/model/test.jpg`, saved locally as `rknn_retinaface_test.jpg`) — also used as the positive on-board face verification image.
3. Negative (no-face) test image: `dog_224x224.jpg` from `airockchip/rknn-toolkit2` commit `42aa1d426c0a9e0869b6374edba009f7208a1926` (`rknn-toolkit-lite2/examples/dynamic_shape/dog_224x224.jpg`).

### Occlusion Evaluation Datasets (Local-Only, Excluded from Git)

1. **WIDER FACE Validation Set (`3,226` images, `39,123` valid GT faces with occlusion & size attributes):** Official CUHK MMLab release (`https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html`, `WIDER_val.zip`, `wider_face_split.zip`, `eval_tools.zip`).
2. **COFW Color Test Set (`COFW_test_color.mat`, `507` real occluded face images, 29 landmarks with per-landmark occlusion flags):** Official CaltechDATA archive (`https://data.caltech.edu/records/bc0bf-nc666`, `COFW_color.zip`, `COFW_test_color.mat`, `120,945,708 B`, CRC32 `1d625e49`, SHA-256 `44e52d3592e19ba605f95bcb1163ba961cd1e697ed1c9e57508366b7c48f7631`).
3. **Permitted Multi-Identity Video Corpus (Apache-2.0):** `intel-iot-devkit/sample-videos` (`head-pose-face-detection-female.mp4`, `head-pose-face-detection-male.mp4`, `head-pose-face-detection-female-and-male.mp4` for Tuning; `face-demographics-walking.mp4`, `face-demographics-walking-and-pause.mp4`, `classroom.mp4` for Holdout; `driver-action-recognition.mp4` for independent out-of-domain Extra Holdout validation with 4 additional unseen people).

---

## 3. Preprocessing & Output Decoding Contract

1. **Resize & letterbox (`src/scrfd_edge/preprocess.py`):**
   - Preserve aspect ratio to fit within `640×640` (`scale = min(640/H, 640/W)`).
   - Anchor the resized image at top-left `(0, 0)` on a zero-filled `640×640` `uint8` canvas (`pad_x=0, pad_y=0`).
   - Convert `BGR → RGB`.
2. **Backend tensor format:**
   - **ONNX Runtime CPU:** `float32` NCHW `[1, 3, 640, 640]` normalized as `(rgb - 127.5) / 128.0`.
   - **RKNN NPU (INT8 & FP16):** `uint8` RGB NHWC `[1, 640, 640, 3]` (normalization executed inside the compiled RKNN graph).
3. **Output tensors (9 heads = 3 strides × 3 branches):**
   - Strides: `[8, 16, 32]`, `num_anchors = 2` → anchor counts `[12800, 3200, 800]` (`16,800` total).
   - Per stride: scores `(N, 1)`, bbox distances `(N, 4)` scaled by stride, 5-landmark offsets `(N, 10)` scaled by stride.
4. **Canonical 5-landmark order (`src/scrfd_edge/decoder.py`):**
   - `0`: `left_eye` (viewer's left / person's right eye)
   - `1`: `right_eye` (viewer's right / person's left eye)
   - `2`: `nose`
   - `3`: `left_mouth`
   - `4`: `right_mouth`
5. **Post-processing & inverse remapping:**
   - Filter by `score >= conf_thresh` (default `0.5`), run greedy IoU NMS (`nms_thresh = 0.4`), and remap boxes and landmarks back to original image pixels via `x_orig = clip((x - pad_x) / scale_x, 0, W)`, `y_orig = clip((y - pad_y) / scale_y, 0, H)`.

### Face Alignment & Embedding Contract (`w600k_mbf.onnx`, Phase 3)

- **Alignment (`src/scrfd_edge/align.py`):** 2D similarity transform (`cv2.estimateAffinePartial2D(..., cv2.LMEDS)`) mapping the 5 SCRFD landmarks (`left_eye`, `right_eye`, `nose`, `left_mouth`, `right_mouth`) to the canonical ArcFace `112×112` template, warped via `cv2.warpAffine`.
- **ONNX graph verified:** input `input.1` `['None', 3, 112, 112]` `float32` (first op is `Conv`, no baked normalization); output `516` `[1, 512]` `float32` (final op is `BatchNormalization`, unnormalized).
- **Preprocessing (`src/scrfd_edge/embedder.py`):** `112×112` aligned crop, `BGR → RGB`, `(pixel - 127.5) / 127.5` (`[-1.0, 1.0]`), NCHW `[1, 3, 112, 112]` `float32`.
- **Output post-processing:** L2-normalize the 512-D vector to unit length (`||e||_2 = 1.0`) before computing cosine similarity.

---

## 4. Supplying Permitted Models Locally

Place local models under `models/` (gitignored):

```bash
mkdir -p models calibration_data/images

# 1. Fetch upstream InsightFace buffalo_sc.zip and extract det_500m.onnx
curl -fLsS https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip -o models/buffalo_sc.zip
python3 -c "import zipfile; zipfile.ZipFile('models/buffalo_sc.zip').extract('det_500m.onnx', 'models')"

# 2. Populate calibration_data/images/ with representative, permitted face photos

# 3. Convert in an isolated RKNN Toolkit2 2.3.2 venv (works on ARM64 Linux or x86-64 Linux)
.venv-convert/bin/python scripts/convert_scrfd_rknn.py \
  --src-onnx models/det_500m.onnx \
  --out-dir models \
  --calib-dir calibration_data/images \
  --precisions int8 fp16 \
  --target rk3588 \
  --manifest-out models/conversion_manifest.json
```

On x86-64 Linux, install the matching `x86_64` wheel from `airockchip/rknn-toolkit2` tag `v2.3.2` (`rknn-toolkit2/packages/x86_64/rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` plus `setuptools<81`) into `.venv-convert` and run the exact same command above.
