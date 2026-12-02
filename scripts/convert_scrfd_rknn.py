#!/usr/bin/env python3
"""Reproducible SCRFD-500M fixed-640x640 ONNX export and RKNN (INT8 & FP16) converter.

Designed to run in a dedicated RKNN Toolkit2 2.3.2 conversion environment on either
ARM64 Linux (e.g. Orange Pi 5 Pro) or x86-64 Linux, keeping the runtime venv untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrfd_edge.preprocess import DEFAULT_INPUT_SIZE, NORM_MEAN, NORM_STD, preprocess_image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_fixed_640_onnx(src_onnx: Path, dst_onnx: Path, input_size: tuple[int, int] = DEFAULT_INPUT_SIZE) -> Path:
    """Freeze dynamic spatial dimensions in InsightFace det_500m.onnx to [1, 3, 640, 640]."""
    import onnx

    model = onnx.load(str(src_onnx))
    if not model.graph.input:
        raise RuntimeError(f"ONNX model has no graph inputs: {src_onnx}")

    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    if len(dims) != 4:
        raise RuntimeError(f"Expected 4D NCHW input, got {len(dims)}D")

    in_w, in_h = input_size
    fixed_shape = [1, 3, in_h, in_w]
    for dim_proto, val in zip(dims, fixed_shape):
        dim_proto.ClearField("dim_param")
        dim_proto.dim_value = int(val)

    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:
        print(f"[warn] onnx.shape_inference warning (continuing with fixed input dims): {exc}")

    onnx.checker.check_model(model)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def prepare_calibration_dataset(
    calib_dir: Path,
    work_dir: Path,
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> tuple[Path, list[str]]:
    """Letterbox all calibration images to 640x640 RGB-compatible BGR PNGs and write dataset.txt."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    sources = sorted(p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not sources:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")

    prep_dir = work_dir / "calib_640x640"
    prep_dir.mkdir(parents=True, exist_ok=True)
    dataset_txt = work_dir / "calibration_dataset.txt"

    entries: list[str] = []
    source_names: list[str] = []
    for img_path in sources:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read calibration image: {img_path}")
        rgb_u8, _, _ = preprocess_image(bgr, input_size=input_size)
        # RKNN's cv2.imread loader reads BGR and swaps to RGB internally via color order,
        # so write BGR PNG matching the letterboxed canvas.
        canvas_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        out_png = prep_dir / f"{img_path.stem}_640x640.png"
        cv2.imwrite(str(out_png), canvas_bgr)
        entries.append(str(out_png.resolve()))
        source_names.append(img_path.name)

    dataset_txt.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return dataset_txt, source_names


def build_rknn(
    fixed_onnx: Path,
    output_rknn: Path,
    precision: str,
    target_platform: str = "rk3588",
    dataset_txt: Path | None = None,
    opt_level: int = 3,
) -> dict:
    """Export a single RKNN build (INT8 or FP16) from the fixed 640x640 ONNX model."""
    from rknn.api import RKNN

    if precision not in ("int8", "fp16"):
        raise ValueError(f"precision must be 'int8' or 'fp16', got {precision!r}")
    if precision == "int8" and dataset_txt is None:
        raise ValueError("INT8 conversion requires a calibration dataset.txt")

    rknn = RKNN(verbose=False)
    try:
        cfg_kwargs = {
            "mean_values": [[NORM_MEAN, NORM_MEAN, NORM_MEAN]],
            "std_values": [[NORM_STD, NORM_STD, NORM_STD]],
            "target_platform": target_platform,
            "optimization_level": opt_level,
        }
        if precision == "int8":
            cfg_kwargs["quantized_dtype"] = "asymmetric_quantized-8"
            cfg_kwargs["quantized_algorithm"] = "normal"
            cfg_kwargs["quantized_method"] = "channel"
        else:
            cfg_kwargs["float_dtype"] = "float16"

        ret = rknn.config(**cfg_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed (ret={ret})")

        ret = rknn.load_onnx(
            model=str(fixed_onnx),
            inputs=["input.1"],
            input_size_list=[[1, 3, DEFAULT_INPUT_SIZE[1], DEFAULT_INPUT_SIZE[0]]],
        )
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed (ret={ret})")

        if precision == "int8":
            ret = rknn.build(do_quantization=True, dataset=str(dataset_txt))
        else:
            ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"rknn.build({precision}) failed (ret={ret})")

        output_rknn.parent.mkdir(parents=True, exist_ok=True)
        ret = rknn.export_rknn(str(output_rknn))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed (ret={ret})")

        return {
            "precision": precision,
            "output_path": str(output_rknn),
            "size_bytes": output_rknn.stat().st_size,
            "sha256": sha256_file(output_rknn),
            "config": cfg_kwargs,
        }
    finally:
        rknn.release()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze SCRFD-500M ONNX to 640x640 and export RK3588 INT8 + FP16 RKNN builds."
    )
    parser.add_argument("--src-onnx", required=True, type=Path, help="Source InsightFace det_500m.onnx")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for fixed ONNX and RKNN outputs")
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory of representative permitted calibration images (required for INT8)",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["int8", "fp16"],
        choices=("int8", "fp16"),
        help="Which RKNN precisions to export (default: int8 fp16)",
    )
    parser.add_argument("--target", default="rk3588", help="Rockchip target platform (default: rk3588)")
    parser.add_argument("--opt-level", type=int, default=3, help="RKNN optimization_level (default: 3)")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional JSON manifest path")
    args = parser.parse_args()

    fixed_onnx = args.out_dir / "scrfd_500m_bnkps_640x640.onnx"
    export_fixed_640_onnx(args.src_onnx, fixed_onnx, DEFAULT_INPUT_SIZE)

    dataset_txt = None
    calib_files: list[str] = []
    if "int8" in args.precisions:
        if args.calib_dir is None:
            parser.error("--calib-dir is required when exporting INT8")
        dataset_txt, calib_files = prepare_calibration_dataset(args.calib_dir, args.out_dir / "_calib_work")

    manifest = {
        "source_onnx": str(args.src_onnx),
        "source_onnx_sha256": sha256_file(args.src_onnx),
        "fixed_640_onnx": str(fixed_onnx),
        "fixed_640_onnx_sha256": sha256_file(fixed_onnx),
        "input_size_wh": list(DEFAULT_INPUT_SIZE),
        "calibration_images": calib_files,
        "builds": {},
    }

    for prec in args.precisions:
        out_rknn = args.out_dir / f"scrfd_500m_bnkps_{prec}_{args.target}.rknn"
        print(f"=== Exporting SCRFD-500M {prec.upper()} for {args.target} -> {out_rknn} ===")
        manifest["builds"][prec] = build_rknn(
            fixed_onnx=fixed_onnx,
            output_rknn=out_rknn,
            precision=prec,
            target_platform=args.target,
            dataset_txt=dataset_txt if prec == "int8" else None,
            opt_level=args.opt_level,
        )

    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
