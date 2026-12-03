#!/usr/bin/env python3
"""Export a cleanly shaped static SCRFD-500M ONNX model (e.g. 640x384 or 480x288) from dynamic det_500m.onnx."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import shape_inference

STRIDE_OUTPUTS = {
    "443": (8, 1),
    "446": (8, 4),
    "449": (8, 10),
    "468": (16, 1),
    "471": (16, 4),
    "474": (16, 10),
    "493": (32, 1),
    "496": (32, 4),
    "499": (32, 10),
}


def export_static_shape(src_path: Path, dst_path: Path, width: int, height: int) -> None:
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Width ({width}) and height ({height}) must be divisible by 32.")

    model = onnx.load(str(src_path))
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    dims[0].dim_value = 1
    dims[1].dim_value = 3
    dims[2].dim_value = int(height)
    dims[3].dim_value = int(width)

    del model.graph.value_info[:]
    for out in model.graph.output:
        if out.name not in STRIDE_OUTPUTS:
            raise ValueError(f"Unexpected SCRFD output name {out.name!r}")
        stride, channels = STRIDE_OUTPUTS[out.name]
        anchors = (height // stride) * (width // stride) * 2
        del out.type.tensor_type.shape.dim[:]
        d0 = out.type.tensor_type.shape.dim.add()
        d0.dim_value = anchors
        d1 = out.type.tensor_type.shape.dim.add()
        d1.dim_value = channels

    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))


def main() -> int:
    p = argparse.ArgumentParser(description="Export static-shape SCRFD-500M ONNX from dynamic det_500m.onnx.")
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--width", required=True, type=int)
    p.add_argument("--height", required=True, type=int)
    args = p.parse_args()
    export_static_shape(args.src, args.dst, args.width, args.height)
    print(f"Exported {args.dst} ({args.width}x{args.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
