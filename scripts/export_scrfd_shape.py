#!/usr/bin/env python3
"""Export a cleanly shaped static SCRFD ONNX model (500M / 2.5G / 10G) for any (width, height) divisible by 32."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

STRIDE_OUTPUTS_500M = {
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


def _infer_output_layout(src_path: Path, model: onnx.ModelProto, width: int, height: int) -> dict[str, tuple[int, int]]:
    """Determine (anchors, channels) for every 9-head SCRFD output tensor at (width, height)."""
    out_names = [o.name for o in model.graph.output]
    if set(out_names) == set(STRIDE_OUTPUTS_500M.keys()):
        return {
            name: ((height // stride) * (width // stride) * 2, channels)
            for name, (stride, channels) in STRIDE_OUTPUTS_500M.items()
        }

    # General path for SCRFD 2.5G / 10G / other landmark-capable SCRFD exports:
    # Run one zero-input pass in ONNX Runtime at (height, width) to read exact output shapes.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, int(height), int(width)), dtype=np.float32)
    outs = sess.run(None, {inp_name: dummy})
    expected_anchors = {((height // s) * (width // s) * 2) for s in (8, 16, 32)}
    layout: dict[str, tuple[int, int]] = {}
    for meta, arr in zip(sess.get_outputs(), outs):
        shape = tuple(int(d) for d in arr.shape)
        if len(shape) == 3 and shape[0] == 1:
            shape = (shape[1], shape[2])
        if len(shape) != 2 or shape[0] not in expected_anchors or shape[1] not in (1, 4, 10):
            raise ValueError(
                f"Unexpected SCRFD output {meta.name!r} shape {arr.shape} for {width}x{height} "
                f"(expected anchors in {sorted(expected_anchors)} and channels in (1, 4, 10))."
            )
        layout[meta.name] = shape
    if len(layout) != 9:
        raise ValueError(f"Expected 9 landmark-capable SCRFD outputs, got {len(layout)}.")
    return layout


def export_static_shape(src_path: Path, dst_path: Path, width: int, height: int) -> None:
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Width ({width}) and height ({height}) must be divisible by 32.")

    model = onnx.load(str(src_path))
    layout = _infer_output_layout(src_path, model, width, height)

    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    dims[0].ClearField("dim_param")
    dims[0].dim_value = 1
    dims[1].ClearField("dim_param")
    dims[1].dim_value = 3
    dims[2].ClearField("dim_param")
    dims[2].dim_value = int(height)
    dims[3].ClearField("dim_param")
    dims[3].dim_value = int(width)

    del model.graph.value_info[:]
    for out in model.graph.output:
        if out.name not in layout:
            raise ValueError(f"Unexpected SCRFD output name {out.name!r}")
        anchors, channels = layout[out.name]
        del out.type.tensor_type.shape.dim[:]
        d0 = out.type.tensor_type.shape.dim.add()
        d0.dim_value = int(anchors)
        d1 = out.type.tensor_type.shape.dim.add()
        d1.dim_value = int(channels)

    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))


def main() -> int:
    p = argparse.ArgumentParser(description="Export static-shape SCRFD ONNX (500M / 2.5G / 10G).")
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
