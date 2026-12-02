"""Inference backends for SCRFD-500M: ONNX Runtime (CPU reference) and RKNNLite (RK3588 NPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class SCRFDBackend(Protocol):
    """Minimal protocol implemented by ONNX CPU and RKNN NPU backends."""

    precision: str
    backend_name: str

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        ...

    def close(self) -> None:
        ...


@dataclass
class BackendMetadata:
    backend_name: str
    precision: str
    model_path: str
    runtime_version: str | None = None
    driver_version: str | None = None


class OnnxCpuBackend:
    """CPU reference backend using onnxruntime CPUExecutionProvider."""

    def __init__(self, model_path: str | Path) -> None:
        import onnxruntime as ort

        self.model_path = str(Path(model_path).resolve())
        self.precision = "onnx"
        self.backend_name = "onnxruntime-cpu"
        self._session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self.metadata = BackendMetadata(
            backend_name=self.backend_name,
            precision=self.precision,
            model_path=self.model_path,
            runtime_version=ort.__version__,
        )

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        outputs = self._session.run(None, {self._input_name: nchw_float32})
        return [np.asarray(o, dtype=np.float32) for o in outputs]

    def close(self) -> None:
        self._session = None


class RknnNpuBackend:
    """RK3588 NPU backend using rknn-toolkit-lite2 (INT8 or FP16 compiled RKNN)."""

    CORE_MASKS = {
        "auto": "NPU_CORE_AUTO",
        "0": "NPU_CORE_0",
        "1": "NPU_CORE_1",
        "2": "NPU_CORE_2",
        "0_1": "NPU_CORE_0_1",
        "0_1_2": "NPU_CORE_0_1_2",
        "all": "NPU_CORE_ALL",
    }

    def __init__(
        self,
        model_path: str | Path,
        precision: str,
        core_mask: str = "0",
    ) -> None:
        if precision not in ("int8", "fp16"):
            raise ValueError(f"RKNN backend precision must be 'int8' or 'fp16', got {precision!r}.")
        if core_mask not in self.CORE_MASKS:
            raise ValueError(f"Unsupported core_mask {core_mask!r}; choose from {sorted(self.CORE_MASKS)}.")

        from rknnlite.api import RKNNLite

        self.model_path = str(Path(model_path).resolve())
        self.precision = precision
        self.backend_name = f"rknn-npu-{precision}"
        self._rknn = RKNNLite(verbose=False)

        ret = self._rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"RKNNLite.load_rknn failed (ret={ret}) for {self.model_path}")

        mask_val = getattr(RKNNLite, self.CORE_MASKS[core_mask])
        ret = self._rknn.init_runtime(core_mask=mask_val)
        if ret != 0:
            self._rknn.release()
            raise RuntimeError(f"RKNNLite.init_runtime(core_mask={core_mask}) failed (ret={ret})")

        api_ver = None
        drv_ver = None
        try:
            sdk_text = self._rknn.get_sdk_version() or ""
            for line in sdk_text.splitlines():
                line = line.strip()
                if line.startswith("API:"):
                    api_ver = line.split("API:", 1)[1].strip()
                elif line.startswith("DRV:"):
                    drv_ver = line.split("DRV:", 1)[1].strip()
        except Exception:
            pass

        self.metadata = BackendMetadata(
            backend_name=self.backend_name,
            precision=self.precision,
            model_path=self.model_path,
            runtime_version=api_ver,
            driver_version=drv_ver,
        )

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        inp = np.expand_dims(rgb_uint8, axis=0)
        outputs = self._rknn.inference(inputs=[inp], data_format=["nhwc"])
        if outputs is None:
            raise RuntimeError("RKNNLite.inference returned None.")
        return [np.asarray(o, dtype=np.float32) for o in outputs]

    def close(self) -> None:
        if self._rknn is not None:
            self._rknn.release()
            self._rknn = None


def create_backend(
    precision: str,
    model_path: str | Path,
    core_mask: str = "0",
) -> OnnxCpuBackend | RknnNpuBackend:
    """Factory creating the requested SCRFD inference backend."""
    p = precision.lower()
    if p == "onnx":
        return OnnxCpuBackend(model_path=model_path)
    if p in ("int8", "fp16"):
        return RknnNpuBackend(model_path=model_path, precision=p, core_mask=core_mask)
    raise ValueError(f"Unsupported precision {precision!r}. Choose from 'int8', 'fp16', 'onnx'.")
