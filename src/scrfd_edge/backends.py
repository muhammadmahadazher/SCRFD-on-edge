"""Inference backends for SCRFD-500M: ONNX Runtime (CPU), RKNNLite (RK3588 NPU), and ncnn Vulkan (Mali GPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Protocol

import numpy as np


_VULKAN_LOCK = threading.Lock()
_VULKAN_REFCOUNT = 0


def _acquire_vulkan_instance(ncnn_mod: object) -> None:
    global _VULKAN_REFCOUNT
    with _VULKAN_LOCK:
        if _VULKAN_REFCOUNT == 0:
            ncnn_mod.create_gpu_instance()
        _VULKAN_REFCOUNT += 1


def _release_vulkan_instance(ncnn_mod: object) -> None:
    global _VULKAN_REFCOUNT
    with _VULKAN_LOCK:
        if _VULKAN_REFCOUNT > 0:
            _VULKAN_REFCOUNT -= 1
            if _VULKAN_REFCOUNT == 0:
                ncnn_mod.destroy_gpu_instance()


class SCRFDBackend(Protocol):
    """Minimal protocol implemented by ONNX CPU, RKNN NPU, and ncnn Vulkan backends."""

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

    def __init__(
        self,
        model_path: str | Path,
        intra_op_num_threads: int | None = None,
        allow_spinning: bool | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = str(Path(model_path).resolve())
        self.precision = "onnx"
        self.backend_name = "onnxruntime-cpu"
        self.needs_rgb_uint8 = False
        sess_opts = ort.SessionOptions()
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
            sess_opts.inter_op_num_threads = 1
        if allow_spinning is not None:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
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


class NcnnVulkanBackend:
    """Mali GPU backend using Vulkan-enabled ncnn on PanVK (explicitly excludes llvmpipe CPU)."""

    OUT_NAMES = tuple(f"out{i}" for i in range(9))
    VULKAN_DEVICE_TYPE_CPU = 3

    def __init__(
        self,
        param_path: str | Path,
        bin_path: str | Path | None = None,
        precision: str = "fp16",
        device_substring: str | None = "Mali-G610",
    ) -> None:
        p = precision.lower()
        if p not in ("fp16", "fp32"):
            raise ValueError(f"NcnnVulkanBackend precision must be 'fp16' or 'fp32', got {precision!r}.")

        import ncnn

        param_file = Path(param_path).resolve()
        bin_file = Path(bin_path).resolve() if bin_path is not None else param_file.with_suffix(".bin")
        if not param_file.is_file():
            raise FileNotFoundError(f"ncnn param file not found: {param_file}")
        if not bin_file.is_file():
            raise FileNotFoundError(f"ncnn bin file not found: {bin_file}")
        if not hasattr(ncnn, "get_gpu_count"):
            raise RuntimeError("Installed ncnn package was built without Vulkan support.")

        self._ncnn = ncnn
        self._net = None
        self._closed = False
        self._lock = threading.Lock()
        _acquire_vulkan_instance(ncnn)
        try:
            gpu_idx = self._select_gpu(ncnn, device_substring)
            net = ncnn.Net()
            use_fp16 = p == "fp16"
            net.opt.use_vulkan_compute = True
            net.opt.use_fp16_packed = use_fp16
            net.opt.use_fp16_storage = use_fp16
            net.opt.use_fp16_arithmetic = use_fp16
            if hasattr(net.opt, "use_bf16_storage"):
                net.opt.use_bf16_storage = False
            net.opt.use_int8_storage = False
            net.opt.use_int8_arithmetic = False
            net.set_vulkan_device(gpu_idx)

            if net.load_param(str(param_file)) != 0:
                raise RuntimeError(f"ncnn.Net.load_param failed for {param_file}")
            if net.load_model(str(bin_file)) != 0:
                raise RuntimeError(f"ncnn.Net.load_model failed for {bin_file}")

            vk_info = net.vulkan_device().info()
            self.gpu_index = gpu_idx
            self.device_name = str(vk_info.device_name())
            self.device_type = int(vk_info.type())
            self.model_path = str(param_file)
            self.bin_path = str(bin_file)
            self.precision = p
            self.backend_name = f"ncnn-vulkan-{p}"
            self.needs_rgb_uint8 = False
            self._net = net

            layers = net.layers()
            self.total_layers = len(layers)
            self.cpu_fallback_layers = [
                (idx, layer.type, layer.name) for idx, layer in enumerate(layers) if not layer.support_vulkan
            ]
            self.metadata = BackendMetadata(
                backend_name=f"{self.backend_name} ({self.device_name})",
                precision=self.precision,
                model_path=self.model_path,
                runtime_version=getattr(ncnn, "__version__", None),
                driver_version="panvk",
            )
        except Exception:
            if self._net is not None:
                self._net.clear()
                self._net = None
            _release_vulkan_instance(ncnn)
            self._closed = True
            raise

    @classmethod
    def _select_gpu(cls, ncnn_mod: object, device_substring: str | None) -> int:
        count = int(ncnn_mod.get_gpu_count())
        if count <= 0:
            raise RuntimeError("No Vulkan GPU devices detected by ncnn.")
        candidates: list[tuple[int, str, int]] = []
        for idx in range(count):
            info = ncnn_mod.get_gpu_info(idx)
            candidates.append((idx, str(info.device_name()), int(info.type())))

        if device_substring:
            for idx, name, dtype in candidates:
                if device_substring.lower() in name.lower() and dtype != cls.VULKAN_DEVICE_TYPE_CPU:
                    return idx
        for idx, name, dtype in candidates:
            if dtype != cls.VULKAN_DEVICE_TYPE_CPU and "llvmpipe" not in name.lower():
                return idx
        raise RuntimeError(
            f"No hardware Vulkan GPU available (found only: {[f'{i}:{n}(type={t})' for i, n, t in candidates]})."
        )

    def infer_raw(self, rgb_uint8: np.ndarray, nchw_float32: np.ndarray) -> list[np.ndarray]:
        if self._net is None:
            raise RuntimeError("NcnnVulkanBackend is closed.")
        chw = np.ascontiguousarray(nchw_float32[0], dtype=np.float32)
        in_mat = self._ncnn.Mat(chw).clone()
        outs: list[np.ndarray] = []
        with self._lock:
            with self._net.create_extractor() as ex:
                ex.input("in0", in_mat)
                for name in self.OUT_NAMES:
                    ret, mat = ex.extract(name)
                    if ret != 0:
                        raise RuntimeError(f"ncnn extract({name!r}) failed (ret={ret})")
                    outs.append(np.array(mat, dtype=np.float32, copy=True))
        return outs

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            if self._net is not None:
                self._net.clear()
                self._net = None
        _release_vulkan_instance(self._ncnn)
        self._closed = True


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
) -> OnnxCpuBackend | RknnNpuBackend | NcnnVulkanBackend:
    """Factory creating the requested SCRFD inference backend."""
    p = precision.lower()
    if p == "onnx":
        return OnnxCpuBackend(model_path=model_path)
    if p in ("int8", "fp16"):
        return RknnNpuBackend(model_path=model_path, precision=p, core_mask=core_mask)
    if p == "ncnn_vulkan_fp16":
        return NcnnVulkanBackend(param_path=model_path, precision="fp16")
    if p == "ncnn_vulkan_fp32":
        return NcnnVulkanBackend(param_path=model_path, precision="fp32")
    raise ValueError(
        f"Unsupported precision {precision!r}. Choose from 'int8', 'fp16', 'onnx', "
        "'ncnn_vulkan_fp16', 'ncnn_vulkan_fp32'."
    )
