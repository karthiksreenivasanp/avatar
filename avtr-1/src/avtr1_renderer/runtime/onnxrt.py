# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""ONNX Runtime implementation of the ``InferenceEngine`` protocol.

Supports NVIDIA CUDA with IOBinding as well as Apple Silicon (CoreML / MPS / CPU).
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from avtr1_renderer.utils.device import get_device

_ORT_TYPE_TO_TORCH: dict[str, torch.dtype] = {
    "tensor(float)": torch.float32,
    "tensor(float16)": torch.float16,
    "tensor(double)": torch.float64,
    "tensor(int8)": torch.int8,
    "tensor(uint8)": torch.uint8,
    "tensor(int16)": torch.int16,
    "tensor(int32)": torch.int32,
    "tensor(int64)": torch.int64,
    "tensor(bool)": torch.bool,
}

_TORCH_TO_NUMPY: dict[torch.dtype, type] = {
    torch.float32: np.float32,
    torch.float16: np.float16,
    torch.float64: np.float64,
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.bool: np.bool_,
}


def _ort_to_torch_dtype(ort_type: str) -> torch.dtype:
    try:
        return _ORT_TYPE_TO_TORCH[ort_type]
    except KeyError as e:
        raise ValueError(f"Unsupported ORT element type: {ort_type!r}") from e


def _torch_to_numpy_dtype(dtype: torch.dtype) -> Any:
    try:
        return _TORCH_TO_NUMPY[dtype]
    except KeyError as e:
        raise ValueError(f"Unsupported torch dtype: {dtype}") from e


def _static_shape(shape: list[Any]) -> tuple[int, ...] | None:
    return tuple(shape) if all(isinstance(d, int) for d in shape) else None


class OnnxRTEngine[InputT, OutputT]:
    """Run an ONNX model on torch tensors (CUDA, Apple Silicon MPS, or CPU)."""

    def __init__(
        self,
        session: ort.InferenceSession,
        input_cls: type[InputT],
        output_cls: type[OutputT],
        ep_stream: torch.cuda.Stream | None = None,
        device: torch.device | None = None,
    ) -> None:
        assert is_dataclass(input_cls), "input_cls must be a dataclass"
        assert is_dataclass(output_cls), "output_cls must be a dataclass"

        self.session = session
        self.input_cls = input_cls
        self.output_cls = output_cls
        self._device = device or get_device()
        self._is_cuda = self._device.type == "cuda"
        self._ep_stream = ep_stream
        self._input_names = [f.name for f in fields(input_cls)]
        self._output_names = [f.name for f in fields(output_cls)]

        sess_inputs = {n.name: n for n in session.get_inputs()}
        sess_outputs = {n.name: n for n in session.get_outputs()}

        assert set(self._input_names) == set(sess_inputs), (
            f"Input dataclass fields {self._input_names} do not match "
            f"session inputs {list(sess_inputs)}"
        )
        assert set(self._output_names) == set(sess_outputs), (
            f"Output dataclass fields {self._output_names} do not match "
            f"session outputs {list(sess_outputs)}"
        )

        self._input_numpy_dtypes: dict[str, Any] = {
            name: _torch_to_numpy_dtype(_ort_to_torch_dtype(sess_inputs[name].type))
            for name in self._input_names
        }
        self._output_torch_dtypes: dict[str, torch.dtype] = {
            name: _ort_to_torch_dtype(sess_outputs[name].type) for name in self._output_names
        }
        self._output_numpy_dtypes: dict[str, Any] = {
            name: _torch_to_numpy_dtype(self._output_torch_dtypes[name])
            for name in self._output_names
        }
        self._output_static_shapes: dict[str, tuple[int, ...] | None] = {
            name: _static_shape(sess_outputs[name].shape) for name in self._output_names
        }

    @classmethod
    def from_file(
        cls,
        onnx_file: str,
        input_cls: type[InputT],
        output_cls: type[OutputT],
        device_id: int = 0,
    ) -> OnnxRTEngine[InputT, OutputT]:
        device = get_device()
        if device.type == "cuda":
            ep_stream = torch.cuda.current_stream(device=device_id)
            cuda_options: dict[str, Any] = {
                "device_id": device_id,
                "user_compute_stream": str(ep_stream.cuda_stream),
            }
            session = ort.InferenceSession(
                onnx_file,
                providers=[("CUDAExecutionProvider", cuda_options)],
            )
            return cls(session, input_cls, output_cls, ep_stream=ep_stream, device=device)
        else:
            available = ort.get_available_providers()
            providers = []
            if "CoreMLExecutionProvider" in available:
                providers.append("CoreMLExecutionProvider")
            providers.append("CPUExecutionProvider")
            session = ort.InferenceSession(onnx_file, providers=providers)
            return cls(session, input_cls, output_cls, ep_stream=None, device=device)

    def allocate_outputs(self, shapes: dict[str, tuple[int, ...]] | None = None) -> OutputT:
        provided = shapes or {}
        out_kwargs: dict[str, torch.Tensor] = {}
        for name in self._output_names:
            shape = provided.get(name) or self._output_static_shapes[name]
            if shape is None:
                raise ValueError(
                    f"Output {name!r} has a dynamic shape; pass it via "
                    f"`shapes={{ {name!r}: ... }}` or supply `out=...` to `__call__`"
                )
            out_kwargs[name] = torch.empty(
                shape, dtype=self._output_torch_dtypes[name], device=self._device
            )
        return self.output_cls(**out_kwargs)

    def _validate_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        expected_dtypes: dict[str, torch.dtype] | None = None,
    ) -> None:
        for name, tensor in tensors.items():
            if self._is_cuda:
                assert tensor.is_cuda, f"{name!r}: must be a CUDA tensor, got {tensor.device}"
            assert tensor.is_contiguous(), f"{name!r}: must be contiguous"
            if expected_dtypes is not None:
                expected = expected_dtypes[name]
                assert tensor.dtype == expected, (
                    f"{name!r}: expected dtype {expected}, got {tensor.dtype}"
                )

    def __call__(self, inputs: InputT, out: OutputT | None = None) -> OutputT:
        in_dict = {name: getattr(inputs, name) for name in self._input_names}
        self._validate_tensors(in_dict)

        if not self._is_cuda:
            # Fallback for MPS / Apple Silicon / CPU
            feed = {}
            for name, tensor in in_dict.items():
                arr = tensor.detach().cpu().numpy()
                target_dtype = self._input_numpy_dtypes[name]
                if arr.dtype != target_dtype:
                    arr = arr.astype(target_dtype)
                feed[name] = arr

            raw_outputs = self.session.run(self._output_names, feed)
            if out is None:
                out_kwargs = {
                    name: torch.from_numpy(arr).to(self._device)
                    for name, arr in zip(self._output_names, raw_outputs)
                }
                return self.output_cls(**out_kwargs)
            else:
                for name, arr in zip(self._output_names, raw_outputs):
                    target_tensor = getattr(out, name)
                    target_tensor.copy_(torch.from_numpy(arr).to(self._device))
                return out

        # CUDA fast path with IOBinding
        if out is None:
            out = self.allocate_outputs()
        else:
            self._validate_tensors(
                {name: getattr(out, name) for name in self._output_names},
                expected_dtypes=self._output_torch_dtypes,
            )

        binding = self.session.io_binding()
        for name, tensor in in_dict.items():
            binding.bind_input(
                name=name,
                device_type="cuda",
                device_id=tensor.device.index,
                element_type=self._input_numpy_dtypes[name],
                shape=tuple(tensor.shape),
                buffer_ptr=tensor.data_ptr(),
            )
        for name in self._output_names:
            tensor = getattr(out, name)
            binding.bind_output(
                name=name,
                device_type="cuda",
                device_id=tensor.device.index,
                element_type=self._output_numpy_dtypes[name],
                shape=tuple(tensor.shape),
                buffer_ptr=tensor.data_ptr(),
            )

        ep_stream = self._ep_stream
        caller_stream = torch.cuda.current_stream()
        cross_stream = caller_stream.cuda_stream != ep_stream.cuda_stream

        if cross_stream:
            ev_in = torch.cuda.Event()
            ev_in.record(caller_stream)
            ep_stream.wait_event(ev_in)

        self.session.run_with_iobinding(binding)

        if cross_stream:
            ev_out = torch.cuda.Event()
            ev_out.record(ep_stream)
            caller_stream.wait_event(ev_out)

        return out


__all__ = ["OnnxRTEngine"]
