"""Arrays on the GPU in the browser engine, through WebGPU: what ``chunkmirage.gpu.to_device``
gives there. The worker's JavaScript holds the GPU device and the buffers
(``web/engine/src/webgpu.ts``, registered in Pyodide as the module ``chunkmirage_webgpu``);
an array here is a buffer's number and its shape, float32 in C order. Its data stays on the
GPU from call to call until ``get`` (``gpu.host``) copies it back, which waits for the GPU
with ``pyodide.ffi.run_sync``, so WebGPU is used only where the browser has JSPI too:
``available`` says whether both are there. What computes on these arrays, a filter's shader,
is in ``chunkmirage_contrib.webgpu``; this module only moves the data.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def bridge() -> Any:
    """The worker's JavaScript: the device and the buffers."""
    import chunkmirage_webgpu  # type: ignore[import-not-found]  # registered by the worker

    return chunkmirage_webgpu


def wait(awaitable: Any) -> Any:
    """``awaitable``'s result, waited for as a synchronous call is (JSPI)."""
    from pyodide.ffi import run_sync  # type: ignore[import-not-found]

    return run_sync(awaitable)


def available() -> bool:
    """Whether arrays can go to the GPU here: the browser has JSPI, this call can wait (its
    Python was called with callPromising), and the worker has a WebGPU device, or opens one
    now: the first time, and again after the browser lost the last one (if it cannot, the
    code runs on the CPU)."""
    try:
        from pyodide.ffi import can_run_sync  # type: ignore[import-not-found]
    except ImportError:  # not in the browser engine
        return False
    if not can_run_sync():
        return False
    b = bridge()
    return bool(b.opened()) or bool(wait(b.ready()))


class WebGPUArray:
    """An array on the GPU: float32, C order, a buffer the worker's JavaScript holds."""

    __slots__ = ("id", "shape")
    dtype = np.dtype(np.float32)

    def __init__(self, id: int, shape: tuple[int, ...]) -> None:
        self.id = int(id)
        self.shape = tuple(int(s) for s in shape)

    @classmethod
    def from_numpy(cls, a: Any) -> WebGPUArray:
        """``a``, as float32, copied to the GPU."""
        a = np.ascontiguousarray(a, dtype=np.float32)
        return cls(bridge().upload(a), a.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def get(self) -> np.ndarray:
        """The array copied back as numpy (CuPy's name for it), once the GPU has computed it."""
        out = np.empty(self.shape, np.float32)
        wait(bridge().download(self.id, out))
        return out

    def __del__(self) -> None:
        try:
            bridge().release(self.id)
        except Exception:  # noqa: BLE001 - the worker or its device is gone: nothing to free
            pass

    def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise TypeError("a WebGPU array is on the GPU: gpu.host(a) brings it back as numpy")

    def __repr__(self) -> str:
        return f"WebGPUArray(shape={self.shape}, dtype=float32)"
