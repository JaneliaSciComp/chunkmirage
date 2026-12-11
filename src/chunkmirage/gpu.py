"""The resampler on a GPU, through CuPy: ``warp://`` and ``scene://`` push every output voxel
through a chain of affines and sampled displacement fields and interpolate the image there,
which on the CPU is most of a registration's live view (sampling the fields above all).
With a device set (``set_device``, ``serve --device``) that code runs as it is with CuPy for
numpy and ``cupyx.scipy.ndimage`` for ``scipy.ndimage``, whose calls are the same: the
points, each field's window and the image's window on the device, in single precision, so
values agree with the CPU's to within a grey level and the cache keys are the same. Only
chains of affines and sampled fields move; a slab whose chain has anything else (a swirl,
an inverse estimated numerically, coordinates read from a field) is resampled on the CPU.

The functions here let one piece of code take either kind of array: ``array_module`` and
``ndimage`` give the libraries for an array, ``host`` brings one back as numpy. A python op's
``apply`` uses them too: ``to_device`` puts a block on the GPU this process computes on, a
WebGPU array in the browser engine (``chunkmirage.webgpu``), so the same code runs in the
page, on a server with CuPy and on the CPU.
"""

from __future__ import annotations

import socket
import sys
import warnings
import zlib
from types import ModuleType
from typing import Any

import numpy as np

_device: int | None = None  # the CUDA device the resampler runs on; None: numpy and scipy


def set_device(device: str) -> None:
    """Where the resampler runs: ``cpu`` (numpy and scipy, the default), ``cuda`` or
    ``cuda:N`` (CuPy on that GPU), or ``auto`` (the first GPU if CuPy sees one and can run
    on it, else the CPU, with a warning when there is a GPU it cannot use). A GPU is tried
    here, with a kernel and a matrix product, so one CuPy cannot run on fails now, not as
    an error on every chunk."""
    global _device
    if device == "cpu":
        _device = None
        return
    try:
        import cupy
    except ImportError as e:
        if device == "auto":
            _device = None
            return
        raise ValueError(f"device {device!r} needs CuPy (the cupy extra)") from e
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if device == "auto":
        why = _unusable(cupy, 0) if count else None
        if why:
            warnings.warn(f"device 'auto': resampling on the CPU, {why}", stacklevel=2)
        _device = 0 if count and not why else None
        return
    n = 0 if device == "cuda" else int(device[5:]) if device.startswith("cuda:") and device[5:].isdigit() else None
    if n is None:
        raise ValueError(f"device {device!r}: expected cpu, auto, cuda or cuda:N")
    if n >= count:
        raise ValueError(f"device {device!r}: CuPy sees {count} GPU(s)")
    if why := _unusable(cupy, n):
        raise ValueError(f"device {device!r}: {why}")
    _device = n


def _unusable(cupy: ModuleType, n: int) -> str | None:
    """Why CuPy cannot resample on GPU ``n``, or None if it can: it compiles a kernel the
    first time it runs one, which needs the CUDA headers, and multiplies matrices with
    cuBLAS; the cupy extra (``cupy-cuda12x[ctk]``) installs both. The probe kernel's source
    names this machine and environment, so one compiled elsewhere (CuPy's kernel cache in a
    home directory shared between machines) cannot stand in for compiling it here."""
    here = zlib.crc32(f"{socket.gethostname()}|{sys.prefix}".encode())
    try:
        with cupy.cuda.Device(n):
            probe = cupy.ElementwiseKernel("float32 x", "float32 y", f"y = x + {here}.0f", "chunkmirage_probe")
            x = probe(cupy.arange(4, dtype=cupy.float32).reshape(2, 2))
            float((x @ x).sum())
    except Exception as e:  # any failure: the GPU cannot be used from here
        return (
            f"CuPy cannot run on GPU {n} ({type(e).__name__}: {e}); install chunkmirage[cupy] "
            "(cupy-cuda12x[ctk], the CUDA headers and libraries with it) or set CUDA_PATH to a "
            "CUDA toolkit"
        )
    return None


def device() -> int | None:
    """The CUDA device the resampler runs on, or None for the CPU."""
    return _device


def _on_device(a: Any) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def _on_webgpu(a: Any) -> bool:
    return type(a).__module__ == "chunkmirage.webgpu"


_NDIMAGE: dict[type, Any] = {}  # scipy.ndimage's calls for array types beside numpy's and CuPy's


def register_ndimage(array_type: type, namespace: Any) -> None:
    """``namespace`` is what ``ndimage`` gives for arrays of ``array_type``: the part of
    ``scipy.ndimage`` a device has, with the same calls (``chunkmirage_contrib.webgpu``
    registers the browser engine's WebGPU filters this way, so the core imports none)."""
    _NDIMAGE[array_type] = namespace


def to_device(a: Any) -> Any:
    """``a`` as float32 on the GPU this process computes on, for ``ndimage`` and ``host``:
    a WebGPU array in the browser engine, where the browser has WebGPU and JSPI; a CuPy
    array on the device a server was given (``set_device``, ``serve --device``); else a
    numpy array, on the CPU. Code written with these three calls runs on all of them.
    float32 everywhere, the CPU too: an integer above 2**24 (a large label) loses precision."""
    if _on_webgpu(a):
        return a
    if _on_device(a) and a.dtype == np.float32:
        a.device.use()  # as below: an array already there, from another thread, is filtered there too
        return a
    if sys.platform == "emscripten":
        from chunkmirage import webgpu

        if webgpu.available():
            return webgpu.WebGPUArray.from_numpy(host(a))
    elif _device is not None:
        import cupy

        # the server's device, current for the rest of this thread's work: the filters and
        # arithmetic after this call run there too, not on device 0
        cupy.cuda.Device(_device).use()
        return cupy.asarray(a, dtype=cupy.float32)
    return np.asarray(host(a), dtype=np.float32)


def array_module(a: Any) -> ModuleType:
    """numpy for a numpy array (or anything else), CuPy for a CuPy one."""
    if _on_device(a):
        import cupy

        return cupy
    return np


def ndimage(xp: Any) -> Any:
    """``scipy.ndimage`` for numpy, ``cupyx.scipy.ndimage`` for CuPy: the same calls, for an
    array module or for an array. For another kind of array, the part of ``scipy.ndimage``
    registered for its type (``register_ndimage``): a WebGPU array's filters."""
    if not isinstance(xp, ModuleType):
        if type(xp) in _NDIMAGE:
            return _NDIMAGE[type(xp)]
        if _on_webgpu(xp):
            raise RuntimeError("no filters are registered for WebGPU arrays: import chunkmirage_contrib.webgpu")
        xp = array_module(xp)
    if xp is np:
        import scipy.ndimage

        return scipy.ndimage
    import cupyx.scipy.ndimage

    return cupyx.scipy.ndimage


def host(a: Any) -> np.ndarray:
    """``a`` as a numpy array, copied from the device if it is there (a CuPy array, or a
    WebGPU array, whose copy waits for the GPU)."""
    return a.get() if _on_device(a) or _on_webgpu(a) else np.asarray(a)
