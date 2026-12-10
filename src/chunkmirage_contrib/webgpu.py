"""``scipy.ndimage``'s filters for arrays on the GPU in the browser engine
(``chunkmirage.webgpu``), as WebGPU shaders written in advance: what ``gpu.ndimage(a)``
gives for such an array, so a python op's ``apply`` reads as code for CuPy does::

    a = gpu.to_device(block)              # on the GPU, or numpy where there is none
    a = gpu.ndimage(a).gaussian_filter(a, sigma)
    return gpu.host(a)                    # back as numpy, waiting for the GPU

The calls take scipy's arguments and give its results to within float32 rounding (the
browser test checks every edge mode against scipy); each returns a new array on the GPU.
There are only the separable filters for now: ``correlate1d``, ``gaussian_filter1d``,
``gaussian_filter`` (order 0), ``uniform_filter1d`` and ``uniform_filter``. A WebGPU array
takes nothing else, no arithmetic and no other filter: for those, bring it back with
``gpu.host`` and use numpy and ``scipy.ndimage`` (another filter's name says so). The
shader is ``web/engine/src/contrib/correlate.ts``.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from chunkmirage import gpu
from chunkmirage.webgpu import WebGPUArray, bridge

# scipy's names for the same edges, for a filter (scipy.ndimage._ni_support)
_ALIASES = {"grid-mirror": "reflect", "grid-wrap": "wrap", "grid-constant": "constant"}
MODES = ("reflect", "mirror", "nearest", "wrap", "constant")


def _mode(mode: str) -> str:
    mode = _ALIASES.get(mode, mode)
    if mode not in MODES:
        raise ValueError(f"no edge mode {mode!r}: {', '.join(MODES)}")
    return mode


def _axes(a: WebGPUArray, axes: Any) -> list[int]:
    axes = range(a.ndim) if axes is None else [axes] if np.isscalar(axes) else axes
    return [int(x) % a.ndim for x in axes]


def _per_axis(value: Any, n: int) -> list[Any]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        return [value] * n
    if len(value) != n:
        raise ValueError(f"{len(value)} values for {n} axes")
    return list(value)


def gaussian_weights(sigma: float, truncate: float = 4.0, radius: int | None = None) -> np.ndarray:
    """scipy's 1-D Gaussian of order 0 (``_gaussian_kernel1d``): radius int(truncate·sigma + 0.5)
    unless given, summing to 1."""
    r = int(truncate * float(sigma) + 0.5) if radius is None else int(radius)
    x = np.arange(-r, r + 1, dtype=np.float64)
    phi = np.exp(-0.5 / float(sigma) ** 2 * x**2)
    return phi / phi.sum()


def correlate1d(input: WebGPUArray, weights: Any, axis: int = -1, output: None = None,
                mode: str = "reflect", cval: float = 0.0, origin: int = 0) -> WebGPUArray:
    """``scipy.ndimage.correlate1d``: a new array on the GPU."""
    from pyodide.ffi import to_js  # type: ignore[import-not-found]

    if output is not None:
        raise ValueError("a WebGPU filter returns a new array: no output")
    w = np.asarray(weights, dtype=np.float64).ravel()
    if not len(w) or not -(len(w) // 2) <= origin <= (len(w) - 1) // 2:  # scipy's check
        raise ValueError(f"origin {origin} is out of the {len(w)} weights")
    axis = int(axis) % input.ndim
    out = bridge().run("correlate1d", input.id, to_js(list(input.shape)), axis, to_js(w.astype(np.float32).tolist()),
                       len(w) // 2 + int(origin), _mode(mode), float(cval))
    return WebGPUArray(out, input.shape)


def gaussian_filter1d(input: WebGPUArray, sigma: float, axis: int = -1, order: int = 0, output: None = None,
                      mode: str = "reflect", cval: float = 0.0, truncate: float = 4.0, *,
                      radius: int | None = None) -> WebGPUArray:
    """``scipy.ndimage.gaussian_filter1d``, order 0."""
    if order != 0:
        raise ValueError("a WebGPU Gaussian has order 0 only: gpu.host(a) and scipy for its derivatives")
    return correlate1d(input, gaussian_weights(sigma, truncate, radius)[::-1], axis, output, mode, cval)


def gaussian_filter(input: WebGPUArray, sigma: Any, order: Any = 0, output: None = None, mode: Any = "reflect",
                    cval: float = 0.0, truncate: float = 4.0, *, radius: Any = None, axes: Any = None) -> WebGPUArray:
    """``scipy.ndimage.gaussian_filter``, order 0: one pass along each axis (the axes with a
    sigma above 1e-15, as scipy skips the others)."""
    ax = _axes(input, axes)
    n = len(ax)
    passes = zip(ax, _per_axis(sigma, n), _per_axis(order, n), _per_axis(mode, n), _per_axis(radius, n))
    out = input
    for axis, s, o, m, r in passes:
        if float(s) > 1e-15:
            out = gaussian_filter1d(out, s, axis, o, None, m, cval, truncate, radius=r)
    return out if out is not input else WebGPUArray.from_numpy(gpu.host(input))  # a new array, as scipy's


def uniform_filter1d(input: WebGPUArray, size: int, axis: int = -1, output: None = None,
                     mode: str = "reflect", cval: float = 0.0, origin: int = 0) -> WebGPUArray:
    """``scipy.ndimage.uniform_filter1d``: the mean over ``size`` values."""
    if size < 1:
        raise ValueError("size must be at least 1")
    return correlate1d(input, np.full(int(size), 1.0 / size), axis, output, mode, cval, origin)


def uniform_filter(input: WebGPUArray, size: Any = 3, output: None = None, mode: Any = "reflect",
                   cval: float = 0.0, origin: Any = 0, *, axes: Any = None) -> WebGPUArray:
    """``scipy.ndimage.uniform_filter``: one pass along each axis whose size is above 1."""
    ax = _axes(input, axes)
    n = len(ax)
    out = input
    for axis, s, m, o in zip(ax, _per_axis(size, n), _per_axis(mode, n), _per_axis(origin, n)):
        if int(s) > 1:
            out = uniform_filter1d(out, int(s), axis, None, m, cval, o)
    return out if out is not input else WebGPUArray.from_numpy(gpu.host(input))


class _Filters(SimpleNamespace):
    """The filters WebGPU arrays have; any other name says what to do instead."""

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"WebGPU arrays have no filter {name}, only {', '.join(vars(self))}: bring the array "
                             f"back with gpu.host(a) and use scipy.ndimage.{name}")


ndimage = _Filters(correlate1d=correlate1d, gaussian_filter1d=gaussian_filter1d, gaussian_filter=gaussian_filter,
                          uniform_filter1d=uniform_filter1d, uniform_filter=uniform_filter)
gpu.register_ndimage(WebGPUArray, ndimage)
