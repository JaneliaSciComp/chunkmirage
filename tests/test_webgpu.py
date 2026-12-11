"""``chunkmirage.gpu``'s calls for a python op, off the browser: ``to_device`` gives a float32
numpy array where there is no GPU, ``ndimage`` takes an array as it takes a module, and a
WebGPU array's filters are the ones contrib registers. The shaders themselves are checked
against scipy in a browser (``web/engine/e2e/gpu.spec.ts``)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.ndimage

from chunkmirage import gpu
from chunkmirage.ops import op_from_spec
from chunkmirage.webgpu import WebGPUArray, available


@pytest.fixture
def downloads(monkeypatch):
    """WebGPU arrays whose copy back gives 2, without a browser."""
    monkeypatch.setattr(WebGPUArray, "get", lambda self: np.full(self.shape, 2, np.float32))


def test_a_webgpu_array_is_not_taken_for_numpy():
    with pytest.raises(TypeError, match="gpu.host"):
        np.asarray(WebGPUArray(1, (4,)))


def test_ndimage_takes_an_array_as_it_takes_a_module():
    assert gpu.ndimage(np.zeros(3)) is gpu.ndimage(np) is scipy.ndimage


def test_ndimage_of_another_array_is_what_was_registered_for_its_type(monkeypatch):
    a = WebGPUArray(1, (2, 3))
    monkeypatch.setattr(gpu, "_NDIMAGE", {})
    with pytest.raises(RuntimeError, match="chunkmirage_contrib.webgpu"):
        gpu.ndimage(a)
    filters = SimpleNamespace()
    gpu.register_ndimage(WebGPUArray, filters)
    assert gpu.ndimage(a) is filters


def test_host_copies_a_webgpu_array_back(downloads):
    np.testing.assert_array_equal(gpu.host(WebGPUArray(1, (2, 3))), np.full((2, 3), 2))


@pytest.fixture
def cpu(monkeypatch):
    """No GPU for this process, as on a server started without --device."""
    monkeypatch.setattr(gpu, "_device", None)


def test_to_device_without_a_gpu_is_float32_numpy(cpu):
    a = gpu.to_device(np.arange(6, dtype=np.uint8).reshape(2, 3))
    assert type(a) is np.ndarray and a.dtype == np.float32
    assert np.array_equal(gpu.host(a), np.arange(6).reshape(2, 3))
    assert not available()  # not in the browser engine
    b = WebGPUArray(1, (2,))
    assert gpu.to_device(b) is b


def test_a_python_op_runs_gpu_code_on_the_cpu(cpu):
    code = (
        "from chunkmirage import gpu\n"
        "def apply(block):\n"
        "    a = gpu.to_device(block)\n"
        "    return gpu.ndimage(a).gaussian_filter(a, 1.0)\n"
    )
    block = np.random.default_rng(0).random((8, 8, 8)).astype(np.float32)
    out = op_from_spec({"op": "python", "code": code}).apply(block)
    np.testing.assert_allclose(out, scipy.ndimage.gaussian_filter(block, 1.0), rtol=1e-6)


def test_a_python_op_may_return_an_array_on_the_gpu(downloads):
    code = "from chunkmirage.webgpu import WebGPUArray\ndef apply(block):\n    return WebGPUArray(1, block.shape)\n"
    out = op_from_spec({"op": "python", "code": code}).apply(np.zeros((2, 2, 2), np.uint8))
    assert out.dtype == np.uint8 and (out == 2).all()


def test_contrib_registers_the_webgpu_filters():
    from chunkmirage_contrib import webgpu

    filters = gpu.ndimage(WebGPUArray(1, (2,)))
    assert filters is webgpu.ndimage
    with pytest.raises(AttributeError, match=r"no filter median_filter.*gpu.host\(a\).*scipy.ndimage.median_filter"):
        filters.median_filter  # noqa: B018 - the lookup is what raises


@pytest.mark.parametrize(("sigma", "truncate", "radius"), [(0.5, 4.0, None), (1.7, 4.0, None), (3.0, 2.5, None), (2.0, 4.0, 3)])
def test_gaussian_weights_are_scipys(sigma, truncate, radius):
    from chunkmirage_contrib.webgpu import gaussian_weights

    r = int(truncate * sigma + 0.5) if radius is None else radius
    impulse = np.zeros(2 * r + 1)
    impulse[r] = 1  # filtered, one voxel gives the weights (reversed, and a Gaussian is symmetric)
    scipys = scipy.ndimage.gaussian_filter1d(impulse, sigma, truncate=truncate, radius=radius, mode="constant")
    np.testing.assert_allclose(gaussian_weights(sigma, truncate, radius), scipys, rtol=1e-12)


def test_a_python_op_runs_on_a_servers_cuda_device(monkeypatch):
    cupy = pytest.importorskip("cupy")
    try:
        devices = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        devices = 0
    if not devices:
        pytest.skip("no CUDA device")
    device = devices - 1  # the last: with two or more, a call left on device 0 warns, and fails here
    monkeypatch.setattr(gpu, "_device", device)
    code = (
        "from chunkmirage import gpu\n"
        "def apply(block):\n"
        "    a = gpu.to_device(block)\n"
        "    nd = gpu.ndimage(a)\n"
        "    return nd.uniform_filter(nd.gaussian_filter(a, 1.5), 3)  # left on the GPU\n"
    )
    block = (np.random.default_rng(0).random((16, 16, 16)) * 255).astype(np.uint8)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # CuPy warns when it reaches an array on another device
            out = op_from_spec({"op": "python", "code": "#output float32\n" + code}).apply(block)
        assert cupy.cuda.Device().id == device
    finally:
        cupy.cuda.Device(0).use()
    ref = scipy.ndimage.uniform_filter(scipy.ndimage.gaussian_filter(block.astype(np.float32), 1.5), 3)
    assert type(out) is np.ndarray and out.dtype == np.float32
    np.testing.assert_allclose(out, ref, atol=1e-3)


def test_an_array_already_on_the_device_makes_it_current(monkeypatch):
    cupy = pytest.importorskip("cupy")
    try:
        devices = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        devices = 0
    if not devices:
        pytest.skip("no CUDA device")
    device = devices - 1
    monkeypatch.setattr(gpu, "_device", device)
    block = np.random.default_rng(0).random((16, 16, 16)).astype(np.float32)
    with cupy.cuda.Device(device):
        there = cupy.asarray(block)  # as a stage on another thread leaves it
    try:
        cupy.cuda.Device(0).use()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a = gpu.to_device(there)
            out = gpu.host(gpu.ndimage(a).gaussian_filter(a, 1.5))
        assert a is there and cupy.cuda.Device().id == device
    finally:
        cupy.cuda.Device(0).use()
    np.testing.assert_allclose(out, scipy.ndimage.gaussian_filter(block, 1.5), atol=1e-4)
