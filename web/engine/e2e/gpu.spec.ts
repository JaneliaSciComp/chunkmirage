// chunkmirage.gpu in a browser: a python op's apply puts an array on the GPU (gpu.to_device),
// filters it with gpu.ndimage (chunkmirage_contrib.webgpu's shaders) and brings it back
// (gpu.host), and each result is compared with scipy's on the same array, for every edge mode,
// every axis, odd and even windows and their origins. The project "webgpu" runs Chromium with
// SwiftShader, a WebGPU adapter in software, so the shaders run where there is no GPU (CI);
// the project "chromium" has no WebGPU, so the same calls run on the CPU, as numpy and scipy.
// Then the worker's device is lost, as the browser loses one, and the next to_device opens a
// new one: the worker goes on with the GPU, not with an error on every chunk.
import { expect, test } from "@playwright/test";

const CODE = `
import numpy as np
from scipy import ndimage as ndi
from chunkmirage import gpu, webgpu

MODES = ("reflect", "mirror", "nearest", "wrap", "constant")


def apply(block):
    rng = np.random.default_rng(0)
    x = rng.random((6, 7, 9), dtype=np.float32)
    a = gpu.to_device(x)
    print("array:", type(a).__name__)
    nd = gpu.ndimage(a)
    def check(name, ours, scipys):
        print(f"diff {name}: {np.abs(gpu.host(ours) - scipys).max():.3g}")
    for mode in MODES:
        for axis in range(3):
            for n, origin in ((1, 0), (4, -2), (4, 1), (5, 2), (19, -3)):  # 19: longer than every axis
                w = rng.random(n)
                check(f"correlate1d {mode} axis {axis} n {n} origin {origin}",
                      nd.correlate1d(a, w, axis, mode=mode, cval=0.5, origin=origin),
                      ndi.correlate1d(x, w, axis, mode=mode, cval=0.5, origin=origin))
        check(f"gaussian_filter {mode}", nd.gaussian_filter(a, (1.5, 0, 0.7), mode=mode, cval=0.5),
              ndi.gaussian_filter(x, (1.5, 0, 0.7), mode=mode, cval=0.5))
        check(f"uniform_filter {mode}", nd.uniform_filter(a, (3, 4, 1), mode=mode, cval=0.5),
              ndi.uniform_filter(x, (3, 4, 1), mode=mode, cval=0.5))
    check("gaussian_filter, a mode per axis", nd.gaussian_filter(a, 2.0, mode=("wrap", "nearest", "grid-mirror")),
          ndi.gaussian_filter(x, 2.0, mode=("wrap", "nearest", "grid-mirror")))
    b = nd.gaussian_filter(nd.gaussian_filter(a, 1.0), 1.0)  # two calls, the array on the GPU between them
    check("gaussian_filter twice", b, ndi.gaussian_filter(ndi.gaussian_filter(x, 1.0), 1.0))
    if type(a).__name__ == "WebGPUArray":
        webgpu.wait(webgpu.bridge().lose())  # the browser loses the device
        print("a device after the loss:", bool(webgpu.bridge().opened()))
    c = gpu.to_device(x)
    print("array after a loss:", type(c).__name__)
    check("gaussian_filter after a loss", gpu.ndimage(c).gaussian_filter(c, 1.0), ndi.gaussian_filter(x, 1.0))
    return nd.gaussian_filter(gpu.to_device(block), 0.0)  # apply may return an array on the GPU
`;

test("gpu.ndimage on gpu.to_device's array gives scipy's results", async ({ page }, info) => {
  await page.goto("/page.html");
  const source = "synthetic://blobs?shape=16,16,16&voxel_size=1&unit=nm";
  const views = { raw: { source, chunk: [16, 16, 16] }, coded: { source, chunk: [16, 16, 16], ops: [{ op: "python", code: CODE }] } };
  const urls: Record<string, string> = await page.evaluate((v) => (window as any).serve(v), views);
  const get = async (view: string) => {
    const res = await page.evaluate((u) => (window as any).fetchBytes(u), `${urls[view]}0/c/0/0/0`);
    expect(res.status, view).toBe(200);
    return res.bytes as number[];
  };
  expect(await get("coded")).toEqual(await get("raw"));
  const printed: string[] = await page.evaluate(() => (window as any).printed());
  const gpu = info.project.name === "webgpu";
  expect(printed).toContain(`array: ${gpu ? "WebGPUArray" : "ndarray"}`);
  if (gpu) expect(printed).toContain("a device after the loss: False");
  expect(printed).toContain(`array after a loss: ${gpu ? "WebGPUArray" : "ndarray"}`);
  const diffs = printed.filter((p) => p.startsWith("diff "));
  expect(diffs).toHaveLength(5 * (3 * 5 + 2) + 3);
  // the chunk's timing says where its Python ran
  const timings: { view: string; device: string }[] = await page.evaluate(() => (window as any).timings());
  expect(timings.find((t) => t.view === "coded")?.device).toBe(gpu ? "webgpu" : "cpu");
  for (const d of diffs) expect(Number(d.slice(d.lastIndexOf(" ") + 1)), d).toBeLessThan(gpu ? 1e-5 : 1e-6);
});
