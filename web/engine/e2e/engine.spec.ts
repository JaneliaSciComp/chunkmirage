// The engine in a browser, no viewer: a view's python op computes its chunks in the Pyodide
// workers and the service worker serves them, as a viewer fetches them; and an apply that
// waits for JavaScript with run_sync (as a GPU call will) computes the same chunk where the
// browser has JSPI. The source is computed in the page (synthetic://mandelbulb), so only
// Pyodide comes from the network. A chunk is compared with the same chunk of the view
// without the op, byte by byte.
import { expect, test, type Page } from "@playwright/test";

const SOURCE = "synthetic://mandelbulb?shape=64,64,64&voxel_size=1&unit=nm";
const CHUNK = "0/c/1/1/1";  // one 16³ uint8 chunk, inside the fractal's edge

/** Starts the engine on the test page with a view of the source as read (raw) and one through
 * a python op of `code` (coded), and fetches the same chunk of both. */
async function chunks(page: Page, code: string): Promise<{ raw: number[]; coded: number[] }> {
  await page.goto("/page.html");
  const views = { raw: { source: SOURCE, chunk: [16, 16, 16] }, coded: { source: SOURCE, chunk: [16, 16, 16], ops: [{ op: "python", code }] } };
  const urls: Record<string, string> = await page.evaluate((v) => (window as any).serve(v), views);
  const get = async (view: string) => {
    const res = await page.evaluate((u) => (window as any).fetchBytes(u), `${urls[view]}${CHUNK}`);
    expect(res.status, `${view}: ${CHUNK}`).toBe(200);
    return res.bytes as number[];
  };
  return { raw: await get("raw"), coded: await get("coded") };
}

const banded = (raw: number[]) => raw.map((v) => Math.floor(v / 8) * 8);

test("a python op's chunk is computed in the workers and served by the service worker", async ({ page }) => {
  const { raw, coded } = await chunks(page, "def apply(block):\n    return block // 8 * 8\n");
  expect(raw).toHaveLength(16 ** 3);
  expect(new Set(raw).size).toBeGreaterThan(8);  // the chunk has detail for the op to change
  expect(coded).toEqual(banded(raw));
  // how the worker made it: its first voxel, and its Python's time, on the CPU (no GPU call)
  const timings: { view: string; level: number; at: number[]; readMs: number; computeMs: number; device: string }[] =
    await page.evaluate(() => (window as any).timings());
  const made = timings.find((t) => t.view === "coded");
  expect(made).toMatchObject({ level: 0, at: [16, 16, 16], readMs: 0, device: "cpu" });  // a computed source: nothing read
  expect(made!.computeMs).toBeGreaterThan(0);
});

test("apply waits for JavaScript with run_sync where the browser has JSPI", async ({ page }) => {
  const code = [
    "import asyncio",
    "from pyodide.ffi import run_sync, can_run_sync",
    "",
    "",
    "def apply(block):",
    "    run_sync(asyncio.sleep(0.01))  # waits for JavaScript, as a GPU call will",
    "    print('JSPI:', can_run_sync())",
    "    return block // 8 * 8",
  ].join("\n");
  const { raw, coded } = await chunks(page, code);
  expect(await page.evaluate(() => "Suspending" in WebAssembly)).toBe(true);
  expect(coded).toEqual(banded(raw));
  expect(await page.evaluate(() => (window as any).printed())).toContain("JSPI: True");
});
