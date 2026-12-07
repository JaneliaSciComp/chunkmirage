// pycall.ts on Pyodide itself, in Node (npm test runs Node with --experimental-wasm-jspi): a
// Python function waits for a JavaScript promise with run_sync when called with JSPI, as a
// python op's apply waits for the GPU; a plain call of it fails as a rejection; and Turns
// keeps a second call's Python out of the first's while the first waits. Pyodide is the
// version the workers load (pyworker.ts's PYODIDE), so a new Pyodide that changes
// callPromising, still experimental in 0.28, fails here.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadPyodide } from "pyodide";
import { callPython, hasJspi, Turns, type PyCallable } from "../src/pycall.ts";

const skip = hasJspi() ? false : "needs JSPI: run Node with --experimental-wasm-jspi";

test("the dev dependency is the Pyodide the workers load", () => {
  const worker = readFileSync(new URL("../src/pyworker.ts", import.meta.url), "utf8");
  const cdn = /pyodide\/v([\d.]+)\/full/.exec(worker)?.[1];
  const npm = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")).devDependencies.pyodide;
  assert.equal(npm, cdn);
});

test("Python waits for a JavaScript promise with run_sync, and two calls take turns", { skip }, async () => {
  const py = await loadPyodide();
  const events: string[] = [];
  py.registerJsModule("later", {
    // a promise that resolves after `ms`, as the GPU's readback does
    double: (x: number, ms: number) => new Promise((resolve) => setTimeout(() => resolve(x * 2), ms)),
    note: (text: string) => { events.push(text); },
  });
  py.runPython(`
from pyodide.ffi import run_sync
import later

def apply(x, ms):
    later.note(f"start {x}")
    y = run_sync(later.double(x, ms))
    later.note(f"end {x}")
    return y
`);
  const apply = py.globals.get("apply") as PyCallable;
  assert.equal(await callPython<number>(apply, [21, 5]), 42);

  // without JSPI's callPromising, run_sync cannot wait: the call rejects, it does not throw
  await assert.rejects(callPython(apply, [1, 5], false), /callPromising|stack switch/);

  // the first call waits longest, yet the second's Python starts only after it ends
  events.length = 0;
  const turns = new Turns();
  const results = await Promise.all([
    turns.run(() => callPython<number>(apply, [1, 40])),
    turns.run(() => callPython<number>(apply, [2, 1])),
  ]);
  assert.deepEqual(results, [2, 4]);
  assert.deepEqual(events, ["start 1", "end 1", "start 2", "end 2"]);
});

test("a job that fails does not stop the turns after it", async () => {
  const turns = new Turns();
  const failed = turns.run(() => { throw new Error("no"); });
  const next = turns.run(() => "yes");
  await assert.rejects(failed, /no/);
  assert.equal(await next, "yes");
});
