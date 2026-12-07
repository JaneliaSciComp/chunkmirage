// How a Pyodide worker calls its Python. Where the runtime has JSPI (WebAssembly's
// JavaScript Promise Integration), a call goes through Pyodide's callPromising, so the Python
// it runs can wait for a JavaScript promise with `pyodide.ffi.run_sync` as if the wait were a
// synchronous call: a python op's apply waiting for the GPU reads as code for CuPy does, and
// fused.py, the op and the server stay synchronous. Without JSPI it is a plain call, as
// before, and run_sync raises. A worker runs one Python call at a time (Turns): a call
// waiting in run_sync keeps its turn, so the next message's Python does not run in the middle
// of it, nor are its prints taken for the other chunk's.

/** Whether this runtime has JSPI, as Pyodide decides it: the API browsers ship
 * (`WebAssembly.Suspending`: Chrome and Edge 137, Firefox 153, Safari 27) or its older form
 * (`WebAssembly.Suspender`: Node 22 with --experimental-wasm-jspi). */
export const hasJspi = (): boolean => "Suspending" in WebAssembly || "Suspender" in WebAssembly;

/** A Python callable as Pyodide hands it to JavaScript. */
export interface PyCallable {
  (...args: unknown[]): unknown;
  callPromising(...args: unknown[]): Promise<unknown>;
}

/** `fn(...args)`, through callPromising where the runtime has JSPI; an error in it rejects. */
export async function callPython<T>(fn: PyCallable, args: unknown[], jspi = hasJspi()): Promise<T> {
  return (jspi ? await fn.callPromising(...args) : fn(...args)) as T;
}

/** One job at a time: each runs after every job started before it has settled. */
export class Turns {
  private last: Promise<unknown> = Promise.resolve();
  run<T>(job: () => T | Promise<T>): Promise<T> {
    const next = this.last.then(job);
    this.last = next.catch(() => undefined);
    return next;
  }
}
