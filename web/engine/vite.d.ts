// Types of the engine's Vite plugins (vite.js, vite-ort.js), for a page's vite.config.ts.
import type { Plugin } from "vite";

/** The plugins a page built on the engine needs: the service worker's build (sw.js beside the
 * page) and the dev server's access to chunkmirage's Python. */
export function engine(): Plugin[];
/** ONNX Runtime Web's WebAssembly runtime served beside the page under `prefix` (default "ort"),
 * for a page with an onnx stage. */
export function ortRuntime(prefix?: string): Plugin;
