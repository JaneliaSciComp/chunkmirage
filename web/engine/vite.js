// The engine's Vite plugin, the package's "./vite" export: what a page's build needs besides
// importing the engine. A page registers it in its Vite config:
//
//   import { engine } from "chunkmirage-web/vite";
//   export default defineConfig({ plugins: [engine()] });
//
// It does two things. It builds sw.js, the service worker the engine registers by that name
// next to the page (scope ./), from src/sw.ts once the pages are built. And it lets the dev
// server read chunkmirage's Python, which the Pyodide workers (src/pyworker.ts) import as text
// from the Python package's src/, outside the page's project. ortRuntime (vite-ort.js) is
// exported beside it, for a page with an onnx stage.
//
// JavaScript, not TypeScript: Node loads a Vite config's plugins from the package as they are,
// and Node 22 runs no TypeScript. vite.d.ts types them; the engine's typecheck checks this file.
/// <reference types="node" />
import { fileURLToPath } from "node:url";
import { build, searchForWorkspaceRoot } from "vite";

export { ortRuntime } from "./vite-ort.js";

const SERVICE_WORKER = fileURLToPath(new URL("./src/sw.ts", import.meta.url));
const PYTHON = fileURLToPath(new URL("../../src", import.meta.url));

/** sw.js, built on its own once the pages are, into one file. The page registers it as a
 * classic script (no `type: "module"`), and a classic script cannot import: as one more input
 * of the pages' build, the code it shares with them (urls.ts) went to a chunk of its own that
 * sw.js imported, and every page waited for a service worker that never started.
 * @returns {import("vite").Plugin} */
function serviceWorker() {
  let root = ".", outDir = "dist";
  return {
    name: "chunkmirage:service-worker",
    apply: "build",
    configResolved(config) { ({ root } = config); ({ outDir } = config.build); },
    async closeBundle() {
      const built = await build({
        configFile: false,
        root,
        logLevel: "warn",
        build: {
          outDir, emptyOutDir: false, copyPublicDir: false, target: "es2022",
          rolldownOptions: { input: SERVICE_WORKER, output: { entryFileNames: "sw.js", codeSplitting: false } },
        },
      });
      const chunks = (Array.isArray(built) ? built : [built]).flatMap((b) => ("output" in b ? b.output : []));
      const sw = chunks.find((c) => c.type === "chunk" && c.fileName === "sw.js");
      if (!sw || sw.type !== "chunk") throw new Error("the service worker build wrote no sw.js");
      if (sw.imports.length || sw.dynamicImports.length || chunks.length > 1)
        throw new Error(`sw.js must be one file, with no imports: it imports ${[...sw.imports, ...sw.dynamicImports].join(", ") || "nothing"}, and its build wrote ${chunks.map((c) => c.fileName).join(", ")}`);
    },
  };
}

/** The dev server may read the page's workspace (the engine with it) and chunkmirage's Python.
 * @returns {import("vite").Plugin} */
function python() {
  return {
    name: "chunkmirage:python",
    apply: "serve",
    config: (config) => ({ server: { fs: { allow: [searchForWorkspaceRoot(config.root ?? process.cwd()), PYTHON] } } }),
  };
}

/** The plugins a page built on the engine needs.
 * @returns {import("vite").Plugin[]} */
export function engine() {
  return [serviceWorker(), python()];
}
