// The engine's Vite plugin, the package's "./vite" export: what a page's build needs besides
// importing the engine. A page registers it in its Vite config:
//
//   import { engine } from "chunkmirage/vite";
//   export default defineConfig({ plugins: [engine()] });
//
// It does two things. It builds sw.js, the service worker the engine registers by that name
// next to the page (scope ./), from src/sw.ts: once the pages are built, and in the dev server
// each time a page asks for it. And it has chunkmirage's Python in python/, which the Pyodide
// workers (src/pyworker.ts) import as text: in this repo it copies it there from the Python
// package's src/ (python.js). ortRuntime (vite-ort.js) is exported beside it, for a page with
// an onnx stage.
//
// JavaScript, not TypeScript: Node loads a Vite config's plugins from the package as they are,
// and Node 22 runs no TypeScript. vite.d.ts types them; the engine's typecheck checks this file.
/// <reference types="node" />
import { relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { copyOne, copyPython, inRepo, SOURCE, wanted } from "./python.js";

export { ortRuntime } from "./vite-ort.js";

const SERVICE_WORKER = fileURLToPath(new URL("./src/sw.ts", import.meta.url));

/** sw.js, built from src/sw.ts on its own, into one file: written beside the built pages
 * (`outDir`), or kept in memory (no `outDir`) for the dev server. The page registers it as a
 * classic script (no `type: "module"`), and a classic script cannot import: as one more input
 * of the pages' build, the code it shares with them (urls.ts) went to a chunk of its own that
 * sw.js imported, and every page waited for a service worker that never started.
 * @param {string} root @param {string} [outDir]
 * @returns {Promise<string>} its code */
async function buildServiceWorker(root, outDir) {
  const built = await build({
    configFile: false,
    root,
    logLevel: "warn",
    build: {
      outDir: outDir ?? "dist", write: outDir !== undefined, emptyOutDir: false, copyPublicDir: false,
      target: "es2022", minify: outDir !== undefined,
      rolldownOptions: { input: SERVICE_WORKER, output: { entryFileNames: "sw.js", codeSplitting: false } },
    },
  });
  const chunks = (Array.isArray(built) ? built : [built]).flatMap((b) => ("output" in b ? b.output : []));
  const sw = chunks.find((c) => c.type === "chunk" && c.fileName === "sw.js");
  if (!sw || sw.type !== "chunk") throw new Error("the service worker build wrote no sw.js");
  if (sw.imports.length || sw.dynamicImports.length || chunks.length > 1)
    throw new Error(`sw.js must be one file, with no imports: it imports ${[...sw.imports, ...sw.dynamicImports].join(", ") || "nothing"}, and its build wrote ${chunks.map((c) => c.fileName).join(", ")}`);
  return sw.code;
}

/** sw.js for the built pages, once they are built.
 * @returns {import("vite").Plugin} */
function serviceWorker() {
  let root = ".", outDir = "dist";
  return {
    name: "chunkmirage:service-worker",
    apply: "build",
    configResolved(config) { ({ root } = config); ({ outDir } = config.build); },
    async closeBundle() { await buildServiceWorker(root, outDir); },
  };
}

/** sw.js for the dev server, beside any page that asks for it, built afresh at each request:
 * the browser asks when a page registers it and when it looks for an update, so an edit to
 * the service worker's code is picked up by the next page loaded. Vite's own modules are ES
 * modules that import, which the page's classic-script service worker cannot be.
 * @returns {import("vite").Plugin} */
function serviceWorkerDev() {
  return {
    name: "chunkmirage:service-worker-dev",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!(req.url ?? "").split("?")[0].endsWith("/sw.js")) return next();
        buildServiceWorker(server.config.root).then((code) => {
          res.setHeader("Content-Type", "text/javascript");
          res.setHeader("Cache-Control", "no-cache");
          res.end(code);
        }, next);
      });
    },
  };
}

/** chunkmirage's Python in python/, where the workers import it from (python.js): in this repo
 * copied from src/ before the build or the dev server starts, and again as a file of it
 * changes; installed from npm, the package has it already. The engine stays out of Vite's
 * dependency pre-bundling, which would leave its workers' `new URL(...)` and its
 * `import.meta.glob` of python/ undone.
 * @returns {import("vite").Plugin} */
function python() {
  return {
    name: "chunkmirage:python",
    config() {
      if (inRepo()) copyPython();
      return { optimizeDeps: { exclude: ["chunkmirage"] } };
    },
    configureServer(server) {
      if (!inRepo()) return;
      server.watcher.add(SOURCE);
      /** @param {string} file */
      const changed = (file) => {
        const path = relative(SOURCE, file).split(sep).join("/");
        if (!path.startsWith("..") && wanted(path)) copyOne(path);
      };
      for (const event of ["add", "change", "unlink"]) server.watcher.on(event, changed);
    },
  };
}

/** The plugins a page built on the engine needs.
 * @returns {import("vite").Plugin[]} */
export function engine() {
  return [serviceWorker(), serviceWorkerDev(), python()];
}
