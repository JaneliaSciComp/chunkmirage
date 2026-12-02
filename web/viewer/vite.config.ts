// The pages (the gallery index.html, register.html, pipeline.html, map.html, stitch.html,
// track.html), their workers and the service worker, built for any path:
// the docs site serves it under /chunkmirage/browser/. The engine's plugin builds the service
// worker (sw.js next to the page, the name the engine registers; in the dev server too) and
// gives the Pyodide workers chunkmirage's Python.
// `vite` and `vite preview` relay the Neuroglancer client from appspot under /ng/, as serve.py does;
// the deployed site carries its own build there instead.
import { defineConfig } from "vite";
import { engine } from "chunkmirage/vite";

const NEUROGLANCER = "https://neuroglancer-demo.appspot.com";
const ng = { "/ng": { target: NEUROGLANCER, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/ng/, "") } };

export default defineConfig({
  base: "./",
  plugins: [engine()],
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1000,  // the zstd and blosc codecs (WebAssembly), loaded only for images that use them
    rolldownOptions: {
      input: { index: "index.html", register: "register.html", pipeline: "pipeline.html", map: "map.html", stitch: "stitch.html", track: "track.html" },
      output: { entryFileNames: "assets/[name]-[hash].js" },
    },
  },
  worker: { format: "es" },
  server: { proxy: ng },
  preview: { proxy: ng },
});
