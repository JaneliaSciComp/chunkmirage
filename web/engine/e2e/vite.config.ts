// The page the browser tests open (e2e/page.html), served as a page built on the engine is:
// the engine's Vite plugins build its service worker and give its workers the Python.
import { defineConfig } from "vite";
import { engine } from "../vite.js";

export default defineConfig({
  root: import.meta.dirname,
  plugins: [engine()],
  worker: { format: "es" },
});
