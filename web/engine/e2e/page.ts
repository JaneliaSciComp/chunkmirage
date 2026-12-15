// The test page: the engine alone, no viewer. `serve(views)` starts the engine with the
// views a test gives; `fetchBytes(path)` fetches what the service worker serves for one of
// them, as a viewer would; `printed()` is what their Python printed, and `timings()` how the
// workers made their chunks.
import { Engine, type PipelineView } from "../src/index.ts";

const engine = new Engine(() => {});
const state = document.getElementById("state")!;

Object.assign(window, {
  async serve(views: Record<string, PipelineView>) {
    await engine.start(views, (s) => { state.textContent = s; }, { workers: 1 });
    return Object.fromEntries(Object.keys(views).map((v) => [v, engine.url(v)]));
  },
  async fetchBytes(url: string) {
    const res = await fetch(url);
    return { status: res.status, type: res.headers.get("content-type"), bytes: Array.from(new Uint8Array(await res.arrayBuffer())) };
  },
  printed: () => engine.printed.map((p) => p.print),
  timings: () => engine.timings,
});
