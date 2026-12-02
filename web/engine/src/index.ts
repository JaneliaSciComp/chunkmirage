// The browser engine's public interface, the package's "." export: what a page built on the
// engine imports (the viewer in ../viewer, and any other project's page). A page imports from
// "chunkmirage-web" and its other exports (package.json) only, never a file of src/ by its
// path, so the engine's files can change without breaking a page; viewer/test/boundary.test.ts
// holds the viewer to that. A page's build also needs the engine's Vite plugin
// ("chunkmirage-web/vite"), which builds the service worker and serves the workers' Python.
export * from "./engine";
export { Cancelled, Claim, Queue, queue } from "./demand";
export { asReals, fetchStore, image, leadIndex, nearestLevel, openImage, percentiles, prod, readLevel, RegionReader, TYPED } from "./ome";
export type { Axis, Image, ImageLevel, Numbers, Reals, Settable, TypedCtor } from "./ome";
export type * from "./types";
export type * from "./generated/chunkmirage";
