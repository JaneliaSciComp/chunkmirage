// register:// in the browser, the package's "./registration" export: the affine search
// (affine.ts), the deformable solve on the GPU (solver.ts, WebGPU compute shaders), the
// blocks a solved field is refined in where it is viewed (blocks.ts), and the chunk workers
// that resample the moving image onto the fixed image's grid (../chunks.ts). The page that
// drives them (a form, the views served to Neuroglancer) is the viewer's register page.
export { affineDistance, findAffine, halve, type FoundAffine } from "./affine";
export { Blocks, normalize } from "./blocks";
export { gpu, solve, type Settings } from "./solver";

/** A chunk worker (../chunks.ts), built and served by the page's bundler beside the page:
 * the worker's URL must be written here, in the engine, for the bundler to find its file. */
export function chunkWorker(): Worker {
  return new Worker(new URL("../chunks.ts", import.meta.url), { type: "module" });
}
