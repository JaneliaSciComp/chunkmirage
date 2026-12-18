# Roadmap

Ordered by impact. Items move to the docs proper when they land; this page must not
describe shipped features as future work.

1. **Materialize-on-browse with a disk cache.** Opt-in, off by default. Back the cache with
   a real zarr on local or shared storage so it persists, is shared across workers, and doubles as a partially
   computed output. Add a background filler that expands outward from requested chunks: the
   viewer becomes the job scheduler. (Ordering the work by what clients ask for, and
   dropping what they stop waiting for, has shipped; see
   [caching](concepts/caching.md#order-of-work-and-requests-given-up-on). Inference ops
   would join its queues. A first piece has shipped in both engines: an explicit write of
   a dataset, or a box of it, into a store as the frontends serve it, from Python and the
   command line (`chunkmirage materialize`,
   [formats](concepts/formats.md#a-dataset-written-to-a-store-python-and-the-command-line)),
   and in the browser into a folder the visitor picks or memory, its chunks computed in the
   background behind the viewer's
   ([formats](concepts/formats.md#a-region-written-to-a-store-browser-engine)). The server's
   cache has a folder kept between runs and shared between machines, and `chunkmirage
   work` fills it around what is browsed
   ([caching](concepts/caching.md#a-folder-kept-between-runs-and-shared-between-machines)).
   Still to do: that folder as a zarr a viewer can open, and the same in the browser
   engine.)
2. **Lazy-compute story for non-viewer clients.** Demonstrate dask/tensorstore reading a
   served pipeline and running downstream analysis with no intermediate written. (The
   read itself is shown in [getting started](getting-started.md#read-the-result-from-python-instead-of-a-viewer);
   the analysis on top of it is what remains.)
3. **DAG pipelines, multi-source ops.** Named stages with fan-out (one model, many
   post-processors) and a `Combine` op taking another pipeline as input. Unlocks masking,
   the difference of any two sources (two models' outputs, two conditions), registration
   overlays. (Two pieces have shipped: `stack://` serves images on one grid as channels and
   an op such as `contacts` consumes them, and `dataset://` reads another served dataset
   in-process through its stage cache, an edit upstream rebuilding what reads it, so passes
   of a computation chain without writing anything to disk between them; see
   [formats](concepts/formats.md#stack-sources-several-images-as-one-arrays-channels) and
   [dataset sources](concepts/formats.md#dataset-sources-another-dataset-of-the-server-in-process).
   Named stages within one pipeline, fan-out and a `Combine` op remain.)
   With it, structured sources:
   a pipeline's source as a JSON object as well as a URL, such as
   `{"register": {"moving": ..., "fixed": ..., "affine": [...]}}`, typed by the same schema
   (`chunkmirage schema`) so nested sources and long parameters need no escaping and the
   browser engine, an MCP server or an agent build specs instead of strings. The URL
   schemes (`register://`, `scene://`, ...) stay as shorthand for the command line and
   links; `register://` becomes a two-input node rather than a source.
4. **More registration inputs, live landmarks, fusion.** Readers for bigstream/EASI-FISH
   (`affine.mat` plus a deform zarr), BigWarp landmarks and ANTs/ITK fields into the same
   transform model; landmark pairs drawn in Neuroglancer, fitted to a thin-plate spline and
   served live; several scene images fused into one volume (for example through
   multiview-stitcher). Resampling through OME-Zarr 0.6 transformations has shipped as
   [`scene://` sources](concepts/formats.md#scene-sources-ome-zarr-06-transformations), and
   tiles stitched by interest points and fused as read as
   [`stitch://` sources](concepts/formats.md#stitch-sources-tiles-stitched-by-interest-points-and-ransac)
   (BigStitcher projects of OME-Zarr tiles; other loaders, multi-view registration and
   saving the result back to the project are still to do).
5. **Adaptive caching.** Measure stage compute time at runtime and cache automatically when
   it exceeds a threshold, removing the manual `cache` flag.
6. **MCP surface.** `list_ops`, `set_pipeline`, `try` (a spec on one block: its shape,
   dtype, value range and time, or the traceback), `neuroglancer_link`. Off by default,
   local only. (The REST API, `/api/events` stream, control page and python-neuroglancer
   viewer it would wrap already exist; see [Interactivity](concepts/interactivity.md). Ops
   from source need no tool of their own: the
   [`python` op](reference/ops.md#your-own-python-the-python-op) carries its code in the
   spec.)
7. **Deployment hardening.** Shared-cache multi-worker mode. (`--https` with an
   auto-generated self-signed certificate, and `--token` on `/api/*`, have shipped; see the
   [CLI reference](reference/cli.md).)
8. **Own-hosted Neuroglancer with a service worker.** The zero-install browser demo with
   WebGPU ops and ONNX Runtime Web inference, sharing the JSON pipeline spec with the
   Python server. See [FAQ](faq.md#does-this-work-with-neuroglancer-demoappspotcom) for why
   it cannot target the hosted appspot viewer. A first piece exists: `web/`, TypeScript
   whose types are generated from chunkmirage's JSON Schema (`chunkmirage schema`), fits
   `register://`'s deformable registration on the viewer's GPU, reading OME-Zarr straight
   from its URLs (see the [design notes](design.md#client-side-browser-roadmap)), and
   serves the registered volume to Neuroglancer through a service worker, computed by web
   workers. The docs site hosts it with its own Neuroglancer build, and a gallery of demos
   whose pipelines run chunkmirage's own ops in the page through Pyodide (see
   [Demos](demos.md)). A page of another project builds on the engine, which loads Python
   only for the views that need it (see the
   [design notes](design.md#another-page-on-the-engine)). What remains, in order:
    * Cards built from the schema: a form for each card's parameters, so a visitor edits the
      pipeline as the control page edits a server's.
    * Ops on the GPU. The pointwise and filter ops as WebGPU compute shaders, each with a
      parity test against Python on seeded synthetic data; `synthetic://` in TypeScript (a
      hash of world coordinates, exact at every scale) for the same reason. (Through
      Pyodide, `synthetic://`, `label` and the rest already run in the page, and the
      fractal is a computed pyramid 2^28 voxels across that costs nothing.) The same volume
      served as N5 and precomputed by the service worker, beside its zarr v2 and v3.
    * A layer of how well `refine` has fitted each block (its correlation before and
      after), in both engines. (Where any dataset's stage has computed, the full-resolution
      result or a coarse preview, is served by
      [`coverage://`](concepts/formats.md#coverage-sources-what-the-cache-holds-of-a-dataset)
      in Python.)
    * User code on the GPU. Array functions exported to ONNX run in both engines (ONNX
      Runtime and ONNX Runtime Web). (The CPU tier has shipped: the
      [`python` op](reference/ops.md#your-own-python-the-python-op) runs in the page
      through Pyodide and natively in Python, where a server takes it through the REST
      API only with `--allow-code`; the demos' chat asks a model for it. In the browser,
      an ONNX Runtime Web stage runs a model on WebGPU as one stage of a view a page
      computes in stages, with the model's output kept while its postprocessing changes;
      see the [design notes](design.md#another-page-on-the-engine). Python's ONNX Runtime
      op is still to do.)
    * A CI job that diffs the page's chunks against Python's, so the engines cannot drift.
      (CI runs the engine headless already, with Playwright, on a page of its own: a
      `python` op's chunk, served by the service worker, against the same chunk without
      the op, an `apply` that waits for JavaScript with `run_sync`, and the WebGPU filters
      of `chunkmirage.gpu` against scipy, on SwiftShader, a WebGPU adapter in software.) Whether the page's WebGPU shaders can also serve Python
      (wgpu-py), as one implementation of the solver for both, is still to be measured
      against PyTorch.
9. **Stages on the GPU.** Heavy work gains on a GPU (block matching, models, large
    kernels); cheap ops do not: a chunk is read and encoded on the CPU, so an op moved on
    its own would copy its block there and back for work that takes as long as the copies.
    So a stage would move its block to the device once, run its ops there and move it back
    once. Ops get a numpy or CuPy array and use that array's library (`chunkmirage.gpu`'s
    `array_module` and `ndimage`; `cupyx.scipy.ndimage` takes `scipy.ndimage`'s calls, which
    most ops make), saying which they support (as `packages` says what they import); the
    rest run on the CPU, with
    `slots` bounding the calls as now. The rest of the core's own computation (`downsample`,
    the overlap blend) is written the same way, and contrib's ops move over heaviest first
    (`register://` already solves on a GPU). (The resampler of `warp://` and `scene://` has
    moved: `serve --device`, see
    [formats](concepts/formats.md#warp-sources-an-image-through-a-displacement-field). In
    the browser, a `python` op's `apply` can put its block on the GPU and filter it there
    with `gpu.to_device` and `gpu.ndimage`; see
    [ops](reference/ops.md#your-own-python-the-python-op). Only the separable filters have
    shaders so far.)

## Untapped potential

* **Every zarr reader is a client.** dask, xarray, tensorstore, napari, Fiji and
  cellmap-analyze can open a served pipeline as a lazy array, making the server a general
  lazy compute node with a shared cache.
* **Derived datasets as specs.** A pipeline spec is a few hundred bytes; publishing a
  derived view of a public dataset costs no storage, and stateless chunks could run
  serverless.
* **Invalidation when outside state changes.** An op's `cache_token` and a dataset refresh
  give a stage new keys when the files or weights it depends on change, and viewers refetch
  ([caching](concepts/caching.md#state-outside-the-parameters)). Loops built on it, such as
  annotating, fine-tuning and serving the new model, belong to the applications that use
  chunkmirage (cellmap-flow's, for models), not to chunkmirage.
* **Claude in the loop.** With Neuroglancer's screenshot endpoint plus the REST API, an
  agent can render, look, adjust and repeat.
