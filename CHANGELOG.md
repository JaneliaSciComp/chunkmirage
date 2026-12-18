# Changelog

Notable changes per release. Versions follow the rules in
[contributing](docs/contributing.md#plugin-api-and-versioning): the plugin API is stable,
and a release that breaks it says so here.

## Unreleased

### Serving

- **Added:** `serve --cache-dir FOLDER` keeps the chunks of cached ops in a folder as well
  as in RAM: a restarted server reads them, and servers given the same folder compute each
  chunk once among them (a claim file per chunk). `--cache-dir-gb` bounds it. In Python,
  `LRUCache(disk=DiskCache(folder))`. A spec's `keep_source` keeps a dataset's source
  chunks there too, for a source that computes.
- **Added:** `chunkmirage work URL --cache-dir FOLDER` helps a server from another machine:
  it computes the chunks the server's clients ask for (`GET /api/wanted`) and those around
  them into the folder. No worker is needed, and they may start or stop at any time.
- **Added:** for sources of your own: `registry.cache.disk` (`DiskCache.compute` for an
  array made once among the processes sharing the folder, `DiskCache.remember` for any
  picklable object, such as a solve), and `MultiscaleSource(..., prepare=...)`, work an
  idle worker does ahead of any request.

### Python viewer

- **Added:** `Viewer(registry, url, computing=0.5)` shows where the server is working: an
  annotation layer named `computing` with a box on each tile of the layers shown that is
  not yet as it will be, coloured by dataset. Bright boxes are being computed, or computed
  again after a change; fainter ones wait, or are still on screen from before the change;
  with `queued=True`, the faintest are in view and not asked for yet. `Viewer.tiles_now`
  counts them per dataset, `Viewer.view_ready()` says how many of the view's tiles are
  made, and `viewer.tile_states` lists them. `ChunkedSource.computing()` gives the chunks a
  stage is computing now, and `DatasetRegistry.tiles` the chunk requests open and the digest
  each chunk was last served at. See
  [interactivity](docs/concepts/interactivity.md#seeing-where-the-server-is-working).
- **Added:** `Viewer(..., share_view=True)` puts every tile its view needs on the server's
  list of chunks wanted as soon as the view moves, so workers start on a new view whole
  rather than a few chunks at a time as the browser asks. `Viewer(..., compute_view=32)`
  has the server itself start on the view's tiles, that many at a time and the coarsest
  first, with or without workers.

## 0.1.0a9 (2026-12-16)

The browser engine is an npm package, attached to each release, for a page outside this
repo. A `python` op's `apply` can wait for JavaScript with `run_sync`, and run its filters
on the GPU in the browser (WebGPU). A page can see where each chunk ran and how long it
took, and a public store that answers 403 for a missing key opens and reads.
The plugin API does not change.

### Browser engine

- **Added:** `Engine.timings`, how the workers made the last 200 chunks: for each, the time
  to read its input, the time of its Python in the worker (without the wait for the worker),
  and whether that Python put an array on the GPU (`device`: `"webgpu"` or `"cpu"`). A page
  can show where a `python` op's code ran, and how long it took.
- **Fixed:** a store that answers 403 for a key that does not exist (S3, for a bucket whose
  objects are public and whose listing is not) opens and reads: a 403 is read as a 404 is,
  so a zarr v2 store is found after its `zarr.json` is refused and a missing chunk or block
  is the fill value, where opening failed with "Unexpected response status 403". A store
  forbidden altogether still fails at opening, with the 403 named.
- **Added:** a `python` op's `apply`, and a page's own Python, can wait for a JavaScript
  promise with `pyodide.ffi.run_sync` where the browser has JSPI (Chrome and Edge 137,
  Firefox 153, Safari 27), for a GPU's result to come back, while staying synchronous code.
  A worker still runs one message's Python at a time. The engine's tests run on Pyodide
  itself, a dev dependency at the version the workers load, in Node with JSPI.
- **Added:** `chunkmirage.gpu.to_device`, and `gpu.ndimage` for an array, so a `python`
  op's `apply` runs its filters on the GPU in the browser: `to_device` puts the block on the
  GPU (WebGPU, where the browser has JSPI too), `gpu.ndimage(a)` gives WebGPU shaders with
  `scipy.ndimage`'s calls and results (`correlate1d`, `gaussian_filter1d`,
  `gaussian_filter`, `uniform_filter1d`, `uniform_filter`), and `gpu.host` brings the result
  back. The same code uses CuPy on a server with `--device`, and numpy and scipy elsewhere.
  `apply` may return the array on the GPU. Until `gpu.host`, a WebGPU array takes these
  filters only, no arithmetic, and every device's array is float32. A worker whose GPU device
  the browser loses opens a new one, or runs on the CPU. The shaders are checked against scipy
  in headless Chromium on SwiftShader, a WebGPU adapter in software, so CI needs no GPU.
- **Changed, for a page built on the engine:** `web/` is two npm workspaces, the engine
  (`web/engine`, the npm package `chunkmirage`) and the viewer built on it (`web/viewer`,
  `chunkcast`: the gallery, the demo pages, the code panel and its chat). A page imports
  `chunkmirage` and its exports (`./registration`, `./onnx`, `./relay`, `./schema.json`)
  where it imported `web/src/engine.ts` and its neighbours by path, and adds the engine's
  Vite plugins (`plugins: [engine()]` from `chunkmirage/vite`), which build `sw.js` and
  give the Pyodide workers the Python; `ortRuntime` comes from there too (it was
  `web/vite-ort.ts`). The package holds the Python it runs (`python/`, copied from `src/`
  when it is packed, and by the plugin in this repo), so a page needs no checkout of this
  repo. The pages, their build and the deployed site are as before; a test holds the viewer
  to the package's exports, so it can move to a repo of its own. The package needs Vite 8
  (`^8.3.1`), and onnxruntime-web 1.30 (`~1.30.0`) for an ONNX stage.
- **Fixed:** the pages work in Vite's dev server (`vite` in `web/viewer`): it serves `sw.js`,
  built from `web/engine/src/sw.ts` at each request, where it had none, so the service worker
  never started and no page showed a view.
- **Added:** each GitHub release has the browser engine's npm package attached
  (`chunkmirage-<version>.tgz`), for a page to depend on by its URL, as the package is not
  on the npm registry.

## 0.1.0a8 (2026-12-04)

An op at one resolution serves its level alone by default, two fixes for servers of queued
work (memory that grew past the cache, and a server that stopped answering when several
requests wanted one chunk), bigstream's fields straight into `warp://`, a GPU CuPy cannot
use found at startup, and precomputed JPEG chunks of any image shape in the browser.
The plugin API only grows: `Claim.forget`, and `axes` on `MultiscaleSource.nearest_level`.

### Browser

- A precomputed volume whose JPEG chunks are not x wide and y × z tall reads. The format
  leaves a chunk's image any width and height with the right number of pixels, and
  `jrc_choroid-plexus-2`'s `fibsem-uint8.precomputed` on `janelia-cosem-datasets` holds
  96³ chunks as 9216 × 96 images; every read of it failed with "a JPEG chunk 9216 × 96,
  not 96 × 9216". Any image with the chunk's voxel count is read now, row by row.

### Install

- The `cupy` extra is `cupy-cuda12x[ctk]>=14`: CuPy with the CUDA headers and libraries it
  compiles its kernels against, from pip. Plain `cupy-cuda12x` found a GPU on a machine
  without the CUDA toolkit and then failed every chunk with "Failed to find CUDA headers".
- The lock moves to worldarray 0.10.2 (a `gs://` open with an expired Google login falls
  back to the bucket's public https URL); the pin stays `>=0.10,<1`.

### Ops and pipelines

- **Changed:** an op at one resolution (`input_voxel_size`) serves the level it runs on
  alone by default (the spec's `coarse`, `"none"`), so it runs on the chunks in view and
  nothing else. The coarser levels downsampled from it, the default until now, are
  `"coarse": "compute"`: a coarse chunk runs the op on everything under it, and
  Neuroglancer asks for coarse levels as placeholders even zoomed in, which queued a slow
  op on the whole volume ahead of the tile in view.

### Serving

- **Fixed:** a server's memory no longer grows past its cache while it serves queued work
  (an op with `slots`). Each request waiting on a queued job gave its claim a hook that
  held the job, and the claim held the hook, so a finished job and its result stayed until
  Python's cycle collector next ran, which is seldom in a server that makes few objects and
  large arrays. A server whose blocks are 400 MB sat 60 GB above its 86 GB cache
  after 800 chunk requests, and one was killed at its job's memory limit; a full collection
  gave it back at once. The hooks are taken back when the job ends (`Claim.forget`), so the
  result is freed with the last request that reads it.
- **Fixed:** a server no longer stops answering when several requests want one chunk of
  queued work (an op with `slots`, a refined `register://`) at once, as two viewers on one
  view do. The request computing the chunk gives its slot up while its job waits in the
  queue; the others, waiting for that request, held theirs, and once they held every slot
  it could not take one back to finish, so each request after waited for good. A request
  waiting for a chunk another is computing gives its slot up too.
- `serve --device` tries the GPU when it starts, with a kernel compiled for that machine and
  environment and a matrix product: `auto`
  resamples on the CPU, with a warning, where CuPy cannot run on it, and `cuda` stops with
  the reason, where both left every `warp://` and `scene://` chunk to fail.

### Sources

- A `warp://` field may have its components last, `(z, y, x, c)`, as bigstream writes its
  displacement fields, as well as first, told apart by the axes' names; it is read in place,
  its levels matched by their spatial axes (`MultiscaleSource.nearest_level` takes `axes`).
  Before, such a field needed `axes_order` through a `dataset://`.
- A source URL with a scheme nothing opens (`vecfield://...`) says so and lists the schemes
  there are, where it was taken for a path and reported as no zarr, N5 or precomputed array
  there.

## 0.1.0a7 (2026-11-13)

`axes_order` for arrays stored in another axis order, `stack://` across grids, coarse levels
of a sharded volume from its chunk sizes (`chunksizes://`), and scipy in a plain install.
The plugin API only grows: an op's `block_phase` and `blend`.

### Install

- scipy is a core dependency: `scene://` on an image, an op's input resampled to its voxel
  size and meshes need it, and a plain `pip install chunkmirage` left it out. The `ops`
  extra stays, empty, so `chunkmirage[ops]` still installs.

### Ops and pipelines

- An op with `overlap` says where its blocks sit and how they blend: `block_phase =
  "corner"` puts them half a chunk back, on the corners where chunks meet (with an overlap
  of half a chunk, every chunk is then the blend of 8 blocks rather than of its own and its
  26 neighbours', about half the blocks for a slice view and 8 rather than 27 before the
  first chunk), and `blend = "ramp"` weights each from its centre to its faces
  (`fused.ramp`) instead of the tent. Either may be a property, read per instance. The
  defaults are unchanged, and so are the stage keys of ops that keep them; `coverage://`
  places moved blocks where they sit, and `GET /api/datasets/{name}` and `GET /api/ops`
  report both.

### Sources

- `axes_order` in the spec (`--axes-order`): a stored array's axes in another order, `"zyx"`
  putting those named z, y and x last, for OME-Zarr stored x, y, z (as TensorSwitch writes
  it) read by ops and models that index by position. Names, voxel size and placement move
  with the data; the default stays the stored order. Needs worldarray 0.10, which also
  brings 0.9.1's fix for a finished process aborting at exit (exit code 134).
- `stack://` puts an image on another grid onto the first image's, level by level, instead
  of refusing it, so a mask computed at one resolution can stand next to an image's pyramid:
  by nearest voxel for labels and masks, linearly otherwise, 0 outside the image, as
  `scene://` resamples. The stack's levels end at the coarsest every image reaches; images
  in other units or with their axes in another order are refused.
- `chunksizes://<sharded precomputed volume>?range=lo,hi` serves the volume's finest level
  as stored and, under it, coarse levels drawn from what the indexes say each chunk takes
  compressed: one voxel per chunk, from its minishard's index, and one per minishard, from
  the shard's index, where a minishard is one block of chunks. Nothing is decoded, so a
  volume without a pyramid can be seen whole: a slice through the hemibrain's 8 nm EM is
  about 12,000 index reads rather than 334,000 chunks. In `chunkmirage_contrib`, with the
  same values in the browser engine.
- A spec's `levels` keeps only some of a source's levels, e.g. `[0]`.

### Examples

- `examples/dask_source.py`: a lazy dask array served as a pyramid with a threshold on
  top, each chunk a viewer asks for computing only the dask chunks under it.

### Browser engine

- The demos open again: their service worker, `sw.js`, imported the code it shares with
  the pages (`web/src/urls.ts`) from a chunk of its own, which a service worker registered
  as a classic script cannot do, so it never started and no page showed its viewer. It is
  now built on its own, as one file, and the build fails if it imports anything.
- A view read as stored from a precomputed volume is served as precomputed, its stored
  levels at their own scales and fetched by the service worker where they are, for
  Neuroglancer to decode; only computed levels come from the page. The viewer's own reads
  no longer queue behind the page's, whose queue is 64 wide (was 24).
- A view that only reads queues its chunks coarsest level first, so zoomed out the whole
  picture comes before the finer level fills it in; computed chunks keep the finest first.
- The hemibrain card compares its finest level with chunk-size levels under it, the stored
  pyramid, and the finest level alone.
- The docs and demos count page views with GoatCounter, without cookies or the query
  string; the [FAQ](docs/faq.md#does-the-site-count-visits) says what is sent.

## 0.1.0a6 (2026-10-27)

Faster reads of many chunks and a faster GPU resampler, with the same values, and
materialize and GeoTIFF stores on the shared context. The plugin API only grows:
`Source.read_into`, `read_padded(..., out=)` and `Op.input_buffer`, so an op can have its
input read into pinned memory for a GPU.

### Serving

- `materialize` and the GeoTIFF source open their stores on the context chunkmirage's
  other stores share (`wa.shared_context(0, threads=0)`), where they had tensorstore's
  default one: worldarray's watchdog now covers them, so a write or tile read stranded by
  tensorstore's lost wakeup runs within a second instead of never, and `materialize`
  writes without fsync or OS file locks, about 10 ms less per chunk on NFS. A chunk is
  still written whole, to a temporary file renamed into place.
- On a GPU (`serve --device`), `warp://` and `scene://` launch fewer kernels and wait on the
  GPU less, since both hold the GIL and so pace the server's chunk threads. Each affine is
  one matrix product, where its column multiply-adds launched about twenty kernels. A
  field's window bounds come back in one wait, which also stands in for the check that the
  points are finite. Constants are Python scalars, where a small array of them was copied
  over and waited for. A resampled chunk is rounded, clipped and put in place on the GPU,
  so only the result comes back, in its own dtype (two bytes a voxel for uint16, where its
  float values and the mask of points inside came back). On registration-station's chain of
  lattice fields on an H200, the first two changes took views about 10% faster. The CPU
  path computes the same bits as before.
- The lock moves to worldarray 0.9.0; the pin stays `>=0.8,<1`. The context chunkmirage's
  stores share is unchanged under 0.9.

### Ops and pipelines

- A read of many cached chunks works out where each piece goes an axis at a time and looks
  each chunk up once, where each piece took several boxes' arithmetic and two cache lookups:
  about 18 µs of Python a piece, holding the GIL, down to about 3. A block matcher's padded
  read of 300 chunks spends about 1 ms of it instead of 5. Values are unchanged.
- `Source.read_into(box, out)` and `read_padded(..., out=)` read into an array the caller
  gives: a view of a larger one, or pinned memory. Cached stages, `stack://` and a source
  with pinned axes write each piece in place, so a stack's channels are no longer assembled
  and then copied.
- An op's `input_buffer(shape, dtype)` may give the array its input is read into: pinned
  memory, say, so a block goes to a GPU in a copy that does not wait, with no copy into it
  first. A result that shares the buffer's memory is copied before it is cached. Like
  `read_into`, an addition to the plugin API.

## 0.1.0a5 (2026-10-23)

A dependency release, on `worldarray>=0.8,<1`: packages beside chunkmirage can now move to
a new worldarray without a chunkmirage release, and CI tests the newest worldarray every
Monday ([contributing](docs/contributing.md)). Nothing else changes.

### Serving

- worldarray 0.8 times out the open that creates an array, and the context chunkmirage's
  stores share (`threads=0`, pools still tensorstore's own) writes without fsync or OS file
  locks; chunkmirage only reads through it.

## 0.1.0a4 (2026-10-23)

A dependency release, on `worldarray>=0.7,<0.8`, so chunkmirage installs beside packages
that need worldarray 0.7 (cellmap-flow). Nothing else changes.

### Serving

- Opening a store and reading its metadata documents time out and retry under worldarray's
  `Retry` (5 s times the attempt, ten attempts), as chunk reads already did: a source that
  accepts a connection and never answers raises `TimeoutError` instead of hanging the
  server. Listings are not covered.

## 0.1.0a3 (2026-10-23)

The third alpha, on `worldarray>=0.6,<0.7`. The plugin API only grew
(`Frontend.chunk_request`). What moves: an N5 level with no `offset` has its corner at the
origin (under Sources), and the zarr frontends' OME multiscales are worldarray's (under
Serving).

### Serving

- A precomputed scale with a `voxel_offset` serves its chunks at the keys Neuroglancer and
  tensorstore ask for, counted from the offset (`3-19_2-18_1-9`); every chunk of one not at
  0 was a 404. Chunk keys of every format are worldarray's (`wa.chunk_key`,
  `wa.parse_chunk_key`).
- `worldarray>=0.6,<0.7`, one minor series at a time. A tensorstore read stranded by its
  lost wakeup, which never returned, now runs within a second: worldarray's watchdog kicks
  the pools of every context it opens a store on. chunkmirage's stores share worldarray's
  context at tensorstore's own pool sizes (`wa.shared_context(cache_bytes, threads=0)`), as
  wide as the machine; worldarray's default sizes them to the job's slots, one decoding
  thread in a plain `bsub`.
- Neuroglancer links and precomputed's `resolution` convert units by worldarray's table
  (`wa.units`) rather than chunkmirage's own: centimetres, picometres, microns,
  nanoseconds, British spellings, plurals and capitals are converted, where a spatial axis
  in one of them was taken as nanometres and a time axis as unitless.
- The zarr frontends' OME multiscales are written by worldarray (`wa.ome_multiscales`): a
  translation is written even when it is 0, OME 0.5 has its `version` only beside
  `multiscales`, an axis with a name that is neither spatial nor a channel nor time is left
  untyped, and the multiscale no longer carries `"type": "chunkmirage"` or a description.

### Sources

- An N5 level with no `offset` has its corner at the origin at every level, as Neuroglancer
  draws N5 (worldarray 0.1.1's rule): voxel 0's centre is `downsamplingFactors / 2 ×
  resolution`. A level with `pixelResolution` followed BigDataViewer, half a voxel of the
  full resolution lower ([formats](docs/concepts/formats.md#stored-sources)).

### Browser engine

- Stored arrays are placed by worldarray's rules (`web/src/placement.ts`), checked in `npm
  test` against worldarray's fixture of metadata layouts, and the engine's OME multiscales
  against its fixture of written ones (`web/test/metadata.test.ts`). What the browser now
  reads as the server does: an OME multiscale's own `coordinateTransformations`, OME 0.6's
  intrinsic coordinate system, N5's `offset`, funlib's `voxel_size` and a COSEM `transform`
  on an array, `pixelResolution` or `resolution` on an N5 group, N5 without an offset
  (corner at the origin), a zarr array outside an OME group (funlib, COSEM, or xarray of
  more than three axes), and a single N5 array. Its OME multiscales type a channel axis as
  `channel` and a `t` axis as time, as worldarray does; both were `space`.

- Any package Pyodide ships is loaded the first time the Pyodide workers' Python imports it
  (a page's own modules, the ops), found by its module in Pyodide's lockfile: Pillow for
  `from PIL import Image` inside a page's function, say. Only scipy and scikit-image were
  ([design](docs/design.md#another-page-on-the-engine)).

## 0.1.0a2 (2026-10-21)

The second alpha. The plugin API only grew (`overlap`, `computed_from`,
`demand.cancelled()`, source matchers, parameter models), but an `ArrayInfo` given no
translation now has voxel 0's corner at the origin, not its centre (under Sources): a
plugin's source that meant its centre there passes `translation=(0.0,) * ndim`.

### Core and contrib

- The core composes, it does not compute: everything with an algorithm in it moved to
  `chunkmirage_contrib`, a second package in the same wheel (every op but `downsample` and
  `python`; `synthetic://`, `register://`, `stitch://` and GeoTIFF reading; registration,
  stitching and tracking; the browser's register, stitch and track pages, under
  `web/src/contrib/`). It reaches the core only through entry points, two of them new:
  `chunkmirage.source_matchers` for files told apart by their path, and `chunkmirage.models`
  for parameter models in `chunkmirage schema`. Imports change with it:
  `from chunkmirage_contrib.ops import Threshold`, `chunkmirage_contrib.registration`
  ([design](docs/design.md#what-stays-in-the-core)).

### Serving

- A long op that asks `demand.cancelled()` between its steps gives up once no client
  waits for its work any more.
- BLAS kept to one thread per call in the server (`threadpoolctl`), and affines applied
  without it: its threads fought the server's, and a three-field `warp://` read took ten
  times as long.
- The chunks one read needs are computed at once on a pool of a thread per core
  (`demand.gather`, `demand.set_gather_threads`), for the read's request, so a single
  request for a deep chain of stages uses every core; it ran in one thread before.
- `serve --device cuda|cuda:N|auto` (`chunkmirage.gpu.set_device`, the `cupy` extra):
  `warp://` and `scene://` resample on a GPU, their own code run with CuPy and
  `cupyx.scipy.ndimage`, the points pushed through affines and sampled fields and the image
  interpolated there (0.5 s for a 184 M-voxel volume through three lattice fields on an
  A100, 13.5 s on 24 CPU threads); values within a grey level of the CPU's, cache keys the
  same. A sampled field is read in its own precision, not copied
  to float64.
- `chunkmirage materialize` and `chunkmirage.materialize`: a dataset, or a box of it,
  computed and written into a store (a directory, `gs://`, `s3://`) as a frontend serves it,
  zarr v3, zarr v2 or N5, so it reads back as a stored dataset of its own; the metadata
  first, chunks several at once, empty ones left out. A box is exactly the box by default
  (`--extent box`: arrays of its shape, placed where it is, each of the dataset's chunks it
  reaches computed once), or its chunks in arrays of the levels' whole shapes
  (`--extent level`).

### Sources

- `dataset://<name>`: another dataset of the server as a source, read in-process through
  its stage cache; editing a dataset rebuilds what reads it, cycles are refused, and
  `GET /api/datasets/{name}` lists a dataset's `upstream`.
- `warp://` takes its field from any source (`field=<url>`: a `(c, z, y, x)` array of
  displacements, another dataset's output among them), an `affine` after the displacement
  and the output grid from `target=<source>`; the swirls stay as they were. Several fields,
  `|` apart, are applied in turn and the image resampled once (the passes of a
  registration composed, the latest first), and an `affine` or `target` alone places the
  image with no field.
- `coverage://<name>`: one voxel per chunk of another dataset's last cached stage, saying
  whether it is computed and whether the full-resolution result under it is (a preview
  told from a result while browsing), read afresh at every request;
  `GET /api/datasets/{name}/coverage` gives the counts per level.
- Stored arrays are opened and placed by worldarray (`worldarray>=0.1,<1`), the reader
  chunkmirage shares with cellmap-flow, cellmap-analyze and mesh-n-bone; chunkmirage keeps
  xarray coordinates, CF packing, the overrides and `kind`
  ([design](docs/design.md#why-worldarray-for-placing-them)). What it adds or changes:
  a precomputed scale opened by its key (`vol/4_4_40`) or as `vol/s<N>`; a one-channel
  precomputed volume served as `z, y, x`, its channel dropped; N5 with a bare-list
  `pixelResolution`, `units` as one string, or an `axes` attribute; zarr v3
  `dimension_units` and a `scale` attribute as the voxel size; a dataset path of more than
  one part (`seg/s0`) found in an ancestor group; an OME `scale` that disagrees with an
  array's own `voxel_size` warns and OME wins, and one of the wrong length is refused; a
  bucket with listing off read through its refusals; `AWS_ENDPOINT_URL`.
- An array nothing places has its corner at the origin, voxel 0's centre half a voxel on
  along its spatial axes, as Neuroglancer draws a plain array and worldarray places one: a
  stored array without placement metadata, an xarray dimension without an even
  coordinate, and every array made from nothing (`synthetic://`, an `ArrayInfo` given no
  translation, the browser engine's alike). It was voxel 0's centre at the origin, so
  these move by half a voxel; `synthetic://` levels now cover the same extent, and served
  as precomputed their `voxel_offset` is 0 rather than a rounded half voxel. Explicit
  translations, and arrays that take their input's, are unchanged
  ([formats](docs/concepts/formats.md#stored-sources)).

### Ops and pipelines

- An op on a coarser grid (one vector per `stride` voxels) gets output chunks that follow
  the grid: the input's chunk divided by the factor, or what its `output_info` sets; an op
  at one resolution and the pyramid made from it keep their chunks, as a stored pyramid does.
  One that sets `computed_from` (its input's `ArrayInfo`) has `warp://` take a field's
  level by the voxels it was fitted on, so a zoomed-out view reads the lattice fitted at its
  level, not the finest, and sees its input's exact extent in `for_level`.
- `overlap` on an op: each block also computes that margin beyond its chunk, the blocks are
  cached as a stage of their own, and a served chunk is the weighted mean of every block
  reaching it, smooth where blocks computed on their own disagree and the same whatever
  order they are computed in; `register://`'s refined blocks blend with the same weights.
- `Pipeline.plan(level, box)`: what a read would compute, computing nothing: per stage, the
  chunks it is asked for, those held and those to compute, following `dataset://` into
  the datasets it reads and stopping at other sources.

### Browser engine

- The engine as a base for a page of another project
  ([design](docs/design.md#another-page-on-the-engine)): Python loads only when a view
  needs it, a view with no ops served from the reader alone; `unserve()` forgets a view and
  its chunks, `stop()` the engine's workers; the service worker's relay and store cache as
  a module (`web/src/relay.ts`, with `route()` on the page) a page's own service worker
  builds on, relaying any request and streaming an answer whole or in pieces; `serveStages()`
  for a view the page computes in stages, each stage's output kept under its own key as the
  Python pipeline keeps each stage's chunks, the first stage read at its own voxel size; an
  `onnx` stage (ONNX Runtime Web on WebGPU, WebAssembly without it) and the Vite plugin that
  serves its runtime beside the page.
- A page's own Python in the workers: `Engine.start`'s `modules` writes a page's modules
  beside the package's (never under `chunkmirage/` or `chunkmirage_contrib/`),
  `call("pkg.mod:fn", args, arrays)` runs one by module path (`chunkmirage.calls`:
  `fn(args, arrays)` answers JSON, one array as bytes or numpy, or JSON with arrays, and runs
  natively too), and `workers` sets how many Pyodide workers start, one at least
  ([design](docs/design.md#another-page-on-the-engine)).
- A staged view's stages may return 64-bit integer blocks (`BigUint64Array` and
  `BigInt64Array`; `uint64` and `int64` in the engine's dtype table), kept and served as
  zarr's `uint64` and `int64` with labels past 2^53 whole, as the Python ops' `np.uint64`
  are; a zarr source stored as 64-bit integers is read as stored, at its own width.
- A relayed request's query string reaches the page: `Ask.search` (the URL's, with its `?`,
  or empty), beside `path`, which stays the pathname alone that routes match.
- Neuroglancer precomputed volumes read in the browser (`precomputed://`, or found by their
  `info`): unsharded or sharded (`neuroglancer_uint64_sharded_v1`, identity hash), `raw`,
  `jpeg` or `compressed_segmentation`; `gs://` and `s3://` sources fetched as Neuroglancer
  fetches them, `gs://` through the Cloud Storage JSON API (a bucket's own URL serves a page
  no CORS headers unless its owner set them) and `s3://` at the bucket's https URL
  (`web/src/urls.ts`, which the service worker shares).
- The service worker leaves a store's metadata to the page (`metadata(url)` in
  `web/src/relay.ts`) and caches only chunks, so Chrome can ask the visitor about a volume
  on a private-network host instead of refusing the worker's fetch.
- ONNX calls take one turn on the page whatever their session (`exclusive` in
  `web/src/onnx.ts`): forward passes, and sessions built and released, since ORT Web runs
  every session in one WebAssembly instance that its WebGPU build suspends while it waits.
  Two models' passes, or a second model built while the first computed, could hang the page
  and crash the tab. A page's own passes on the same ORT take the turn through `exclusive`.
- `Engine.materialize(view, store, options)` writes a box of a served view (or a whole
  level) into a store as an OME-Zarr of its own, zarr v2 with OME 0.4 or zarr v3 with OME
  0.5, gzipped, its empty chunks left out, the metadata the engine serves for the view
  (`web/src/layout.ts`, shared with the routes) with the one level as its one dataset:
  exactly the box (`extent: "box"`, the default), `hi − lo` voxels with the level's
  translation moved by `lo` voxels, its chunks the served chunk shape counted from `lo`,
  each stitched from the served chunks it overlaps (each computed once, walked with the
  split axis of the most chunks outermost, so a slab across the other split axes is held
  at a time), those at its far edge stored whole with the fill value past the box; or the
  level's whole shape, the box's chunks in it rounded out to whole chunks (`extent:
  "level"`, for several boxes in one store); a box of the whole level is the same store
  either way; progress counts the array's chunks done and the served chunks computed
  (`computed`, `needed`), and `Engine.materializePlan(view, options)` says beforehand what
  it will write and the most bytes of the box's chunks it will hold (`peakBytes`); the
  Python side (`chunkmirage materialize --extent`) writes either too, the box by default;
  `directoryStore()` writes into a folder picked with the File System Access API (or the
  origin's private file system), `memoryStore()` into memory
  ([formats](docs/concepts/formats.md#a-region-written-to-a-store-browser-engine)). Its
  chunks share the queue and the kept chunks with the viewer's but run in the background:
  behind every chunk a client waits for, in all the queue's slots but one, and never dropped
  as abandoned (`submit`, `claim` and `release` take `background`;
  [caching](docs/concepts/caching.md#order-of-work-and-requests-given-up-on)).

## 0.1.0a1 (2026-10-05)

The first release, an alpha: the plugin API can still change before 0.1.0.

### Serving

- Pipelines served as N5, Zarr v2 (OME-NGFF 0.4), Zarr v3 (OME-NGFF 0.5) and Neuroglancer
  precomputed at once, and meshes made when fetched.
- A per-stage chunk cache keyed by the pipeline's hash, and cache-busting digests in links.
- Live edits through the REST API, Server-Sent Events, a control page and a
  python-neuroglancer viewer that follows them.
- Work bounded, shared between requests and ordered finest level first, then by when
  each request arrived; work no client waits for any more is dropped.
- `--token` for the control API, `--https` with a self-signed certificate.
- zarr v2 and v3 chunks compressed with blosc (zstd, byte shuffle) by default, 10 to 30
  times quicker to encode than gzip; `--compressor` chooses another. `--cache-gb` takes effect (an empty cache
  given to the registry used to be replaced by the default 2 GiB one), and `0` turns the
  cache off.
- `serve --port 0` and `--ready-file` for launchers; the port is bound before it is
  announced.
- Datasets resolved by name on first request (`resolver`), routes from other packages
  (`extra_routes`, the `chunkmirage.routes` entry point), and the app mounted under a prefix
  in another app.
- `chunkmirage.serve` and `Server`: an app served from Python on a port bound first, with a
  callback once it accepts connections, in a background thread or this one.

### Sources

- zarr v2/v3, N5, precomputed and HDF5 on file, S3, GCS and HTTP; xarray arrays with their
  coordinates and CF packing; cloud-optimized GeoTIFFs.
- Computed sources: `synthetic://`, `scene://` (OME-Zarr 0.6 transformations), `warp://`,
  `register://` (deformable registration on a GPU), `stitch://` (BigStitcher tiles),
  `stack://` and `flip://`.
- S3 read anonymously before credentials, GCS through its public URL when credentials
  fail, metadata reads that give up after seconds, zarr compressors with members
  tensorstore rejects.
- Voxels placed as Neuroglancer places them: precomputed `voxel_offset` and funlib `offset`
  are corners.
- Stored integers of 32 bits or more read as labels, booleans as masks, unless the spec's
  `kind` says otherwise.

### Ops and pipelines

- Pointwise ops, filters, morphology, connected components, spots, contacts, differences,
  gradients, downsampling, normalized differences, slope and hillshade, with halos handled
  by the pipeline.
- Ops that return their block shaved by the halo or add leading axes; ops at one
  resolution with the coarser levels downsampled from their output, or the nearest level
  read as it is (`input_level`, `level_rtol`).
- `cache_token()` for ops whose output depends on state outside their parameters, and
  `DatasetRegistry.refresh` to read it again.
- `slots` to bound how many calls of an op run at once.
- Zero padding past the volume's edge (`padding`).
- Channel axes read whole, so an op may change their length: select or combine channels.
- A level shrunk by a whole factor for an op at one voxel size is the mean of each block,
  not linear samples.

### Browser engine

- Registration on WebGPU and pipelines of the package's own ops in Pyodide, in a gallery of
  demos.
