# Caching

## What is cached

Each pipeline stage can memoize its output chunks. By default:

| stage                           | cached | why                                                     |
| ------------------------------- | ------ | ------------------------------------------------------- |
| stage 0: raw source             | yes    | refetching from disk or S3 is the expensive part        |
| ops with `cache = True`         | yes    | expensive to recompute (inference)                      |
| an op with an input voxel size, and the levels made from it | yes | it runs on one level, and with `"coarse": "compute"` every coarser level is made from its output ([ops at one resolution](pipelines.md#ops-at-one-resolution)) |
| the blocks of an op with `overlap` | yes | each block, chunk plus overlap, is computed once and blended into every chunk it reaches ([overlapping blocks](pipelines.md#overlapping-blocks-blended-where-they-meet)); the op's own output as its `cache` says |
| ops with `cache = False`        | no     | fused with their neighbours into one stage and recomputed from the cached upstream stage |
| encoded bytes (gzip, blosc, ...)| no     | encoding is fast; caching arrays serves all formats     |

So if you threshold, look, and threshold again with a different level, the raw chunk is
read **once**. The threshold stage's hash changes, the raw stage's does not, and the next
request hits the cache. `tests/test_pipeline.py::test_stage_cache_keys_isolate_downstream_edits`
asserts exactly this.

Set `cache_source=False` in the spec to disable raw caching (for example when the source is
a fast local NVMe and memory is scarce). A [`dataset://`](formats.md#dataset-sources-another-dataset-of-the-server-in-process)
source is another dataset's stages, cached there as that dataset says, so a pipeline
reading one keeps no copy of its chunks: stage 0 is uncached for it whatever the spec says.

## Fusion, or why uncached ops are cheap

Consecutive uncached ops are *fused*: one output chunk reads the upstream box once, padded
by the sum of their halos, and runs the ops back to back. A four-op chain with halos
5 + 0 + 5 + 8 on 64³ chunks reads a 100³ box, about four raw chunks. Giving each op its own
cached chunk grid instead would pull 343 raw chunks for the first output chunk, because
each halo widens the footprint at every stage. So `cache=True` is a deliberate cut in the
chain for stages worth keeping (inference), not a speed knob to sprinkle on filters.

## Where it lives

In RAM, inside the server process: a Python dict of decoded numpy chunk arrays with
byte-bounded LRU eviction ([`chunkmirage.cache.LRUCache`](../reference/python.md)).
Default budget is 2 GB (`--cache-gb`). It disappears on exit, and each process has its own
copy; [a folder](#a-folder-kept-between-runs-and-shared-between-machines) keeps the expensive
stages beyond that.

Separately, tensorstore keeps its own in-RAM cache of *decoded source chunks*
(`--source-cache-gb`, default 0.5 GB), one pool for the whole process: every source it
opens shares one tensorstore context, so the levels of an image, several images, and two
opens of one image (a before and an after dataset, or the images a registration reads
while its output serves them) draw on one budget and share what is decoded. It is what
`register://`'s solves and refined blocks read through, since they read the images
directly rather than through the stage cache above. On a local zlib zarr, reading a region
again from the pool takes 1 to 2 ms against 30 ms decoding it, and a second open of the
store in its own context would decode it again. Opened from Python with `open_source`
alone, sources get no pool (`cache_bytes=0`); pass `cache_bytes` to have one.

## A folder, kept between runs and shared between machines

`--cache-dir FOLDER` (in Python, `LRUCache(disk=DiskCache(folder))`) keeps the stages worth
keeping in a folder as well as in RAM: the output of every op with `cache=True`. Raw source
chunks and the pyramid levels made by downsampling are not kept: they are cheaper to make
again than to store twice; `"keep_source": true` in a spec keeps that dataset's source
chunks too, for a source that computes (`warp://`, `stitch://`, one of your own), so that a
chunk one process resampled is read by the rest. Off by default.

- **Between runs.** A chunk missing from RAM is read from the folder before it is computed,
  so a restarted server serves what the last one computed.
- **Between processes.** Any number of servers, on one machine or many, may be given the
  same folder. Before computing a kept chunk a process creates a claim file for it; the
  others, finding the claim, wait for the chunk instead of computing it. Each chunk is
  computed once among them. Files are written whole (a temporary file, renamed), so a
  reader never sees half of one.
- **A process that dies** leaves its claim behind; after two minutes another takes it over.
  A computation that fails removes its claim, and the next process to want the chunk
  computes it.
- **A source of your own can use the folder.** `registry.cache.disk` is the `DiskCache`, or
  `None` without `--cache-dir`. `disk.compute(key, make)` returns the array kept under
  `key`, made by one process and read by the rest; `disk.remember(kind, key, make)` does
  the same for any picklable object, such as what a source solves when it opens: two runs
  of a solver differ slightly and chunks from two solves would not meet, so the first
  process to open the dataset solves and the rest load it.
- **Keys must mean the same everywhere.** They do for stored sources and for ops, whose
  keys are digests of URLs and parameters. A source of your own must return a `cache_key`
  that does not depend on the process (the default uses `id()`, and is never found again).
- **Size.** `--cache-dir-gb` bounds the folder: whole stage folders go, the one written
  longest ago first. A changed parameter is a new stage folder, so old settings are what
  is dropped. Without it the folder grows.
- **Layout.** `chunks/<digest of the stage key>/<index>.npz`, one compressed file per
  chunk, and `objects/<kind>/<digest>.pkl` for what `remember` keeps. Those are pickles: use a
  folder only you and people you trust can write. It is a cache, not a dataset a viewer
  can open; `chunkmirage materialize` writes one of those.

### More machines: `chunkmirage work`

A server computes everything itself. `chunkmirage work URL --cache-dir FOLDER`, run on any
other machine that sees the folder, helps it: it asks the server which chunks its clients
requested in the last 20 seconds (`GET /api/wanted`), builds the same datasets from the
specs that come with the answer, and computes those chunks and the ones around them.
What it computes lands in the folder, where the server finds it.

- **Nothing is routed, and no worker is required.** With none, the server works as it does
  alone. A worker may start late, stop, or never come: only the speed changes. Start as
  many as there are machines; they need not be alike (one with a GPU, one without).
- **They split the work by claim.** Two processes wanting the same kept chunk never both
  compute it.
- **The server leaves them work.** While a worker is asking, the server claims two chunks
  at a time, not every chunk it is asked for; the rest stay unclaimed for the workers, and
  the server reads them from the folder as they land. (A server claiming as many as it had
  cores computed most of a view itself and was too busy to answer its workers.)
- **Workers take different chunks.** A worker marks the chunk it starts on in the folder,
  and the others skip it.
- **Around the view.** `--ahead N` (2) also computes chunks up to N away from those asked
  for, along the axes the requests spread over: a view of one plane asks along two axes,
  and so does the filling. Those are computed only while nothing asked for is left, and
  never on every thread, so the next chunk asked for starts at once. With none of those
  left either, a worker does what the datasets' sources offer to prepare
  (`MultiscaleSource(..., prepare=...)`, a function returning `(key, make)` pairs): work
  its chunks all draw on, done in the background, so a chunk asked for later is cheap. A
  client that is not a viewer (dask, a script) is helped the same way.
- **A viewer can tell them the whole view.** A browser asks a server for a few chunks at a
  time (six over HTTP/1.1), so on a new view the workers see only those few. A Python viewer
  given `share_view=True` puts every tile its view needs on the list as soon as the view moves
  ([how it finds them](interactivity.md)), and the workers start on all of it at once.
- **Same code, same folder.** A worker whose dataset has another digest than the server's
  (another version, a solve not shared) leaves that dataset alone and says so.
- Starting the workers (a scheduler's jobs, their queues) is yours to do; a worker needs
  the server's URL and the folder.

## Who caches what

A viewer caches what it shows; chunkmirage caches what it computes from. The two are not
copies of each other:

| cache | holds | whose job |
| ----- | ----- | --------- |
| output chunks | what a client displays | the client's (Neuroglancer keeps its own) |
| inputs | source chunks that many outputs read: overlapping halos, neighbouring chunks, several ops or views of one image | chunkmirage's: no client ever sees them |
| expensive intermediates | inference outputs, solved fields, refined blocks | chunkmirage's |

Outputs are cached only when they are expensive (the `cache` flag above), not because a
particular client may or may not keep them, so nothing depends on which client asks: a
dask array reading each chunk once is served as well as a viewer.

## In the browser engine

The [browser page](../design.md#client-side-browser-roadmap) keeps the same three, in the
browser, and two more for what a page computes itself:

* **Fetched source bytes**, in its service worker (512 MB, still compressed): every read of
  the images' stores, by the page, its chunk workers and the viewer alike, goes through it,
  and requests for a chunk already on its way wait for that fetch instead of starting
  another. At most 24 fetches run at once; with more pending, Chrome refuses some. A
  store's metadata (`.zattrs`, `.zarray`, `.zgroup`, `zarr.json`, `attributes.json`, a
  precomputed `info`) is not fetched there but by whoever asked: Chrome refuses a service
  worker's fetch from a host on a private network (a `10.x` address, from a public site)
  unless the visitor has already allowed the page to reach it, and only the page's own
  request asks them, so a volume's first read must be the page's. Its chunks then go
  through the cache.
* **Decoded pieces**, aligned to the store's own chunks, in each context that reads (the
  page for its block fits, each chunk worker for resampling; 128 to 192 MB each), so a store
  chunk is decoded once per context however many regions overlap it.
* **Fitted blocks** of `refine`d fields, on the page.
* **Chunks the page computed** for a view it serves (`Engine.serve`; 256 MB, least recently
  used out), for a viewer that fetches them again.
* **The outputs of a staged view's stages** (`Engine.serveStages`; 512 MB), by what the
  stage computes and reads and where (its key, the source view and its padding, the box at
  its voxel size), not by the view's name: a view served again under a new name after an
  edit of a later stage finds the earlier stages' outputs made, and two views sharing a stage
  share them; an output on its way is made once however many ask. `Engine.unserve` drops a
  view's chunks but not its stages' outputs; `stop` drops both.

Before the first two, zooming the EASI-FISH pair's link to full resolution fetched 11.7 GB
for 0.9 GB of distinct store chunks, each read 13 times on average, and the network, not the
GPU, set the pace. The same zoom on the same computer (an RTX 2080 Ti) since:

| | separate caches per context | shared |
| --- | --- | --- |
| fetched | 11.7 GB | 1.1 GB |
| a block's reads (median) | 37 s fixed, 52 s moving | 0.5 s, 0.9 s |
| the zoomed view complete | 192 s | 98 s |

The GPU is now what the view waits for (busy 90% of the time). Blending refined blocks, added since, fits a ring of blocks more around the view: the same zoom now completes in 115 s.

## Keys

Every cache entry is keyed by `(stage_hash, chunk_index)` where `stage_hash` folds in:

* the source identity (path or URL) and scale level; for a `scene://` source, also the
  whole transformation chain, so an edited registration gets fresh keys,
* the output chunk shape,
* the spec of every op up to and including this stage, with each op's `cache_token()` if
  it has one (below).

Consequences:

* Editing op *k* changes the hashes of stages *k..n* only. Upstream entries stay valid with
  no explicit invalidation.
* Two pipelines with the same prefix share entries, including a second dataset branching
  off the same model output.
* A pipeline's overall digest appears in served URLs (`/{name}/@{digest}/{format}`) so
  viewers, which cache by URL, refetch after an edit.

### State outside the parameters

An op's output can depend on more than its parameters: model weights replaced in place, a
lookup file that is rewritten. Such an op returns a string from `cache_token()` that
changes when that state does, such as the file's modification time or a version number:

```python
class Model(Op):
    name = "model"
    cache = True
    weights: str

    def cache_token(self):
        return str(os.path.getmtime(self.weights))
```

The token is part of the op's identity, so it enters the stage hash and the digest in
served URLs. A pipeline reads it when it is built, so a running server picks up a change
when the dataset is rebuilt: `POST /api/datasets/{name}/refresh`, or
`DatasetRegistry.refresh(name)` (every dataset without a name). Only datasets whose digest
moved change: they get new keys, new links and a `change` event, and viewers refetch. The
old entries are evicted as the cache fills. Ops without a token keep the digests they had.

## Why not cache every stage?

The cache has a fixed budget and every cached stage competes for it. Caching all stages of
a five-stage pipeline stores five copies per chunk and evicts the valuable ones sooner;
intermediate float32 stages are also four times the size of uint8 raw. The rule: cache a
stage when recomputing it costs more than storing it. Raw I/O and inference qualify; a
threshold that takes a millisecond does not.

The `cache` flag is a heuristic set by the op author, and a pipeline overrides it per op
with a `cache` key in the op's spec: `{"op": "gaussian", "sigma": 4, "cache": true}`, or
`--op gaussian:sigma=4,cache=true`. Editing an op after it then reruns only the stages
after the cached one. The flag is not part of the op's identity, since it does not change
what the op computes; `GET /api/datasets/{name}` reports each op's setting as `cached`.
Adaptive caching based on measured compute time is on the roadmap.

## Concurrent requests for the same chunk

Two requests for the same chunk that arrive while it is being computed share one
computation (the second waits for the first, then reads the cache). Viewers retry and
re-request aggressively, so without this a slow chunk would be computed several times.

## Order of work, and requests given up on

Whatever a pipeline computes, the server bounds the work, shares it, and drops what clients
stop waiting for (`chunkmirage.demand`); nothing of it is specific to one viewer, op or
source. At most `--threads` requests compute at once; the rest wait their turn on a plain
semaphore, in no particular order. Every chunk request holds a claim on the work it needs,
cancelled when its client disconnects; a request whose client left before its turn came
costs nothing. Of the clients that read chunkmirage, Neuroglancer is the one that aborts
requests, and it does so when a chunk it still wants needs a download slot (100 at once by
default) held by one that scrolled out of view, so the claim earns its keep on expensive
chunks; Fiji, napari, webKnossos, dask and tensorstore never abort, they simply stop
asking, and for them the bound, the shared computation above and the cache are what keep
the server responsive. Expensive work inside a request goes through a queue of its own
with a few slots (three for `register://`'s refined blocks, whose fits share the GPU; an
op's `slots` for an op that declares them, a model on a GPU say, in a queue named `op
<name>`): a job is shared by every request that needs it, dropped unrun once none of them waits any
more, and kept if it had started, unless it gives up: a long op asks `demand.cancelled()`
between steps of its own and raises `demand.Cancelled` once no request waits for it,
keeping nothing (a request that comes to want it meanwhile computes it anew). Among waiting jobs the finest level goes first, then the
one whose request arrived first. A request takes its place in line when it arrives, not
when its job reaches the queue: an op's input is read before its job queues (so no slot is
held reading), and reads take different times, so ordering by queueing would run a
viewer's centre-first requests in stripes. A job only waits once its input is read, so a
free slot never waits on a slow read. A request waiting on
queued work gives its compute slot up meanwhile, so requests that need nothing expensive
never wait behind ones that do. So does a request waiting for a chunk that another request
is computing, which leaves that one a slot to take back and finish in. Work asked for from Python, with no request behind it, is
never dropped. Ten requests for
full-resolution chunks of the fly templates' refined registration, each given up on after
half a second, had all their block fits dropped; a patient request for another chunk was
served in 8.5 s. `GET /api/queue` reports what runs, waits and was dropped, per level.
A read that needs several chunks not yet cached computes them at once, on a pool of a thread
per core (`demand.gather`), each on behalf of the read's request (its claim, so their queued
work is shared and dropped as its own); the request gives its slot up while it waits, and
runs any chunk no thread has started yet itself, so chains of stages whose chunks gather
their inputs in turn cannot deadlock. A request's whole chain of inputs used to run in its
one thread, so the first view of a deep chain used one core. The
browser page keeps the same rules (`web/engine/src/demand.ts`); it learns of a given-up request
from its streamed reply being cancelled, a service worker being told of nothing else.

The browser page has one class of work more: chunks it computes for itself, in the
background, to write a region of a view into a store (`Engine.materialize`; see
[formats](formats.md#a-region-written-to-a-store-browser-engine)). They go through the same
queue as the viewer's chunks, so a chunk the viewer has computed is taken from the kept
chunks and one on its way for the viewer is shared. Three rules keep browsing usable while
a region is written:

* A background claim is never released because a client gave up, so nothing materialize
  asked for is dropped as abandoned; only its own abort gives its waiting chunks up (and
  they are dropped if no client wants them either).
* A job only background claims hold waits behind every job a client waits for, whatever
  their levels; among themselves, background jobs keep the usual order.
* Background jobs run in all the queue's slots but one (in the one, when there is only
  one), so a viewer's request finds a slot free, or the next one to free, rather than
  waiting for the region's chunks in line before it.

A viewer asking for a chunk that waits in the background brings it forward, and it goes
back if the viewer gives up on it. Materialize asks for a few chunks at once (as many as
the queue has slots, by default: the next one is waiting while one is written), not the
whole region, so the queue holds a few of its chunks at a time however large the region.
A chunk only materialize asked for is not kept once written (the kept chunks are for
clients that fetch a chunk again), so a large region does not push what the viewer is
looking at out of the 256 MB; one a client asked for too, while it was on its way, is kept
as any other. So materialize asks for each chunk once: a box written as exactly the box
(`extent: "box"`, the default) that does not start on chunk edges has each of its chunks
stitched from the served chunks it overlaps as they come, rather than asking a served
chunk again for each of the box's chunks it overlaps. A staged view's stage outputs are
kept as usual (512 MB), so writing a large region does cycle through those.

## What has been computed

Zoomed out, a dataset shows its ops run on the coarse level, not a downsample of the
full-resolution result, and nothing on screen says whether that result exists. A
[`coverage://<name>`](formats.md#coverage-sources-what-the-cache-holds-of-a-dataset) source
is the answer as a layer: one voxel per chunk of the dataset's last cached stage at each
level, saying whether that chunk is in the cache and whether every finest-level chunk under
it is, read afresh at every request; `GET /api/datasets/{name}/coverage` gives the counts
per level. Both read the cache as it is, so what was evicted counts as not computed.

What a read would compute, before it does, is `Pipeline.plan(level, box)`: per stage, from
the first to the output, the chunks the read takes from it (`chunks`), those the cache
holds now (`held`) and those it would compute (`compute`), whose inputs, padded by the
ops' halos, are what the stage before is asked for. An op with `overlap` has its blocks
as a stage of their own (`blocks:...`). The walk stops at a stage holding all it is asked
for; it goes on through `dataset://` into the named dataset's stages, and stops at a source
that is not a stage (a stored array, a `warp://` whose reads depend on its field's values),
whose `reads` are the boxes it would be read over. A stage that keeps no chunks computes
one as often as it is read; `compute` counts it once.

```python
>>> pipeline.plan(0, Box((0, 0, 0), (64, 64, 64)))
[{'source': ..., 'reads': 12},
 {'stage': 'raw:...', 'keeps': True, 'chunks': 12, 'held': 0, 'compute': 12},
 {'stage': 'blocks:match:...', 'keeps': True, 'chunks': 8, 'held': 0, 'compute': 8},
 {'stage': 'match:...', 'keeps': False, 'chunks': 1, 'held': 0, 'compute': 1}]
```

## Inspecting and clearing

```bash
curl localhost:8000/api/cache            # {"entries":..,"bytes":..,"hits":..,"misses":..}
curl -X DELETE localhost:8000/api/cache  # drop everything
```
