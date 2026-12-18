# Interactivity: changing pipelines while you look

The point of chunkmirage is to *see* the effect of a change immediately. That needs two
things: a way to change the pipeline, and a way to make the viewer refetch.

## Changing the pipeline

| how                     | where                                         | notes |
| ----------------------- | --------------------------------------------- | ----- |
| control page            | `http://localhost:8000/ui`                    | sliders and fields generated from each op's JSON schema; add/remove ops; Neuroglancer embedded in the page or opened in a new tab. A page for developing and debugging pipelines, not a dashboard: applications build their own interfaces on the REST API |
| REST                    | `PUT /api/datasets/{name}`                    | any language, `curl`, notebooks, agents |
| Python                  | `registry.add(name, spec)` / `Viewer.set_ops` | in-process, e.g. from a notebook running the server in a thread |

Every edit bumps the registry version and fires `GET /api/events` (Server-Sent Events), so
several control surfaces stay in sync. Only the changed stage and its dependents recompute;
see [Caching](caching.md).

### Your own Python, edited live

A [`python` op](../reference/ops.md#your-own-python-the-python-op) is a code box in the
pipeline: what Neuroglancer's shader editor is for a layer's pixels, it is for the chunks
themselves (a threshold and connected components, a filter no op has). Its `#uicontrol`
lines become sliders under it, in the same syntax as the shaders'.

* **The browser demos**: every demo tagged ✎ in the gallery (a pipeline demo with an image
  or segmentation layer) has a *Your Python* panel. Pick a layer, add
  Python, edit it: the code gets what the layer shows (its data as read, or after the
  demo's ops, as the panel says) and returns what it shows instead. A moment after each
  change the layer is computed again (what the code prints shows under it) in the page's
  Pyodide workers and the viewer's layers switch to it, keeping the camera (and becoming a
  segmentation layer when the code returns labels). A mistake shows under the code, with
  its line. The code is highlighted as Python, in VS Code's colours, and Ctrl+/ (⌘/ on a
  Mac) comments the selected lines out or in, as in VS Code (CodeMirror). Two demos start
  with Python of their own to edit: nuclei counted in a light-microscopy image, and the
  fractal's slice, with lines to uncomment. *Ask a model to write it*, under the code, is a
  chat ([Deep Chat](https://deepchat.dev)) that writes the code from a request ("threshold
  it with a slider and number the connected pieces"), with the visitor's own key for
  Claude, OpenAI, Gemini, OpenRouter, Mistral, DeepSeek or Groq, or Ollama on the
  visitor's computer (no key; started with `OLLAMA_ORIGINS` set so a page may call it).
  The model box shows which model answers (Claude Opus 5.5 to start), offers Claude's
  others, and takes any model typed in.
  Each message goes with the layer's axes, shape, dtype and chunks, the code as it is and
  its error or output, so "it fails, fix it" works. The code a reply ends with replaces
  the code and runs, as typed code does. The key is kept in the page's memory, for the
  visit, and sent only to the provider picked, from the page; the page has no server to
  keep it from the visitor's own browser. *Copy link* gives a link to the demo with the code, which opens showing it
  and runs only when the visitor presses *Run it*: Python in a page can fetch what it
  likes and read the site's storage, so someone else's should be read first. *Copy as
  plugin* gives a module defining the same op for a package.
* **The control page** (`/ui`) shows a `python` op's code in a plain text box (Ctrl+/
  comments lines out and in; the highlighting is the demos', which a server need not load),
  with sliders under it, each change sent with `PUT` after a pause. A server runs such code only when started with `--allow-code`,
  since it runs as the server's user: see below.

## Making the viewer refetch

Neuroglancer (and most viewers) cache chunks by URL and expose no "invalidate" call. So
chunkmirage embeds the pipeline digest in every source URL:

```
zarr3://http://localhost:8000/thr/@75f296149b33/zarr3
```

A changed pipeline is a changed URL, and a changed URL is a cache miss. Three ways to get
the new URL into the viewer, from least to most convenient, then the way for viewers that
keep the old one:

1. **Paste it.** `PUT` responses and `/api/events` carry the new `sources`. Paste into the
   layer's source field. Camera preserved; manual.
2. **Let the control page drive a viewer.** `/ui` embeds Neuroglancer in the page (the
   hosted `neuroglancer-demo.appspot.com` allows framing) or opens it in a new tab, and on
   every change navigates it to a fresh state URL. Cross-origin navigation is allowed, so
   this works with appspot. But cross-origin *reading* is not, so the current camera cannot
   be copied into the new state: **the view resets on each push**. Fine for demos, tiresome
   for real work.
3. **Use the Python viewer.** `chunkmirage serve … --python-viewer` (or
   `chunkmirage.viewer.Viewer` in code) starts a
   [python-neuroglancer](https://github.com/google/neuroglancer/tree/master/python) viewer
   whose layers subscribe to the registry. An edit swaps only that layer's source URL inside
   a state transaction; Neuroglancer refetches that layer and **keeps camera, other layers
   and shader settings**. With `--ng-client appspot` the client code is fetched from the
   hosted demo site (the Python server proxies it), so you are running the same build as
   appspot, just with state sync. This is the recommended interactive mode. The control
   page detects a running python viewer (the server reports it as `viewer_url` in `GET /`)
   and embeds it by default, so sliders and viewer sit on one page with the camera
   preserved. The viewer's dimensions come from the first dataset by name, or from
   `Viewer.set_dimensions(name)`: spatial axes first, then the rest (time last), with x, y
   and z displayed (data with none named so, such as `time, lat, lon`, displays its last
   three in their place: the map, with time to scroll through; `y, x` images over another
axis, such as `time, y, x` frames of the sun, scroll through that axis as z). `Viewer.rename_dimensions(name, {"c'": "c^"})` renames a dataset's
   dimensions in its layer (here, the channel axis becomes a shader channel); the rename
   is rebuilt from the dataset's axes on every edit. A source that says how to show its
   channels (a `MultiscaleSource` with a `shader`, as `register://`'s `show=pair` and
   `show=field` are) gets that shader and the rename by itself, here and in the printed
   link. `Viewer.hosted_link()` gives the
   current state as an appspot link: a snapshot that does not follow later edits but
   needs no python server.
4. **Let Fiji or napari follow.** They open the address without a digest
   (`/processed/zarr`), which always means the pipeline as it is now, and keep what they
   have fetched: new regions come out new, what is on screen stays as it was. Neither can
   be told from outside, but both are scriptable, and the server announces every edit on
   `GET /api/events`. Two scripts in `examples/` listen to it and make the viewer fetch
   again: `fiji_follow.groovy` (pasted into Fiji's script editor, language Groovy) opens
   the datasets in one BigDataViewer through the N5 Viewer plugin and, on each event,
   empties the chunk caches BigDataViewer keeps for them and repaints, keeping view and
   brightness; `napari_follow.py` opens them as napari layers (through napari-ome-zarr) and,
   on each event, empties napari's cache of slices and refreshes the layers. Between edits
   both cache as they always do, and the server answers a refetch from its own caches but
   for the stage that changed. Both take two things, the only ones that change from one
   server to the next: the control UI link the server printed (its port, and the token a
   server with one needs for the event stream; a restart means a new token, so a new link),
   and the names of the datasets to open, one source or layer each (`raw,processed` for a
   plain `chunkmirage serve`, the `--name` given in place of `processed`, no `raw` with
   `--no-raw`, every name wanted from a server with more). Nothing in them is about the
   pipeline: the same script follows any server, any ops, any Python. In Fiji the script
   goes into the script editor (`[`), with *Language > Groovy* picked in the menu bar, and
   asks for the two in a dialog; napari's takes them on the command line:
   `uv run --with "napari[all]" --with napari-ome-zarr examples/napari_follow.py <link> raw
   processed`. Nothing in HTTP, zarr or N5 can do this for them: a server can only
   announce, and each viewer has to listen.

**Animating: a time axis, not new URLs.** A new URL is a cache miss for everything that
layer has on screen, so it goes blank until the new chunks arrive; stepping a parameter
faster than a screenful computes never shows a finished frame. For a parameter you want
to sweep, serve the sweep as a `t` axis instead (as
[`warp://…&frames=N`](formats.md#warp-sources-an-image-through-a-displacement-field) does, and
`register://…&frames=N` for the steps of a solve) and play it
with Neuroglancer's playback (click the dimension in the top bar, or set `velocity` in the
state). Nothing is invalidated: each frame is fetched once, then comes from the browser's
and the server's caches.

Two browser rules bite when the server is on a private network address (`10.x`,
`192.168.x`) and the viewer is a public https site such as appspot:

* **Local / Private Network Access** (Chrome): a public site needs permission to reach a
  private address. Loopback is exempt, which is why `localhost` always works. The server
  answers the preflight with `Access-Control-Allow-Private-Network: true`, and the control
  page delegates the permission to the embedded viewer with
  `allow="local-network-access"`. Chrome may still show a one-time permission prompt; accept
  it. Firefox does not enforce this yet.
* **Certificate trust is per origin.** Accepting the self-signed certificate at
  `https://localhost:8000` does not cover `https://10.101.10.98:8000`. Open the exact host
  the chunk URLs use, once, in each browser.

Mixed-content rules decide what can be embedded where: an `https` control page (with
`--https`) cannot embed the `http` python viewer, and an `http` control page on a
non-localhost address cannot have the embedded `https` appspot viewer fetch its chunks. The
page explains which case you are in and falls back to "Open in new tab".

## Seeing where the server is working

A tile the server is still computing and one that came back empty look the same in a
viewer, and after a change of settings nothing says which tiles are the new ones yet. The
python viewer can show both: `Viewer(registry, url, computing=0.5)` keeps an annotation
layer named `computing` with a box on each tile of the layers shown that is not yet as it
will be:

| state | box | what it means |
| --- | --- | --- |
| computing | bright | asked for, and being made, at any stage |
| recomputing | bright | being made again: it was served before the dataset changed |
| waiting | faint | asked for half a second ago or more, nothing of it started yet |
| not yet updated | fainter | on screen before the dataset changed, not asked for since (for two minutes after the change) |
| not asked for yet | faintest | with `queued=True`: in view, and neither served as the dataset is now nor asked for: queued in the browser |

Boxes are coloured by dataset, in the registry's order, and name their dataset and state on
hovering. They go when the tile arrives, after a second at least, and the layer is redrawn
at most once a second: each redraw sends the viewer every box again, which it shows as a
flash. Hiding the `computing` layer stops the boxes and empties `tiles_now`; a dataset
named in the viewer's `unboxed` set (one only read from storage, say) is never boxed nor
counted. `Viewer.view_ready()` says how much of the view is made whether boxes are drawn
or not: per dataset shown, the `total` of its tiles in view and how many are `ready`
(served as the dataset is now, or in its cache). `Viewer.tiles_now` counts them per
dataset with its
colour, for a key beside the viewer; `viewer.tile_states` lists them.

The server knows a tile is wanted when the browser asks for it, and a browser asks a
server for a few chunks at a time and queues the rest. So, given `queued=True` (or with
its `queued` attribute set), the viewer also works out which tiles its view needs, from
its position, zoom, layout and size, as Neuroglancer picks them: at each level from the
coarsest down to the first whose voxels are no bigger than a screen pixel, the chunks each
cross-section cuts. Those not served as the dataset is now, nor asked for, are not asked
for yet: the coarsest first, nearest the centre first, 1500 at most. It is off by default,
as a view just opened is boxed all over. `Viewer.viewport` is the viewer's size in pixels,
1920 by 1080 unless a page showing it keeps it up to date; too big only adds boxes off
screen. A rotated view, or one that displays other than space, has none. Not yet updated
is drawn from what was served at the finest level in the minute before the change. Half a
second keeps quick tiles, such as a stored chunk read, from flickering.

The same tiles can go to [workers](caching.md#more-machines-chunkmirage-work):
`Viewer(..., share_view=True)` (or its `share_view` attribute) puts every tile its view
needs on the server's list of chunks wanted as soon as the view moves, and again every 10
seconds while it stays, coarsest and most central last so workers take them first
(`viewer.tell_wanted`). Otherwise workers hear of a new view only as the browser asks, a
few chunks at a time, and wait for the rest as it does.

`Viewer(..., compute_view=32)` (or its `compute_view` attribute) has the server itself start
on the view's tiles, that many at a time and the coarsest first, as soon as the view moves,
with or without workers. The browser's requests, six at a time, then find each chunk made or
under way. It pays where chunks share work that is done together, in batches: asked six chunks at a
time the batches stay small. Tiles of a view left
before they started are dropped.

## Sharing on your network

`chunkmirage serve` binds to all interfaces by default and prints URLs using the machine's
network address, so anyone on the same network can open the control page and the python
viewer:

```
control UI:    http://10.123.4.56:8000/ui
python viewer: http://10.123.4.56:41595/v/<token>/
```

Anyone who can reach the server can also edit its pipelines through `/api`. On a shared
network, start it with `--token <secret>` (or `CHUNKMIRAGE_TOKEN`): `/api/*` then needs the
token, and the printed control-page link carries it (`/ui?token=...`), which the page sends
on with every call. The datasets stay open to viewers, so a viewer link needs no token.
Without a token, `/api` still refuses changes a browser sends from another site's page:
any tab you have open could otherwise send them, since the server's CORS is open for the
viewers.

Editing a pipeline reads data, but writes nothing; code does. With `--allow-code`, specs
sent to `/api` may carry `python` ops, and whoever can send one runs code as you: on a
cluster node, every other user logged in to it can reach its `localhost` too. So
`--allow-code` always has a token, generated unless given one, printed in the control-page
link: the one link to keep to yourself, or give to someone you would let run code as you.
A page you visit cannot know it, so even a website that reaches your server through your
browser cannot send it code. A generated token is new at every start, so after a restart
open the newly printed link (a control page left open from before says so); `--token` or
`CHUNKMIRAGE_TOKEN` keeps one across restarts.

A machine that cannot connect to its own network address, as some VPN clients forbid (a
laptop at home), would print links that hang even on itself. So the server tries to reach
itself at that address first, and if it cannot, prints `localhost` links instead, with a
line saying so: they work on that machine, which on a VPN is all that could.

The python viewer works over plain `http` from anywhere on the network because it serves
its own Neuroglancer page from the same machine as the chunks.

The hosted appspot viewer is `https` and browsers block it from fetching
`http://10.x.x.x` ("mixed content"; only `localhost` is exempt). To use appspot from other
machines, start the server with `--https`. chunkmirage generates a self-signed certificate
whose subject alternative names cover the machine's IP, hostname and `localhost`. Each
browser has to trust it once: open the printed `https://…/` URL, accept the warning, then
open the viewer link. Neuroglancer's chunk fetches will otherwise fail silently.

The examples (`examples/swirl_demo.py`, `examples/fly_brain_registration.py`) do this by
default, so the links they print can be sent to anyone on the network: they bind every
interface, use the machine's IP, and serve https with that certificate. `--host 127.0.0.1`
keeps one local (plain http, `localhost` links); `--no-https` keeps plain http on the
network, where only the python viewer link works from other machines.

Edits are global: everyone viewing dataset `thresh` sees the same pipeline, and a slider
drag by one person changes it for all. For independent exploration, create a copy under
another name (`POST /api/datasets` with the same spec); upstream stages are shared through
the cache, so copies are nearly free.

## Transforms on the fly

Two cases, and they belong in different places:

* **Affine** (translate, rotate, scale, shear): Neuroglancer applies a per-layer affine
  transform on the client, editable live in the layer's *Source* tab, with no refetch and
  no server. Do not route these through chunkmirage.
* **Non-affine** (displacement fields, non-rigid registration, resampling into another
  dataset's grid): the client cannot do these. A
  [`scene://` source](formats.md#scene-sources-ome-zarr-06-transformations) resamples an
  image through OME-Zarr 0.6 transformations on the server, chunk by chunk. Editing the
  scene's transformations and `PUT`ting the dataset again changes the digest, and the
  viewer refetches as above. For a deformation you can change continuously, a
  [`warp://` source](formats.md#warp-sources-an-image-through-a-displacement-field) computes a swirl
  from coordinates, over a `t` axis of frames if you like; `examples/swirl_demo.py` plays
  it in the python viewer with its displacement field shown as an RGB layer. To have the
  field solved rather than given, a
  [`register://` source](formats.md#register-sources-deformable-registration-on-a-gpu)
  fits it on a GPU when it opens, in seconds; `PUT` the URL with another `smooth` or
  `grid` and the viewer shows the new registration moments later.
  `examples/register_demo.py` does this from a terminal prompt and compares fixed and
  registered in a shader on the viewer's GPU, with no refetch. Landmarks edited live in
  the viewer are on the [roadmap](../roadmap.md).

## For your own tooling

`GET /api/events` emits an initial `change` event and one per edit:

```
event: change
data: {"version": 7, "datasets": {"thr": {"digest": "75f2…", "sources": {"zarr3": "zarr3://…", …}}}}
```

Subscribe from JavaScript with `EventSource`, or from Python with `httpx` streaming. Fetch
`GET /api/neuroglancer?format=zarr3` for a complete viewer state containing every dataset.
