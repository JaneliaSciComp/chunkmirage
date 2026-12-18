# CLI

```
chunkmirage serve SOURCE [options]
chunkmirage ops
chunkmirage inspect SOURCE
chunkmirage schema [--out FILE]
```

`SOURCE` is anything chunkmirage reads: a stored array or multiscale group (zarr, N5,
precomputed; local, `s3://`, `gs://`, `http(s)://`), `file.h5::/dataset`, or a computed
`synthetic://`, `scene://`, `warp://`, `register://`, `stitch://`, `chunksizes://`, `stack://`
or `flip://` URL ([sources](../concepts/formats.md#sources)).

## `serve`

| option                | default                                   | meaning |
| --------------------- | ----------------------------------------- | ------- |
| `--name`              | `processed`                               | dataset name in URLs |
| `--op`, `-o`          |                                           | op spec, repeatable; `name:k=v,k=v` or JSON; a [`python` op](ops.md#your-own-python-the-python-op)'s `code=@file.py` (either form) is that file's text |
| `--raw` / `--no-raw`  | on                                        | also serve the unprocessed source as `raw`; shares the cache, appears as a second layer |
| `--chunk`             | source chunks                             | output chunk shape, e.g. `64,64,64` |
| `--select`            | none                                      | pin non-spatial axes, e.g. `c=1,t=0`: the pipeline sees that channel of that time point as a `z, y, x` volume (the spec's `select`) |
| `--axes-order`        | `stored`                                  | the order a stored array's axes come in (the spec's `axes_order`): `zyx` puts those named z, y and x last, for data stored x, y, z; or every axis name, e.g. `c,z,y,x` |
| `--mesh`              | none                                      | what the [mesh frontend](../concepts/formats.md#meshes-computed-when-fetched) meshes (the spec's `mesh`): `kind=surface,threshold=255` (an isosurface), `kind=terrain,exaggeration=2` (an elevation model), `level=N`, `lods=4` (levels of detail: finer meshes where the viewer zooms in); `''` for the defaults. The python viewer then shows the mesh too |
| `--host` / `--port`   | `0.0.0.0` / `8000`                        | bind address; without `--port`, the first free port from 8000 up; `--port 0`: any free port. The port is bound before anything is printed, so no other process can take it in between |
| `--ready-file`        | none                                      | once the server accepts connections, write `{"url", "port", "pid", "datasets", "neuroglancer"}` (`datasets`: each dataset's source URL in `--format`) to this file, whole; `-` prints it as one line on stdout. The file is removed when the server exits. For launchers that start a server and wait for its address (a cluster job, a test) |
| `--https`             | off                                       | serve https; a self-signed certificate is generated in `~/.cache/chunkmirage/` on first use (needs the `https` extra or the `openssl` CLI) |
| `--cert` / `--key`    | auto-generated                            | use your own certificate and key with `--https` |
| `--public-url`        | `http(s)://<lan-ip>:PORT`                 | address clients use in every printed link and layer URL; defaults to this machine's network address when binding `0.0.0.0`, `localhost` when binding `127.0.0.1`; set explicitly behind a tunnel or proxy. When binding `0.0.0.0`, the server first tries to reach itself at that address (a second at most): a VPN can refuse it, and then the links use `localhost`, which works on this machine only, and a line says so |
| `--cache-gb`          | `2.0`                                     | in-process chunk cache; `0` caches nothing |
| `--cache-dir`         | none                                      | a folder where the chunks of cached ops are kept between runs, and shared with every server and `chunkmirage work` given the same folder, each chunk computed by one of them ([caching](../concepts/caching.md#a-folder-kept-between-runs-and-shared-between-machines)) |
| `--cache-dir-gb`      | `0` (no bound)                            | bound on `--cache-dir`: the stages written longest ago are removed first |
| `--compressor`        | `blosc`                                   | how zarr v2 and v3 chunks are compressed: `blosc` (zstd with byte shuffle), `zstd`, `gzip` or `none`. blosc encodes a 16 MB float32 chunk in 30 ms where gzip takes 900 ms; use `gzip` for a client without blosc (Fiji and BigDataViewer read zarr through n5-zarr, which needs the native Blosc library; their N5 frontend stays gzip). In Python: `create_app(..., frontends=cli.frontends_for("gzip"))`, or the frontends' own `compressor` |
| `--source-cache-gb`   | `0.5`                                     | tensorstore's cache of decoded source chunks, one pool shared by every source the server reads |
| `--viewer`            | `https://neuroglancer-demo.appspot.com`   | viewer for the printed link |
| `--format`            | `zarr3`                                   | format of the printed source URLs and link: `n5`, `zarr`, `zarr3` or `precomputed` (every format is served regardless) |
| `--threads`           | `2 × CPUs` (min 40)                       | chunk requests computing at once; numpy/scipy/tensorstore release the GIL so this is the effective parallelism. The thread pool itself is larger, so requests waiting on queued work (GPU fits) hold no slot ([caching](../concepts/caching.md#order-of-work-and-requests-given-up-on)) |
| `--device`            | `cpu`                                     | where `warp://` and `scene://` resample: `cpu` (numpy and scipy), `cuda` or `cuda:N` (CuPy, the `cupy` extra), or `auto` (a GPU if CuPy sees one and can run on it, else the CPU, with a warning when it cannot). The GPU is tried at startup, so `cuda` on one CuPy cannot use (no CUDA headers, say) stops with the reason. On a GPU, chains of affines and sampled fields run there, the same code with CuPy and `cupyx.scipy.ndimage`, in single precision (values within a grey level of the CPU's, the same cache keys); any other step keeps a chunk on the CPU ([formats](../concepts/formats.md#warp-sources-an-image-through-a-displacement-field)). In Python: `chunkmirage.gpu.set_device` |
| `--resolver`          | none                                      | `module:function` building the pipeline for a dataset name nobody registered, on its first request ([API](api.md#datasets-resolved-by-name)) |
| `--token`             | `CHUNKMIRAGE_TOKEN`                       | require this token for `/api/*` (`Authorization: Bearer <token>` or `?token=`); datasets stay open; the printed control-page link carries it ([API](api.md)) |
| `--allow-code`        | off                                       | let pipelines sent to `/api` carry [`python` ops](ops.md#your-own-python-the-python-op), code the server runs as you; a token is generated (in the printed control-page link) unless `--token` is given, so code runs only for whoever holds it |
| `--workers`           | `1`                                       | uvicorn worker processes; each has its own registry and cache, so live edits reach only one: fixed pipelines only |
| `--server`            | `uvicorn`                                 | `uvicorn` is HTTP/1.1; `hypercorn` adds HTTP/2 over https (lifts the browser's 6-connections-per-host limit) but is experimental: check that chunks load in your browser |
| `--python-viewer`     | off                                       | also start a python-neuroglancer viewer whose layers follow live edits (needs the `viewer` extra) |
| `--ng-client`         | `bundled`                                 | client build for the python viewer: `bundled`, `appspot`, or a URL |
| `--viewer-host`       | same as `--host`                          | bind address of the python viewer; `0.0.0.0` lets other machines open it |
| `--viewer-port`       | random                                    | fixed port for the python viewer (handy for port forwarding) |

`serve` prints a source URL per dataset (`raw` included), a link to the `--viewer` site,
the control page (`/ui`, with the token when there is one), the control API URL and, with
`--python-viewer`, the viewer URL; the port and thread count when they differ from what
was asked for.

## `materialize`

```bash
chunkmirage materialize SOURCE OUT [--op ...] [--format zarr3] [--level N ...] [--box lo:hi]
```

Computes SOURCE through its ops and writes it to OUT as a frontend serves it, a stored
dataset of its own ([formats](../concepts/formats.md#a-dataset-written-to-a-store-python-and-the-command-line)).
Prints the counts as JSON (`chunks`, `written`, `skipped`, `bytes`, `seconds`) and each
batch's progress on stderr.

| flag | default | meaning |
| ---- | ------- | ------- |
| `OUT` | | a directory, or a `file://`, `gs://` or `s3://` URL |
| `--op`, `-o` | none | op spec, as for `serve` (repeatable) |
| `--format` | `zarr3` | `zarr3` (OME-Zarr 0.5), `zarr` (zarr v2, OME-Zarr 0.4, consolidated) or `n5` |
| `--level`, `-l` | every level | a level whose chunks to write (repeatable); every level's metadata is written |
| `--box` | all of it | level 0's voxels along the last axes, `lo:hi` each comma separated in C order; every level writes the same region on its own voxels, rounded out to whole voxels |
| `--extent` | `box` | `box`: each level an array of exactly the box, placed where it is (its translation moved by the box's corner), in chunks counted from that corner; `level`: the box's chunks, rounded out to whole chunks, in an array of the level's whole shape (several boxes in one store) |
| `--chunk`, `--select`, `--axes-order` | as for `serve` | output chunk shape; non-spatial axes pinned; the order of the axes |
| `--compressor` | blosc (zarr), gzip (n5) | as the format takes it |
| `--keep-empty` | off | also write chunks of nothing but zeros (left out otherwise: a reader takes a missing chunk as the fill value) |
| `--device` | `cpu` | where `warp://` and `scene://` resample, as for `serve` |
| `--cache-gb` | `2.0` | in-process chunk cache |

## `work`

```bash
chunkmirage work URL --cache-dir FOLDER [--threads 8] [--ahead 2] [--device cpu]
```

Helps the server at `URL`, started with the same `--cache-dir`: computes the chunks its
clients ask for, and those around them, into the folder, where the server finds them
([caching](../concepts/caching.md#more-machines-chunkmirage-work)). Run it on as many
machines as you have, at any time; stop it with Ctrl-C.

| Option | Default | Meaning |
|---|---|---|
| `--cache-dir` | required | the server's `--cache-dir` |
| `--threads` | `8` | chunks computed at once |
| `--ahead` | `2` | chunks around those asked for that are computed too, once those are done; `0`: only those asked for |
| `--device` | `cpu` | where `warp://` and `scene://` resample, as for `serve` |
| `--cache-gb` / `--source-cache-gb` | `2.0` / `0.5` | as for `serve` |
| `--token` | none | the server's `--token` |
| `--plugin` | none | a module to import first, for ops or sources it registers that are not installed as entry points; repeatable |

## `ops`

Lists registered ops with halo, cache flag and parameters.

## `inspect`

Prints shape, chunks, dtype, voxel size, units and axes per scale level as chunkmirage sees
them, which is useful for checking metadata detection before serving.

## `schema`

Prints the JSON Schema of what chunkmirage exchanges: `PipelineSpec`, each registered op's
parameters (tagged with its `op` name, and their union `OpSpec`), `RegisterParams`, the
query of a [`register://`](../concepts/formats.md#register-sources-deformable-registration-on-a-gpu)
URL, and `StitchParams`, a [`stitch://`](../concepts/formats.md#stitch-sources-tiles-stitched-by-interest-points-and-ransac) one's. `--out FILE` writes it instead. The browser engine (`web/`) generates its TypeScript
types and form defaults from the copy in `web/engine/src/generated/`, so the two engines share one
definition; `tests/test_schema.py` keeps that copy current, and CI checks the generated types.
