# Demos

## In the browser, nothing to install

[▶ Open the gallery](https://janeliascicomp.github.io/chunkmirage/browser/){ .md-button .md-button--primary }

**[The gallery](https://janeliascicomp.github.io/chunkmirage/browser/)** lists demos that run
entirely in your browser (Chrome, Edge or Safari 26, for WebGPU and service workers). Images
are read from their public buckets and every chunk on screen is computed in the page when
the viewer asks for it; nothing is uploaded or precomputed. Each card also shows the
command that serves the same from Python (`chunkmirage serve`, or one of the example
scripts), for Neuroglancer, Fiji, napari or a dask script.

| demo | what is computed per chunk | data |
| ---- | -------------------------- | ---- |
| [Fly brain templates](https://janeliascicomp.github.io/chunkmirage/browser/register.html) | the moving brain resampled through a field solved on your GPU | OME-Zarr RFC-5 examples |
| [EASI-FISH rounds](https://janeliascicomp.github.io/chunkmirage/browser/register.html?fixed=https://janelia-data-examples.s3.amazonaws.com/fly-efish/NP31_R2_20240119/NP31_R2_1_1_SS00090_Spab_546_Nplp1_647_1x_Central.zarr/0&moving=https://janelia-data-examples.s3.amazonaws.com/fly-efish/NP31_R2_20240119/NP31_R2_2_1_SS00090_FMRFa_546_Proc_647_1x_Central.zarr/0&refine=3&iterations=100,40,40,40&window=15,31,31,31) | an affine found, a field solved, finer fields fitted where you zoom | Janelia EASI-FISH, rounds 1 and 2 |
| [Los Angeles fires, any reader](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=fires) | burn severity (dNBR) by `normalized_difference` from two Sentinel-2 passes, before and after the Palisades and Eaton fires; read by your pick of Neuroglancer, OpenLayers (as GeoZarr) or GDAL itself in WebAssembly (as zarr v2), which writes a georeferenced GeoTIFF to download | Sentinel-2 L2A, 2 January and 1 February 2025 |
| [Six tiles stitched by RANSAC](https://janeliascicomp.github.io/chunkmirage/browser/stitch.html) | interest points in every overlap, matches, RANSAC and the global fit (rerun as you move a setting, with inliers and rejected matches drawn), then each fused chunk: `chunkmirage_contrib.stitching`, as `stitch://` runs it | BigStitcher-Spark's stitching example, a larval fly CNS |
| [Organelle contact sites](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=contacts) | the mitochondria and ER predictions thresholded at 128 (mitochondria labelled), and `contacts` then `label` on the two, stacked and flipped into the EM's frame | OpenOrganelle jrc_hela-2 |
| [A fly brain zoomed out from its chunks' sizes](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=chunk-sizes) | nothing decoded for the coarse levels: each chunk's compressed size read from the shard indexes ([`chunksizes://`](concepts/formats.md#chunk-size-sources-a-sharded-volumes-coarse-levels-from-its-indexes)), one voxel per 64³ chunk (512 nm) and one per 8³ chunks (4 µm), as the levels under the finest; three layers of one view, shown one at a time: that, the stored pyramid, and the finest level alone (a spec's `levels`), the stored levels passed to Neuroglancer untouched | Janelia FlyEM hemibrain, 8 nm FIB-SEM in JPEG chunks in Neuroglancer precomputed shards |
| [Single mRNA molecules](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=spots) | `spots` on both FISH channels | Janelia EASI-FISH, fly central brain |
| [Count the nuclei with your own Python](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=nuclei) | a [`python` op](reference/ops.md#your-own-python-the-python-op) the page opens with, editable: the DAPI channel smoothed, thresholded, labelled and counted (the count printed under the code), the whole volume as one chunk so the labels are whole, with sliders for the smoothing, the threshold and the smallest nucleus; a watershed at the end of the code, commented out, splits touching nuclei (about 10 s in the page) | IDR idr0062A image 6001240, an OME-Zarr sample at EMBL-EBI: lamin B1 and DAPI |
| [Follow nuclei through two days](https://janeliascicomp.github.io/chunkmirage/browser/track.html) | not chunks but lineages: each nucleus double-clicked is followed frame by frame by its overlap with the next frame's nuclei (`chunkmirage_contrib.tracking`, one call a frame), reading only a box around it from each; when one collapses into mitosis and is lost, the new nuclei that appear near where it was (labels nothing covered the frame before) are guessed to be its daughters and followed too, a guess the segmentation cannot confirm; volumes plotted as frames come in; the nuclei followed served as a segmentation of their own, made per chunk from the bucket's (each lineage one segment in every frame, where the bucket numbers nuclei afresh in each), served again as tracking fills in frames the viewer has | Allen Institute for Cell Science, Dixon et al. 2024: hiPS colony time-lapse, lamin B1 and nuclear segmentation |
| [A 3-D fractal to zoom into forever](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=mandelbulb) | the Mandelbulb itself, `synthetic://mandelbulb` (its slice through a `python` op you can edit: lines to uncomment draw it as contour lines or as segments, keep only the slow escapes, turn it inside out or blur it), computed by chunkmirage's synthetic source in the page's workers (nothing is read): a slice to zoom into, finer levels iterating more, and the bulb volume rendered, finer levels loading as you zoom into it (a 3-D panel's depth of 2 view heights and 512 samples: Neuroglancer picks one level for the whole depth) | computed: an array 2^28 voxels across, 21 levels |
| [The Mandelbulb as a solid surface that sharpens as you zoom](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=mesh-bulb) | a multi-resolution mesh: four levels of detail (the bulb at 256³ to 2048³), each node marching cubes over a chunk of `synthetic://mandelbulb`, Draco-encoded and padded, made when Neuroglancer asks for its bytes; zoom in and finer nodes replace the ones in view | computed: levels 17 to 20 |
| [Shackleton crater's rim in 3-D](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=mesh-moon) | a terrain mesh of NASA's 5 m elevation (two triangles per 20 m cell), each fragment made when fetched, beside the elevation as stored | LOLA south-pole elevation, Shackleton rim |
| [Where to land at the Moon's south pole](https://janeliascicomp.github.io/chunkmirage/browser/map.html?card=moon) | `hillshade` (the sun's direction and height at sliders, computed again for the tiles on screen) and `slope` (ground under a chosen slope coloured by the map) on 5 m elevation, any of 26 sites; drawn by OpenLayers, not Neuroglancer, reading the page's chunks as GeoZarr, fitted to the site so everything on screen is computed | NASA's LOLA south-pole elevation maps (Barker et al.), cloud-optimized GeoTIFFs |
| [Hurricanes' cold wakes](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=hurricanes) | `diff` along time: each day's sea temperature minus the day before's; beside it the temperature itself, shifted from kelvin to °C by `scale` | NASA MUR sea-surface temperature, 2002 on, 0.01° |
| [Gulf Stream fronts](https://janeliascicomp.github.io/chunkmirage/browser/pipeline.html?card=fronts) | `gradient` along latitude and longitude, smoothed over 3 km first (`sigma`): two channels, coloured by the direction warmer water lies in and brightened by how fast it warms; the op returns only the interior it can compute, as a model does | NASA MUR sea-surface temperature, 15 February 2018 |
| A solar flare (Python only) | `diff` along time on NASA's SDO images of the sun; the gallery shows its command, since NASA's bucket allows no browser page to read it | SDO machine-learning dataset, AIA 171 Å |
| [cellmap-flow in the browser](https://janelia-cellmap.github.io/cellmap-flow/app/?dataset=https://janelia-cosem-datasets.s3.amazonaws.com/jrc_mus-liver/jrc_mus-liver.zarr/recon-1/em/fibsem-uint8&model=setup_53) | another project's page on chunkmirage's browser engine ([design](design.md#another-page-on-the-engine)): a model's predictions, an ONNX export of one of cellmap's networks run on your GPU through WebGPU, each chunk as it comes on screen, the level shown first, kept while the postprocessing changes; its server mode serves the same from a cluster's GPUs through chunkmirage's server | OpenOrganelle jrc_mus-liver (mouse liver, FIB-SEM) with the mitochondria model `setup_53`; any OME-Zarr volume with CORS |

The pipeline demos run chunkmirage's own Python in the page: Pyodide (Python compiled to
WebAssembly, with numpy, and scipy only for pages whose ops import it) loads the package's
ops and `chunkmirage.fused`, the code a server's pipeline stage runs, in a few web workers
(4 to 7 s, once). Meanwhile the page opens the data and starts the viewer, whose first
requests wait for Python; a package an op imports unannounced is loaded when it first does. One reader worker
reads the images in TypeScript, as the Python sources do (OME-Zarr through zarrita, N5
itself, xarray-written zarr with its coordinates and CF packing, cloud-optimized GeoTIFFs,
`stack://`, `flip://` and `chunksizes://`),
decoding each store chunk once for the page; the page hands a worker the block a chunk
needs and gets the chunk back. `tests/test_fused.py` checks that a chunk computed this way equals the pipeline's.
On an RTX 2080 Ti workstation the contact-sites view filled in about 40 s, a spot or
contact block taking 0.05 to 0.13 s in Python; chunks the viewer gave up on before their
turn are dropped unrun, as the server drops them. Sources the workers compute themselves (`synthetic://`) skip the reader: a worker
describes the source's levels, and generates each padded block where it computes the
chunk.

**Your own Python.** Every demo tagged ✎ in the gallery has a *Your Python* panel: pick a
layer and add a [`python` op](reference/ops.md#your-own-python-the-python-op), edited live
([interactivity](concepts/interactivity.md#your-own-python-edited-live)). The code gets the
layer's data (*as read*, or *after* the demo's ops) and the layer shows what it returns: pick
a layer as read to start from the data, or one after ops to change their result. The nuclei
and fractal demos start with code to edit. Under the code, *Ask a model to write it* writes
it from a request, with your own key for Claude, OpenAI, Gemini and others, or Ollama on your
computer.
A demo is an entry of `web/viewer/src/cards.ts`:
views (each a pipeline spec: source, `select`, ops, chunks), a Neuroglancer layout and,
if it starts with some, the Python of its code panel (`code`, after one view's ops), or
for a map demo (`map.html`) OpenLayers layers, styles and sliders. The stitch page
(`stitch.html`) runs `chunkmirage_contrib.stitching`'s steps in the same workers, one call each, and
serves its fused volume as a view whose chunks it computes itself; the track page
(`track.html`) runs `chunkmirage_contrib.tracking`'s step a frame at a time on boxes its reader reads
at each timepoint (a read can pick its own entry of a source's other axes, `{t: 12}`). The pages share the
engine (`web/engine/src/engine.ts`), which serves the views as OME-Zarr and as
[GeoZarr](concepts/formats.md#geozarr-for-map-clients-browser-engine), and a view read as
stored from a precomputed volume
[as precomputed](concepts/formats.md#precomputed-for-stored-levels-passed-through-browser-engine),
its stored levels passed to Neuroglancer untouched.

The hurricanes card shows the date at the viewer's position, and what the storms were doing
that day, beside the viewer (which shows time only in seconds); its play button steps a
day a second. It reads MUR, NASA's daily 1 km sea temperature of every ocean
(6443 × 17999 × 36000 values), which has one resolution in 65 MB tiles of 5 days × 18° ×
36°: it opens zoomed in on Katrina's track inside one tile, one download per 5 days, and zoomed out to the
globe the viewer would fetch every tile at full resolution. Its contact-sites card starts
from OpenOrganelle's predictions rather than its published segmentations, which are stored
in 512³ blocks (268 MB decoded) at full resolution; `examples/contact_sites.py
--segmentations` uses those from Python, next to OpenOrganelle's published contact sites.

## From Python, Fiji and napari

| script | shows | needs |
| ------ | ----- | ----- |
| `examples/contact_sites.py` | the contact-sites demo served by Python, recomputing at a prompt; `--segmentations` starts from OpenOrganelle's segmentations and shows its published contact sites too | `uv sync --extra all` |
| `examples/fish_spots.py` | the spots demo served by Python, thresholds at a prompt | `uv sync --extra all` |
| `examples/hurricane_wakes.py` | the hurricanes demo served by Python, any date and place, the lag at a prompt | `uv sync --extra all` |
| `examples/model_at_one_resolution.py` | the shape of a live-inference op: a stand-in network that reads 8 nm voxels and writes two channels of 16 nm ones, served over OpenOrganelle's HeLa EM with the coarser levels downsampled from what it made ([ops at one resolution](concepts/pipelines.md#ops-at-one-resolution)) | `uv sync --extra all` |
| `examples/solar_flares.py` | the running difference of NASA's SDO images of the sun (no browser access to that bucket, so Python only), on the X1.6 flare of 10 September 2014 | `uv sync --extra all` |
| `examples/fly_brain_registration.py` | the fly templates through their published OME-Zarr 0.6 transformations (`scene://`) | `uv sync --extra all` |
| `examples/track_nucleus.py` | a nucleus and its descendants followed through the colony time-lapse (`tracking.lineage`), volumes per frame written as CSV (the track page's work, from Python) | `uv sync --extra all` |
| `examples/register_demo.py` | a deformable registration solved as the source opens, re-solved as you type settings | `uv sync --extra all --extra gpu` (or `--extra cpu`) |
| `examples/swirl_demo.py` | a procedural deformation and its field, animated on a time axis | `uv sync --extra all` |
| `examples/demo.py` | one small volume served in every format at once, with a shared cache | `uv sync` |
| `examples/dask_source.py` | a lazy dask array served as a pyramid, a threshold on top: each chunk a viewer asks for computes only the dask chunks under it, and any Python array can be a source the same way | `uv sync`, run with `uv run --with dask` |
| `examples/quickstart.py` | the library in thirty lines: a cached blur, a threshold, a server | `uv sync` |
| `examples/fiji_follow.groovy` | Fiji following a server: its datasets in one BigDataViewer, their chunks fetched again on every edit of a pipeline (the server's event stream, listened to from Fiji's script editor; [how](concepts/interactivity.md#making-the-viewer-refetch)); asks for the server's link and the datasets to open, the only things that change between servers | Fiji with the N5 Viewer plugin; paste into the script editor (`[`), *Language > Groovy* |
| `examples/napari_follow.py` | napari following a server the same way: its datasets as layers, refreshed on every edit; the link and the datasets on the command line | `uv run --with "napari[all]" --with napari-ome-zarr examples/napari_follow.py <link> raw processed` |

Each prints a viewer link; see [Getting started](getting-started.md) for the basics.
