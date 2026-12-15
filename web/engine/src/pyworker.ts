// A pipeline worker: chunkmirage's own Python (its ops and chunkmirage.fused, the code a
// server's pipeline stage runs) in Pyodide. The page has it plan the views it serves, then
// hands it each chunk's input region (read by the page's reader) and gets back the bytes a
// zarr v3 chunk holds, computed as the Python server computes it. A page of another project
// writes its own Python beside the package's (Engine.start's `modules`) and calls it by module
// path (chunkmirage.calls).
/// <reference types="vite/client" />
import { callPython, Turns, type PyCallable } from "./pycall.ts";  // with its extension: Node's runner (npm test) resolves no other
import { made, module as webgpu } from "./webgpu.ts";
import "./contrib/correlate.ts";  // registers the shaders of chunkmirage_contrib.webgpu
import type { Answer, Plan, Printed, Took, ToPyWorker } from "./types";

export const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
// chunkmirage's Python, as text, for Pyodide: python/ beside this package, which python.js
// copies from the Python package's src/ (the files it lists, and why) for a build and for
// npm. The two packages' __init__s are stubs: the real ones import the server and tensorstore.
const PY = import.meta.glob("../python/**/*.py", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const FILES: Record<string, string> = {
  ...Object.fromEntries(Object.entries(PY).map(([path, text]) => [path.slice("../python/".length), text])),
  "chunkmirage/__init__.py": '"""chunkmirage\'s engine, for the browser."""\n',
  "chunkmirage/sources/__init__.py": '"""The sources the browser computes itself."""\n',
};
const GLUE = `
import json
import numpy as np
from chunkmirage import fused
from chunkmirage.core import ArrayInfo, Box
from chunkmirage.ops import op_from_spec
import chunkmirage_contrib.ops  # noqa: F401  registers the shipped ops
import chunkmirage_contrib.webgpu  # noqa: F401  registers the WebGPU arrays' filters (gpu.ndimage)

VIEWS = {}
SOURCES = {}

def describe(url):
    from chunkmirage_contrib.sources.synthetic import open_synthetic
    ms = SOURCES.setdefault(url, open_synthetic(url))
    i = ms[0].info
    return json.dumps({
        "dtype": i.dtype.name, "channels": 1,
        "axes": [{"name": a, "unit": u} for a, u in zip(i.axes, i.units)],
        "levels": [{"shape": list(l.info.shape), "voxel": list(l.info.voxel_size), "origin": list(l.info.translation)} for l in ms],
    })

def _info(shape, dtype, chunk, voxel, origin=None, unit=""):
    n = len(shape)
    axes = (("c",) if n == 4 else ()) + ("z", "y", "x")
    return ArrayInfo(shape=tuple(shape), dtype=np.dtype(dtype), chunk_shape=tuple(shape[: n - 3]) + tuple(chunk),
                     voxel_size=(1.0,) * (n - 3) + tuple(voxel), units=(unit,) * n, axes=axes,
                     translation=None if origin is None else (0.0,) * (n - 3) + tuple(origin))

def plan(view, ops, shape, dtype, chunk, voxel, source=None):
    ops = [op_from_spec(s) for s in json.loads(ops)]
    info = _info(list(shape), dtype, list(chunk), list(voxel))
    if any(op.input_voxel_size() is not None for op in ops) or any(abs(r - 1) > 1e-9 for r in fused.scale(info, ops)):
        raise ValueError("this page runs ops on every level, each on its level's grid: one that reads at a "
                         "voxel size of its own, or changes the grid (downsample), runs from Python")
    out, lead, halo = fused.plan(info, ops)
    if source:
        describe(source)
    VIEWS[view] = (ops, dtype, list(chunk), source)
    added = list(out.shape[: out.ndim - len(halo)])  # leading axes the ops add (a model's channels)
    controls = {i: [c.model_dump() for c in op.directives.controls] for i, op in enumerate(ops) if op.name == "python"}
    return json.dumps({"dtype": out.dtype.name, "kind": out.kind, "lead": lead, "halo": list(halo), "ndim": out.ndim,
                       "added": added, "controls": controls})

def _mesh(m, result, box, shape, dtype, chunk, voxel, origin, unit):
    """legacy: a fragment (Neuroglancer's encoding). octree: from the whole coarsest level,
    the multi-resolution nodes (level, z, y, x each), header (count, fragment bytes,
    quantization bits) first, then the index. node: a node's mesh, header (vertices,
    triangles) then both as uint32, for the page to encode with Draco."""
    import struct
    from chunkmirage import meshes
    mode, levels = m.pop("mode", "legacy"), m.pop("levels", None)
    m.pop("raw", None)
    spec = meshes.MeshSpec(**{k: v for k, v in m.items() if k not in ("core_lo", "core_hi")})
    info = _info(list(shape), dtype, chunk, list(voxel), list(origin), unit)
    if mode == "mask":  # part of the coarsest level: inside or not, and the surface band, on
        # the part's core (the box the page asked for has a border of meshes.BAND around it)
        core = Box(tuple(m.pop("core_lo")), tuple(m.pop("core_hi")))
        grown = [min(a, meshes.BAND) for a in core.start]
        if any(g < meshes.BAND and b + g != a for g, a, b in zip(grown, core.start, box.start)):
            raise ValueError("a mask part needs a border of meshes.BAND voxels")
        inside = np.asarray(result) >= spec.threshold
        return np.ascontiguousarray(inside[core.slices()], np.uint8).tobytes() + meshes.surface_band(inside, core).astype(np.uint8).tobytes()
    if mode == "node":
        v, f = meshes.multires_fragment(spec, result, box, info, chunk)
        return struct.pack("<II", len(v), len(f)) + v.astype("<u4").tobytes() + f.astype("<u4").tobytes()
    return meshes.fragment(spec, result, box, info)

def octree(band, shape, mesh, chunk, unit):
    """A multi-resolution mesh's nodes (level, z, y, x each; header: their count, the
    fragments' size and the quantization bits) and index, from the whole coarsest level's
    surface band (uint8, 1 near the surface; meshes.surface_band)."""
    import struct
    from chunkmirage import meshes
    m = json.loads(mesh)
    m.pop("mode", None)
    levels = m.pop("levels")
    spec = meshes.MeshSpec(**{**m, "threshold": 1})  # the mask is inside or not
    infos = [_info(l["shape"], "uint8", list(chunk), l["voxel"], l["origin"], unit) for l in levels]
    block = np.frombuffer(band.to_py(), np.uint8).reshape(tuple(shape))
    lods = meshes.lod_levels(infos, spec)
    nodes = meshes.multires_nodes(spec, block, infos, list(chunk))
    flat = np.array([[lv, *n] for lv, ns in zip(lods, nodes) for n in ns], "<i4").reshape(-1, 4)
    head = struct.pack("<III", len(flat), meshes.FRAGMENT_BYTES, meshes.BITS)
    return head + flat.tobytes() + meshes.multires_index(nodes, infos, lods, list(chunk))

def compute(view, level, data, read_shape, in_lo, in_hi, out_lo, out_hi, full_shape, voxel, origin=None, mesh=None, unit=""):
    ops, dtype, chunk, source = VIEWS[view]
    full = tuple(full_shape)
    lead = len(full) - 3
    in_box = Box((0,) * lead + tuple(in_lo), full[:lead] + tuple(in_hi))
    if mesh is not None and json.loads(mesh).get("raw"):  # the page's own mask: no ops to run
        result = np.frombuffer(data.to_py(), np.uint8).reshape(tuple(read_shape))
        return _mesh(json.loads(mesh), result, Box(tuple(out_lo), tuple(out_hi)), full[lead:], "uint8", chunk, voxel, origin, unit)
    if data is None:  # a source computed here: the padded block, as a server stage reads it
        block = SOURCES[source][level].read_padded(in_box, edge=True)
    else:
        block = np.frombuffer(data.to_py(), dtype=np.dtype(dtype)).reshape(tuple(read_shape))
        block = fused.pad_edge(block, in_box, full)
    out, _, halo = fused.plan(_info(full, dtype, chunk, list(voxel)), ops)  # the level's voxels: for_level
    added = out.shape[: out.ndim - len(halo)]  # leading axes the ops add, whole in every chunk
    out_box = Box((0,) * len(added) + tuple(out_lo), tuple(added) + tuple(out_hi))
    result = fused.run(ops, block, in_box, out_box, out, halo)
    if mesh is not None:  # a mesh of these voxels, not a chunk
        return _mesh(json.loads(mesh), result, Box(tuple(out_lo), tuple(out_hi)), full[lead:], out.dtype.name, chunk, voxel, origin, unit)
    # a zarr chunk is always whole: one at the edge of the array is padded with the fill value
    result = np.pad(result, [(0, 0)] * len(added) + [(0, c - n) for c, n in zip(chunk, result.shape[len(added):])])
    return np.ascontiguousarray(result).astype(result.dtype.newbyteorder("<"), copy=False).tobytes()
`;

const STEPS = `
def call(fn, args, arrays):
    """One step of a page's work in chunkmirage_contrib.stitching (the stitch page) or
    chunkmirage_contrib.tracking (track_*: the track page): JSON in, JSON (or a chunk's bytes) out,
    arrays as raw bytes. Or, named pkg.mod:fn, a function of the page's own modules (Engine.start's
    modules), called as chunkmirage.calls says: JSON, bytes, or JSON with arrays out."""
    if ":" in fn:
        from chunkmirage import calls
        return calls.call(fn, args, [a.to_py() for a in arrays])
    if fn.startswith("track_"):
        return _track(fn, json.loads(args), arrays)
    from chunkmirage_contrib import stitching as S
    a = json.loads(args)
    p = S.StitchParams(**a.get("params", {}))
    if fn == "tiles":
        return json.dumps(S.tiles_from_bdv(a["xml"], a["base"], a["channel"]))
    if fn == "overlaps":  # each overlap, and the region of each of its two tiles that holds it
        out = []
        for i, j, lo, hi in S.overlaps(a["tiles"], p.margin):
            out.append({"tiles": [i, j], "lo": lo.tolist(), "hi": hi.tolist(),
                        "regions": [S.region(a["tiles"][t], p.level, lo, hi) for t in (i, j)]})
        return json.dumps(out)
    if fn == "points":
        block = np.frombuffer(arrays[0].to_py(), np.dtype(a["dtype"])).reshape(a["shape"])
        pts = S.points_in(a["tile"], p.level, block, a["start"], a["voxel"], a["lo"], a["hi"], p)
        return json.dumps(pts.round(3).tolist())
    if fn == "register":
        found = S.register(a["tiles"], a["points"], p, a.get("fixed", 0))
        found["grids"] = S.grids(a["tiles"], found["placements"])
        found["reference"] = S.compare(a["tiles"], found["placements"])
        return json.dumps(found)
    if fn == "regions":  # where each tile holds voxels [lo, hi) of a fused level
        lo, hi = S.scene_box(a["grid"], a["lo"], a["hi"])
        return json.dumps([S.region(t, a["level"], lo, hi, pl) for t, pl in zip(a["tiles"], a["placements"])])
    if fn == "fuse":
        blocks, k = [], 0
        for r in a["regions"]:
            if r is None:
                blocks.append(None)
                continue
            shape = [b - s for s, b in zip(*r)]
            blocks.append((np.frombuffer(arrays[k].to_py(), np.dtype(a["dtype"])).reshape(shape), r[0]))
            k += 1
        out = S.fuse(a["tiles"], a["placements"], a["level"], a["grid"], a["lo"], a["hi"], blocks, p.blend, a["dtype"])
        out = np.pad(out, [(0, c - n) for c, n in zip(a["chunk"], out.shape)])  # zarr chunks are whole
        return np.ascontiguousarray(out).astype(out.dtype.newbyteorder("<"), copy=False).tobytes()
    raise ValueError(f"no stitching step {fn}")

def _track(fn, a, arrays):
    from chunkmirage_contrib import tracking as T
    block = lambda k: np.frombuffer(arrays[k].to_py(), np.dtype(a["dtype"])).reshape(a["shape"])
    if fn == "track_measure":  # the object at its first frame, in a block from a.start
        return json.dumps(T.measure(block(0), a["label"], a["start"], a["voxel"]))
    if fn == "track_step":  # the object from the frame before (block 0) in the next (block 1)
        return json.dumps(T.step(block(0), a["label"], block(1), a["start"], a["voxel"]))
    if fn == "track_newborns":  # new labels near a mother lost to mitosis: blocks of the frame before and this
        return json.dumps(T.newborns(block(0), block(1), a["start"], a["voxel"], a["centre"], a["within"], a["min_volume"]))
    raise ValueError(f"no tracking step {fn}")
`;

const ctx = self as unknown as DedicatedWorkerGlobalScope;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let py: any = null;
let loaded: Promise<void> | null = null;
let computing: Omit<Printed, "print"> | null = null;  // the chunk being computed, for what it prints
const turns = new Turns();  // one message's Python at a time, a call waiting in run_sync included (pycall.ts)
/** One of the glue's functions, to call with callPython. */
const glue = (name: string) => py.globals.get(name) as PyCallable;

async function load(packages: string[] = [], modules: Record<string, string> = {}) {
  const mod = await import(/* @vite-ignore */ `${PYODIDE}pyodide.mjs`);
  py = await mod.loadPyodide({ indexURL: PYODIDE });
  // what a view's Python prints, to the page, with the chunk it was computing
  py.setStdout({ batched: (line: string) => { if (computing) ctx.postMessage({ print: line, ...computing } satisfies Printed); } });
  // with the packages the page's ops declare; any other when first imported (withPackages)
  await py.loadPackage(["numpy", "pydantic", ...packages]);
  // and the page's own modules beside them, on the same path (a package's __init__.py among them)
  for (const [path, text] of Object.entries({ ...FILES, ...modules })) {
    py.FS.mkdirTree(`/chunkmirage/${path.slice(0, path.lastIndexOf("/"))}`);
    py.FS.writeFile(`/chunkmirage/${path}`, text);
  }
  py.registerJsModule("chunkmirage_webgpu", webgpu);  // the GPU for chunkmirage.webgpu's arrays
  py.runPython(`import sys; sys.path.insert(0, "/chunkmirage")\n${GLUE}\n${STEPS}`);
}

/** Each view's output dtype, the leading axes its ops consume and the halo they need, and
 * the leading axes they add (channels). */
async function plan(views: Extract<ToPyWorker, { type: "plan" }>["views"], packages?: string[], modules?: Record<string, string>) {
  if (!py) await (loaded ??= load(packages, modules));
  const out: Record<string, Plan> = {};
  for (const [id, v] of Object.entries(views)) {
    // what a python op's code imports (scipy, scikit-image, ...), as Pyodide has it
    for (const o of v.ops) if (o.op === "python" && typeof o.code === "string") await py.loadPackagesFromImports(o.code);
    const p = JSON.parse(py.globals.get("plan")(id, JSON.stringify(v.ops), v.shape, v.dtype, v.chunk, v.voxel, v.source));
    if (p.halo.length !== 3 || p.added.length > 1) {
      throw new Error(`view ${id}: a viewer shows three-axis volumes, with one channel axis at most; its ops leave ${p.ndim} axes`);
    }
    out[id] = p;
  }
  return out;
}

/** A page's step (stitching, tracking, or its own Python by module path): JSON back, a
 * chunk's bytes, or JSON with arrays (`{value, arrays}`), the buffers to transfer beside it. */
async function step(m: Extract<ToPyWorker, { type: "call" }>): Promise<{ value: unknown; transfer: ArrayBuffer[] }> {
  if (!py) await (loaded ??= load());
  const arrays = (m.arrays ?? []).map((b) => new Uint8Array(b));
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const js = await withPackages(async (): Promise<string | Uint8Array | [string, Uint8Array[]]> => {
    const out = await callPython<any>(glue("call"), [m.fn, m.args, arrays]);
    if (typeof out === "string") return out;
    try { return out.toJs(); } finally { out.destroy(); }
  });
  if (typeof js === "string") return { value: JSON.parse(js), transfer: [] };
  const buffer = (b: Uint8Array) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
  if (js instanceof Uint8Array) { const body = buffer(js); return { value: body, transfer: [body] }; }
  const bodies = js[1].map(buffer);
  return { value: { value: JSON.parse(js[0]), arrays: bodies }, transfer: bodies };
}

/** The Pyodide package that provides the module `name`, by Pyodide's lockfile: what the ops
 * and a page's own Python import inside their functions is loaded the first time they do,
 * so most demos never load scipy's 30 MB, nor a mesh scikit-image's. */
function provider(name: string): string | undefined {
  return (Object.values(py.lockfile.packages) as { name: string; imports: string[] }[]).find((p) => p.imports.includes(name))?.name;
}
const loading = new Map<string, Promise<void>>();

/** `call()`, again after loading what it failed to import: a package not loaded yet, or one
 * imported while it was still being installed (whose half-imported modules are dropped). */
async function withPackages<T>(call: () => T | Promise<T>): Promise<T> {
  for (let tries = 0; ; tries++) {
    try { return await call(); } catch (e) {
      const text = String((e as Error)?.message ?? "");
      const name = (/No module named '(\w+)/.exec(text) ?? /`(\w+)` install you are using seems to be broken/.exec(text))?.[1];
      const pkg = name && provider(name);
      if (!name || !pkg || tries > 1) throw e;
      if (!loading.has(name)) loading.set(name, py.loadPackage([pkg]));
      await loading.get(name);
      py.runPython(`import sys\nfor m in [m for m in sys.modules if m == "${name}" or m.startswith("${name}.")]: del sys.modules[m]`);
    }
  }
}

// Draco's own encoder, compiled for the web: a multi-resolution mesh's fragments are Draco
const DRACO = "https://cdn.jsdelivr.net/gh/google/draco@1.5.7/javascript/";
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let draco: Promise<any> | null = null;
function loadDraco() {
  return draco ??= (async () => {
    const text = await (await fetch(`${DRACO}draco_encoder.js`)).text();
    const factory = new Function(`${text}\nreturn DracoEncoderModule;`)();
    return factory({ locateFile: (f: string) => DRACO + f });
  })();
}

/** A node's mesh (header, then uint32 vertices and triangles, from chunkmirage.meshes) as a
 * Draco fragment, its integer positions kept as they are, padded to `size` bytes. */
async function encodeNode(raw: Uint8Array, size: number, bits: number): Promise<ArrayBuffer> {
  const head = new DataView(raw.buffer, raw.byteOffset, 8), nv = head.getUint32(0, true), nf = head.getUint32(4, true);
  const out = new Uint8Array(size);
  if (!nf) return out.buffer;
  const M = await loadDraco();
  const verts = new Uint32Array(raw.slice(8, 8 + nv * 12).buffer), faces = new Uint32Array(raw.slice(8 + nv * 12).buffer);
  const encoder = new M.Encoder(), builder = new M.MeshBuilder(), mesh = new M.Mesh(), data = new M.DracoInt8Array();
  try {
    builder.AddFacesToMesh(mesh, nf, faces);
    builder.AddFloatAttributeToMesh(mesh, M.POSITION, nv, 3, new Float32Array(verts));
    encoder.SetAttributeExplicitQuantization(M.POSITION, bits, 3, [0, 0, 0], 2 ** bits - 1);  // the integers as they are
    encoder.SetSpeedOptions(3, 3);
    const n = encoder.EncodeMeshToDracoBuffer(mesh, data);
    if (n > size) throw new Error(`a mesh fragment took ${n} bytes, over ${size}`);
    for (let i = 0; i < n; i++) out[i] = data.GetValue(i);
  } finally {
    M.destroy(data); M.destroy(mesh); M.destroy(builder); M.destroy(encoder);
  }
  return out.buffer;
}

/** A chunk, as zarr v3 bytes (little endian, C order), from its input region; or with
 * `mesh`, a mesh of the region (chunkmirage.meshes; a multi-resolution node's encoded and
 * padded to `mesh.size` bytes). With how its Python went: the time in this worker's turn,
 * and whether it put an array on the GPU. */
async function compute(m: Extract<ToPyWorker, { type: "compute" }>): Promise<{ body: ArrayBuffer; took: Took }> {
  const mesh = m.mesh ? JSON.stringify({ ...m.mesh, size: undefined, bits: undefined }) : undefined;  // the encoding's, not Python's
  const { out, took } = await turns.run(async () => {
    computing = { view: m.view, level: m.level, at: m.outLo };  // set in the turn: what this chunk's Python prints
    const buffers = made();  // in the turn: this chunk's Python only
    let t0 = 0;
    try {
      const bytes = await withPackages(() => {
        t0 = performance.now();  // each try: the time of the one that succeeds, not a package's download before it
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        return callPython<any>(glue("compute"), [m.view, m.level, m.data ? new Uint8Array(m.data) : undefined, m.readShape, m.inLo, m.inHi, m.outLo, m.outHi, m.full, m.voxel, m.origin, mesh, m.unit ?? ""]);
      });
      try {
        const took: Took = { computeMs: performance.now() - t0, device: made() > buffers ? "webgpu" : "cpu" };
        return { out: bytes.toJs() as Uint8Array, took };
      } finally { bytes.destroy(); }
    } finally { computing = null; }
  });
  if (m.mesh?.mode === "node") return { body: await encodeNode(out, m.mesh.size!, m.mesh.bits!), took };
  return { body: out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength) as ArrayBuffer, took };
}

ctx.onmessage = async ({ data: m }: MessageEvent<ToPyWorker>) => {
  try {
    if (m.type === "describe") {
      const value = await turns.run(async () => { if (!py) await (loaded ??= load()); return JSON.parse(py.globals.get("describe")(m.source)); });
      ctx.postMessage({ reqId: m.reqId, value } satisfies Answer);
    }
    else if (m.type === "plan") ctx.postMessage({ reqId: m.reqId, value: await turns.run(() => plan(m.views, m.packages, m.modules)) } satisfies Answer);
    else if (m.type === "octree") {
      const bytes = await turns.run(() => withPackages(() => {
        const out = py.globals.get("octree")(new Uint8Array(m.band), m.shape, JSON.stringify(m.mesh), m.chunk, m.unit);
        try { return out.toJs() as Uint8Array; } finally { out.destroy(); }
      }));
      const body = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      ctx.postMessage({ reqId: m.reqId, value: body } satisfies Answer, [body]);
    }
    else if (m.type === "call") { const { value, transfer } = await turns.run(() => step(m)); ctx.postMessage({ reqId: m.reqId, value } satisfies Answer, transfer); }
    else if (m.type === "compute") { const { body, took } = await compute(m); ctx.postMessage({ reqId: m.reqId, value: body, took } satisfies Answer, [body]); }
  } catch (e) {
    // Pyodide's file-system errors are objects without a message: say what they are
    const message = (e as Error)?.message ?? (e as { name?: string })?.name ?? JSON.stringify(e);
    ctx.postMessage({ reqId: m.reqId, error: String(message) } satisfies Answer);
  }
};
