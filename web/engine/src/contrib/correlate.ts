// scipy.ndimage.correlate1d on the GPU: a 1-D correlation along one axis of a float32 array in
// C order, seen as (outer, n, inner) around that axis, with scipy's edge modes. The filters of
// chunkmirage_contrib.webgpu (gaussian_filter, ...) are passes of it, one per axis, each into
// a new buffer, so the array stays on the GPU between them. Registered as the kernel
// "correlate1d" of src/webgpu.ts.
import { registerKernel, type Gpu } from "../webgpu.ts";  // with its extension: Node's runner (npm test) resolves no other

/** scipy's modes, as the shader numbers them. */
export const MODES = { reflect: 0, mirror: 1, nearest: 2, wrap: 3, constant: 4 } as const;

const SHADER = /* wgsl */ `
struct Pass { outer: u32, n: u32, inner: u32, taps: u32, offset: i32, mode: u32, cval: f32, rowLen: u32 }
@group(0) @binding(0) var<uniform> p: Pass;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;

// k (outside [0, n) or not) as an index into the line, or -1 for the constant
fn edge(k: i32, n: i32) -> i32 {
  if (k >= 0 && k < n) { return k; }
  switch p.mode {
    case 0u: { let m = ((k % (2 * n)) + 2 * n) % (2 * n); return select(m, 2 * n - 1 - m, m >= n); }  // reflect: d c b a | a b c d | d c b a
    case 1u: {  // mirror: d c b | a b c d | c b a
      if (n == 1) { return 0; }
      let m = ((k % (2 * n - 2)) + 2 * n - 2) % (2 * n - 2);
      return select(m, 2 * n - 2 - m, m >= n);
    }
    case 2u: { return clamp(k, 0, n - 1); }  // nearest: a a a | a b c d | d d d
    case 3u: { return ((k % n) + n) % n; }  // wrap: a b c d | a b c d | a b c d
    default: { return -1; }  // constant: k k k | a b c d | k k k
  }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.rowLen;
  if (i >= p.outer * p.n * p.inner) { return; }
  let r = i % p.inner;
  let j = i32((i / p.inner) % p.n);
  let line = (i / (p.inner * p.n)) * p.n * p.inner + r;  // the line's first value
  let n = i32(p.n);
  var s = 0.0;
  for (var k = 0u; k < p.taps; k++) {
    let at = edge(j + i32(k) - p.offset, n);
    s += w[k] * select(p.cval, src[line + u32(at) * p.inner], at >= 0);
  }
  dst[i] = s;
}`;

const pipelines = new WeakMap<GPUDevice, GPUComputePipeline>();
const pipeline = (d: GPUDevice) => {
  let p = pipelines.get(d);
  if (!p) pipelines.set(d, p = d.createComputePipeline({ layout: "auto", compute: { module: d.createShaderModule({ code: SHADER }), entryPoint: "main" } }));
  return p;
};

/** A new array: array `src`, of `shape`, correlated with `weights` along `axis`, the window
 * starting `offset` values before each value (scipy's len(weights) // 2 + origin); its number. */
export function correlate1d(gpu: Gpu, src: number, shape: number[], axis: number, weights: Float32Array | number[],
                            offset: number, mode: keyof typeof MODES, cval: number): number {
  if (!(mode in MODES)) throw new Error(`no edge mode ${mode}: ${Object.keys(MODES).join(", ")}`);
  const { device: d } = gpu;
  const size = shape.reduce((a, b) => a * b, 1);
  const dst = gpu.create(size * 4);
  const w = Float32Array.from(weights);
  if (!size) return dst;
  const inner = shape.slice(axis + 1).reduce((a, b) => a * b, 1), n = shape[axis];
  const count = Math.ceil(size / 256), x = Math.min(count, 65535), y = Math.ceil(count / x);
  const uniform = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const taps = d.createBuffer({ size: Math.max(4, w.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const head = new ArrayBuffer(32), u = new DataView(head);
  [size / (n * inner), n, inner, w.length].forEach((v, k) => u.setUint32(4 * k, v, true));
  u.setInt32(16, offset, true);
  u.setUint32(20, MODES[mode], true);
  u.setFloat32(24, cval, true);
  u.setUint32(28, x * 256, true);
  d.queue.writeBuffer(uniform, 0, head);
  d.queue.writeBuffer(taps, 0, w);
  const p = pipeline(d);
  const bind = d.createBindGroup({
    layout: p.getBindGroupLayout(0),
    entries: [uniform, gpu.buffer(src), gpu.buffer(dst), taps].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const enc = d.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(p);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(x, y);
  pass.end();
  d.queue.submit([enc.finish()]);
  d.queue.onSubmittedWorkDone().then(() => { uniform.destroy(); taps.destroy(); }, () => undefined);
  return dst;
}

// Python passes its lists through pyodide.ffi.to_js, so they arrive as JavaScript arrays
registerKernel("correlate1d", (gpu, src, shape, axis, weights, offset, mode, cval) =>
  correlate1d(gpu, src, shape, axis, weights, offset, mode, cval));
