// The GPU for a Pyodide worker's Python: one WebGPU device per worker, and the buffers that
// hold chunkmirage.webgpu's arrays (float32, C order), by number. Pyodide imports this as the
// module `chunkmirage_webgpu` (pyworker.ts registers it). Python waits for what returns a
// promise with pyodide.ffi.run_sync (JSPI, pycall.ts); everything else only queues work on
// the device, so the calls between an upload and a download run without a wait. The
// shaders that compute on these buffers are contrib's (src/contrib/correlate.ts), handed
// the device and the buffers through `kernels`.

/** A Python array as Pyodide hands it to JavaScript. */
interface PyArray { getBuffer(type: "f32"): { data: Float32Array; release(): void }; copy(): PyArray; destroy(): void }

/** What a kernel gets: the device, and the buffers of its arrays by number. */
export interface Gpu { device: GPUDevice; buffer(id: number): GPUBuffer; create(bytes: number): number }
/** A kernel that Python calls by name (`run`): its arguments, as Python passed them. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Kernel = (gpu: Gpu, ...args: any[]) => unknown;

const kernels = new Map<string, Kernel>();
/** `kernel`, for Python to call as `run(name, ...)`. */
export function registerKernel(name: string, kernel: Kernel): void { kernels.set(name, kernel); }

let device: GPUDevice | null = null;
let opening: Promise<boolean> | null = null;
const buffers = new Map<number, GPUBuffer>();
let next = 1;

/** Opens the worker's device, once: false where the browser has no WebGPU or no adapter. The
 * device asks for the adapter's largest buffers, as a block with its halo can be large. A
 * device the browser loses (out of memory, a driver reset) is forgotten with its buffers, so
 * the next call opens a new one, or answers false and the Python runs on the CPU. */
function ready(): Promise<boolean> {
  return opening ??= (async () => {
    const gpu = (globalThis.navigator as { gpu?: GPU } | undefined)?.gpu;  // a worker's navigator too
    const adapter = await gpu?.requestAdapter().catch(() => null);
    if (!adapter) return false;
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
    const opened = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } }).catch(() => null);
    opened?.lost.then(() => {
      if (device !== opened) return;
      device = null;
      opening = null;
      buffers.clear();
    });
    device = opened;
    return device !== null;
  })();
}

/** Whether the worker has a device now: not yet asked for, or lost, is false. */
function opened(): boolean { return device !== null; }

/** Destroys the device, as the browser does when it loses one; resolves once it is
 * forgotten. For tests of what follows a loss. */
async function lose(): Promise<void> {
  const d = device;
  if (!d) return;
  d.destroy();
  await d.lost;
}

function open(): GPUDevice {
  if (!device) throw new Error("this worker has no WebGPU device (lost, or never opened)");
  return device;
}

function buffer(id: number): GPUBuffer {
  const b = buffers.get(id);
  if (!b) throw new Error(`no WebGPU array ${id}: it was released, or its device was lost`);
  return b;
}

/** A new buffer of `bytes` (at least 4, as WebGPU binds no empty buffer), by its number. */
function create(bytes: number): number {
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  buffers.set(next, open().createBuffer({ size: Math.max(4, Math.ceil(bytes / 4) * 4), usage }));
  return next++;
}

/** How many buffers this worker has made on the GPU: a chunk whose Python changed it put an
 * array there (pyworker.ts's ChunkTiming). */
export function made(): number { return next - 1; }

/** A buffer that holds `a` (float32), queued to the GPU; its number. */
function upload(a: PyArray): number {
  const view = a.getBuffer("f32");
  try {
    const id = create(view.data.byteLength);
    if (view.data.byteLength) open().queue.writeBuffer(buffer(id), 0, view.data);
    return id;
  } finally { view.release(); }
}

/** Copies buffer `id` into `out` (float32, as many values) once the GPU has computed it. */
async function download(id: number, out: PyArray): Promise<void> {
  const kept = out.copy();  // Pyodide releases its own proxy of `out` when this call returns, before the wait
  try {
    const d = open(), src = buffer(id);
    const view = kept.getBuffer("f32"), bytes = view.data.byteLength;
    view.release();
    if (!bytes) return;
    const staging = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
      d.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      // the view of Pyodide's memory is taken after the wait: one taken before can be detached if that memory grew
      const dst = kept.getBuffer("f32");
      try { dst.data.set(new Float32Array(staging.getMappedRange())); } finally { dst.release(); }
    } finally { staging.destroy(); }
  } finally { kept.destroy(); }
}

/** Frees buffer `id` once the work queued so far is done (a kernel may still read it). */
function release(id: number): void {
  const b = buffers.get(id);
  if (!b) return;
  buffers.delete(id);
  if (device) device.queue.onSubmittedWorkDone().then(() => b.destroy(), () => b.destroy());
}

/** Kernel `name`, on this worker's device. */
function run(name: string, ...args: unknown[]): unknown {
  const kernel = kernels.get(name);
  if (!kernel) throw new Error(`no WebGPU kernel ${name}: the ones there are ${[...kernels.keys()].join(", ")}`);
  return kernel({ device: open(), buffer, create }, ...args);
}

/** The module `chunkmirage_webgpu`, as Pyodide imports it. */
export const module = { ready, opened, lose, upload, download, release, run };
