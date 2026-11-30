export type ScanRoiReduceMode = "sum" | "mean" | "max" | string;

export interface ScanChunkBuffer {
  buffer: GPUBuffer;
  startScan: number;
  nScan: number;
}

export interface ScanReduceComputeLike {
  mode: number;
  detSize: number;
  badPx?: Uint32Array;
  reduceFrames: (scanMask: Uint32Array, mean?: boolean) => Promise<Float32Array>;
  frameAt: (scanIdx: number) => Promise<Float32Array>;
}

const REDUCE_FRAMES_MAX_WGSL = `
@group(0) @binding(0) var<storage,read> data: array<u32>;
@group(0) @binding(1) var<storage,read> selectedScans: array<u32>; // local scan indices inside this chunk
@group(0) @binding(2) var<storage,read_write> outMax: array<f32>;
@group(0) @binding(3) var<uniform> u: vec4<u32>; // nSelected, detSize, mode, isFirstChunk (1/0)

fn sampleF(gp: u32, mode: u32) -> f32 {
  if (mode == 2u) { return bitcast<f32>(data[gp]); }
  if (mode == 3u) { return f32(data[gp]); }
  if (mode == 1u) {
    let w = data[gp >> 2u];
    return f32((w >> ((gp & 3u) * 8u)) & 0xffu);
  }
  let w = data[gp >> 1u];
  return f32(select(w >> 16u, w & 0xffffu, (gp & 1u) == 0u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let nSel = u.x;
  let detSize = u.y;
  let mode = u.z;
  if (k >= detSize || nSel == 0u) { return; }
  var best = select(outMax[k], sampleF(selectedScans[0] * detSize + k, mode), u.w != 0u);
  for (var i = 1u; i < nSel; i = i + 1u) {
    let v = sampleF(selectedScans[i] * detSize + k, mode);
    best = max(best, v);
  }
  outMax[k] = best;
}`;

const maxPipeCache = new WeakMap<GPUDevice, GPUComputePipeline>();

function getMaxPipeline(device: GPUDevice): GPUComputePipeline {
  let pipe = maxPipeCache.get(device);
  if (!pipe) {
    pipe = device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: REDUCE_FRAMES_MAX_WGSL }), entryPoint: "main" },
    });
    maxPipeCache.set(device, pipe);
  }
  return pipe;
}

function zeroBadPixels(out: Float32Array, badPx?: Uint32Array): void {
  if (!badPx || badPx.length === 0) return;
  for (let i = 0; i < badPx.length; i++) {
    const idx = badPx[i];
    if (idx < out.length) out[idx] = 0;
  }
}

function collectSelectedScanIndices(scanMask: Uint32Array): number[] {
  const selected: number[] = [];
  for (let s = 0; s < scanMask.length; s++) {
    if (scanMask[s] > 0) selected.push(s);
  }
  return selected;
}

/**
 * Compute exact element-wise per-detector-pixel maximum over all scan positions
 * marked > 0 in `scanMask` from a contiguous `cpuStack` byte buffer.
 */
export function reduceCpuStackMax(
  cpuStack: Uint8Array,
  scanMask: Uint32Array,
  detSize: number,
  mode: number,
  badPx?: Uint32Array,
): Float32Array {
  const out = new Float32Array(detSize);
  if (detSize <= 0) return out;
  const selected = collectSelectedScanIndices(scanMask);
  if (selected.length === 0) return out;

  if (mode === 1) {
    const firstBase = selected[0] * detSize;
    for (let k = 0; k < detSize; k++) out[k] = cpuStack[firstBase + k];
    for (let i = 1; i < selected.length; i++) {
      const base = selected[i] * detSize;
      for (let k = 0; k < detSize; k++) {
        const v = cpuStack[base + k];
        if (v > out[k]) out[k] = v;
      }
    }
  } else if (mode === 2) {
    const floats = (cpuStack.byteOffset & 3) === 0
      ? new Float32Array(cpuStack.buffer, cpuStack.byteOffset, Math.floor(cpuStack.byteLength / 4))
      : new Float32Array(cpuStack.slice().buffer);
    const firstBase = selected[0] * detSize;
    for (let k = 0; k < detSize; k++) out[k] = floats[firstBase + k];
    for (let i = 1; i < selected.length; i++) {
      const base = selected[i] * detSize;
      for (let k = 0; k < detSize; k++) {
        const v = floats[base + k];
        if (v > out[k]) out[k] = v;
      }
    }
  } else if (mode === 3) {
    const u32 = (cpuStack.byteOffset & 3) === 0
      ? new Uint32Array(cpuStack.buffer, cpuStack.byteOffset, Math.floor(cpuStack.byteLength / 4))
      : new Uint32Array(cpuStack.slice().buffer);
    const firstBase = selected[0] * detSize;
    for (let k = 0; k < detSize; k++) out[k] = u32[firstBase + k];
    for (let i = 1; i < selected.length; i++) {
      const base = selected[i] * detSize;
      for (let k = 0; k < detSize; k++) {
        const v = u32[base + k];
        if (v > out[k]) out[k] = v;
      }
    }
  } else {
    // mode === 0: little-endian uint16
    const view = new DataView(cpuStack.buffer, cpuStack.byteOffset, cpuStack.byteLength);
    const firstBase = selected[0] * detSize * 2;
    for (let k = 0; k < detSize; k++) out[k] = view.getUint16(firstBase + k * 2, true);
    for (let i = 1; i < selected.length; i++) {
      const base = selected[i] * detSize * 2;
      for (let k = 0; k < detSize; k++) {
        const v = view.getUint16(base + k * 2, true);
        if (v > out[k]) out[k] = v;
      }
    }
  }

  zeroBadPixels(out, badPx);
  return out;
}

/**
 * Compute exact element-wise maximum over selected scan positions directly across
 * resident WebGPU stack chunks, reading back only one `(detSize * 4)` output buffer.
 */
export async function reduceGpuChunksMax(
  device: GPUDevice,
  chunks: readonly ScanChunkBuffer[],
  scanMask: Uint32Array,
  detSize: number,
  mode: number,
  badPx?: Uint32Array,
): Promise<Float32Array> {
  const empty = new Float32Array(detSize);
  if (detSize <= 0 || chunks.length === 0) return empty;
  const selected = collectSelectedScanIndices(scanMask);
  if (selected.length === 0) return empty;

  const pipe = getMaxPipeline(device);
  const outBytes = detSize * 4;
  const outBuf = device.createBuffer({
    size: outBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const readBuf = device.createBuffer({
    size: outBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const tempBuffers: GPUBuffer[] = [];

  try {
    const enc = device.createCommandEncoder();
    let initialized = false;
    for (const chunk of chunks) {
      const localIndices: number[] = [];
      const endScan = chunk.startScan + chunk.nScan;
      for (let i = 0; i < selected.length; i++) {
        const s = selected[i];
        if (s >= chunk.startScan && s < endScan) {
          localIndices.push(s - chunk.startScan);
        }
      }
      if (localIndices.length === 0) continue;
      const selArr = new Uint32Array(localIndices);
      const selBuf = device.createBuffer({
        size: selArr.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(selBuf, 0, selArr);
      tempBuffers.push(selBuf);

      const uBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(uBuf, 0, new Uint32Array([
        localIndices.length,
        detSize,
        mode >>> 0,
        initialized ? 0 : 1,
      ]));
      tempBuffers.push(uBuf);

      const bind = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: chunk.buffer } },
          { binding: 1, resource: { buffer: selBuf } },
          { binding: 2, resource: { buffer: outBuf } },
          { binding: 3, resource: { buffer: uBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(detSize / 64));
      pass.end();
      initialized = true;
    }

    if (!initialized) return empty;
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readBuf.getMappedRange()).slice();
    readBuf.unmap();
    zeroBadPixels(out, badPx);
    return out;
  } finally {
    for (const buf of tempBuffers) buf.destroy();
    outBuf.destroy();
    readBuf.destroy();
  }
}

/**
 * Reduce selected scan positions to a diffraction pattern using the requested
 * Scan ROI reduction mode (`"mean"`, `"sum"`, or `"max"`).
 */
export async function reduceComputeFramesByMode(
  compute: ScanReduceComputeLike,
  scanMask: Uint32Array,
  reduceMode: ScanRoiReduceMode,
  options?: {
    cpuStack?: Uint8Array | null;
    gpuChunks?: readonly ScanChunkBuffer[] | null;
    device?: GPUDevice | null;
  },
): Promise<Float32Array> {
  if (reduceMode !== "max") {
    return compute.reduceFrames(scanMask, reduceMode !== "sum");
  }
  if (options?.cpuStack) {
    return reduceCpuStackMax(options.cpuStack, scanMask, compute.detSize, compute.mode, compute.badPx);
  }
  if (options?.gpuChunks && options.gpuChunks.length > 0 && options.device) {
    return reduceGpuChunksMax(
      options.device,
      options.gpuChunks,
      scanMask,
      compute.detSize,
      compute.mode,
      compute.badPx,
    );
  }
  const selected = collectSelectedScanIndices(scanMask);
  const detSize = compute.detSize;
  const out = new Float32Array(detSize);
  if (selected.length === 0 || detSize <= 0) return out;

  const first = await compute.frameAt(selected[0]);
  out.set(first.subarray(0, detSize));
  const batchSize = 8;
  for (let start = 1; start < selected.length; start += batchSize) {
    const batch = selected.slice(start, start + batchSize);
    const frames = await Promise.all(batch.map((idx) => compute.frameAt(idx)));
    for (const frame of frames) {
      for (let k = 0; k < detSize; k++) {
        if (frame[k] > out[k]) out[k] = frame[k];
      }
    }
  }
  zeroBadPixels(out, compute.badPx);
  return out;
}
