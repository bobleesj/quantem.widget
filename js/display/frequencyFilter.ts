/// <reference types="@webgpu/types" />

import type { GPUColormapEngine } from "./colormapEngine";
import { getHardwareGPUDevice, requireHardwareGPUDevice } from "./device";
import { fft2d, nextPow2, requireWebGPUFFT } from "./fft";
import { computePipeline } from "./pipelines";

type FrequencyFilterMode = "none" | "lowpass" | "highpass" | "bandpass";

interface FrequencyFilterOptions {
  mode: FrequencyFilterMode | string;
  cutoff?: number;
  center?: number;
  width?: number;
  edge?: number;
}

type FrequencyFilterBackend = "off" | "WebGPU" | "CPU";
let lastFrequencyFilterBackend: FrequencyFilterBackend = "off";

/** Which path ran the last browser frequency filter, for the render-path badge. */
export function getFrequencyFilterBackend(): FrequencyFilterBackend {
  return lastFrequencyFilterBackend;
}

/** Canonical mode name: case, spaces, '_' and '-' are ignored and "low"/"high"/"band" are accepted. */
export function normalizeFrequencyFilterMode(mode: string): FrequencyFilterMode {
  const value = String(mode ?? "none").trim().toLowerCase().replace(/[ _-]/g, "");
  if (value === "low" || value === "lowpass") return "lowpass";
  if (value === "high" || value === "highpass") return "highpass";
  if (value === "band" || value === "bandpass") return "bandpass";
  return "none";
}

export function frequencyFilterActive(mode: string): boolean {
  return normalizeFrequencyFilterMode(mode) !== "none";
}

/** Clamp a knob to [0, 1], substituting `fallback` for a missing or non-finite value. */
function clamp01(value: number, fallback: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : fallback));
}

/** Smooth radial mask where radius is normalized to Nyquist (0..1). */
export function frequencyMaskValue(radius: number, options: FrequencyFilterOptions): number {
  const mode = normalizeFrequencyFilterMode(options.mode);
  if (mode === "none") return 1;
  const edge = Math.max(0.002, clamp01(Number(options.edge), 0.035));
  const sigmoid = (x: number) => 1 / (1 + Math.exp(-x / edge));
  if (mode === "lowpass") return 1 - sigmoid(radius - clamp01(Number(options.cutoff), 0.25));
  if (mode === "highpass") return sigmoid(radius - clamp01(Number(options.cutoff), 0.08));
  const center = clamp01(Number(options.center), 0.3);
  const half = Math.max(edge, clamp01(Number(options.width), 0.12) / 2);
  return sigmoid(radius - Math.max(0, center - half)) * (1 - sigmoid(radius - Math.min(1, center + half)));
}

/** Multiply an unshifted spectrum in place by the radial mask, radius normalized to Nyquist. */
function applyMask(
  real: Float32Array,
  imag: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): void {
  const nx = Math.max(1, width / 2);
  const ny = Math.max(1, height / 2);
  for (let row = 0; row < height; row++) {
    const fy = Math.min(row, height - row) / ny;
    for (let col = 0; col < width; col++) {
      const fx = Math.min(col, width - col) / nx;
      const radius = Math.min(1, Math.hypot(fx, fy));
      const mask = frequencyMaskValue(radius, options);
      const index = row * width + col;
      real[index] *= mask;
      imag[index] *= mask;
    }
  }
}

const FREQUENCY_MASK_SHADER = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  mode: u32,
  _pad: u32,
  cutoff: f32,
  center: f32,
  band_width: f32,
  edge: f32,
}
@group(0) @binding(0) var<storage, read_write> complex_data: array<vec2<f32>>;
@group(0) @binding(1) var<uniform> p: Params;

fn sigmoid(value: f32) -> f32 {
  return 1.0 / (1.0 + exp(-value / max(0.002, p.edge)));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.width || gid.y >= p.height) { return; }
  let nx = max(1.0, f32(p.width) * 0.5);
  let ny = max(1.0, f32(p.height) * 0.5);
  let fx = f32(min(gid.x, p.width - gid.x)) / nx;
  let fy = f32(min(gid.y, p.height - gid.y)) / ny;
  let radius = min(1.0, length(vec2<f32>(fx, fy)));
  var mask = 1.0;
  if (p.mode == 1u) {
    mask = 1.0 - sigmoid(radius - p.cutoff);
  } else if (p.mode == 2u) {
    mask = sigmoid(radius - p.cutoff);
  } else if (p.mode == 3u) {
    let half_width = max(p.edge, p.band_width * 0.5);
    mask = sigmoid(radius - max(0.0, p.center - half_width))
      * (1.0 - sigmoid(radius - min(1.0, p.center + half_width)));
  }
  let index = gid.y * p.width + gid.x;
  complex_data[index] = complex_data[index] * mask;
}
`;

const PAD_REAL_TO_COMPLEX_WGSL = /* wgsl */ `
struct PadParams {
  width: u32,
  height: u32,
  pw: u32,
  ph: u32,
};
@group(0) @binding(0) var<storage, read> real_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> complex_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: PadParams;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.pw || gid.y >= p.ph) { return; }
  var v = 0.0;
  if (gid.x < p.width && gid.y < p.height) {
    v = real_in[gid.y * p.width + gid.x];
  }
  complex_out[gid.y * p.pw + gid.x] = vec2<f32>(v, 0.0);
}
`;

const UNPAD_COMPLEX_TO_REAL_WGSL = /* wgsl */ `
struct UnpadParams {
  width: u32,
  height: u32,
  pw: u32,
  ph: u32,
};
@group(0) @binding(0) var<storage, read> complex_in: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> real_out: array<f32>;
@group(0) @binding(2) var<uniform> p: UnpadParams;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.width || gid.y >= p.height) { return; }
  real_out[gid.y * p.width + gid.x] = complex_in[gid.y * p.pw + gid.x].x;
}
`;

type FilterWorkspace = {
  padPipeline: GPUComputePipeline;
  maskPipeline: GPUComputePipeline;
  unpadPipeline: GPUComputePipeline;
  padParamsBuffer: GPUBuffer;
  maskParamsBuffer: GPUBuffer;
  unpadParamsBuffer: GPUBuffer;
  srcRealBuffer: GPUBuffer | null;
  srcCapacityFloats: number;
  cachedSpectrumBuffer: GPUBuffer | null;
  workComplexBuffer: GPUBuffer | null;
  complexCapacityFloats: number;
  outRealBuffer: GPUBuffer | null;
  outCapacityFloats: number;
  readBuffer: GPUBuffer | null;
  readCapacityBytes: number;
  cachedKey: { buffer: ArrayBufferLike; byteOffset: number; byteLength: number; width: number; height: number; sig: number } | null;
  busy: boolean;
};

function quickSourceSignature(data: Float32Array, count: number): number {
  const step = Math.max(1, Math.floor(count / 17));
  let h = count | 0;
  for (let i = 0; i < count; i += step) {
    h = (Math.imul(h ^ (Math.fround(data[i]) * 1e3 | 0), 0x01000193)) | 0;
  }
  return h;
}

const filterWorkspaces = new WeakMap<GPUDevice, FilterWorkspace>();

function getFilterWorkspace(device: GPUDevice): FilterWorkspace {
  let ws = filterWorkspaces.get(device);
  if (!ws) {
    ws = {
      padPipeline: computePipeline(device, PAD_REAL_TO_COMPLEX_WGSL),
      maskPipeline: computePipeline(device, FREQUENCY_MASK_SHADER),
      unpadPipeline: computePipeline(device, UNPAD_COMPLEX_TO_REAL_WGSL),
      padParamsBuffer: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      maskParamsBuffer: device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      unpadParamsBuffer: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      srcRealBuffer: null,
      srcCapacityFloats: 0,
      cachedSpectrumBuffer: null,
      workComplexBuffer: null,
      complexCapacityFloats: 0,
      outRealBuffer: null,
      outCapacityFloats: 0,
      readBuffer: null,
      readCapacityBytes: 0,
      cachedKey: null,
      busy: false,
    };
    filterWorkspaces.set(device, ws);
  }
  return ws;
}

function encodeFilteredToOutput(
  device: GPUDevice,
  fft: Awaited<ReturnType<typeof requireWebGPUFFT>>,
  ws: FilterWorkspace,
  data: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): { outBuffer: GPUBuffer; paddedWidth: number; paddedHeight: number } {
  const paddedWidth = nextPow2(width);
  const paddedHeight = nextPow2(height);
  const srcFloats = width * height;
  const complexFloats = paddedWidth * paddedHeight * 2;
  const complexBytes = complexFloats * 4;
  const outBytes = srcFloats * 4;

  if (!ws.srcRealBuffer || ws.srcCapacityFloats < srcFloats) {
    ws.srcRealBuffer?.destroy();
    ws.srcCapacityFloats = Math.max(srcFloats, 4096);
    ws.srcRealBuffer = device.createBuffer({ size: ws.srcCapacityFloats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }
  if (!ws.cachedSpectrumBuffer || !ws.workComplexBuffer || ws.complexCapacityFloats < complexFloats) {
    ws.cachedSpectrumBuffer?.destroy();
    ws.workComplexBuffer?.destroy();
    ws.complexCapacityFloats = Math.max(complexFloats, 8192);
    const bytes = ws.complexCapacityFloats * 4;
    ws.cachedSpectrumBuffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    ws.workComplexBuffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    ws.cachedKey = null;
  }
  if (!ws.outRealBuffer || ws.outCapacityFloats < srcFloats) {
    ws.outRealBuffer?.destroy();
    ws.outCapacityFloats = Math.max(srcFloats, 4096);
    ws.outRealBuffer = device.createBuffer({ size: ws.outCapacityFloats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  const sig = quickSourceSignature(data, srcFloats);
  const sameSource = Boolean(
    ws.cachedKey &&
    ws.cachedKey.buffer === data.buffer &&
    ws.cachedKey.byteOffset === data.byteOffset &&
    ws.cachedKey.byteLength === data.byteLength &&
    ws.cachedKey.width === width &&
    ws.cachedKey.height === height &&
    ws.cachedKey.sig === sig,
  );

  const encoder = device.createCommandEncoder();
  if (!sameSource) {
    device.queue.writeBuffer(ws.srcRealBuffer, 0, data.buffer as ArrayBuffer, data.byteOffset, outBytes);
    device.queue.writeBuffer(ws.padParamsBuffer, 0, new Uint32Array([width, height, paddedWidth, paddedHeight]));
    const padPass = encoder.beginComputePass();
    padPass.setPipeline(ws.padPipeline);
    padPass.setBindGroup(0, device.createBindGroup({
      layout: ws.padPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ws.srcRealBuffer } },
        { binding: 1, resource: { buffer: ws.cachedSpectrumBuffer } },
        { binding: 2, resource: { buffer: ws.padParamsBuffer } },
      ],
    }));
    padPass.dispatchWorkgroups(Math.ceil(paddedWidth / 16), Math.ceil(paddedHeight / 16));
    padPass.end();
    fft.encodeFFT2D(encoder, ws.cachedSpectrumBuffer, paddedWidth, paddedHeight, false);
    ws.cachedKey = { buffer: data.buffer, byteOffset: data.byteOffset, byteLength: data.byteLength, width, height, sig };
  }

  encoder.copyBufferToBuffer(ws.cachedSpectrumBuffer, 0, ws.workComplexBuffer, 0, complexBytes);

  const params = new ArrayBuffer(32);
  const paramsU32 = new Uint32Array(params);
  const paramsF32 = new Float32Array(params);
  const mode = normalizeFrequencyFilterMode(options.mode);
  paramsU32[0] = paddedWidth;
  paramsU32[1] = paddedHeight;
  paramsU32[2] = mode === "lowpass" ? 1 : mode === "highpass" ? 2 : mode === "bandpass" ? 3 : 0;
  paramsF32[4] = clamp01(Number(options.cutoff), mode === "lowpass" ? 0.25 : 0.08);
  paramsF32[5] = clamp01(Number(options.center), 0.3);
  paramsF32[6] = clamp01(Number(options.width), 0.12);
  paramsF32[7] = Math.max(0.002, clamp01(Number(options.edge), 0.035));
  device.queue.writeBuffer(ws.maskParamsBuffer, 0, params);

  const maskPass = encoder.beginComputePass();
  maskPass.setPipeline(ws.maskPipeline);
  maskPass.setBindGroup(0, device.createBindGroup({
    layout: ws.maskPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ws.workComplexBuffer } },
      { binding: 1, resource: { buffer: ws.maskParamsBuffer } },
    ],
  }));
  maskPass.dispatchWorkgroups(Math.ceil(paddedWidth / 16), Math.ceil(paddedHeight / 16));
  maskPass.end();

  fft.encodeFFT2D(encoder, ws.workComplexBuffer, paddedWidth, paddedHeight, true);

  device.queue.writeBuffer(ws.unpadParamsBuffer, 0, new Uint32Array([width, height, paddedWidth, paddedHeight]));
  const unpadPass = encoder.beginComputePass();
  unpadPass.setPipeline(ws.unpadPipeline);
  unpadPass.setBindGroup(0, device.createBindGroup({
    layout: ws.unpadPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ws.workComplexBuffer } },
      { binding: 1, resource: { buffer: ws.outRealBuffer } },
      { binding: 2, resource: { buffer: ws.unpadParamsBuffer } },
    ],
  }));
  unpadPass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
  unpadPass.end();

  device.queue.submit([encoder.finish()]);
  return { outBuffer: ws.outRealBuffer, paddedWidth, paddedHeight };
}

/**
 * WebGPU frequency filter with zero CPU readback: caches forward FFT spectrum
 * and writes the filtered image directly into `engine.slots[slotIdx]`.
 */
export async function applyFrequencyFilterToSlot(
  engine: GPUColormapEngine,
  slotIdx: number,
  data: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): Promise<boolean> {
  if (!frequencyFilterActive(options.mode)) return false;
  const device = engine.getDevice();
  const fft = await requireWebGPUFFT("Frequency filtering");
  const ws = getFilterWorkspace(device);
  if (ws.busy) return false;
  ws.busy = true;
  try {
    const { outBuffer } = encodeFilteredToOutput(device, fft, ws, data, width, height, options);
    const outBytes = width * height * 4;
    const dest = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const copyEnc = device.createCommandEncoder();
    copyEnc.copyBufferToBuffer(outBuffer, 0, dest, 0, outBytes);
    device.queue.submit([copyEnc.finish()]);
    engine.adoptBuffer(slotIdx, dest, width, height);
    lastFrequencyFilterBackend = "WebGPU";
    return true;
  } finally {
    ws.busy = false;
  }
}

/**
 * WebGPU filter: cached forward FFT -> radial mask -> inverse FFT -> GPU unpad ->
 * read back only the unpadded real float32 image.
 */
async function applyFrequencyFilterWebGPUResident(
  data: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): Promise<Float32Array> {
  const device = await requireHardwareGPUDevice("Frequency filtering");
  const fft = await requireWebGPUFFT("Frequency filtering");
  const ws = getFilterWorkspace(device);
  const outBytes = width * height * 4;
  if (ws.busy) {
    // Fallback isolated allocation when called concurrently (e.g. multiple panels simultaneously)
    const paddedWidth = nextPow2(width);
    const paddedHeight = nextPow2(height);
    const complex = new Float32Array(paddedWidth * paddedHeight * 2);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        complex[2 * (row * paddedWidth + column)] = data[row * width + column];
      }
    }
    const dataBuffer = device.createBuffer({ size: complex.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const paramsBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const readBuffer = device.createBuffer({ size: complex.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(dataBuffer, 0, complex);
      const mode = normalizeFrequencyFilterMode(options.mode);
      const params = new ArrayBuffer(32);
      const paramsU32 = new Uint32Array(params);
      const paramsF32 = new Float32Array(params);
      paramsU32[0] = paddedWidth; paramsU32[1] = paddedHeight;
      paramsU32[2] = mode === "lowpass" ? 1 : mode === "highpass" ? 2 : mode === "bandpass" ? 3 : 0;
      paramsF32[4] = clamp01(Number(options.cutoff), mode === "lowpass" ? 0.25 : 0.08);
      paramsF32[5] = clamp01(Number(options.center), 0.3);
      paramsF32[6] = clamp01(Number(options.width), 0.12);
      paramsF32[7] = Math.max(0.002, clamp01(Number(options.edge), 0.035));
      device.queue.writeBuffer(paramsBuffer, 0, params);
      const enc = device.createCommandEncoder();
      fft.encodeFFT2D(enc, dataBuffer, paddedWidth, paddedHeight, false);
      const pass = enc.beginComputePass();
      pass.setPipeline(ws.maskPipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: ws.maskPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: dataBuffer } }, { binding: 1, resource: { buffer: paramsBuffer } }],
      }));
      pass.dispatchWorkgroups(Math.ceil(paddedWidth / 16), Math.ceil(paddedHeight / 16));
      pass.end();
      fft.encodeFFT2D(enc, dataBuffer, paddedWidth, paddedHeight, true);
      enc.copyBufferToBuffer(dataBuffer, 0, readBuffer, 0, complex.byteLength);
      device.queue.submit([enc.finish()]);
      await readBuffer.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readBuffer.getMappedRange());
      const output = new Float32Array(width * height);
      for (let row = 0; row < height; row++) {
        for (let column = 0; column < width; column++) {
          output[row * width + column] = result[2 * (row * paddedWidth + column)];
        }
      }
      return output;
    } finally {
      try { readBuffer.unmap(); } catch { /* ignore */ }
      readBuffer.destroy(); dataBuffer.destroy(); paramsBuffer.destroy();
    }
  }

  ws.busy = true;
  if (!ws.readBuffer || ws.readCapacityBytes < outBytes) {
    ws.readBuffer?.destroy();
    ws.readCapacityBytes = Math.max(outBytes, 4096);
    ws.readBuffer = device.createBuffer({ size: ws.readCapacityBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }
  const readBuffer = ws.readBuffer;
  let mapped = false;
  try {
    const { outBuffer } = encodeFilteredToOutput(device, fft, ws, data, width, height, options);
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(outBuffer, 0, readBuffer, 0, outBytes);
    device.queue.submit([enc.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ, 0, outBytes);
    mapped = true;
    return new Float32Array(readBuffer.getMappedRange(0, outBytes).slice(0));
  } finally {
    if (mapped) readBuffer.unmap();
    ws.busy = false;
  }
}

/**
 * Scalar reference: zero-pad to powers of two, forward FFT, radial mask on the
 * padded grid, inverse FFT, crop. The same steps as the WebGPU path; runs
 * without WebGPU.
 */
export function applyFrequencyFilterCPU(
  data: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): Float32Array {
  if (!frequencyFilterActive(options.mode)) return Float32Array.from(data);
  const paddedWidth = nextPow2(width);
  const paddedHeight = nextPow2(height);
  const real = new Float32Array(paddedWidth * paddedHeight);
  for (let row = 0; row < height; row++) real.set(data.subarray(row * width, (row + 1) * width), row * paddedWidth);
  const imag = new Float32Array(real.length);
  fft2d(real, imag, paddedWidth, paddedHeight, false);
  applyMask(real, imag, paddedWidth, paddedHeight, options);
  fft2d(real, imag, paddedWidth, paddedHeight, true);
  const output = new Float32Array(width * height);
  for (let row = 0; row < height; row++) output.set(real.subarray(row * paddedWidth, row * paddedWidth + width), row * width);
  return output;
}

/**
 * Browser-side frequency filter. With a hardware adapter the padded complex
 * plane stays resident from forward FFT through the radial mask and inverse
 * FFT; without one the scalar reference above runs.
 */
export async function applyFrequencyFilterBrowser(
  data: Float32Array,
  width: number,
  height: number,
  options: FrequencyFilterOptions,
): Promise<Float32Array> {
  if (!frequencyFilterActive(options.mode)) {
    lastFrequencyFilterBackend = "off";
    return Float32Array.from(data);
  }
  if (!(await getHardwareGPUDevice())) {
    lastFrequencyFilterBackend = "CPU";
    return applyFrequencyFilterCPU(data, width, height, options);
  }
  lastFrequencyFilterBackend = "WebGPU";
  return applyFrequencyFilterWebGPUResident(data, width, height, options);
}
