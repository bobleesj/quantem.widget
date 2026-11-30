import { fft2d, nextPow2, requireWebGPUFFT } from "../display/fft";

const TWO_PI = 6.283185307179586;

const PAD_PACK_DUAL_WGSL = `
struct PadParams {
  scanRows: u32,
  scanCols: u32,
  pw: u32,
  ph: u32,
}
@group(0) @binding(0) var<storage,read> rowDpc: array<f32>;
@group(0) @binding(1) var<storage,read> colDpc: array<f32>;
@group(0) @binding(2) var<storage,read_write> rowFft: array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> colFft: array<vec2<f32>>;
@group(0) @binding(4) var<uniform> u: PadParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let total = u.pw * u.ph;
  if (i >= total) { return; }
  let r = i / u.pw;
  let c = i - r * u.pw;
  if (r < u.scanRows && c < u.scanCols) {
    let src = r * u.scanCols + c;
    rowFft[i] = vec2<f32>(rowDpc[src], 0.0);
    colFft[i] = vec2<f32>(colDpc[src], 0.0);
  } else {
    rowFft[i] = vec2<f32>(0.0, 0.0);
    colFft[i] = vec2<f32>(0.0, 0.0);
  }
}`;

const POISSON_INTEGRATE_INPLACE_WGSL = `
struct PoissonParams {
  pw: u32,
  ph: u32,
  total: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage,read_write> rowFft: array<vec2<f32>>;
@group(0) @binding(1) var<storage,read> colFft: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> u: PoissonParams;
fn freq(i: u32, n: u32) -> f32 {
  if (i < (n + 1u) / 2u) {
    return f32(i) / f32(n);
  }
  return -f32(n - i) / f32(n);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.total) { return; }
  if (i == 0u) {
    rowFft[i] = vec2<f32>(0.0, 0.0);
    return;
  }
  let row = i / u.pw;
  let col = i - row * u.pw;
  let k0 = freq(row, u.ph);
  let k1 = freq(col, u.pw);
  let k2 = k0 * k0 + k1 * k1;
  if (k2 <= 0.0) {
    rowFft[i] = vec2<f32>(0.0, 0.0);
    return;
  }
  let g = rowFft[i] * k0 + colFft[i] * k1;
  let scale = 1.0 / (6.283185307179586 * k2);
  rowFft[i] = vec2<f32>(g.y * scale, -g.x * scale);
}`;

const CROP_REAL_WGSL = `
struct CropParams {
  scanRows: u32,
  scanCols: u32,
  pw: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage,read> phaseComplex: array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: CropParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let scanTotal = u.scanRows * u.scanCols;
  if (i >= scanTotal) { return; }
  let r = i / u.scanCols;
  let c = i - r * u.scanCols;
  out[i] = phaseComplex[r * u.pw + c].x;
}`;

interface PaddedIdpcPipelines {
  pad: GPUComputePipeline;
  poisson: GPUComputePipeline;
  crop: GPUComputePipeline;
}

const pipelineCache = new WeakMap<GPUDevice, PaddedIdpcPipelines>();

function getPipelines(device: GPUDevice): PaddedIdpcPipelines {
  let cached = pipelineCache.get(device);
  if (cached) return cached;
  cached = {
    pad: device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: PAD_PACK_DUAL_WGSL }), entryPoint: "main" },
    }),
    poisson: device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: POISSON_INTEGRATE_INPLACE_WGSL }), entryPoint: "main" },
    }),
    crop: device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: CROP_REAL_WGSL }), entryPoint: "main" },
    }),
  };
  pipelineCache.set(device, cached);
  return cached;
}

export function isPow2Dims(rows: number, cols: number): boolean {
  return rows > 0 && cols > 0 && (rows & (rows - 1)) === 0 && (cols & (cols - 1)) === 0;
}

/**
 * Compute zero-padded 2D Poisson iDPC on CPU for non-power-of-two scan grids
 * (or power-of-two fallback). Matches DetectorCompute's signed 2*pi Fourier integration.
 */
export function computePaddedIdpcCpu(
  dpcRow: Float32Array,
  dpcCol: Float32Array,
  scanRows: number,
  scanCols: number,
): Float32Array {
  const scanCount = scanRows * scanCols;
  const out = new Float32Array(scanCount);
  if (scanRows <= 0 || scanCols <= 0 || dpcRow.length < scanCount || dpcCol.length < scanCount) {
    return out;
  }
  const ph = nextPow2(scanRows);
  const pw = nextPow2(scanCols);
  const total = pw * ph;
  const rowRe = new Float32Array(total);
  const rowIm = new Float32Array(total);
  const colRe = new Float32Array(total);
  const colIm = new Float32Array(total);
  for (let r = 0; r < scanRows; r++) {
    const srcBase = r * scanCols;
    const dstBase = r * pw;
    for (let c = 0; c < scanCols; c++) {
      rowRe[dstBase + c] = dpcRow[srcBase + c];
      colRe[dstBase + c] = dpcCol[srcBase + c];
    }
  }
  fft2d(rowRe, rowIm, pw, ph, false);
  fft2d(colRe, colIm, pw, ph, false);
  const phaseRe = new Float32Array(total);
  const phaseIm = new Float32Array(total);
  const halfPh = (ph + 1) >>> 1;
  const halfPw = (pw + 1) >>> 1;
  for (let r = 0; r < ph; r++) {
    const ky = (r < halfPh ? r : r - ph) / ph;
    const ky2 = ky * ky;
    const rowOff = r * pw;
    for (let c = 0; c < pw; c++) {
      const idx = rowOff + c;
      if (idx === 0) continue;
      const kx = (c < halfPw ? c : c - pw) / pw;
      const k2 = ky2 + kx * kx;
      if (k2 <= 0) continue;
      const gRe = rowRe[idx] * ky + colRe[idx] * kx;
      const gIm = rowIm[idx] * ky + colIm[idx] * kx;
      const scale = 1 / (TWO_PI * k2);
      phaseRe[idx] = gIm * scale;
      phaseIm[idx] = -gRe * scale;
    }
  }
  fft2d(phaseRe, phaseIm, pw, ph, true);
  for (let r = 0; r < scanRows; r++) {
    const srcBase = r * pw;
    const dstBase = r * scanCols;
    for (let c = 0; c < scanCols; c++) {
      out[dstBase + c] = phaseRe[srcBase + c];
    }
  }
  return out;
}

/**
 * Compute GPU-resident zero-padded 2D Poisson iDPC directly from `dpcRowBuf` and `dpcColBuf`,
 * returning an owned `(scanRows * scanCols)` float32 GPUBuffer without stalling the CPU.
 */
export async function computePaddedIdpcGpuBuffer(
  device: GPUDevice,
  dpcRowBuf: GPUBuffer,
  dpcColBuf: GPUBuffer,
  scanRows: number,
  scanCols: number,
): Promise<GPUBuffer> {
  const scanCount = Math.max(1, scanRows * scanCols);
  let outBuf: GPUBuffer | null = null;
  const tempBuffers: GPUBuffer[] = [];

  try {
    outBuf = device.createBuffer({
      size: scanCount * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    if (scanRows <= 0 || scanCols <= 0) return outBuf;

    const fft = await requireWebGPUFFT("Show4DSTEM iDPC");
    const pw = nextPow2(scanCols);
    const ph = nextPow2(scanRows);
    const total = pw * ph;
    const complexBytes = total * 8;
    const pipes = getPipelines(device);

    const createTemp = (descriptor: GPUBufferDescriptor): GPUBuffer => {
      const buf = device.createBuffer(descriptor);
      tempBuffers.push(buf);
      return buf;
    };
    const rowFft = createTemp({
      size: complexBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const colFft = createTemp({
      size: complexBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const makeUniform = (values: [number, number, number, number]): GPUBuffer => {
      const buf = createTemp({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, new Uint32Array(values));
      return buf;
    };
    const padUniform = makeUniform([scanRows, scanCols, pw, ph]);
    const poissonUniform = makeUniform([pw, ph, total, 0]);
    const cropUniform = makeUniform([scanRows, scanCols, pw, 0]);

    const enc = device.createCommandEncoder();
    const padBind = device.createBindGroup({
      layout: pipes.pad.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dpcRowBuf } },
        { binding: 1, resource: { buffer: dpcColBuf } },
        { binding: 2, resource: { buffer: rowFft } },
        { binding: 3, resource: { buffer: colFft } },
        { binding: 4, resource: { buffer: padUniform } },
      ],
    });
    const padPass = enc.beginComputePass();
    padPass.setPipeline(pipes.pad);
    padPass.setBindGroup(0, padBind);
    padPass.dispatchWorkgroups(Math.ceil(total / 256));
    padPass.end();

    fft.encodeFFT2D(enc, rowFft, pw, ph, false);
    fft.encodeFFT2D(enc, colFft, pw, ph, false);

    const poissonBind = device.createBindGroup({
      layout: pipes.poisson.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rowFft } },
        { binding: 1, resource: { buffer: colFft } },
        { binding: 2, resource: { buffer: poissonUniform } },
      ],
    });
    const poissonPass = enc.beginComputePass();
    poissonPass.setPipeline(pipes.poisson);
    poissonPass.setBindGroup(0, poissonBind);
    poissonPass.dispatchWorkgroups(Math.ceil(total / 256));
    poissonPass.end();

    fft.encodeFFT2D(enc, rowFft, pw, ph, true);

    const cropBind = device.createBindGroup({
      layout: pipes.crop.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rowFft } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: cropUniform } },
      ],
    });
    const cropPass = enc.beginComputePass();
    cropPass.setPipeline(pipes.crop);
    cropPass.setBindGroup(0, cropBind);
    cropPass.dispatchWorkgroups(Math.ceil(scanCount / 256));
    cropPass.end();

    device.queue.submit([enc.finish()]);
    return outBuf;
  } catch (error) {
    try { outBuf?.destroy(); } catch {}
    throw error;
  } finally {
    for (const buf of tempBuffers) {
      try { buf.destroy(); } catch {}
    }
  }
}
