/// <reference types="@webgpu/types" />
/**
 * Persistent WebGPU kymograph (space-time) engine.
 *
 * Uploads the full 3D stack once into GPU memory (2D texture array in native
 * float32 or integer type, with a storage-buffer fallback above texture limits),
 * then executes line sampling, min/max + 1024-bin percentile range reduction,
 * and direct canvas colormap rendering in a single GPU command submission with
 * zero per-frame CPU readback.
 */

import { type GPUColormapEngine } from "./colormapEngine";
import { guardGPUMemory } from "./device";
import { DISPLAY_NORMALIZE_WGSL, FULLSCREEN_VERTEX_WGSL } from "./displayShaders";
import { computePipeline, renderPipeline } from "./pipelines";
import { uint8Decoding } from "./quantization";
import { type VolumeArray } from "../format";
import { readableLength } from "../show3d/lengthLabel";

type StackSourceKind = "f32" | "u32" | "i32";

export type KymoStackSource =
  | { kind: "volume"; data: VolumeArray; width: number; height: number; nSlices: number }
  | { kind: "quantized_u8"; data: Uint8Array; low: number; high: number; width: number; height: number; nSlices: number };

export interface KymoSampleRequest {
  row0: number;
  col0: number;
  row1: number;
  col1: number;
  profileWidth: number;
}

export interface KymoDisplayRequest {
  lineLen: number;
  nFrames: number;
  canvasW: number;
  canvasH: number;
  logScale: boolean;
  autoContrast: boolean;
  percentileLow: number;
  percentileHigh: number;
  flipSign: boolean;
  smooth: boolean;
  bgRgb: number;
  zoom: number;
  panX: number;
  panY: number;
  vminPct: number;
  vmaxPct: number;
  lutName: string;
  lut: Uint8Array;
}

export interface KymoReadbackResult {
  data: Float32Array;
  lineLen: number;
  nFrames: number;
  displayMin: number;
  displayMax: number;
  rawMin: number;
  rawMax: number;
}

const UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024;
const MAX_RANGE_GROUPS = 256;
const HIST_BINS = 1024;

function kymoLineLength(row0: number, col0: number, row1: number, col1: number): number {
  return Math.max(2, Math.ceil(Math.hypot(col1 - col0, row1 - row0)) + 1);
}

/** Pure helper: compute kymograph sample count along a line. */
export function computeKymoLineLength(row0: number, col0: number, row1: number, col1: number): number {
  return kymoLineLength(row0, col0, row1, col1);
}

/** Format compact kymograph header dimensions, converting depth sampling to readable length units. */
export function formatKymoHeaderDims(
  nFrames: number,
  lineLen: number,
  dimSampling: number,
  dimUnit: string,
): string {
  const frames = Math.max(0, Math.round(nFrames));
  const cols = Math.max(0, Math.round(lineLen));
  if (dimSampling > 0 && dimUnit) {
    const len = readableLength(frames * dimSampling, dimUnit);
    const num = len.value >= 100 ? len.value.toFixed(0) : len.value >= 10 ? len.value.toFixed(1) : len.value.toFixed(2);
    return `${frames}×${cols} · ${num} ${len.unit}`;
  }
  return `${frames}×${cols} px`;
}

function stackTextureFormat(source: KymoStackSource): { format: GPUTextureFormat; kind: StackSourceKind; isQuantized: boolean } {
  if (source.kind === "quantized_u8") return { format: "r8uint", kind: "u32", isQuantized: true };
  if (source.data instanceof Uint8Array) return { format: "r8uint", kind: "u32", isQuantized: false };
  if (source.data instanceof Int8Array) return { format: "r8sint", kind: "i32", isQuantized: false };
  if (source.data instanceof Uint16Array) return { format: "r16uint", kind: "u32", isQuantized: false };
  if (source.data instanceof Int16Array) return { format: "r16sint", kind: "i32", isQuantized: false };
  return { format: "r32float", kind: "f32", isQuantized: false };
}

function kymoSampleShader(bindingSource: "buffer" | StackSourceKind): string {
  const stackBinding = bindingSource === "buffer"
    ? "var<storage, read> vol_buf: array<f32>"
    : `var vol_tex: texture_2d_array<${bindingSource}>`;
  const stackLoad = bindingSource === "buffer"
    ? "let raw = vol_buf[(slice * p.height + row) * p.width + col];"
    : "let raw = f32(textureLoad(vol_tex, vec2<i32>(i32(col), i32(row)), i32(slice), 0).r);";

  return /* wgsl */ `
struct SampleParams {
  width: u32,
  height: u32,
  line_len: u32,
  n_frames: u32,
  profile_width: u32,
  is_quantized: u32,
  _pad0: u32,
  _pad1: u32,
  row0: f32,
  col0: f32,
  row1: f32,
  col1: f32,
  low: f32,
  scale: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> p: SampleParams;
@group(0) @binding(1) ${stackBinding};
@group(0) @binding(2) var<storage, read_write> kymo_out: array<f32>;

fn load_texel(slice: u32, row: u32, col: u32) -> f32 {
  ${stackLoad}
  return select(raw, p.low + raw * p.scale, p.is_quantized != 0u);
}

fn sample_bilinear(slice: u32, row: f32, col: f32) -> f32 {
  let base_col = i32(floor(col));
  let base_row = i32(floor(row));
  let col_frac = col - f32(base_col);
  let row_frac = row - f32(base_row);
  let left = u32(clamp(base_col, 0, i32(p.width) - 1));
  let right = u32(clamp(base_col + 1, 0, i32(p.width) - 1));
  let top = u32(clamp(base_row, 0, i32(p.height) - 1));
  let bottom = u32(clamp(base_row + 1, 0, i32(p.height) - 1));
  let v00 = load_texel(slice, top, left);
  let v10 = load_texel(slice, top, right);
  let v01 = load_texel(slice, bottom, left);
  let v11 = load_texel(slice, bottom, right);
  return v00 * (1.0 - col_frac) * (1.0 - row_frac)
    + v10 * col_frac * (1.0 - row_frac)
    + v01 * (1.0 - col_frac) * row_frac
    + v11 * col_frac * row_frac;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let sample_idx = gid.x;
  let frame_idx = gid.y;
  if (sample_idx >= p.line_len || frame_idx >= p.n_frames) { return; }
  let fraction = f32(sample_idx) / f32(max(1u, p.line_len - 1u));
  let dc = p.col1 - p.col0;
  let dr = p.row1 - p.row0;
  let line_dist = sqrt(dc * dc + dr * dr);
  var sum = 0.0;
  if (p.profile_width <= 1u || line_dist < 1e-8) {
    sum = sample_bilinear(frame_idx, p.row0 + fraction * dr, p.col0 + fraction * dc);
  } else {
    let perp_row = -dc / line_dist;
    let perp_col = dr / line_dist;
    let half_w = f32(p.profile_width - 1u) * 0.5;
    for (var line = 0u; line < p.profile_width; line = line + 1u) {
      let offset = f32(line) - half_w;
      sum = sum + sample_bilinear(
        frame_idx,
        p.row0 + offset * perp_row + fraction * dr,
        p.col0 + offset * perp_col + fraction * dc,
      );
    }
    sum = sum / f32(p.profile_width);
  }
  kymo_out[frame_idx * p.line_len + sample_idx] = sum;
}
`;
}

const KYMO_RANGE_WGSL = DISPLAY_NORMALIZE_WGSL + /* wgsl */ `
struct RangeParams {
  count: u32,
  groups: u32,
  auto_clip: u32,
  log_scale: u32,
  flip_sign: u32,
  _pad0: u32,
  p_low: f32,
  p_high: f32,
};

fn signed_log1p(v: f32) -> f32 {
  if (v >= 0.0) { return log(1.0 + v); }
  return -log(1.0 - v);
}

fn finalize_range(lo_raw: f32, hi_raw: f32, log_scale: u32, flip_sign: u32) -> vec2<f32> {
  var lo = lo_raw;
  var hi = hi_raw;
  if (log_scale == 1u) {
    lo = signed_log1p(lo);
    hi = signed_log1p(hi);
  }
  if (flip_sign == 1u) {
    return vec2<f32>(0.0 - hi, 0.0 - lo);
  }
  return vec2<f32>(lo, hi);
}
`;

const KYMO_MINMAX_PARTIALS_WGSL = KYMO_RANGE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> data: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;

var<workgroup> s_min: array<f32, 256>;
var<workgroup> s_max: array<f32, 256>;
var<workgroup> s_cnt: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
) {
  var lo = 3.4e38;
  var hi = -3.4e38;
  var cnt = 0u;
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    let val = data[i];
    if (display_is_finite(val)) {
      if (cnt == 0u) {
        lo = val;
        hi = val;
      } else {
        lo = min(lo, val);
        hi = max(hi, val);
      }
      cnt = cnt + 1u;
    }
  }
  s_min[lid.x] = lo;
  s_max[lid.x] = hi;
  s_cnt[lid.x] = cnt;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      let c_other = s_cnt[lid.x + s];
      if (c_other > 0u) {
        if (s_cnt[lid.x] == 0u) {
          s_min[lid.x] = s_min[lid.x + s];
          s_max[lid.x] = s_max[lid.x + s];
        } else {
          s_min[lid.x] = min(s_min[lid.x], s_min[lid.x + s]);
          s_max[lid.x] = max(s_max[lid.x], s_max[lid.x + s]);
        }
        s_cnt[lid.x] = s_cnt[lid.x] + c_other;
      }
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    partials[wid.x] = vec4<f32>(s_min[0], s_max[0], bitcast<f32>(s_cnt[0]), 0.0);
  }
}
`;

const KYMO_MINMAX_FINISH_WGSL = KYMO_RANGE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> minmax_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> range_out: array<vec4<f32>>;

var<workgroup> s_min: array<f32, 256>;
var<workgroup> s_max: array<f32, 256>;
var<workgroup> s_cnt: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  var lo = 3.4e38;
  var hi = -3.4e38;
  var cnt = 0u;
  if (lid.x < p.groups) {
    let entry = partials[lid.x];
    let c = bitcast<u32>(entry.z);
    if (c > 0u) {
      lo = entry.x;
      hi = entry.y;
      cnt = c;
    }
  }
  s_min[lid.x] = lo;
  s_max[lid.x] = hi;
  s_cnt[lid.x] = cnt;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      let c_other = s_cnt[lid.x + s];
      if (c_other > 0u) {
        if (s_cnt[lid.x] == 0u) {
          s_min[lid.x] = s_min[lid.x + s];
          s_max[lid.x] = s_max[lid.x + s];
        } else {
          s_min[lid.x] = min(s_min[lid.x], s_min[lid.x + s]);
          s_max[lid.x] = max(s_max[lid.x], s_max[lid.x + s]);
        }
        s_cnt[lid.x] = s_cnt[lid.x] + c_other;
      }
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    let total = s_cnt[0];
    let final_lo = select(0.0, s_min[0], total > 0u);
    let final_hi = select(0.0, s_max[0], total > 0u);
    minmax_out[0] = vec4<f32>(final_lo, final_hi, bitcast<f32>(total), 0.0);
    if (p.auto_clip == 0u || total == 0u || !(final_hi > final_lo)) {
      let shown = finalize_range(final_lo, final_hi, p.log_scale, p.flip_sign);
      range_out[0] = vec4<f32>(shown.x, shown.y, final_lo, final_hi);
    }
  }
}
`;

const KYMO_HIST_BIN_WGSL = KYMO_RANGE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> data: array<f32>;
@group(0) @binding(2) var<storage, read> minmax_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = minmax_in[0];
  let total = bitcast<u32>(m.z);
  let half_span = m.y * 0.5 - m.x * 0.5;
  if (total == 0u || !(half_span > 0.0)) { return; }
  let scale = ${HIST_BINS}.0 / (half_span * 2.0);
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    let val = data[i];
    if (display_is_finite(val)) {
      let bin = min(${HIST_BINS - 1}u, u32(max(0.0, floor((val - m.x) * scale))));
      atomicAdd(&bins[bin], 1u);
    }
  }
}
`;

const KYMO_QUANTILE_FINISH_WGSL = KYMO_RANGE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> bins: array<u32>;
@group(0) @binding(2) var<storage, read> minmax_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> range_out: array<vec4<f32>>;

fn quantile_from_bins(target_count: f32, dmin: f32, span: f32, fallback: f32) -> f32 {
  var cum = 0u;
  for (var i = 0u; i < ${HIST_BINS}u; i = i + 1u) {
    let prev = cum;
    cum = cum + bins[i];
    if (f32(cum) >= target_count) {
      let bin_cnt = max(1u, cum - prev);
      let frac = (target_count - f32(prev)) / f32(bin_cnt);
      return dmin + ((f32(i) + frac) / ${HIST_BINS}.0) * span;
    }
  }
  return fallback;
}

@compute @workgroup_size(1)
fn main() {
  if (p.auto_clip == 0u) { return; }
  let m = minmax_in[0];
  let total = bitcast<u32>(m.z);
  if (total == 0u || !(m.y > m.x)) { return; }
  let span = m.y - m.x;
  let lo = quantile_from_bins(f32(total) * (p.p_low / 100.0), m.x, span, m.x);
  let hi = quantile_from_bins(f32(total) * (p.p_high / 100.0), m.x, span, m.y);
  let shown = finalize_range(lo, hi, p.log_scale, p.flip_sign);
  range_out[0] = vec4<f32>(shown.x, shown.y, m.x, m.y);
}
`;

const KYMO_RENDER_WGSL = DISPLAY_NORMALIZE_WGSL + /* wgsl */ `
struct RenderParams {
  line_len: u32,
  n_frames: u32,
  canvas_w: u32,
  canvas_h: u32,
  log_scale: u32,
  flip_sign: u32,
  smooth_sample: u32,
  bg_rgb: u32,
  zoom: f32,
  pan_x: f32,
  pan_y: f32,
  vmin_pct: f32,
  vmax_pct: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> p: RenderParams;
@group(0) @binding(1) var<storage, read> kymo_data: array<f32>;
@group(0) @binding(2) var<storage, read> range_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lut: array<u32>;

${FULLSCREEN_VERTEX_WGSL}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  if (p.line_len == 0u || p.n_frames == 0u || p.canvas_w == 0u || p.canvas_h == 0u) {
    return unpack_rgb(p.bg_rgb);
  }
  let cw = f32(p.canvas_w);
  let ch = f32(p.canvas_h);
  let image_x = (in.pos.x - p.pan_x) / max(p.zoom, 1e-6);
  let image_y = (in.pos.y - p.pan_y) / max(p.zoom, 1e-6);
  if (image_x < 0.0 || image_y < 0.0 || image_x >= cw || image_y >= ch) {
    return unpack_rgb(p.bg_rgb);
  }
  var val: f32;
  if (p.smooth_sample == 1u) {
    let src_fx = clamp(image_x * f32(p.line_len) / cw - 0.5, 0.0, f32(p.line_len - 1u));
    let src_fy = clamp(image_y * f32(p.n_frames) / ch - 0.5, 0.0, f32(p.n_frames - 1u));
    let x0 = u32(floor(src_fx));
    let y0 = u32(floor(src_fy));
    let x1 = min(x0 + 1u, p.line_len - 1u);
    let y1 = min(y0 + 1u, p.n_frames - 1u);
    let tx = src_fx - f32(x0);
    let ty = src_fy - f32(y0);
    let row0 = y0 * p.line_len;
    let row1 = y1 * p.line_len;
    let v0 = kymo_data[row0 + x0] + (kymo_data[row0 + x1] - kymo_data[row0 + x0]) * tx;
    let v1 = kymo_data[row1 + x0] + (kymo_data[row1 + x1] - kymo_data[row1 + x0]) * tx;
    val = v0 + (v1 - v0) * ty;
  } else {
    let src_x = nearest_texel(image_x, p.line_len, cw);
    let src_y = nearest_texel(image_y, p.n_frames, ch);
    val = kymo_data[src_y * p.line_len + src_x];
  }
  if (p.log_scale == 1u) {
    if (val >= 0.0) { val = log(1.0 + val); } else { val = -log(1.0 - val); }
  }
  if (p.flip_sign == 1u) { val = 0.0 - val; }
  let r = range_in[0];
  let half_span = r.y * 0.5 - r.x * 0.5;
  let vmin = r.x + half_span * (2.0 * clamp(p.vmin_pct, 0.0, 100.0) / 100.0);
  let vmax = r.x + half_span * (2.0 * clamp(p.vmax_pct, 0.0, 100.0) / 100.0);
  let t = display_normalize(val, vmin, vmax);
  let lut_idx = min(u32(t * 255.0), 255u);
  return unpack_rgb(lut[lut_idx]);
}
`;

export class GPUKymographEngine {
  private readonly engine: GPUColormapEngine;
  private readonly device: GPUDevice;

  // Resident stack (uploaded once per stack)
  private stackTexture: GPUTexture | null = null;
  private stackTextureView: GPUTextureView | null = null;
  private stackBuffer: GPUBuffer | null = null;
  private stackUseTexture = false;
  private stackSourceKind: StackSourceKind = "f32";
  private stackFormat: GPUTextureFormat | null = null;
  private stackIsQuantized = false;
  private stackLow = 0;
  private stackScale = 1;
  private stackWidth = 0;
  private stackHeight = 0;
  private stackSlices = 0;
  private stackIdentity: { buffer: ArrayBufferLike; byteOffset: number; byteLength: number; low: number; high: number; kind: string } | null = null;

  // Pipelines
  private sampleTexturePipelines = new Map<StackSourceKind, GPUComputePipeline>();
  private sampleBufferPipeline: GPUComputePipeline | null = null;
  private minmaxPartialsPipeline: GPUComputePipeline | null = null;
  private minmaxFinishPipeline: GPUComputePipeline | null = null;
  private histBinPipeline: GPUComputePipeline | null = null;
  private quantileFinishPipeline: GPUComputePipeline | null = null;
  private renderPipeline: GPURenderPipeline | null = null;

  // Persistent GPU workspace buffers (zero alloc during drag)
  private sampleParamsBuffer: GPUBuffer;
  private rangeParamsBuffer: GPUBuffer;
  private renderParamsBuffer: GPUBuffer;
  private partialsBuffer: GPUBuffer;
  private minmaxBuffer: GPUBuffer;
  private histBuffer: GPUBuffer;
  private rangeBuffer: GPUBuffer;
  private kymoDataBuffer: GPUBuffer | null = null;
  private kymoDataCapacityFloats = 0;

  // Staging scratch for CPU readback (coalesced, non-blocking)
  private rowReadBuffer: GPUBuffer | null = null;
  private rowReadCapacityBytes = 0;
  private rowReadInFlight = false;
  private fullReadBuffer: GPUBuffer | null = null;
  private fullReadCapacityBytes = 0;
  private fullRangeReadBuffer: GPUBuffer;
  private fullReadInFlight = false;
  private rangeReadBuffer: GPUBuffer;
  private rangeReadInFlight = false;

  // Cached bind groups (invalidated only when kymoDataBuffer, stack view, or LUT changes)
  private sampleBindGroup: GPUBindGroup | null = null;
  private minmaxPartialsBindGroup: GPUBindGroup | null = null;
  private minmaxFinishBindGroup: GPUBindGroup | null = null;
  private histBinBindGroup: GPUBindGroup | null = null;
  private quantileFinishBindGroup: GPUBindGroup | null = null;
  private renderBindGroup: GPUBindGroup | null = null;
  private renderBindLut: GPUBuffer | null = null;

  // Scratch CPU uniform views
  private sampleParamsBuf = new ArrayBuffer(64);
  private sampleParamsU32 = new Uint32Array(this.sampleParamsBuf);
  private sampleParamsF32 = new Float32Array(this.sampleParamsBuf);
  private rangeParamsBuf = new ArrayBuffer(32);
  private rangeParamsU32 = new Uint32Array(this.rangeParamsBuf);
  private rangeParamsF32 = new Float32Array(this.rangeParamsBuf);
  private renderParamsBuf = new ArrayBuffer(64);
  private renderParamsU32 = new Uint32Array(this.renderParamsBuf);
  private renderParamsF32 = new Float32Array(this.renderParamsBuf);

  // Current sampled kymograph geometry
  private currentLineLen = 0;
  private currentFrames = 0;
  private disposed = false;
  private validationChecked = false;

  constructor(engine: GPUColormapEngine) {
    this.engine = engine;
    this.device = engine.getDevice();
    this.sampleParamsBuffer = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.rangeParamsBuffer = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.renderParamsBuffer = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.partialsBuffer = this.device.createBuffer({ size: MAX_RANGE_GROUPS * 16, usage: GPUBufferUsage.STORAGE });
    this.minmaxBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this.histBuffer = this.device.createBuffer({ size: HIST_BINS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.rangeBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.fullRangeReadBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.rangeReadBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  hasResidentStack(): boolean {
    return (this.stackUseTexture && this.stackTextureView !== null) || (!this.stackUseTexture && this.stackBuffer !== null);
  }

  getDims(): { lineLen: number; nFrames: number } {
    return { lineLen: this.currentLineLen, nFrames: this.currentFrames };
  }

  /** Upload the stack ONCE; no-op when the identical stack is already resident. */
  uploadStack(source: KymoStackSource): boolean {
    if (this.disposed) return false;
    const { width, height, nSlices } = source;
    if (width < 1 || height < 1 || nSlices < 1) return false;
    const data = source.data;
    if (data.length < width * height * nSlices) return false;
    const low = source.kind === "quantized_u8" ? source.low : 0;
    const high = source.kind === "quantized_u8" ? source.high : 1;
    const sourceTag = source.kind === "quantized_u8" ? "quantized_u8" : data.constructor.name;
    const prev = this.stackIdentity;
    if (
      prev &&
      prev.buffer === data.buffer &&
      prev.byteOffset === data.byteOffset &&
      prev.byteLength === data.byteLength &&
      prev.low === low &&
      prev.high === high &&
      prev.kind === sourceTag &&
      this.stackWidth === width &&
      this.stackHeight === height &&
      this.stackSlices === nSlices &&
      this.hasResidentStack()
    ) {
      return true;
    }

    const { format, kind, isQuantized } = stackTextureFormat(source);
    const decoding = isQuantized ? uint8Decoding(low, high) : { low: 0, scale: 1 };
    const canTexture =
      width <= this.device.limits.maxTextureDimension2D &&
      height <= this.device.limits.maxTextureDimension2D &&
      nSlices <= this.device.limits.maxTextureArrayLayers;

    if (canTexture) {
      this.ensureSampleTexturePipeline(kind);
      const needsNewTexture =
        !this.stackTexture ||
        this.stackWidth !== width ||
        this.stackHeight !== height ||
        this.stackSlices !== nSlices ||
        this.stackFormat !== format;
      if (needsNewTexture) {
        this.stackTexture?.destroy();
        this.stackTexture = guardGPUMemory(this.device, `kymograph stack ${nSlices}x${height}x${width}`, () =>
          this.device.createTexture({
            size: { width, height, depthOrArrayLayers: nSlices },
            format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          }),
        );
        this.stackTextureView = this.stackTexture.createView({ dimension: "2d-array" });
        this.stackFormat = format;
        this.sampleBindGroup = null;
      }
      if (this.stackSourceKind !== kind) this.sampleBindGroup = null;
      this.stackSourceKind = kind;
      const texture = this.stackTexture!;
      const rowBytes = width * data.BYTES_PER_ELEMENT;
      const sliceBytes = rowBytes * height;
      const slicesPerChunk = Math.max(1, Math.floor(UPLOAD_CHUNK_BYTES / Math.max(1, sliceBytes)));
      for (let slice = 0; slice < nSlices; slice += slicesPerChunk) {
        const layers = Math.min(slicesPerChunk, nSlices - slice);
        this.device.queue.writeTexture(
          { texture, origin: { x: 0, y: 0, z: slice } },
          data.buffer as ArrayBuffer,
          { offset: data.byteOffset + slice * sliceBytes, bytesPerRow: rowBytes, rowsPerImage: height },
          { width, height, depthOrArrayLayers: layers },
        );
      }
      this.stackUseTexture = true;
      this.stackBuffer?.destroy();
      this.stackBuffer = null;
    } else {
      this.ensureSampleBufferPipeline();
      this.stackTexture?.destroy();
      this.stackTexture = null;
      this.stackTextureView = null;
      this.stackFormat = null;
      const count = width * height * nSlices;
      if (count * 4 > this.device.limits.maxStorageBufferBindingSize) return false;
      const floats = new Float32Array(count);
      if (isQuantized) {
        for (let i = 0; i < count; i++) floats[i] = data[i] * decoding.scale + decoding.low;
      } else {
        floats.set(data.subarray(0, count));
      }
      if (!this.stackBuffer || this.stackWidth * this.stackHeight * this.stackSlices !== count) {
        this.stackBuffer?.destroy();
        this.stackBuffer = guardGPUMemory(this.device, `kymograph buffer ${nSlices}x${height}x${width}`, () =>
          this.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        );
        this.sampleBindGroup = null;
      }
      this.device.queue.writeBuffer(this.stackBuffer, 0, floats.buffer, floats.byteOffset, floats.byteLength);
      this.stackUseTexture = false;
    }

    this.stackIsQuantized = isQuantized && this.stackUseTexture;
    this.stackLow = this.stackIsQuantized ? decoding.low : 0;
    this.stackScale = this.stackIsQuantized ? decoding.scale : 1;
    this.stackWidth = width;
    this.stackHeight = height;
    this.stackSlices = nSlices;
    this.stackIdentity = { buffer: data.buffer, byteOffset: data.byteOffset, byteLength: data.byteLength, low, high, kind: sourceTag };
    return true;
  }

  private ensureSampleTexturePipeline(kind: StackSourceKind): GPUComputePipeline {
    let pipe = this.sampleTexturePipelines.get(kind);
    if (!pipe) {
      const bindGroupLayout = this.device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          {
            binding: 1,
            visibility: GPUShaderStage.COMPUTE,
            texture: {
              sampleType: kind === "f32" ? "unfilterable-float" : kind === "u32" ? "uint" : "sint",
              viewDimension: "2d-array",
            },
          },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      pipe = this.device.createComputePipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
        compute: {
          module: this.device.createShaderModule({ code: kymoSampleShader(kind) }),
          entryPoint: "main",
        },
      });
      this.sampleTexturePipelines.set(kind, pipe);
    }
    return pipe;
  }

  private ensureSampleBufferPipeline(): GPUComputePipeline {
    this.sampleBufferPipeline ??= computePipeline(this.device, kymoSampleShader("buffer"));
    return this.sampleBufferPipeline;
  }

  private ensureRangePipelines(): void {
    this.minmaxPartialsPipeline ??= computePipeline(this.device, KYMO_MINMAX_PARTIALS_WGSL);
    this.minmaxFinishPipeline ??= computePipeline(this.device, KYMO_MINMAX_FINISH_WGSL);
    this.histBinPipeline ??= computePipeline(this.device, KYMO_HIST_BIN_WGSL);
    this.quantileFinishPipeline ??= computePipeline(this.device, KYMO_QUANTILE_FINISH_WGSL);
  }

  private ensureRenderPipeline(format: GPUTextureFormat): GPURenderPipeline {
    this.renderPipeline ??= renderPipeline(this.device, KYMO_RENDER_WGSL, format);
    return this.renderPipeline;
  }

  private ensureKymoDataCapacity(floatCount: number): boolean {
    if (this.kymoDataBuffer && this.kymoDataCapacityFloats >= floatCount) return true;
    const grown = Math.max(floatCount, Math.ceil(this.kymoDataCapacityFloats * 1.5), 1024);
    this.kymoDataBuffer?.destroy();
    this.kymoDataBuffer = guardGPUMemory(this.device, `kymograph image ${grown} floats`, () =>
      this.device.createBuffer({
        size: grown * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );
    this.kymoDataCapacityFloats = grown;
    this.sampleBindGroup = null;
    this.minmaxPartialsBindGroup = null;
    this.histBinBindGroup = null;
    this.renderBindGroup = null;
    return true;
  }

  private ensureSampleBindGroup(pipeline: GPUComputePipeline): GPUBindGroup | null {
    if (!this.kymoDataBuffer) return null;
    const stackResource: GPUBindingResource | null = this.stackUseTexture
      ? this.stackTextureView
      : (this.stackBuffer ? { buffer: this.stackBuffer } : null);
    if (!stackResource) return null;
    if (!this.sampleBindGroup) {
      this.sampleBindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.sampleParamsBuffer } },
          { binding: 1, resource: stackResource },
          { binding: 2, resource: { buffer: this.kymoDataBuffer } },
        ],
      });
    }
    return this.sampleBindGroup;
  }

  private ensureRangeBindGroups(): void {
    if (!this.kymoDataBuffer) return;
    this.ensureRangePipelines();
    this.minmaxPartialsBindGroup ??= this.device.createBindGroup({
      layout: this.minmaxPartialsPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
        { binding: 1, resource: { buffer: this.kymoDataBuffer } },
        { binding: 2, resource: { buffer: this.partialsBuffer } },
      ],
    });
    this.minmaxFinishBindGroup ??= this.device.createBindGroup({
      layout: this.minmaxFinishPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
        { binding: 1, resource: { buffer: this.partialsBuffer } },
        { binding: 2, resource: { buffer: this.minmaxBuffer } },
        { binding: 3, resource: { buffer: this.rangeBuffer } },
      ],
    });
    this.histBinBindGroup ??= this.device.createBindGroup({
      layout: this.histBinPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
        { binding: 1, resource: { buffer: this.kymoDataBuffer } },
        { binding: 2, resource: { buffer: this.minmaxBuffer } },
        { binding: 3, resource: { buffer: this.histBuffer } },
      ],
    });
    this.quantileFinishBindGroup ??= this.device.createBindGroup({
      layout: this.quantileFinishPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
        { binding: 1, resource: { buffer: this.histBuffer } },
        { binding: 2, resource: { buffer: this.minmaxBuffer } },
        { binding: 3, resource: { buffer: this.rangeBuffer } },
      ],
    });
  }

  private encodeRangePasses(encoder: GPUCommandEncoder, count: number, display: KymoDisplayRequest): void {
    const groups = Math.max(1, Math.min(MAX_RANGE_GROUPS, Math.ceil(count / 256)));
    this.rangeParamsU32[0] = count;
    this.rangeParamsU32[1] = groups;
    this.rangeParamsU32[2] = display.autoContrast ? 1 : 0;
    this.rangeParamsU32[3] = display.logScale ? 1 : 0;
    this.rangeParamsU32[4] = display.flipSign ? 1 : 0;
    this.rangeParamsU32[5] = 0;
    this.rangeParamsF32[6] = display.percentileLow;
    this.rangeParamsF32[7] = display.percentileHigh;
    this.device.queue.writeBuffer(this.rangeParamsBuffer, 0, this.rangeParamsBuf);
    this.ensureRangeBindGroups();

    const p1 = encoder.beginComputePass();
    p1.setPipeline(this.minmaxPartialsPipeline!);
    p1.setBindGroup(0, this.minmaxPartialsBindGroup!);
    p1.dispatchWorkgroups(groups);
    p1.end();

    const p2 = encoder.beginComputePass();
    p2.setPipeline(this.minmaxFinishPipeline!);
    p2.setBindGroup(0, this.minmaxFinishBindGroup!);
    p2.dispatchWorkgroups(1);
    p2.end();

    if (display.autoContrast) {
      encoder.clearBuffer(this.histBuffer, 0, HIST_BINS * 4);
      const p3 = encoder.beginComputePass();
      p3.setPipeline(this.histBinPipeline!);
      p3.setBindGroup(0, this.histBinBindGroup!);
      p3.dispatchWorkgroups(groups);
      p3.end();

      const p4 = encoder.beginComputePass();
      p4.setPipeline(this.quantileFinishPipeline!);
      p4.setBindGroup(0, this.quantileFinishBindGroup!);
      p4.dispatchWorkgroups(1);
      p4.end();
    }
  }

  private encodeRenderPass(encoder: GPUCommandEncoder, ctx: GPUCanvasContext, display: KymoDisplayRequest): boolean {
    if (!this.kymoDataBuffer) return false;
    const format = navigator.gpu.getPreferredCanvasFormat();
    const pipeline = this.ensureRenderPipeline(format);
    const lutBuffer = this.engine.namedLutBuffer(display.lutName, display.lut);
    if (!this.renderBindGroup || this.renderBindLut !== lutBuffer) {
      this.renderBindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.renderParamsBuffer } },
          { binding: 1, resource: { buffer: this.kymoDataBuffer } },
          { binding: 2, resource: { buffer: this.rangeBuffer } },
          { binding: 3, resource: { buffer: lutBuffer } },
        ],
      });
      this.renderBindLut = lutBuffer;
    }

    const lineLen = Math.max(1, Math.round(display.lineLen));
    const nFrames = Math.max(1, Math.round(display.nFrames));
    const canvasW = Math.max(1, Math.round(display.canvasW));
    const canvasH = Math.max(1, Math.round(display.canvasH));
    const smoothSample = display.smooth && (lineLen < canvasW || nFrames < canvasH) ? 1 : 0;

    this.renderParamsU32[0] = lineLen;
    this.renderParamsU32[1] = nFrames;
    this.renderParamsU32[2] = canvasW;
    this.renderParamsU32[3] = canvasH;
    this.renderParamsU32[4] = display.logScale ? 1 : 0;
    this.renderParamsU32[5] = display.flipSign ? 1 : 0;
    this.renderParamsU32[6] = smoothSample;
    this.renderParamsU32[7] = display.bgRgb & 0xffffff;
    this.renderParamsF32[8] = Math.max(1e-6, display.zoom);
    this.renderParamsF32[9] = display.panX;
    this.renderParamsF32[10] = display.panY;
    this.renderParamsF32[11] = display.vminPct;
    this.renderParamsF32[12] = display.vmaxPct;
    this.renderParamsF32[13] = 0;
    this.renderParamsF32[14] = 0;
    this.renderParamsF32[15] = 0;
    this.device.queue.writeBuffer(this.renderParamsBuffer, 0, this.renderParamsBuf);

    const texture = ctx.getCurrentTexture();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: texture.createView(),
        loadOp: "clear" as GPULoadOp,
        storeOp: "store" as GPUStoreOp,
        clearValue: {
          r: (display.bgRgb & 0xff) / 255,
          g: ((display.bgRgb >> 8) & 0xff) / 255,
          b: ((display.bgRgb >> 16) & 0xff) / 255,
          a: 1,
        },
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.renderBindGroup);
    pass.draw(3);
    pass.end();
    return true;
  }

  /**
   * Sample the profile line across all frames, reduce the auto/full range, and
   * render directly to the kymograph WebGPU canvas in ONE queue submission.
   */
  computeAndRender(
    ctx: GPUCanvasContext,
    sample: KymoSampleRequest,
    display: Omit<KymoDisplayRequest, "lineLen" | "nFrames">,
  ): { lineLen: number; nFrames: number } | null {
    if (this.disposed || !this.hasResidentStack()) return null;
    const lineLen = kymoLineLength(sample.row0, sample.col0, sample.row1, sample.col1);
    const nFrames = this.stackSlices;
    if (lineLen < 2 || nFrames < 1) return null;
    const count = lineLen * nFrames;
    const checkValidation = !this.validationChecked;
    if (checkValidation) {
      this.validationChecked = true;
      this.device.pushErrorScope("validation");
    }
    try {
      this.ensureKymoDataCapacity(count);

      const samplePipeline = this.stackUseTexture
        ? this.ensureSampleTexturePipeline(this.stackSourceKind)
        : this.ensureSampleBufferPipeline();
      const sampleGroup = this.ensureSampleBindGroup(samplePipeline);
      if (!sampleGroup) return null;

      const integerWidth = Math.max(1, Math.round(sample.profileWidth));
      this.sampleParamsU32[0] = this.stackWidth;
      this.sampleParamsU32[1] = this.stackHeight;
      this.sampleParamsU32[2] = lineLen;
      this.sampleParamsU32[3] = nFrames;
      this.sampleParamsU32[4] = integerWidth;
      this.sampleParamsU32[5] = this.stackIsQuantized ? 1 : 0;
      this.sampleParamsU32[6] = 0;
      this.sampleParamsU32[7] = 0;
      this.sampleParamsF32[8] = sample.row0;
      this.sampleParamsF32[9] = sample.col0;
      this.sampleParamsF32[10] = sample.row1;
      this.sampleParamsF32[11] = sample.col1;
      this.sampleParamsF32[12] = this.stackLow;
      this.sampleParamsF32[13] = this.stackScale;
      this.sampleParamsF32[14] = 0;
      this.sampleParamsF32[15] = 0;
      this.device.queue.writeBuffer(this.sampleParamsBuffer, 0, this.sampleParamsBuf);

      this.currentLineLen = lineLen;
      this.currentFrames = nFrames;

      const encoder = this.device.createCommandEncoder();
      const samplePass = encoder.beginComputePass();
      samplePass.setPipeline(samplePipeline);
      samplePass.setBindGroup(0, sampleGroup);
      samplePass.dispatchWorkgroups(Math.ceil(lineLen / 16), Math.ceil(nFrames / 16), 1);
      samplePass.end();

      const fullDisplay: KymoDisplayRequest = { ...display, lineLen, nFrames };
      this.encodeRangePasses(encoder, count, fullDisplay);
      if (!this.encodeRenderPass(encoder, ctx, fullDisplay)) return null;
      this.device.queue.submit([encoder.finish()]);
      return { lineLen, nFrames };
    } finally {
      if (checkValidation) {
        void this.device.popErrorScope().then(
          (err) => { if (err) console.error("[GPUKymographEngine] WebGPU validation error:", err.message); },
          () => {},
        );
      }
    }
  }

  /**
   * Repaint the kymograph directly from the resident GPU kymograph buffer
   * (zoom, pan, colormap, vmin/vmax, smooth, log, auto, flip_sign) with zero
   * resampling and zero CPU readback.
   */
  renderOnly(
    ctx: GPUCanvasContext,
    display: KymoDisplayRequest,
    recomputeRange: boolean,
  ): boolean {
    if (this.disposed || !this.kymoDataBuffer || this.currentLineLen < 2 || this.currentFrames < 1) return false;
    const count = this.currentLineLen * this.currentFrames;
    const encoder = this.device.createCommandEncoder();
    if (recomputeRange) {
      this.encodeRangePasses(encoder, count, display);
    }
    if (!this.encodeRenderPass(encoder, ctx, display)) return false;
    this.device.queue.submit([encoder.finish()]);
    return true;
  }

  /**
   * Non-blocking single-row readback for the 1D line-profile sparkline during a
   * drag. Drops overlapping requests while a read is in flight so drags never stall.
   */
  async readSingleRowAsync(frameIdx: number): Promise<Float32Array | null> {
    if (this.disposed || this.rowReadInFlight || !this.kymoDataBuffer) return null;
    const lineLen = this.currentLineLen;
    const nFrames = this.currentFrames;
    if (lineLen < 2 || nFrames < 1) return null;
    const clampedFrame = Math.max(0, Math.min(nFrames - 1, Math.round(frameIdx)));
    const byteOffset = clampedFrame * lineLen * 4;
    const byteLength = lineLen * 4;
    if (!this.rowReadBuffer || this.rowReadCapacityBytes < byteLength) {
      this.rowReadBuffer?.destroy();
      this.rowReadBuffer = this.device.createBuffer({
        size: Math.max(byteLength, 256),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this.rowReadCapacityBytes = Math.max(byteLength, 256);
    }
    this.rowReadInFlight = true;
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.kymoDataBuffer, byteOffset, this.rowReadBuffer, 0, byteLength);
      this.device.queue.submit([encoder.finish()]);
      await this.rowReadBuffer.mapAsync(GPUMapMode.READ, 0, byteLength);
      if (this.disposed) return null;
      const copy = new Float32Array(this.rowReadBuffer.getMappedRange(0, byteLength).slice(0));
      this.rowReadBuffer.unmap();
      return copy;
    } catch {
      try { this.rowReadBuffer?.unmap(); } catch { /* ignore */ }
      return null;
    } finally {
      this.rowReadInFlight = false;
    }
  }

  /** Read only the 16-byte GPU-reduced range (displayMin, displayMax, rawMin, rawMax). */
  async readRangeAsync(): Promise<{ displayMin: number; displayMax: number; rawMin: number; rawMax: number } | null> {
    if (this.disposed || this.rangeReadInFlight) return null;
    this.rangeReadInFlight = true;
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.rangeBuffer, 0, this.rangeReadBuffer, 0, 16);
      this.device.queue.submit([encoder.finish()]);
      await this.rangeReadBuffer.mapAsync(GPUMapMode.READ, 0, 16);
      if (this.disposed) return null;
      const vals = new Float32Array(this.rangeReadBuffer.getMappedRange(0, 16).slice(0));
      this.rangeReadBuffer.unmap();
      return { displayMin: vals[0], displayMax: vals[1], rawMin: vals[2], rawMax: vals[3] };
    } catch {
      try { this.rangeReadBuffer.unmap(); } catch { /* ignore */ }
      return null;
    } finally {
      this.rangeReadInFlight = false;
    }
  }

  /**
   * Read the full kymograph array + reduced range on drag settle / open / mode switch
   * for histogram bins, stats, and click-intensity readout.
   */
  async readFullDataAndRangeAsync(): Promise<KymoReadbackResult | null> {
    if (this.disposed || this.fullReadInFlight || !this.kymoDataBuffer) return null;
    const lineLen = this.currentLineLen;
    const nFrames = this.currentFrames;
    const count = lineLen * nFrames;
    if (lineLen < 2 || nFrames < 1) return null;
    const byteLength = count * 4;
    if (!this.fullReadBuffer || this.fullReadCapacityBytes < byteLength) {
      this.fullReadBuffer?.destroy();
      this.fullReadBuffer = this.device.createBuffer({
        size: Math.max(byteLength, 256),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this.fullReadCapacityBytes = Math.max(byteLength, 256);
    }
    this.fullReadInFlight = true;
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.kymoDataBuffer, 0, this.fullReadBuffer, 0, byteLength);
      encoder.copyBufferToBuffer(this.rangeBuffer, 0, this.fullRangeReadBuffer, 0, 16);
      this.device.queue.submit([encoder.finish()]);
      await Promise.all([
        this.fullReadBuffer.mapAsync(GPUMapMode.READ, 0, byteLength),
        this.fullRangeReadBuffer.mapAsync(GPUMapMode.READ, 0, 16),
      ]);
      if (this.disposed) return null;
      const data = new Float32Array(this.fullReadBuffer.getMappedRange(0, byteLength).slice(0));
      const range = new Float32Array(this.fullRangeReadBuffer.getMappedRange(0, 16).slice(0));
      this.fullReadBuffer.unmap();
      this.fullRangeReadBuffer.unmap();
      return {
        data,
        lineLen,
        nFrames,
        displayMin: range[0],
        displayMax: range[1],
        rawMin: range[2],
        rawMax: range[3],
      };
    } catch {
      try { this.fullReadBuffer?.unmap(); } catch { /* ignore */ }
      try { this.fullRangeReadBuffer.unmap(); } catch { /* ignore */ }
      return null;
    } finally {
      this.fullReadInFlight = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stackTexture?.destroy();
    this.stackTexture = null;
    this.stackTextureView = null;
    this.stackBuffer?.destroy();
    this.stackBuffer = null;
    this.kymoDataBuffer?.destroy();
    this.kymoDataBuffer = null;
    this.sampleParamsBuffer.destroy();
    this.rangeParamsBuffer.destroy();
    this.renderParamsBuffer.destroy();
    this.partialsBuffer.destroy();
    this.minmaxBuffer.destroy();
    this.histBuffer.destroy();
    this.rangeBuffer.destroy();
    this.rowReadBuffer?.destroy();
    this.rowReadBuffer = null;
    this.fullReadBuffer?.destroy();
    this.fullReadBuffer = null;
    this.fullRangeReadBuffer.destroy();
    this.rangeReadBuffer.destroy();
    this.sampleBindGroup = null;
    this.minmaxPartialsBindGroup = null;
    this.minmaxFinishBindGroup = null;
    this.histBinBindGroup = null;
    this.quantileFinishBindGroup = null;
    this.renderBindGroup = null;
    this.stackIdentity = null;
  }
}
