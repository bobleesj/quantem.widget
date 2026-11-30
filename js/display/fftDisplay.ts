/// <reference types="@webgpu/types" />
/**
 * Persistent WebGPU display FFT engine.
 *
 * Keeps spatial upload / Hann window / zero-pad, shared-memory 2D FFT, fftshift
 * + log1p magnitude, 2-stage coarse+refined percentile range + histogram
 * reduction, and fullscreen colormap rendering in GPU buffers with zero per-frame
 * CPU readback during playback, zoom, pan, or contrast drags.
 */

import { type GPUColormapEngine } from "./colormapEngine";
import { guardGPUMemory, onGPULost } from "./device";
import { DISPLAY_NORMALIZE_WGSL, FULLSCREEN_VERTEX_WGSL } from "./displayShaders";
import { nextPow2, requireWebGPUFFT, type WebGPUFFT } from "./fft";
import { computePipeline, renderPipeline } from "./pipelines";

const DISPLAY_HIST_BINS = 256;

export interface FftDisplayOptions {
  srcWidth: number;
  srcHeight: number;
  fftWidth: number;
  fftHeight: number;
  canvasW: number;
  canvasH: number;
  hannWindow: boolean;
  logScale: boolean;
  autoContrast: boolean;
  dcMaskRadius: number;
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

export interface FftRangeHistResult {
  displayMin: number;
  displayMax: number;
  rawMin: number;
  rawMax: number;
  bins: Uint32Array;
}

const MAX_RANGE_GROUPS = 256;
const HIST_BINS = 1024;

const FFT_MEAN_PARTIALS_WGSL = /* wgsl */ `
struct PrepParams {
  src_w: u32,
  src_h: u32,
  pw: u32,
  ph: u32,
  count: u32,
  groups: u32,
  hann: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;

var<workgroup> s_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
) {
  var total = 0.0;
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    let v = src[i];
    if ((bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u) {
      total = total + v;
    }
  }
  s_sum[lid.x] = total;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      s_sum[lid.x] = s_sum[lid.x] + s_sum[lid.x + s];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    partials[wid.x] = s_sum[0];
  }
}
`;

const FFT_MEAN_FINISH_WGSL = /* wgsl */ `
struct PrepParams {
  src_w: u32,
  src_h: u32,
  pw: u32,
  ph: u32,
  count: u32,
  groups: u32,
  hann: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> mean_out: array<f32>;

var<workgroup> s_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  var total = 0.0;
  if (lid.x < p.groups) {
    total = partials[lid.x];
  }
  s_sum[lid.x] = total;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      s_sum[lid.x] = s_sum[lid.x] + s_sum[lid.x + s];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    mean_out[0] = s_sum[0] / f32(max(1u, p.count));
  }
}
`;

const FFT_PREPARE_WGSL = /* wgsl */ `
struct PrepParams {
  src_w: u32,
  src_h: u32,
  pw: u32,
  ph: u32,
  count: u32,
  groups: u32,
  hann: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> mean_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> complex_out: array<vec2<f32>>;

const TWO_PI = 6.283185307179586;

fn hann_weight(idx: u32, size: u32) -> f32 {
  if (size <= 1u) { return 0.0; }
  return 0.5 * (1.0 - cos(TWO_PI * f32(idx) / f32(size - 1u)));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let col = gid.x;
  let row = gid.y;
  if (col >= p.pw || row >= p.ph) { return; }
  var val = 0.0;
  if (col < p.src_w && row < p.src_h) {
    let raw = src[row * p.src_w + col];
    let centered = raw - mean_in[0];
    if (p.hann == 1u) {
      val = centered * (hann_weight(row, p.src_h) * hann_weight(col, p.src_w));
    } else {
      val = centered;
    }
  }
  complex_out[row * p.pw + col] = vec2<f32>(val, 0.0);
}
`;

const FFT_MAG_SHIFT_WGSL = /* wgsl */ `
struct MagParams {
  pw: u32,
  ph: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: MagParams;
@group(0) @binding(1) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> mag_out: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let col = gid.x;
  let row = gid.y;
  if (col >= p.pw || row >= p.ph) { return; }
  let c = spectrum[row * p.pw + col];
  let out_row = (row + (p.ph >> 1u)) % p.ph;
  let out_col = (col + (p.pw >> 1u)) % p.pw;
  mag_out[out_row * p.pw + out_col] = sqrt(c.x * c.x + c.y * c.y);
}
`;

const FFT_RANGE_COMMON_WGSL = DISPLAY_NORMALIZE_WGSL + /* wgsl */ `
struct RangeParams {
  pw: u32,
  ph: u32,
  count: u32,
  groups: u32,
  auto_clip: u32,
  log_scale: u32,
  dc_radius_sq: u32,
  _pad0: u32,
};

fn fft_log1p(x: f32) -> f32 {
  let u = 1.0 + x;
  if (u == 1.0) { return x; }
  return log(u) * (x / (u - 1.0));
}

fn fft_sample_val(mag: f32, log_scale: u32) -> f32 {
  if (log_scale == 1u) { return fft_log1p(mag); }
  return mag;
}

fn is_masked_dc(idx: u32, pw: u32, ph: u32, dc_radius_sq: u32) -> bool {
  if (dc_radius_sq == 0u) { return false; }
  let r = i32(idx / pw) - i32(ph >> 1u);
  let c = i32(idx % pw) - i32(pw >> 1u);
  return u32(r * r + c * c) <= dc_radius_sq;
}
`;

const FFT_MINMAX_PARTIALS_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> mag_data: array<f32>;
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
  let mask_dc = select(0u, p.dc_radius_sq, p.auto_clip == 1u);
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    if (is_masked_dc(i, p.pw, p.ph, mask_dc)) { continue; }
    let val = fft_sample_val(mag_data[i], p.log_scale);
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

const FFT_MINMAX_FINISH_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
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
      range_out[0] = vec4<f32>(final_lo, final_hi, final_lo, final_hi);
    }
  }
}
`;

const FFT_COARSE_HIST_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> mag_data: array<f32>;
@group(0) @binding(2) var<storage, read> minmax_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = minmax_in[0];
  let total = bitcast<u32>(m.z);
  let span = m.y - m.x;
  if (total == 0u || !(span > 0.0)) { return; }
  let scale = ${HIST_BINS}.0 / span;
  let mask_dc = select(0u, p.dc_radius_sq, p.auto_clip == 1u);
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    if (is_masked_dc(i, p.pw, p.ph, mask_dc)) { continue; }
    let val = fft_sample_val(mag_data[i], p.log_scale);
    if (display_is_finite(val)) {
      let bin = min(${HIST_BINS - 1}u, u32(max(0.0, floor((val - m.x) * scale))));
      atomicAdd(&bins[bin], 1u);
    }
  }
}
`;

const FFT_COARSE_SELECT_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> bins: array<u32>;
@group(0) @binding(2) var<storage, read> minmax_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> coarse_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
  let m = minmax_in[0];
  let total = bitcast<u32>(m.z);
  let span = m.y - m.x;
  if (p.auto_clip == 0u || total == 0u || !(span > 0.0)) {
    coarse_out[0] = vec4<f32>(m.x, m.y, 0.0, 0.0);
    return;
  }
  let target_count = ceil(f32(total) * 0.999);
  var cum = 0u;
  var coarse_bin = ${HIST_BINS - 1}u;
  var count_before = 0u;
  for (var i = 0u; i < ${HIST_BINS}u; i = i + 1u) {
    let prev = cum;
    cum = cum + bins[i];
    if (f32(cum) >= target_count) {
      coarse_bin = i;
      count_before = prev;
      break;
    }
  }
  let coarse_min = m.x + (f32(coarse_bin) / ${HIST_BINS}.0) * span;
  let coarse_max = select(m.x + (f32(coarse_bin + 1u) / ${HIST_BINS}.0) * span, m.y, coarse_bin == ${HIST_BINS - 1}u);
  coarse_out[0] = vec4<f32>(coarse_min, coarse_max, bitcast<f32>(count_before), bitcast<f32>(coarse_bin));
}
`;

const FFT_REFINED_HIST_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> mag_data: array<f32>;
@group(0) @binding(2) var<storage, read> coarse_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> refined_bins: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (p.auto_clip == 0u) { return; }
  let c = coarse_in[0];
  let coarse_min = c.x;
  let coarse_max = c.y;
  let coarse_bin = bitcast<u32>(c.w);
  let span = coarse_max - coarse_min;
  if (!(span > 0.0)) { return; }
  let scale = ${HIST_BINS}.0 / span;
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    if (is_masked_dc(i, p.pw, p.ph, p.dc_radius_sq)) { continue; }
    let val = fft_sample_val(mag_data[i], p.log_scale);
    let in_bin = val >= coarse_min && select(val < coarse_max, val <= coarse_max, coarse_bin == ${HIST_BINS - 1}u);
    if (display_is_finite(val) && in_bin) {
      let bin = min(${HIST_BINS - 1}u, u32(max(0.0, floor((val - coarse_min) * scale))));
      atomicAdd(&refined_bins[bin], 1u);
    }
  }
}
`;

const FFT_QUANTILE_FINISH_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> refined_bins: array<u32>;
@group(0) @binding(2) var<storage, read> minmax_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> coarse_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> range_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
  if (p.auto_clip == 0u) { return; }
  let m = minmax_in[0];
  let c = coarse_in[0];
  let total = bitcast<u32>(m.z);
  let coarse_span = c.y - c.x;
  if (total == 0u || !(m.y > m.x) || !(coarse_span > 0.0)) {
    range_out[0] = vec4<f32>(m.x, m.y, m.x, m.y);
    return;
  }
  let target_count = ceil(f32(total) * 0.999);
  let count_before = bitcast<u32>(c.z);
  let refined_target = max(1.0, target_count - f32(count_before));
  var cum = 0u;
  var refined_bin = ${HIST_BINS - 1}u;
  for (var i = 0u; i < ${HIST_BINS}u; i = i + 1u) {
    cum = cum + refined_bins[i];
    if (f32(cum) >= refined_target) {
      refined_bin = i;
      break;
    }
  }
  let percentile_max = min(m.y, c.x + (f32(refined_bin + 1u) / ${HIST_BINS}.0) * coarse_span);
  range_out[0] = vec4<f32>(m.x, percentile_max, m.x, m.y);
}
`;

const FFT_DISPLAY_HIST_WGSL = FFT_RANGE_COMMON_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: RangeParams;
@group(0) @binding(1) var<storage, read> mag_data: array<f32>;
@group(0) @binding(2) var<storage, read> range_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> display_bins: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let r = range_in[0];
  let lo = r.x;
  let hi = r.y;
  let half_span = hi * 0.5 - lo * 0.5;
  if (!(half_span > 0.0)) { return; }
  let scale = ${DISPLAY_HIST_BINS}.0 / (half_span * 2.0);
  let mask_dc = select(0u, p.dc_radius_sq, p.auto_clip == 1u);
  let stride = max(p.groups, 1u) * 256u;
  let steps = min(p.count / stride + 1u, 1024u);
  for (var step = 0u; step < steps; step = step + 1u) {
    let i = gid.x + step * stride;
    if (i >= p.count) { break; }
    if (is_masked_dc(i, p.pw, p.ph, mask_dc)) { continue; }
    let val = fft_sample_val(mag_data[i], p.log_scale);
    if (display_is_finite(val) && val >= lo && val <= hi) {
      let bin = min(${DISPLAY_HIST_BINS - 1}u, u32(max(0.0, floor((val - lo) * scale))));
      atomicAdd(&display_bins[bin], 1u);
    }
  }
}
`;

const FFT_RENDER_WGSL = DISPLAY_NORMALIZE_WGSL + /* wgsl */ `
struct RenderParams {
  fft_w: u32,
  fft_h: u32,
  canvas_w: u32,
  canvas_h: u32,
  log_scale: u32,
  smooth_sample: u32,
  bg_rgb: u32,
  _pad0: u32,
  zoom: f32,
  pan_x: f32,
  pan_y: f32,
  vmin_pct: f32,
  vmax_pct: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> p: RenderParams;
@group(0) @binding(1) var<storage, read> mag_data: array<f32>;
@group(0) @binding(2) var<storage, read> range_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lut: array<u32>;

${FULLSCREEN_VERTEX_WGSL}

fn fft_log1p(x: f32) -> f32 {
  let u = 1.0 + x;
  if (u == 1.0) { return x; }
  return log(u) * (x / (u - 1.0));
}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  if (p.fft_w == 0u || p.fft_h == 0u || p.canvas_w == 0u || p.canvas_h == 0u) {
    return unpack_rgb(p.bg_rgb);
  }
  let cw = f32(p.canvas_w);
  let ch = f32(p.canvas_h);
  let image_x = (in.pos.x - p.pan_x) / max(p.zoom, 1e-6);
  let image_y = (in.pos.y - p.pan_y) / max(p.zoom, 1e-6);
  if (image_x < 0.0 || image_y < 0.0 || image_x >= cw || image_y >= ch) {
    return unpack_rgb(p.bg_rgb);
  }
  var raw_val: f32;
  if (p.smooth_sample == 1u) {
    let src_fx = clamp(image_x * f32(p.fft_w) / cw - 0.5, 0.0, f32(p.fft_w - 1u));
    let src_fy = clamp(image_y * f32(p.fft_h) / ch - 0.5, 0.0, f32(p.fft_h - 1u));
    let x0 = u32(floor(src_fx));
    let y0 = u32(floor(src_fy));
    let x1 = min(x0 + 1u, p.fft_w - 1u);
    let y1 = min(y0 + 1u, p.fft_h - 1u);
    let tx = src_fx - f32(x0);
    let ty = src_fy - f32(y0);
    let row0 = y0 * p.fft_w;
    let row1 = y1 * p.fft_w;
    let v0 = mag_data[row0 + x0] + (mag_data[row0 + x1] - mag_data[row0 + x0]) * tx;
    let v1 = mag_data[row1 + x0] + (mag_data[row1 + x1] - mag_data[row1 + x0]) * tx;
    raw_val = v0 + (v1 - v0) * ty;
  } else {
    let src_x = nearest_texel(image_x, p.fft_w, cw);
    let src_y = nearest_texel(image_y, p.fft_h, ch);
    raw_val = mag_data[src_y * p.fft_w + src_x];
  }
  let val = select(raw_val, fft_log1p(raw_val), p.log_scale == 1u);
  let r = range_in[0];
  let half_span = r.y * 0.5 - r.x * 0.5;
  let vmin = r.x + half_span * (2.0 * clamp(p.vmin_pct, 0.0, 100.0) / 100.0);
  let vmax = r.x + half_span * (2.0 * clamp(p.vmax_pct, 0.0, 100.0) / 100.0);
  let t = display_normalize(val, vmin, vmax);
  let lut_idx = min(u32(t * 255.0), 255u);
  return unpack_rgb(lut[lut_idx]);
}
`;

export class GPUFftDisplayEngine {
  private readonly engine: GPUColormapEngine;
  private readonly device: GPUDevice;
  private fft: WebGPUFFT | null = null;
  private fftPromise: Promise<WebGPUFFT | null> | null = null;

  // Pipelines
  private meanPartialsPipeline: GPUComputePipeline | null = null;
  private meanFinishPipeline: GPUComputePipeline | null = null;
  private preparePipeline: GPUComputePipeline | null = null;
  private magShiftPipeline: GPUComputePipeline | null = null;
  private minmaxPartialsPipeline: GPUComputePipeline | null = null;
  private minmaxFinishPipeline: GPUComputePipeline | null = null;
  private coarseHistPipeline: GPUComputePipeline | null = null;
  private coarseSelectPipeline: GPUComputePipeline | null = null;
  private refinedHistPipeline: GPUComputePipeline | null = null;
  private quantileFinishPipeline: GPUComputePipeline | null = null;
  private displayHistPipeline: GPUComputePipeline | null = null;
  private renderPipeline: GPURenderPipeline | null = null;

  // Persistent GPU buffers
  private prepParamsBuffer: GPUBuffer;
  private magParamsBuffer: GPUBuffer;
  private rangeParamsBuffer: GPUBuffer;
  private renderParamsBuffer: GPUBuffer;
  private meanPartialsBuffer: GPUBuffer;
  private meanOutBuffer: GPUBuffer;
  private partialsBuffer: GPUBuffer;
  private minmaxBuffer: GPUBuffer;
  private coarseOutBuffer: GPUBuffer;
  private coarseHistBuffer: GPUBuffer;
  private refinedHistBuffer: GPUBuffer;
  private displayHistBuffer: GPUBuffer;
  private rangeBuffer: GPUBuffer;

  private srcBuffer: GPUBuffer | null = null;
  private srcCapacityFloats = 0;
  private complexBuffer: GPUBuffer | null = null;
  private complexCapacityFloats = 0;
  private magBuffer: GPUBuffer | null = null;
  private magCapacityFloats = 0;

  // Staging readbacks
  private rangeHistReadBuffer: GPUBuffer;
  private rangeHistPromise: Promise<FftRangeHistResult | null> | null = null;
  private magReadBuffer: GPUBuffer | null = null;
  private magReadCapacityBytes = 0;
  private magReadPromise: Promise<{ data: Float32Array; width: number; height: number } | null> | null = null;

  // Cached bind groups
  private meanPartialsBindSrc: GPUBuffer | null = null;
  private meanPartialsBindGroup: GPUBindGroup | null = null;
  private meanFinishBindGroup: GPUBindGroup | null = null;
  private prepareBindSrc: GPUBuffer | null = null;
  private prepareBindComplex: GPUBuffer | null = null;
  private prepareBindGroup: GPUBindGroup | null = null;
  private magShiftBindComplex: GPUBuffer | null = null;
  private magShiftBindMag: GPUBuffer | null = null;
  private magShiftBindGroup: GPUBindGroup | null = null;
  private rangeBindMag: GPUBuffer | null = null;
  private minmaxPartialsBindGroup: GPUBindGroup | null = null;
  private minmaxFinishBindGroup: GPUBindGroup | null = null;
  private coarseHistBindGroup: GPUBindGroup | null = null;
  private coarseSelectBindGroup: GPUBindGroup | null = null;
  private refinedHistBindGroup: GPUBindGroup | null = null;
  private quantileFinishBindGroup: GPUBindGroup | null = null;
  private displayHistBindGroup: GPUBindGroup | null = null;
  private renderBindGroup: GPUBindGroup | null = null;
  private renderBindLut: GPUBuffer | null = null;
  private renderBindMag: GPUBuffer | null = null;

  // Scratch uniform CPU buffers
  private prepBuf = new ArrayBuffer(32);
  private prepU32 = new Uint32Array(this.prepBuf);
  private magBuf = new ArrayBuffer(16);
  private magU32 = new Uint32Array(this.magBuf);
  private rangeBuf = new ArrayBuffer(32);
  private rangeU32 = new Uint32Array(this.rangeBuf);
  private renderBuf = new ArrayBuffer(64);
  private renderU32 = new Uint32Array(this.renderBuf);
  private renderF32 = new Float32Array(this.renderBuf);

  private currentFftW = 0;
  private currentFftH = 0;
  private disposed = false;
  private unsubGpuLost: (() => void) | null = null;

  constructor(engine: GPUColormapEngine) {
    this.engine = engine;
    this.device = engine.getDevice();
    this.prepParamsBuffer = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.magParamsBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.rangeParamsBuffer = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.renderParamsBuffer = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.meanPartialsBuffer = this.device.createBuffer({ size: MAX_RANGE_GROUPS * 4, usage: GPUBufferUsage.STORAGE });
    this.meanOutBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this.partialsBuffer = this.device.createBuffer({ size: MAX_RANGE_GROUPS * 16, usage: GPUBufferUsage.STORAGE });
    this.minmaxBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this.coarseOutBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this.coarseHistBuffer = this.device.createBuffer({ size: HIST_BINS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.refinedHistBuffer = this.device.createBuffer({ size: HIST_BINS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.displayHistBuffer = this.device.createBuffer({ size: DISPLAY_HIST_BINS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.rangeBuffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.rangeHistReadBuffer = this.device.createBuffer({ size: 16 + DISPLAY_HIST_BINS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.unsubGpuLost = onGPULost(() => this.dispose());
    void this.device.lost.then(() => this.dispose(), () => this.dispose());
    void this.ensureReady();
  }

  ensureReady(): Promise<boolean> {
    if (this.disposed) return Promise.resolve(false);
    if (this.fft) return Promise.resolve(true);
    if (!this.fftPromise) {
      this.fftPromise = requireWebGPUFFT("FFT display")
        .then((fft) => {
          if (this.disposed || fft.getDevice() !== this.device) {
            this.fftPromise = null;
            return null;
          }
          this.fft = fft;
          return fft;
        })
        .catch(() => {
          this.fftPromise = null;
          return null;
        });
    }
    return this.fftPromise.then((fft) => Boolean(fft && !this.disposed));
  }

  isReady(): boolean {
    return this.fft !== null && !this.disposed;
  }

  getDims(): { fftW: number; fftH: number } {
    return { fftW: this.currentFftW, fftH: this.currentFftH };
  }

  private ensurePipelines(format: GPUTextureFormat): void {
    this.meanPartialsPipeline ??= computePipeline(this.device, FFT_MEAN_PARTIALS_WGSL);
    this.meanFinishPipeline ??= computePipeline(this.device, FFT_MEAN_FINISH_WGSL);
    this.preparePipeline ??= computePipeline(this.device, FFT_PREPARE_WGSL);
    this.magShiftPipeline ??= computePipeline(this.device, FFT_MAG_SHIFT_WGSL);
    this.minmaxPartialsPipeline ??= computePipeline(this.device, FFT_MINMAX_PARTIALS_WGSL);
    this.minmaxFinishPipeline ??= computePipeline(this.device, FFT_MINMAX_FINISH_WGSL);
    this.coarseHistPipeline ??= computePipeline(this.device, FFT_COARSE_HIST_WGSL);
    this.coarseSelectPipeline ??= computePipeline(this.device, FFT_COARSE_SELECT_WGSL);
    this.refinedHistPipeline ??= computePipeline(this.device, FFT_REFINED_HIST_WGSL);
    this.quantileFinishPipeline ??= computePipeline(this.device, FFT_QUANTILE_FINISH_WGSL);
    this.displayHistPipeline ??= computePipeline(this.device, FFT_DISPLAY_HIST_WGSL);
    this.renderPipeline ??= renderPipeline(this.device, FFT_RENDER_WGSL, format);
  }

  private ensureSourceBuffer(floatCount: number): GPUBuffer {
    if (this.srcBuffer && this.srcCapacityFloats >= floatCount) return this.srcBuffer;
    const grown = Math.max(floatCount, Math.ceil(this.srcCapacityFloats * 1.5), 4096);
    this.srcBuffer?.destroy();
    this.srcBuffer = guardGPUMemory(this.device, `FFT source ${grown} floats`, () =>
      this.device.createBuffer({ size: grown * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
    );
    this.srcCapacityFloats = grown;
    return this.srcBuffer;
  }

  private ensureFftBuffers(pw: number, ph: number): { complex: GPUBuffer; mag: GPUBuffer } {
    const complexFloats = pw * ph * 2;
    if (!this.complexBuffer || this.complexCapacityFloats < complexFloats) {
      const grown = Math.max(complexFloats, Math.ceil(this.complexCapacityFloats * 1.5), 8192);
      this.complexBuffer?.destroy();
      this.complexBuffer = guardGPUMemory(this.device, `FFT complex ${grown} floats`, () =>
        this.device.createBuffer({ size: grown * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
      );
      this.complexCapacityFloats = grown;
    }
    const magFloats = pw * ph;
    if (!this.magBuffer || this.magCapacityFloats < magFloats) {
      const grown = Math.max(magFloats, Math.ceil(this.magCapacityFloats * 1.5), 4096);
      this.magBuffer?.destroy();
      this.magBuffer = guardGPUMemory(this.device, `FFT mag ${grown} floats`, () =>
        this.device.createBuffer({ size: grown * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
      );
      this.magCapacityFloats = grown;
    }
    return { complex: this.complexBuffer, mag: this.magBuffer };
  }

  private encodeRangePasses(encoder: GPUCommandEncoder, opts: FftDisplayOptions): void {
    if (!this.magBuffer) return;
    const pw = opts.fftWidth;
    const ph = opts.fftHeight;
    const count = pw * ph;
    const groups = Math.max(1, Math.min(MAX_RANGE_GROUPS, Math.ceil(count / 256)));
    this.rangeU32[0] = pw;
    this.rangeU32[1] = ph;
    this.rangeU32[2] = count;
    this.rangeU32[3] = groups;
    this.rangeU32[4] = opts.autoContrast ? 1 : 0;
    this.rangeU32[5] = opts.logScale ? 1 : 0;
    const r = Math.max(0, Math.round(opts.dcMaskRadius));
    this.rangeU32[6] = r * r;
    this.rangeU32[7] = 0;
    this.device.queue.writeBuffer(this.rangeParamsBuffer, 0, this.rangeBuf);

    if (this.rangeBindMag !== this.magBuffer) {
      this.rangeBindMag = this.magBuffer;
      this.minmaxPartialsBindGroup = this.device.createBindGroup({
        layout: this.minmaxPartialsPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.magBuffer } },
          { binding: 2, resource: { buffer: this.partialsBuffer } },
        ],
      });
      this.minmaxFinishBindGroup = this.device.createBindGroup({
        layout: this.minmaxFinishPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.partialsBuffer } },
          { binding: 2, resource: { buffer: this.minmaxBuffer } },
          { binding: 3, resource: { buffer: this.rangeBuffer } },
        ],
      });
      this.coarseHistBindGroup = this.device.createBindGroup({
        layout: this.coarseHistPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.magBuffer } },
          { binding: 2, resource: { buffer: this.minmaxBuffer } },
          { binding: 3, resource: { buffer: this.coarseHistBuffer } },
        ],
      });
      this.coarseSelectBindGroup = this.device.createBindGroup({
        layout: this.coarseSelectPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.coarseHistBuffer } },
          { binding: 2, resource: { buffer: this.minmaxBuffer } },
          { binding: 3, resource: { buffer: this.coarseOutBuffer } },
        ],
      });
      this.refinedHistBindGroup = this.device.createBindGroup({
        layout: this.refinedHistPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.magBuffer } },
          { binding: 2, resource: { buffer: this.coarseOutBuffer } },
          { binding: 3, resource: { buffer: this.refinedHistBuffer } },
        ],
      });
      this.quantileFinishBindGroup = this.device.createBindGroup({
        layout: this.quantileFinishPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.refinedHistBuffer } },
          { binding: 2, resource: { buffer: this.minmaxBuffer } },
          { binding: 3, resource: { buffer: this.coarseOutBuffer } },
          { binding: 4, resource: { buffer: this.rangeBuffer } },
        ],
      });
      this.displayHistBindGroup = this.device.createBindGroup({
        layout: this.displayHistPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.rangeParamsBuffer } },
          { binding: 1, resource: { buffer: this.magBuffer } },
          { binding: 2, resource: { buffer: this.rangeBuffer } },
          { binding: 3, resource: { buffer: this.displayHistBuffer } },
        ],
      });
    }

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

    if (opts.autoContrast) {
      encoder.clearBuffer(this.coarseHistBuffer, 0, HIST_BINS * 4);
      const p3 = encoder.beginComputePass();
      p3.setPipeline(this.coarseHistPipeline!);
      p3.setBindGroup(0, this.coarseHistBindGroup!);
      p3.dispatchWorkgroups(groups);
      p3.end();

      const p4 = encoder.beginComputePass();
      p4.setPipeline(this.coarseSelectPipeline!);
      p4.setBindGroup(0, this.coarseSelectBindGroup!);
      p4.dispatchWorkgroups(1);
      p4.end();

      encoder.clearBuffer(this.refinedHistBuffer, 0, HIST_BINS * 4);
      const p5 = encoder.beginComputePass();
      p5.setPipeline(this.refinedHistPipeline!);
      p5.setBindGroup(0, this.refinedHistBindGroup!);
      p5.dispatchWorkgroups(groups);
      p5.end();

      const p6 = encoder.beginComputePass();
      p6.setPipeline(this.quantileFinishPipeline!);
      p6.setBindGroup(0, this.quantileFinishBindGroup!);
      p6.dispatchWorkgroups(1);
      p6.end();
    }

    encoder.clearBuffer(this.displayHistBuffer, 0, DISPLAY_HIST_BINS * 4);
    const p7 = encoder.beginComputePass();
    p7.setPipeline(this.displayHistPipeline!);
    p7.setBindGroup(0, this.displayHistBindGroup!);
    p7.dispatchWorkgroups(groups);
    p7.end();
  }

  private encodeRenderPass(encoder: GPUCommandEncoder, ctx: GPUCanvasContext, opts: FftDisplayOptions): boolean {
    if (!this.magBuffer) return false;
    const lutBuffer = this.engine.namedLutBuffer(opts.lutName, opts.lut);
    if (!this.renderBindGroup || this.renderBindLut !== lutBuffer || this.renderBindMag !== this.magBuffer) {
      this.renderBindLut = lutBuffer;
      this.renderBindMag = this.magBuffer;
      this.renderBindGroup = this.device.createBindGroup({
        layout: this.renderPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.renderParamsBuffer } },
          { binding: 1, resource: { buffer: this.magBuffer } },
          { binding: 2, resource: { buffer: this.rangeBuffer } },
          { binding: 3, resource: { buffer: lutBuffer } },
        ],
      });
    }

    const fftW = Math.max(1, Math.round(opts.fftWidth));
    const fftH = Math.max(1, Math.round(opts.fftHeight));
    const canvasW = Math.max(1, Math.round(opts.canvasW));
    const canvasH = Math.max(1, Math.round(opts.canvasH));
    const smoothSample = opts.smooth && (fftW < canvasW || fftH < canvasH) ? 1 : 0;

    this.renderU32[0] = fftW;
    this.renderU32[1] = fftH;
    this.renderU32[2] = canvasW;
    this.renderU32[3] = canvasH;
    this.renderU32[4] = opts.logScale ? 1 : 0;
    this.renderU32[5] = smoothSample;
    this.renderU32[6] = opts.bgRgb & 0xffffff;
    this.renderU32[7] = 0;
    this.renderF32[8] = Math.max(1e-6, opts.zoom);
    this.renderF32[9] = opts.panX;
    this.renderF32[10] = opts.panY;
    this.renderF32[11] = opts.vminPct;
    this.renderF32[12] = opts.vmaxPct;
    this.renderF32[13] = 0;
    this.renderF32[14] = 0;
    this.renderF32[15] = 0;
    this.device.queue.writeBuffer(this.renderParamsBuffer, 0, this.renderBuf);

    const texture = ctx.getCurrentTexture();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: texture.createView(),
        loadOp: "clear" as GPULoadOp,
        storeOp: "store" as GPUStoreOp,
        clearValue: {
          r: (opts.bgRgb & 0xff) / 255,
          g: ((opts.bgRgb >> 8) & 0xff) / 255,
          b: ((opts.bgRgb >> 16) & 0xff) / 255,
          a: 1,
        },
      }],
    });
    pass.setPipeline(this.renderPipeline!);
    pass.setBindGroup(0, this.renderBindGroup);
    pass.draw(3);
    pass.end();
    return true;
  }

  /**
   * Run Hann + zero-pad + shared-memory 2D FFT + shifted magnitude + 2-stage
   * DC-masked percentile range + fullscreen render pass from CPU `source` floats
   * in ONE queue submission. Returns null synchronously if WebGPUFFT is still initializing.
   */
  computeAndRender(
    ctx: GPUCanvasContext,
    source: Float32Array,
    srcWidth: number,
    srcHeight: number,
    opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight">,
  ): { fftW: number; fftH: number } | null {
    if (this.disposed || !this.fft || srcWidth < 2 || srcHeight < 2) return null;
    const count = srcWidth * srcHeight;
    if (source.length < count) return null;
    const srcBuf = this.ensureSourceBuffer(count);
    this.device.queue.writeBuffer(srcBuf, 0, source.buffer as ArrayBuffer, source.byteOffset, count * 4);
    return this.computeFromBufferAndRender(ctx, srcBuf, srcWidth, srcHeight, opts);
  }

  /** Same as `computeAndRender`, reading directly from a resident GPU float32 buffer. */
  computeFromBufferAndRender(
    ctx: GPUCanvasContext,
    srcBuf: GPUBuffer,
    srcWidth: number,
    srcHeight: number,
    opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight">,
  ): { fftW: number; fftH: number } | null {
    if (this.disposed || !this.fft || srcWidth < 2 || srcHeight < 2) return null;
    const pw = nextPow2(srcWidth);
    const ph = nextPow2(srcHeight);
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.ensurePipelines(format);
    const { complex, mag } = this.ensureFftBuffers(pw, ph);

    const count = srcWidth * srcHeight;
    const groups = Math.max(1, Math.min(MAX_RANGE_GROUPS, Math.ceil(count / 256)));
    this.prepU32[0] = srcWidth;
    this.prepU32[1] = srcHeight;
    this.prepU32[2] = pw;
    this.prepU32[3] = ph;
    this.prepU32[4] = count;
    this.prepU32[5] = groups;
    this.prepU32[6] = opts.hannWindow ? 1 : 0;
    this.prepU32[7] = 0;
    this.device.queue.writeBuffer(this.prepParamsBuffer, 0, this.prepBuf);

    this.magU32[0] = pw;
    this.magU32[1] = ph;
    this.magU32[2] = 0;
    this.magU32[3] = 0;
    this.device.queue.writeBuffer(this.magParamsBuffer, 0, this.magBuf);

    if (this.meanPartialsBindSrc !== srcBuf || !this.meanPartialsBindGroup) {
      this.meanPartialsBindSrc = srcBuf;
      this.meanPartialsBindGroup = this.device.createBindGroup({
        layout: this.meanPartialsPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.prepParamsBuffer } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: this.meanPartialsBuffer } },
        ],
      });
    }
    this.meanFinishBindGroup ??= this.device.createBindGroup({
      layout: this.meanFinishPipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.prepParamsBuffer } },
        { binding: 1, resource: { buffer: this.meanPartialsBuffer } },
        { binding: 2, resource: { buffer: this.meanOutBuffer } },
      ],
    });
    if (this.prepareBindSrc !== srcBuf || this.prepareBindComplex !== complex || !this.prepareBindGroup) {
      this.prepareBindSrc = srcBuf;
      this.prepareBindComplex = complex;
      this.prepareBindGroup = this.device.createBindGroup({
        layout: this.preparePipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.prepParamsBuffer } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: this.meanOutBuffer } },
          { binding: 3, resource: { buffer: complex } },
        ],
      });
    }
    if (this.magShiftBindComplex !== complex || this.magShiftBindMag !== mag || !this.magShiftBindGroup) {
      this.magShiftBindComplex = complex;
      this.magShiftBindMag = mag;
      this.magShiftBindGroup = this.device.createBindGroup({
        layout: this.magShiftPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.magParamsBuffer } },
          { binding: 1, resource: { buffer: complex } },
          { binding: 2, resource: { buffer: mag } },
        ],
      });
    }

    const encoder = this.device.createCommandEncoder();
    const mp1 = encoder.beginComputePass();
    mp1.setPipeline(this.meanPartialsPipeline!);
    mp1.setBindGroup(0, this.meanPartialsBindGroup);
    mp1.dispatchWorkgroups(groups);
    mp1.end();

    const mp2 = encoder.beginComputePass();
    mp2.setPipeline(this.meanFinishPipeline!);
    mp2.setBindGroup(0, this.meanFinishBindGroup);
    mp2.dispatchWorkgroups(1);
    mp2.end();

    const prepPass = encoder.beginComputePass();
    prepPass.setPipeline(this.preparePipeline!);
    prepPass.setBindGroup(0, this.prepareBindGroup);
    prepPass.dispatchWorkgroups(Math.ceil(pw / 16), Math.ceil(ph / 16));
    prepPass.end();

    this.fft.encodeFFT2D(encoder, complex, pw, ph, false);

    const magPass = encoder.beginComputePass();
    magPass.setPipeline(this.magShiftPipeline!);
    magPass.setBindGroup(0, this.magShiftBindGroup);
    magPass.dispatchWorkgroups(Math.ceil(pw / 16), Math.ceil(ph / 16));
    magPass.end();

    this.currentFftW = pw;
    this.currentFftH = ph;
    const fullOpts: FftDisplayOptions = { ...opts, srcWidth, srcHeight, fftWidth: pw, fftHeight: ph };
    this.encodeRangePasses(encoder, fullOpts);
    if (!this.encodeRenderPass(encoder, ctx, fullOpts)) return null;
    this.device.queue.submit([encoder.finish()]);
    return { fftW: pw, fftH: ph };
  }

  /** Instant (<1 ms) zoom, pan, colormap, vmin/vmax, smooth, Log, or Auto repaint. */
  renderOnly(
    ctx: GPUCanvasContext,
    opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight">,
    recomputeRange: boolean,
  ): boolean {
    if (this.disposed || !this.magBuffer || this.currentFftW < 2 || this.currentFftH < 2) return false;
    this.ensurePipelines(navigator.gpu.getPreferredCanvasFormat());
    const fullOpts: FftDisplayOptions = {
      ...opts,
      srcWidth: this.currentFftW,
      srcHeight: this.currentFftH,
      fftWidth: this.currentFftW,
      fftHeight: this.currentFftH,
    };
    const encoder = this.device.createCommandEncoder();
    if (recomputeRange) this.encodeRangePasses(encoder, fullOpts);
    if (!this.encodeRenderPass(encoder, ctx, fullOpts)) return false;
    this.device.queue.submit([encoder.finish()]);
    return true;
  }

  /** Non-blocking 1 KB readback for display-range histogram bins and range labels. */
  readRangeAndHistAsync(): Promise<FftRangeHistResult | null> {
    if (this.disposed || this.currentFftW < 2) return Promise.resolve(null);
    const prev = this.rangeHistPromise;
    const next = (prev ? prev.catch(() => null) : Promise.resolve(null)).then(async () => {
      if (this.disposed || this.currentFftW < 2) return null;
      let mapped = false;
      try {
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.rangeBuffer, 0, this.rangeHistReadBuffer, 0, 16);
        encoder.copyBufferToBuffer(this.displayHistBuffer, 0, this.rangeHistReadBuffer, 16, DISPLAY_HIST_BINS * 4);
        this.device.queue.submit([encoder.finish()]);
        await this.rangeHistReadBuffer.mapAsync(GPUMapMode.READ);
        mapped = true;
        if (this.disposed) return null;
        const mappedBuf = this.rangeHistReadBuffer.getMappedRange();
        const head = new Float32Array(mappedBuf.slice(0, 16));
        const bins = new Uint32Array(mappedBuf.slice(16, 16 + DISPLAY_HIST_BINS * 4));
        this.rangeHistReadBuffer.unmap();
        mapped = false;
        return {
          displayMin: head[0],
          displayMax: head[1],
          rawMin: head[2],
          rawMax: head[3],
          bins,
        };
      } catch {
        if (mapped) {
          try { this.rangeHistReadBuffer.unmap(); } catch { /* ignore */ }
        }
        return null;
      }
    });
    const tracked = next.finally(() => {
      if (this.rangeHistPromise === tracked) this.rangeHistPromise = null;
    });
    this.rangeHistPromise = tracked;
    return tracked;
  }

  /** Lazy readback of raw shifted linear magnitudes (for click peak snap / d-spacing). */
  readMagnitudeAsync(): Promise<{ data: Float32Array; width: number; height: number } | null> {
    if (this.disposed || !this.magBuffer || this.currentFftW < 2 || this.currentFftH < 2) return Promise.resolve(null);
    const prev = this.magReadPromise;
    const next = (prev ? prev.catch(() => null) : Promise.resolve(null)).then(async () => {
      if (this.disposed || !this.magBuffer || this.currentFftW < 2 || this.currentFftH < 2) return null;
      const width = this.currentFftW;
      const height = this.currentFftH;
      const byteLength = width * height * 4;
      if (!this.magReadBuffer || this.magReadCapacityBytes < byteLength) {
        this.magReadBuffer?.destroy();
        this.magReadBuffer = this.device.createBuffer({
          size: Math.max(byteLength, 256),
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        this.magReadCapacityBytes = Math.max(byteLength, 256);
      }
      let mapped = false;
      try {
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.magBuffer, 0, this.magReadBuffer, 0, byteLength);
        this.device.queue.submit([encoder.finish()]);
        await this.magReadBuffer.mapAsync(GPUMapMode.READ, 0, byteLength);
        mapped = true;
        if (this.disposed) return null;
        const data = new Float32Array(this.magReadBuffer.getMappedRange(0, byteLength).slice(0));
        this.magReadBuffer.unmap();
        mapped = false;
        return { data, width, height };
      } catch {
        if (mapped) {
          try { this.magReadBuffer?.unmap(); } catch { /* ignore */ }
        }
        return null;
      }
    });
    const tracked = next.finally(() => {
      if (this.magReadPromise === tracked) this.magReadPromise = null;
    });
    this.magReadPromise = tracked;
    return tracked;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unsubGpuLost?.();
    this.unsubGpuLost = null;
    this.fft = null;
    this.fftPromise = null;
    this.rangeHistPromise = null;
    this.magReadPromise = null;
    this.srcBuffer?.destroy();
    this.srcBuffer = null;
    this.complexBuffer?.destroy();
    this.complexBuffer = null;
    this.magBuffer?.destroy();
    this.magBuffer = null;
    this.prepParamsBuffer.destroy();
    this.magParamsBuffer.destroy();
    this.rangeParamsBuffer.destroy();
    this.renderParamsBuffer.destroy();
    this.meanPartialsBuffer.destroy();
    this.meanOutBuffer.destroy();
    this.partialsBuffer.destroy();
    this.minmaxBuffer.destroy();
    this.coarseOutBuffer.destroy();
    this.coarseHistBuffer.destroy();
    this.refinedHistBuffer.destroy();
    this.displayHistBuffer.destroy();
    this.rangeBuffer.destroy();
    this.rangeHistReadBuffer.destroy();
    this.magReadBuffer?.destroy();
    this.magReadBuffer = null;
    this.meanPartialsBindSrc = null;
    this.meanPartialsBindGroup = null;
    this.meanFinishBindGroup = null;
    this.prepareBindSrc = null;
    this.prepareBindComplex = null;
    this.prepareBindGroup = null;
    this.magShiftBindComplex = null;
    this.magShiftBindMag = null;
    this.magShiftBindGroup = null;
    this.rangeBindMag = null;
    this.minmaxPartialsBindGroup = null;
    this.minmaxFinishBindGroup = null;
    this.coarseHistBindGroup = null;
    this.coarseSelectBindGroup = null;
    this.refinedHistBindGroup = null;
    this.quantileFinishBindGroup = null;
    this.displayHistBindGroup = null;
    this.renderBindGroup = null;
    this.renderBindLut = null;
    this.renderBindMag = null;
  }
}
