/// <reference types="@webgpu/types" />
// 2D-FFT WGSL compute shader (bit-reverse + butterfly + normalize, row and col
// passes) used by the display FFT in fft.ts.
export const FFT_2D_SHADER = /* wgsl */`
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x); }
fn twiddle(k: u32, N: u32, inverse: f32) -> vec2<f32> { let angle = inverse * 2.0 * 3.14159265359 * f32(k) / f32(N); return vec2<f32>(cos(angle), sin(angle)); }
fn bitReverse(x: u32, log2N: u32) -> u32 { var result: u32 = 0u; var val = x; for (var i: u32 = 0u; i < log2N; i = i + 1u) { result = (result << 1u) | (val & 1u); val = val >> 1u; } return result; }
struct FFT2DParams { width: u32, height: u32, log2Size: u32, stage: u32, inverse: f32, isRowWise: u32, }
@group(0) @binding(0) var<uniform> params: FFT2DParams;
@group(0) @binding(1) var<storage, read_write> data: array<vec2<f32>>;
fn getIndex(row: u32, col: u32) -> u32 { return row * params.width + col; }
@compute @workgroup_size(16, 16) fn bitReverseRows(@builtin(global_invocation_id) gid: vec3<u32>) { let row = gid.y; let col = gid.x; if (row >= params.height || col >= params.width) { return; } let rev = bitReverse(col, params.log2Size); if (col < rev) { let idx1 = getIndex(row, col); let idx2 = getIndex(row, rev); let temp = data[idx1]; data[idx1] = data[idx2]; data[idx2] = temp; } }
@compute @workgroup_size(16, 16) fn bitReverseCols(@builtin(global_invocation_id) gid: vec3<u32>) { let row = gid.y; let col = gid.x; if (row >= params.height || col >= params.width) { return; } let rev = bitReverse(row, params.log2Size); if (row < rev) { let idx1 = getIndex(row, col); let idx2 = getIndex(rev, col); let temp = data[idx1]; data[idx1] = data[idx2]; data[idx2] = temp; } }
@compute @workgroup_size(16, 16) fn butterflyRows(@builtin(global_invocation_id) gid: vec3<u32>) { let row = gid.y; let idx = gid.x; if (row >= params.height || idx >= params.width / 2u) { return; } let stage = params.stage; let halfSize = 1u << stage; let fullSize = halfSize << 1u; let group = idx / halfSize; let pos = idx % halfSize; let col_i = group * fullSize + pos; let col_j = col_i + halfSize; if (col_j >= params.width) { return; } let w = twiddle(pos, fullSize, params.inverse); let i = getIndex(row, col_i); let j = getIndex(row, col_j); let u = data[i]; let t = cmul(w, data[j]); data[i] = u + t; data[j] = u - t; }
@compute @workgroup_size(16, 16) fn butterflyCols(@builtin(global_invocation_id) gid: vec3<u32>) { let col = gid.x; let idx = gid.y; if (col >= params.width || idx >= params.height / 2u) { return; } let stage = params.stage; let halfSize = 1u << stage; let fullSize = halfSize << 1u; let group = idx / halfSize; let pos = idx % halfSize; let row_i = group * fullSize + pos; let row_j = row_i + halfSize; if (row_j >= params.height) { return; } let w = twiddle(pos, fullSize, params.inverse); let i = getIndex(row_i, col); let j = getIndex(row_j, col); let u = data[i]; let t = cmul(w, data[j]); data[i] = u + t; data[j] = u - t; }
@compute @workgroup_size(16, 16) fn normalize2D(@builtin(global_invocation_id) gid: vec3<u32>) { let row = gid.y; let col = gid.x; if (row >= params.height || col >= params.width) { return; } let idx = getIndex(row, col); let scale = 1.0 / f32(params.width * params.height); data[idx] = data[idx] * scale; }`;

/**
 * Shared-memory 1D FFT across each row (width <= 2048; 16 KB workgroup storage).
 * Executes all log2(width) Cooley-Tukey stages inside workgroup SRAM with a
 * single global read + coalesced write per row.
 */
export const FFT_SHARED_ROW_SHADER = /* wgsl */ `
struct RowParams {
  width: u32,
  height: u32,
  log2_width: u32,
  inverse: f32,
};

@group(0) @binding(0) var<uniform> p: RowParams;
@group(0) @binding(1) var<storage, read_write> data: array<vec2<f32>>;

var<workgroup> smem: array<vec2<f32>, 2048>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn bit_reverse(x: u32, bits: u32) -> u32 {
  var result: u32 = 0u;
  var val = x;
  for (var i: u32 = 0u; i < bits; i = i + 1u) {
    result = (result << 1u) | (val & 1u);
    val = val >> 1u;
  }
  return result;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wid.x;
  if (row >= p.height) { return; }
  let base = row * p.width;
  for (var i = lid; i < p.width; i = i + 256u) {
    smem[bit_reverse(i, p.log2_width)] = data[base + i];
  }
  workgroupBarrier();

  let half_count = p.width >> 1u;
  for (var stage: u32 = 0u; stage < p.log2_width; stage = stage + 1u) {
    let half_size = 1u << stage;
    let mask = half_size - 1u;
    let angle_step = p.inverse * 6.283185307179586 / f32(half_size << 1u);
    for (var b = lid; b < half_count; b = b + 256u) {
      let group = b >> stage;
      let pos = b & mask;
      let idx_i = (group << (stage + 1u)) + pos;
      let idx_j = idx_i + half_size;
      let angle = angle_step * f32(pos);
      let w = vec2<f32>(cos(angle), sin(angle));
      let u = smem[idx_i];
      let t = cmul(w, smem[idx_j]);
      smem[idx_i] = u + t;
      smem[idx_j] = u - t;
    }
    workgroupBarrier();
  }

  for (var i = lid; i < p.width; i = i + 256u) {
    data[base + i] = smem[i];
  }
}
`;

/**
 * Coalesced 16x16 shared-memory complex transpose (padded to 17 columns to avoid
 * bank conflicts), optionally scaling outputs by 1 / (width * height) for inverse FFT.
 */
export const FFT_TRANSPOSE_SHADER = /* wgsl */ `
struct TransposeParams {
  width: u32,
  height: u32,
  scale: f32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> p: TransposeParams;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

var<workgroup> tile: array<array<vec2<f32>, 17>, 16>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let in_col = wid.x * 16u + lid.x;
  let in_row = wid.y * 16u + lid.y;
  if (in_col < p.width && in_row < p.height) {
    tile[lid.y][lid.x] = src[in_row * p.width + in_col];
  }
  workgroupBarrier();

  let out_col = wid.y * 16u + lid.x;
  let out_row = wid.x * 16u + lid.y;
  if (out_col < p.height && out_row < p.width) {
    dst[out_row * p.height + out_col] = tile[lid.x][lid.y] * p.scale;
  }
}
`;
