/// <reference types="@webgpu/types" />
/** WebGPU volume renderer: ray casting with slice-plane indicators. */

import type { VolumeArray } from "../format";
import { getGPUDevice, guardGPUMemory, webGPULostReason } from "../display/device";

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

/** Convert a finite float32 scalar to IEEE-754 float16 (clamped to finite fp16 range). */
export function float32ToFloat16(value: number): number {
  if (!Number.isFinite(value) || value === 0) return 0;
  _f32Scratch[0] = value;
  const x = _u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  const mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 1 : 0);
  const halfExp = exp - 127 + 15;
  if (halfExp >= 31) return sign | 0x7bff;
  if (halfExp <= 0) {
    if (halfExp < -10) return sign;
    const m = mant | 0x800000;
    return sign | (m >>> (14 - halfExp));
  }
  return sign | (halfExp << 10) | (mant >>> 13);
}

// ============================================================================
// Types
// ============================================================================

export type VolumeRenderMode = "alpha" | "mip" | "isosurface";

export interface VolumeRenderParams {
  colIndex: number;  // 0..numCols-1 (current slice positions for plane indicators)
  rowIndex: number;  // 0..numRows-1
  sliceIndex: number;  // 0..numSlices-1
  numCols: number;
  numRows: number;
  numSlices: number;
  opacity: number;       // global opacity multiplier 0..1
  brightness: number;    // brightness adjustment 0.1..3
  slicePlaneMask: number; // bit0=top, bit1=oblique vertical slice plane indicators
  slicePlaneOpacity: number; // slice plane alpha 0..1 (default 0.35)
  obliqueAngleDeg?: number; // angle about the slice axis in the row/col plane
  obliqueStartCol?: number; // oblique segment start, in pixel coordinates
  obliqueStartRow?: number;
  obliqueEndCol?: number;   // oblique segment end, in pixel coordinates
  obliqueEndRow?: number;
  rowShiftPxPerSlice?: number; // display-only alignment through the slices
  colShiftPxPerSlice?: number;
  logScale?: boolean;
  flip?: boolean;
  vmin: number;  // 0..1 normalized (maps to texture's [0,1] range)
  vmax: number;  // 0..1 normalized
  renderMode?: VolumeRenderMode;
  thresholdFloor?: number; // 0..1 normalized floor below which alpha is 0
  gamma?: number;          // > 0 transfer gamma (default 1.0)
  isoLevel?: number;       // 0..1 threshold for shaded isosurface mode
  clipMin?: [number, number, number]; // [slice, row, col] normalized 0..1
  clipMax?: [number, number, number]; // [slice, row, col] normalized 0..1
  signedDiff?: boolean;  // true when texture stores signed symmetric diff centered at 128/255
}

export interface VolumeUploadOptions {
  /** When provided (> 0), encode symmetrically over [-symmetricMaxAbs, +symmetricMaxAbs] with 0 at texel 128. */
  symmetricMaxAbs?: number;
}

export interface RenderOptions {
  sliceStretch: number;       // depth axis display stretch
  orthographic: boolean;
  aspectOverride?: [number, number, number];
  // While a slider drags: canvas pixels per CSS pixel and ray steps, traded for frame rate
  draft?: { dpr: number; numSteps: number };
}

export interface CameraState {
  yaw: number;       // radians, horizontal rotation
  pitch: number;     // radians, vertical rotation (clamped ±89°)
  roll?: number;     // radians, screen-plane rotation around the view direction
  distance: number;  // camera distance from volume center
  panX: number;      // horizontal pan
  panY: number;      // vertical pan
}

export const DEFAULT_CAMERA: CameraState = {
  yaw: Math.PI / 6,     // 30°
  pitch: Math.PI / 8,   // 22.5°
  roll: 0,
  distance: 1.8,
  panX: 0,
  panY: 0,
};

// ============================================================================
// Matrix math (column-major Float32Array[16])
// ============================================================================

function mat4Identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

function mat4Multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function mat4Inverse(m: Float32Array): Float32Array {
  const inv = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-10) return mat4Identity();
  det = 1.0 / det;

  inv[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  inv[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  inv[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  inv[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  inv[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  inv[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  inv[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  inv[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  inv[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  inv[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  inv[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  inv[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  inv[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  inv[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  inv[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  inv[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return inv;
}

function lookAt(
  eyeX: number, eyeY: number, eyeZ: number,
  centerX: number, centerY: number, centerZ: number,
  upX: number, upY: number, upZ: number,
): Float32Array {
  let fx = centerX - eyeX, fy = centerY - eyeY, fz = centerZ - eyeZ;
  const fLen = Math.sqrt(fx * fx + fy * fy + fz * fz);
  fx /= fLen; fy /= fLen; fz /= fLen;

  // side = forward × up
  let sx = fy * upZ - fz * upY, sy = fz * upX - fx * upZ, sz = fx * upY - fy * upX;
  const sLen = Math.sqrt(sx * sx + sy * sy + sz * sz);
  sx /= sLen; sy /= sLen; sz /= sLen;

  // recomputed up = side × forward
  const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;

  const m = new Float32Array(16);
  m[0] = sx;  m[1] = ux;  m[2] = -fx; m[3] = 0;
  m[4] = sy;  m[5] = uy;  m[6] = -fy; m[7] = 0;
  m[8] = sz;  m[9] = uz;  m[10] = -fz; m[11] = 0;
  m[12] = -(sx * eyeX + sy * eyeY + sz * eyeZ);
  m[13] = -(ux * eyeX + uy * eyeY + uz * eyeZ);
  m[14] = (fx * eyeX + fy * eyeY + fz * eyeZ);
  m[15] = 1;
  return m;
}

// OpenGL-style perspective (z maps to [-1, 1]). We use this unchanged from
// the WebGL version because the ray reconstruction in the fragment shader
// unprojections at z=-1 and z=1 regardless of WebGPU's [0,1] clip range.
// The fullscreen triangle sits at z=0 which is within WebGPU's [0,1] range,
// and no depth buffer is used, so there's no clipping issue.
function perspective(fov: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fov / 2);
  const rangeInv = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * rangeInv;
  m[11] = -1;
  m[14] = 2 * far * near * rangeInv;
  return m;
}

function orthographic(left: number, right: number, bottom: number, top: number, near: number, far: number): Float32Array {
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = 2 * nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}

/**
 * Physical 3D box aspect ratio (longest axis <= 1 along XY, Z scaled by sliceStretch).
 * `voxelSizeA` is `[sliceA, rowA, colA]`, where 0 denotes an uncalibrated axis.
 */
export function computePhysicalAspect(
  numCols: number,
  numRows: number,
  numSlices: number,
  voxelSizeA?: readonly [number, number, number] | readonly number[],
  sliceStretch: number = 1.0,
): [number, number, number] {
  const c = Math.max(1, numCols);
  const r = Math.max(1, numRows);
  const s = Math.max(1, numSlices);
  let dz = 1;
  let dr = 1;
  let dc = 1;
  if (voxelSizeA && voxelSizeA.length >= 3) {
    const raw = [Number(voxelSizeA[0]) || 0, Number(voxelSizeA[1]) || 0, Number(voxelSizeA[2]) || 0];
    const positive = raw.filter((v) => v > 0);
    if (positive.length > 0) {
      const fallback = Math.pow(positive.reduce((a, b) => a * b, 1), 1 / positive.length);
      dz = raw[0] > 0 ? raw[0] : fallback;
      dr = raw[1] > 0 ? raw[1] : fallback;
      dc = raw[2] > 0 ? raw[2] : fallback;
    }
  }
  const stretch = Number.isFinite(sliceStretch) ? Math.max(0.02, sliceStretch) : 1.0;
  const extentX = c * dc;
  const extentY = r * dr;
  const extentZ = s * dz * stretch;
  const maxDim = Math.max(extentX, extentY, extentZ, 1e-6);
  return [extentX / maxDim, extentY / maxDim, extentZ / maxDim];
}

function computeRolledCameraBasis(camera: CameraState): {
  eyeDir: [number, number, number];
  side: [number, number, number];
  up: [number, number, number];
  forward: [number, number, number];
} {
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const dirX = cp * sy;
  const dirY = sp;
  const dirZ = cp * cy;
  const fx = -dirX, fy = -dirY, fz = -dirZ;
  let sx = fy * 0 - fz * 1, sy0 = fz * 0 - fx * 0, sz = fx * 1 - fy * 0;
  const sLen = Math.sqrt(sx * sx + sy0 * sy0 + sz * sz) || 1;
  sx /= sLen; sy0 /= sLen; sz /= sLen;
  const ux = sy0 * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy0 * fx;
  const roll = camera.roll ?? 0;
  const cr = Math.cos(roll), sr = Math.sin(roll);
  // Rolled screen-space up & right around forward: s' = side*cr - u*sr, u' = u*cr + side*sr
  return {
    eyeDir: [dirX, dirY, dirZ],
    forward: [fx, fy, fz],
    side: [sx * cr - ux * sr, sy0 * cr - uy * sr, sz * cr - uz * sr],
    up: [ux * cr + sx * sr, uy * cr + sy0 * sr, uz * cr + sz * sr],
  };
}

/**
 * Compute camera distance so the physical 3D bounding box fills ~`fillFraction`
 * of the viewport in either orthographic or perspective projection.
 */
export function fitCameraDistance(
  aspectRatio: readonly [number, number, number],
  camera: Pick<CameraState, "yaw" | "pitch" | "roll">,
  viewportAspect = 1,
  orthographicView = true,
  fillFraction = 0.78,
): number {
  const safeAspect = Number.isFinite(viewportAspect) && viewportAspect > 0 ? viewportAspect : 1;
  const safeFill = Math.max(0.2, Math.min(0.95, fillFraction));
  const tanHalfFov = Math.tan(Math.PI / 8); // fov = 45°
  const hx = Math.max(1e-4, aspectRatio[0] * 0.5);
  const hy = Math.max(1e-4, aspectRatio[1] * 0.5);
  const hz = Math.max(1e-4, aspectRatio[2] * 0.5);
  const { side, up, eyeDir } = computeRolledCameraBasis({ ...DEFAULT_CAMERA, ...camera });

  if (orthographicView) {
    const maxX = hx * Math.abs(side[0]) + hy * Math.abs(side[1]) + hz * Math.abs(side[2]);
    const maxY = hx * Math.abs(up[0]) + hy * Math.abs(up[1]) + hz * Math.abs(up[2]);
    const halfSpan = Math.max(maxY, maxX / safeAspect);
    return Math.max(0.45, Math.min(5.0, halfSpan / (safeFill * tanHalfFov)));
  }

  let required = 0.45;
  for (const sx of [-hx, hx]) {
    for (const sy of [-hy, hy]) {
      for (const sz of [-hz, hz]) {
        const xCam = sx * side[0] + sy * side[1] + sz * side[2];
        const yCam = sx * up[0] + sy * up[1] + sz * up[2];
        const zTowardsCam = sx * eyeDir[0] + sy * eyeDir[1] + sz * eyeDir[2];
        const d = zTowardsCam + Math.max(Math.abs(xCam) / (safeAspect * tanHalfFov), Math.abs(yCam) / tanHalfFov) / safeFill;
        if (d > required) required = d;
      }
    }
  }
  return Math.max(0.45, Math.min(5.0, required));
}

/** Shared camera view-projection transform matching VolumeRenderer's WGSL camera exactly. */
export function computeVolumeViewProj(
  camera: CameraState,
  aspect: number,
  orthographicView: boolean,
): { viewMatrix: Float32Array; viewProj: Float32Array; invViewProj: Float32Array; eye: [number, number, number] } {
  const { eyeDir, side, up } = computeRolledCameraBasis(camera);
  const targetX = camera.panX * side[0] + camera.panY * up[0];
  const targetY = camera.panX * side[1] + camera.panY * up[1];
  const targetZ = camera.panX * side[2] + camera.panY * up[2];
  const eyeX = camera.distance * eyeDir[0] + targetX;
  const eyeY = camera.distance * eyeDir[1] + targetY;
  const eyeZ = camera.distance * eyeDir[2] + targetZ;
  const viewMatrix = lookAt(eyeX, eyeY, eyeZ, targetX, targetY, targetZ, up[0], up[1], up[2]);
  const fov = Math.PI / 4;
  const safeAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
  const projMatrix = orthographicView
    ? (() => {
        const viewH = 2 * camera.distance * Math.tan(fov / 2);
        const viewW = viewH * safeAspect;
        return orthographic(-viewW / 2, viewW / 2, -viewH / 2, viewH / 2, 0.01, 100.0);
      })()
    : perspective(fov, safeAspect, 0.01, 100.0);
  const viewProj = mat4Multiply(projMatrix, viewMatrix);
  const invViewProj = mat4Inverse(viewProj);
  return { viewMatrix, viewProj, invViewProj, eye: [eyeX, eyeY, eyeZ] };
}

/** Project a world-space point through a precomputed viewProj matrix to 2D CSS pixels. */
export function projectWorldWithMatrix(
  viewProj: Float32Array,
  wx: number,
  wy: number,
  wz: number,
  widthCss: number,
  heightCss: number,
): { x: number; y: number; depth: number; visible: boolean } {
  const cx = viewProj[0] * wx + viewProj[4] * wy + viewProj[8] * wz + viewProj[12];
  const cy = viewProj[1] * wx + viewProj[5] * wy + viewProj[9] * wz + viewProj[13];
  const cz = viewProj[2] * wx + viewProj[6] * wy + viewProj[10] * wz + viewProj[14];
  const cw = viewProj[3] * wx + viewProj[7] * wy + viewProj[11] * wz + viewProj[15];
  if (cw <= 1e-5) {
    return { x: 0, y: 0, depth: 1, visible: false };
  }
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  const x = (ndcX * 0.5 + 0.5) * widthCss;
  const y = (0.5 - ndcY * 0.5) * heightCss;
  const visible = ndcZ >= -1.2 && ndcZ <= 1.2 && x >= -64 && x <= widthCss + 64 && y >= -64 && y <= heightCss + 64;
  return { x, y, depth: ndcZ, visible };
}

/**
 * Project a 3D volume coordinate `(slice, row, col)` to 2D CSS canvas pixels
 * using the exact camera view-projection matrix of VolumeRenderer.
 */
export function projectVolumePoint(
  slice: number,
  row: number,
  col: number,
  volumeShape: readonly [number, number, number],
  aspectRatio: readonly [number, number, number],
  camera: CameraState,
  widthCss: number,
  heightCss: number,
  orthographicView: boolean,
): { x: number; y: number; depth: number; visible: boolean } {
  const [numSlices, numRows, numCols] = volumeShape;
  if (widthCss <= 0 || heightCss <= 0 || numSlices <= 0 || numRows <= 0 || numCols <= 0) {
    return { x: 0, y: 0, depth: 0, visible: false };
  }
  const texX = (col + 0.5) / numCols;
  const texY = (row + 0.5) / numRows;
  const texZ = (slice + 0.5) / numSlices;
  const wx = (texX - 0.5) * aspectRatio[0];
  const wy = (texY - 0.5) * aspectRatio[1];
  const wz = (texZ - 0.5) * aspectRatio[2];

  const { viewProj } = computeVolumeViewProj(camera, widthCss / heightCss, orthographicView);
  return projectWorldWithMatrix(viewProj, wx, wy, wz, widthCss, heightCss);
}

// ============================================================================
// WGSL Ray-Casting Shader
// ============================================================================

export const VOLUME_SHADER = /* wgsl */`
struct Uniforms {
  invViewProj: mat4x4<f32>,
  cameraPos: vec3<f32>,
  _pad0: f32,
  aspectRatio: vec3<f32>,
  _pad1: f32,
  bgColor: vec4<f32>,
  sliceX: f32,
  sliceY: f32,
  sliceZ: f32,
  opacity: f32,
  brightness: f32,
  numSteps: u32,
  slicePlaneMask: u32,
  vmin: f32,
  vmax: f32,
  slicePlaneOpacity: f32,
  obliqueStartX: f32,
  obliqueStartY: f32,
  obliqueEndX: f32,
  obliqueEndY: f32,
  obliqueDirX: f32,
  obliqueDirY: f32,
  rowShift: f32,
  colShift: f32,
  logScale: u32,
  dataMin: f32,
  dataMax: f32,
  flip: u32,
  renderMode: u32,
  thresholdFloor: f32,
  gamma: f32,
  isoLevel: f32,
  clipMinX: f32,
  clipMinY: f32,
  clipMinZ: f32,
  clipMaxX: f32,
  clipMaxY: f32,
  clipMaxZ: f32,
  signedDiff: u32,
  _pad5: u32,
  _pad6: u32,
  _pad7: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var volumeSampler: sampler;
@group(0) @binding(3) var colormap: texture_2d<f32>;
@group(0) @binding(4) var colormapSampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let x = f32((vertexIndex & 1u) << 2u) - 1.0;
  let y = f32((vertexIndex & 2u) << 1u) - 1.0;
  var out: VertexOutput;
  out.uv = vec2<f32>(x, y) * 0.5 + 0.5;
  out.position = vec4<f32>(x, y, 0.5, 1.0);
  return out;
}

fn intersectBox(origin: vec3<f32>, dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let safeDir = select(
    dir,
    select(vec3<f32>(-1e-8), vec3<f32>(1e-8), dir >= vec3<f32>(0.0)),
    abs(dir) < vec3<f32>(1e-8),
  );
  let invDir = 1.0 / safeDir;
  let t1 = (bmin - origin) * invDir;
  let t2 = (bmax - origin) * invDir;
  let tmin = min(t1, t2);
  let tmax = max(t1, t2);
  let tNear = max(max(tmin.x, tmin.y), tmin.z);
  let tFar = min(min(tmax.x, tmax.y), tmax.z);
  return vec2<f32>(tNear, tFar);
}

fn worldToTex(p: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
  return (p - bmin) / (bmax - bmin);
}

// Ray distance to the Top (XY) slice plane at normalized depth pos, or -1 when it is behind the ray or outside the box.
fn intersectTopPlane(origin: vec3<f32>, dir: vec3<f32>, pos: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  if (abs(dir.z) < 1e-8) { return -1.0; }
  let t = (bmin.z + pos * (bmax.z - bmin.z) - origin.z) / dir.z;
  if (t < 0.0) { return -1.0; }
  let p = origin + t * dir;
  if (p.x < bmin.x || p.x > bmax.x || p.y < bmin.y || p.y > bmax.y) { return -1.0; }
  return t;
}

fn intersectObliquePlane(origin: vec3<f32>, dir: vec3<f32>,
                         bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  let texOrigin = worldToTex(origin, bmin, bmax);
  let texDir = dir / (bmax - bmin);
  let start = vec2<f32>(u.obliqueStartX, u.obliqueStartY);
  let end = vec2<f32>(u.obliqueEndX, u.obliqueEndY);
  let segmentLength = distance(start, end);
  if (segmentLength < 1e-6) { return -1.0; }
  let lineDir = vec2<f32>(u.obliqueDirX, u.obliqueDirY);
  let center = (start + end) * 0.5;
  let normal = vec2<f32>(-u.obliqueDirY, u.obliqueDirX);
  let denom = dot(normal, texDir.xy);
  if (abs(denom) < 1e-8) { return -1.0; }
  let t = dot(normal, center - texOrigin.xy) / denom;
  if (t < 0.0) { return -1.0; }
  let p = origin + t * dir;
  if (p.x < bmin.x || p.x > bmax.x) { return -1.0; }
  if (p.y < bmin.y || p.y > bmax.y) { return -1.0; }
  if (p.z < bmin.z || p.z > bmax.z) { return -1.0; }
  let texP = worldToTex(p, bmin, bmax).xy;
  let along = dot(texP - start, lineDir);
  if (along < 0.0 || along > segmentLength) { return -1.0; }
  return t;
}

fn log1p_pos(x: f32) -> f32 {
  let u_val = 1.0 + x;
  if (u_val == 1.0) { return x; }
  return log(u_val) * (x / (u_val - 1.0));
}

fn signedLog1p(v: f32) -> f32 {
  if (v >= 0.0) { return log1p_pos(v); }
  return -log1p_pos(-v);
}

fn applyWindow(texVal: f32) -> f32 {
  var value = texVal;
  if (u.logScale == 1u) {
    if (u.dataMax <= u.dataMin) {
      value = 0.5;
    } else {
      let raw = u.dataMin + texVal * (u.dataMax - u.dataMin);
      let logVal = signedLog1p(raw);
      let logMin = signedLog1p(u.dataMin);
      let logMax = signedLog1p(u.dataMax);
      let logSpan = logMax - logMin;
      if (logSpan <= 0.0) {
        value = 0.5;
      } else {
        value = clamp((logVal - logMin) / logSpan, 0.0, 1.0);
      }
    }
  }
  if (u.vmax <= u.vmin) {
    return 0.5;
  }
  var intensity = clamp((value - u.vmin) / (u.vmax - u.vmin), 0.0, 1.0);
  if (u.flip == 1u) {
    intensity = 1.0 - intensity;
  }
  return intensity;
}

fn alignedTexCoord(texCoord: vec3<f32>) -> vec3<f32> {
  let dims = textureDimensions(volume);
  let nz = max(1u, dims.z);
  let ny = max(1u, dims.y);
  let nx = max(1u, dims.x);
  let zIndex = texCoord.z * f32(nz) - 0.5;
  let center = (f32(nz) - 1.0) * 0.5;
  let dz = zIndex - center;
  let x = clamp(texCoord.x - dz * u.colShift / f32(nx), 0.0, 1.0);
  let y = clamp(texCoord.y - dz * u.rowShift / f32(ny), 0.0, 1.0);
  return vec3<f32>(x, y, texCoord.z);
}

fn sampleVolume(texCoord: vec3<f32>) -> f32 {
  return textureSampleLevel(volume, volumeSampler, alignedTexCoord(texCoord), 0.0).r;
}

fn evalIntensity(texCoord: vec3<f32>) -> f32 {
  return clamp(applyWindow(sampleVolume(texCoord)) * u.brightness, 0.0, 1.0);
}

fn evalSignedDiff(texCoord: vec3<f32>) -> f32 {
  var s = clamp(sampleVolume(texCoord), -1.0, 1.0);
  if (u.logScale == 1u) {
    let k = 16.0;
    s = clamp(signedLog1p(s * k) / log(1.0 + k), -1.0, 1.0);
  }
  if (u.flip == 1u) {
    s = -s;
  }
  return clamp(s * u.brightness, -1.0, 1.0);
}

fn evalIsoScalar(texCoord: vec3<f32>) -> f32 {
  if (u.signedDiff == 1u) {
    return abs(evalSignedDiff(texCoord));
  }
  return evalIntensity(texCoord);
}

fn transferOpacity(rawIntensity: f32) -> f32 {
  if (rawIntensity <= u.thresholdFloor) {
    return 0.0;
  }
  let span = max(1e-5, 1.0 - u.thresholdFloor);
  let normalized = clamp((rawIntensity - u.thresholdFloor) / span, 0.0, 1.0);
  if (abs(u.gamma - 1.0) < 1e-4) {
    return normalized;
  }
  return pow(normalized, max(0.05, u.gamma));
}

fn clipFaceNormal(pos: vec3<f32>, clipBmin: vec3<f32>, clipBmax: vec3<f32>) -> vec3<f32> {
  let dMin = abs(pos - clipBmin);
  let dMax = abs(clipBmax - pos);
  var bestD = dMin.x;
  var n = vec3<f32>(-1.0, 0.0, 0.0);
  if (dMax.x < bestD) { bestD = dMax.x; n = vec3<f32>(1.0, 0.0, 0.0); }
  if (dMin.y < bestD) { bestD = dMin.y; n = vec3<f32>(0.0, -1.0, 0.0); }
  if (dMax.y < bestD) { bestD = dMax.y; n = vec3<f32>(0.0, 1.0, 0.0); }
  if (dMin.z < bestD) { bestD = dMin.z; n = vec3<f32>(0.0, 0.0, -1.0); }
  if (dMax.z < bestD) { n = vec3<f32>(0.0, 0.0, 1.0); }
  return n;
}

@fragment
fn fs_main(@builtin(position) fragPos: vec4<f32>, @location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  // Reconstruct ray from clip space: OpenGL convention z in [-1, 1]
  let ndc = uv * 2.0 - 1.0;
  var worldNear = u.invViewProj * vec4<f32>(ndc, -1.0, 1.0);
  var worldFar = u.invViewProj * vec4<f32>(ndc, 1.0, 1.0);
  worldNear = worldNear / worldNear.w;
  worldFar = worldFar / worldFar.w;

  let rayOrigin = worldNear.xyz;
  let rayDir = normalize(worldFar.xyz - worldNear.xyz);

  let halfExt = u.aspectRatio * 0.5;
  let bmin = -halfExt;
  let bmax = halfExt;

  let cmin = clamp(vec3<f32>(u.clipMinX, u.clipMinY, u.clipMinZ), vec3<f32>(0.0), vec3<f32>(1.0));
  let cmax = clamp(vec3<f32>(u.clipMaxX, u.clipMaxY, u.clipMaxZ), cmin, vec3<f32>(1.0));
  let clipSpan = cmax - cmin;
  if (clipSpan.x <= 1e-5 || clipSpan.y <= 1e-5 || clipSpan.z <= 1e-5) {
    return u.bgColor;
  }
  let clipBmin = mix(bmin, bmax, cmin);
  let clipBmax = mix(bmin, bmax, cmax);

  let tHit = intersectBox(rayOrigin, rayDir, clipBmin, clipBmax);
  let tNear = tHit.x;
  let tFar = tHit.y;
  if (tNear > tFar || tFar < 0.0) {
    return u.bgColor;
  }

  let tStart = max(tNear, 0.0);
  let stepSize = (tFar - tStart) / f32(max(1u, u.numSteps));
  // Interleaved gradient noise dithers ray entry to suppress wood-grain slicing bands
  let jitter = fract(52.9829189 * fract(dot(fragPos.xy, vec2<f32>(0.06711056, 0.00583715))));
  let halfDiag = max(1e-4, 0.5 * length(u.aspectRatio));

  // Mode 1: Depth-Attenuated Maximum Intensity Projection (DMIP)
  if (u.renderMode == 1u) {
    if (u.signedDiff == 1u) {
      var bestSigned: f32 = 0.0;
      var bestMag: f32 = 0.0;
      var bestT: f32 = tStart;
      for (var i: u32 = 0u; i < 512u; i = i + 1u) {
        if (i >= u.numSteps) { break; }
        let t = tStart + (f32(i) + jitter) * stepSize;
        let pos = rayOrigin + t * rayDir;
        let texCoord = worldToTex(pos, bmin, bmax);
        let s = evalSignedDiff(texCoord);
        let m = abs(s);
        if (m > bestMag) {
          bestMag = m;
          bestSigned = s;
          bestT = t;
        }
      }
      let mipAlpha = clamp(transferOpacity(bestMag) * min(1.0, u.opacity * 1.6), 0.0, 1.0);
      if (mipAlpha <= 1e-4) {
        return u.bgColor;
      }
      let lutPos = clamp(bestSigned * 0.5 + 0.5, 0.0, 1.0);
      var mipColor = textureSampleLevel(colormap, colormapSampler, vec2<f32>(lutPos, 0.5), 0.0).rgb;
      let hitPos = rayOrigin + bestT * rayDir;
      let depthT = clamp((dot(hitPos, rayDir) + halfDiag) / (2.0 * halfDiag), 0.0, 1.0);
      mipColor = mix(mipColor, u.bgColor.rgb, depthT * 0.24);
      return vec4<f32>(mix(u.bgColor.rgb, mipColor, mipAlpha), 1.0);
    }
    var maxI: f32 = 0.0;
    var bestT: f32 = tStart;
    for (var i: u32 = 0u; i < 512u; i = i + 1u) {
      if (i >= u.numSteps) { break; }
      let t = tStart + (f32(i) + jitter) * stepSize;
      let pos = rayOrigin + t * rayDir;
      let texCoord = worldToTex(pos, bmin, bmax);
      let val = evalIntensity(texCoord);
      if (val > maxI) {
        maxI = val;
        bestT = t;
      }
    }
    let mipAlpha = clamp(transferOpacity(maxI) * min(1.0, u.opacity * 1.6), 0.0, 1.0);
    if (mipAlpha <= 1e-4) {
      return u.bgColor;
    }
    var mipColor = textureSampleLevel(colormap, colormapSampler, vec2<f32>(maxI, 0.5), 0.0).rgb;
    let hitPos = rayOrigin + bestT * rayDir;
    let depthT = clamp((dot(hitPos, rayDir) + halfDiag) / (2.0 * halfDiag), 0.0, 1.0);
    mipColor = mix(mipColor, u.bgColor.rgb, depthT * 0.24);
    return vec4<f32>(mix(u.bgColor.rgb, mipColor, mipAlpha), 1.0);
  }

  // Mode 2: Studio-lit Isosurface + Crisp 2D Cutaway Caps + World-Space Hemisphere AO
  if (u.renderMode == 2u) {
    let isoThresh = u.isoLevel;
    var hitT: f32 = -1.0;
    var hitBoundary = false;
    var hitClipCut = false;
    var hitVal: f32 = 0.0;

    // Exact entry evaluation so clip cuts sit flush at tStart (zero half-step offset or false hits)
    let entryPos = rayOrigin + tStart * rayDir;
    let entryTex = worldToTex(entryPos, bmin, bmax);
    let entryVal = evalIsoScalar(entryTex);
    let cutEps = 1.5e-3;
    let isClipCut =
      (cmin.x > 1e-3 && abs(entryTex.x - cmin.x) < cutEps) ||
      (cmax.x < 0.999 && abs(entryTex.x - cmax.x) < cutEps) ||
      (cmin.y > 1e-3 && abs(entryTex.y - cmin.y) < cutEps) ||
      (cmax.y < 0.999 && abs(entryTex.y - cmax.y) < cutEps) ||
      (cmin.z > 1e-3 && abs(entryTex.z - cmin.z) < cutEps) ||
      (cmax.z < 0.999 && abs(entryTex.z - cmax.z) < cutEps);

    if (entryVal >= isoThresh || (isClipCut && entryVal >= u.thresholdFloor && u.thresholdFloor > 0.01)) {
      hitT = tStart;
      hitVal = entryVal;
      hitBoundary = true;
      hitClipCut = isClipCut;
    } else {
      var tPrev = tStart;
      for (var i: u32 = 0u; i < 512u; i = i + 1u) {
        if (i >= u.numSteps) { break; }
        let t = tStart + (f32(i) + jitter) * stepSize;
        if (t <= tStart) { continue; }
        let pos = rayOrigin + t * rayDir;
        let texCoord = worldToTex(pos, bmin, bmax);
        let val = evalIsoScalar(texCoord);
        if (val >= isoThresh) {
          var lo = tPrev;
          var hi = t;
          for (var b: u32 = 0u; b < 5u; b = b + 1u) {
            let mid = 0.5 * (lo + hi);
            let mPos = rayOrigin + mid * rayDir;
            let mTex = worldToTex(mPos, bmin, bmax);
            if (evalIsoScalar(mTex) >= isoThresh) {
              hi = mid;
            } else {
              lo = mid;
            }
          }
          hitT = 0.5 * (lo + hi);
          let fPos = rayOrigin + hitT * rayDir;
          hitVal = evalIsoScalar(worldToTex(fPos, bmin, bmax));
          break;
        }
        tPrev = t;
      }
    }

    if (hitT < 0.0) {
      return u.bgColor;
    }
    let hitPos = rayOrigin + hitT * rayDir;
    let hitTex = worldToTex(hitPos, bmin, bmax);
    let viewDir = -rayDir;

    if (hitBoundary) {
      var capColPos = hitVal;
      if (u.signedDiff == 1u) {
        capColPos = clamp(evalSignedDiff(hitTex) * 0.5 + 0.5, 0.0, 1.0);
      }
      let baseSrgb = textureSampleLevel(colormap, colormapSampler, vec2<f32>(capColPos, 0.5), 0.0).rgb;
      let faceN = clipFaceNormal(entryPos, clipBmin, clipBmax);
      let diffuse = 0.80 + 0.20 * max(dot(faceN, viewDir), 0.0);
      var capColor = clamp(baseSrgb * diffuse, vec3<f32>(0.0), vec3<f32>(1.0));
      if (hitClipCut && abs(hitVal - isoThresh) < 0.035) {
        // Crisp contour ring where the 2D cut plane slices through the 3D iso-shell
        capColor = mix(capColor, vec3<f32>(0.85, 0.96, 1.0), 0.35);
      }
      let isoAlpha = clamp(u.opacity * 1.3, 0.0, 1.0);
      return vec4<f32>(mix(u.bgColor.rgb, capColor, isoAlpha), 1.0);
    }

    let dims = vec3<f32>(textureDimensions(volume));
    let texStep = 1.0 / max(dims, vec3<f32>(2.0));
    let aspectSafe = max(u.aspectRatio, vec3<f32>(1e-4));
    let gradStep = texStep * 0.85;
    let invTwoH = 1.0 / (2.0 * gradStep * aspectSafe);

    var grad: vec3<f32>;
    if (u.signedDiff == 1u) {
      // Differentiate smooth signed field * sign(center) so adjacent +/- lobes have zero cusp artifacts
      let sCenter = select(-1.0, 1.0, evalSignedDiff(hitTex) >= 0.0);
      let gx = (evalSignedDiff(clamp(hitTex + vec3<f32>(gradStep.x, 0.0, 0.0), cmin, cmax))
              - evalSignedDiff(clamp(hitTex - vec3<f32>(gradStep.x, 0.0, 0.0), cmin, cmax))) * invTwoH.x * sCenter;
      let gy = (evalSignedDiff(clamp(hitTex + vec3<f32>(0.0, gradStep.y, 0.0), cmin, cmax))
              - evalSignedDiff(clamp(hitTex - vec3<f32>(0.0, gradStep.y, 0.0), cmin, cmax))) * invTwoH.y * sCenter;
      let gz = (evalSignedDiff(clamp(hitTex + vec3<f32>(0.0, 0.0, gradStep.z), cmin, cmax))
              - evalSignedDiff(clamp(hitTex - vec3<f32>(0.0, 0.0, gradStep.z), cmin, cmax))) * invTwoH.z * sCenter;
      grad = vec3<f32>(gx, gy, gz);
    } else {
      let gx = (evalIntensity(clamp(hitTex + vec3<f32>(gradStep.x, 0.0, 0.0), cmin, cmax))
              - evalIntensity(clamp(hitTex - vec3<f32>(gradStep.x, 0.0, 0.0), cmin, cmax))) * invTwoH.x;
      let gy = (evalIntensity(clamp(hitTex + vec3<f32>(0.0, gradStep.y, 0.0), cmin, cmax))
              - evalIntensity(clamp(hitTex - vec3<f32>(0.0, gradStep.y, 0.0), cmin, cmax))) * invTwoH.y;
      let gz = (evalIntensity(clamp(hitTex + vec3<f32>(0.0, 0.0, gradStep.z), cmin, cmax))
              - evalIntensity(clamp(hitTex - vec3<f32>(0.0, 0.0, gradStep.z), cmin, cmax))) * invTwoH.z;
      grad = vec3<f32>(gx, gy, gz);
    }

    var normal: vec3<f32>;
    let gLen = length(grad);
    if (gLen > 1e-6) {
      normal = -grad / gLen;
    } else {
      normal = viewDir;
    }
    if (dot(normal, viewDir) < 0.0) {
      normal = -normal;
    }

    // World-space isotropic step for both subsurface core color and 5-tap hemisphere AO
    let voxelWorld = aspectSafe / max(dims, vec3<f32>(2.0));
    let isoStepW = max(min(voxelWorld.x, min(voxelWorld.y, voxelWorld.z)), 1e-4);
    let coreTexOffset = (normal * (isoStepW * 2.0)) / aspectSafe;
    let innerTex = clamp(hitTex - coreTexOffset, cmin, cmax);

    var hitColorPos: f32;
    if (u.signedDiff == 1u) {
      let sHit = evalSignedDiff(hitTex);
      let sInner = evalSignedDiff(innerTex);
      let takeInner = abs(sInner) > abs(sHit) && (sInner * sHit >= 0.0);
      let sColor = select(sHit, sInner, takeInner);
      hitColorPos = clamp(sColor * 0.5 + 0.5, 0.0, 1.0);
    } else {
      let coreVal = max(hitVal, evalIntensity(innerTex));
      hitColorPos = clamp(mix(hitVal, coreVal, 0.72), 0.0, 1.0);
    }
    let baseSrgb = textureSampleLevel(colormap, colormapSampler, vec2<f32>(hitColorPos, 0.5), 0.0).rgb;
    let baseLinear = pow(max(baseSrgb, vec3<f32>(0.0)), vec3<f32>(2.2));

    // 5-tap world-space hemisphere AO (captures pore cavities without wall self-occlusion)
    let upRef = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.9);
    let tan1 = normalize(cross(normal, upRef));
    let tan2 = cross(normal, tan1);
    let aoDirs = array<vec3<f32>, 5>(
      normal,
      normalize(normal * 0.72 + tan1 * 0.69),
      normalize(normal * 0.72 - tan1 * 0.69),
      normalize(normal * 0.72 + tan2 * 0.69),
      normalize(normal * 0.72 - tan2 * 0.69),
    );
    let aoDists = array<f32, 5>(isoStepW * 2.2, isoStepW * 3.0, isoStepW * 3.0, isoStepW * 5.2, isoStepW * 5.2);
    let aoWeights = array<f32, 5>(0.34, 0.19, 0.19, 0.14, 0.14);
    let aoThresh = isoThresh * 0.65;
    let aoSpan = max(0.15, 1.0 - aoThresh);
    var occ: f32 = 0.0;
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
      let tapTex = hitTex + (aoDirs[k] * aoDists[k]) / aspectSafe;
      if (all(tapTex >= cmin) && all(tapTex <= cmax)) {
        let sTap = evalIsoScalar(tapTex);
        occ = occ + clamp((sTap - aoThresh) / aoSpan, 0.0, 1.0) * aoWeights[k];
      }
    }
    let ao = clamp(1.0 - occ * 0.72, 0.28, 1.0);

    // Camera-anchored 3-point linear-light studio shading with soft highlight shoulder
    let camRefUp = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(viewDir.y) > 0.98);
    let camRight = normalize(cross(viewDir, camRefUp));
    let camUp = cross(camRight, viewDir);
    let keyDir = normalize(viewDir * 0.68 + camRight * 0.48 + camUp * 0.55);
    let fillDir = normalize(viewDir * 0.35 - camRight * 0.72 - camUp * 0.35);
    let diffKey = max(dot(normal, keyDir), 0.0);
    let diffFill = max(dot(normal, fillDir), 0.0);
    let halfVec = normalize(keyDir + viewDir);
    let spec = pow(max(dot(normal, halfVec), 0.0), 42.0);
    let rim = pow(1.0 - max(dot(normal, viewDir), 0.0), 3.0);

    let linKey = vec3<f32>(1.04, 1.0, 0.96);
    let linFill = vec3<f32>(0.78, 0.88, 1.06);
    var litLinear = baseLinear * (0.20 * ao + 0.82 * diffKey * ao * linKey + 0.24 * diffFill * ao * linFill)
      + vec3<f32>(0.24 * spec * ao) * linKey
      + mix(baseLinear, vec3<f32>(0.9), 0.45) * (0.22 * rim * ao);
    // Soft highlight shoulder prevents bright colormap cores from washing out to white
    litLinear = litLinear / (litLinear + vec3<f32>(0.28)) * 1.28;
    let litSrgb = pow(clamp(litLinear, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));

    let depthT = clamp((dot(hitPos, rayDir) + halfDiag) / (2.0 * halfDiag), 0.0, 1.0);
    let depthTint = u.bgColor.rgb * vec3<f32>(0.85, 0.95, 1.15);
    let shaded = mix(litSrgb, depthTint, depthT * 0.18);
    let isoAlpha = clamp(u.opacity * 1.3, 0.0, 1.0);
    return vec4<f32>(mix(u.bgColor.rgb, shaded, isoAlpha), 1.0);
  }

  // Compute slice plane intersections (bit0=XY, bit1=oblique vertical)
  let showXY = (u.slicePlaneMask & 1u) != 0u;
  let showOblique = (u.slicePlaneMask & 2u) != 0u;
  var tSliceXY: f32 = -1.0;
  var tSliceOblique: f32 = -1.0;
  if (showXY) {
    tSliceXY = intersectTopPlane(rayOrigin, rayDir, u.sliceZ, bmin, bmax);
  }
  if (showOblique) {
    tSliceOblique = intersectObliquePlane(rayOrigin, rayDir, bmin, bmax);
  }

  // Mode 0: Front-to-back emission-absorption alpha raymarching
  var accum = vec4<f32>(0.0);
  var tPrev = tStart;
  let effStep = max(stepSize, 0.25 / f32(max(1u, u.numSteps)));

  for (var i: u32 = 0u; i < 512u; i = i + 1u) {
    if (i >= u.numSteps) { break; }

    let t = tStart + (f32(i) + jitter) * stepSize;
    let pos = rayOrigin + t * rayDir;
    let texCoord = worldToTex(pos, bmin, bmax);

    // Composite slice planes at their exact depth crossing (crack-free under jitter)
    // XY plane (blue)
    if (showXY && tSliceXY > 0.0 && ((tPrev <= tSliceXY && t >= tSliceXY) || abs(t - tSliceXY) < stepSize * 0.6)) {
      let slicePos = rayOrigin + tSliceXY * rayDir;
      let sliceTex = worldToTex(slicePos, bmin, bmax);
      var sliceValXY = sampleVolume(sliceTex);
      sliceValXY = applyWindow(sliceValXY);
      var sliceCol = textureSampleLevel(colormap, colormapSampler, vec2<f32>(clamp(sliceValXY * u.brightness, 0.0, 1.0), 0.5), 0.0).rgb;
      sliceCol = mix(sliceCol, vec3<f32>(0.3, 0.5, 1.0), 0.25);
      let sliceAlpha = u.slicePlaneOpacity * (1.0 - accum.a);
      accum = vec4<f32>(accum.rgb + sliceCol * sliceAlpha, accum.a + sliceAlpha);
      tSliceXY = -1.0;
    }
    // Oblique vertical plane (green)
    if (showOblique && tSliceOblique > 0.0 && ((tPrev <= tSliceOblique && t >= tSliceOblique) || abs(t - tSliceOblique) < stepSize * 0.6)) {
      let slicePos = rayOrigin + tSliceOblique * rayDir;
      let sliceTex = worldToTex(slicePos, bmin, bmax);
      var sliceValOblique = sampleVolume(sliceTex);
      sliceValOblique = applyWindow(sliceValOblique);
      var sliceCol = textureSampleLevel(colormap, colormapSampler, vec2<f32>(clamp(sliceValOblique * u.brightness, 0.0, 1.0), 0.5), 0.0).rgb;
      sliceCol = mix(sliceCol, vec3<f32>(0.3, 1.0, 0.4), 0.25);
      let sliceAlpha = u.slicePlaneOpacity * (1.0 - accum.a);
      accum = vec4<f32>(accum.rgb + sliceCol * sliceAlpha, accum.a + sliceAlpha);
      tSliceOblique = -1.0;
    }
    tPrev = t;

    // Sample volume, remap from [vmin, vmax] to [0, 1] (or symmetric signed diff)
    var intensity: f32 = 0.0;
    var color: vec3<f32>;
    if (u.signedDiff == 1u) {
      let s = evalSignedDiff(texCoord);
      intensity = abs(s);
      let lutPos = clamp(s * 0.5 + 0.5, 0.0, 1.0);
      color = textureSampleLevel(colormap, colormapSampler, vec2<f32>(lutPos, 0.5), 0.0).rgb;
    } else {
      intensity = evalIntensity(texCoord);
      color = textureSampleLevel(colormap, colormapSampler, vec2<f32>(intensity, 0.5), 0.0).rgb;
    }

    // Transfer function: threshold floor + gamma shaping
    if (u.thresholdFloor > 0.0 || abs(u.gamma - 1.0) >= 1e-4) {
      intensity = transferOpacity(intensity);
    }
    var alpha: f32 = 0.0;
    if (u.slicePlaneMask != 0u) {
      alpha = min(1.0, intensity * u.opacity * stepSize * 10.0);
    } else {
      alpha = 1.0 - exp(-intensity * u.opacity * effStep * 10.0);
    }

    // Front-to-back compositing (emission-absorption)
    accum = vec4<f32>(
      accum.rgb + (1.0 - accum.a) * color * alpha,
      accum.a + (1.0 - accum.a) * alpha
    );

    if (accum.a > 0.992) { break; }
  }

  // Blend with background
  return vec4<f32>(accum.rgb + u.bgColor.rgb * (1.0 - accum.a), 1.0);
}
`;

// ============================================================================
// Uniform buffer layout (WGSL uniform alignment rules)
// ============================================================================
// offset  field              type               bytes
// 0       invViewProj        mat4x4<f32>        64
// 64      cameraPos          vec3<f32>          12
// 76      _pad0              f32                 4
// 80      aspectRatio        vec3<f32>          12
// 92      _pad1              f32                 4
// 96      bgColor            vec4<f32>          16
// 112     sliceX             f32                 4
// 116     sliceY             f32                 4
// 120     sliceZ             f32                 4
// 124     opacity            f32                 4
// 128     brightness         f32                 4
// 132     numSteps           u32                 4
// 136     slicePlaneMask     u32                 4
// 140     vmin               f32                 4
// 144     vmax               f32                 4
// 148     slicePlaneOpacity  f32                 4
// 152     obliqueStartX      f32                 4
// 156     obliqueStartY      f32                 4
// 160     obliqueEndX        f32                 4
// 164     obliqueEndY        f32                 4
// 168     obliqueDirX        f32                 4
// 172     obliqueDirY        f32                 4
// 176     rowShift           f32                 4
// 180     colShift           f32                 4
// 184     logScale           u32                 4
// 188     dataMin            f32                 4
// 192     dataMax            f32                 4
// 196     flip               u32                 4
// 200     renderMode         u32                 4
// 204     thresholdFloor     f32                 4
// 208     gamma              f32                 4
// 212     isoLevel           f32                 4
// 216     clipMinX           f32                 4
// 220     clipMinY           f32                 4
// 224     clipMinZ           f32                 4
// 228     clipMaxX           f32                 4
// 232     clipMaxY           f32                 4
// 236     clipMaxZ           f32                 4
// 240     signedDiff         u32                 4
// 244     _pad5.._pad7       3 x u32            12
// total: 256 bytes (multiple of 16)

const UNIFORM_BUFFER_SIZE = 256;

// ============================================================================
// VolumeRenderer class
// ============================================================================

// Frame-time limits of the 3D view (see VolumeRenderer.render).
const SLOW_FRAME_MS = 50;
const TOO_SLOW_FRAME_MS = 700;
const SETTLE_MS = 200;
const DRAFT_STEPS = 64;

// Bytes normalized and uploaded per queue.writeTexture call (the browser copies each call's bytes).
const UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024;
const canvasOwners = new WeakMap<HTMLCanvasElement, VolumeRenderer>();

export class VolumeRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private canvasFormat: GPUTextureFormat;
  private shaderModule: GPUShaderModule;
  private bindGroupLayout: GPUBindGroupLayout;
  private pipelineLayout: GPUPipelineLayout;
  private pipeline: GPURenderPipeline;
  private capturePipeline: GPURenderPipeline | null = null;
  private captureTexture: GPUTexture | null = null;
  private captureTexW = 0;
  private captureTexH = 0;
  private volumeTexture: GPUTexture;
  private colormapTexture: GPUTexture;
  private uniformBuffer: GPUBuffer;
  private sampler: GPUSampler;
  private bindGroup: GPUBindGroup | null = null;
  private aspectRatio: [number, number, number] = [1, 1, 1];
  private canvas: HTMLCanvasElement;
  private deviceLost: boolean = false;
  private disposed: boolean = false;
  private texScale: [number, number, number] = [1, 1, 1];
  private saidDownsampled = false;
  private inFlight = false;
  private waiting: [VolumeRenderParams, CameraState, [number, number, number], RenderOptions] | null = null;
  private fullFrameMs = 0;
  private framesDrawn = 0;
  private settleTimer = 0;
  private saidCapped = false;
  private volumeMin = 0;
  private volumeMax = 1;
  private uniformData = new ArrayBuffer(UNIFORM_BUFFER_SIZE);
  private uniformF32 = new Float32Array(this.uniformData);
  private uniformU32 = new Uint32Array(this.uniformData);
  private colormapRgba = new Uint8Array(256 * 4);

  static isSupported(): boolean {
    return typeof navigator !== "undefined" && !!navigator.gpu;
  }

  static async create(canvas: HTMLCanvasElement): Promise<VolumeRenderer> {
    const device = await getGPUDevice();
    if (!device) {
      const reason = webGPULostReason();
      throw new Error(reason ? `WebGPU unavailable: ${reason}` : "WebGPU not available");
    }
    return new VolumeRenderer(device, canvas);
  }

  private constructor(device: GPUDevice, canvas: HTMLCanvasElement) {
    this.device = device;
    this.canvas = canvas;
    canvasOwners.set(canvas, this);

    // Mark renderer dead on device loss so render() early-returns instead of
    // crashing on a dead handle.
    device.lost.then((info) => {
      this.deviceLost = true;
      console.warn("VolumeRenderer: WebGPU device lost", info?.reason, info?.message);
    });

    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("WebGPU canvas context not available");
    this.context = context;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format: this.canvasFormat,
      alphaMode: "opaque",
    });

    // One linear clamp-to-edge sampler serves both the volume and the colormap.
    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge",
    });

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_BUFFER_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Placeholder textures keep the bind group valid until uploadVolume/uploadColormap run.
    this.volumeTexture = device.createTexture({
      dimension: "3d",
      size: [1, 1, 1],
      format: "r16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.colormapTexture = device.createTexture({
      dimension: "2d",
      size: [256, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });

    // No MSAA: the pipeline renders straight into the canvas texture.
    const shaderModule = device.createShaderModule({ code: VOLUME_SHADER });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    this.shaderModule = shaderModule;
    this.pipelineLayout = pipelineLayout;
    this.pipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: shaderModule, entryPoint: "vs_main" },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [{ format: this.canvasFormat }],
      },
      primitive: { topology: "triangle-list" },
    });

    this.rebuildBindGroup();
  }

  getVolumeRange(): [number, number] {
    return [this.volumeMin, this.volumeMax];
  }

  private rebuildBindGroup(): void {
    this.bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.volumeTexture.createView() },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: this.colormapTexture.createView() },
        { binding: 4, resource: this.sampler },
      ],
    });
  }

  uploadVolume(
    data: VolumeArray,
    numCols: number,
    numRows: number,
    numSlices: number,
    options?: VolumeUploadOptions,
  ): void {
    if (this.deviceLost || this.disposed) return;
    if (numCols <= 0 || numRows <= 0 || numSlices <= 0) return;

    const rawLimit = this.device.limits?.maxTextureDimension3D;
    const max3D = typeof rawLimit === "number" && Number.isFinite(rawLimit) && rawLimit > 0 ? rawLimit : 2048;
    const strideC = Math.max(1, Math.ceil(numCols / max3D));
    const strideR = Math.max(1, Math.ceil(numRows / max3D));
    const strideS = Math.max(1, Math.ceil(numSlices / max3D));
    const texCols = Math.ceil(numCols / strideC);
    const texRows = Math.ceil(numRows / strideR);
    const texSlices = Math.ceil(numSlices / strideS);
    this.texScale = [texCols / numCols, texRows / numRows, texSlices / numSlices];
    if ((strideC > 1 || strideR > 1 || strideS > 1) && !this.saidDownsampled) {
      this.saidDownsampled = true;
      console.warn(
        `Show3DSlices: 3D volume (${numCols}x${numRows}x${numSlices}) exceeds maxTextureDimension3D (${max3D}); ` +
        `downsampling 3D preview to ${texCols}x${texRows}x${texSlices}.`,
      );
    }

    const symmetricMode = options?.symmetricMaxAbs !== undefined && Number.isFinite(options.symmetricMaxAbs);
    const symmetricMaxAbs = symmetricMode ? Math.max(0, options!.symmetricMaxAbs!) : 0;

    // 16-bit float 3D volume texture: linear filtering in core WebGPU 1.0, ~2048 levels/octave & exact 0.0
    let min = Infinity, max = -Infinity;
    if (!symmetricMode) {
      for (let i = 0; i < data.length; i++) {
        const value = data[i];
        if (!Number.isFinite(value)) continue;
        if (value < min) min = value;
        if (value > max) max = value;
      }
    }
    const flat = symmetricMode
      ? symmetricMaxAbs <= 0
      : !Number.isFinite(min) || !Number.isFinite(max) || min === max;
    const invRange = symmetricMode
      ? (flat ? 0 : 1 / symmetricMaxAbs)
      : (flat ? 0 : 1 / (max - min));
    if (symmetricMode) {
      this.volumeMin = flat ? 0 : -symmetricMaxAbs;
      this.volumeMax = flat ? 0 : symmetricMaxAbs;
    } else {
      this.volumeMin = Number.isFinite(min) ? min : 0;
      this.volumeMax = flat ? this.volumeMin : max;
    }

    // Compute aspect ratio (longest axis = 1.0)
    const maxDim = Math.max(numCols, numRows, numSlices);
    this.aspectRatio = [numCols / maxDim, numRows / maxDim, numSlices / maxDim];

    this.volumeTexture.destroy();
    this.volumeTexture = guardGPUMemory(this.device, `the 3D view of a ${texSlices} x ${texRows} x ${texCols} volume`, () => this.device.createTexture({
      dimension: "3d",
      size: [texCols, texRows, texSlices],
      format: "r16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }));

    // Normalize and upload a few slices at a time into Uint16Array fp16 texels (2 bytes/voxel).
    const sliceCount = texCols * texRows;
    const slicesPerChunk = Math.max(1, Math.floor(UPLOAD_CHUNK_BYTES / Math.max(1, sliceCount * 2)));
    const chunk = new Uint16Array(Math.min(texSlices, slicesPerChunk) * sliceCount);
    const strided = strideC > 1 || strideR > 1 || strideS > 1;
    for (let slice = 0; slice < texSlices; slice += slicesPerChunk) {
      const layers = Math.min(slicesPerChunk, texSlices - slice);
      const count = layers * sliceCount;
      if (flat) {
        chunk.fill(0, 0, count);
      } else if (symmetricMode) {
        if (!strided) {
          const offset = slice * sliceCount;
          for (let i = 0; i < count; i++) {
            const raw = data[offset + i];
            const value = Number.isFinite(raw) ? raw : 0;
            const norm = Math.max(-1, Math.min(1, value * invRange));
            chunk[i] = float32ToFloat16(norm);
          }
        } else {
          let dst = 0;
          for (let s = 0; s < layers; s++) {
            const srcSliceBase = (slice + s) * strideS * numRows;
            for (let r = 0; r < texRows; r++) {
              const srcRowBase = (srcSliceBase + r * strideR) * numCols;
              for (let c = 0; c < texCols; c++) {
                const raw = data[srcRowBase + c * strideC];
                const value = Number.isFinite(raw) ? raw : 0;
                const norm = Math.max(-1, Math.min(1, value * invRange));
                chunk[dst++] = float32ToFloat16(norm);
              }
            }
          }
        }
      } else if (!strided) {
        const offset = slice * sliceCount;
        for (let i = 0; i < count; i++) {
          const raw = data[offset + i];
          const value = Number.isFinite(raw) ? raw : min;
          const norm = Math.max(0, Math.min(1, (value - min) * invRange));
          chunk[i] = float32ToFloat16(norm);
        }
      } else {
        let dst = 0;
        for (let s = 0; s < layers; s++) {
          const srcSliceBase = (slice + s) * strideS * numRows;
          for (let r = 0; r < texRows; r++) {
            const srcRowBase = (srcSliceBase + r * strideR) * numCols;
            for (let c = 0; c < texCols; c++) {
              const raw = data[srcRowBase + c * strideC];
              const value = Number.isFinite(raw) ? raw : min;
              const norm = Math.max(0, Math.min(1, (value - min) * invRange));
              chunk[dst++] = float32ToFloat16(norm);
            }
          }
        }
      }
      this.device.queue.writeTexture(
        { texture: this.volumeTexture, origin: { x: 0, y: 0, z: slice } },
        chunk.subarray(0, count),
        { bytesPerRow: texCols * 2, rowsPerImage: texRows },
        { width: texCols, height: texRows, depthOrArrayLayers: layers },
      );
    }

    this.rebuildBindGroup();
  }

  uploadColormap(lut: Uint8Array): void {
    if (this.deviceLost || this.disposed) return;
    // WebGPU has no RGB8 texture format, so widen each 3-byte LUT entry to RGBA.
    const rgba = this.colormapRgba;
    for (let i = 0; i < 256; i++) {
      rgba[i * 4 + 0] = lut[i * 3 + 0];
      rgba[i * 4 + 1] = lut[i * 3 + 1];
      rgba[i * 4 + 2] = lut[i * 3 + 2];
      rgba[i * 4 + 3] = 255;
    }

    this.device.queue.writeTexture(
      { texture: this.colormapTexture },
      rgba,
      { bytesPerRow: 256 * 4 },
      { width: 256, height: 1 },
    );
  }

  /**
   * Draw the volume, never faster than the GPU finishes frames.
   *
   * A full-quality frame marches up to 512 steps for every device pixel. A fast GPU does that in a few
   * milliseconds; an integrated GPU can need seconds, and frames queued on every pointer move then pile
   * up until the driver's watchdog resets the GPU and the page loses its device. So:
   * - one frame is in flight at a time; a request made meanwhile replaces the waiting one;
   * - when the last full frame took longer than SLOW_FRAME_MS, requests draw a draft (one canvas pixel
   *   per CSS pixel, DRAFT_STEPS steps) and one full frame follows SETTLE_MS after the last request;
   * - when even one full frame takes longer than TOO_SLOW_FRAME_MS, full frames keep the draft's pixel
   *   density and half the steps, and the console says so once.
   */
  render(params: VolumeRenderParams, camera: CameraState, bgColor: [number, number, number], options: RenderOptions): void {
    if (this.deviceLost || this.disposed) return;
    if (this.inFlight) {
      this.waiting = [params, camera, bgColor, options];
      return;
    }
    window.clearTimeout(this.settleTimer);
    const slow = !options.draft && this.fullFrameMs > SLOW_FRAME_MS;
    this.submitFrame(params, camera, bgColor, slow ? { ...options, draft: { dpr: 1, numSteps: DRAFT_STEPS } } : options, () => {
      if (!slow) return;
      this.settleTimer = window.setTimeout(() => {
        if (this.deviceLost || this.disposed || this.inFlight) return;
        const steps = Math.min(512, Math.max(128, Math.max(params.numCols, params.numRows, params.numSlices) * 2));
        const capped = this.fullFrameMs > TOO_SLOW_FRAME_MS;
        if (capped && !this.saidCapped) {
          this.saidCapped = true;
          console.info(`Show3DSlices: a full-quality 3D frame takes ${Math.round(this.fullFrameMs)} ms on this GPU, so the 3D view `
            + "is drawn at one canvas pixel per CSS pixel with half the ray steps. A smaller 3D panel draws faster.");
        }
        this.submitFrame(params, camera, bgColor, capped ? { ...options, draft: { dpr: 1, numSteps: Math.ceil(steps / 2) } } : options, () => {}, true);
      }, SETTLE_MS);
    });
  }

  private submitFrame(
    params: VolumeRenderParams, camera: CameraState, bgColor: [number, number, number], options: RenderOptions,
    done: () => void, measureAsFull = !options.draft,
  ): void {
    if (this.deviceLost || this.disposed) return;
    this.inFlight = true;
    const started = performance.now();
    try {
      this.draw(params, camera, bgColor, options);
    } catch (err) {
      this.inFlight = false;
      throw err;
    }
    const finish = () => {
      this.inFlight = false;
      if (this.deviceLost || this.disposed) return;
      // The first frame also waits for the pipeline to compile: it says nothing about frame time.
      if (measureAsFull && this.framesDrawn++ > 0) this.fullFrameMs = performance.now() - started;
      const next = this.waiting;
      this.waiting = null;
      if (next) this.render(...next);
      else done();
    };
    this.device.queue.onSubmittedWorkDone().then(finish, () => { this.inFlight = false; });
  }

  private writeUniforms(
    params: VolumeRenderParams,
    camera: CameraState,
    bgColor: [number, number, number],
    options: RenderOptions,
    aspect: number,
  ): void {
    const { sliceStretch, orthographic: orthographicView, draft, aspectOverride } = options;
    const { invViewProj, eye } = computeVolumeViewProj(camera, aspect, orthographicView);
    const maxDim = Math.max(params.numCols, params.numRows, params.numSlices);
    const numSteps = draft?.numSteps ?? Math.min(512, Math.max(128, maxDim * 2));

    const uniformData = this.uniformData;
    const f32 = this.uniformF32;
    const u32 = this.uniformU32;

    f32.set(invViewProj, 0);
    f32[16] = eye[0]; f32[17] = eye[1]; f32[18] = eye[2];
    if (aspectOverride) {
      f32[20] = aspectOverride[0]; f32[21] = aspectOverride[1]; f32[22] = aspectOverride[2];
    } else {
      f32[20] = this.aspectRatio[0]; f32[21] = this.aspectRatio[1]; f32[22] = this.aspectRatio[2] * Math.max(1, sliceStretch);
    }
    f32[24] = bgColor[0]; f32[25] = bgColor[1]; f32[26] = bgColor[2]; f32[27] = 1.0;
    f32[28] = params.numCols > 0 ? (params.colIndex + 0.5) / params.numCols : 0.5;
    f32[29] = params.numRows > 0 ? (params.rowIndex + 0.5) / params.numRows : 0.5;
    f32[30] = params.numSlices > 0 ? (params.sliceIndex + 0.5) / params.numSlices : 0.5;
    f32[31] = params.opacity;
    f32[32] = params.brightness;
    u32[33] = numSteps;
    u32[34] = params.slicePlaneMask;
    f32[35] = params.vmin;
    f32[36] = params.vmax;
    f32[37] = params.slicePlaneOpacity ?? 0.35;
    const theta = ((params.obliqueAngleDeg ?? 0) * Math.PI) / 180;
    let dirX = Math.cos(theta);
    let dirY = Math.sin(theta);
    let startX: number;
    let startY: number;
    let endX: number;
    let endY: number;
    if (
      params.obliqueStartCol !== undefined && params.obliqueStartRow !== undefined &&
      params.obliqueEndCol !== undefined && params.obliqueEndRow !== undefined &&
      params.numCols > 0 && params.numRows > 0
    ) {
      startX = (params.obliqueStartCol + 0.5) / params.numCols;
      startY = (params.obliqueStartRow + 0.5) / params.numRows;
      endX = (params.obliqueEndCol + 0.5) / params.numCols;
      endY = (params.obliqueEndRow + 0.5) / params.numRows;
      const dx = endX - startX;
      const dy = endY - startY;
      const len = Math.hypot(dx, dy);
      if (len > 1e-8) {
        dirX = dx / len;
        dirY = dy / len;
      }
    } else {
      const centerX = params.numCols > 0 ? (params.colIndex + 0.5) / params.numCols : 0.5;
      const centerY = params.numRows > 0 ? (params.rowIndex + 0.5) / params.numRows : 0.5;
      startX = centerX - dirX * 2;
      startY = centerY - dirY * 2;
      endX = centerX + dirX * 2;
      endY = centerY + dirY * 2;
    }
    f32[38] = startX;
    f32[39] = startY;
    f32[40] = endX;
    f32[41] = endY;
    f32[42] = dirX;
    f32[43] = dirY;
    const rawRowShift = Number.isFinite(params.rowShiftPxPerSlice ?? 0) ? (params.rowShiftPxPerSlice ?? 0) : 0;
    const rawColShift = Number.isFinite(params.colShiftPxPerSlice ?? 0) ? (params.colShiftPxPerSlice ?? 0) : 0;
    f32[44] = rawRowShift * (this.texScale[1] / this.texScale[2]);
    f32[45] = rawColShift * (this.texScale[0] / this.texScale[2]);
    u32[46] = params.logScale ? 1 : 0;
    f32[47] = this.volumeMin;
    f32[48] = this.volumeMax;
    u32[49] = params.flip ? 1 : 0;
    u32[50] = params.renderMode === "mip" ? 1 : params.renderMode === "isosurface" ? 2 : 0;
    f32[51] = Math.max(0, Math.min(0.99, params.thresholdFloor ?? 0));
    f32[52] = Math.max(0.05, params.gamma ?? 1);
    f32[53] = Math.max(0.01, Math.min(0.99, params.isoLevel ?? 0.5));
    const clipMin = params.clipMin ?? [0, 0, 0];
    const clipMax = params.clipMax ?? [1, 1, 1];
    f32[54] = Math.max(0, Math.min(1, clipMin[2]));
    f32[55] = Math.max(0, Math.min(1, clipMin[1]));
    f32[56] = Math.max(0, Math.min(1, clipMin[0]));
    f32[57] = Math.max(f32[54], Math.min(1, clipMax[2]));
    f32[58] = Math.max(f32[55], Math.min(1, clipMax[1]));
    f32[59] = Math.max(f32[56], Math.min(1, clipMax[0]));
    u32[60] = params.signedDiff ? 1 : 0;
    u32[61] = 0;
    u32[62] = 0;
    u32[63] = 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, uniformData);
  }

  private draw(params: VolumeRenderParams, camera: CameraState, bgColor: [number, number, number], options: RenderOptions): void {
    if (this.deviceLost || this.disposed) return;
    const canvas = this.canvas;
    const { draft } = options;

    // HiDPI backing store, except while a slider drags (draft render)
    const dpr = draft?.dpr ?? (window.devicePixelRatio || 1);
    const displayW = canvas.clientWidth;
    const displayH = canvas.clientHeight;
    if (displayW === 0 || displayH === 0) return;
    const bufferW = Math.round(displayW * dpr);
    const bufferH = Math.round(displayH * dpr);
    if (bufferW === 0 || bufferH === 0) return;
    if (canvas.width !== bufferW || canvas.height !== bufferH) {
      canvas.width = bufferW;
      canvas.height = bufferH;
      this.context.configure({
        device: this.device,
        format: this.canvasFormat,
        alphaMode: "opaque",
      });
    }

    this.writeUniforms(params, camera, bgColor, options, displayW / displayH);

    // Render directly to canvas (no MSAA)
    const commandEncoder = this.device.createCommandEncoder();
    const textureView = this.context.getCurrentTexture().createView();
    const renderPass = commandEncoder.beginRenderPass({
      colorAttachments: [{
        view: textureView,
        clearValue: { r: bgColor[0], g: bgColor[1], b: bgColor[2], a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    renderPass.setPipeline(this.pipeline);
    renderPass.setBindGroup(0, this.bindGroup!);
    renderPass.draw(3);
    renderPass.end();

    this.device.queue.submit([commandEncoder.finish()]);
  }

  async renderAndWait(
    params: VolumeRenderParams,
    camera: CameraState,
    bgColor: [number, number, number],
    options: RenderOptions,
  ): Promise<void> {
    if (this.deviceLost || this.disposed) return;
    window.clearTimeout(this.settleTimer);
    this.waiting = null;
    this.draw(params, camera, bgColor, options);
    await this.device.queue.onSubmittedWorkDone();
  }

  /** Render an exact offscreen RGBA8 frame at `widthPx x heightPx` for PNG/GIF/video export. */
  async captureRgba(
    params: VolumeRenderParams,
    camera: CameraState,
    bgColor: [number, number, number],
    options: RenderOptions,
    widthPx?: number,
    heightPx?: number,
  ): Promise<{ width: number; height: number; data: Uint8ClampedArray } | null> {
    if (this.deviceLost || this.disposed) return null;
    window.clearTimeout(this.settleTimer);
    if (this.inFlight) {
      try {
        await this.device.queue.onSubmittedWorkDone();
      } catch {
        // Proceed if queue done rejects on device loss
      }
      if (this.deviceLost || this.disposed) return null;
    }
    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    const fallbackW = this.canvas.clientWidth > 0 ? Math.round(this.canvas.clientWidth * dpr) : (this.canvas.width || 512);
    const fallbackH = this.canvas.clientHeight > 0 ? Math.round(this.canvas.clientHeight * dpr) : (this.canvas.height || 512);
    const w = Math.max(1, Math.round(widthPx ?? fallbackW));
    const h = Math.max(1, Math.round(heightPx ?? fallbackH));

    if (!this.capturePipeline) {
      this.capturePipeline = this.canvasFormat === "rgba8unorm"
        ? this.pipeline
        : this.device.createRenderPipeline({
            layout: this.pipelineLayout,
            vertex: { module: this.shaderModule, entryPoint: "vs_main" },
            fragment: {
              module: this.shaderModule,
              entryPoint: "fs_main",
              targets: [{ format: "rgba8unorm" }],
            },
            primitive: { topology: "triangle-list" },
          });
    }
    if (!this.captureTexture || this.captureTexW !== w || this.captureTexH !== h) {
      this.captureTexture?.destroy();
      this.captureTexture = this.device.createTexture({
        size: [w, h, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.captureTexW = w;
      this.captureTexH = h;
    }

    this.writeUniforms(params, camera, bgColor, { ...options, draft: undefined }, w / h);

    const bytesPerRowUnaligned = w * 4;
    const bytesPerRow = Math.ceil(bytesPerRowUnaligned / 256) * 256;
    const staging = this.device.createBuffer({
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.captureTexture.createView(),
          clearValue: { r: bgColor[0], g: bgColor[1], b: bgColor[2], a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        }],
      });
      pass.setPipeline(this.capturePipeline);
      pass.setBindGroup(0, this.bindGroup!);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: this.captureTexture },
        { buffer: staging, bytesPerRow, rowsPerImage: h },
        { width: w, height: h, depthOrArrayLayers: 1 },
      );
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(staging.getMappedRange());
      const out = new Uint8ClampedArray(w * h * 4);
      if (bytesPerRow === bytesPerRowUnaligned) {
        out.set(mapped.subarray(0, w * h * 4));
      } else {
        for (let row = 0; row < h; row++) {
          out.set(mapped.subarray(row * bytesPerRow, row * bytesPerRow + bytesPerRowUnaligned), row * bytesPerRowUnaligned);
        }
      }
      staging.unmap();
      return { width: w, height: h, data: out };
    } finally {
      staging.destroy();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    window.clearTimeout(this.settleTimer);
    this.waiting = null;
    if (canvasOwners.get(this.canvas) === this) {
      canvasOwners.delete(this.canvas);
      try {
        this.context.unconfigure?.();
      } catch {
        // Canvas context may already be unconfigured or lost.
      }
    }
    if (this.deviceLost) return;
    this.captureTexture?.destroy();
    this.volumeTexture.destroy();
    this.colormapTexture.destroy();
    this.uniformBuffer.destroy();
  }
}
