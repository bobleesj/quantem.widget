/**
 * Publication-grade deterministic 3D choreography presets for Show3DVolume.
 * Used identically for live 60 fps WebGPU playback and offline GIF/MP4 export.
 */
import type { CameraState } from "../show3dslices/webgpu-volume";

export type AnimationPreset =
  | "orbit"
  | "rock"
  | "slice_sweep"
  | "cutaway"
  | "iso_sculpt"
  | "showcase";

export interface AnimationPresetMeta {
  value: AnimationPreset;
  label: string;
  tip: string;
  cycleSec: number;
}

export const ANIMATION_PRESETS: readonly AnimationPresetMeta[] = [
  { value: "showcase", label: "Showcase Tour", tip: "Choreographed zoom, 360° orbit, Z-cutaway reveal & iso pulse", cycleSec: 13.0 },
  { value: "orbit", label: "Orbit 360°", tip: "Smooth 360° turntable orbit", cycleSec: 9.0 },
  { value: "rock", label: "Rock ±30°", tip: "Stereo-depth figure-8 rocking oscillation", cycleSec: 5.5 },
  { value: "slice_sweep", label: "Z-Slice Sweep", tip: "Sweep Z depth plane with solid 2D cutaway cap", cycleSec: 8.0 },
  { value: "cutaway", label: "3D Cutaway", tip: "Carve an L-corner cutaway to reveal interior atomic structure", cycleSec: 9.5 },
  { value: "iso_sculpt", label: "Iso Sculpt", tip: "Pulse isosurface contour from outer envelope to heavy cores", cycleSec: 7.0 },
] as const;

export interface AnimationBaseState {
  camera: CameraState;
  clipMin: readonly [number, number, number];
  clipMax: readonly [number, number, number];
  isoLevel: number;
  thresholdFloor: number;
}

export interface AnimationFrameState {
  camera: CameraState;
  clipMin: [number, number, number];
  clipMax: [number, number, number];
  isoLevel: number;
  thresholdFloor: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smooth01(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function wrapPhase(phase: number): number {
  if (!Number.isFinite(phase)) return 0;
  return ((phase % 1) + 1) % 1;
}

export function getAnimationPresetMeta(preset: string): AnimationPresetMeta {
  return ANIMATION_PRESETS.find((m) => m.value === preset) ?? ANIMATION_PRESETS[0];
}

/**
 * Evaluate a normalized `[0, 1)` loop phase into exact camera, clip box,
 * and transfer-function state for the selected choreography preset.
 */
export function evaluateAnimationPreset(
  preset: AnimationPreset,
  phase: number,
  base: AnimationBaseState,
): AnimationFrameState {
  const p = wrapPhase(phase);
  const twoPiP = Math.PI * 2 * p;
  const cam: CameraState = { ...base.camera };
  const clipMin: [number, number, number] = [base.clipMin[0], base.clipMin[1], base.clipMin[2]];
  const clipMax: [number, number, number] = [base.clipMax[0], base.clipMax[1], base.clipMax[2]];
  let isoLevel = base.isoLevel;
  let thresholdFloor = base.thresholdFloor;

  switch (preset) {
    case "rock": {
      cam.yaw = base.camera.yaw + 0.52 * Math.sin(twoPiP);
      cam.pitch = clamp(base.camera.pitch + 0.14 * Math.sin(twoPiP * 2), -1.52, 1.52);
      break;
    }

    case "slice_sweep": {
      cam.yaw = base.camera.yaw + 0.20 * Math.sin(twoPiP);
      const minSpanZ = Math.max(clipMin[0] + 0.08, 0.16);
      const zSpan = Math.max(0.05, base.clipMax[0] - minSpanZ);
      let peel = 0;
      if (p < 0.44) {
        peel = smooth01(p / 0.44);
      } else if (p < 0.54) {
        peel = 1;
      } else {
        peel = 1 - smooth01((p - 0.54) / 0.46);
      }
      clipMax[0] = clamp(base.clipMax[0] - zSpan * peel, minSpanZ, base.clipMax[0]);
      break;
    }

    case "cutaway": {
      cam.yaw = base.camera.yaw + 0.40 * Math.sin(twoPiP);
      let zPeel = 0;
      let rPeel = 0;
      if (p < 0.28) {
        zPeel = smooth01(p / 0.28);
      } else if (p < 0.50) {
        zPeel = 1;
        rPeel = smooth01((p - 0.28) / 0.22);
      } else if (p < 0.68) {
        zPeel = 1;
        rPeel = 1;
        cam.pitch = clamp(base.camera.pitch + 0.12 * Math.sin(((p - 0.50) / 0.18) * Math.PI), -1.52, 1.52);
      } else {
        const closeT = 1 - smooth01((p - 0.68) / 0.32);
        zPeel = closeT;
        rPeel = closeT;
      }
      const targetZ = Math.max(clipMin[0] + 0.14, base.clipMax[0] * 0.52);
      const targetR = Math.min(clipMax[1] - 0.14, base.clipMin[1] + (clipMax[1] - base.clipMin[1]) * 0.44);
      clipMax[0] = clamp(base.clipMax[0] - (base.clipMax[0] - targetZ) * zPeel, clipMin[0] + 0.08, 1);
      clipMin[1] = clamp(base.clipMin[1] + (targetR - base.clipMin[1]) * rPeel, 0, clipMax[1] - 0.08);
      break;
    }

    case "iso_sculpt": {
      cam.yaw = base.camera.yaw + 0.34 * Math.sin(twoPiP);
      cam.pitch = clamp(base.camera.pitch + 0.08 * Math.sin(twoPiP * 2), -1.52, 1.52);
      const wave = 0.5 - 0.5 * Math.cos(twoPiP);
      const loIso = Math.max(0.14, Math.min(base.isoLevel, 0.22));
      const hiIso = Math.max(loIso + 0.25, Math.min(0.80, Math.max(base.isoLevel + 0.24, 0.68)));
      isoLevel = clamp(loIso + (hiIso - loIso) * wave, 0.05, 0.95);
      thresholdFloor = clamp(0.05 + 0.38 * wave, 0.0, 0.95);
      break;
    }

    case "showcase": {
      // 4-beat continuous 360° cinematic tour:
      // 0.00..0.24: zoom-in & orbit reveal
      // 0.24..0.52: peel Z cutaway while orbiting
      // 0.52..0.76: dwell & iso core pulse across exposed 2D cap
      // 0.76..1.00: close cutaway, zoom back out & finish 360° turn
      const targetZ = Math.max(clipMin[0] + 0.14, base.clipMax[0] * 0.48);
      let zoomAmt = 0;
      let zPeel = 0;
      let isoBoost = 0;
      let pitchShift = 0;

      if (p < 0.24) {
        const u = smooth01(p / 0.24);
        zoomAmt = u;
        pitchShift = -0.07 * u;
      } else if (p < 0.52) {
        const u = smooth01((p - 0.24) / 0.28);
        zoomAmt = 1;
        zPeel = u;
        pitchShift = -0.07 + 0.10 * u;
      } else if (p < 0.76) {
        const u = (p - 0.52) / 0.24;
        zoomAmt = 1;
        zPeel = 1;
        isoBoost = 0.18 * Math.sin(Math.PI * u);
        pitchShift = 0.03 + 0.10 * Math.sin(Math.PI * u);
      } else {
        const u = smooth01((p - 0.76) / 0.24);
        zoomAmt = 1 - u;
        zPeel = 1 - u;
        pitchShift = 0.03 * (1 - u);
      }

      cam.yaw = base.camera.yaw + twoPiP;
      cam.pitch = clamp(base.camera.pitch + pitchShift, -1.52, 1.52);
      cam.distance = clamp(base.camera.distance * (1 - 0.18 * zoomAmt), 0.2, 8.0);
      clipMax[0] = clamp(base.clipMax[0] - (base.clipMax[0] - targetZ) * zPeel, clipMin[0] + 0.08, 1);
      isoLevel = clamp(base.isoLevel + isoBoost, 0.05, 0.95);
      thresholdFloor = clamp(base.thresholdFloor + isoBoost * 0.8, 0.0, 0.95);
      break;
    }

    case "orbit":
    default: {
      cam.yaw = base.camera.yaw + twoPiP;
      cam.pitch = clamp(base.camera.pitch + 0.06 * Math.sin(twoPiP), -1.52, 1.52);
      break;
    }
  }

  return { camera: cam, clipMin, clipMax, isoLevel, thresholdFloor };
}
