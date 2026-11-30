import { describe, expect, it } from "vitest";
import { computeRowColumnMetrics, computeViCanvasSizePx } from "./layoutSizing";

describe("layoutSizing", () => {
  it("clamps initial desktop VI size on wide viewports so controls and histogram fit inside 900px height", () => {
    const metrics = computeRowColumnMetrics({
      mainRowWidth: 1400,
      dpPreferredWidth: 300,
      fftDocked: false,
      panelGap: 12,
      defaultSize: 480,
      minSize: 160,
    });
    expect(metrics.sharedImageRoom).toBe(1088);

    const viSize = computeViCanvasSizePx({
      cap: 0,
      sharedImageRoom: metrics.sharedImageRoom,
      mainRowWidth: 1400,
      syncResize: false,
      liveStream: false,
      shapeRows: 48,
      shapeCols: 48,
      viewportHeight: 900,
      defaultSize: 480,
      minSize: 160,
      dpDefaultSize: 300,
    });
    expect(viSize).toBeLessThanOrEqual(480);
    expect(viSize).toBe(480);
  });

  it("preserves explicit vi_panel_width_px up to available row room", () => {
    const metrics = computeRowColumnMetrics({
      mainRowWidth: 1400,
      dpPreferredWidth: 320,
      fftDocked: false,
      panelGap: 12,
      defaultSize: 480,
      minSize: 160,
    });
    const viSize = computeViCanvasSizePx({
      cap: 900,
      sharedImageRoom: metrics.sharedImageRoom,
      mainRowWidth: 1400,
      syncResize: false,
      liveStream: false,
      shapeRows: 48,
      shapeCols: 48,
      viewportHeight: 900,
      defaultSize: 480,
      minSize: 160,
      dpDefaultSize: 300,
    });
    expect(viSize).toBe(900);
  });

  it("keeps DP, VI, and docked FFT widths balanced on a 390px mobile viewport", () => {
    const metrics = computeRowColumnMetrics({
      mainRowWidth: 374,
      dpPreferredWidth: 300,
      fftDocked: true,
      panelGap: 8,
      defaultSize: 480,
      minSize: 160,
    });
    expect(metrics.fittedDpWidth).toBe(300);
    expect(metrics.sharedImageRoom).toBe(374);
    const viSize = computeViCanvasSizePx({
      cap: 0,
      sharedImageRoom: metrics.sharedImageRoom,
      mainRowWidth: 374,
      syncResize: false,
      liveStream: false,
      shapeRows: 48,
      shapeCols: 48,
      viewportHeight: 844,
      defaultSize: 480,
      minSize: 160,
      dpDefaultSize: 300,
    });
    expect(viSize).toBe(374);
  });
});
