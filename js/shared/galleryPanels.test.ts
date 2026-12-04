import { describe, expect, it } from "vitest";
import {
  clampPct,
  computePanelSelectionClick,
  computePanelsHiddenUpdate,
  normalizePanelOrder,
  pctToValue,
  valueToPct,
} from "./galleryPanels";
import {
  createRoiResizeAnchor,
  hitTestRoiList,
  isNearRoiEdge,
  isNearRoiInnerEdge,
} from "./roiHitTest";

describe("galleryPanels helpers", () => {
  it("hides and unhides panels while keeping at least one visible", () => {
    const base = {
      isPaged: false,
      activePageStart: 0,
      activePageEnd: 3,
      activePanelCount: 3,
      totalPanelCount: 3,
      hiddenPageSlots: [],
      hiddenPanels: [0],
    };
    expect(computePanelsHiddenUpdate([1], true, base)).toEqual({ kind: "panels", panels: [0, 1] });
    // Hiding both remaining panels is blocked (would leave 0 visible).
    expect(computePanelsHiddenUpdate([1, 2], true, base)).toBeNull();
    expect(computePanelsHiddenUpdate([0], false, base)).toEqual({ kind: "panels", panels: [] });
  });

  it("handles paged slot hiding and range/toggle panel selection", () => {
    const paged = {
      isPaged: true,
      activePageStart: 4,
      activePageEnd: 8,
      activePanelCount: 4,
      totalPanelCount: 12,
      hiddenPageSlots: [0],
      hiddenPanels: [],
    };
    expect(computePanelsHiddenUpdate([6], true, paged, Math.trunc)).toEqual({ kind: "pageSlots", slots: [0, 2] });
    expect(computePanelSelectionClick(3, [0, 1, 2, 3], new Set([1]), [1], 1, 0, { shiftKey: true, metaKey: false, ctrlKey: false })).toEqual([1, 2, 3]);
    expect(computePanelSelectionClick(2, [0, 1, 2, 3], new Set([1, 2]), [1, 2], 1, 0, { shiftKey: false, metaKey: true, ctrlKey: false })).toEqual([1]);
    expect(normalizePanelOrder([0, 1, 2], 3)).toEqual([]);
    expect(normalizePanelOrder([2, 0, 1], 3)).toEqual([2, 0, 1]);
    expect(normalizePanelOrder([0, 0, 1], 3)).toBeNull();
    expect(clampPct(120)).toBe(100);
    expect(valueToPct(5, 0, 10, 0)).toBe(50);
    expect(pctToValue(25, 10, 50)).toBe(20);
  });
});

describe("roiHitTest helpers", () => {
  const rois = [
    { row: 50, col: 50, shape: "circle", radius: 20, radius_inner: 0, width: 40, height: 40 },
    { row: 50, col: 100, shape: "rectangle", radius: 10, radius_inner: 0, width: 30, height: 20 },
    { row: 100, col: 100, shape: "annular", radius: 25, radius_inner: 10, width: 50, height: 50 },
  ];

  it("hit-tests circle, rectangle, and annular ROIs and their borders", () => {
    expect(hitTestRoiList(rois, 50, 50)).toBe(0);
    expect(hitTestRoiList(rois, 114, 59)).toBe(1);
    expect(hitTestRoiList(rois, 100, 120)).toBe(2);
    expect(hitTestRoiList(rois, 0, 0)).toBe(-1);
    expect(isNearRoiEdge(70, 50, rois[0], 3)).toBe(true);
    expect(isNearRoiEdge(50, 50, rois[0], 3)).toBe(false);
    expect(isNearRoiInnerEdge(110, 100, rois[2], 2)).toBe(true);
    const anchor = createRoiResizeAnchor(rois[1], 115, 50, 3);
    expect(anchor.cols).toBe(true);
    expect(anchor.rows).toBe(false);
  });
});
