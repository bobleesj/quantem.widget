// @ts-expect-error Vitest raw source import is not part of the widget bundle.
import source from "./index.tsx?raw";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { computeRowColumnMetrics, computeViCanvasSizePx } from "./layoutSizing";

function findDeclarationText(name: string): string {
  const tree = ts.createSourceFile("index.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let matched = "";
  function visit(node: ts.Node) {
    if (matched) return;
    if (ts.isVariableDeclaration(node) && node.name.getText(tree) === name && node.initializer) {
      matched = node.initializer.getText(tree);
      return;
    }
    ts.forEachChild(node, visit);
  }
  visit(tree);
  return matched;
}

function findDpHeaderText(): string {
  const tree = ts.createSourceFile("index.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let matched = "";
  function visit(node: ts.Node) {
    if (matched) return;
    if (ts.isJsxElement(node) && node.openingElement.attributes.getText(tree).includes("ref={dpHeader}")) {
      matched = node.openingElement.attributes.getText(tree);
      return;
    }
    ts.forEachChild(node, visit);
  }
  visit(tree);
  return matched;
}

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

  it("bounds rectangular scan and docked FFT sizes inside 390x844 mobile viewport", () => {
    const metrics = computeRowColumnMetrics({
      mainRowWidth: 390,
      dpPreferredWidth: 320,
      fftDocked: true,
      panelGap: 8,
      defaultSize: 480,
      minSize: 160,
    });
    expect(metrics.fittedDpWidth).toBeLessThanOrEqual(390);
    expect(metrics.fittedDpWidth).toBeGreaterThanOrEqual(160);
    expect(metrics.sharedImageRoom).toBe(390);
    const viSize = computeViCanvasSizePx({
      cap: 0,
      sharedImageRoom: metrics.sharedImageRoom,
      mainRowWidth: 390,
      syncResize: false,
      liveStream: false,
      shapeRows: 64,
      shapeCols: 32,
      viewportHeight: 844,
      defaultSize: 480,
      minSize: 160,
      dpDefaultSize: 300,
    });
    expect(viSize).toBeLessThanOrEqual(390);
    expect(viSize).toBeGreaterThanOrEqual(160);
  });

  it("allows dpHeader, dpToolbarControls, and scanChoiceRows to wrap without horizontal clipping", () => {
    const dpToolbarText = findDeclarationText("dpToolbarControls");
    const scanChoiceText = findDeclarationText("scanChoiceRows");
    const dpHeaderText = findDpHeaderText();

    expect(dpToolbarText).toContain('flexWrap: "wrap"');
    expect(dpToolbarText).toContain("minWidth: 0");
    expect(dpToolbarText).toContain("useFlexGap");
    expect(dpToolbarText).not.toContain('flexWrap: "nowrap"');

    expect(dpHeaderText).toContain('flexWrap: "wrap"');
    expect(dpHeaderText).toContain("minWidth: 0");
    expect(dpHeaderText).not.toContain('flexWrap: "nowrap"');

    expect(scanChoiceText).toContain('flexWrap: "wrap"');
    expect(scanChoiceText).toContain("minWidth: 0");
    expect(scanChoiceText).not.toContain('flexWrap: "nowrap"');
  });
});
