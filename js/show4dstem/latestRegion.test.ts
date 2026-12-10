import { afterEach, expect, test, vi } from "vitest";
import { latestRegion } from "./latestRegion";

afterEach(() => { vi.useRealTimers(); });

/** A kernel that holds the last centre sent, as the synced ``vi_roi_center`` does. */
function kernel() {
  const sent: number[][] = [];
  let held = [0, 0];
  const requests = latestRegion((row, col) => { sent.push([row, col]); held = [row, col]; }, () => held);
  return { sent, requests, reset(row: number, col: number) { held = [row, col]; } };
}

test("dragging keeps the latest position without queuing obsolete reductions", () => {
  const { sent, requests } = kernel();
  requests.request(1, 2);
  for (let row = 2; row <= 60; row++) requests.request(row, 3);
  expect(sent).toEqual([[1, 2]]);
  requests.acknowledge();
  expect(sent).toEqual([[1, 2], [60, 3]]);
  requests.request(60, 3);
  requests.acknowledge();
  expect(sent).toHaveLength(2);
  requests.request(4, 5);
  expect(sent[sent.length - 1]).toEqual([4, 5]);
});

test("a drag onto the centre the kernel reset to is not sent, so the next move still goes", () => {
  // 2026-12-09: the viewer reset the square to (128, 128); a drag starting there sent (128, 128), the kernel saw
  // no change and sent no receipt, and every later move waited for it: the pattern stayed on the first spot.
  const { sent, requests, reset } = kernel();
  requests.request(40, 40);
  requests.acknowledge();
  reset(128, 128);
  requests.request(128, 128);
  expect(requests.isPending()).toBe(false);
  requests.request(130, 131);
  expect(sent[sent.length - 1]).toEqual([130, 131]);
});

test("a receipt that never comes releases the next move after the timeout", () => {
  vi.useFakeTimers();
  const sent: number[][] = [];
  const requests = latestRegion((row, col) => sent.push([row, col]), () => [0, 0], 2000);
  requests.request(5, 5);
  requests.request(9, 9);
  expect(sent).toEqual([[5, 5]]);
  vi.advanceTimersByTime(2000);
  expect(sent).toEqual([[5, 5], [9, 9]]);
});
