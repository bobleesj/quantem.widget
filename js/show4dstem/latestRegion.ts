/** Milliseconds a sent region waits for the kernel's receipt before the next one may go anyway. */
export const REGION_RECEIPT_TIMEOUT_MS = 2000;

/** Bound live kernel work to one request plus the most recent pointer position.
 *
 * ``current`` reads the centre the kernel holds (the synced ``vi_roi_center``). A position equal to it is not
 * sent: the kernel would see no change and send no receipt, and the drag would wait for one forever (2026-12-09:
 * after the viewer reset the square to the scan centre, a drag starting there froze the scan-ROI pattern).
 * A receipt that still does not come releases the next request after ``timeoutMs``.
 */
export function latestRegion(
  send: (row: number, col: number) => void,
  current: () => number[],
  timeoutMs = REGION_RECEIPT_TIMEOUT_MS,
) {
  let busy = false;
  let pending: number[] | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const release = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    busy = false;
  };
  const flush = () => {
    if (busy || !pending) return;
    const position = pending;
    pending = null;
    const held = current() || [];
    if (position[0] === held[0] && position[1] === held[1]) return;
    busy = true;
    timer = setTimeout(() => { release(); flush(); }, timeoutMs);
    send(position[0], position[1]);
  };
  return {
    request(row: number, col: number) { pending = [row, col]; flush(); },
    acknowledge() { release(); flush(); },
    clear() { pending = null; release(); },
    isPending() { return busy || pending !== null; },
  };
}
