/**
 * Frame-coalesced drag helper: merges high-frequency pointer moves into at most one
 * preview callback per animation frame, and commits a final payload once on release.
 */

export type RafDragCoalescer<T> = {
  push: (value: T) => void;
  flushAndCommit: (commit: (value: T) => void, override?: T) => void;
  cancel: () => void;
  hasPending: () => boolean;
};

export function createRafDragCoalescer<T>(
  onPreview: (value: T) => void,
  scheduleFrame: (cb: () => void) => number = (cb) => window.requestAnimationFrame(cb),
  cancelFrame: (id: number) => void = (id) => window.cancelAnimationFrame(id),
): RafDragCoalescer<T> {
  let rafId = 0;
  let latest: T | undefined;
  let dirty = false;

  const cancelScheduled = () => {
    if (rafId) {
      cancelFrame(rafId);
      rafId = 0;
    }
  };

  return {
    push(value: T) {
      latest = value;
      dirty = true;
      if (!rafId) {
        rafId = scheduleFrame(() => {
          rafId = 0;
          if (!dirty) return;
          dirty = false;
          onPreview(latest as T);
        });
      }
    },
    flushAndCommit(commit: (value: T) => void, override?: T) {
      cancelScheduled();
      const hasOverride = arguments.length >= 2 && override !== undefined;
      const value = hasOverride ? (override as T) : latest;
      if (hasOverride || dirty || value !== undefined) {
        dirty = false;
        latest = undefined;
        if (value !== undefined) {
          onPreview(value);
          commit(value);
        }
      }
    },
    cancel() {
      cancelScheduled();
      dirty = false;
      latest = undefined;
    },
    hasPending() {
      return dirty || rafId !== 0;
    },
  };
}
