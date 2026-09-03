/**
 * One status vocabulary for the whole shell.
 *
 * The server reports a stage's status from disk and from live job records
 * (`idle` / `ready` / `running` / `done` / `failed`). Every surface that shows
 * a stage — the bottom stage bar, the canvas node, the inspector badge, the
 * OUTPUT tab's chips — paints it through the four tones below and nothing
 * else, so the same state never reads two ways in two places:
 *
 *   live    green            the stage produced its result, or the viewer has
 *                            a rendered artifact to show
 *   busy    orange, blinking a job for this stage is queued or running now
 *   idle    dim              nothing has been produced yet
 *   failed  red              the last job for this stage failed
 *
 * `ready` maps to `live` on purpose. The server only ever reports it for the
 * viewer, and it means exactly one thing there: a trained splat or mesh is on
 * disk and can be rendered. That is the "rendered" case, not the "waiting"
 * case — a stage that has produced nothing is `idle`.
 *
 * Pure by design: no DOM, no imports. The CSS keys off the tone, so adding a
 * status server-side is a one-line change here rather than a hunt through
 * three renderers.
 */

export const TONES = ["idle", "busy", "live", "failed"];

const STATUS_TONES = {
  idle: "idle",
  ready: "live",
  running: "busy",
  done: "live",
  failed: "failed",
};

const STATUS_LABELS = {
  idle: "IDLE",
  ready: "LIVE",
  running: "RUNNING",
  done: "DONE",
  failed: "FAILED",
};

/** The tone a status paints as. An unknown status is dim, never green. */
export function statusTone(status) {
  return STATUS_TONES[String(status || "").toLowerCase()] || "idle";
}

/** The word a status shows as. Unknown statuses show themselves, uppercased. */
export function statusLabel(status) {
  const key = String(status || "").toLowerCase();
  return STATUS_LABELS[key] || (key ? key.toUpperCase() : "IDLE");
}

/** Is anything actually working right now? Drives the fast refresh poll. */
export function anyRunning(nodeState = []) {
  return nodeState.some((entry) => statusTone(entry?.status) === "busy");
}

/**
 * How often to ask the server for state. A pipeline with a live job is worth
 * watching closely; an idle one is not worth waking the disk for.
 */
export const POLL_IDLE_MS = 5000;
export const POLL_RUNNING_MS = 900;

export function pollDelay(nodeState) {
  return anyRunning(nodeState) ? POLL_RUNNING_MS : POLL_IDLE_MS;
}
