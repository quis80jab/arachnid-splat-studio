/** Pure readers over `seg/summary.json`. No DOM, so they are testable. */

/**
 * The frame pairs the inspector scrubs.
 *
 * The summary is the only thing that knows which source frames a strided run
 * actually touched, so PRE comes from it too — a scrubber built from
 * `images/*` and `seg/overlay/*` would silently misalign at any stride > 1.
 */
export function summaryFramePaths(summary) {
  const frames = Array.isArray(summary?.frames) ? summary.frames : [];
  const pre = [];
  const post = [];
  for (const frame of frames) {
    if (typeof frame?.image === "string" && typeof frame?.overlay === "string") {
      pre.push(frame.image);
      post.push(frame.overlay);
    }
  }
  return { pre, post };
}

function pct(value, digits = 2) {
  return `${(Number(value || 0) * 100).toFixed(digits)}%`;
}

/** One frame's readout under the scrubber. */
export function frameReadout(frame) {
  if (!frame) return "—";
  const instances = Number(frame.instances || 0);
  const conf = frame.max_conf == null ? "—" : Number(frame.max_conf).toFixed(2);
  const head = instances ? `${instances} INST` : "NO DETECTIONS";
  const parts = [head, `${pct(frame.pixel_fraction)} PX`, `MAX CONF ${conf}`];
  if (frame.ms != null) parts.push(`${Number(frame.ms).toFixed(0)} MS`);
  const byClass = frame.by_class && typeof frame.by_class === "object" ? Object.entries(frame.by_class) : [];
  if (byClass.length) parts.push(byClass.map(([label, count]) => `${label.toUpperCase()} ${count}`).join(" "));
  return parts.join(" · ");
}

/** The run's totals, one line. */
export function totalsLine(summary) {
  const totals = summary?.totals;
  if (!totals) return "NO SUMMARY";
  const conf = totals.max_conf == null ? "—" : Number(totals.max_conf).toFixed(2);
  const parts = [
    `${totals.frames} FRAMES`,
    `${totals.instances} INSTANCES IN ${totals.frames_with_detections}`,
    `MEAN ${pct(totals.pixel_fraction_mean, 3)} PX`,
    `MAX CONF ${conf}`,
  ];
  if (totals.ms_per_frame != null) parts.push(`${Number(totals.ms_per_frame).toFixed(0)} MS/FRAME`);
  const byClass = totals.by_class && typeof totals.by_class === "object" ? Object.entries(totals.by_class) : [];
  if (byClass.length) parts.push(byClass.map(([label, count]) => `${label.toUpperCase()} ${count}`).join(" "));
  return parts.join(" · ");
}

/** The model line for the segment inspector's MODEL section. */
export function summaryModelLine(summary) {
  const model = summary?.model;
  if (!model) return "NO RUN YET";
  const classes = Array.isArray(model.classes) && model.classes.length ? model.classes.join(", ") : "no class list";
  const params = summary.params || {};
  return [
    model.name || "unnamed weights",
    `TASK ${String(model.task || "?").toUpperCase()}`,
    classes,
    `CONF ${params.conf ?? "?"}`,
    `STRIDE ${params.stride ?? "?"}`,
    summary.device ? `ON ${String(summary.device).toUpperCase()}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}
