/** Pure render helpers for the MODELS panel. No DOM, so they are testable. */

export function formatModelBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "?";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/**
 * The probe column. Four honest states and no fifth: a model is drivable,
 * refused with a reason, unreadable, or has never been probed.
 */
export function probeState(probe) {
  if (!probe) return { tone: "unprobed", label: "UNPROBED", detail: "press PROBE to load it once" };
  if (probe.supported) {
    return {
      tone: "ok",
      label: `${String(probe.task || "model").toUpperCase()} · ${probe.framework || "?"}`,
      detail: classSummary(probe),
    };
  }
  if (probe.ok) return { tone: "unsupported", label: "UNSUPPORTED", detail: probe.reason || "no reason given" };
  return { tone: "failed", label: "PROBE FAILED", detail: probe.reason || "no reason given" };
}

export function classSummary(probe) {
  const classes = Array.isArray(probe?.classes) ? probe.classes : null;
  if (!classes?.length) {
    return probe?.nclasses ? `${probe.nclasses} classes` : "no class list";
  }
  if (classes.length <= 4) return classes.join(", ");
  return `${classes.slice(0, 4).join(", ")} +${classes.length - 4}`;
}

/** The selected model's card, as label/value rows. */
export function modelCardFields(model) {
  if (!model) return [["MODEL", "none selected"]];
  const probe = model.probe;
  const rows = [
    ["ID", model.id],
    ["SOURCE", `${model.sourceLabel || model.source} · ${model.rel}`],
    ["SIZE", formatModelBytes(model.bytes)],
  ];
  if (probe?.framework) rows.push(["FRAMEWORK", probe.framework]);
  if (probe?.task) rows.push(["TASK", probe.task]);
  if (probe?.classes?.length) rows.push(["CLASSES", `${probe.classes.length} · ${probe.classes.join(", ")}`]);
  if (probe?.imgsz) rows.push(["IMGSZ", String(probe.imgsz)]);
  if (probe?.architecture) rows.push(["ARCH", probe.architecture]);
  if (probe && !probe.supported) rows.push(["REFUSED", probe.reason || "no reason given"]);
  if (!probe) rows.push(["PROBE", "not taken — this card shows only what the file system knows"]);
  if (model.provenance?.sha256) rows.push(["SHA256", model.provenance.sha256.slice(0, 16)]);
  if (model.provenance?.sourcePath) rows.push(["IMPORTED FROM", model.provenance.sourcePath]);
  return rows;
}

/** Runtime line for the panel and the segment inspector. */
export function runtimeLine(runtime) {
  if (!runtime) return "RUNNER UNKNOWN";
  const parts = [
    runtime.pythonExists ? `PYTHON ${runtime.python}` : `NO PYTHON AT ${runtime.python}`,
    runtime.toolExists ? "segment_run.py READY" : `NO segment_run.py AT ${runtime.tool}`,
  ];
  return parts.join(" · ");
}

export function sortModels(models = []) {
  const rank = { local: 0, gdrive: 1, site: 2 };
  return [...models].sort((a, b) => {
    const bySource = (rank[a.source] ?? 9) - (rank[b.source] ?? 9);
    if (bySource) return bySource;
    return String(a.rel).localeCompare(String(b.rel));
  });
}
