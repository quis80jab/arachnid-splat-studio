/**
 * Shared formatting for the OUTPUT tab and the site RUN REPORT.
 *
 * Pure: no DOM, no node builtins — the browser imports it for the inspector
 * and the report page, and `node --test` imports it to pin the markdown.
 * The markdown this renders is the handoff artifact: whatever a reader would
 * have to open the site tree to learn, it says in one page.
 */

export const VERDICT_LABEL = {
  pass: "PASS",
  fail: "FAIL",
  partial: "PARTIAL",
  "not-run": "NOT RUN",
  "no-gate": "NO GATE",
  unknown: "UNKNOWN",
};

export const STATUS_LABEL = {
  idle: "IDLE",
  ready: "READY",
  running: "RUNNING",
  done: "DONE",
  failed: "FAILED",
};

export function formatBytes(bytes) {
  // `Number(null)` is 0, so an absent value would render as a confident "0 B".
  if (bytes === null || bytes === undefined || bytes === "") return "—";
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = n / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 100 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

export function formatCount(n) {
  return Number.isFinite(Number(n)) ? Number(n).toLocaleString("en-US") : "—";
}

export function formatDuration(ms) {
  if (ms === null || ms === undefined || ms === "") return "—";
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  const seconds = n / 1000;
  if (seconds < 1) return `${Math.round(n)} ms`;
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds - m * 60);
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${String(m - h * 60).padStart(2, "0")}m`;
}

/** A metric's value as text. Fractions read as percentages; nulls stay honest. */
export function formatMetric(metric) {
  if (!metric) return "—";
  const { value, unit } = metric;
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "string") return value;
  if (!Number.isFinite(Number(value))) return String(value);
  const n = Number(value);
  if (unit === "fraction" || unit === "ratio") return `${(n * 100).toFixed(1)}%`;
  if (unit === "s") return formatDuration(n * 1000);
  if (unit === "m") return `${n.toFixed(n < 10 ? 3 : 1)} m`;
  if (unit === "px") return `${n.toFixed(2)} px`;
  if (unit === "dB") return `${n.toFixed(3)} dB`;
  if (unit === null || unit === undefined) return Number.isInteger(n) ? formatCount(n) : n.toFixed(4);
  return `${formatCount(n)} ${unit}`;
}

/** Milestone timestamp for a stage: when it finished, however that is known. */
export function stageWhen(record) {
  return record?.timings?.finishedAt || record?.sentinel?.at || null;
}

function metricLine(metric) {
  const mark = metric.ok === true ? "✓" : metric.ok === false ? "✗" : "·";
  // Parenthesised, not em-dashed: an absent value already renders as "—" and
  // "— — because…" reads like a typo.
  const reason = metric.reason ? ` (${metric.reason})` : "";
  return `${mark} ${metric.label}: ${formatMetric(metric)}${reason}`;
}

function artifactSummary(record) {
  const a = record.artifacts;
  if (!a || !a.total) return "none";
  return `${formatCount(a.total)} file${a.total === 1 ? "" : "s"} · ${formatBytes(a.totalBytes)}`;
}

/**
 * The whole site as one markdown page: a status table first, then a section
 * per stage with the gate clauses, the artifacts, and the last job.
 */
export function renderReportMarkdown(site) {
  if (!site || !Array.isArray(site.nodes)) return "# RUN REPORT\n\nNo output record.\n";
  const lines = [];
  lines.push(`# ${site.siteName || "site"} — run report`);
  lines.push("");
  lines.push(`- Site: \`${site.site}\``);
  lines.push(`- Generated: ${site.generatedAt}`);
  const statusRoll = Object.entries(site.counts || {})
    .map(([k, v]) => `${v} ${STATUS_LABEL[k] || k.toUpperCase()}`)
    .join(" · ");
  const gateRoll = Object.entries(site.gates || {})
    .map(([k, v]) => `${v} ${VERDICT_LABEL[k] || k.toUpperCase()}`)
    .join(" · ");
  lines.push(`- Stages: ${statusRoll || "none"}`);
  lines.push(`- Gates: ${gateRoll || "none"}`);
  lines.push("");
  lines.push("| # | stage | where | status | gate | finished | artifacts |");
  lines.push("| --- | --- | --- | --- | --- | --- | --- |");
  site.nodes.forEach((record, i) => {
    lines.push(
      `| ${i + 1} | ${record.label} | ${record.where || "—"} | ${STATUS_LABEL[record.status] || record.status} | ` +
        `${VERDICT_LABEL[record.gate?.verdict] || record.gate?.verdict || "—"} | ${stageWhen(record) || "—"} | ${artifactSummary(record)} |`
    );
  });
  lines.push("");

  site.nodes.forEach((record, i) => {
    lines.push(`## ${i + 1}. ${record.label} — ${STATUS_LABEL[record.status] || record.status}`);
    lines.push("");
    const gate = record.gate || {};
    lines.push(`**Gate** \`${gate.id || "none declared"}\` → **${VERDICT_LABEL[gate.verdict] || gate.verdict}**${gate.reason ? ` — ${gate.reason}` : ""}`);
    lines.push("");
    if (gate.metrics?.length) {
      for (const metric of gate.metrics) lines.push(`- ${metricLine(metric)}`);
      lines.push("");
    }
    if (record.nodeId === "train" && gate.detail?.curve?.length) {
      lines.push("| iter | gaussians | ply |");
      lines.push("| --- | --- | --- |");
      for (const point of gate.detail.curve) {
        lines.push(`| ${formatCount(point.iter)} | ${formatCount(point.gaussians)} | \`${point.path}\` |`);
      }
      lines.push("");
    }
    if (record.nodeId === "mcap-merge" && gate.detail?.topics?.length) {
      lines.push("| topic | messages |");
      lines.push("| --- | --- |");
      for (const topic of gate.detail.topics) lines.push(`| \`${topic.topic}\` | ${formatCount(topic.count)} |`);
      lines.push("");
    }
    const timing = record.timings || {};
    lines.push(
      `- Timing: ${timing.durationMs != null ? formatDuration(timing.durationMs) : "unknown"}` +
        `${timing.reason ? ` (${timing.reason})` : ""}`
    );
    lines.push(`- Sentinel: ${record.sentinel ? `\`${record.sentinel.flag}\` @ ${record.sentinel.at} (${record.sentinel.source})` : "none"}`);
    lines.push(`- Artifacts: ${artifactSummary(record)}`);
    for (const group of (record.artifacts?.groups || []).slice(0, 8)) {
      lines.push(`  - \`${group.dir}/\` · ${group.kind} · ${formatCount(group.count)} · ${formatBytes(group.bytes)}`);
    }
    if (record.job) {
      lines.push(
        `- Last job: \`${record.job.id}\` ${record.job.status}${record.job.error ? ` — ${record.job.error}` : ""}` +
          `${record.job.startedAt ? ` (started ${record.job.startedAt})` : ""}`
      );
    } else {
      lines.push("- Last job: none in this jobs directory");
    }
    if (gate.evidence?.length) lines.push(`- Looked in: ${gate.evidence.map((e) => `\`${e}\``).join(", ")}`);
    lines.push("");
  });
  return lines.join("\n");
}
