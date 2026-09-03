/**
 * OUTPUT tab + site RUN REPORT.
 *
 * The inspector used to answer "where do I check output?" with three static
 * lines of graph metadata. This module renders the real thing: the gate
 * verdict with its numbers, the artifacts with sizes and a way to open each
 * one, the growth curve a training run actually followed, and the job log —
 * tailing while the job is still running.
 *
 * Everything here reads `/api/output`; nothing invents a number the server
 * did not measure. A missing value renders as "—" with the server's reason
 * beside it.
 */
import {
  STATUS_LABEL,
  VERDICT_LABEL,
  formatBytes,
  formatCount,
  formatDuration,
  formatMetric,
  renderReportMarkdown,
  stageWhen,
} from "./output-report.js";
import { statusTone } from "./status.js";

const $ = (sel, root = document) => root.querySelector(sel);

const LIVE_POLL_MS = 900;

const surface = {
  nodeId: null,
  record: null,
  tab: "io",
  timer: null,
  onLoadPly: null,
  preview: null,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function verdictChip(verdict) {
  const chip = el("span", `verdict-chip ${verdict}`, VERDICT_LABEL[verdict] || String(verdict || "").toUpperCase());
  return chip;
}

function statusChip(status) {
  // The tone class, not the raw status: green/orange-blink/dim/red is one
  // vocabulary shared with the stage bar, the canvas node and the inspector.
  return el("span", `status-chip ${statusTone(status)}`, STATUS_LABEL[status] || String(status || "").toUpperCase());
}

// ---------------------------------------------------------------------------
// Artifact preview: PLY → the 3D viewer, image → a scrubber, JSON/log → text.
// ---------------------------------------------------------------------------

function previewHost() {
  let host = $("#output-preview");
  if (!host) {
    host = el("div", "output-preview");
    host.id = "output-preview";
    $("#output-pane").appendChild(host);
  }
  return host;
}

function setPreviewHead(host, title, note) {
  host.innerHTML = "";
  const head = el("div", "output-preview-head");
  head.append(el("strong", null, title));
  if (note) head.append(el("span", "muted", note));
  const close = el("button", "output-preview-close", "×");
  close.type = "button";
  close.onclick = () => host.remove();
  head.append(close);
  host.append(head);
  return head;
}

async function previewJson(rel) {
  const host = previewHost();
  setPreviewHead(host, rel, "JSON");
  const pre = el("pre", "output-text", "loading…");
  host.append(pre);
  try {
    const res = await fetch(`/artifacts/${rel}`);
    const text = await res.text();
    try {
      pre.textContent = JSON.stringify(JSON.parse(text), null, 2);
    } catch {
      pre.textContent = text;
    }
  } catch (error) {
    pre.textContent = `read failed: ${error.message || error}`;
  }
}

async function previewLog(rel) {
  const host = previewHost();
  setPreviewHead(host, rel, "last 400 lines");
  const pre = el("pre", "output-text", "loading…");
  host.append(pre);
  try {
    const res = await fetch(`/artifacts/${rel}`);
    const text = await res.text();
    const lines = text.split("\n");
    pre.textContent = lines.slice(-400).join("\n");
    pre.scrollTop = pre.scrollHeight;
  } catch (error) {
    pre.textContent = `read failed: ${error.message || error}`;
  }
}

/** Every image artifact in the same directory becomes one scrubbable strip. */
function previewImage(rel, siblings) {
  const host = previewHost();
  const list = siblings.length ? siblings : [rel];
  const start = Math.max(0, list.indexOf(rel));
  const head = setPreviewHead(host, rel, `${list.length} frame${list.length === 1 ? "" : "s"}`);
  const img = el("img", "output-image");
  img.alt = rel;
  img.src = `/artifacts/${rel}`;
  const scrub = el("input", "output-scrub");
  scrub.type = "range";
  scrub.min = "0";
  scrub.max = String(Math.max(0, list.length - 1));
  scrub.value = String(start);
  scrub.disabled = list.length < 2;
  const caption = el("div", "output-preview-caption mono", rel);
  scrub.oninput = () => {
    const next = list[Number(scrub.value)] || rel;
    img.src = `/artifacts/${next}`;
    img.alt = next;
    caption.textContent = next;
    head.querySelector("strong").textContent = next;
  };
  host.append(img, scrub, caption);
}

function openArtifact(entry, record) {
  const rel = entry.path;
  if (entry.kind === "ply") {
    const host = previewHost();
    setPreviewHead(host, rel, "loaded into the ARTIFACT VIEWER above");
    surface.onLoadPly?.(`/artifacts/${rel}`);
    return;
  }
  if (entry.kind === "image") {
    const dir = rel.includes("/") ? rel.slice(0, rel.lastIndexOf("/")) : "";
    const siblings = record.artifacts.files
      .filter((f) => f.kind === "image" && (f.path.includes("/") ? f.path.slice(0, f.path.lastIndexOf("/")) : "") === dir)
      .map((f) => f.path)
      .sort();
    previewImage(rel, siblings);
    return;
  }
  if (entry.kind === "json") return previewJson(rel);
  if (entry.kind === "log") return previewLog(rel);
  const host = previewHost();
  setPreviewHead(host, rel, `${entry.kind} · ${formatBytes(entry.bytes)}`);
  const link = el("a", "output-plain-link", "open in a new tab");
  link.href = `/artifacts/${rel}`;
  link.target = "_blank";
  host.append(link);
}

// ---------------------------------------------------------------------------
// Stage detail blocks
// ---------------------------------------------------------------------------

/** iter → gaussians as a small inline chart. No library, no axes to mislead. */
function growthChart(curve) {
  const wrap = el("div", "output-chart");
  const width = 300;
  const height = 92;
  const pad = { l: 4, r: 4, t: 8, b: 14 };
  const maxIter = Math.max(...curve.map((p) => p.iter));
  const maxG = Math.max(...curve.map((p) => p.gaussians));
  const x = (v) => pad.l + (v / maxIter) * (width - pad.l - pad.r);
  const y = (v) => height - pad.b - (v / maxG) * (height - pad.t - pad.b);
  const points = curve.map((p) => `${x(p.iter).toFixed(1)},${y(p.gaussians).toFixed(1)}`);
  const svg = `
    <svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img"
         aria-label="gaussian count against training iteration">
      <polyline class="chart-line" points="${points.join(" ")}" />
      ${curve
        .map(
          (p) =>
            `<circle class="chart-dot" cx="${x(p.iter).toFixed(1)}" cy="${y(p.gaussians).toFixed(1)}" r="2">` +
            `<title>iter ${formatCount(p.iter)} · ${formatCount(p.gaussians)} gaussians</title></circle>`
        )
        .join("")}
    </svg>`;
  wrap.innerHTML = svg;
  const scale = el("div", "output-chart-scale mono");
  scale.append(
    el("span", null, `iter ${formatCount(curve[0].iter)} → ${formatCount(maxIter)}`),
    el("span", null, `${formatCount(curve[0].gaussians)} → ${formatCount(curve.at(-1).gaussians)} gaussians`)
  );
  const block = el("div", "output-block");
  block.append(el("div", "output-block-label", "GROWTH"), wrap, scale);
  return block;
}

function table(headers, rows, className = "") {
  const t = el("table", `output-table ${className}`.trim());
  const thead = el("thead");
  const hr = el("tr");
  for (const h of headers) hr.append(el("th", null, h));
  thead.append(hr);
  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    for (const cell of row) {
      const td = el("td");
      if (cell instanceof Node) td.append(cell);
      else td.textContent = cell == null ? "—" : String(cell);
      tr.append(td);
    }
    tbody.append(tr);
  }
  t.append(thead, tbody);
  return t;
}

function stageDetail(record) {
  const blocks = [];
  const detail = record.gate?.detail || null;
  if (record.nodeId === "train" && detail?.curve?.length > 1) {
    blocks.push(growthChart(detail.curve));
  }
  if (record.nodeId === "train" && detail?.checkpoints?.length) {
    const rows = detail.checkpoints.map((c) => [
      c.iter == null ? "—" : formatCount(c.iter),
      c.gaussians == null ? "—" : formatCount(c.gaussians),
      formatBytes(c.bytes),
      c.path,
    ]);
    const block = el("div", "output-block");
    block.append(el("div", "output-block-label", "CHECKPOINTS"), table(["ITER", "GAUSSIANS", "SIZE", "PLY"], rows));
    blocks.push(block);
  }
  if (record.nodeId === "train" && detail?.log?.completions?.length) {
    const rows = detail.log.completions.map((c, i) => [
      `run ${i + 1}`,
      formatDuration(c.seconds * 1000),
      c.itersPerSecond == null ? "—" : `${c.itersPerSecond} it/s`,
    ]);
    const block = el("div", "output-block");
    block.append(el("div", "output-block-label", `TRAINER LOG · ${detail.log.file || "none"}`), table(["RUN", "WALL", "RATE"], rows));
    if (detail.log.errors?.length) {
      const pre = el("pre", "output-text small", detail.log.errors.join("\n"));
      block.append(pre);
    }
    blocks.push(block);
  }
  if (record.nodeId === "depth" && detail?.validity) {
    const v = detail.validity;
    const rows = v.samples.map((s) => [
      s.name,
      s.error ? s.error : `${(s.validFraction * 100).toFixed(1)}%`,
      s.confPassFraction == null ? "—" : `${(s.confPassFraction * 100).toFixed(1)}%`,
      s.maxMm == null ? "—" : `${formatCount(s.maxMm)} mm`,
    ]);
    const block = el("div", "output-block");
    block.append(
      el("div", "output-block-label", `VALIDITY · ${v.sampled} of ${v.of} frames · 1/${v.pixelStride} pixels`),
      table(["FRAME", "VALID DEPTH", `CONF ≥ ${v.confGate}`, "MAX"], rows)
    );
    blocks.push(block);
  }
  if (record.nodeId === "mcap-merge" && detail?.topics?.length) {
    const block = el("div", "output-block");
    block.append(
      el("div", "output-block-label", "TOPICS"),
      table(["TOPIC", "MESSAGES"], detail.topics.map((t) => [t.topic, formatCount(t.count)]))
    );
    blocks.push(block);
  }
  if (record.nodeId === "segment" && detail?.classes?.length) {
    const block = el("div", "output-block");
    block.append(
      el("div", "output-block-label", "CLASSES"),
      table(["CLASS", "COUNT"], detail.classes.map((c) => [c.name, formatCount(c.count)]))
    );
    blocks.push(block);
  }
  return blocks;
}

// ---------------------------------------------------------------------------
// The tab itself
// ---------------------------------------------------------------------------

function renderRecord(record) {
  const host = $("#output-pane");
  const keptPreview = $("#output-preview");
  host.innerHTML = "";
  surface.record = record;

  const head = el("div", "output-head");
  head.append(statusChip(record.status));
  head.append(el("span", "mono muted", record.where || "—"));
  const when = stageWhen(record);
  head.append(el("span", "mono muted", when ? when.replace("T", " ").replace(/\..*/, "Z") : "never run here"));
  head.append(
    el(
      "span",
      "mono muted",
      record.timings?.durationMs != null ? formatDuration(record.timings.durationMs) : "duration unknown"
    )
  );
  host.append(head);

  const gate = record.gate || { verdict: "unknown", metrics: [] };
  const banner = el("div", `output-gate ${gate.verdict}`);
  const gateHead = el("div", "output-gate-head");
  gateHead.append(verdictChip(gate.verdict));
  gateHead.append(el("span", "output-gate-id mono", gate.id || "no gate declared"));
  banner.append(gateHead);
  if (gate.reason) banner.append(el("div", "output-gate-reason", gate.reason));
  if (gate.metrics?.length) {
    const list = el("div", "output-metrics");
    for (const m of gate.metrics) {
      const row = el("div", `output-metric ${m.ok === true ? "ok" : m.ok === false ? "bad" : ""}`.trim());
      row.append(el("span", "metric-mark", m.ok === true ? "✓" : m.ok === false ? "✗" : "·"));
      row.append(el("span", "metric-label", m.label));
      row.append(el("span", "metric-value mono", formatMetric(m)));
      if (m.reason) row.append(el("span", "metric-reason", m.reason));
      list.append(row);
    }
    banner.append(list);
  }
  host.append(banner);

  if (record.timings?.reason) {
    host.append(el("div", "output-note mono", `TIMING · ${record.timings.reason}`));
  }
  if (record.sentinel) {
    host.append(
      el("div", "output-note mono", `SENTINEL · ${record.sentinel.flag} @ ${record.sentinel.at} (${record.sentinel.source})`)
    );
  }

  for (const block of stageDetail(record)) host.append(block);

  // Artifacts
  const artifacts = record.artifacts || { files: [], groups: [], total: 0, totalBytes: 0 };
  const artBlock = el("div", "output-block");
  artBlock.append(
    el(
      "div",
      "output-block-label",
      `ARTIFACTS · ${formatCount(artifacts.total)} file${artifacts.total === 1 ? "" : "s"} · ${formatBytes(artifacts.totalBytes)}`
    )
  );
  if (!artifacts.total) {
    artBlock.append(el("div", "muted mono", "nothing on disk matches this stage's post bindings"));
  } else {
    if (artifacts.groups.length > 1) {
      artBlock.append(
        table(
          ["WHERE", "KIND", "FILES", "SIZE"],
          artifacts.groups.map((g) => [`${g.dir}/`, g.kind, formatCount(g.count), formatBytes(g.bytes)]),
          "groups"
        )
      );
    }
    const rows = artifacts.files.map((entry) => {
      const link = el("button", "output-art-link", entry.path);
      link.type = "button";
      link.onclick = () => openArtifact(entry, record);
      return [link, entry.kind, formatBytes(entry.bytes), entry.mtime.replace("T", " ").replace(/\..*/, "Z")];
    });
    artBlock.append(table(["FILE", "KIND", "SIZE", "MODIFIED"], rows));
    if (artifacts.truncated) {
      artBlock.append(
        el("div", "muted mono", `newest ${artifacts.files.length} shown of ${formatCount(artifacts.total)}`)
      );
    }
  }
  host.append(artBlock);

  // Job log
  const jobBlock = el("div", "output-block");
  if (record.job) {
    const live = /running|queued/.test(record.job.status || "");
    jobBlock.append(
      el(
        "div",
        "output-block-label",
        `JOB ${record.job.id} · ${String(record.job.status).toUpperCase()}${live ? " · TAILING" : ""}` +
          `${record.job.logPath ? ` · ${record.job.logPath}` : ""}`
      )
    );
    if (record.job.error) jobBlock.append(el("div", "output-gate-reason bad", record.job.error));
    const pre = el("pre", "output-text job-log", (record.job.tail || []).join("\n") || "(log is empty)");
    jobBlock.append(pre);
    requestAnimationFrame(() => {
      pre.scrollTop = pre.scrollHeight;
    });
  } else {
    jobBlock.append(el("div", "output-block-label", "JOB"));
    jobBlock.append(
      el("div", "muted mono", "no job for this stage in this jobs directory — the artifacts came from elsewhere")
    );
  }
  host.append(jobBlock);

  if (keptPreview) host.append(keptPreview);
}

async function loadRecord(nodeId) {
  const host = $("#output-pane");
  if (!host) return;
  const res = await fetch(`/api/output/${encodeURIComponent(nodeId)}`);
  const record = await res.json();
  if (!res.ok) throw new Error(record.error || `HTTP ${res.status}`);
  if (surface.nodeId !== nodeId) return;
  renderRecord(record);
  scheduleLive(record);
}

function scheduleLive(record) {
  clearTimeout(surface.timer);
  const live = record?.job && /running|queued/.test(record.job.status || "");
  if (!live || surface.tab !== "output") return;
  surface.timer = setTimeout(() => {
    loadRecord(surface.nodeId).catch(() => {});
  }, LIVE_POLL_MS);
}

function showTab(tab) {
  surface.tab = tab;
  const io = $("#io-pane");
  const out = $("#output-pane");
  if (!io || !out) return;
  io.hidden = tab !== "io";
  out.hidden = tab !== "output";
  $("#tab-io")?.classList.toggle("active", tab === "io");
  $("#tab-output")?.classList.toggle("active", tab === "output");
  if (tab === "output" && surface.nodeId) {
    out.innerHTML = `<div class="muted mono">READING ${surface.nodeId.toUpperCase()} OUTPUT…</div>`;
    loadRecord(surface.nodeId).catch((error) => {
      out.innerHTML = "";
      out.append(el("div", "output-gate-reason bad", `output read failed: ${error.message || error}`));
    });
  } else {
    clearTimeout(surface.timer);
  }
}

// ---------------------------------------------------------------------------
// Site RUN REPORT
// ---------------------------------------------------------------------------

function reportRow(record, index) {
  const tr = el("tr");
  tr.append(el("td", "mono", String(index + 1)));
  const nameCell = el("td");
  const name = el("button", "output-art-link", record.label);
  name.type = "button";
  name.onclick = () => {
    closeReport();
    surface.onSelectNode?.(record.nodeId);
  };
  nameCell.append(name);
  tr.append(nameCell);
  tr.append(el("td", "mono", record.where || "—"));
  const status = el("td");
  status.append(statusChip(record.status));
  tr.append(status);
  const gate = el("td");
  gate.append(verdictChip(record.gate?.verdict));
  gate.append(el("div", "report-gate-id mono", record.gate?.id || "no gate"));
  tr.append(gate);
  const numbers = el("td", "report-numbers");
  for (const m of (record.gate?.metrics || []).filter((m) => m.value !== null && m.value !== undefined).slice(0, 4)) {
    numbers.append(el("div", null, `${m.label}: ${formatMetric(m)}`));
  }
  if (!numbers.childElementCount) numbers.append(el("div", "muted", "no numbers on disk"));
  tr.append(numbers);
  tr.append(
    el("td", "mono", record.timings?.durationMs != null ? formatDuration(record.timings.durationMs) : "—")
  );
  tr.append(
    el(
      "td",
      "mono",
      record.artifacts?.total
        ? `${formatCount(record.artifacts.total)} · ${formatBytes(record.artifacts.totalBytes)}`
        : "—"
    )
  );
  return tr;
}

async function openReport() {
  const overlay = $("#report-overlay");
  const body = $("#report-body");
  if (!overlay || !body) return;
  overlay.hidden = false;
  body.innerHTML = `<div class="muted mono">READING EVERY STAGE…</div>`;
  let site;
  try {
    const res = await fetch("/api/output");
    site = await res.json();
    if (!res.ok) throw new Error(site.error || `HTTP ${res.status}`);
  } catch (error) {
    body.innerHTML = "";
    body.append(el("div", "output-gate-reason bad", `report failed: ${error.message || error}`));
    return;
  }
  surface.report = site;
  body.innerHTML = "";
  const head = el("div", "report-head");
  head.append(el("h2", null, `${site.siteName} — RUN REPORT`));
  head.append(el("div", "mono muted", site.site));
  const roll = el("div", "report-roll mono");
  for (const [status, count] of Object.entries(site.counts || {})) {
    const chip = statusChip(status);
    chip.textContent = `${count} ${STATUS_LABEL[status] || status}`;
    roll.append(chip);
  }
  for (const [verdict, count] of Object.entries(site.gates || {})) {
    const chip = verdictChip(verdict);
    chip.textContent = `${count} ${VERDICT_LABEL[verdict] || verdict}`;
    roll.append(chip);
  }
  head.append(roll);
  head.append(el("div", "mono muted", `generated ${site.generatedAt}`));
  body.append(head);

  const t = el("table", "output-table report-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of ["#", "STAGE", "WHERE", "STATUS", "GATE", "NUMBERS", "DURATION", "ARTIFACTS"]) hr.append(el("th", null, h));
  thead.append(hr);
  const tbody = el("tbody");
  site.nodes.forEach((record, i) => tbody.append(reportRow(record, i)));
  t.append(thead, tbody);
  body.append(t);
}

function closeReport() {
  const overlay = $("#report-overlay");
  if (overlay) overlay.hidden = true;
}

async function copyReportMarkdown(button) {
  if (!surface.report) return;
  const markdown = renderReportMarkdown(surface.report);
  const original = button.textContent;
  try {
    await navigator.clipboard.writeText(markdown);
    button.textContent = "COPIED";
  } catch {
    // Clipboard permission is not a reason to lose the report: show the text
    // so it can be selected by hand.
    const body = $("#report-body");
    const pre = el("pre", "output-text report-markdown", markdown);
    body.prepend(pre);
    pre.focus?.();
    button.textContent = "SELECT ABOVE";
  }
  setTimeout(() => {
    button.textContent = original;
  }, 1600);
}

/**
 * Wire the tabs, the REPORT button, and the overlay. `onLoadPly` hands a PLY
 * to the studio's own viewer; `onSelectNode` lets the report jump to a stage.
 */
export function mountOutputSurface({ onLoadPly, onSelectNode } = {}) {
  surface.onLoadPly = onLoadPly || null;
  surface.onSelectNode = onSelectNode || null;
  $("#tab-io")?.addEventListener("click", () => showTab("io"));
  $("#tab-output")?.addEventListener("click", () => showTab("output"));
  $("#report-btn")?.addEventListener("click", () => openReport());
  $("#report-close")?.addEventListener("click", closeReport);
  $("#report-copy")?.addEventListener("click", (event) => copyReportMarkdown(event.currentTarget));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("#report-overlay")?.hidden) closeReport();
  });
  return {
    /** The inspector moved to a node: reload the tab if it is the visible one. */
    select(nodeId) {
      surface.nodeId = nodeId;
      clearTimeout(surface.timer);
      $("#output-preview")?.remove();
      if (surface.tab === "output") showTab("output");
    },
    /** A run finished — refresh whatever the tab is showing. */
    refresh() {
      if (surface.tab === "output" && surface.nodeId) {
        loadRecord(surface.nodeId).catch(() => {});
      }
    },
    /** A run started: show the tab and start tailing its log. */
    follow(nodeId) {
      surface.nodeId = nodeId;
      showTab("output");
    },
    openReport,
  };
}
