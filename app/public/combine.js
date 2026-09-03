/**
 * COMBINE tray — the surface where a user deliberately assembles one MCAP
 * out of feeds that may come from different takes, sources, and days.
 *
 * USE TAKE binds what the take engine already decided belongs together.
 * COMBINE is the escape hatch take-groups.mjs designs for ("under-merge is
 * the designed failure mode — the user can multi-select"): five named slots,
 * a per-row "→ slot" control on every browsed item from every provider, and
 * a visible verdict on whether the slots actually share a clock.
 *
 * Nothing here invents identity. The verdict reports what the evidence says
 * — a shared take id from the grouping engine, overlapping SRT wall clocks,
 * or NO OVERLAP — and a no-overlap assembly is allowed but recorded as
 * `forced: true` in the graph provenance so it stays recoverable.
 *
 * The top half of this file is pure and node-testable; the browser UI below
 * only touches `document` inside function bodies.
 */
import { parseSrtMetadata } from "./srt-metadata.js";
import { normalizeVideos, roleFromTakeRole } from "./videos.js";

// ---------------------------------------------------------------------------
// Slot model (pure)
// ---------------------------------------------------------------------------

/** Same 8 s window the take engine uses to call two clocks one start. */
export const COMBINE_START_SLOP_MS = 8_000;

export const COMBINE_SLOTS = [
  {
    id: "color1",
    label: "COLOR 1",
    hint: "XT2 / RGB",
    param: "color",
    roles: ["xt2", "color", "video"],
  },
  {
    id: "color2",
    label: "COLOR 2",
    hint: "Z30 / ZOOM",
    param: "z30",
    roles: ["z30"],
  },
  {
    id: "thermal",
    label: "THERMAL",
    hint: "LWIR",
    param: "thermal",
    roles: ["thermal"],
  },
  {
    id: "pose",
    label: "POSE",
    hint: "SRT · RECONSTRUCTION · BOTH",
    param: "metadata",
    roles: ["srt", "metadata"],
  },
  {
    id: "capture",
    label: "CAPTURE",
    hint: "BAG / MCAP / THERMAL.BIN — provenance only",
    param: null,
    optional: true,
    roles: ["bag", "mcap", "thermal-bin", "imu", "pose-jsonl", "arkit"],
  },
];

export const POSE_MODES = ["srt", "reconstruction", "both"];

const SLOT_BY_ID = new Map(COMBINE_SLOTS.map((slot) => [slot.id, slot]));

/** Role → slot id, using the take engine's own role vocabulary. */
export function slotForRole(role) {
  const key = String(role || "").toLowerCase();
  if (!key) return null;
  // `pose` as a ROLE is scan.pose.jsonl, a capture sidecar — not the POSE
  // slot, which holds the SRT. Keep them apart before the table lookup.
  if (key === "pose" || key === "arkit" || key === "imu") return "capture";
  for (const slot of COMBINE_SLOTS) {
    if (slot.roles.includes(key)) return slot.id;
  }
  if (key === "meta") return "capture";
  return null;
}

export function createCombineModel() {
  return {
    slots: { color1: null, color2: null, thermal: null, pose: null, capture: null },
    poseMode: "srt",
    reconstruction: "",
    forced: false,
  };
}

/**
 * Auto-fill from a set of take members (or any multi-selection). First of a
 * role wins the slot; a second claimant is a visible conflict, never a
 * silent overwrite. Slots already filled are left alone unless `replace`.
 */
export function autoFillSlots(members, model = createCombineModel(), { replace = false } = {}) {
  const fills = {};
  const conflicts = [];
  const skipped = [];
  for (const member of members || []) {
    if (!member) continue;
    const slotId = slotForRole(member.role);
    if (!slotId) {
      skipped.push({ member, reason: `no slot for role ${member.role || "unknown"}` });
      continue;
    }
    const occupied = fills[slotId] || (!replace && model.slots[slotId]) || null;
    if (occupied) {
      conflicts.push({ member, slotId, held: occupied.name || occupied.relativePath || null });
      continue;
    }
    fills[slotId] = member;
  }
  return { fills, conflicts, skipped };
}

/** Filled slots as a flat list, in slot order. */
export function slotEntries(model) {
  return COMBINE_SLOTS
    .map((slot) => (model.slots[slot.id] ? { ...model.slots[slot.id], slotId: slot.id } : null))
    .filter(Boolean);
}

function spanOf(entry) {
  const start = entry.startMs;
  if (start == null) return null;
  const end = entry.endMs != null ? entry.endMs
    : entry.durationS != null ? start + entry.durationS * 1000
    : start;
  return { start, end: Math.max(start, end) };
}

/**
 * Do these slots belong to one recording?
 *
 * `same-take`     — the grouping engine already merged them, or every strong
 *                   clock starts inside one slop window.
 * `overlapping`   — the recorded intervals intersect but nothing confirms one
 *                   take.
 * `no-overlap`    — the intervals are disjoint. Assembly is still allowed and
 *                   is recorded as user-forced.
 * `unverified`    — fewer than two slots carry a real clock or a take id.
 * `single`        — one slot filled; there is nothing to cross-check.
 */
export function overlapVerdict(entries, { startSlopMs = COMBINE_START_SLOP_MS } = {}) {
  const filled = (entries || []).filter(Boolean);
  const unclocked = filled.filter((entry) => entry.startMs == null || entry.weakTime).map((entry) => entry.slotId);
  if (filled.length === 0) return { verdict: "empty", evidence: [], detail: "no slots filled", unclocked: [] };
  if (filled.length === 1) {
    return { verdict: "single", evidence: [], detail: `only ${filled[0].slotId} is filled`, unclocked };
  }

  const groupIds = filled.map((entry) => entry.groupId || null);
  if (groupIds.every(Boolean) && new Set(groupIds).size === 1) {
    return {
      verdict: "same-take",
      evidence: [`take:${groupIds[0]}`],
      detail: `all ${filled.length} slots carry take ${groupIds[0]}`,
      unclocked,
    };
  }

  const strong = filled.filter((entry) => entry.startMs != null && !entry.weakTime);
  if (strong.length < 2) {
    return {
      verdict: "unverified",
      evidence: [],
      detail: strong.length
        ? `only ${strong[0].slotId} carries a recorded clock — nothing to compare it to`
        : "no slot carries a recorded clock",
      unclocked,
    };
  }

  const spans = strong.map((entry) => ({ slotId: entry.slotId, name: entry.name, ...spanOf(entry) }));
  let worstGapMs = 0;
  let worstPair = null;
  let maxStartDeltaMs = 0;
  for (let i = 0; i < spans.length; i += 1) {
    for (let j = i + 1; j < spans.length; j += 1) {
      const a = spans[i];
      const b = spans[j];
      maxStartDeltaMs = Math.max(maxStartDeltaMs, Math.abs(a.start - b.start));
      const gap = Math.max(a.start, b.start) - Math.min(a.end, b.end);
      if (gap > worstGapMs) {
        worstGapMs = gap;
        worstPair = [a, b];
      }
    }
  }

  if (worstGapMs > 0) {
    return {
      verdict: "no-overlap",
      evidence: [`gap=${Math.round(worstGapMs / 1000)}s`],
      detail: worstPair
        ? `${worstPair[0].slotId} and ${worstPair[1].slotId} are ${Math.round(worstGapMs / 1000)} s apart — they are not one recording`
        : `slots are ${Math.round(worstGapMs / 1000)} s apart`,
      gapMs: worstGapMs,
      unclocked,
    };
  }

  if (maxStartDeltaMs <= startSlopMs) {
    return {
      verdict: "same-take",
      evidence: [`Δt=${Math.round(maxStartDeltaMs)}ms`],
      detail: `${strong.length} recorded clocks start within ${Math.round(maxStartDeltaMs)} ms`,
      unclocked,
    };
  }

  return {
    verdict: "overlapping",
    evidence: [`Δstart=${Math.round(maxStartDeltaMs / 1000)}s`],
    detail: `intervals intersect but starts differ by ${Math.round(maxStartDeltaMs / 1000)} s`,
    unclocked,
  };
}

/**
 * A stable id for THIS assembly. The tray writes it onto every input it
 * binds and onto `params.group`, so `resolveAssembleInputs` scopes to the
 * user's assembly instead of refusing a graph that spans several takes.
 */
export function combineGroupId(paths) {
  const key = [...(paths || [])].map(String).sort().join("\n");
  if (!key) return null;
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < key.length; i += 1) {
    const c = key.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i + 1), 0x85ebca6b) >>> 0;
  }
  return `cb_${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}

export function modelGroupId(model) {
  return combineGroupId(slotEntries(model).map((entry) => entry.relativePath).filter(Boolean));
}

/**
 * The tray's three video slots as rows of the node's `videos` list — the ONE
 * schema mcap-merge reads (lib/videos.mjs). The tray is a five-slot escape
 * hatch, the list is N-wide; this is where the narrower surface writes into
 * the wider model, and `slotsFromVideos` is the way back.
 */
export function videosFromSlots(model) {
  const rows = [];
  for (const [slotId, role] of [["color1", "rgb"], ["color2", "z30"], ["thermal", "thermal"]]) {
    const entry = model.slots[slotId];
    if (!entry?.relativePath) continue;
    rows.push({
      path: entry.relativePath,
      // The take engine's word when it has one, the slot's meaning otherwise.
      role: roleFromTakeRole(entry.role) === "unknown" ? role : roleFromTakeRole(entry.role),
      label: entry.name || entry.relativePath,
      provider: entry.provider || null,
      sourceId: entry.sourceId || null,
      groupId: entry.groupId || null,
      bytes: entry.bytes ?? null,
      startMs: entry.startMs ?? null,
      endMs: entry.endMs ?? null,
      weakTime: entry.weakTime ?? null,
      timeSource: entry.timeSource || null,
      durationS: entry.durationS ?? null,
    });
  }
  return normalizeVideos(rows);
}

/**
 * A `videos` list back into tray slots. The first rgb and the first z30 take
 * COLOR 1 and COLOR 2, thermal takes THERMAL, and anything past that is
 * reported as overflow rather than dropped — the tray cannot show a fourth
 * camera, and pretending it does not exist would be the lie.
 */
export function slotsFromVideos(videos, model = createCombineModel()) {
  const overflow = [];
  for (const row of normalizeVideos(videos)) {
    const slotId = row.role === "thermal" ? "thermal"
      : row.role === "z30" && !model.slots.color2 ? "color2"
      : row.role === "rgb" && !model.slots.color1 ? "color1"
      : !model.slots.color1 ? "color1"
      : !model.slots.color2 ? "color2"
      : null;
    if (!slotId || model.slots[slotId]) {
      overflow.push(row);
      continue;
    }
    model.slots[slotId] = {
      name: row.label,
      provider: row.provider || null,
      sourceId: row.sourceId || null,
      relativePath: row.path,
      bytes: row.bytes ?? null,
      role: row.role === "rgb" ? "xt2" : row.role,
      roleSource: row.roleSource || "videos-list",
      groupId: row.groupId || null,
      startMs: row.startMs ?? null,
      endMs: row.endMs ?? null,
      weakTime: row.weakTime ?? null,
      timeSource: row.timeSource || null,
      durationS: row.durationS ?? null,
      detail: null,
    };
  }
  return { model, overflow };
}

/**
 * Slots → mcap-merge params. The videos go as the ordered list; a cleared
 * slot simply is not in it, which is what "clearing a slot clears the param"
 * has to mean for a runner that treats an absent row as "not in this take".
 */
export function slotParams(model) {
  const group = modelGroupId(model);
  return {
    videos: videosFromSlots(model),
    // The SRT stays bound whatever the pose chips say: it is also the take's
    // wall clock (`t0_source: srt-recorded-at`), not only a pose source.
    metadata: model.slots.pose?.relativePath || "",
    poseSource: POSE_MODES.includes(model.poseMode) ? model.poseMode : "srt",
    reconstruction: model.reconstruction || "",
    group: group || "",
  };
}

/** graph.inputs entries for the filled slots, stamped with the assembly id. */
export function combineInputs(model, groupId = modelGroupId(model)) {
  return slotEntries(model)
    .filter((entry) => entry.relativePath)
    .map((entry) => ({
      provider: entry.provider || null,
      sourceId: entry.sourceId || null,
      relativePath: entry.relativePath,
      bytes: entry.bytes ?? null,
      camera: entry.role || null,
      role: entry.role || null,
      roleSource: entry.roleSource || "filename",
      groupId,
      originGroupId: entry.groupId || null,
      groupKind: "combine",
      combineSlot: entry.slotId,
      boundNode: "mcap-merge",
      importedAt: entry.importedAt || null,
    }));
}

/** Replace-by-path merge, the same contract USE TAKE uses. */
export function mergeInputs(existing, bound) {
  const paths = new Set((bound || []).map((entry) => entry.relativePath));
  return [...(existing || []).filter((entry) => !paths.has(entry.relativePath)), ...(bound || [])];
}

/**
 * Clearing a slot drops its param AND its graph.inputs row — leaving the row
 * behind would let the runner rediscover the file by role and quietly
 * reassemble what the user just removed. A row another slot or another node's
 * params still name is kept.
 */
export function inputsAfterClear(existing, relativePath, { keepPaths = [] } = {}) {
  if (!relativePath) return [...(existing || [])];
  const keep = new Set(keepPaths);
  return (existing || []).filter((entry) => {
    if (entry.relativePath !== relativePath) return true;
    if (keep.has(relativePath)) return true;
    return entry.combineSlot == null && entry.groupKind !== "combine";
  });
}

/** Can this be assembled, and what should the user be told first. */
export function combineReadiness(model, verdict = null) {
  const blocking = [];
  const warnings = [];
  const hasVideo = Boolean(model.slots.color1 || model.slots.color2 || model.slots.thermal);
  if (!hasVideo) blocking.push("no video in COLOR 1, COLOR 2, or THERMAL — mcap-merge assembles from video");
  const mode = POSE_MODES.includes(model.poseMode) ? model.poseMode : "srt";
  if ((mode === "srt" || mode === "both") && !model.slots.pose) {
    blocking.push("POSE asks for SRT but the POSE slot is empty");
  }
  if ((mode === "reconstruction" || mode === "both") && !model.reconstruction) {
    warnings.push("RECONSTRUCTION is blank — the assembler falls back to this site's own sparse_geo, or refuses");
  }
  if (model.slots.color2 && !model.slots.color1) {
    warnings.push("COLOR 2 is filled with COLOR 1 empty — the zoom clip becomes the primary colour stream");
  }
  if (model.slots.capture) {
    warnings.push("CAPTURE rides in provenance only — mcap-merge does not transcode bag/ATH1 yet");
  }
  if (verdict?.verdict === "no-overlap") {
    warnings.push(`NO OVERLAP · ${verdict.detail} — assembling anyway is recorded as user-forced`);
  }
  if (verdict?.verdict === "unverified") {
    warnings.push(`clock unverified · ${verdict.detail}`);
  }
  return { ok: blocking.length === 0, blocking, warnings };
}

/** What went into the assembly, in the graph, by name — never raw guesses. */
export function combineProvenance(model, verdict, groupId = modelGroupId(model)) {
  return {
    version: 1,
    groupId,
    poseSource: POSE_MODES.includes(model.poseMode) ? model.poseMode : "srt",
    reconstruction: model.reconstruction || null,
    verdict: verdict?.verdict || "empty",
    verdictDetail: verdict?.detail || null,
    verdictEvidence: verdict?.evidence || [],
    // A no-overlap assembly is a decision, not an accident: it is stamped
    // here so a later reader knows a human overrode the clock evidence.
    forced: verdict?.verdict === "no-overlap",
    forcedAt: verdict?.verdict === "no-overlap" ? new Date().toISOString() : null,
    slots: slotEntries(model).map((entry) => ({
      slot: entry.slotId,
      name: entry.name,
      provider: entry.provider || null,
      sourceId: entry.sourceId || null,
      relativePath: entry.relativePath,
      role: entry.role || null,
      roleSource: entry.roleSource || null,
      originGroupId: entry.groupId || null,
      startMs: entry.startMs ?? null,
      endMs: entry.endMs ?? null,
      timeSource: entry.timeSource || null,
      detail: entry.detail || null,
    })),
  };
}

/** Rebuild the tray model from a saved graph.combine block. */
export function restoreModel(saved) {
  const model = createCombineModel();
  if (!saved || !Array.isArray(saved.slots)) return model;
  model.poseMode = POSE_MODES.includes(saved.poseSource) ? saved.poseSource : "srt";
  model.reconstruction = saved.reconstruction || "";
  for (const slot of saved.slots) {
    if (!slot || !SLOT_BY_ID.has(slot.slot)) continue;
    model.slots[slot.slot] = {
      name: slot.name,
      provider: slot.provider,
      sourceId: slot.sourceId,
      relativePath: slot.relativePath,
      role: slot.role,
      roleSource: slot.roleSource,
      groupId: slot.originGroupId || null,
      startMs: slot.startMs ?? null,
      endMs: slot.endMs ?? null,
      timeSource: slot.timeSource || null,
      detail: slot.detail || null,
    };
  }
  return model;
}

/** First cue wall clock + span from an SRT body. DJI writes local time. */
export function srtWindow(text) {
  const cues = parseSrtMetadata(String(text || ""));
  if (!cues.length) return null;
  const stamped = cues.find((cue) => cue.recordedAt);
  const startMs = stamped ? Date.parse(stamped.recordedAt) : NaN;
  const lastEnd = cues.at(-1)?.end ?? 0;
  return {
    cues: cues.length,
    startMs: Number.isFinite(startMs) ? startMs : null,
    endMs: Number.isFinite(startMs) ? startMs + lastEnd * 1000 : null,
    durationS: lastEnd || null,
    recordedAt: stamped?.recordedAt || null,
  };
}

/** Short human line for a slot card. */
export function slotDetailLine(entry, formatBytes = (n) => (n ? `${n} B` : "")) {
  if (!entry) return "";
  const detail = entry.detail || {};
  const bits = [];
  if (detail.width && detail.height) bits.push(`${detail.width}×${detail.height}`);
  if (detail.durationS) bits.push(`${detail.durationS.toFixed(1)}s`);
  if (detail.cues) bits.push(`${detail.cues} cues`);
  if (entry.bytes) bits.push(formatBytes(entry.bytes));
  return bits.join(" · ");
}

export const VERDICT_LABEL = {
  empty: "NO SLOTS FILLED",
  single: "ONE SLOT",
  "same-take": "SAME TAKE",
  overlapping: "OVERLAPPING",
  "no-overlap": "NO OVERLAP",
  unverified: "CLOCK UNVERIFIED",
};

// ---------------------------------------------------------------------------
// Browser UI — nothing below runs at import time.
// ---------------------------------------------------------------------------

const runtime = {
  ctx: null,
  model: createCombineModel(),
  open: false,
  verdict: { verdict: "empty", evidence: [], detail: "no slots filled", unclocked: [] },
  picked: new Set(),
  overflow: [],
  job: null,
  busy: false,
};

const RATE_FIELDS = [
  { key: "fps", label: "FPS", width: 46 },
  { key: "thermalFps", label: "THERMAL FPS", width: 46 },
  { key: "maxFrames", label: "MAX FRAMES", width: 62 },
  { key: "maxWidth", label: "MAX WIDTH", width: 56 },
  { key: "ffmpegThreads", label: "FFMPEG THREADS", width: 46 },
];

const $c = (sel) => document.querySelector(sel);

function ctx() {
  if (!runtime.ctx) throw new Error("COMBINE tray is not initialised");
  return runtime.ctx;
}

function mergeNode() {
  return ctx().state.graph?.nodes?.find((node) => node.id === "mcap-merge") || null;
}

export function combineModel() {
  return runtime.model;
}

export function isCombineOpen() {
  return runtime.open;
}

/**
 * Wire the tray. One call from studio.js `bindFeeds()`; every studio
 * function the tray needs arrives through `context` so this module never
 * reaches back into studio.js.
 */
export function initCombine(context) {
  runtime.ctx = context;
  const tray = $c("#combine-tray");
  const button = $c("#combine-btn");
  if (!tray || !button) return;
  button.onclick = () => setCombineOpen(!runtime.open);
  $c("#combine-fill").onclick = () => fillFromPicked().catch(reportError);
  $c("#combine-clear").onclick = () => clearAllSlots().catch(reportError);
  $c("#combine-assemble").onclick = () => assemble().catch(reportError);
  renderSlots();
  renderRate();
  renderVerdict();
}

/** Adopt the saved assembly from the graph on boot. */
export function adoptSavedCombine(graph) {
  runtime.model = restoreModel(graph?.combine);
  // No saved tray, but the node carries a videos list built in the inspector:
  // the tray shows THAT rather than an empty five slots it would overwrite.
  if (!slotEntries(runtime.model).length) {
    const node = graph?.nodes?.find((entry) => entry.id === "mcap-merge");
    const { model, overflow } = slotsFromVideos(node?.params?.videos, runtime.model);
    runtime.model = model;
    runtime.overflow = overflow;
    // The SRT lives beside the list, not in it; adopting it too keeps the
    // tray from reporting an empty POSE slot the node does not actually have.
    if (!model.slots.pose && node?.params?.metadata) {
      const bound = (graph?.inputs || []).find((entry) => entry.relativePath === node.params.metadata) || null;
      model.slots.pose = {
        name: String(node.params.metadata).split("/").pop(),
        provider: bound?.provider || "project",
        sourceId: bound?.sourceId || node.params.metadata,
        relativePath: node.params.metadata,
        bytes: bound?.bytes ?? null,
        role: "srt",
        roleSource: bound?.roleSource || "params",
        groupId: bound?.groupId || null,
        startMs: null,
        endMs: null,
        weakTime: true,
        timeSource: null,
        detail: null,
      };
    }
    if (POSE_MODES.includes(node?.params?.poseSource)) model.poseMode = node.params.poseSource;
    if (node?.params?.reconstruction) model.reconstruction = node.params.reconstruction;
  }
  runtime.verdict = overlapVerdict(slotEntries(runtime.model));
  if (runtime.ctx) {
    renderSlots();
    renderRate();
    renderVerdict();
  }
}

export function setCombineOpen(open) {
  runtime.open = Boolean(open);
  const tray = $c("#combine-tray");
  const button = $c("#combine-btn");
  const drawer = $c("#feeds-drawer");
  if (tray) tray.hidden = !runtime.open;
  if (button) {
    button.classList.toggle("active", runtime.open);
    button.setAttribute("aria-expanded", String(runtime.open));
  }
  if (drawer) {
    drawer.classList.toggle("combining", runtime.open);
    if (runtime.open) drawer.classList.add("open");
  }
  ctx().renderSourceList?.();
  if (runtime.open) {
    renderSlots();
    renderRate();
    renderVerdict();
  }
}

function reportError(error) {
  setProgress(`COMBINE FAILED · ${error.message || error}`, true);
}

function setProgress(message, error = false) {
  const host = $c("#combine-progress");
  if (!host) return;
  host.textContent = message;
  host.classList.toggle("error", error);
}

// ---- per-row controls in the source browser --------------------------------

/**
 * Called by studio.js for every row it renders. With the tray closed this is
 * a no-op, so the browser reads exactly as it does today.
 */
export function decorateSourceRow(row, item) {
  if (!runtime.open || !row || !item || item.kind === "folder" || item.unsupported) return;

  const pick = document.createElement("input");
  pick.type = "checkbox";
  pick.className = "source-pick";
  pick.title = "Select for FILL SLOTS BY ROLE";
  pick.checked = runtime.picked.has(item.id);
  pick.onchange = () => {
    if (pick.checked) runtime.picked.add(item.id);
    else runtime.picked.delete(item.id);
    renderVerdict();
  };
  row.prepend(pick);

  const send = document.createElement("select");
  send.className = "slot-send";
  send.title = "Send this file to a COMBINE slot";
  const head = document.createElement("option");
  head.value = "";
  head.textContent = "→";
  send.appendChild(head);
  for (const slot of COMBINE_SLOTS) {
    const option = document.createElement("option");
    option.value = slot.id;
    option.textContent = slot.label;
    send.appendChild(option);
  }
  send.onchange = () => {
    const slotId = send.value;
    send.value = "";
    if (slotId) fillSlot(slotId, item).catch(reportError);
  };
  row.appendChild(send);
}

// ---- probes ---------------------------------------------------------------

function probeVideo(url) {
  return new Promise((resolve) => {
    const video = document.createElement("video");
    let settled = false;
    const done = (value) => {
      if (settled) return;
      settled = true;
      video.removeAttribute("src");
      video.load?.();
      resolve(value);
    };
    video.preload = "metadata";
    video.muted = true;
    video.onloadedmetadata = () => done({
      width: video.videoWidth || null,
      height: video.videoHeight || null,
      durationS: Number.isFinite(video.duration) ? video.duration : null,
    });
    video.onerror = () => done(null);
    setTimeout(() => done(null), 12_000);
    video.src = url;
  });
}

async function probeSrt(url) {
  try {
    const response = await fetch(url, { headers: { Range: "bytes=0-262143" } });
    if (!response.ok && response.status !== 206) return null;
    return srtWindow(await response.text());
  } catch {
    return null;
  }
}

/**
 * The evidence a slot carries: the grouping engine's take id for the file,
 * and a wall clock. The clock comes from the take's SRT when there is one
 * (the assembler's own `t0` source), and otherwise from the file's mtime,
 * which is flagged weak because mtime is never identity.
 */
export async function probeItemEvidence(item) {
  return probeSlotEvidence(item);
}

async function probeSlotEvidence(item) {
  const { apiJson, sourceUrl } = ctx();
  let group = null;
  let members = [];
  try {
    const related = await apiJson(
      `/api/sources/${encodeURIComponent(item.provider)}/related?id=${encodeURIComponent(item.id)}`
    );
    group = related.group || null;
    members = related.items || [];
  } catch {
    /* a provider with no grouping still fills the slot */
  }
  const member = group?.members?.find((entry) => entry.id === item.id) || null;

  let srtItem = /\.srt$/i.test(item.name) ? item : null;
  if (!srtItem) {
    const stem = String(item.name).replace(/\.[^.]+$/, "").toLowerCase();
    const srts = members.filter((entry) => /\.srt$/i.test(entry.name || ""));
    srtItem = srts.find((entry) => entry.name.replace(/\.srt$/i, "").toLowerCase() === stem)
      || (srts.length === 1 ? srts[0] : null);
  }

  let window = null;
  if (srtItem) window = await probeSrt(sourceUrl(srtItem.provider || item.provider, srtItem.id));

  let media = null;
  if (/\.(mov|mp4|m4v|webm|mkv)$/i.test(item.name)) {
    media = await probeVideo(sourceUrl(item.provider, item.id));
  }

  const weakMs = item.modifiedAt ? Date.parse(item.modifiedAt) : NaN;
  const startMs = window?.startMs ?? (Number.isFinite(weakMs) ? weakMs : null);
  const durationS = media?.durationS ?? window?.durationS ?? null;
  return {
    role: member?.role || item.camera || null,
    roleSource: member?.roleSource || "filename",
    groupId: group?.groupId || null,
    startMs,
    endMs: window?.endMs ?? (startMs != null && durationS ? startMs + durationS * 1000 : null),
    weakTime: window?.startMs == null,
    timeSource: window?.startMs != null ? "srt-recorded-at" : Number.isFinite(weakMs) ? "file-mtime" : "none",
    durationS,
    detail: {
      width: media?.width ?? null,
      height: media?.height ?? null,
      durationS,
      cues: window?.cues ?? null,
      recordedAt: window?.recordedAt ?? null,
    },
  };
}

// ---- slot fill / clear ------------------------------------------------------

/** Import the file (same path USE TAKE takes) and put it in the slot. */
async function fillSlot(slotId, item) {
  const slot = SLOT_BY_ID.get(slotId);
  if (!slot) return;
  const { apiJson } = ctx();
  setProgress(`PROBING ${item.name} → ${slot.label}`);
  const evidence = await probeSlotEvidence(item);

  setProgress(`IMPORTING ${item.name} → ${slot.label}`);
  const provenance = item.cached || await apiJson("/api/sources/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      provider: item.provider,
      id: item.id,
      name: item.name,
      camera: evidence.role || item.camera || null,
      role: evidence.role || item.camera || null,
      roleSource: evidence.roleSource,
      // The sidecar keeps the file's ORIGIN take; the graph entry carries
      // the combine assembly id. Both stay readable.
      groupId: evidence.groupId || null,
      groupKind: "combine-member",
    }),
  });

  runtime.model.slots[slotId] = {
    name: item.name,
    provider: item.provider,
    sourceId: item.id,
    relativePath: provenance.relativePath,
    bytes: provenance.bytes ?? item.bytes ?? null,
    role: provenance.role || evidence.role || item.camera || null,
    roleSource: provenance.roleSource || evidence.roleSource,
    groupId: evidence.groupId || null,
    startMs: evidence.startMs,
    endMs: evidence.endMs,
    weakTime: evidence.weakTime,
    timeSource: evidence.timeSource,
    durationS: evidence.durationS,
    detail: evidence.detail,
    importedAt: provenance.importedAt || null,
  };
  await commit(`${slot.label} ← ${item.name}`);
}

async function clearSlot(slotId) {
  const entry = runtime.model.slots[slotId];
  if (!entry) return;
  runtime.model.slots[slotId] = null;
  const keepPaths = slotEntries(runtime.model).map((other) => other.relativePath);
  const graph = ctx().state.graph;
  graph.inputs = inputsAfterClear(graph.inputs || [], entry.relativePath, { keepPaths });
  await commit(`CLEARED ${SLOT_BY_ID.get(slotId)?.label || slotId}`);
}

async function clearAllSlots() {
  const graph = ctx().state.graph;
  for (const slot of COMBINE_SLOTS) {
    const entry = runtime.model.slots[slot.id];
    if (!entry) continue;
    runtime.model.slots[slot.id] = null;
    graph.inputs = inputsAfterClear(graph.inputs || [], entry.relativePath, { keepPaths: [] });
  }
  runtime.model.reconstruction = "";
  await commit("CLEARED ALL SLOTS");
}

/** Multi-select → slots, by the take engine's role classification. */
async function fillFromPicked() {
  const items = ctx().state.source.items.filter((item) => runtime.picked.has(item.id));
  if (!items.length) {
    setProgress("PICK ROWS FIRST · the checkboxes feed FILL SLOTS BY ROLE", true);
    return;
  }
  const probed = [];
  for (const item of items) {
    setProgress(`PROBING ${item.name}`);
    const evidence = await probeSlotEvidence(item);
    probed.push({ item, evidence, role: evidence.role || item.camera || null });
  }
  const { fills, conflicts, skipped } = autoFillSlots(probed, runtime.model);
  for (const [slotId, member] of Object.entries(fills)) {
    await fillSlot(slotId, member.item);
  }
  runtime.picked.clear();
  const notes = [
    ...conflicts.map((c) => `${c.member.item.name} → ${c.slotId} already holds ${c.held}`),
    ...skipped.map((s) => `${s.member.item.name}: ${s.reason}`),
  ];
  setProgress(
    `FILLED ${Object.keys(fills).length} SLOT(S)` + (notes.length ? ` · SKIPPED · ${notes.join(" · ")}` : ""),
    notes.length > 0
  );
  ctx().renderSourceList?.();
}

/** Push the model into the graph, save, and repaint. */
async function commit(message) {
  const { state, saveGraph, setDirty, renderRecentInputs, renderParams } = ctx();
  const node = mergeNode();
  const groupId = modelGroupId(runtime.model);
  runtime.verdict = overlapVerdict(slotEntries(runtime.model));
  if (node) node.params = { ...(node.params || {}), ...slotParams(runtime.model) };
  state.graph.inputs = mergeInputs(state.graph.inputs || [], combineInputs(runtime.model, groupId));
  state.graph.combine = combineProvenance(runtime.model, runtime.verdict, groupId);
  setDirty();
  await saveGraph();
  renderRecentInputs?.();
  if (state.selected?.id === "mcap-merge") renderParams?.(state.selected);
  renderSlots();
  renderRate();
  renderVerdict();
  setProgress(message);
}

// ---- rendering --------------------------------------------------------------

function renderVerdict() {
  const host = $c("#combine-verdict");
  if (!host) return;
  const verdict = runtime.verdict;
  host.textContent = `${VERDICT_LABEL[verdict.verdict] || verdict.verdict.toUpperCase()} · ${verdict.detail}`;
  host.className = `mono combine-verdict ${verdict.verdict}`;

  const readiness = combineReadiness(runtime.model, verdict);
  const assemble = $c("#combine-assemble");
  if (assemble) {
    assemble.disabled = !readiness.ok || runtime.busy;
    assemble.textContent = verdict.verdict === "no-overlap" ? "ASSEMBLE (FORCED)" : "ASSEMBLE";
    assemble.title = readiness.blocking.join(" · ") || readiness.warnings.join(" · ") || "Run mcap-merge on these slots";
  }
  const notes = $c("#combine-notes");
  if (notes) {
    const lines = [...readiness.blocking.map((line) => `REFUSED · ${line}`), ...readiness.warnings];
    notes.textContent = lines.join("\n");
    notes.classList.toggle("error", readiness.blocking.length > 0);
    notes.hidden = lines.length === 0;
  }
}

function renderSlots() {
  const host = $c("#combine-slots");
  if (!host) return;
  host.innerHTML = "";
  const { formatBytes } = ctx();
  for (const slot of COMBINE_SLOTS) {
    const entry = runtime.model.slots[slot.id];
    const card = document.createElement("article");
    card.className = `combine-slot${entry ? " filled" : ""}${slot.optional ? " optional" : ""}`;
    card.dataset.slot = slot.id;

    const header = document.createElement("header");
    const label = document.createElement("strong");
    label.textContent = slot.label;
    const hint = document.createElement("small");
    hint.textContent = slot.hint;
    header.append(label, hint);
    card.appendChild(header);

    const body = document.createElement("div");
    body.className = "combine-slot-body";
    if (entry) {
      const name = document.createElement("b");
      name.textContent = entry.name;
      name.title = entry.relativePath;
      const badges = document.createElement("div");
      badges.className = "combine-badges";
      for (const text of [
        String(entry.provider || "").toUpperCase(),
        String(entry.role || "").toUpperCase(),
        entry.timeSource === "srt-recorded-at" ? "SRT CLOCK" : entry.timeSource === "file-mtime" ? "MTIME (WEAK)" : "NO CLOCK",
      ].filter(Boolean)) {
        const badge = document.createElement("span");
        badge.className = "combine-badge";
        badge.textContent = text;
        badges.appendChild(badge);
      }
      const detail = document.createElement("small");
      detail.textContent = slotDetailLine(entry, formatBytes);
      const clear = document.createElement("button");
      clear.type = "button";
      clear.className = "combine-slot-clear";
      clear.textContent = "CLEAR";
      clear.onclick = () => clearSlot(slot.id).catch(reportError);
      body.append(name, badges, detail, clear);
    } else {
      const empty = document.createElement("span");
      empty.className = "combine-slot-empty";
      empty.textContent = "EMPTY · SEND A ROW WITH →";
      body.appendChild(empty);
    }

    if (slot.id === "pose") {
      const chips = document.createElement("div");
      chips.className = "combine-chips";
      for (const mode of POSE_MODES) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = `combine-chip${runtime.model.poseMode === mode ? " active" : ""}`;
        chip.textContent = mode.toUpperCase();
        chip.onclick = () => {
          runtime.model.poseMode = mode;
          commit(`POSE SOURCE · ${mode.toUpperCase()}`).catch(reportError);
        };
        chips.appendChild(chip);
      }
      const recon = document.createElement("input");
      recon.type = "text";
      recon.className = "combine-recon";
      recon.placeholder = "reconstruction / poses site…";
      recon.value = runtime.model.reconstruction || "";
      recon.onchange = () => {
        runtime.model.reconstruction = recon.value.trim();
        commit(`RECONSTRUCTION · ${runtime.model.reconstruction || "(cleared)"}`).catch(reportError);
      };
      body.append(chips, recon);
    }

    card.appendChild(body);
    host.appendChild(card);
  }
}

function renderRate() {
  const host = $c("#combine-rate");
  if (!host) return;
  host.innerHTML = "";
  const node = mergeNode();
  if (!node) return;
  for (const field of RATE_FIELDS) {
    const label = document.createElement("label");
    label.className = "combine-rate-field";
    const caption = document.createElement("span");
    caption.textContent = field.label;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.style.width = `${field.width}px`;
    input.value = String(node.params?.[field.key] ?? 0);
    input.onchange = () => {
      node.params[field.key] = Number(input.value);
      ctx().setDirty();
      if (ctx().state.selected?.id === "mcap-merge") ctx().renderParams?.(ctx().state.selected);
    };
    label.append(caption, input);
    host.appendChild(label);
  }
  const out = document.createElement("span");
  out.className = "combine-rate-out mono";
  out.textContent = `→ ${node.params?.output || "inputs/assembled.mcap"}`;
  host.appendChild(out);
}

// ---- assemble ----------------------------------------------------------------

function renderResult(result) {
  const host = $c("#combine-result");
  if (!host) return;
  host.innerHTML = "";
  if (!result) return;
  const verified = result.verified || {};
  const summary = document.createElement("div");
  summary.className = "combine-result-head mono";
  summary.textContent = [
    result.relativePath || "assembled.mcap",
    ctx().formatBytes(result.bytes) || `${result.bytes} B`,
    `${verified.chunkCount ?? "?"} CHUNKS`,
    `${result.messages ?? "?"} MESSAGES`,
    `t0_source=${result.t0Source || "?"}`,
    result.t0Clock ? `t0=${result.t0Clock}` : null,
  ].filter(Boolean).join(" · ");
  host.appendChild(summary);

  const table = document.createElement("table");
  table.className = "combine-topics mono";
  const head = table.insertRow();
  for (const text of ["TOPIC", "SCHEMA", "COUNT"]) {
    const cell = document.createElement("th");
    cell.textContent = text;
    head.appendChild(cell);
  }
  for (const topic of verified.topics || result.topics || []) {
    const row = table.insertRow();
    row.insertCell().textContent = topic.topic;
    row.insertCell().textContent = topic.schema || "";
    row.insertCell().textContent = String(topic.count ?? "");
  }
  host.appendChild(table);

  if (verified.issues?.length) {
    const issues = document.createElement("div");
    issues.className = "combine-issues mono error";
    issues.textContent = verified.issues.join("\n");
    host.appendChild(issues);
  }
}

async function assemble() {
  const { state, apiJson, saveGraph, setDirty, previewSource, sourceUrl } = ctx();
  const node = mergeNode();
  if (!node) throw new Error("mcap-merge node is missing from the graph");
  runtime.verdict = overlapVerdict(slotEntries(runtime.model));
  const readiness = combineReadiness(runtime.model, runtime.verdict);
  if (!readiness.ok) {
    setProgress(`REFUSED · ${readiness.blocking.join(" · ")}`, true);
    return;
  }

  const groupId = modelGroupId(runtime.model);
  node.params = { ...(node.params || {}), ...slotParams(runtime.model) };
  state.graph.inputs = mergeInputs(state.graph.inputs || [], combineInputs(runtime.model, groupId));
  state.graph.combine = combineProvenance(runtime.model, runtime.verdict, groupId);
  setDirty();
  await saveGraph();

  runtime.busy = true;
  renderVerdict();
  renderResult(null);
  setProgress(`SUBMITTING mcap-merge · ${runtime.verdict.verdict.toUpperCase()}`);

  const submitted = await apiJson("/api/dispatch/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodeId: "mcap-merge", where: mergeNode().where || "mac", params: mergeNode().params }),
  });
  runtime.job = submitted.id;

  try {
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      const job = await apiJson(`/api/dispatch/job/${submitted.id}`);
      const tail = (job.logTail || []).slice(-2).join(" · ");
      setProgress(`${job.status.toUpperCase()} · ${tail}`, job.status === "failed");
      if (job.status === "failed") {
        setProgress(`ASSEMBLE FAILED · ${job.error || (job.logTail || []).slice(-1)[0] || "no reason reported"}`, true);
        return;
      }
      if (job.status === "complete") {
        renderResult(job.result);
        const outPath = job.result?.relativePath || node.params.output || "inputs/assembled.mcap";
        setProgress(`ASSEMBLED ${outPath} · PREVIEWING`);
        try {
          await previewSource(
            {
              provider: "project",
              id: outPath,
              name: outPath.split("/").pop(),
              kind: "file",
              sourceType: "mcap",
            },
            sourceUrl("project", outPath)
          );
        } catch (error) {
          setProgress(`ASSEMBLED ${outPath} · PREVIEW FAILED · ${error.message}`, true);
          return;
        }
        setProgress(`ASSEMBLED ${outPath} · t0_source=${job.result?.t0Source || "?"}`);
        return;
      }
    }
  } finally {
    runtime.busy = false;
    renderVerdict();
  }
}

// ---- inspector block ---------------------------------------------------------

/**
 * The mcap-merge inspector shows what is bound BY NAME. The raw params are
 * still right above it — this block is the readable answer to "what am I
 * about to assemble", plus the way back into the tray.
 */
export function renderCombineInspector(host, node) {
  if (!host || node?.id !== "mcap-merge") return;
  const block = document.createElement("div");
  block.className = "combine-bound";
  const head = document.createElement("div");
  head.className = "section-label";
  head.textContent = "COMBINE SLOTS";
  block.appendChild(head);

  const saved = ctx().state.graph?.combine || null;
  const model = slotEntries(runtime.model).length ? runtime.model : restoreModel(saved);
  const entries = slotEntries(model);
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "muted mono";
    empty.textContent = "NO SLOTS BOUND · params resolve from the take engine";
    block.appendChild(empty);
  } else {
    for (const entry of entries) {
      const row = document.createElement("div");
      row.className = "combine-bound-row mono";
      const label = document.createElement("b");
      label.textContent = SLOT_BY_ID.get(entry.slotId)?.label || entry.slotId;
      const name = document.createElement("span");
      name.textContent = entry.name;
      name.title = entry.relativePath;
      const badge = document.createElement("i");
      badge.className = "combine-badge";
      badge.textContent = [String(entry.provider || "").toUpperCase(), String(entry.role || "").toUpperCase()]
        .filter(Boolean).join(" · ");
      row.append(label, name, badge);
      block.appendChild(row);
    }
    const verdictRow = document.createElement("div");
    verdictRow.className = `combine-bound-verdict mono ${saved?.verdict || runtime.verdict.verdict}`;
    verdictRow.textContent = `${VERDICT_LABEL[saved?.verdict || runtime.verdict.verdict] || ""}` +
      (saved?.forced ? " · USER-FORCED" : "") +
      ` · POSE ${(saved?.poseSource || model.poseMode || "srt").toUpperCase()}`;
    block.appendChild(verdictRow);
  }

  // The tray holds five slots; the node's list holds N. When the list is the
  // wider of the two, say which videos the slot view cannot show.
  if (runtime.overflow?.length) {
    const note = document.createElement("div");
    note.className = "combine-bound-verdict mono";
    note.textContent =
      `${runtime.overflow.length} MORE VIDEO(S) ON THE NODE THAN THE TRAY'S SLOTS SHOW · ` +
      runtime.overflow.map((row) => row.label).join(", ");
    block.appendChild(note);
  }

  const open = document.createElement("button");
  open.type = "button";
  open.className = "tool";
  open.textContent = "OPEN COMBINE";
  open.onclick = () => setCombineOpen(true);
  block.appendChild(open);
  host.appendChild(block);
}
