/**
 * ADD VIDEO — the mcap-merge inspector's N-video list.
 *
 * The node's schema is one ordered `videos` list (public/videos.js). This is
 * the surface that edits it: add rows from the picker, type each row with the
 * take engine's role (and let the operator override it), reorder, remove, and
 * — the part that matters — say per row whether it actually belongs to the
 * same recording as the first row, using the SAME `overlapVerdict` the
 * COMBINE tray shows. A take welded out of two flights is allowed; being
 * unable to see that it is, is not.
 *
 * Each row also shows the channel it will land on, resolved by the same
 * `colourStreams` the assembler uses — so "what will this produce" is
 * answered here rather than after a five-minute ffmpeg run.
 */
import {
  MAX_VIDEOS,
  UNKNOWN_ROLE,
  VIDEO_ROLES,
  addVideos,
  colourStreams,
  moveVideo,
  normalizeVideos,
  removeVideo,
  roleFromTakeRole,
  videoListProblems,
} from "./videos.js";
import { VERDICT_LABEL, overlapVerdict, probeItemEvidence } from "./combine.js";

const ROLE_LABEL = { rgb: "RGB", z30: "Z30", thermal: "THERMAL", [UNKNOWN_ROLE]: "UNKNOWN" };

const runtime = { ctx: null };

export function initVideoList(context) {
  runtime.ctx = context;
}

function ctx() {
  if (!runtime.ctx) throw new Error("video list is not initialised");
  return runtime.ctx;
}

/** Row → the shape `overlapVerdict` reads; `slotId` is just its display name. */
export function verdictEntry(row, index) {
  return {
    slotId: `#${index + 1} ${row.label}`,
    name: row.label,
    relativePath: row.path,
    groupId: row.groupId || null,
    startMs: row.startMs ?? null,
    endMs: row.endMs ?? null,
    durationS: row.durationS ?? null,
    weakTime: row.weakTime ?? (row.startMs == null),
    timeSource: row.timeSource || null,
  };
}

/**
 * Per-row verdict: the whole list for row 0 (it is the reference), and each
 * later row against that reference. A one-row list has nothing to cross-check
 * and says so rather than claiming agreement.
 */
export function rowVerdicts(videos) {
  const list = normalizeVideos(videos);
  const entries = list.map(verdictEntry);
  return list.map((_, index) =>
    index === 0 ? overlapVerdict(entries) : overlapVerdict([entries[0], entries[index]])
  );
}

/** path → the channel it will be written on, or null for the thermal row. */
export function rowTopics(videos) {
  const map = new Map(colourStreams(videos).map((entry) => [entry.path, entry.topic]));
  return normalizeVideos(videos).map((row) => (row.role === "thermal" ? "/thermal/image" : map.get(row.path) || null));
}

/**
 * Turn a picker candidate (or a graph.inputs row) into a list row, typed by
 * whatever the take engine already decided. Nothing is invented: a file no
 * classifier typed arrives as `unknown` and the operator picks.
 */
export function rowFromCandidate(candidate) {
  return {
    path: candidate.relativePath || candidate.path,
    role: roleFromTakeRole(candidate.role || candidate.camera),
    label: candidate.name || candidate.label || String(candidate.relativePath || "").split("/").pop(),
    provider: candidate.provider || null,
    sourceId: candidate.sourceId || null,
    groupId: candidate.groupId || null,
    bytes: candidate.bytes ?? null,
  };
}

// ---------------------------------------------------------------------------
// Browser UI
// ---------------------------------------------------------------------------

async function commit(node, videos, message) {
  const { state, saveGraph, setDirty, renderParams } = ctx();
  node.params = { ...node.params, videos: normalizeVideos(videos) };
  setDirty();
  await saveGraph();
  const current = state.graph.nodes.find((entry) => entry.id === node.id) || node;
  renderParams?.(current);
  if (message) ctx().setStatus?.(message);
}

/**
 * Probe a row for its wall clock the same way the COMBINE tray probes a slot,
 * so the two surfaces agree about whether two files share a take.
 */
async function probeRow(row) {
  try {
    const evidence = await probeItemEvidence({
      provider: row.provider || "project",
      id: row.provider && row.provider !== "project" ? row.sourceId : row.path,
      name: row.label,
    });
    return {
      ...row,
      role: row.role !== UNKNOWN_ROLE ? row.role : roleFromTakeRole(evidence.role),
      groupId: row.groupId || evidence.groupId || null,
      startMs: evidence.startMs,
      endMs: evidence.endMs,
      weakTime: evidence.weakTime,
      timeSource: evidence.timeSource,
      durationS: evidence.durationS,
    };
  } catch {
    // A probe that fails leaves the row untyped rather than guessing at it.
    return row;
  }
}

/** The picker's multi-select lands here. Exported through studio.js's ctx. */
export async function appendVideos(node, candidates) {
  const rows = [];
  for (const candidate of candidates) rows.push(await probeRow(rowFromCandidate(candidate)));
  const { videos, refused } = addVideos(node.params?.videos, rows);
  await commit(
    node,
    videos,
    refused.length ? `SKIPPED · ${refused.map((entry) => `${entry.path}: ${entry.reason}`).join(" · ")}` : null
  );
  return { videos, refused };
}

function badge(text, className = "") {
  const el = document.createElement("span");
  el.className = `video-badge ${className}`.trim();
  el.textContent = text;
  return el;
}

/**
 * Render the list into the mcap-merge params form. Called by renderParams in
 * place of the `videos` param's field.
 */
export function renderVideoList(host, node) {
  if (!host || node?.id !== "mcap-merge") return;
  const videos = normalizeVideos(node.params?.videos);
  const verdicts = rowVerdicts(videos);
  const topics = rowTopics(videos);

  const block = document.createElement("div");
  block.className = "video-list";

  const head = document.createElement("div");
  head.className = "video-list-head";
  const label = document.createElement("span");
  label.className = "section-label";
  label.textContent = `VIDEOS · ${videos.length}${videos.length >= MAX_VIDEOS ? " (FULL)" : ""}`;
  const add = document.createElement("button");
  add.type = "button";
  add.className = "tool";
  add.textContent = "ADD VIDEO…";
  add.disabled = videos.length >= MAX_VIDEOS;
  add.onclick = (event) =>
    ctx()
      .openPicker(node.id, "videos", { x: event.clientX, y: event.clientY, multiple: true })
      .catch((error) => ctx().setStatus?.(`ADD VIDEO FAILED · ${error.message || error}`));
  head.append(label, add);
  block.appendChild(head);

  if (!videos.length) {
    const empty = document.createElement("div");
    empty.className = "muted mono video-empty";
    empty.textContent = "NO VIDEOS · ADD ONE, OR BIND A TAKE FROM FEEDS";
    block.appendChild(empty);
  }

  videos.forEach((row, index) => {
    const verdict = verdicts[index];
    const item = document.createElement("div");
    item.className = "video-row";

    const ordinal = document.createElement("i");
    ordinal.className = "video-ordinal mono";
    ordinal.textContent = String(index + 1);

    const name = document.createElement("b");
    name.className = "video-name";
    name.textContent = row.label;
    name.title = row.path;

    const role = document.createElement("select");
    role.className = "video-role";
    role.title = "How this video is typed — the take engine's guess, yours to override";
    for (const value of [...VIDEO_ROLES, UNKNOWN_ROLE]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = ROLE_LABEL[value];
      option.selected = row.role === value;
      role.appendChild(option);
    }
    role.onchange = () => {
      const next = videos.map((entry, i) => (i === index ? { ...entry, role: role.value } : entry));
      commit(node, next, `${row.label} → ${ROLE_LABEL[role.value]}`).catch((error) =>
        ctx().setStatus?.(error.message || String(error))
      );
    };

    const badges = document.createElement("span");
    badges.className = "video-badges";
    if (topics[index]) badges.appendChild(badge(topics[index], "topic"));
    if (row.role === UNKNOWN_ROLE) badges.appendChild(badge("PICK A ROLE", "warn"));
    badges.appendChild(
      badge(
        `${VERDICT_LABEL[verdict.verdict] || verdict.verdict.toUpperCase()}`,
        verdict.verdict === "no-overlap" ? "warn" : verdict.verdict === "same-take" ? "ok" : ""
      )
    );

    const detail = document.createElement("small");
    detail.className = "video-detail";
    detail.textContent = verdict.detail;

    const controls = document.createElement("span");
    controls.className = "video-controls";
    for (const [text, title, delta] of [["↑", "Move earlier", -1], ["↓", "Move later", 1]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = text;
      button.title = title;
      button.disabled = index + delta < 0 || index + delta >= videos.length;
      button.onclick = () =>
        commit(node, moveVideo(videos, index, index + delta), null).catch((error) =>
          ctx().setStatus?.(error.message || String(error))
        );
      controls.appendChild(button);
    }
    const drop = document.createElement("button");
    drop.type = "button";
    drop.className = "danger";
    drop.textContent = "×";
    drop.title = "Remove from the list (the file stays imported)";
    drop.onclick = () =>
      commit(node, removeVideo(videos, row.path), `REMOVED ${row.label}`).catch((error) =>
        ctx().setStatus?.(error.message || String(error))
      );
    controls.appendChild(drop);

    item.append(ordinal, name, role, controls, badges, detail);
    block.appendChild(item);
  });

  const problems = videoListProblems(videos);
  if (problems.length) {
    const notes = document.createElement("div");
    notes.className = "video-problems mono error";
    notes.textContent = problems.map((line) => `REFUSED · ${line}`).join("\n");
    block.appendChild(notes);
  }

  host.appendChild(block);
}
