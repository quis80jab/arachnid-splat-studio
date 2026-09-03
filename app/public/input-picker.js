/**
 * INPUT PICKER — the modal behind "clicking an input opens a small modal to
 * select".
 *
 * Before this, every file a stage consumed was a path the operator typed into
 * the inspector's params form. A typo produced a runner refusal three clicks
 * later, and nothing in the UI said what the legal answers were. The picker
 * makes the legal answers the ONLY answers: each path-valued param declares
 * what kind of thing it takes, and the modal offers exactly the candidates
 * that kind can come from —
 *
 *   video / srt   the site's own `inputs/` (with the provenance already in
 *                 `graph.inputs`), the take-engine group from the last
 *                 browsed source, and recent choices
 *   model         the model registry, by id — never a path
 *   poses-site    reconstruction trees that actually carry sparse_geo
 *
 * plus a CHOOSE FILE… fallback through the same native picker bridge FEEDS
 * uses. Choosing writes the param AND the `graph.inputs` provenance row on
 * exactly the contract USE TAKE and COMBINE write, so a picked file is
 * indistinguishable downstream from a file bound by the take engine.
 *
 * The top half of this file is pure and node-testable; the browser UI below
 * only touches `document` inside function bodies.
 */

// ---------------------------------------------------------------------------
// Param → what it takes (pure)
// ---------------------------------------------------------------------------

export const VIDEO_EXT = /\.(mov|mp4|m4v|webm|mkv)$/i;
export const SRT_EXT = /\.srt$/i;

/** The take engine's role words that name a colour or thermal camera. */
export const CAMERA_ROLES = ["xt2", "color", "video", "z30", "thermal"];

/**
 * Which params are file-shaped, and what may fill them. A param that is not
 * in this table stays a plain typed field — `output` is a destination the
 * user names, not a file that exists, and `configFile` is emitted, not read.
 */
export const PARAM_SPECS = {
  "video-ingest": {
    input: { kind: "video", label: "COLOUR VIDEO", roles: ["xt2", "color", "video"] },
    z30: { kind: "video", label: "Z30 / ZOOM VIDEO", roles: ["z30"] },
    thermal: { kind: "video", label: "THERMAL VIDEO", roles: ["thermal"] },
    metadata: { kind: "srt", label: "SRT TELEMETRY", roles: ["srt", "metadata"] },
  },
  "mcap-merge": {
    videos: { kind: "video", label: "VIDEOS", roles: CAMERA_ROLES, multiple: true },
    // Kept so a graph saved by an older build still gets a picker on the
    // params it carries; the current schema folds these into `videos`.
    color: { kind: "video", label: "COLOUR VIDEO (LEGACY)", roles: ["xt2", "color", "video"], legacy: true },
    z30: { kind: "video", label: "Z30 VIDEO (LEGACY)", roles: ["z30"], legacy: true },
    thermal: { kind: "video", label: "THERMAL VIDEO (LEGACY)", roles: ["thermal"], legacy: true },
    metadata: { kind: "srt", label: "SRT TELEMETRY", roles: ["srt", "metadata"] },
    reconstruction: { kind: "poses-site", label: "RECONSTRUCTION / POSES SITE" },
  },
  segment: {
    model: { kind: "model", label: "SEGMENT MODEL" },
  },
};

export function paramSpec(nodeId, key) {
  const spec = PARAM_SPECS[nodeId]?.[key];
  return spec ? { ...spec, nodeId, key } : null;
}

/** Is this param one the picker owns (so the form renders a chip, not a box)? */
export function isPickerParam(nodeId, key) {
  return Boolean(paramSpec(nodeId, key));
}

/**
 * The input slots a node's port click can offer, in params order. A node with
 * none takes artifacts from upstream and never a file — its port stays inert
 * rather than opening a modal with nothing in it.
 */
export function inputSlotsFor(node) {
  if (!node?.params) return [];
  return Object.keys(node.params)
    .map((key) => paramSpec(node.id, key))
    .filter(Boolean);
}

// ---------------------------------------------------------------------------
// Candidates (pure)
// ---------------------------------------------------------------------------

/** Does this file/role satisfy the slot? */
export function acceptsCandidate(spec, { name = "", role = null } = {}) {
  const kind = spec?.kind;
  const lowerRole = String(role || "").toLowerCase();
  if (kind === "video") {
    if (VIDEO_EXT.test(name)) return true;
    return CAMERA_ROLES.includes(lowerRole);
  }
  if (kind === "srt") {
    if (SRT_EXT.test(name)) return true;
    return lowerRole === "srt" || lowerRole === "metadata";
  }
  return false;
}

/** Stable identity for de-duplication across the candidate origins. */
export function candidateKey(candidate) {
  if (!candidate) return "";
  if (candidate.modelId) return `model:${candidate.modelId}`;
  if (candidate.relativePath) return `path:${candidate.relativePath}`;
  if (candidate.provider && candidate.sourceId) return `src:${candidate.provider}:${candidate.sourceId}`;
  return `name:${candidate.name || ""}`;
}

function baseName(value) {
  return String(value || "").split("/").pop();
}

function fromGraphInput(entry) {
  return {
    origin: "site",
    name: baseName(entry.relativePath),
    relativePath: entry.relativePath,
    provider: entry.provider || "project",
    sourceId: entry.sourceId || entry.relativePath,
    role: entry.role || entry.camera || null,
    roleSource: entry.roleSource || null,
    groupId: entry.groupId || null,
    bytes: Number(entry.bytes) || null,
    boundNode: entry.boundNode || null,
    imported: true,
  };
}

function fromSourceItem(item, group) {
  const member = group?.members?.find((entry) => entry.id === item.id) || null;
  return {
    origin: "take",
    name: item.name,
    relativePath: item.cached?.relativePath || null,
    provider: item.provider,
    sourceId: item.id,
    role: member?.role || (item.camera && item.camera !== "video" ? item.camera : null) || null,
    roleSource: member?.roleSource || "filename",
    groupId: group?.groupId || null,
    bytes: Number(item.bytes) || null,
    imported: Boolean(item.cached),
  };
}

function fromModel(model) {
  const probe = model.probe || null;
  return {
    origin: "model",
    name: model.rel || model.name || model.id,
    modelId: model.id,
    detail: [
      model.sourceLabel,
      probe ? (probe.supported ? `${probe.task || "?"} · ${probe.classes ?? "?"} classes` : `REFUSED · ${probe.reason || "unsupported"}`) : "UNPROBED",
    ]
      .filter(Boolean)
      .join(" · "),
    supported: Boolean(probe?.supported),
    bytes: Number(model.bytes) || null,
  };
}

function fromPosesSite(site) {
  return {
    origin: "poses",
    name: site.self ? `${site.name} (this site)` : site.name,
    relativePath: site.relative,
    value: site.relative,
    detail: [site.images != null ? `${site.images} images` : null, site.path].filter(Boolean).join(" · "),
  };
}

/**
 * Candidates for one slot, grouped by where they came from and deduped in
 * that order: what the site already holds outranks the same file still
 * sitting in a provider, which outranks a remembered choice.
 */
export function candidateGroups(spec, sources = {}) {
  if (!spec) return [];
  const seen = new Set();
  const groups = [];
  const push = (id, label, items) => {
    const kept = [];
    for (const item of items) {
      const key = candidateKey(item);
      if (!key || seen.has(key)) continue;
      seen.add(key);
      kept.push({ ...item, key });
    }
    if (kept.length) groups.push({ id, label, items: kept });
  };

  if (spec.kind === "model") {
    push("models", "MODEL REGISTRY", (sources.models || []).map(fromModel));
    return groups;
  }
  if (spec.kind === "poses-site") {
    push("poses", "RECONSTRUCTION TREES", (sources.posesSites || []).map(fromPosesSite));
    return groups;
  }

  const accepts = (candidate) => acceptsCandidate(spec, candidate);
  push(
    "site",
    "BOUND IN THIS SITE",
    (sources.inputs || []).map(fromGraphInput).filter(accepts)
  );
  push(
    "take",
    "LAST BROWSED TAKE",
    (sources.takeItems || [])
      .filter((item) => item && item.kind !== "folder" && !item.unsupported)
      .map((item) => fromSourceItem(item, sources.takeGroup))
      .filter(accepts)
  );
  push("recent", "RECENT", (sources.recent || []).filter(accepts));
  return groups;
}

/** Free-text filter across every group; empty groups drop out. */
export function filterGroups(groups, query) {
  const needle = String(query || "").trim().toLowerCase();
  if (!needle) return groups;
  return groups
    .map((group) => ({
      ...group,
      items: group.items.filter((item) =>
        [item.name, item.relativePath, item.sourceId, item.modelId, item.detail, item.role]
          .filter(Boolean)
          .some((field) => String(field).toLowerCase().includes(needle))
      ),
    }))
    .filter((group) => group.items.length);
}

/** Newest-first, deduped, bounded. The remembered half of "recent choices". */
export function pushRecent(list, candidate, max = 8) {
  if (!candidate) return [...(list || [])];
  const key = candidateKey(candidate);
  const rest = (list || []).filter((entry) => candidateKey(entry) !== key);
  return [{ ...candidate, origin: "recent", key }, ...rest].slice(0, Math.max(1, max));
}

export function recentStorageKey(siteId, kind) {
  return `arachnid.splat-studio.picker-recent.${siteId || "site"}.${kind || "any"}`;
}

// ---------------------------------------------------------------------------
// Browser UI — nothing below runs at import time.
// ---------------------------------------------------------------------------

const runtime = {
  ctx: null,
  open: null,
  posesSites: null,
};

const $p = (sel, root = document) => root.querySelector(sel);

function ctx() {
  if (!runtime.ctx) throw new Error("input picker is not initialised");
  return runtime.ctx;
}

/** One call from studio.js boot(); the picker never reaches back into it. */
export function initInputPicker(context) {
  runtime.ctx = context;
}

function readRecent(kind) {
  try {
    const raw = localStorage.getItem(recentStorageKey(ctx().state.graph?.site, kind));
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeRecent(kind, candidate) {
  try {
    const next = pushRecent(readRecent(kind), candidate);
    localStorage.setItem(recentStorageKey(ctx().state.graph?.site, kind), JSON.stringify(next));
  } catch {
    /* private mode: the picker still works, it just will not remember */
  }
}

async function loadPosesSites() {
  if (runtime.posesSites) return runtime.posesSites;
  try {
    const body = await ctx().apiJson("/api/sites/poses");
    runtime.posesSites = body.sites || [];
  } catch {
    runtime.posesSites = [];
  }
  return runtime.posesSites;
}

function sourcesFor(spec) {
  const { state, models } = ctx();
  const inputs = state.graph?.inputs || [];
  // A remembered choice claims to be in the site; only the graph can confirm
  // that it still is. A file that has since gone re-imports instead of
  // binding a path the runner would only refuse later.
  const bound = new Set(inputs.map((entry) => entry.relativePath));
  const recent = readRecent(spec.kind).map((entry) =>
    entry.imported && entry.relativePath && !bound.has(entry.relativePath)
      ? { ...entry, imported: false }
      : entry
  );
  return {
    inputs,
    takeItems: [...(state.source.items || []), ...(state.source.related || [])],
    takeGroup: state.source.group || null,
    models: models?.() || [],
    posesSites: runtime.posesSites || [],
    recent,
  };
}

function badge(text, className = "") {
  const span = document.createElement("span");
  span.className = `picker-badge ${className}`.trim();
  span.textContent = text;
  return span;
}

function closePicker() {
  if (!runtime.open) return;
  const { root, onKey } = runtime.open;
  document.removeEventListener("keydown", onKey, true);
  root.remove();
  runtime.open = null;
}

/**
 * Import the candidate into the site if it is not there yet, then hand back
 * the provenance row — the same `/api/sources/import` contract USE TAKE and
 * COMBINE go through, so a picked file carries the same sidecar.
 */
async function materialise(candidate, spec, node) {
  const { apiJson } = ctx();
  if (candidate.relativePath && candidate.imported) {
    return {
      relativePath: candidate.relativePath,
      provider: candidate.provider || "project",
      sourceId: candidate.sourceId || candidate.relativePath,
      bytes: candidate.bytes ?? null,
      camera: candidate.role || null,
      role: candidate.role || null,
      roleSource: candidate.roleSource || "filename",
      groupId: candidate.groupId || null,
    };
  }
  const provenance = await apiJson("/api/sources/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(
      candidate.localToken
        ? { localToken: candidate.localToken, name: candidate.name }
        : {
            provider: candidate.provider,
            id: candidate.sourceId,
            name: candidate.name,
            camera: candidate.role || null,
            role: candidate.role || null,
            roleSource: candidate.roleSource || "filename",
            groupId: candidate.groupId || null,
            groupKind: "picker",
          }
    ),
  });
  return {
    ...provenance,
    role: provenance.role || candidate.role || null,
    camera: provenance.camera || candidate.role || null,
    groupId: provenance.groupId || candidate.groupId || null,
  };
}

/** Write the choice into the graph on the USE TAKE contract, then save. */
async function applyChoice(node, spec, candidates) {
  const { state, saveGraph, setDirty, renderParams, renderRecentInputs, selectNode } = ctx();
  const chosen = Array.isArray(candidates) ? candidates : [candidates];
  if (!chosen.length) return;

  if (spec.kind === "model") {
    node.params = { ...node.params, model: chosen[0].modelId };
    writeRecent(spec.kind, chosen[0]);
  } else if (spec.kind === "poses-site") {
    node.params = { ...node.params, [spec.key]: chosen[0].value ?? chosen[0].relativePath ?? "" };
    writeRecent(spec.kind, chosen[0]);
  } else {
    const bound = [];
    for (const candidate of chosen) {
      const provenance = await materialise(candidate, spec, node);
      bound.push({ ...provenance, boundNode: node.id });
      writeRecent(spec.kind, { ...candidate, relativePath: provenance.relativePath, imported: true });
    }
    const paths = new Set(bound.map((entry) => entry.relativePath));
    state.graph.inputs = [
      ...(state.graph.inputs || []).filter((entry) => !paths.has(entry.relativePath)),
      ...bound,
    ];
    if (spec.multiple) {
      // The list surface owns the write (typing, ordering, its own save), so
      // this hands the bound rows over and does not save twice behind it.
      await ctx().setVideos?.(node, bound);
      renderRecentInputs?.();
      if (state.selected?.id !== node.id) selectNode?.(node.id);
      return;
    }
    node.params = { ...node.params, [spec.key]: bound[0].relativePath };
  }

  setDirty();
  await saveGraph();
  const current = state.graph.nodes.find((entry) => entry.id === node.id) || node;
  renderParams?.(current);
  renderRecentInputs?.();
  if (state.selected?.id !== node.id) selectNode?.(node.id);
}

/** CHOOSE FILE… — the native bridge when there is one, upload otherwise. */
async function chooseFile(spec) {
  if (spec.kind === "model") {
    if (!window.splatStudio?.pickModels) {
      throw new Error("native picker is Electron-only — put the file under a model root and RESCAN");
    }
    const selections = await window.splatStudio.pickModels();
    if (!selections?.length) return [];
    const out = [];
    for (const selection of selections) {
      const provenance = await ctx().apiJson("/api/models/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: selection.token }),
      });
      out.push({ origin: "picked", modelId: provenance.id, name: provenance.id });
    }
    return out;
  }
  if (window.splatStudio?.pickSources) {
    const selections = await window.splatStudio.pickSources();
    return (selections || []).map((selection) => ({
      origin: "picked",
      name: selection.name,
      localToken: selection.token,
      provider: "local",
      sourceId: selection.name,
    }));
  }
  // Browser: the same hidden file input FEEDS uploads through.
  return new Promise((resolve, reject) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = Boolean(spec.multiple);
    input.accept = spec.kind === "srt" ? ".srt" : ".mov,.mp4,.m4v,.webm,.mkv";
    input.onchange = async () => {
      const files = [...(input.files || [])];
      try {
        const out = [];
        for (const file of files) {
          const provenance = await ctx().apiJson(
            `/api/sources/upload?name=${encodeURIComponent(file.name)}`,
            { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file }
          );
          out.push({
            origin: "picked",
            name: file.name,
            relativePath: provenance.relativePath,
            provider: "project",
            sourceId: provenance.relativePath,
            bytes: provenance.bytes ?? null,
            imported: true,
          });
        }
        resolve(out);
      } catch (error) {
        reject(error);
      }
    };
    input.click();
  });
}

/**
 * Open the picker for one param.
 *
 * `openInputPicker(nodeId, key, { x, y })` — the export the canvas port, the
 * inspector chip and the context menu all go through.
 */
export async function openInputPicker(nodeId, key, { x = null, y = null, multiple = null } = {}) {
  const { state } = ctx();
  const node = state.graph?.nodes.find((entry) => entry.id === nodeId);
  if (!node) return;
  const slots = inputSlotsFor(node);
  if (!slots.length) return;
  const spec = (key ? paramSpec(nodeId, key) : null) || slots[0];
  if (multiple != null) spec.multiple = multiple;
  closePicker();
  if (spec.kind === "poses-site") await loadPosesSites();

  const root = document.createElement("div");
  root.className = "picker-backdrop";
  root.innerHTML = `
    <section class="picker" role="dialog" aria-modal="true" aria-label="Choose an input">
      <header class="picker-head">
        <div>
          <span class="section-label">${node.label.toUpperCase()} · INPUT</span>
          <strong class="picker-slot mono"></strong>
        </div>
        <button type="button" class="picker-close" aria-label="Close">×</button>
      </header>
      <div class="picker-slots" hidden></div>
      <input class="picker-search" type="search" placeholder="SEARCH CANDIDATES…" autocomplete="off" />
      <div class="picker-list" role="listbox"></div>
      <footer class="picker-foot">
        <span class="picker-note mono"></span>
        <div class="picker-actions">
          <button type="button" class="tool picker-file">CHOOSE FILE…</button>
          <button type="button" class="tool picker-cancel">CANCEL</button>
          <button type="button" class="tool primary picker-use" disabled>USE</button>
        </div>
      </footer>
    </section>`;

  const panel = $p(".picker", root);
  const listHost = $p(".picker-list", root);
  const search = $p(".picker-search", root);
  const note = $p(".picker-note", root);
  const useBtn = $p(".picker-use", root);
  const selected = new Map();
  let activeSpec = spec;

  const setNote = (text, error = false) => {
    note.textContent = text;
    note.classList.toggle("error", Boolean(error));
  };

  const renderList = () => {
    const groups = filterGroups(candidateGroups(activeSpec, sourcesFor(activeSpec)), search.value);
    listHost.innerHTML = "";
    if (!groups.length) {
      listHost.innerHTML = `<div class="feed-empty mono">NO CANDIDATES — USE CHOOSE FILE…</div>`;
      return;
    }
    for (const group of groups) {
      const label = document.createElement("div");
      label.className = "picker-group section-label";
      label.textContent = group.label;
      listHost.appendChild(label);
      for (const item of group.items) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "picker-row" + (selected.has(item.key) ? " selected" : "");
        row.setAttribute("role", "option");
        const name = document.createElement("b");
        name.textContent = item.name;
        name.title = item.relativePath || item.sourceId || item.modelId || item.name;
        const badges = document.createElement("span");
        badges.className = "picker-badges";
        if (item.role) badges.appendChild(badge(String(item.role).toUpperCase(), "role"));
        if (item.provider) badges.appendChild(badge(String(item.provider).toUpperCase()));
        if (item.imported) badges.appendChild(badge("IN SITE", "ok"));
        if (activeSpec.kind === "model" && !item.supported) badges.appendChild(badge("UNUSABLE", "warn"));
        const detail = document.createElement("small");
        detail.textContent = item.detail || item.relativePath || item.sourceId || "";
        row.append(name, badges, detail);
        row.onclick = () => {
          if (activeSpec.multiple) {
            if (selected.has(item.key)) selected.delete(item.key);
            else selected.set(item.key, item);
          } else {
            selected.clear();
            selected.set(item.key, item);
          }
          useBtn.disabled = selected.size === 0;
          setNote(
            selected.size
              ? `${selected.size} SELECTED · ${[...selected.values()].map((entry) => entry.name).join(", ")}`
              : ""
          );
          renderList();
        };
        listHost.appendChild(row);
      }
    }
  };

  const renderSlotChips = () => {
    const host = $p(".picker-slots", root);
    $p(".picker-slot", root).textContent = activeSpec.label;
    if (slots.length < 2) {
      host.hidden = true;
      return;
    }
    host.hidden = false;
    host.innerHTML = "";
    for (const slot of slots) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "picker-slot-chip" + (slot.key === activeSpec.key ? " active" : "");
      chip.textContent = slot.label;
      chip.onclick = async () => {
        activeSpec = slot;
        selected.clear();
        useBtn.disabled = true;
        if (slot.kind === "poses-site") await loadPosesSites();
        renderSlotChips();
        renderList();
        setNote("");
      };
      host.appendChild(chip);
    }
  };

  const onKey = (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      closePicker();
    }
  };
  document.addEventListener("keydown", onKey, true);
  root.addEventListener("pointerdown", (event) => {
    if (event.target === root) closePicker();
  });
  $p(".picker-close", root).onclick = closePicker;
  $p(".picker-cancel", root).onclick = closePicker;
  search.oninput = renderList;
  $p(".picker-file", root).onclick = async () => {
    try {
      setNote("CHOOSING…");
      const picked = await chooseFile(activeSpec);
      if (!picked.length) {
        setNote("");
        return;
      }
      setNote(`IMPORTING ${picked.map((entry) => entry.name).join(", ")}`);
      await applyChoice(node, activeSpec, activeSpec.multiple ? picked : [picked[0]]);
      closePicker();
    } catch (error) {
      setNote(error.message || String(error), true);
    }
  };
  useBtn.onclick = async () => {
    try {
      useBtn.disabled = true;
      setNote("BINDING…");
      await applyChoice(node, activeSpec, [...selected.values()]);
      closePicker();
    } catch (error) {
      useBtn.disabled = false;
      setNote(error.message || String(error), true);
    }
  };

  document.body.appendChild(root);
  runtime.open = { root, onKey };
  renderSlotChips();
  renderList();

  // Anchor to the click when there is one, clamped inside the viewport.
  // (0,0) is what a synthetic click reports, and is not a place to anchor.
  if (Number.isFinite(x) && Number.isFinite(y) && (x || y)) {
    const rect = panel.getBoundingClientRect();
    const left = Math.max(8, Math.min(window.innerWidth - rect.width - 8, x + 12));
    const top = Math.max(8, Math.min(window.innerHeight - rect.height - 8, y - 20));
    panel.style.position = "fixed";
    panel.style.left = `${left}px`;
    panel.style.top = `${top}px`;
    panel.style.margin = "0";
  }
  search.focus();
}

/**
 * The inspector's replacement for a path text box: a chip naming what is
 * bound, and the way to change it. Returns null for params the picker does
 * not own, so `renderParams` falls through to its normal field.
 */
export function paramChip(node, key, value) {
  const spec = paramSpec(node.id, key);
  if (!spec) return null;
  const field = document.createElement("div");
  field.className = "param-field param-chip-field";
  const caption = document.createElement("span");
  caption.textContent = key.toUpperCase();
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "param-chip" + (value ? "" : " empty");
  chip.title = value ? String(value) : `Choose a ${spec.label.toLowerCase()}`;
  chip.textContent = value ? baseName(value) || String(value) : `CHOOSE ${spec.label}…`;
  chip.onclick = (event) => {
    openInputPicker(node.id, key, { x: event.clientX, y: event.clientY }).catch((error) => {
      chip.textContent = `PICKER FAILED · ${error.message || error}`;
    });
  };
  const change = document.createElement("button");
  change.type = "button";
  change.className = "param-chip-change";
  change.textContent = value ? "CHANGE" : "…";
  change.title = "Open the picker";
  change.onclick = chip.onclick;
  const row = document.createElement("div");
  row.className = "param-chip-row";
  row.append(chip, change);
  field.append(caption, row);
  return field;
}
