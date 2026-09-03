/**
 * MODELS panel — the answer to "where do I add a model?".
 *
 * Lists every model across the local registry, the synced Drive `Models/`
 * folder, and `<site>/models/`; probes one on demand; imports one into the
 * local registry with provenance; and hands a chosen model id to the segment
 * node.
 *
 * The panel never invents a card. A model that has not been probed says so.
 */
import { formatModelBytes, modelCardFields, probeState, runtimeLine, sortModels } from "./model-cards.js";

const $ = (sel, root = document) => root.querySelector(sel);

const state = {
  models: [],
  roots: [],
  runtime: null,
  selected: null,
  busy: false,
  onUseForSegment: null,
};

/** What the panel last read. The segment inspector renders its card from this. */
export function modelsSnapshot() {
  return state.models;
}

export function runtimeSnapshot() {
  return state.runtime;
}

function setStatus(text, error = false) {
  const el = $("#models-status");
  if (!el) return;
  el.textContent = text;
  el.classList.toggle("error", Boolean(error));
}

async function apiJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
  return body;
}

function renderRoots() {
  const host = $("#model-roots");
  if (!host) return;
  host.innerHTML = "";
  for (const root of state.roots) {
    const row = document.createElement("div");
    row.className = "model-root mono" + (root.exists ? "" : " missing");
    row.innerHTML =
      `<b>${root.label}</b><span>${root.path}</span>` +
      `<em>${root.exists ? `${state.models.filter((m) => m.source === root.id).length} models` : "not on this Mac"}</em>`;
    host.appendChild(row);
  }
}

function renderTable() {
  const host = $("#model-table");
  if (!host) return;
  host.innerHTML = "";
  const models = sortModels(state.models);
  if (!models.length) {
    host.innerHTML = `<div class="feed-empty mono">NO .PT / .ONNX / .MLPACKAGE UNDER ANY ROOT</div>`;
    return;
  }
  for (const model of models) {
    const probe = probeState(model.probe);
    const row = document.createElement("button");
    row.type = "button";
    row.className = "model-row" + (state.selected === model.id ? " selected" : "");
    row.innerHTML =
      `<span class="model-name">${model.rel}</span>` +
      `<small class="model-badge">${model.sourceLabel}</small>` +
      `<small class="model-probe ${probe.tone}">${probe.label}</small>` +
      `<small class="model-detail">${probe.detail}</small>` +
      `<small class="model-size">${formatModelBytes(model.bytes)}</small>`;
    row.onclick = () => select(model.id);
    host.appendChild(row);
  }
}

function selectedModel() {
  return state.models.find((model) => model.id === state.selected) || null;
}

function renderCard() {
  const host = $("#model-card");
  if (!host) return;
  const model = selectedModel();
  host.innerHTML = modelCardFields(model)
    .map(([label, value]) => `<div class="model-field"><b>${label}</b><span>${value}</span></div>`)
    .join("");
  const supported = Boolean(model?.probe?.supported);
  $("#model-use").disabled = !supported || state.busy;
  $("#model-use").title = supported
    ? "Set the segment node to this model"
    : "Only a probed ultralytics segment model can drive the segment stage";
  $("#model-probe").disabled = !model || state.busy;
  $("#model-import").disabled = !model || model.source === "local" || state.busy;
  const runtimeEl = $("#model-runtime");
  if (runtimeEl) runtimeEl.textContent = runtimeLine(state.runtime);
}

function render() {
  renderRoots();
  renderTable();
  renderCard();
}

function select(id) {
  state.selected = id;
  render();
}

export async function refreshModels() {
  const body = await apiJson("/api/models");
  state.models = body.models || [];
  state.roots = body.roots || [];
  state.runtime = body.runtime || null;
  if (state.selected && !state.models.some((model) => model.id === state.selected)) state.selected = null;
  render();
  const probed = state.models.filter((model) => model.probe).length;
  setStatus(`${state.models.length} MODELS · ${probed} PROBED`);
  return body;
}

async function withBusy(label, work) {
  state.busy = true;
  renderCard();
  setStatus(label);
  try {
    await work();
  } catch (error) {
    setStatus(error.message || String(error), true);
    return;
  } finally {
    state.busy = false;
  }
  renderCard();
}

async function probeSelected(force = false) {
  const model = selectedModel();
  if (!model) return;
  await withBusy(`PROBING ${model.name}…`, async () => {
    await apiJson("/api/models/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: model.id, force }),
    });
    await refreshModels();
    state.selected = model.id;
    render();
  });
}

async function importSelected() {
  const model = selectedModel();
  if (!model) return;
  await withBusy(`IMPORTING ${model.name}…`, async () => {
    const provenance = await apiJson("/api/models/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: model.id }),
    });
    await refreshModels();
    select(provenance.id);
    setStatus(`IMPORTED ${provenance.id} · sha256 ${String(provenance.sha256).slice(0, 12)}`);
  });
}

async function importFromPicker() {
  if (!window.splatStudio?.pickModels) {
    setStatus("NATIVE PICKER IS ELECTRON-ONLY — copy the file into a listed root instead", true);
    return;
  }
  const selections = await window.splatStudio.pickModels();
  if (!selections?.length) return;
  await withBusy(`IMPORTING ${selections.length} FILE(S)…`, async () => {
    let last = null;
    for (const selection of selections) {
      last = await apiJson("/api/models/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: selection.token }),
      });
    }
    await refreshModels();
    if (last) select(last.id);
  });
}

/** Wire the drawer. `onUseForSegment(modelId)` is the studio's own hook. */
export function mountModelsPanel({ onUseForSegment } = {}) {
  state.onUseForSegment = onUseForSegment || null;
  const drawer = $("#models-drawer");
  const toggle = (open) => {
    // The two drawers occupy the same shelf, so opening this one puts FEEDS
    // away rather than stacking a panel the operator cannot see behind.
    if (open) {
      const feeds = $("#feeds-drawer");
      feeds?.classList.remove("open");
      $("#feeds-btn")?.classList.remove("active");
      $("#feeds-btn")?.setAttribute("aria-expanded", "false");
    }
    drawer.classList.toggle("open", open);
    $("#models-btn").classList.toggle("active", open);
    $("#models-btn").setAttribute("aria-expanded", String(open));
    if (open) refreshModels().catch((error) => setStatus(error.message, true));
  };
  $("#models-btn").onclick = () => toggle(!drawer.classList.contains("open"));
  $("#models-close").onclick = () => toggle(false);
  $("#model-refresh").onclick = () => refreshModels().catch((error) => setStatus(error.message, true));
  $("#model-probe").onclick = () => probeSelected(true);
  $("#model-import").onclick = () => importSelected();
  $("#model-pick").onclick = () => importFromPicker().catch((error) => setStatus(error.message, true));
  $("#model-use").onclick = () => {
    const model = selectedModel();
    if (!model?.probe?.supported) return;
    state.onUseForSegment?.(model.id);
    setStatus(`SEGMENT NODE SET TO ${model.id}`);
  };
  refreshModels().catch((error) => setStatus(error.message, true));
  return { refresh: refreshModels, open: () => toggle(true), models: () => state.models };
}
