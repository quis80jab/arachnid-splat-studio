import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import {
  decodeFeedFrame,
  openMcapFeed,
  paintDepth,
  paintRgb,
} from "./mcap-feeds.js";
import { parseSrtMetadata } from "./srt-metadata.js";
import { drawOsmTrack, gpsPoints } from "./osm-map.js";

const $ = (sel, root = document) => root.querySelector(sel);

const state = {
  graph: null,
  targets: null,
  nodeState: [],
  selected: null,
  thermalOn: false,
  points: null,
  rgbColors: null,
  thermalColors: null,
  editorMode: "edit",
  dirty: false,
  view: { x: 60, y: 60, k: 1 },
  wiring: null,
  graphMounted: false,
  source: {
    provider: "local",
    statuses: [],
    prefix: "",
    items: [],
    selected: null,
    session: null,
    previewUrl: null,
    mode: null,
    metadata: [],
    related: [],
    take: null,
    areaTouched: false,
    video: null,
    videos: [],
  },
};

const NODE_W = 220;
const NODE_H = 88;
const nodeEls = new Map();

const viewer = {
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  root: null,
};

function initViewer() {
  const host = $("#viewer");
  const w = host.clientWidth || 640;
  const h = host.clientHeight || 420;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h);
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0c0e);
  const camera = new THREE.PerspectiveCamera(50, w / h, 0.01, 5000);
  camera.position.set(2.5, 1.8, 3.2);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  const light = new THREE.AmbientLight(0xffffff, 0.85);
  scene.add(light);
  const grid = new THREE.GridHelper(4, 16, 0x2a323a, 0x1a222a);
  grid.position.y = -0.01;
  scene.add(grid);

  viewer.renderer = renderer;
  viewer.scene = scene;
  viewer.camera = camera;
  viewer.controls = controls;
  viewer.root = new THREE.Group();
  scene.add(viewer.root);

  const ro = new ResizeObserver(() => {
    const ww = host.clientWidth;
    const hh = host.clientHeight;
    if (!ww || !hh) return;
    camera.aspect = ww / hh;
    camera.updateProjectionMatrix();
    renderer.setSize(ww, hh);
  });
  ro.observe(host);

  (function tick() {
    requestAnimationFrame(tick);
    controls.update();
    renderer.render(scene, camera);
  })();
}

function clearCloud() {
  while (viewer.root.children.length) {
    const c = viewer.root.children.pop();
    c.geometry?.dispose?.();
    c.material?.dispose?.();
  }
  state.points = null;
  state.rgbColors = null;
  state.thermalColors = null;
}

function buildThermalColors(rgb) {
  // Appearance-only recolor: map luminance → warm palette (stand-in until
  // boresight-warped thermal channel lands — docs/30-pipeline/thermal-ride-along.md).
  const out = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i += 3) {
    const y = 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
    out[i] = Math.min(1, 0.35 + y * 1.2);
    out[i + 1] = y * 0.45;
    out[i + 2] = y * 0.15;
  }
  return out;
}

function applyThermal(on) {
  state.thermalOn = on;
  $("#thermal-btn").classList.toggle("on", on);
  $("#thermal-btn").textContent = on ? "THERMAL ✓" : "THERMAL";
  if (!state.points || !state.rgbColors) return;
  const attr = state.points.geometry.getAttribute("color");
  const src = on ? state.thermalColors : state.rgbColors;
  attr.array.set(src);
  attr.needsUpdate = true;
}

window.__arachnidSetThermal = (on) => applyThermal(!!on);

async function loadPly(url) {
  clearCloud();
  const loader = new PLYLoader();
  const geom = await loader.loadAsync(url);
  if (!geom.getAttribute("normal")) geom.computeVertexNormals();
  let colors = geom.getAttribute("color");
  if (!colors) {
    const n = geom.getAttribute("position").count;
    const arr = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      arr[i * 3] = 0.75;
      arr[i * 3 + 1] = 0.78;
      arr[i * 3 + 2] = 0.82;
    }
    geom.setAttribute("color", new THREE.BufferAttribute(arr, 3));
    colors = geom.getAttribute("color");
  }
  state.rgbColors = new Float32Array(colors.array);
  state.thermalColors = buildThermalColors(state.rgbColors);

  const mat = new THREE.PointsMaterial({
    size: 0.012,
    vertexColors: true,
    sizeAttenuation: true,
  });
  const pts = new THREE.Points(geom, mat);
  geom.computeBoundingBox();
  const box = geom.boundingBox;
  const center = new THREE.Vector3();
  box.getCenter(center);
  pts.position.sub(center);
  const size = new THREE.Vector3();
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const scale = 2.2 / maxDim;
  pts.scale.setScalar(scale);

  viewer.root.add(pts);
  state.points = pts;
  applyThermal(state.thermalOn);
  viewer.camera.position.set(2.2, 1.4, 2.8);
  viewer.controls.target.set(0, 0, 0);
  viewer.controls.update();
}

function statusOf(id) {
  return state.nodeState.find((n) => n.id === id)?.status || "idle";
}

function setDirty(dirty = true) {
  state.dirty = dirty;
  const save = $("#save-btn");
  save.textContent = dirty ? "● SAVE GRAPH" : "SAVED";
  save.classList.toggle("active", dirty);
}

function seedPositions() {
  const byId = new Map(state.graph.nodes.map((node) => [node.id, node]));
  const level = new Map(state.graph.nodes.map((node) => [node.id, 0]));
  for (let pass = 0; pass < state.graph.nodes.length; pass++) {
    for (const [from, to] of state.graph.edges) {
      level.set(to, Math.max(level.get(to) || 0, (level.get(from) || 0) + 1));
    }
  }
  const rows = new Map();
  for (const node of state.graph.nodes) {
    if (node.position) continue;
    const column = level.get(node.id) || 0;
    const row = rows.get(column) || 0;
    node.position = { x: 60 + column * 270, y: 55 + row * 125 };
    rows.set(column, row + 1);
  }
  return byId;
}

function applyView() {
  $("#graph-world").style.transform =
    `translate(${state.view.x}px, ${state.view.y}px) scale(${state.view.k})`;
}

function worldPoint(clientX, clientY) {
  const rect = $("#graph-canvas").getBoundingClientRect();
  return {
    x: (clientX - rect.left - state.view.x) / state.view.k,
    y: (clientY - rect.top - state.view.y) / state.view.k,
  };
}

function positionNode(node) {
  const el = nodeEls.get(node.id);
  if (el) el.style.transform = `translate(${node.position.x}px, ${node.position.y}px)`;
}

function edgePath(from, to) {
  const a = state.graph.nodes.find((node) => node.id === from)?.position;
  const b = state.graph.nodes.find((node) => node.id === to)?.position;
  if (!a || !b) return "";
  const x0 = a.x + NODE_W;
  const y0 = a.y + NODE_H / 2;
  const x1 = b.x;
  const y1 = b.y + NODE_H / 2;
  const bend = Math.max(45, Math.abs(x1 - x0) * 0.5);
  return `M${x0},${y0} C${x0 + bend},${y0} ${x1 - bend},${y1} ${x1},${y1}`;
}

function renderEdges() {
  $("#edges").innerHTML = state.graph.edges
    .map(
      ([from, to]) =>
        `<path class="edge" data-from="${from}" data-to="${to}" d="${edgePath(from, to)}"/>`
    )
    .join("");
}

function renderLibrary() {
  const query = $("#node-search").value.trim().toLowerCase();
  const host = $("#node-library");
  host.innerHTML = "";
  for (const node of state.graph.nodes) {
    if (query && !`${node.label} ${node.where} ${node.id}`.toLowerCase().includes(query)) continue;
    const button = document.createElement("button");
    button.className = "library-node" + (state.selected?.id === node.id ? " selected" : "");
    button.innerHTML =
      `<i class="status-dot ${statusOf(node.id)}"></i>` +
      `<span><b>${node.label}</b><small>${node.where} · ${statusOf(node.id)}</small></span>`;
    button.onclick = () => {
      selectNode(node.id);
      centerNode(node);
    };
    host.appendChild(button);
  }
}

function startNodeDrag(node, event) {
  if (state.editorMode !== "edit" || event.button !== 0) return;
  event.preventDefault();
  event.stopPropagation();
  selectNode(node.id);
  const startX = event.clientX;
  const startY = event.clientY;
  const origin = { ...node.position };
  const move = (next) => {
    node.position.x = origin.x + (next.clientX - startX) / state.view.k;
    node.position.y = origin.y + (next.clientY - startY) / state.view.k;
    positionNode(node);
    renderEdges();
    setDirty();
  };
  const up = () => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
}

function wouldCreateCycle(from, to) {
  const outgoing = new Map();
  for (const [a, b] of state.graph.edges) {
    if (!outgoing.has(a)) outgoing.set(a, []);
    outgoing.get(a).push(b);
  }
  const stack = [to];
  const seen = new Set();
  while (stack.length) {
    const id = stack.pop();
    if (id === from) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    stack.push(...(outgoing.get(id) || []));
  }
  return false;
}

function startWire(node, event) {
  if (state.editorMode !== "edit") return;
  event.preventDefault();
  event.stopPropagation();
  const preview = $("#wire-preview");
  const x0 = node.position.x + NODE_W;
  const y0 = node.position.y + NODE_H / 2;
  state.wiring = { from: node.id, x0, y0 };
  const move = (next) => {
    const p = worldPoint(next.clientX, next.clientY);
    const bend = Math.max(45, Math.abs(p.x - x0) * 0.5);
    preview.setAttribute("d", `M${x0},${y0} C${x0 + bend},${y0} ${p.x - bend},${p.y} ${p.x},${p.y}`);
    preview.style.display = "block";
  };
  const up = (next) => {
    window.removeEventListener("pointermove", move);
    preview.style.display = "none";
    const target = next.target.closest?.(".node")?.dataset.nodeId;
    if (
      target &&
      target !== node.id &&
      !state.graph.edges.some(([from, to]) => from === node.id && to === target) &&
      !wouldCreateCycle(node.id, target)
    ) {
      state.graph.edges.push([node.id, target]);
      renderEdges();
      setDirty();
    }
    state.wiring = null;
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up, { once: true });
}

function renderGraph() {
  const host = $("#graph");
  seedPositions();
  if (!state.graphMounted) {
    state.graphMounted = true;
    host.innerHTML = "";
    for (const node of state.graph.nodes) {
      const el = document.createElement("article");
      el.className = "node";
      el.dataset.nodeId = node.id;
      el.innerHTML = `
        <div class="port in" title="input"></div>
        <header class="node-head">
          <i class="status-dot"></i>
          <span class="node-title"></span>
          <span class="node-where"></span>
        </header>
        <div class="node-body"><span></span><strong></strong></div>
        <div class="port out" title="drag to connect"></div>`;
      el.onclick = () => selectNode(node.id);
      $(".node-head", el).addEventListener("pointerdown", (event) => startNodeDrag(node, event));
      $(".port.out", el).addEventListener("pointerdown", (event) => startWire(node, event));
      host.appendChild(el);
      nodeEls.set(node.id, el);
      positionNode(node);
    }
  }
  for (const node of state.graph.nodes) {
    const el = nodeEls.get(node.id);
    const status = statusOf(node.id);
    el.className = `node ${status}${state.selected?.id === node.id ? " selected" : ""}`;
    $(".status-dot", el).className = `status-dot ${status}`;
    $(".node-title", el).textContent = node.label;
    $(".node-where", el).textContent = node.where;
    $(".node-body span", el).textContent = node.viewer?.post || "artifact";
    $(".node-body strong", el).textContent = status.toUpperCase();
  }
  renderEdges();
  renderLibrary();
}

function centerNode(node) {
  const canvas = $("#graph-canvas");
  state.view.x = canvas.clientWidth / 2 - (node.position.x + NODE_W / 2) * state.view.k;
  state.view.y = canvas.clientHeight / 2 - (node.position.y + NODE_H / 2) * state.view.k;
  applyView();
}

function fitGraph() {
  if (!state.graph?.nodes.length) return;
  const canvas = $("#graph-canvas");
  const xs = state.graph.nodes.map((node) => node.position.x);
  const ys = state.graph.nodes.map((node) => node.position.y);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  const right = Math.max(...xs) + NODE_W;
  const bottom = Math.max(...ys) + NODE_H;
  const pad = 70;
  state.view.k = Math.max(
    0.28,
    Math.min(1.15, canvas.clientWidth / (right - left + pad * 2), canvas.clientHeight / (bottom - top + pad * 2))
  );
  state.view.x = (canvas.clientWidth - (right - left) * state.view.k) / 2 - left * state.view.k;
  state.view.y = (canvas.clientHeight - (bottom - top) * state.view.k) / 2 - top * state.view.k;
  applyView();
}

function renderParams(node) {
  const host = $("#params-form");
  host.innerHTML = "";
  for (const [key, value] of Object.entries(node.params || {})) {
    const label = document.createElement("label");
    label.className = "param-field" + (typeof value === "boolean" ? " boolean" : "");
    const caption = document.createElement("span");
    caption.textContent = key.toUpperCase();
    const input = document.createElement("input");
    if (typeof value === "boolean") {
      input.type = "checkbox";
      input.checked = value;
      input.onchange = () => {
        node.params[key] = input.checked;
        setDirty();
      };
    } else {
      input.type = typeof value === "number" ? "number" : "text";
      input.value = String(value);
      input.oninput = () => {
        node.params[key] = typeof value === "number" ? Number(input.value) : input.value;
        setDirty();
      };
    }
    label.append(caption, input);
    host.appendChild(label);
  }
  if (!Object.keys(node.params || {}).length) host.innerHTML = `<span class="muted mono">NO TUNABLE PARAMETERS</span>`;
}

function listHtml(paths, emptyHint) {
  if (!paths?.length) return `<span class="muted">${emptyHint}</span>`;
  return paths
    .slice(0, 24)
    .map((p) => {
      const loadable = /\.ply$/i.test(p);
      return loadable
        ? `<a href="#" data-art="${p}" class="art-link">${p}</a>`
        : `<code>${p}</code>`;
    })
    .join("<br>");
}

function selectNode(id) {
  const n = state.graph.nodes.find((x) => x.id === id);
  if (!n) return;
  state.selected = n;
  $("#node-title").textContent = n.label;

  const ns = state.nodeState.find((x) => x.id === id);
  const bind = ns?.bindings || { pre: [], post: [], patterns: n.viewer };
  const preEl = $("#pre-view");
  const postEl = $("#post-view");
  preEl.classList.remove("muted");
  postEl.classList.remove("muted");
  preEl.innerHTML =
    `<div class="bind-label">${n.viewer?.pre || "pre"}</div>` + listHtml(bind.pre, "no matching inputs yet");
  postEl.innerHTML =
    `<div class="bind-label">${n.viewer?.post || "post"}</div>` + listHtml(bind.post, "no matching outputs yet");
  preEl.querySelectorAll("[data-art]").forEach((a) =>
    a.addEventListener("click", (e) => {
      e.preventDefault();
      loadPly(`/artifacts/${a.dataset.art}`);
    })
  );
  postEl.querySelectorAll("[data-art]").forEach((a) =>
    a.addEventListener("click", (e) => {
      e.preventDefault();
      loadPly(`/artifacts/${a.dataset.art}`);
    })
  );

  renderParams(n);

  const sel = $("#where-select");
  sel.innerHTML = "";
  for (const w of n.whereOptions || [n.where]) {
    const opt = document.createElement("option");
    opt.value = w;
    opt.textContent = w;
    if (w === n.where) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.disabled = false;
  sel.onchange = () => {
    n.where = sel.value;
    setDirty();
    renderGraph();
  };

  $("#run-btn").disabled = !n.run;
  let intro = n.corpus ? `Corpus: ${n.corpus}` : "";
  if (n.gate) intro += `\nGate: ${n.gate}`;
  if (ns?.status) intro += `\nStatus: ${ns.status}`;
  $("#job-log").textContent = intro;
  renderGraph();
}

async function refreshState() {
  const s = await fetch("/api/state").then((r) => r.json());
  state.nodeState = s.nodes;
  $("#site-path").textContent = s.site;
  const art = $("#artifact-select");
  const cur = art.value;
  art.innerHTML = `<option value="">Load artifact…</option>`;
  for (const a of s.artifacts) {
    const opt = document.createElement("option");
    opt.value = a.path;
    opt.textContent = `${a.path} (${Math.round(a.bytes / 1024)} KB)`;
    art.appendChild(opt);
  }
  if (cur) art.value = cur;
  renderGraph();
}

async function runSelected() {
  const n = state.selected;
  if (!n?.run) return;
  const log = $("#job-log");
  log.textContent = `Submitting ${n.id} → where=${n.where}…\n`;
  const res = await fetch("/api/dispatch/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      nodeId: n.id,
      where: n.where,
      params: n.params,
    }),
  }).then((r) => r.json());
  if (res.error || res.status === "failed") {
    log.textContent += JSON.stringify(res, null, 2);
    return;
  }
  log.textContent += `job ${res.id} · ${res.status} · target=${res.target?.id}${res.target?.host ? "@" + res.target.host : ""}\n`;
  const poll = async () => {
    const j = await fetch(`/api/dispatch/job/${res.id}`).then((r) => r.json());
    const tail = (j.logTail || []).join("\n");
    log.textContent =
      `job ${j.id} · ${j.status}` +
      (j.error ? `\nERROR: ${j.error}` : "") +
      (tail ? `\n---\n${tail}` : "");
    if (j.status === "complete" || j.status === "failed") {
      await refreshState();
      if (state.selected) selectNode(state.selected.id);
      return;
    }
    setTimeout(poll, 400);
  };
  poll();
}

async function saveGraph() {
  const response = await fetch("/api/graph", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(state.graph),
  });
  const graph = await response.json();
  if (!response.ok) throw new Error(graph.error || `save failed: HTTP ${response.status}`);
  const selectedId = state.selected?.id;
  state.graph = graph;
  state.selected = state.graph.nodes.find((node) => node.id === selectedId) || null;
  state.graphMounted = false;
  nodeEls.clear();
  setDirty(false);
  renderGraph();
}

function sourceUrl(provider, id) {
  return `/api/sources/${encodeURIComponent(provider)}/content?id=${encodeURIComponent(id)}`;
}

async function apiJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
  return body;
}

function formatBytes(bytes) {
  if (!Number.isFinite(Number(bytes)) || Number(bytes) <= 0) return "";
  const units = ["B", "KB", "MB", "GB"];
  let value = Number(bytes);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

function setTransfer(message, error = false) {
  const host = $("#transfer-state");
  host.textContent = message;
  host.classList.toggle("error", error);
}

function renderProviderTabs() {
  document.querySelectorAll("[data-provider]").forEach((button) => {
    const status = state.source.statuses.find((item) => item.id === button.dataset.provider);
    button.classList.toggle("active", button.dataset.provider === state.source.provider);
    button.title = status?.detail || "";
    button.disabled = status ? !status.ready : false;
  });
  const current = state.source.statuses.find((item) => item.id === state.source.provider);
  $("#source-status").textContent = current
    ? `${current.ready ? "CONNECTED" : "DISCONNECTED"} · ${current.detail}`
    : "CHECKING PROVIDERS";
}

function renderSourceList() {
  const host = $("#source-list");
  host.innerHTML = "";
  if (!state.source.items.length) {
    host.innerHTML = `<div class="feed-empty mono">NO CAPTURE SOURCES FOUND</div>`;
    return;
  }
  for (const item of state.source.items) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "source-item" + (state.source.selected?.id === item.id ? " selected" : "");
    button.setAttribute("role", "option");
    const icon = document.createElement("span");
    icon.textContent = item.kind === "folder" ? "□" :
      itemSourceType(item) === "video" ? "▶" :
      itemSourceType(item) === "metadata" ? "≡" :
      itemSourceType(item) === "mcap" ? "●" : "·";
    const name = document.createElement("span");
    name.textContent = item.name;
    const detail = document.createElement("small");
    const camera = item.camera && item.camera !== "video" ? item.camera.toUpperCase() : "";
    detail.textContent = [camera, item.detail || formatBytes(item.bytes)].filter(Boolean).join(" · ");
    button.append(icon, name, detail);
    button.onclick = () => {
      if (item.kind === "folder") loadSourceItems(item.id);
      else if (item.unsupported) setTransfer(item.unsupported, true);
      else selectSourceItem(item);
    };
    host.appendChild(button);
  }
}

async function loadSourceItems(prefix = state.source.prefix, query = $("#source-search").value.trim()) {
  state.source.prefix = prefix;
  state.source.selected = null;
  $("#source-path").textContent = prefix || "/";
  $("#source-list").innerHTML = `<div class="feed-empty mono">LOADING…</div>`;
  try {
    const params = new URLSearchParams({ prefix, q: query });
    const body = await apiJson(`/api/sources/${state.source.provider}/items?${params}`);
    state.source.items = body.items;
    renderSourceList();
    return state.source.items;
  } catch (error) {
    state.source.items = [];
    $("#source-list").innerHTML = `<div class="feed-empty mono">${error.message}</div>`;
    return [];
  }
}

async function setProvider(provider) {
  state.source.provider = provider;
  state.source.prefix = "";
  state.source.selected = null;
  state.source.session = null;
  renderProviderTabs();
  await loadSourceItems("");
}

function renderRecentInputs() {
  const inputs = state.graph?.inputs || [];
  const host = $("#recent-input-list");
  if (!inputs.length) {
    host.textContent = "NONE";
    return;
  }
  host.innerHTML = "";
  for (const input of inputs.slice().reverse().slice(0, 12)) {
    const row = document.createElement("div");
    row.className = "recent-input";
    const name = document.createElement("b");
    name.textContent = input.relativePath;
    const meta = document.createElement("span");
    meta.textContent = [input.camera && input.camera.toUpperCase(), input.provider, input.boundNode]
      .filter(Boolean)
      .join(" → ");
    row.append(name, meta);
    host.appendChild(row);
  }
}

function renderFeedCards(feeds) {
  const host = $("#feed-strip");
  host.innerHTML = "";
  if (!feeds.length) {
    host.innerHTML = `<div class="feed-empty mono">NO CANONICAL CAMERA FEEDS IN INDEX</div>`;
    return;
  }
  for (const feed of feeds) {
    const card = document.createElement("article");
    card.className = "feed-card";
    card.dataset.kind = feed.kind;
    const header = document.createElement("header");
    const topic = document.createElement("strong");
    topic.textContent = feed.family && feed.family !== "camera" ? `${feed.family} · ${feed.topic}` : feed.topic;
    topic.title = feed.topic;
    const count = document.createElement("small");
    count.textContent = `${feed.family} · ${feed.frameCount} messages`;
    header.append(topic, count);
    if (feed.kind === "depth" || feed.kind === "color" || feed.kind === "thermal") {
      const canvas = document.createElement("canvas");
      canvas.dataset.feedCanvas = feed.kind;
      card.append(header, canvas);
    } else {
      const placeholder = document.createElement("div");
      placeholder.className = "feed-placeholder";
      placeholder.textContent = `${feed.schema}\nINDEXED`;
      card.append(header, placeholder);
    }
    host.appendChild(card);
  }
}

function itemSourceType(item) {
  if (item?.sourceType) return item.sourceType;
  if (/\.mcap$/i.test(item?.name || "")) return "mcap";
  if (/\.(mov|mp4|m4v|webm)$/i.test(item?.name || "")) return "video";
  if (/\.srt$/i.test(item?.name || "")) return "metadata";
  return "other";
}

function drawPoseTrack(canvas, cues, currentTime) {
  const poses = cues.filter((cue) => cue.pose);
  if (!canvas || !poses.length) return false;
  const width = 380;
  const height = 180;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.fillStyle = "#030303";
  context.fillRect(0, 0, width, height);
  const xs = poses.map((cue) => cue.pose.east);
  const ys = poses.map((cue) => cue.pose.north);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const scale = Math.min((width - 28) / Math.max(1, maxX - minX), (height - 28) / Math.max(1, maxY - minY));
  const point = (cue) => ({
    x: 14 + (cue.pose.east - minX) * scale,
    y: height - 14 - (cue.pose.north - minY) * scale,
  });
  context.strokeStyle = "rgba(255,255,255,.55)";
  context.lineWidth = 1;
  context.beginPath();
  poses.forEach((cue, index) => {
    const p = point(cue);
    if (index) context.lineTo(p.x, p.y);
    else context.moveTo(p.x, p.y);
  });
  context.stroke();
  const active = poses.reduce((best, cue) =>
    Math.abs(cue.start - currentTime) < Math.abs(best.start - currentTime) ? cue : best, poses[0]);
  const marker = point(active);
  context.fillStyle = "#fff";
  context.beginPath();
  context.arc(marker.x, marker.y, 4, 0, Math.PI * 2);
  context.fill();
  return true;
}

function currentMetadataCue(time) {
  const cues = state.source.metadata;
  return cues.find((cue) => time >= cue.start && time <= cue.end) ||
    cues.reduce((best, cue) => Math.abs(cue.start - time) < Math.abs(best.start - time) ? cue : best, cues[0]);
}

function updateMediaScrub(time) {
  const duration = state.source.video?.duration || state.source.metadata.at(-1)?.end || 0;
  if (duration > 0) $("#feed-timeline").value = String(Math.round((time / duration) * 1000));
  const cue = state.source.metadata.length ? currentMetadataCue(time) : null;
  const data = $("[data-feed-data]");
  if (data) {
    data.textContent = cue
      ? JSON.stringify({ time_s: Number(time.toFixed(3)), pose: cue.pose || null, ...cue.fields, text: cue.text }, null, 2)
      : `time_s: ${time.toFixed(3)}\nNo metadata cue`;
  }
  const pose = $("[data-pose-canvas]");
  if (pose) drawPoseTrack(pose, state.source.metadata, time);
  const osm = $("[data-osm-canvas]");
  if (osm) drawOsmTrack(osm, state.source.metadata, time);
  $("#feed-meta").textContent =
    `TIME ${time.toFixed(2)} / ${duration.toFixed(2)} S` +
    (state.source.metadata.length ? ` · ${state.source.metadata.length} METADATA SAMPLES` : "");
}

function mediaCard(title, detail, className = "") {
  const card = document.createElement("article");
  card.className = `feed-card ${className}`.trim();
  const header = document.createElement("header");
  const heading = document.createElement("strong");
  heading.textContent = title;
  const meta = document.createElement("small");
  meta.textContent = detail;
  header.append(heading, meta);
  card.appendChild(header);
  return card;
}

function cameraRole(item) {
  if (item?.camera && item.camera !== "video") return item.camera;
  if (itemSourceType(item) === "metadata") return "srt";
  if (itemSourceType(item) === "mcap") return "mcap";
  return item?.camera || "video";
}

function takeMembers(item) {
  const related = state.source.related || [];
  const members = item ? [item, ...related.filter((entry) => entry.id !== item.id)] : related;
  const seen = new Set();
  return members.filter((entry) => {
    if (!entry?.id || seen.has(entry.id)) return false;
    seen.add(entry.id);
    return true;
  });
}

function currentArea() {
  return $("#take-area")?.value.trim() || "";
}

function syncTakeAreaControls() {
  const rename = $("#rename-area");
  if (rename) rename.disabled = !state.source.selected || !currentArea();
}

async function suggestTakeArea(metadata) {
  if (state.source.take?.area && !state.source.areaTouched) {
    $("#take-area").value = state.source.take.area;
    syncTakeAreaControls();
    return;
  }
  const point = gpsPoints(metadata || state.source.metadata)[0];
  if (!point || state.source.areaTouched || currentArea()) {
    syncTakeAreaControls();
    return;
  }
  try {
    const body = await apiJson(`/api/geo/area?lat=${encodeURIComponent(point.latitude)}&lon=${encodeURIComponent(point.longitude)}`);
    if (body.area && !state.source.areaTouched && !currentArea()) $("#take-area").value = body.area;
  } catch {
    /* nominatim is optional */
  }
  syncTakeAreaControls();
}

async function renameSelectedTake() {
  const selected = state.source.selected;
  const area = currentArea();
  if (!selected || !area) return;
  $("#rename-area").disabled = true;
  setTransfer(`RENAMING FOLDER · ${area}`);
  try {
    const take = await apiJson("/api/takes/area", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: selected.provider, id: selected.id, area }),
    });
    state.source.take = take;
    if (take.area) $("#take-area").value = take.area;
    setTransfer(`FOLDER ${take.title || area}`);
  } catch (error) {
    setTransfer(`RENAME FAILED · ${error.message}`, true);
  } finally {
    syncTakeAreaControls();
  }
}

async function previewMediaSource(item, previewUrl) {
  const members = takeMembers(item);
  const videos = members.filter((entry) => itemSourceType(entry) === "video");
  const srtItems = members.filter((entry) => itemSourceType(entry) === "metadata");
  const primaryVideo = itemSourceType(item) === "video" ? item : videos[0];
  let srtItem = itemSourceType(item) === "metadata" ? item : null;
  if (!srtItem && primaryVideo) {
    const stem = primaryVideo.name.replace(/\.[^.]+$/, "").toLowerCase();
    srtItem = srtItems.find((candidate) => candidate.name.replace(/\.srt$/i, "").toLowerCase() === stem)
      || (srtItems.length === 1 ? srtItems[0] : null);
  }
  let metadata = [];
  if (srtItem) {
    const metadataUrl = srtItem.id === item.id ? previewUrl : sourceUrl(srtItem.provider, srtItem.id);
    const response = await fetch(metadataUrl);
    if (!response.ok) throw new Error(`metadata read failed: HTTP ${response.status}`);
    metadata = parseSrtMetadata(await response.text());
  }
  state.source.metadata = metadata;
  state.source.mode = itemSourceType(item);
  const host = $("#feed-strip");
  host.innerHTML = "";
  state.source.video = null;
  state.source.videos = [];

  for (const videoItem of (videos.length ? videos : itemSourceType(item) === "video" ? [item] : [])) {
    const role = cameraRole(videoItem).toUpperCase();
    const card = mediaCard(videoItem.name, role, videos.length === 1 ? "wide" : "");
    const video = document.createElement("video");
    video.src = videoItem.id === item.id ? previewUrl : sourceUrl(videoItem.provider, videoItem.id);
    video.controls = true;
    video.muted = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.dataset.camera = cameraRole(videoItem);
    video.onloadedmetadata = () => {
      $("#feed-timeline").disabled = !(video.duration > 0);
      if (video === state.source.video) updateMediaScrub(video.currentTime);
    };
    video.ontimeupdate = () => {
      if (video === state.source.video) updateMediaScrub(video.currentTime);
    };
    card.appendChild(video);
    host.appendChild(card);
    state.source.videos.push(video);
    if (!state.source.video || videoItem.id === item.id) state.source.video = video;
  }

  if (gpsPoints(metadata).length) {
    const fixes = gpsPoints(metadata);
    const card = mediaCard("OSM", `${fixes.length} GPS FIXES`, "wide map");
    const mapHost = document.createElement("div");
    mapHost.className = "osm-host";
    const canvas = document.createElement("canvas");
    canvas.dataset.osmCanvas = "";
    const copy = document.createElement("small");
    copy.className = "osm-copy";
    copy.textContent = "© OpenStreetMap";
    mapHost.append(canvas, copy);
    card.appendChild(mapHost);
    host.appendChild(card);
  } else if (metadata.some((cue) => cue.pose)) {
    const card = mediaCard("POSE TRACK", `${metadata.filter((cue) => cue.pose).length} SRT FIXES`);
    const canvas = document.createElement("canvas");
    canvas.dataset.poseCanvas = "";
    card.appendChild(canvas);
    host.appendChild(card);
  }
  if (metadata.length) {
    const card = mediaCard(srtItem?.name || "METADATA", `${metadata.length} cues · SRT`);
    const data = document.createElement("pre");
    data.className = "feed-data";
    data.dataset.feedData = "";
    card.appendChild(data);
    host.appendChild(card);
  }
  if (!host.children.length) host.innerHTML = `<div class="feed-empty mono">NO PREVIEWABLE VIDEO OR METADATA</div>`;

  const duration = state.source.video?.duration || metadata.at(-1)?.end || 0;
  const timeline = $("#feed-timeline");
  timeline.min = "0";
  timeline.max = "1000";
  timeline.value = "0";
  timeline.disabled = !(duration > 0) && itemSourceType(item) !== "video";
  updateMediaScrub(0);
  $("#use-source").disabled = false;
  const cameras = takeMembers(item).map((entry) => cameraRole(entry).toUpperCase());
  setTransfer(`READY · ${[...new Set(cameras)].join(" + ") || itemSourceType(item).toUpperCase()}` +
    (metadata.length ? ` · ${metadata.length} SRT CUES` : ""));
  $("#use-source").textContent = takeMembers(item).length > 1 ? "USE TAKE" : "USE IN PROJECT";
  await suggestTakeArea(metadata);
}

async function paintCurrentFeedFrame(index) {
  const session = state.source.session;
  if (!session) return;
  const decoded = await decodeFeedFrame(session, index);
  document.querySelectorAll('[data-feed-canvas="color"]').forEach((canvas) => paintRgb(canvas, decoded.color));
  document.querySelectorAll('[data-feed-canvas="thermal"]').forEach((canvas) => paintRgb(canvas, decoded.color));
  document.querySelectorAll('[data-feed-canvas="depth"]').forEach((canvas) => paintDepth(canvas, decoded.depth));
  $("#feed-meta").textContent =
    `FRAME ${decoded.index + 1}/${session.frameCount || 0}` +
    (decoded.timestampMs ? ` · ${new Date(decoded.timestampMs).toISOString()}` : "") +
    ` · ${session.requestLog.length} RANGE REQUESTS`;
}

async function previewSource(item, urlOverride) {
  state.source.selected = item;
  state.source.video?.pause?.();
  (state.source.videos || []).forEach((video) => video.pause?.());
  state.source.video = null;
  state.source.videos = [];
  state.source.metadata = [];
  state.source.related = [];
  state.source.take = null;
  state.source.areaTouched = false;
  state.source.mode = itemSourceType(item);
  renderSourceList();
  $("#capture-title").textContent = item.name;
  $("#use-source").disabled = true;
  $("#use-source").textContent = "USE IN PROJECT";
  $("#take-area").value = "";
  $("#rename-area").disabled = true;
  renderFeedCards([]);
  setTransfer(`READING ${state.source.mode.toUpperCase()}`);
  try {
    if (item.provider && item.id && item.kind !== "folder") {
      try {
        const related = await apiJson(`/api/sources/${encodeURIComponent(item.provider)}/related?id=${encodeURIComponent(item.id)}`);
        state.source.related = (related.items || []).filter((entry) => entry.id !== item.id);
        state.source.take = related.take || null;
        if (state.source.take?.area) $("#take-area").value = state.source.take.area;
      } catch {
        state.source.related = relatedListingFallback(item);
      }
    }
    let previewUrl = urlOverride || sourceUrl(item.provider, item.id);
    if (item.provider === "gcs" && !urlOverride) {
      setTransfer("CACHING GCLOUD SOURCE FOR PREVIEW");
      const cached = await apiJson("/api/sources/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider: "gcs", id: item.id, name: item.name, camera: cameraRole(item) }),
      });
      item.cached = cached;
      previewUrl = sourceUrl("project", cached.relativePath);
    }
    state.source.previewUrl = previewUrl;
    if (state.source.mode !== "mcap") {
      await previewMediaSource(item, previewUrl);
      return;
    }
    const session = await openMcapFeed(previewUrl, { onProgress: setTransfer });
    state.source.session = session;
    renderFeedCards(session.feeds);
    const timeline = $("#feed-timeline");
    timeline.max = String(Math.max(0, session.frameCount - 1));
    timeline.value = "0";
    timeline.disabled = session.frameCount < 2;
    await paintCurrentFeedFrame(0);
    $("#use-source").disabled = false;
    const models = [...new Set(session.feeds.map((feed) => feed.family).filter(Boolean))];
    setTransfer(`READY · ${formatBytes(session.fileSize)} · ${models.join(" + ") || "MCAP"} · ${session.chunkCount} CHUNKS`);
    await suggestTakeArea([]);
  } catch (error) {
    state.source.session = null;
    renderFeedCards([]);
    setTransfer(`PREVIEW FAILED · ${error.message}`, true);
  }
}

function relatedListingFallback(item) {
  const stem = item.name.replace(/\.[^.]+$/, "").toLowerCase();
  return state.source.items.filter((candidate) => {
    if (candidate.id === item.id || candidate.kind === "folder") return false;
    if (itemSourceType(candidate) === "metadata") {
      return candidate.name.replace(/\.srt$/i, "").toLowerCase() === stem;
    }
    if (itemSourceType(item) !== "video" || itemSourceType(candidate) !== "video") return false;
    const otherStem = candidate.name.replace(/\.[^.]+$/, "").toLowerCase();
    return otherStem === stem || cameraRole(candidate) !== cameraRole(item);
  });
}

async function selectSourceItem(item) {
  await previewSource(item);
}

async function cachePickedLocals(selections) {
  const items = [];
  for (const selected of selections) {
    setTransfer(`IMPORTING ${selected.name}`);
    const cached = await apiJson("/api/sources/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ localToken: selected.token, name: selected.name }),
    });
    items.push({
      provider: "project",
      id: cached.relativePath,
      name: selected.name,
      kind: "file",
      bytes: cached.bytes,
      sourceType: itemSourceType({ name: selected.name }),
      cached,
    });
  }
  state.source.items = items;
  renderSourceList();
  const primary = items.find((item) => item.sourceType === "video") ||
    items.find((item) => item.sourceType === "mcap") ||
    items[0];
  if (primary) await previewSource(primary, sourceUrl("project", primary.cached.relativePath));
}

async function useSelectedSource() {
  const selected = state.source.selected;
  if (!selected) return;
  const button = $("#use-source");
  button.disabled = true;
  const members = takeMembers(selected);
  setTransfer(`IMPORTING ${members.map((item) => item.name).join(" + ")}`);
  try {
    const importItem = async (item) => item.cached || apiJson("/api/sources/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: item.provider,
        id: item.id,
        name: item.name,
        camera: cameraRole(item),
      }),
    });
    const added = [];
    for (const item of members) {
      const provenance = await importItem(item);
      added.push({ ...provenance, camera: provenance.camera || cameraRole(item) });
    }
    const byRole = Object.fromEntries(added.map((entry) => [entry.camera || cameraRole({ name: entry.relativePath }), entry]));
    const hasMcap = added.some((entry) => /\.mcap$/i.test(entry.relativePath));
    const boundNode = hasMcap && !added.some((entry) => /\.(mov|mp4|m4v|webm)$/i.test(entry.relativePath))
      ? "mcap-merge"
      : "video-ingest";
    const node = state.graph.nodes.find((entry) => entry.id === boundNode);
    const xt2 = byRole.xt2 || byRole.color || added.find((entry) => /\.(mov|mp4|m4v|webm)$/i.test(entry.relativePath) && entry.camera !== "thermal" && entry.camera !== "z30");
    node.params = {
      ...(node.params || {}),
      ...(xt2 ? { input: xt2.relativePath } : {}),
      ...(byRole.z30 ? { z30: byRole.z30.relativePath } : {}),
      ...(byRole.thermal ? { thermal: byRole.thermal.relativePath } : {}),
      ...(byRole.srt ? { metadata: byRole.srt.relativePath } : {}),
      ...(currentArea() ? { area: currentArea() } : {}),
    };
    if (boundNode === "mcap-merge") {
      const mcaps = added.filter((entry) => /\.mcap$/i.test(entry.relativePath)).map((entry) => entry.relativePath);
      node.params.input = mcaps[0] || node.params.input;
      if (mcaps.length > 1) node.params.alignPair = mcaps.join(",");
    }
    const addedPaths = new Set(added.map((entry) => entry.relativePath));
    state.graph.inputs = (state.graph.inputs || []).filter((input) => !addedPaths.has(input.relativePath));
    state.graph.inputs.push(...added.map((entry) => ({ ...entry, boundNode })));
    setDirty();
    await saveGraph();
    renderRecentInputs();
    selectNode(boundNode);
    setTransfer(`BOUND ${added.map((entry) => `${(entry.camera || "").toUpperCase()} ${entry.relativePath}`.trim()).join(" + ")} → ${boundNode.toUpperCase()}`);
  } catch (error) {
    setTransfer(`IMPORT FAILED · ${error.message}`, true);
  } finally {
    button.disabled = false;
  }
}

async function refreshSources() {
  try {
    const body = await apiJson("/api/sources");
    state.source.statuses = body.providers;
    renderProviderTabs();
    const items = await loadSourceItems("");
    if (!items.length && state.source.provider === "local" && body.providers.find((item) => item.id === "s3")?.ready) {
      await setProvider("s3");
    }
  } catch (error) {
    $("#source-status").textContent = `SOURCE API ERROR · ${error.message}`;
  }
}

function bindFeeds() {
  const drawer = $("#feeds-drawer");
  const toggle = (open) => {
    drawer.classList.toggle("open", open);
    $("#feeds-btn").classList.toggle("active", open);
    $("#feeds-btn").setAttribute("aria-expanded", String(open));
  };
  $("#feeds-btn").onclick = () => toggle(!drawer.classList.contains("open"));
  $("#feeds-close").onclick = () => toggle(false);
  document.querySelectorAll("[data-provider]").forEach((button) => {
    button.onclick = () => setProvider(button.dataset.provider);
  });
  $("#source-up").onclick = () => {
    const current = state.source.prefix;
    if (!current) return;
    const trimmed = current.replace(/\/+$/, "");
    const parent = trimmed.includes("/") ? trimmed.slice(0, trimmed.lastIndexOf("/")) : "";
    loadSourceItems(parent);
  };
  let searchTimer;
  $("#source-search").oninput = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadSourceItems(state.source.prefix), 220);
  };
  $("#local-pick").onclick = async () => {
    try {
      if (window.splatStudio?.pickSources) {
        const selected = await window.splatStudio.pickSources();
        if (selected.length) await cachePickedLocals(selected);
      } else {
        $("#local-upload").click();
      }
    } catch (error) {
      setTransfer(error.message, true);
    }
  };
  $("#local-upload").onchange = async (event) => {
    const files = [...(event.target.files || [])];
    if (!files.length) return;
    try {
      const items = [];
      for (const file of files) {
        setTransfer(`UPLOADING ${file.name}`);
        const provenance = await apiJson(`/api/sources/upload?name=${encodeURIComponent(file.name)}`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        });
        items.push({
          provider: "project",
          id: provenance.relativePath,
          name: file.name,
          sourceType: itemSourceType({ name: file.name }),
          cached: provenance,
        });
      }
      state.source.items = items;
      renderSourceList();
      const primary = items.find((item) => item.sourceType === "video") ||
        items.find((item) => item.sourceType === "mcap") || items[0];
      await previewSource(primary, sourceUrl("project", primary.cached.relativePath));
    } catch (error) {
      setTransfer(error.message, true);
    } finally {
      event.target.value = "";
    }
  };
  $("#feed-timeline").oninput = (event) => {
    if (state.source.mode === "mcap") {
      paintCurrentFeedFrame(Number(event.target.value)).catch((error) => setTransfer(error.message, true));
      return;
    }
    const duration = state.source.video?.duration || state.source.metadata.at(-1)?.end || 0;
    const time = duration * Number(event.target.value) / 1000;
    for (const video of state.source.videos || []) {
      if (video.duration) video.currentTime = Math.min(time, video.duration);
    }
    if (state.source.video && !(state.source.videos || []).includes(state.source.video)) {
      state.source.video.currentTime = time;
    }
    updateMediaScrub(time);
  };
  $("#use-source").onclick = useSelectedSource;
  $("#take-area").oninput = () => {
    state.source.areaTouched = true;
    syncTakeAreaControls();
  };
  $("#rename-area").onclick = () => renameSelectedTake().catch((error) => setTransfer(error.message, true));
  toggle(true);
}

function bindEditor() {
  const canvas = $("#graph-canvas");
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || event.target.closest(".node")) return;
    canvas.classList.add("grabbing");
    const startX = event.clientX;
    const startY = event.clientY;
    const origin = { ...state.view };
    const move = (next) => {
      state.view.x = origin.x + next.clientX - startX;
      state.view.y = origin.y + next.clientY - startY;
      applyView();
    };
    const up = () => {
      canvas.classList.remove("grabbing");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mouseX = event.clientX - rect.left;
      const mouseY = event.clientY - rect.top;
      const nextScale = Math.max(0.25, Math.min(2.2, state.view.k * Math.exp(-event.deltaY * 0.0015)));
      state.view.x = mouseX - (mouseX - state.view.x) * (nextScale / state.view.k);
      state.view.y = mouseY - (mouseY - state.view.y) * (nextScale / state.view.k);
      state.view.k = nextScale;
      applyView();
    },
    { passive: false }
  );
  $("#edge-layer").addEventListener("dblclick", (event) => {
    const edge = event.target.closest(".edge");
    if (!edge || state.editorMode !== "edit") return;
    state.graph.edges = state.graph.edges.filter(
      ([from, to]) => from !== edge.dataset.from || to !== edge.dataset.to
    );
    renderEdges();
    setDirty();
  });
  $("#node-search").addEventListener("input", renderLibrary);
  $("#fit-btn").onclick = fitGraph;
  $("#save-btn").onclick = async () => {
    try {
      await saveGraph();
    } catch (error) {
      $("#job-log").textContent = `Graph save failed: ${error.message || error}`;
    }
  };
  $("#mode-btn").onclick = () => {
    state.editorMode = state.editorMode === "edit" ? "operate" : "edit";
    document.body.dataset.editorMode = state.editorMode;
    $("#mode-btn").textContent = state.editorMode.toUpperCase();
    $("#mode-btn").classList.toggle("active", state.editorMode === "edit");
  };
}

async function boot() {
  try {
    initViewer();
  } catch (error) {
    $("#viewer").innerHTML = `<div class="muted mono" style="padding:12px">3D VIEWER UNAVAILABLE<br>${error.message || error}</div>`;
    console.warn("3D viewer unavailable", error);
  }
  const [health, graph, targets] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/graph").then((r) => r.json()),
    fetch("/api/targets").then((r) => r.json()),
  ]);
  state.graph = graph;
  state.targets = targets;
  document.body.dataset.editorMode = state.editorMode;
  $("#health").textContent = health.ok ? `LOCAL · :${health.port}` : "DOWN";
  bindEditor();
  bindFeeds();
  await refreshState();
  selectNode("viewer");
  setDirty(false);
  renderRecentInputs();
  refreshSources();
  requestAnimationFrame(fitGraph);

  $("#run-btn").onclick = runSelected;
  $("#thermal-btn").onclick = () => window.__arachnidSetThermal(!state.thermalOn);
  $("#artifact-select").onchange = async (e) => {
    const p = e.target.value;
    if (!p) return;
    if (!/\.ply$/i.test(p)) {
      $("#job-log").textContent = `Viewer MVP loads PLY for now. Selected: ${p}`;
      return;
    }
    $("#job-log").textContent = `Loading ${p}…`;
    try {
      await loadPly(`/artifacts/${p}`);
      $("#job-log").textContent = `Loaded ${p}`;
    } catch (err) {
      $("#job-log").textContent = `Load failed: ${err.message || err}`;
    }
  };

  setInterval(refreshState, 5000);
}

boot().catch((err) => {
  $("#health").textContent = "error";
  $("#job-log").textContent = `Startup failed: ${err.message || err}`;
  console.error(err);
});
