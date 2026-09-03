import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import {
  MAX_FEED_THUMBS,
  decodeFeedFrame,
  openBagFeed,
  openMcapFeed,
  paintDepth,
  paintModelOverlay,
  paintRgb,
  paintWireFrame,
  thumbnailForFeed,
} from "./mcap-feeds.js";
import { firstAth1Frame, isThermalBinName } from "./ath1.js";
import {
  boundInputs,
  imageArtifacts,
  inspectorFrameSet,
  inspectorKind,
  plyArtifacts,
} from "./node-frames.js";
import { modelsSnapshot, mountModelsPanel, runtimeSnapshot } from "./models-panel.js";
import { modelCardFields, probeState, runtimeLine } from "./model-cards.js";
import { frameReadout, summaryFramePaths, summaryModelLine, totalsLine } from "./segment-summary.js";
import { parseSrtMetadata } from "./srt-metadata.js";
import {
  adoptSavedCombine,
  decorateSourceRow,
  initCombine,
  renderCombineInspector,
} from "./combine.js";
import { drawOsmTrack, gpsPoints } from "./osm-map.js";
import { mountOutputSurface } from "./output-view.js";
import { mountStageBar } from "./bottom-bar.js";
import { pollDelay, statusLabel, statusTone } from "./status.js";
import { mountSplitters } from "./splitters.js";
import { mountFileMenu } from "./file-menu.js";
import { feedsOpenDefault, railNodeIdFrom } from "./inspector-ux.js";
import { initInputPicker, inputSlotsFor, openInputPicker, paramChip } from "./input-picker.js";
import { initNodeMenu, openNodeMenu } from "./context-menu.js";
import { appendVideos, initVideoList, renderVideoList } from "./video-list.js";
import { detectGaussianSplat, parseGaussianSplatBuffer } from "./gaussian-ply.js";

const $ = (sel, root = document) => root.querySelector(sel);

// Display budget for a trained 3DGS splat. Above this the reader subsamples
// uniformly by stride and the status line says so — never a silent thin.
const MAX_SPLAT_POINTS = 2_000_000;
const HEADER_SNIFF_BYTES = 1 << 18;

function fmtBytes(n) {
  if (!Number.isFinite(n)) return "?";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function fmtCount(n) {
  return Number(n).toLocaleString();
}

function setViewerStatus(text) {
  const el = $("#viewer-status");
  if (el) el.textContent = text;
}

/** Fetch a URL to an ArrayBuffer, reporting byte progress as it streams in. */
async function fetchArrayBufferWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch failed: ${res.status} ${res.statusText}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !res.body.getReader) {
    // No streaming support (e.g. a fetch polyfill) — fall back to one shot.
    return res.arrayBuffer();
  }
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress?.(received, total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out.buffer;
}

const state = {
  graph: null,
  targets: null,
  nodeState: [],
  selected: null,
  thermalOn: false,
  appearance: "rgb",
  points: null,
  rgbColors: null,
  thermalColors: null,
  depthColors: null,
  inspector: { nodeId: null, gen: 0, session: null, images: { pre: [], post: [] }, overlay: false, index: 0, segSummary: null },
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
    previewGen: 0,
    previewAbort: null,
  },
};

const NODE_W = 220;
const NODE_H = 88;
const nodeEls = new Map();

/** The OUTPUT tab + RUN REPORT surface; wired in boot(). */
let output = null;

const FEEDS_OPEN_KEY = "arachnid.splat-studio.feeds-open";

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
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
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
  const key = new THREE.DirectionalLight(0xffffff, 0.55);
  key.position.set(2, 4, 3);
  scene.add(key);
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
  state.depthColors = null;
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

function buildDepthColors(geom) {
  const pos = geom.getAttribute("position");
  const out = new Float32Array(pos.count * 3);
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const span = Math.max(1e-6, maxY - minY);
  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getY(i) - minY) / span;
    out[i * 3] = t;
    out[i * 3 + 1] = 0.25 + (1 - t) * 0.45;
    out[i * 3 + 2] = 1 - t * 0.85;
  }
  return out;
}

function applyAppearance(mode) {
  const next = mode === "thermal" || mode === "depth" ? mode : "rgb";
  state.appearance = next;
  state.thermalOn = next === "thermal";
  $("#thermal-btn").classList.toggle("on", next === "thermal");
  $("#thermal-btn").textContent = next === "thermal" ? "THERMAL ✓" : "THERMAL";
  const depthBtn = $("#depth-btn");
  if (depthBtn) {
    depthBtn.classList.toggle("on", next === "depth");
    depthBtn.textContent = next === "depth" ? "DEPTH ✓" : "DEPTH";
  }
  if (!state.points || !state.rgbColors) return;
  const attr = state.points.geometry.getAttribute("color");
  const src = next === "thermal" ? state.thermalColors : next === "depth" ? state.depthColors : state.rgbColors;
  if (!src) return;
  attr.array.set(src);
  attr.needsUpdate = true;
}

function applyThermal(on) {
  applyAppearance(on ? "thermal" : "rgb");
}

window.__arachnidSetThermal = (on) => applyThermal(!!on);

async function loadPly(url) {
  clearCloud();
  setViewerStatus(`fetching ${url.split("/").pop()}…`);
  let buffer;
  try {
    buffer = await fetchArrayBufferWithProgress(url, (received, total) => {
      setViewerStatus(total ? `fetching ${fmtBytes(received)} / ${fmtBytes(total)}…` : `fetching ${fmtBytes(received)}…`);
    });
  } catch (error) {
    setViewerStatus(`fetch failed: ${error.message || error}`);
    throw error;
  }

  // Sniff the header (a few KB) for the 3DGS gaussian-splat layout — xyz +
  // f_dc_0..2 (+ opacity/scale/rot/f_rest_*) and NO red/green/blue. three's
  // stock PLYLoader parses that layout fine but never finds a color
  // property, so a trained splat rendered as an invisible gray-on-black
  // point cloud (or worse: choked on ~60 float properties × 1.5M vertices
  // materialized into one JS object per vertex). Standard PLYs — anything
  // carrying real red/green/blue, or a mesh with faces — are unaffected and
  // keep going through PLYLoader exactly as before.
  const sniff = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, HEADER_SNIFF_BYTES));
  const gaussianLayout = detectGaussianSplat(sniff);

  let geom;
  try {
    if (gaussianLayout) {
      setViewerStatus("parsing 3DGS splat…");
      const parsed = await parseGaussianSplatBuffer(buffer, {
        maxPoints: MAX_SPLAT_POINTS,
        onProgress: (done, total) => setViewerStatus(`parsing ${fmtCount(done)} / ${fmtCount(total)} splats…`),
      });
      geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(parsed.positions, 3));
      geom.setAttribute("color", new THREE.BufferAttribute(parsed.colors, 3));
      geom.userData.gaussianSplat = true;
      geom.userData.splatCount = parsed.count;
      geom.userData.splatTotal = parsed.total;
      geom.userData.splatSubsampled = parsed.subsampled;
    } else {
      setViewerStatus("parsing PLY…");
      const loader = new PLYLoader();
      geom = loader.parse(buffer);
    }
  } catch (error) {
    setViewerStatus(`parse failed: ${error.message || error}`);
    throw error;
  }

  // Gaussian splats are point clouds by construction — computeVertexNormals
  // treats non-indexed geometry as flat triangles (every 3 vertices), which
  // is meaningless here and would burn real time over a million-plus points
  // for a normal attribute nothing reads (PointsMaterial ignores it).
  if (!gaussianLayout && !geom.getAttribute("normal")) geom.computeVertexNormals();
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
  state.depthColors = buildDepthColors(geom);

  const hasFaces = Boolean(geom.index && geom.index.count > 0);
  const mat = hasFaces
    ? new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.82, metalness: 0.04, side: THREE.DoubleSide })
    : new THREE.PointsMaterial({
      size: 0.012,
      vertexColors: true,
      sizeAttenuation: true,
    });
  const pts = hasFaces ? new THREE.Mesh(geom, mat) : new THREE.Points(geom, mat);
  geom.computeBoundingBox();
  const box = geom.boundingBox;
  const center = new THREE.Vector3();
  box.getCenter(center);
  const size = new THREE.Vector3();
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const scale = 2.2 / maxDim;
  pts.scale.setScalar(scale);
  // Object3D composes position + scale as worldPos = position + scale*localPos,
  // so the recentering offset has to be pre-scaled too — otherwise (as found
  // loading a real trained splat, whose raw coordinates span thousands of
  // units) the centroid lands far outside the camera frustum and the canvas
  // looks silently empty even though the geometry loaded correctly.
  pts.position.copy(center).multiplyScalar(-scale);

  viewer.root.add(pts);
  state.points = pts;
  applyAppearance(state.appearance);
  viewer.camera.position.set(2.2, 1.4, 2.8);
  viewer.controls.target.set(0, 0, 0);
  viewer.controls.update();

  if (gaussianLayout) {
    const { splatCount, splatTotal, splatSubsampled } = geom.userData;
    setViewerStatus(
      splatSubsampled
        ? `showing ${fmtCount(splatCount)} of ${fmtCount(splatTotal)} splats (subsampled)`
        : `${fmtCount(splatCount)} splats`
    );
  } else {
    const n = geom.getAttribute("position")?.count || 0;
    setViewerStatus(hasFaces ? `mesh · ${fmtCount(n)} vertices` : `${fmtCount(n)} points`);
  }
}

function statusOf(id) {
  return state.nodeState.find((n) => n.id === id)?.status || "idle";
}

/** The FILE menu; wired in boot(). */
let fileMenu = null;

function setDirty(dirty = true) {
  state.dirty = dirty;
  const save = $("#save-btn");
  save.textContent = dirty ? "● SAVE GRAPH" : "SAVED";
  save.classList.toggle("active", dirty);
  // The dot on the pipeline title is the same fact, shown where the
  // document's name is.
  fileMenu?.render();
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

/** The bottom stage bar; wired in boot(). */
let stageBar = null;

function renderStageBar() {
  stageBar?.render(state.graph, state.nodeState, state.selected?.id || null);
}

/** Select a node and bring it into view on the canvas — the bar's contract. */
function focusNode(id) {
  const node = state.graph?.nodes.find((n) => n.id === id);
  if (!node) return;
  selectNode(id);
  if (node.position) centerNode(node);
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
      if (target === "segment" || state.selected?.id === "segment") {
        selectNode(state.selected?.id === "segment" ? "segment" : target);
      }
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
      // The input port is where a file enters the pipeline — clicking it asks
      // WHICH file, from the candidates that param can legally take. A stage
      // that only consumes upstream artifacts has no slots and stays inert.
      const inPort = $(".port.in", el);
      const slots = inputSlotsFor(node);
      inPort.classList.toggle("pickable", slots.length > 0);
      inPort.title = slots.length
        ? `choose input · ${slots.map((slot) => slot.label).join(" / ")}`
        : "upstream artifacts only — nothing to choose here";
      el.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        selectNode(node.id);
        openNodeMenu(node.id, event.clientX, event.clientY);
      });
      if (slots.length) {
        inPort.addEventListener("click", (event) => {
          event.stopPropagation();
          selectNode(node.id);
          openInputPicker(node.id, slots[0].key, { x: event.clientX, y: event.clientY }).catch((error) => {
            $("#job-log").textContent = `Picker failed: ${error.message || error}`;
          });
        });
      }
      host.appendChild(el);
      nodeEls.set(node.id, el);
      positionNode(node);
    }
  }
  for (const node of state.graph.nodes) {
    const el = nodeEls.get(node.id);
    const status = statusOf(node.id);
    const tone = statusTone(status);
    el.className = `node ${tone}${state.selected?.id === node.id ? " selected" : ""}`;
    $(".status-dot", el).className = `status-dot ${tone}`;
    $(".node-title", el).textContent = node.label;
    $(".node-where", el).textContent = node.where;
    $(".node-body span", el).textContent = node.viewer?.post || "artifact";
    const badge = $(".node-body strong", el);
    badge.className = `node-status ${tone}`;
    badge.textContent = statusLabel(status);
  }
  renderEdges();
  renderStageBar();
  if (state.selected) renderInspectorStatus(statusOf(state.selected.id));
}

// The graph is re-fitted, not left where it was, when the canvas changes
// size: a splitter drag that halves the width would otherwise leave the
// pipeline hanging off the edge. Debounced so a drag costs one fit, not sixty.
let canvasFitTimer = null;
function scheduleCanvasFit() {
  clearTimeout(canvasFitTimer);
  canvasFitTimer = setTimeout(() => {
    if (state.graph) fitGraph();
  }, 120);
}

function observeCanvasSize() {
  const canvas = $("#graph-canvas");
  if (!canvas || typeof ResizeObserver !== "function") return;
  let first = true;
  new ResizeObserver(() => {
    // The observer fires once on attach; that is the initial layout, not a
    // resize, and boot already fits the graph itself.
    if (first) {
      first = false;
      return;
    }
    scheduleCanvasFit();
  }).observe(canvas);
}

function centerNode(node) {
  const canvas = $("#graph-canvas");
  state.view.x = canvas.clientWidth / 2 - (node.position.x + NODE_W / 2) * state.view.k;
  state.view.y = canvas.clientHeight / 2 - (node.position.y + NODE_H / 2) * state.view.k;
  applyView();
}

function fitGraph() {
  if (!state.graph?.nodes.length) return;
  // Positions are seeded by the first renderGraph; a resize that lands before
  // it (the splitters apply their stored sizes during boot) has nothing to
  // fit yet.
  if (!state.graph.nodes.every((node) => Number.isFinite(node.position?.x))) return;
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
    // The mcap-merge videos list has its own surface below the form.
    if (node.id === "mcap-merge" && key === "videos") continue;
    // A path-valued param is chosen, never typed: the picker owns it and
    // renders a named chip in place of the old free-text box.
    const chip = paramChip(node, key, value);
    if (chip) {
      host.appendChild(chip);
      continue;
    }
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
  // mcap-merge takes N videos: the ordered list, then the tray's slot view.
  renderVideoList(host, node);
  renderCombineInspector(host, node);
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

function paneShell(label) {
  const wrap = document.createElement("div");
  wrap.className = "inspector-pane";
  wrap.innerHTML =
    `<div class="bind-label">${label}</div>` +
    `<div class="inspector-strip" data-inspector-strip></div>` +
    `<canvas class="inspector-frame" data-inspector-frame hidden></canvas>` +
    `<input type="range" class="inspector-scrub" min="0" max="0" value="0" disabled />` +
    `<div class="inspector-meta muted" data-inspector-meta></div>` +
    `<div class="inspector-readout mono" data-inspector-readout></div>` +
    `<div class="inspector-files" data-inspector-files></div>`;
  return wrap;
}

function setPaneFiles(pane, paths, empty) {
  const host = pane.querySelector("[data-inspector-files]");
  host.innerHTML = listHtml(paths, empty);
  host.querySelectorAll("[data-art]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      loadPly(`/artifacts/${a.dataset.art}`);
    });
  });
}

function setPaneImages(pane, paths, side) {
  const strip = pane.querySelector("[data-inspector-strip]");
  strip.innerHTML = "";
  const images = imageArtifacts(paths);
  images.slice(0, 24).forEach((rel, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "inspector-thumb";
    btn.dataset.idx = String(i);
    btn.dataset.side = side;
    const img = document.createElement("img");
    img.src = `/artifacts/${rel}`;
    img.alt = rel;
    btn.appendChild(img);
    btn.onclick = () => paintInspectorIndex(i);
    strip.appendChild(btn);
  });
  return images;
}

function bindInspectorScrub(pane, max) {
  const scrub = pane.querySelector(".inspector-scrub");
  scrub.max = String(Math.max(0, max));
  scrub.value = "0";
  scrub.disabled = max < 1;
  scrub.oninput = (event) => paintInspectorIndex(Number(event.target.value));
  return scrub;
}

function highlightInspectorThumbs(index) {
  document.querySelectorAll(".inspector-thumb").forEach((btn) => {
    btn.classList.toggle("selected", Number(btn.dataset.idx) === index);
  });
}

/** Draw one artifact image into a pane canvas at its own resolution. */
async function paintImageInto(canvas, rel) {
  if (!canvas || !rel) return false;
  const img = new Image();
  img.src = `/artifacts/${rel}`;
  try {
    await img.decode();
  } catch {
    return false;
  }
  canvas.hidden = false;
  canvas.width = img.width;
  canvas.height = img.height;
  canvas.getContext("2d").drawImage(img, 0, 0);
  return true;
}

/**
 * The segment node's per-frame view: source frame on the left, the run's own
 * overlay on the right, and the summary's numbers for that exact frame under
 * the scrubber. Only runs when a real `seg/summary.json` is loaded — without
 * one there is nothing truthful to report.
 */
function paintSegmentReadout(index, count) {
  const summary = state.inspector.segSummary;
  if (!summary) return;
  const frame = (summary.frames || [])[index] || null;
  const post = $("#post-view [data-inspector-readout]");
  const pre = $("#pre-view [data-inspector-readout]");
  if (post) post.textContent = frameReadout(frame);
  if (pre) pre.textContent = frame ? `${frame.image} · ${index + 1}/${count}` : "—";
  const images = state.inspector.images || { pre: [], post: [] };
  paintImageInto($("#pre-view [data-inspector-frame]"), images.pre[index]);
  paintImageInto($("#post-view [data-inspector-frame]"), images.post[index]);
}

async function paintInspectorIndex(index) {
  state.inspector.index = Number(index) || 0;
  const session = state.inspector.session;
  const images = state.inspector.images || { pre: [], post: [] };
  const preCanvas = $("#pre-view [data-inspector-frame]");
  const postCanvas = $("#post-view [data-inspector-frame]");
  if (session) {
    const decoded = await decodeFeedFrame(session, state.inspector.index);
    if (decoded.color) paintRgb(preCanvas, decoded.color);
    else if (decoded.depth) paintDepth(preCanvas, decoded.depth);
    if (state.inspector.overlay) {
      if (decoded.color) paintModelOverlay(postCanvas, decoded.color);
      else if (decoded.depth) paintDepth(postCanvas, decoded.depth);
    } else if (decoded.depth) paintDepth(postCanvas, decoded.depth);
    else if (decoded.color) paintRgb(postCanvas, decoded.color);
    const meta = `FRAME ${decoded.index + 1}/${session.frameCount || 0}`;
    const preMeta = $("#pre-view [data-inspector-meta]");
    const postMeta = $("#post-view [data-inspector-meta]");
    if (preMeta) preMeta.textContent = meta;
    if (postMeta) postMeta.textContent = state.inspector.overlay ? `${meta} · MODEL STUB` : meta;
    document.querySelectorAll(".inspector-scrub").forEach((el) => {
      el.value = String(decoded.index);
    });
    const timeline = $("#feed-timeline");
    if (timeline && !timeline.disabled) timeline.value = String(decoded.index);
    return;
  }
  const count = Math.max(images.pre.length, images.post.length);
  if (!count) return;
  const clamped = Math.max(0, Math.min(count - 1, state.inspector.index));
  highlightInspectorThumbs(clamped);
  document.querySelectorAll(".inspector-scrub").forEach((el) => {
    el.value = String(clamped);
  });
  paintSegmentReadout(clamped, count);
  if (state.inspector.overlay && images.pre[clamped] && postCanvas) {
    const img = new Image();
    img.src = `/artifacts/${images.pre[clamped]}`;
    try {
      await img.decode();
      postCanvas.hidden = false;
      postCanvas.width = img.width;
      postCanvas.height = img.height;
      const ctx = postCanvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      ctx.fillStyle = "rgba(255, 48, 0, 0.28)";
      ctx.fillRect(0, 0, postCanvas.width, postCanvas.height);
    } catch {
      /* overlay is best-effort */
    }
  }
}

async function mountCaptureSession(url, gen, overlay) {
  const session = await openMcapFeed(url);
  if (state.inspector.gen !== gen) return null;
  if (session.deferred) return session;
  state.inspector.session = session;
  state.inspector.overlay = overlay;
  const preCanvas = $("#pre-view [data-inspector-frame]");
  const postCanvas = $("#post-view [data-inspector-frame]");
  if (preCanvas) preCanvas.hidden = false;
  if (postCanvas) postCanvas.hidden = false;
  const max = Math.max(0, (session.frameCount || 1) - 1);
  bindInspectorScrub($("#pre-view .inspector-pane") || $("#pre-view"), max);
  bindInspectorScrub($("#post-view .inspector-pane") || $("#post-view"), max);
  const timeline = $("#feed-timeline");
  if (timeline) {
    timeline.max = String(max);
    timeline.value = "0";
    timeline.disabled = max < 1;
  }
  await paintInspectorIndex(0);
  return session;
}

async function mountInspector(node, bind) {
  const gen = ++state.inspector.gen;
  state.inspector = {
    ...state.inspector,
    gen,
    nodeId: node.id,
    session: null,
    images: { pre: [], post: [] },
    overlay: inspectorKind(node.id) === "model",
    index: 0,
    segSummary: null,
  };
  const frames = inspectorFrameSet(state.graph, node.id, bind);
  const preEl = $("#pre-view");
  const postEl = $("#post-view");
  preEl.classList.remove("muted");
  postEl.classList.remove("muted");
  preEl.innerHTML = "";
  postEl.innerHTML = "";
  const prePane = paneShell(node.viewer?.pre || "pre");
  const postPane = paneShell(node.viewer?.post || "post");
  preEl.appendChild(prePane);
  postEl.appendChild(postPane);
  setPaneFiles(prePane, bind.pre, "no matching inputs yet");
  setPaneFiles(postPane, bind.post, "no matching outputs yet");

  if (node.id === "viewer") {
    prePane.querySelector("[data-inspector-meta]").textContent = "artifact viewer only";
    return;
  }

  if (node.id === "mesh" || node.id === "train") {
    const ply = frames.postPly || frames.prePly;
    if (ply) loadPly(`/artifacts/${ply}`).catch(() => {});
    return;
  }

  if (node.id === "poses" || node.id === "georef") {
    state.inspector.images.pre = setPaneImages(prePane, bind.pre, "pre");
    const ply = frames.postPly;
    if (ply) loadPly(`/artifacts/${ply}`).catch(() => {});
    return;
  }

  if (node.id === "video-ingest") {
    const videos = boundInputs(state.graph, node.id).filter((input) => /\.(mov|mp4|m4v|webm)$/i.test(input.relativePath));
    if (videos[0]) {
      const video = document.createElement("video");
      video.controls = true;
      video.muted = true;
      video.playsInline = true;
      video.src = sourceUrl("project", videos[0].relativePath);
      prePane.querySelector("[data-inspector-strip]").appendChild(video);
    }
    state.inspector.images.post = setPaneImages(postPane, bind.post, "post");
    bindInspectorScrub(postPane, Math.max(0, state.inspector.images.post.length - 1));
    return;
  }

  const sourceNode = node.id === "segment" ? (frames.modelSource || node.id) : node.id;
  const sourceBind = node.id === "segment"
    ? (state.nodeState.find((entry) => entry.id === sourceNode)?.bindings || bind)
    : bind;
  if (node.id === "depth" || node.id === "thermal") {
    state.inspector.images.pre = setPaneImages(prePane, sourceBind.pre, "pre");
    state.inspector.images.post = setPaneImages(postPane, bind.post, "post");
    const count = Math.max(state.inspector.images.pre.length, state.inspector.images.post.length);
    bindInspectorScrub(prePane, Math.max(0, count - 1));
    bindInspectorScrub(postPane, Math.max(0, count - 1));
  }

  if (frames.sourcePath && frames.deferred === "thermal") {
    prePane.querySelector("[data-inspector-meta]").textContent = "THERMAL.BIN · ATH1 SIDECAR · DECODED OUT OF PROCESS";
    try {
      const frame = await firstAth1Frame(sourceUrl("project", frames.sourcePath));
      if (state.inspector.gen !== gen) return;
      if (frame?.jpeg) {
        const img = document.createElement("img");
        img.className = "inspector-ath1";
        img.src = URL.createObjectURL(new Blob([frame.jpeg], { type: "image/jpeg" }));
        prePane.querySelector("[data-inspector-strip]").appendChild(img);
      }
    } catch {
      /* first ATH1 jpeg is optional */
    }
    return;
  }
  if (frames.sourcePath && frames.deferred === "bag") {
    prePane.querySelector("[data-inspector-meta]").textContent = "BAG · IMPORT TO PROJECT · DECODED OUT OF PROCESS";
    return;
  }
  if (frames.sourcePath) {
    const session = await mountCaptureSession(sourceUrl("project", frames.sourcePath), gen, node.id === "segment");
    if (state.inspector.gen !== gen) return;
    if (session?.deferred) {
      prePane.querySelector("[data-inspector-meta]").textContent =
        session.deferred === "no-index"
          ? "NO RANGE INDEX · WILL NOT DOWNLOAD THE FILE INTO THE UI"
          : `${String(session.deferred).toUpperCase()} · DECODED OUT OF PROCESS`;
    }
    return;
  }

  if (node.id === "segment") {
    // A real run's summary is the only thing that knows which frames it
    // touched, so it drives both strips. Without one, fall back to the
    // source images and the honest "nothing has run" overlay.
    const summary = await fetchSegmentSummary();
    if (state.inspector.gen !== gen) return;
    if (summary) {
      state.inspector.segSummary = summary;
      state.inspector.overlay = false;
      const paths = summaryFramePaths(summary);
      state.inspector.images.pre = setPaneImages(prePane, paths.pre, "pre");
      state.inspector.images.post = setPaneImages(postPane, paths.post, "post");
      const count = Math.max(paths.pre.length, 1);
      bindInspectorScrub(prePane, count - 1);
      bindInspectorScrub(postPane, count - 1);
      prePane.querySelector("[data-inspector-meta]").textContent = `${summary.images_dir || "images"} · ${count} PROCESSED`;
      postPane.querySelector("[data-inspector-meta]").textContent = totalsLine(summary);
      renderModelSection(node);
      await paintInspectorIndex(0);
      return;
    }
    const srcImages = imageArtifacts(sourceBind.post).length ? sourceBind.post : sourceBind.pre;
    state.inspector.images.pre = setPaneImages(prePane, srcImages, "pre");
    state.inspector.images.post = setPaneImages(postPane, bind.post, "post");
    postPane.querySelector("[data-inspector-meta]").textContent = "NO seg/summary.json — SEGMENT HAS NOT RUN HERE";
    const count = Math.max(state.inspector.images.pre.length, 1);
    bindInspectorScrub(prePane, count - 1);
    bindInspectorScrub(postPane, count - 1);
    await paintInspectorIndex(0);
  }
}

async function fetchSegmentSummary() {
  try {
    const response = await fetch("/artifacts/seg/summary.json", { cache: "no-store" });
    if (!response.ok) return null;
    const summary = await response.json();
    return Array.isArray(summary?.frames) && summary.frames.length ? summary : null;
  } catch {
    return null;
  }
}

/**
 * The segment node's MODEL section: which model is bound, whether it has been
 * probed, what the runner would use, and what the last run reported. Nothing
 * here is inferred — an unprobed or missing model says exactly that.
 */
function renderModelSection(node) {
  const section = $("#model-section");
  if (!section) return;
  if (node.id !== "segment") {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  const id = String(node.params?.model || "").trim();
  const model = modelsSnapshot().find((entry) => entry.id === id) || null;
  const line = $("#segment-model");
  if (!id) {
    line.textContent = "NO MODEL SELECTED — OPEN MODELS AND PRESS USE FOR SEGMENT";
    line.classList.add("warn");
  } else if (!model) {
    line.textContent = `${id} · NOT FOUND UNDER ANY MODEL ROOT`;
    line.classList.add("warn");
  } else {
    const probe = probeState(model.probe);
    line.textContent = modelCardFields(model)
      .filter(([label]) => ["ID", "TASK", "CLASSES", "IMGSZ", "REFUSED", "PROBE"].includes(label))
      .map(([label, value]) => `${label} ${value}`)
      .join(" · ");
    line.classList.toggle("warn", probe.tone !== "ok");
  }
  $("#segment-runner").textContent = runtimeLine(runtimeSnapshot());
  const summary = state.inspector.segSummary;
  $("#segment-totals").textContent = summary ? `${summaryModelLine(summary)} · ${totalsLine(summary)}` : "NO RUN YET";
}

/** The inspector's own status badge — same four tones as bar and canvas. */
function renderInspectorStatus(status) {
  const badge = $("#node-status");
  if (!badge) return;
  badge.className = `status-chip ${statusTone(status)}`;
  badge.textContent = statusLabel(status);
}

function selectNode(id) {
  const n = state.graph.nodes.find((x) => x.id === id);
  if (!n) return;
  state.selected = n;
  $("#node-title").textContent = n.label;

  const ns = state.nodeState.find((x) => x.id === id);
  renderInspectorStatus(ns?.status);
  const bind = ns?.bindings || { pre: [], post: [], patterns: n.viewer };
  mountInspector(n, bind).catch((error) => {
    $("#job-log").textContent = `Inspector failed: ${error.message || error}`;
  });

  renderParams(n);
  renderModelSection(n);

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
  intro += `\nMeasured result, artifacts, and job log: the OUTPUT tab above.`;
  $("#job-log").textContent = intro;
  output?.select(id);
  renderGraph();
}

/**
 * Ask the server what every stage is doing. The server is the only source of
 * "running" — it reads live job records — so the orange blink on a chip means
 * a job is genuinely in flight, never an optimistic guess by the browser.
 */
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

/**
 * Submit one stage and follow it to a terminal state. Resolves with the
 * finished job so a chain can decide whether to keep going; the log pane and
 * the OUTPUT tab tail it exactly as a single RUN always did.
 */
function runNode(node) {
  const log = $("#job-log");
  log.textContent = `Submitting ${node.id} → where=${node.where}…\n`;
  return fetch("/api/dispatch/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodeId: node.id, where: node.where, params: node.params }),
  })
    .then((response) => response.json())
    .then((res) => {
      if (res.error || res.status === "failed") {
        log.textContent += JSON.stringify(res, null, 2);
        return { status: "failed", error: res.error || "submit refused", nodeId: node.id };
      }
      log.textContent += `job ${res.id} · ${res.status} · target=${res.target?.id}${res.target?.host ? "@" + res.target.host : ""}\n`;
      output?.follow(node.id);
      return new Promise((resolve) => {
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
            output?.refresh();
            if (j.status === "complete" && node.id === "mesh") await loadMeshResult(log);
            resolve({ ...j, nodeId: node.id });
            return;
          }
          setTimeout(poll, 400);
        };
        poll();
      });
    });
}

async function loadMeshResult(log) {
  const bind = state.nodeState.find((entry) => entry.id === "mesh")?.bindings;
  // Real TSDF surface first; the decimated preview only when that is all there is.
  const meshPlys = plyArtifacts(bind?.post || []);
  const ply = meshPlys.find((path) => /(^|\/)mesh\.ply$/i.test(path))
    || meshPlys.find((path) => /preview\.ply$/i.test(path))
    || meshPlys[0];
  if (!ply) return;
  try {
    await loadPly(`/artifacts/${ply}`);
    log.textContent += `\nloaded ${ply}`;
  } catch (error) {
    log.textContent += `\nPLY load failed: ${error.message}`;
  }
}

/**
 * RUN FROM HERE: the stages in dependency order, one at a time. A failure
 * stops the chain where it failed rather than running the rest against an
 * output that was never produced.
 */
async function runNodes(ids) {
  const nodes = ids
    .map((id) => state.graph.nodes.find((node) => node.id === id))
    .filter((node) => node?.run);
  if (!nodes.length) return;
  for (const [index, node] of nodes.entries()) {
    selectNode(node.id);
    const job = await runNode(node);
    if (job.status === "failed") {
      $("#job-log").textContent +=
        `\n\nCHAIN STOPPED at ${node.id} (${index + 1}/${nodes.length})` +
        `${job.error ? `\n${job.error}` : ""}\n` +
        `${nodes.slice(index + 1).map((entry) => entry.id).join(", ") || "nothing"} not run`;
      return;
    }
  }
  if (nodes.length > 1) $("#job-log").textContent += `\n\nCHAIN COMPLETE · ${nodes.map((n) => n.id).join(" → ")}`;
}

async function runSelected() {
  const n = state.selected;
  if (!n?.run) return;
  await runNode(n);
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

/**
 * Put a graph on this site and rebuild the editor around it. Everything goes
 * through PUT /api/graph — the same route SAVE GRAPH uses — so a pipeline file
 * written by an older build is normalised and migrated on the way in rather
 * than trusted as-is.
 */
async function applyGraph(graph, { keepSelection = false } = {}) {
  const response = await fetch("/api/graph", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  });
  const saved = await response.json();
  if (!response.ok) throw new Error(saved.error || `apply failed: HTTP ${response.status}`);
  const selectedId = keepSelection ? state.selected?.id : null;
  state.graph = saved;
  state.selected = null;
  state.graphMounted = false;
  nodeEls.clear();
  adoptSavedCombine(saved);
  setDirty(false);
  await refreshState();
  selectNode(selectedId && saved.nodes.some((node) => node.id === selectedId) ? selectedId : "viewer");
  requestAnimationFrame(fitGraph);
  return saved;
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
      itemSourceType(item) === "thermal" ? "T" :
      itemSourceType(item) === "bag" ? "■" :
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
    // Every row is a potential COMBINE slot fill; the tray decorates it with
    // a checkbox + "→ slot" control while it is open, and nothing otherwise.
    const row = document.createElement("div");
    row.className = "source-row";
    row.appendChild(button);
    decorateSourceRow(row, item);
    host.appendChild(row);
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
  const active = state.source.selected?.cached?.relativePath || state.source.selected?.id;
  for (const input of inputs.slice().reverse().slice(0, 12)) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "recent-input" + (input.relativePath === active ? " selected" : "");
    row.title = "Open this capture in FEEDS";
    const name = document.createElement("b");
    name.textContent = input.relativePath;
    const meta = document.createElement("span");
    meta.textContent = [input.camera && input.camera.toUpperCase(), input.provider, input.boundNode]
      .filter(Boolean)
      .join(" → ");
    row.append(name, meta);
    row.onclick = () => selectRecentInput(input).catch((error) => setTransfer(error.message, true));
    host.appendChild(row);
  }
}

async function selectRecentInput(input) {
  if (!input?.relativePath) return;
  const item = {
    provider: "project",
    id: input.relativePath,
    name: input.relativePath.split("/").pop(),
    kind: "file",
    sourceType: itemSourceType({ name: input.relativePath }),
    camera: input.camera,
    cached: input,
  };
  $("#feeds-drawer")?.classList.add("open");
  $("#feeds-btn")?.classList.add("active");
  $("#feeds-btn")?.setAttribute("aria-expanded", "true");
  await previewSource(item, sourceUrl("project", input.relativePath));
  renderRecentInputs();
}

function renderFeedCards(feeds) {
  const host = $("#feed-strip");
  host.innerHTML = "";
  if (!feeds.length) {
    host.innerHTML = `<div class="feed-empty mono">NO CANONICAL CAMERA FEEDS IN INDEX</div>`;
    return;
  }
  let thumbs = 0;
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
    const canThumb = (feed.kind === "depth" || feed.kind === "color" || feed.kind === "thermal") && thumbs < MAX_FEED_THUMBS;
    if (canThumb) {
      thumbs += 1;
      const canvas = document.createElement("canvas");
      canvas.dataset.feedCanvas = feed.kind;
      canvas.dataset.feedKind = feed.kind;
      canvas.dataset.family = feed.family || "";
      canvas.dataset.feedChannel = String(feed.channelId ?? feed.topic);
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

function isCaptureMode(mode = state.source.mode) {
  return mode === "mcap" || mode === "bag" || mode === "thermal";
}

function itemSourceType(item) {
  if (item?.sourceType) return item.sourceType;
  if (/\.mcap$/i.test(item?.name || "")) return "mcap";
  if (/\.bag$/i.test(item?.name || "")) return "bag";
  if (isThermalBinName(item?.name || "")) return "thermal";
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
  if (itemSourceType(item) === "bag") return "bag";
  if (itemSourceType(item) === "thermal") return "thermal";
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
    let text = await response.text();
    if (text.length > 400_000) text = `${text.slice(0, 300_000)}\n\n${text.slice(-80_000)}`;
    metadata = parseSrtMetadata(text);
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
    video.controls = true;
    video.muted = true;
    video.playsInline = true;
    video.dataset.camera = cameraRole(videoItem);
    const url = videoItem.id === item.id ? previewUrl : sourceUrl(videoItem.provider, videoItem.id);
    const isPrimary = videoItem.id === item.id || (itemSourceType(item) !== "video" && videoItem === videos[0]);
    video.preload = isPrimary ? "metadata" : "none";
    video.onloadedmetadata = () => {
      $("#feed-timeline").disabled = !(video.duration > 0);
      if (video === state.source.video) updateMediaScrub(video.currentTime);
    };
    video.ontimeupdate = () => {
      if (video === state.source.video) updateMediaScrub(video.currentTime);
    };
    if (isPrimary) {
      video.src = url;
    } else {
      const attach = () => { if (!video.getAttribute("src")) video.src = url; };
      if (typeof requestIdleCallback === "function") requestIdleCallback(attach, { timeout: 2500 });
      else setTimeout(attach, 1200);
    }
    card.appendChild(video);
    host.appendChild(card);
    state.source.videos.push(video);
    if (!state.source.video || isPrimary) state.source.video = video;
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
  suggestTakeArea(metadata).catch(() => {});
}

async function paintFeedThumbnails(session, gen = state.source.previewGen) {
  let painted = 0;
  for (const feed of session.feeds || []) {
    if (gen !== state.source.previewGen) return;
    if (painted >= MAX_FEED_THUMBS) break;
    if (feed.kind !== "depth" && feed.kind !== "color" && feed.kind !== "thermal") continue;
    const canvas = document.querySelector(`[data-feed-channel="${CSS.escape(String(feed.channelId ?? feed.topic))}"]`);
    if (!canvas) continue;
    painted += 1;
    try {
      const thumb = await thumbnailForFeed(session, feed);
      if (gen !== state.source.previewGen) return;
      if (thumb?.color) paintRgb(canvas, thumb.color);
      else if (thumb?.depth) paintDepth(canvas, thumb.depth);
    } catch {
      /* topic thumbnail is best-effort */
    }
  }
}

async function paintCurrentFeedFrame(index) {
  const session = state.source.session;
  if (!session) return;
  const decoded = await decodeFeedFrame(session, index);
  const families = new Set(["d455", "realsense", "ipad-lidar"]);
  document.querySelectorAll("[data-feed-kind='color']").forEach((canvas) => {
    if (families.has(canvas.dataset.family)) paintRgb(canvas, decoded.color);
  });
  document.querySelectorAll("[data-feed-kind='thermal']").forEach((canvas) => {
    if (canvas.dataset.family === "d455") paintRgb(canvas, decoded.color);
  });
  document.querySelectorAll("[data-feed-kind='depth']").forEach((canvas) => {
    if (families.has(canvas.dataset.family)) paintDepth(canvas, decoded.depth);
  });
  $("#feed-meta").textContent =
    `FRAME ${decoded.index + 1}/${session.frameCount || 0}` +
    (decoded.timestampMs ? ` · ${new Date(decoded.timestampMs).toISOString()}` : "") +
    ` · ${(session.requestLog || []).length} RANGE REQUESTS`;
}

/**
 * A `.bag` reads like an MCAP now: topics with counts and rates, and a real
 * first frame per camera stream. The decode happens in the main process — see
 * `lib/rosbag.mjs` — so nothing here downloads the capture.
 */
async function previewBagCapture(item, gen) {
  const session = await openBagFeed(item.provider, item.id, { onProgress: setTransfer });
  if (gen !== state.source.previewGen) return true;
  state.source.session = session;
  renderFeedCards(session.feeds);

  const host = $("#feed-strip");
  const header = mediaCard(
    item.name,
    `ROSBAG1 · ${session.index.chunkCount} CHUNKS · ${session.index.durationSec ?? "?"}s · ${session.index.via}`
  );
  const note = document.createElement("div");
  note.className = "feed-placeholder";
  note.textContent = [
    `${session.index.connectionCount} connections · ${session.index.topics.length} topics`,
    session.errors.length ? session.errors.join("\n") : "INDEXED IN PLACE · NO FILE TRANSFER",
  ].join("\n");
  header.appendChild(note);
  host.prepend(header);

  for (const feed of session.feeds) {
    const canvas = document.querySelector(`[data-feed-channel="${CSS.escape(String(feed.topic))}"]`);
    if (!canvas) continue;
    try {
      await paintWireFrame(canvas, session.frames.get(feed.topic));
    } catch {
      /* a first frame is best-effort — the topic row still stands */
    }
    if (gen !== state.source.previewGen) return true;
  }

  $("#feed-timeline").disabled = true;
  $("#feed-meta").textContent =
    `FIRST FRAMES · ${session.frames.size}/${session.feeds.length} TOPICS · ${session.chunksRead ?? 0} CHUNKS INFLATED`;
  $("#use-source").disabled = false;
  $("#use-source").textContent = takeMembers(item).length > 1 ? "USE TAKE" : "USE IN PROJECT";
  const media = session.feeds.filter((feed) => ["color", "depth", "thermal"].includes(feed.kind));
  setTransfer(
    `READY · ${formatBytes(session.fileSize) || "BAG"} · ${media.map((feed) => feed.kind).join(" + ") || "ROSBAG1"} · ` +
      `${session.feeds.length} TOPICS`
  );
  return true;
}

async function previewDeferredCapture(item, previewUrl, session, reason = null) {
  const host = $("#feed-strip");
  host.innerHTML = "";
  const kind = session.deferred === "bag" ? "BAG"
    : session.deferred === "thermal" || state.source.mode === "thermal" ? "THERMAL.BIN"
    : "MCAP";
  const card = mediaCard(item.name, `${kind} · IMPORT TO PROJECT`);
  const note = document.createElement("div");
  note.className = "feed-placeholder";
  note.textContent = reason
    ? `${kind} INDEX FAILED · ${reason}`
    : session.deferred === "no-index"
    ? "NO RANGE INDEX · WILL NOT DOWNLOAD THE FILE INTO THE UI"
    : `${kind} · USE IN PROJECT · DECODED OUT OF PROCESS`;
  card.appendChild(note);
  if (kind === "THERMAL.BIN") {
    try {
      const frame = await firstAth1Frame(previewUrl);
      if (frame?.jpeg) {
        const img = document.createElement("img");
        img.alt = "ATH1 first frame";
        img.src = URL.createObjectURL(new Blob([frame.jpeg], { type: "image/jpeg" }));
        card.appendChild(img);
      }
    } catch {
      /* first ATH1 jpeg is optional */
    }
  }
  host.appendChild(card);
  const timeline = $("#feed-timeline");
  timeline.disabled = true;
  $("#use-source").disabled = false;
  $("#use-source").textContent = takeMembers(item).length > 1 ? "USE TAKE" : "USE IN PROJECT";
  if (reason) setTransfer(`${kind} INDEX FAILED · ${reason} · STILL IMPORTABLE`, true);
  else setTransfer(`READY · ${kind} · DECODED OUT OF PROCESS`);
}

async function previewSource(item, urlOverride) {
  state.source.previewAbort?.abort();
  const abort = new AbortController();
  state.source.previewAbort = abort;
  const gen = (state.source.previewGen += 1);
  state.source.selected = item;
  state.source.video?.pause?.();
  (state.source.videos || []).forEach((video) => video.pause?.());
  state.source.video = null;
  state.source.videos = [];
  state.source.metadata = [];
  state.source.related = [];
  state.source.take = null;
  state.source.group = null;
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
        if (gen !== state.source.previewGen) return;
        state.source.related = (related.items || []).filter((entry) => entry.id !== item.id);
        state.source.take = related.take || null;
        state.source.group = related.group || null;
        if (state.source.take?.area) $("#take-area").value = state.source.take.area;
      } catch {
        // The server decides grouping; with no answer, show no related
        // items rather than guessing in the browser.
        state.source.related = [];
        state.source.group = null;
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
      if (gen !== state.source.previewGen) return;
      item.cached = cached;
      previewUrl = sourceUrl("project", cached.relativePath);
    }
    state.source.previewUrl = previewUrl;
    if (!isCaptureMode()) {
      await previewMediaSource(item, previewUrl);
      return;
    }
    let bagError = null;
    if (state.source.mode === "bag" && item.provider && item.id) {
      try {
        if (await previewBagCapture(item, gen)) return;
      } catch (error) {
        // A bag we cannot index is still importable — fall through to the
        // deferred card, carrying the reason the topic list is missing.
        bagError = error.message;
      }
    }
    const session = await openMcapFeed(previewUrl, { onProgress: setTransfer, signal: abort.signal });
    if (gen !== state.source.previewGen) return;
    state.source.session = session;
    if (session.deferred) {
      await previewDeferredCapture(item, previewUrl, session, bagError);
      return;
    }
    renderFeedCards(session.feeds);
    const timeline = $("#feed-timeline");
    timeline.max = String(Math.max(0, session.frameCount - 1));
    timeline.value = "0";
    timeline.disabled = session.frameCount < 2;
    await paintFeedThumbnails(session, gen);
    if (gen !== state.source.previewGen) return;
    await paintCurrentFeedFrame(0);
    $("#use-source").disabled = false;
    const models = [...new Set(session.feeds.map((feed) => feed.family).filter(Boolean))];
    setTransfer(`READY · ${formatBytes(session.fileSize) || session.format?.toUpperCase() || "CAPTURE"} · ${models.join(" + ") || session.format?.toUpperCase()} · ${session.feeds.length} TOPICS`);
    suggestTakeArea([]).catch(() => {});
  } catch (error) {
    if (gen !== state.source.previewGen) return;
    state.source.session = null;
    renderFeedCards([]);
    setTransfer(`PREVIEW FAILED · ${error.message}`, true);
  }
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
    items.find((item) => item.sourceType === "mcap" || item.sourceType === "bag") ||
    items[0];
  if (primary) await previewSource(primary, sourceUrl("project", primary.cached.relativePath));
}

// Mirror of lib/take-groups.mjs bindingForGroup(), member-level: capture
// files feed mcap-merge, videos + srt feed video-ingest.
const CAPTURE_ROLE_SET = new Set(["bag", "mcap", "thermal-bin", "imu", "pose", "arkit"]);

function nodeForRole(role, relativePath) {
  if (CAPTURE_ROLE_SET.has(role)) return "mcap-merge";
  if (/\.(mcap|bag)$/i.test(relativePath || "") || /thermal\.bin$/i.test(relativePath || "")) return "mcap-merge";
  return "video-ingest";
}

async function useSelectedSource() {
  const selected = state.source.selected;
  if (!selected) return;
  const button = $("#use-source");
  button.disabled = true;
  const members = takeMembers(selected);
  const group = state.source.group;
  const roleFor = (item) => group?.members?.find((member) => member.id === item.id) || null;
  setTransfer(`IMPORTING ${members.map((item) => item.name).join(" + ")}`);
  try {
    const importItem = async (item) => {
      if (item.cached) return item.cached;
      const member = roleFor(item);
      return apiJson("/api/sources/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: item.provider,
          id: item.id,
          name: item.name,
          camera: member?.role || cameraRole(item),
          role: member?.role || cameraRole(item),
          roleSource: member?.roleSource || "filename",
          groupId: group?.groupId || null,
          groupKind: group?.kind || null,
        }),
      });
    };
    const added = [];
    for (const item of members) {
      const provenance = await importItem(item);
      const member = roleFor(item);
      added.push({
        ...provenance,
        camera: provenance.camera || member?.role || cameraRole(item),
        role: provenance.role || member?.role || cameraRole(item),
        roleSource: provenance.roleSource || member?.roleSource || "filename",
        groupId: provenance.groupId || group?.groupId || null,
      });
    }

    // Bind per member: videos + SRT drive video-ingest, capture files drive
    // mcap-merge. A mixed take feeds both nodes at once.
    const bound = added.map((entry) => ({ ...entry, boundNode: nodeForRole(entry.role, entry.relativePath) }));
    const videos = bound.filter((entry) => entry.boundNode === "video-ingest");
    const captures = bound.filter((entry) => entry.boundNode === "mcap-merge");
    const primaryNode = videos.some((entry) => entry.role !== "srt") ? "video-ingest"
      : captures.length ? "mcap-merge" : "video-ingest";

    // First-of-role fills the node params; every member still lands in
    // graph.inputs, so nothing is silently dropped — the runner surfaces
    // duplicate-role conflicts at resolve time.
    const firstOf = (role) => videos.find((entry) => entry.role === role) || null;
    const xt2 = firstOf("xt2") || firstOf("color")
      || videos.find((entry) => entry.role !== "srt" && entry.role !== "thermal" && entry.role !== "z30") || null;
    if (videos.length) {
      const node = state.graph.nodes.find((entry) => entry.id === "video-ingest");
      node.params = {
        ...(node.params || {}),
        ...(xt2 ? { input: xt2.relativePath } : {}),
        ...(firstOf("z30") ? { z30: firstOf("z30").relativePath } : {}),
        ...(firstOf("thermal") ? { thermal: firstOf("thermal").relativePath } : {}),
        ...(firstOf("srt") ? { metadata: firstOf("srt").relativePath } : {}),
        ...(currentArea() ? { area: currentArea() } : {}),
      };
    }
    if (captures.length) {
      const node = state.graph.nodes.find((entry) => entry.id === "mcap-merge");
      node.params = {
        ...(node.params || {}),
        ...(group?.groupId ? { group: group.groupId } : {}),
        ...(currentArea() ? { area: currentArea() } : {}),
      };
      delete node.params.alignPair; // written by old builds, read by nothing
    }

    const addedPaths = new Set(bound.map((entry) => entry.relativePath));
    state.graph.inputs = (state.graph.inputs || []).filter((input) => !addedPaths.has(input.relativePath));
    state.graph.inputs.push(...bound);
    setDirty();
    await saveGraph();
    renderRecentInputs();
    selectNode(primaryNode);
    setTransfer(`BOUND ${bound.map((entry) => `${(entry.role || "").toUpperCase()} ${entry.relativePath}`.trim()).join(" + ")} → ${[...new Set(bound.map((entry) => entry.boundNode))].join(" + ").toUpperCase()}`);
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
  const toggle = (open, remember = true) => {
    drawer.classList.toggle("open", open);
    $("#feeds-btn").classList.toggle("active", open);
    $("#feeds-btn").setAttribute("aria-expanded", String(open));
    if (!remember) return;
    try {
      localStorage.setItem(FEEDS_OPEN_KEY, open ? "1" : "0");
    } catch {
      /* private mode: the drawer still works, it just will not remember */
    }
  };
  $("#feeds-btn").onclick = () => toggle(!drawer.classList.contains("open"));
  $("#feeds-close").onclick = () => toggle(false);
  initCombine({
    state,
    apiJson,
    sourceUrl,
    saveGraph,
    setDirty,
    formatBytes,
    previewSource,
    renderSourceList,
    renderRecentInputs,
    renderParams,
  });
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
        items.find((item) => item.sourceType === "mcap" || item.sourceType === "bag" || item.sourceType === "thermal") || items[0];
      await previewSource(primary, sourceUrl("project", primary.cached.relativePath));
    } catch (error) {
      setTransfer(error.message, true);
    } finally {
      event.target.value = "";
    }
  };
  $("#feed-timeline").oninput = (event) => {
    const index = Number(event.target.value);
    if (state.inspector?.session) {
      paintInspectorIndex(index).catch((error) => setTransfer(error.message, true));
    }
    if (isCaptureMode() && state.source.session && !state.source.session.deferred) {
      paintCurrentFeedFrame(index).catch((error) => setTransfer(error.message, true));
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
  let stored = null;
  try {
    stored = localStorage.getItem(FEEDS_OPEN_KEY);
  } catch {
    stored = null;
  }
  toggle(feedsOpenDefault(stored, state.graph?.inputs?.length || 0), false);
}

/**
 * MODELS → segment. Setting the model is a graph edit like any other, saved
 * straight away so the runner and the panel cannot disagree about which model
 * the stage is bound to.
 */
function bindModels() {
  const controller = mountModelsPanel({
    onUseForSegment: async (id) => {
      const segment = state.graph?.nodes.find((node) => node.id === "segment");
      if (!segment) return;
      segment.params = { ...segment.params, model: id };
      setDirty();
      try {
        await saveGraph();
      } catch (error) {
        $("#job-log").textContent = `Graph save failed: ${error.message || error}`;
      }
      selectNode("segment");
    },
  });
  $("#model-open").onclick = () => controller.open();
  return controller;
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

// GEO panel. Loaded on demand so the tiles renderer and its Draco decoder
// never cost anything in a session that does not open the map.
const geo = { controller: null, mode: "3d", loading: null };

function renderGeoStatus() {
  const el = $("#geo-status");
  if (!el) return;
  const status = geo.controller?.status?.();
  if (!status) {
    el.textContent = "GEO STANDBY";
    return;
  }
  const parts = [
    status.mode.toUpperCase(),
    status.hasKey ? "GOOGLE 3D TILES" : "NO TILES KEY",
    `${status.count} POSES`,
    status.source ? `SRC ${String(status.source).toUpperCase()}` : null,
    status.anchor?.residualRmsM != null ? `ANCHOR ±${status.anchor.residualRmsM}M` : null,
    status.stats || null,
  ].filter(Boolean);
  el.textContent = parts.join(" · ");
}

async function ensureGeoPanel() {
  if (geo.controller) return geo.controller;
  if (geo.loading) return geo.loading;
  geo.loading = (async () => {
    const { mountGeoPanel } = await import("./geo-view.js");
    const controller = await mountGeoPanel($("#geo-panel"));
    geo.controller = controller;
    controller?.setMode?.(geo.mode);
    controller?.onStatus?.(renderGeoStatus);
    renderGeoStatus();
    return controller;
  })().catch((error) => {
    console.warn("GEO panel unavailable", error);
    $("#geo-panel").innerHTML = `<div class="muted mono" style="padding:12px">GEO VIEW UNAVAILABLE<br>${error.message || error}</div>`;
    $("#geo-status").textContent = "GEO FAILED";
    return null;
  });
  return geo.loading;
}

function bindGeo() {
  const setMode = async (mode) => {
    geo.mode = mode;
    $("#geo-3d").classList.toggle("active", mode === "3d");
    $("#geo-2d").classList.toggle("active", mode === "2d");
    (await ensureGeoPanel())?.setMode?.(mode);
    renderGeoStatus();
  };
  $("#geo-3d").onclick = () => setMode("3d");
  $("#geo-2d").onclick = () => setMode("2d");
  $("#geo-expand").onclick = () => {
    const on = document.body.classList.toggle("geo-expanded");
    $("#geo-expand").textContent = on ? "COLLAPSE" : "EXPAND";
    ensureGeoPanel();
  };
  ensureGeoPanel();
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
  stageBar = mountStageBar({
    host: $("#stage-chips"),
    onSelect: (id) => focusNode(id),
  });
  output = mountOutputSurface({
    onLoadPly: (url) => loadPly(url).catch((error) => setViewerStatus(`load failed: ${error.message || error}`)),
    onSelectNode: (id) => focusNode(id),
  });
  // Adjustable windows. The canvas re-fits whenever its box changes, so
  // widening the inspector never pushes the graph off the visible area.
  mountSplitters({ site: health.site, onResize: scheduleCanvasFit });
  observeCanvasSize();
  fileMenu = mountFileMenu({
    button: $("#file-btn"),
    label: $("#pipeline-name"),
    site: health.site,
    getGraph: () => state.graph,
    applyGraph,
    isDirty: () => state.dirty,
    onStatus: (message) => {
      $("#job-log").textContent = message;
    },
  });
  initInputPicker({
    state,
    apiJson,
    saveGraph,
    setDirty,
    renderParams,
    renderRecentInputs,
    selectNode,
    models: () => modelsSnapshot(),
    // The picker's multi-select for mcap-merge lands in the videos list.
    setVideos: (node, bound) => appendVideos(node, bound),
  });
  initVideoList({
    state,
    saveGraph,
    setDirty,
    renderParams,
    openPicker: openInputPicker,
    setStatus: (text) => {
      $("#job-log").textContent = text;
    },
  });
  initNodeMenu({
    state,
    apiJson,
    formatBytes,
    refreshState,
    runNodes,
    report: (text) => {
      $("#job-log").textContent = text;
    },
    focusParams: (nodeId) => {
      selectNode(nodeId);
      const form = $("#params-form");
      form.scrollIntoView({ block: "center", behavior: "smooth" });
      form.classList.add("flash");
      setTimeout(() => form.classList.remove("flash"), 900);
      (form.querySelector("input, button") || form).focus?.();
    },
    openOutputs: (nodeId) => {
      selectNode(nodeId);
      output?.follow(nodeId);
    },
    chooseModel: (nodeId) => openInputPicker(nodeId, "model"),
  });
  bindEditor();
  bindFeeds();
  adoptSavedCombine(graph);
  bindModels();
  bindGeo();
  await refreshState();
  selectNode("viewer");
  setDirty(false);
  renderRecentInputs();
  refreshSources();
  requestAnimationFrame(fitGraph);

  $("#run-btn").onclick = runSelected;
  $("#thermal-btn").onclick = () => applyAppearance(state.appearance === "thermal" ? "rgb" : "thermal");
  $("#depth-btn").onclick = () => applyAppearance(state.appearance === "depth" ? "rgb" : "depth");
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

  // Poll fast while anything is running so the blink tracks the real job,
  // and slowly when the pipeline is quiet.
  (function pollState() {
    setTimeout(async () => {
      try {
        await refreshState();
      } catch (error) {
        console.warn("state refresh failed", error);
      }
      pollState();
    }, pollDelay(state.nodeState));
  })();
}

boot().catch((err) => {
  $("#health").textContent = "error";
  $("#job-log").textContent = `Startup failed: ${err.message || err}`;
  console.error(err);
});
