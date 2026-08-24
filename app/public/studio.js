import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

const $ = (sel) => document.querySelector(sel);

let graph = null;
let state = null;
let selectedId = null;
let thermalOn = false;
let cloud = null; // { geometry, rgbColors, thermalColors }

window.__arachnidSetThermal = (on) => {
  thermalOn = !!on;
  window.__arachnidThermalOn = thermalOn;
  applyThermal();
  const btn = $("#thermal-btn");
  if (btn) {
    btn.classList.toggle("on", thermalOn);
    btn.textContent = thermalOn ? "THERMAL ✓" : "THERMAL";
  }
};

function whereColor(where) {
  if (where.includes("l4")) return "#c47a4a";
  if (where.includes("2080")) return "#5b8fd9";
  return "#6b9e78";
}

function layoutNodes(nodes, edges, w, h) {
  // Simple left-to-right layers by longest path from sources
  const ids = nodes.map((n) => n.id);
  const preds = Object.fromEntries(ids.map((id) => [id, []]));
  for (const [a, b] of edges) preds[b]?.push(a);
  const depth = {};
  const visit = (id, d = 0) => {
    depth[id] = Math.max(depth[id] || 0, d);
    for (const [a, b] of edges) if (a === id) visit(b, d + 1);
  };
  ids.filter((id) => !preds[id].length).forEach((id) => visit(id, 0));
  ids.forEach((id) => {
    if (depth[id] == null) depth[id] = 0;
  });
  const cols = {};
  for (const id of ids) (cols[depth[id]] ||= []).push(id);
  const pos = {};
  const maxD = Math.max(...Object.keys(cols).map(Number), 0);
  for (let d = 0; d <= maxD; d++) {
    const col = cols[d] || [];
    col.forEach((id, i) => {
      pos[id] = {
        x: 80 + (d / Math.max(maxD, 1)) * (w - 160),
        y: 60 + ((i + 1) / (col.length + 1)) * (h - 100),
      };
    });
  }
  return pos;
}

function drawGraph() {
  const canvas = $("#graph");
  if (!graph || !canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pos = layoutNodes(graph.nodes, graph.edges, w, h);
  canvas._nodePos = pos;

  ctx.strokeStyle = "#2a323a";
  ctx.lineWidth = 1.5;
  for (const [a, b] of graph.edges) {
    if (!pos[a] || !pos[b]) continue;
    ctx.beginPath();
    ctx.moveTo(pos[a].x + 54, pos[a].y);
    ctx.lineTo(pos[b].x - 54, pos[b].y);
    ctx.stroke();
  }

  const statusMap = Object.fromEntries((state?.nodes || []).map((n) => [n.id, n.status]));
  for (const n of graph.nodes) {
    const p = pos[n.id];
    if (!p) continue;
    const selected = n.id === selectedId;
    ctx.fillStyle = "#1c2329";
    ctx.strokeStyle = selected ? "#c4a35a" : whereColor(n.where);
    ctx.lineWidth = selected ? 2.5 : 1.5;
    roundRect(ctx, p.x - 54, p.y - 22, 108, 44, 6);
    ctx.fill();
    ctx.stroke();

    const st = statusMap[n.id] || "idle";
    ctx.fillStyle = st === "done" || st === "ready" ? "#6b9e78" : "#8b969f";
    ctx.beginPath();
    ctx.arc(p.x - 40, p.y - 8, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#e8ecef";
    ctx.font = "600 11px IBM Plex Sans, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(n.label.length > 14 ? n.label.slice(0, 13) + "…" : n.label, p.x, p.y + 2);
    ctx.fillStyle = "#8b969f";
    ctx.font = "10px IBM Plex Sans, system-ui, sans-serif";
    ctx.fillText(n.where, p.x, p.y + 15);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function renderNodeList() {
  const el = $("#node-list");
  const statusMap = Object.fromEntries((state?.nodes || []).map((n) => [n.id, n.status]));
  el.innerHTML = graph.nodes
    .map((n) => {
      const st = statusMap[n.id] || "idle";
      return `<button type="button" class="node-btn ${n.id === selectedId ? "active" : ""}" data-id="${n.id}">
        <span class="status-dot ${st}"></span>${n.label}
        <span class="where">${n.where}</span>
      </button>`;
    })
    .join("");
  el.querySelectorAll(".node-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectNode(btn.dataset.id));
  });
}

function selectNode(id) {
  selectedId = id;
  const n = graph.nodes.find((x) => x.id === id);
  if (!n) return;
  renderNodeList();
  drawGraph();
  $("#panel-title").textContent = n.label;
  const body = $("#panel-body");
  body.classList.remove("muted");
  body.innerHTML = `
    <div class="field">
      <label>where (dispatch target)</label>
      <select id="where-sel">
        ${n.whereOptions.map((w) => `<option value="${w}" ${w === n.where ? "selected" : ""}>${w}</option>`).join("")}
      </select>
    </div>
    <div class="field">
      <label>params</label>
      <textarea id="params-ed" rows="7">${JSON.stringify(n.params, null, 2)}</textarea>
    </div>
    <p class="hint">Corpus: <code>${n.corpus}</code></p>
    <div class="actions">
      <button type="button" id="run-btn" ${n.run ? "" : "disabled"}>Run (stub)</button>
      <button type="button" class="secondary" id="save-params">Apply</button>
    </div>
  `;
  $("#pre-view").textContent = n.viewer?.pre || "—";
  $("#post-view").textContent = n.viewer?.post || "—";
  const gate = $("#gate-chip");
  if (n.gate) {
    gate.hidden = false;
    gate.textContent = `Gate: ${n.gate}`;
  } else gate.hidden = true;

  $("#where-sel").addEventListener("change", (e) => {
    n.where = e.target.value;
    drawGraph();
    renderNodeList();
  });
  $("#save-params").addEventListener("click", () => {
    try {
      n.params = JSON.parse($("#params-ed").value);
      logLine(`params applied · ${n.id}`);
    } catch (err) {
      logLine(`params JSON error: ${err.message}`);
    }
  });
  $("#run-btn")?.addEventListener("click", () => runNode(n));
}

function logLine(msg) {
  const el = $("#job-log");
  el.hidden = false;
  el.textContent = `[${new Date().toISOString().slice(11, 19)}] ${msg}\n` + el.textContent;
}

async function runNode(n) {
  logLine(`submit ${n.id} → where=${n.where}`);
  const res = await fetch("/api/dispatch/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodeId: n.id, where: n.where, params: n.params }),
  });
  const job = await res.json();
  logLine(`job ${job.id} · ${job.status} · target=${job.target?.id}${job.target?.host ? "@" + job.target.host : ""}`);
  if (job.note) logLine(job.note);
  const poll = async () => {
    const r = await fetch(`/api/dispatch/job/${job.id}`);
    const j = await r.json();
    logLine(`job ${j.id} → ${j.status}`);
    if (j.status === "stub-complete" || j.status?.includes("complete")) return;
    setTimeout(poll, 500);
  };
  setTimeout(poll, 500);
}

/* —— 3D viewer (stripped PLY + thermal appearance) —— */
const view = {
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  points: null,
};

function initViewer() {
  const canvas = $("#view3d");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090b);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 5000);
  camera.position.set(0, 1.2, 3.5);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 0.85));
  const grid = new THREE.GridHelper(10, 20, 0x1c242c, 0x141a20);
  scene.add(grid);
  view.renderer = renderer;
  view.scene = scene;
  view.camera = camera;
  view.controls = controls;

  const resize = () => {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  window.addEventListener("resize", resize);
  resize();

  const tick = () => {
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  };
  tick();
}

function synthesizeThermal(rgb) {
  // Appearance-only recolor: map luminance → warm palette (stand-in until boresight thermal lands)
  const out = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i += 3) {
    const y = 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
    out[i] = Math.min(1, y * 1.4 + 0.15);
    out[i + 1] = y * 0.45;
    out[i + 2] = Math.max(0, 0.55 - y);
  }
  return out;
}

function applyThermal() {
  if (!cloud || !view.points) return;
  const attr = view.points.geometry.getAttribute("color");
  const src = thermalOn ? cloud.thermalColors : cloud.rgbColors;
  attr.array.set(src);
  attr.needsUpdate = true;
}

function setCloudGeometry(geometry) {
  if (view.points) {
    view.scene.remove(view.points);
    view.points.geometry.dispose();
    view.points.material.dispose();
  }
  if (!geometry.getAttribute("color")) {
    const n = geometry.getAttribute("position").count;
    const c = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      c[i * 3] = 0.75;
      c[i * 3 + 1] = 0.78;
      c[i * 3 + 2] = 0.82;
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(c, 3));
  }
  geometry.computeBoundingBox();
  geometry.center();
  const rgb = new Float32Array(geometry.getAttribute("color").array);
  cloud = { geometry, rgbColors: rgb, thermalColors: synthesizeThermal(rgb) };
  const mat = new THREE.PointsMaterial({ size: 0.02, vertexColors: true, sizeAttenuation: true });
  view.points = new THREE.Points(geometry, mat);
  view.scene.add(view.points);
  applyThermal();
  const box = geometry.boundingBox;
  const size = new THREE.Vector3();
  box.getSize(size);
  const max = Math.max(size.x, size.y, size.z, 0.5);
  view.camera.position.set(max * 0.8, max * 0.55, max * 1.4);
  view.controls.target.set(0, 0, 0);
  view.controls.update();
}

async function loadPlyUrl(url) {
  logLine(`load ${url}`);
  const loader = new PLYLoader();
  const geometry = await loader.loadAsync(url);
  setCloudGeometry(geometry);
}

async function loadPlyFile(file) {
  const url = URL.createObjectURL(file);
  try {
    await loadPlyUrl(url);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function fillArtifacts() {
  const sel = $("#artifact-select");
  const arts = (state?.artifacts || []).filter((a) => /\.(ply|spz|sog)$/i.test(a.path));
  sel.innerHTML =
    `<option value="">site artifacts (${arts.length})</option>` +
    arts.map((a) => `<option value="${a.path}">${a.path}</option>`).join("");
}

async function boot() {
  initViewer();
  const [g, s, h] = await Promise.all([
    fetch("/api/graph").then((r) => r.json()),
    fetch("/api/state").then((r) => r.json()),
    fetch("/api/health").then((r) => r.json()),
  ]);
  graph = g;
  state = s;
  $("#site-path").textContent = `site: ${h.site}`;
  $("#health").textContent = `ok · :${h.port}`;
  renderNodeList();
  drawGraph();
  fillArtifacts();

  $("#graph").addEventListener("click", (ev) => {
    const canvas = $("#graph");
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const pos = canvas._nodePos || {};
    for (const n of graph.nodes) {
      const p = pos[n.id];
      if (!p) continue;
      if (Math.abs(x - p.x) < 54 && Math.abs(y - p.y) < 22) {
        selectNode(n.id);
        return;
      }
    }
  });
  window.addEventListener("resize", drawGraph);

  $("#thermal-btn").addEventListener("click", () => {
    window.__arachnidSetThermal(!thermalOn);
  });
  $("#ply-input").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) loadPlyFile(f);
  });
  $("#artifact-select").addEventListener("change", (e) => {
    if (e.target.value) loadPlyUrl(`/artifacts/${e.target.value}`);
  });

  // Demo cloud so the viewer isn't empty on first open
  makeDemoCloud();
}

function makeDemoCloud() {
  const n = 4000;
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = i / n;
    const a = t * Math.PI * 6;
    pos[i * 3] = Math.cos(a) * (0.6 + t);
    pos[i * 3 + 1] = (t - 0.5) * 2;
    pos[i * 3 + 2] = Math.sin(a) * (0.6 + t);
    col[i * 3] = 0.45 + 0.4 * t;
    col[i * 3 + 1] = 0.55;
    col[i * 3 + 2] = 0.75 - 0.3 * t;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  setCloudGeometry(g);
}

boot().catch((err) => {
  console.error(err);
  $("#health").textContent = String(err.message || err);
});
