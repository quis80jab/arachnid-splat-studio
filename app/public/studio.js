import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

const $ = (sel) => document.querySelector(sel);

const state = {
  graph: null,
  targets: null,
  nodeState: [],
  selected: null,
  thermalOn: false,
  points: null,
  rgbColors: null,
  thermalColors: null,
};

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

function renderGraph() {
  const host = $("#graph");
  host.innerHTML = "";
  for (const n of state.graph.nodes) {
    const st = statusOf(n.id);
    const btn = document.createElement("button");
    btn.className = "node" + (state.selected?.id === n.id ? " selected" : "");
    btn.innerHTML = `<i class="dot ${st}"></i><span class="label">${n.label}</span><span class="where">${n.where}</span>`;
    btn.onclick = () => selectNode(n.id);
    host.appendChild(btn);
  }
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

  $("#params-json").textContent = JSON.stringify(n.params, null, 2);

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

async function boot() {
  initViewer();
  const [health, graph, targets] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/graph").then((r) => r.json()),
    fetch("/api/targets").then((r) => r.json()),
  ]);
  state.graph = graph;
  state.targets = targets;
  $("#health").textContent = health.ok ? "local · :" + (new URL(location.href).port || "8787") : "down";
  await refreshState();
  selectNode("viewer");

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
  console.error(err);
});
