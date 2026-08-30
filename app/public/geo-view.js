// GEO panel — Google Photorealistic 3D Tiles (full colour) + a top-down 2D
// view of the same scene, with the site's pose track drawn over it.
//
// One scene, two cameras. 3D orbits; 2D is an orthographic camera locked
// north-up with pan/zoom only, so both views read the same tiles, the same
// track, and the same origin.
//
// Frame: everything is ECEF recentred on the site origin. Raw ECEF is ~6.4e6
// metres, which float32 cannot hold at building scale — subtracting the site's
// ECEF is what keeps the tiles from shimmering apart.
//
// No key configured is a supported state: the tiles are skipped, 3D falls back
// to a graticule ground under the track, and 2D falls back to the app's OSM
// raster map. Never a blank panel and never a fabricated globe.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { TilesRenderer } from "3d-tiles-renderer";
import {
  GLTFExtensionsPlugin,
  GoogleCloudAuthPlugin,
  TileCompressionPlugin,
} from "3d-tiles-renderer/plugins";
import { enuBasis, trackBounds, trackColor, wgs84ToEcef } from "./geo-frame.js";
import { drawOsmTrack } from "./osm-map.js";

/** Loading radius around the site. The tileset's coarse bounds are loose, so
 *  the camera frustum is what caps traversal — past this it fetches the planet. */
const SITE_RADIUS_M = 3000;
const TICK_EVERY = 12;
const TILES_ROOT = "https://tile.googleapis.com/v1/3dtiles/root.json";

const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

export async function mountGeoPanel(host) {
  const state = {
    mode: "3d",
    disposed: false,
    config: null,
    track: null,
    tiles: null,
    note: "",
    stats: "",
    attribution: "",
    onStatus: null,
  };

  host.innerHTML = `
    <canvas class="geo-gl"></canvas>
    <canvas class="geo-2d" hidden></canvas>
    <div class="geo-overlay">
      <div class="geo-note mono" hidden></div>
      <div class="geo-attrib mono"></div>
    </div>`;
  const glCanvas = host.querySelector(".geo-gl");
  const flatCanvas = host.querySelector(".geo-2d");
  const noteEl = host.querySelector(".geo-note");
  const attribEl = host.querySelector(".geo-attrib");

  const setNote = (text) => {
    state.note = text || "";
    noteEl.hidden = !state.note;
    noteEl.textContent = state.note;
  };
  const setAttribution = (text) => {
    state.attribution = text || "";
    attribEl.textContent = state.attribution;
  };

  const [config, track] = await Promise.all([
    fetch("/api/geo/config").then((r) => r.json()).catch(() => ({ ok: false, hasKey: false })),
    fetch("/api/geo/track").then((r) => r.json()).catch(() => ({ ok: false, frames: [] })),
  ]);
  if (state.disposed) return null;
  state.config = config;
  state.track = track;

  const frames = Array.isArray(track?.frames) ? track.frames : [];
  const origin = track?.origin || config?.origin || null;

  if (!origin) {
    setNote(track?.note || "NO SITE ORIGIN — RUN GEOREF");
    setAttribution("");
    return {
      setMode() {},
      refresh: () => mountGeoPanel(host),
      status: () => ({ mode: state.mode, source: null, count: 0 }),
      dispose() {
        state.disposed = true;
      },
    };
  }

  /* ---------- scene ---------- */
  const renderer = new THREE.WebGLRenderer({
    canvas: glCanvas,
    antialias: true,
    logarithmicDepthBuffer: true,
  });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050506);
  scene.add(new THREE.AmbientLight(0xffffff, 1.0));
  const sun = new THREE.DirectionalLight(0xffffff, 0.7);
  sun.position.set(1, 2, 1.5);
  scene.add(sun);

  const originEcef = v3(wgs84ToEcef(origin.lat, origin.lon, origin.alt));
  const basis = enuBasis(origin.lat, origin.lon);
  const east = v3(basis.east);
  const north = v3(basis.north);
  const up = v3(basis.up);

  /** ENU metres about the site origin → scene coordinates. */
  const enuToScene = (e, n, u) =>
    new THREE.Vector3()
      .addScaledVector(east, e)
      .addScaledVector(north, n)
      .addScaledVector(up, u);

  const bounds = trackBounds(frames);
  const span = bounds ? Math.max(60, bounds.radius) : 200;

  /* ---------- pose track ---------- */
  const overlay = new THREE.Group();
  scene.add(overlay);

  if (frames.length > 1) {
    const positions = [];
    const colors = [];
    for (let i = 0; i < frames.length - 1; i += 1) {
      const a = frames[i].enu;
      const b = frames[i + 1].enu;
      if (!a || !b) continue;
      const pa = enuToScene(a[0], a[1], a[2]);
      const pb = enuToScene(b[0], b[1], b[2]);
      const ca = trackColor(i / (frames.length - 1));
      const cb = trackColor((i + 1) / (frames.length - 1));
      positions.push(pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
      colors.push(...ca, ...cb);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    overlay.add(
      new THREE.LineSegments(
        geometry,
        new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, depthWrite: false })
      )
    );
    overlay.children[overlay.children.length - 1].renderOrder = 10;
  }

  // Camera ticks. A frustum is only drawn where the track carries a real
  // orientation (sparse_geo); the SRT track has position only, so it gets a
  // plain cross rather than an invented heading.
  const tickSize = Math.max(2, span * 0.02);
  const tickPositions = [];
  const frustum = [
    [0, 0, 0],
    [-0.6, -0.45, 1],
    [0, 0, 0],
    [0.6, -0.45, 1],
    [0, 0, 0],
    [0.6, 0.45, 1],
    [0, 0, 0],
    [-0.6, 0.45, 1],
    [-0.6, -0.45, 1],
    [0.6, -0.45, 1],
    [0.6, -0.45, 1],
    [0.6, 0.45, 1],
    [0.6, 0.45, 1],
    [-0.6, 0.45, 1],
    [-0.6, 0.45, 1],
    [-0.6, -0.45, 1],
  ];
  const cross = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
  ];
  let ticks = 0;
  for (let i = 0; i < frames.length; i += TICK_EVERY) {
    const frame = frames[i];
    if (!frame?.enu) continue;
    const at = enuToScene(frame.enu[0], frame.enu[1], frame.enu[2]);
    ticks += 1;
    if (Array.isArray(frame.q) && frame.q.length === 4) {
      // Camera→world in the sparse ENU frame, then ENU→scene.
      const q = new THREE.Quaternion(frame.q[0], frame.q[1], frame.q[2], frame.q[3]);
      const enuToWorld = new THREE.Matrix4().makeBasis(east, north, up);
      for (const p of frustum) {
        const local = new THREE.Vector3(p[0], p[1], p[2]).multiplyScalar(tickSize).applyQuaternion(q);
        tickPositions.push(...local.applyMatrix4(enuToWorld).add(at).toArray());
      }
    } else {
      for (const p of cross) {
        const local = enuToScene(p[0], p[1], p[2]).multiplyScalar(tickSize * 0.5);
        tickPositions.push(...local.add(at).toArray());
      }
    }
  }
  if (tickPositions.length) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(tickPositions, 3));
    const ticksMesh = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, depthTest: false })
    );
    ticksMesh.renderOrder = 11;
    overlay.add(ticksMesh);
  }

  // Origin marker: a plumb line at the site origin plus a ring on the ground.
  {
    const height = Math.max(12, span * 0.35);
    const stem = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      up.clone().multiplyScalar(height),
    ]);
    const marker = new THREE.Line(
      stem,
      new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false })
    );
    marker.renderOrder = 12;
    overlay.add(marker);
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(span * 0.02, span * 0.024, 48),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, depthTest: false })
    );
    ring.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(east, north, up));
    ring.rotateX(Math.PI / 2);
    ring.renderOrder = 12;
    overlay.add(ring);
  }

  /* ---------- graticule (no-key ground) ---------- */
  const graticule = new THREE.Group();
  {
    const step = Math.max(10, Math.round(span / 6 / 10) * 10);
    const reach = step * 8;
    const points = [];
    for (let d = -reach; d <= reach; d += step) {
      points.push(enuToScene(d, -reach, 0), enuToScene(d, reach, 0));
      points.push(enuToScene(-reach, d, 0), enuToScene(reach, d, 0));
    }
    graticule.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.1 })
      )
    );
    scene.add(graticule);
  }

  /* ---------- tiles ---------- */
  if (config?.hasKey && config?.key) {
    const draco = new DRACOLoader().setDecoderPath("/three-addons/libs/draco/");
    const tiles = new TilesRenderer();
    tiles.registerPlugin(
      new GoogleCloudAuthPlugin({ apiToken: config.key, autoRefreshToken: true })
    );
    tiles.registerPlugin(new GLTFExtensionsPlugin({ dracoLoader: draco }));
    tiles.registerPlugin(new TileCompressionPlugin());
    tiles.group.position.copy(originEcef).multiplyScalar(-1);
    tiles.errorTarget = 12;
    tiles.lruCache.maxSize = 600;
    scene.add(tiles.group);
    state.tiles = tiles;
    graticule.visible = false;
    setNote("");
    // A rejected or expired key fails at the tileset root. Say so and put the
    // graticule back rather than leaving an unexplained empty scene.
    tiles.addEventListener("load-error", (event) => {
      if (state.tilesFailed) return;
      state.tilesFailed = true;
      graticule.visible = true;
      setNote(`TILES REFUSED (${event?.status || "load error"}) — CHECK ${config.keyEnv || "THE TILES KEY"}`);
      setAttribution("");
    });
  } else {
    setNote(config?.note || "NO TILES KEY — GRATICULE + OSM FALLBACK");
  }

  /* ---------- cameras ---------- */
  // far is clamped to the site radius: the tileset's coarse bounding volumes
  // are loose, so the frustum is the practical cap on how much gets fetched.
  const perspective = new THREE.PerspectiveCamera(55, 1, 1, SITE_RADIUS_M * 2);
  perspective.up.copy(up);
  perspective.position
    .copy(up.clone().multiplyScalar(span * 1.1))
    .add(north.clone().multiplyScalar(-span * 1.6));
  const orbit = new OrbitControls(perspective, glCanvas);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.08;
  orbit.minDistance = 20;
  orbit.maxDistance = SITE_RADIUS_M;
  orbit.target.set(0, 0, 0);
  orbit.update();

  const ortho = new THREE.OrthographicCamera(-span, span, span, -span, 1, SITE_RADIUS_M * 3);
  // North-up lock: the camera sits straight above the site with `up` = north,
  // and rotation is disabled, so the 2D view can only pan and zoom.
  ortho.up.copy(north);
  ortho.position.copy(up.clone().multiplyScalar(SITE_RADIUS_M * 1.5));
  ortho.lookAt(0, 0, 0);
  const flat = new OrbitControls(ortho, glCanvas);
  flat.enableRotate = false;
  flat.enableDamping = true;
  flat.dampingFactor = 0.12;
  flat.screenSpacePanning = true;
  flat.minZoom = 0.15;
  flat.maxZoom = 60;
  flat.target.set(0, 0, 0);
  flat.enabled = false;
  flat.update();

  const activeCamera = () => (state.mode === "2d" ? ortho : perspective);
  const usingWebgl = () => state.mode === "3d" || Boolean(state.tiles);

  /* ---------- OSM raster fallback for 2D ---------- */
  const osmCues = frames.map((f) => ({ latitude: f.lat, longitude: f.lon, start: f.t }));
  function drawFallbackMap() {
    const width = Math.max(320, host.clientWidth || 640);
    const height = Math.max(200, host.clientHeight || 360);
    flatCanvas.style.width = `${width}px`;
    flatCanvas.style.height = `${height}px`;
    drawOsmTrack(flatCanvas, osmCues, 0, { width, height });
  }

  /* ---------- loop ---------- */
  let lastW = 0;
  let lastH = 0;
  function resize() {
    const w = host.clientWidth || 640;
    const h = host.clientHeight || 360;
    if (w === lastW && h === lastH) return;
    lastW = w;
    lastH = h;
    renderer.setSize(w, h, false);
    perspective.aspect = w / h;
    perspective.updateProjectionMatrix();
    const aspect = w / h;
    ortho.left = -span * aspect;
    ortho.right = span * aspect;
    ortho.top = span;
    ortho.bottom = -span;
    ortho.updateProjectionMatrix();
    if (state.tiles) state.tiles.setResolutionFromRenderer(activeCamera(), renderer);
    if (!usingWebgl()) drawFallbackMap();
  }
  try {
    new ResizeObserver(resize).observe(host);
  } catch {
    /* no ResizeObserver — the rAF watchdog still calls resize() */
  }

  function step() {
    if (state.disposed) return;
    try {
      resize();
      if (!usingWebgl()) return;
      const camera = activeCamera();
      orbit.enabled = state.mode === "3d";
      flat.enabled = state.mode === "2d";
      (state.mode === "3d" ? orbit : flat).update();
      if (state.tiles) {
        camera.updateMatrixWorld();
        state.tiles.setCamera(camera);
        state.tiles.setResolutionFromRenderer(camera, renderer);
        state.tiles.update();
        const stats = state.tiles.stats || {};
        state.stats = `${stats.downloading || 0}↓ ${stats.parsing || 0}⚙ ${state.tiles.group.children.length} TILES`;
        const attributions = state.tiles.getAttributions?.() || [];
        if (attributions.length) {
          setAttribution(`© ${attributions.map((a) => a.value).join(" · ")}`);
        } else if (!state.attribution && !state.tilesFailed) {
          setAttribution("© Google");
        }
      }
      renderer.render(scene, camera);
      state.onStatus?.();
    } catch {
      /* a bad frame must not kill the loop */
    }
  }

  // rAF plus a watchdog: the tiles renderer can starve the main thread while
  // loading, and a hidden panel throttles rAF to zero.
  let lastFrame = 0;
  (function raf(t) {
    if (state.disposed) return;
    lastFrame = t || performance.now();
    step();
    requestAnimationFrame(raf);
  })();
  const watchdog = setInterval(() => {
    if (state.disposed) return;
    const now = performance.now();
    if (!lastFrame || now - lastFrame > 120) step();
  }, 40);

  function applyMode() {
    const webgl = usingWebgl();
    glCanvas.hidden = !webgl;
    flatCanvas.hidden = webgl;
    // Credit only what is actually on screen: the tiles loop owns the string
    // whenever tiles are live, otherwise 2D is OSM raster and 3D is bare.
    if (!state.tiles) setAttribution(webgl ? "" : "© OpenStreetMap contributors");
    if (webgl) {
      lastW = 0;
      lastH = 0;
      resize();
    } else {
      drawFallbackMap();
    }
  }
  applyMode();

  return {
    setMode(mode) {
      state.mode = mode === "2d" ? "2d" : "3d";
      applyMode();
      return state.mode;
    },
    status() {
      return {
        mode: state.mode,
        hasKey: Boolean(state.config?.hasKey),
        source: state.track?.source || null,
        count: frames.length,
        ticks,
        stats: state.stats,
        anchor: state.track?.anchor || null,
      };
    },
    onStatus(fn) {
      state.onStatus = fn;
    },
    dispose() {
      state.disposed = true;
      clearInterval(watchdog);
      state.tiles?.dispose?.();
      orbit.dispose();
      flat.dispose();
      renderer.dispose();
    },
  };
}
