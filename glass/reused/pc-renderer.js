/* ═══════════════════════════════════════════════════════════════════
   Point-cloud renderer — modeled after heartbeat-deploy/index.html and
   tanksense-server/static/index.html, plus a new world-frame mode that
   the SLAMWorld pipeline drives:

   • OrbitControls (drag-to-rotate, pinch-to-zoom, two-finger pan)
   • Two layers: live preview (faint) + accumulated cloud (solid)
   • TWO modes:
       "frame"  — legacy: per-frame centroid stabilisation
       "world"  — SLAM-driven: points are already in world coords, paint
                  them directly. A small camera-frustum marker shows the
                  iPad's pose in world coords.
   • Camera at (0, 0.6, 1.8) looking at (0, 0, -0.8) — third-person
     inspect view that keeps the cloud framed
   • FogExp2 for depth perception, GridHelper for spatial reference

   Exports
   ───────
     mountPointCloudRenderer(canvas, opts)
       opts: { maxPoints, livePoints, idleSpin, mode }
       returns:
         setMode(mode)               "frame" | "world"
         setFrame(buf)               decode wire-format binary frame
         setPoints(pts)              raw [x,y,z,r,g,b][] tuples (live preview)
         addToAccum(pts)             append into the accumulated cloud
         setWorldFrame(livePts, accumPts, pose)
                                     unified call for SLAMWorld mode
         setCameraMarker(pose)       update camera-marker position + rotation
         resetAccum()                clear the accumulated cloud
         resetFrame()                no-op (kept for compatibility)
         setCameraPose(q,t)          (no-op — kept for backward compat)
         setCameraQuat(q)            (no-op)
         pointCount()                live preview count
         accumCount()                accumulated count
         dispose()
   ═══════════════════════════════════════════════════════════════════ */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";




export async function decodeWireFrame(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (u8.byteLength < 4) return null;
  const dvHdr = new DataView(u8.buffer, u8.byteOffset, 4);
  const n = dvHdr.getUint32(0, true);
  if (n === 0 || u8.byteLength <= 4) return { count: 0, dv: null };
  const stream = new Response(u8.subarray(4)).body
    .pipeThrough(new DecompressionStream("deflate"));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  return { count: n, dv: new DataView(raw.buffer, raw.byteOffset, raw.byteLength) };
}

/** Build a camera-facing Three.js Sprite for a defect flag —
 *  HORIZONTAL text + a small thumbnail of the defect closeup image at
 *  top-right. The thumbnail starts at ~60 canvas-px tall (default,
 *  reads as a ~20-px preview at typical inspect distance); when the
 *  user taps a flag we re-build the sprite with `imageHeight: 120`
 *  for the 2× expanded view.
 *
 *  opts:
 *    image       — HTMLImageElement | HTMLCanvasElement | null. Drawn
 *                  into the top-right thumbnail slot when present;
 *                  otherwise a dashed "…" placeholder is painted so the
 *                  layout doesn't reflow when the image loads.
 *    imageHeight — canvas-px height for the thumbnail (default 60,
 *                  expanded 120). The width auto-derives from the
 *                  image's aspect ratio (4:3 placeholder).
 */
function makeLabelSprite(lines, opts = {}) {
  const { image = null, imageHeight = 60, noImage = false } = opts;
  const labelLines = Array.isArray(lines) ? lines : [String(lines || "")];
  const padX = 16;
  const padY = 14;
  const lineGap = 6;
  const fontPx = 28;
  const imgTextGap = 10;
  const cnv = document.createElement("canvas");
  const ctx = cnv.getContext("2d");
  ctx.font = `600 ${fontPx}px ui-monospace, "SF Mono", Menlo, monospace`;
  // Measure longest line so the canvas just fits text.
  let maxTextW = 0;
  for (const t of labelLines) {
    const w = ctx.measureText(t).width;
    if (w > maxTextW) maxTextW = w;
  }
  // Image area — aspect ratio comes from the loaded image, falls back
  // to 4:3 for the placeholder. width clamps so a stupidly-wide camera
  // capture doesn't blow up the flag.
  const aspect = (image && image.width && image.height)
    ? (image.width / image.height)
    : (4 / 3);
  const imgW = noImage ? 0 : Math.min(imageHeight * 3, Math.round(imageHeight * aspect));
  // Inner width = max(text-block-width, image-width). When the
  // pipeline didn't render a closeup we drop the image slot entirely,
  // so the flag shrinks down to just the text width.
  const innerW = noImage ? maxTextW : Math.max(maxTextW, imgW);
  const cnvW = Math.ceil(innerW + padX * 2);
  const textBlockH = labelLines.length * fontPx + (labelLines.length - 1) * lineGap;
  const cnvH = noImage
    ? Math.ceil(padY + textBlockH + padY)
    : Math.ceil(padY + imageHeight + imgTextGap + textBlockH + padY);
  cnv.width  = cnvW;
  cnv.height = cnvH;
  // Re-set font after canvas resize (the canvas resets the 2D ctx).
  ctx.font = `600 ${fontPx}px ui-monospace, "SF Mono", Menlo, monospace`;
  // Pill background — dark with a coloured border that announces the
  // defect's confidence tier. AMBER = real (image-backed); YELLOW =
  // pipeline detected the cluster but never rendered a closeup, so
  // operators should treat it as "soft" until they confirm visually.
  const borderRgba = noImage
    ? "rgba(255, 220, 0, 0.95)"     // bright lemon
    : "rgba(255, 140, 26, 0.85)";   // amber
  const radius = 12;
  ctx.fillStyle   = "rgba(15, 17, 21, 0.92)";
  ctx.strokeStyle = borderRgba;
  ctx.lineWidth   = 3;
  roundRect(ctx, 1.5, 1.5, cnvW - 3, cnvH - 3, radius);
  ctx.fill();
  ctx.stroke();
  // Image — top-right corner, with an amber outline. Skipped entirely
  // when noImage is on.
  if (!noImage) {
    const imgX = cnvW - padX - imgW;
    const imgY = padY;
    if (image) {
      try { ctx.drawImage(image, imgX, imgY, imgW, imageHeight); }
      catch (_) { _drawImagePlaceholder(ctx, imgX, imgY, imgW, imageHeight); }
    } else {
      _drawImagePlaceholder(ctx, imgX, imgY, imgW, imageHeight);
    }
    ctx.strokeStyle = "rgba(255, 204, 0, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(imgX + 0.75, imgY + 0.75, imgW - 1.5, imageHeight - 1.5);
  }
  // Text — left-aligned. Placed below the image when present;
  // vertically centred in the (now small) pill when noImage is on.
  // First line (defect id) coloured by confidence tier so the colour
  // story stays consistent: amber for image-backed, lemon for
  // no-closeup.
  ctx.textBaseline = "top";
  const textY0 = noImage ? padY : padY + imageHeight + imgTextGap;
  let y = textY0;
  for (let i = 0; i < labelLines.length; i++) {
    ctx.fillStyle = i === 0
      ? (noImage ? "#ffe066" : "#ffcc00")
      : "#dde0e4";
    ctx.fillText(labelLines[i], padX, y);
    y += fontPx + lineGap;
  }
  const tex = new THREE.CanvasTexture(cnv);
  tex.needsUpdate = true;
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
  });
  const sprite = new THREE.Sprite(mat);
  // World scale: keep aspect matched to canvas dims. The base world
  // height is smaller when noImage is on (just-text flag), and grows
  // linearly with imageHeight when the operator expands the thumbnail.
  //
  // Linear coefficient picked so the expanded state (imageHeight=180,
  // a 3× canvas-image grow) lands the world height at 3× the default
  // (0.55 → 1.65), giving the operator an unmistakable 3× expansion
  // when tapping a flag.
  //     baseWorldH = 0.55 + (h - 60) × 0.00917
  //     h=60  → 0.55  (default)
  //     h=180 → 1.65  (3 × the default — "expand 3×")
  const baseWorldH = noImage
    ? 0.30
    : (0.55 + (imageHeight - 60) * 0.00917);
  sprite.scale.set(baseWorldH * (cnvW / cnvH), baseWorldH, 1);
  return sprite;
}

/** Render a "loading" placeholder into the image slot of a flag canvas
 *  so the flag's layout doesn't reflow when the real image arrives. */
function _drawImagePlaceholder(ctx, x, y, w, h) {
  ctx.fillStyle = "rgba(40, 42, 47, 0.85)";
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = "rgba(255, 204, 0, 0.45)";
  ctx.font = `600 ${Math.max(18, Math.round(h * 0.45))}px ui-monospace`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  ctx.fillText("…", x + w / 2, y + h / 2);
  // Restore defaults so subsequent draws aren't surprised.
  ctx.textAlign = "start";
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export async function mountPointCloudRenderer(canvas, opts = {}) {
  const MAX_LIVE  = opts.livePoints || 150_000;
  // INSPECT needs to hold every frame of a long iPad scan in the accum
  // (8000+ frames × N pts each). At the old 500k ceiling the buffer
  // saturated at ~500k points and addToAccum silently no-op'd for the
  // rest of the scan — the cloud appeared to "stop growing" mid-scrub.
  // 1.5M is enough headroom for 8k-frame scans at 150 pts/frame; the
  // adaptive density in scan-inspect.js scales bucket size to fit.
  const MAX_ACCUM = opts.maxPoints  || 1_500_000;
  let mode = opts.mode || "frame";

  // ── Renderer ──────────────────────────────────────────────────────
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true , preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000);

  // Initial size — ResizeObserver will keep it in sync
  const initRect = canvas.getBoundingClientRect();
  renderer.setSize(initRect.width || 480, initRect.height || 320, false);

  // ── Scene ─────────────────────────────────────────────────────────
  const scene = new THREE.Scene();
  // Fog was tuned for indoor 0.3-5 m LiDAR scans and crushed aerial /
  // mesh views to black (FogExp2 density 0.15 makes brightness ≈ 0.3 %
  // at 16 m — the typical orbit distance for an 8 m object). Leaving
  // fog OFF: the additive point material + accum opacity already give
  // sufficient depth read, and the mesh material relies on directional
  // lighting which fog kills before it can land.
  scene.fog = null;

  // Reference grid — gives spatial cue without distracting from the cloud
  scene.add(new THREE.GridHelper(4, 10, 0x111118, 0x080810));

  // ── Camera (heartbeat preset) ─────────────────────────────────────
  const camera = new THREE.PerspectiveCamera(
    55,
    (initRect.width || 480) / (initRect.height || 320),
    0.01, 50,
  );
  camera.position.set(0, 0.6, 1.8);

  // ── OrbitControls — drag/pinch/swipe natively ────────────────────
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0, -0.8);
  controls.maxDistance = 10;
  controls.minDistance = 0.3;
  // Touch gestures: 1 finger rotate, 2 finger pinch-zoom + pan
  controls.touches = {
    ONE: THREE.TOUCH.ROTATE,
    TWO: THREE.TOUCH.DOLLY_PAN,
  };
  controls.update();

  // ── Live preview (faint, replaced each frame) ─────────────────────
  const livePos = new Float32Array(MAX_LIVE * 3);
  const liveCol = new Float32Array(MAX_LIVE * 3);
  const liveGeo = new THREE.BufferGeometry();
  liveGeo.setAttribute("position", new THREE.BufferAttribute(livePos, 3));
  liveGeo.setAttribute("color",    new THREE.BufferAttribute(liveCol, 3));
  liveGeo.setDrawRange(0, 0);
  // `inspectStyle: true` flips the live/accum visual hierarchy:
  //   default       → faint live (preview hint) + bright accum (full map)
  //   inspectStyle  → bright live (current frame highlight) + dim accum (history)
  // The INSPECT panel uses inspectStyle so the user sees the
  // CURRENT frame's points highlighted on top of a faded history of
  // every frame in the bag.
  const inspectStyle = opts.inspectStyle === true;
  // Scene-scale factor — frameView() sets this from the bbox radius so
  // point sizes stay visible at any scan extent (1 m indoor LiDAR
  // through 300 m city-block aerial). setLivePointSize / setAccumPointSize
  // multiply by it so callers can pass a single fixed value without
  // having to know the scene size.
  let sceneScale  = 1;
  let liveBaseSize  = inspectStyle ? 0.045 : 0.004;
  let accumBaseSize = inspectStyle ? 0.018 : 0.003;
  const livePoints = new THREE.Points(liveGeo, new THREE.PointsMaterial({
    // INSPECT mode: render the *current* scrubbed frame in pure white
    // so the user clearly sees which slice of the bag they're on,
    // separate from the heatmap-coloured accumulated history. White
    // also reads cleanest against the dark background without the
    // colour-attenuation that vertexColors causes per-pixel.
    // SLAMWorld live mode: keep the colour ramp.
    size: inspectStyle ? 0.045 : 0.004,
    color: inspectStyle ? 0xffffff : 0xffffff,
    vertexColors: !inspectStyle,
    sizeAttenuation: true,
    transparent: true,
    opacity: inspectStyle ? 1.0 : 0.6,
    blending: inspectStyle ? THREE.AdditiveBlending : THREE.NormalBlending,
    depthWrite: false,
  }));
  // Disable frustum culling on the point cloud. Three.js computes the
  // BufferGeometry's bounding sphere once at construction (when the
  // buffer is still empty) and never recomputes it as positions stream
  // in. The result was a tiny default bounding sphere; the moment the
  // user panned/orbited the camera far enough that this stale sphere
  // fell outside the frustum, Three culled the whole cloud and the
  // viewport went black. Skipping the cull check is cheap — we draw a
  // single BufferGeometry per cloud either way.
  livePoints.frustumCulled = false;
  scene.add(livePoints);

  // ── Accumulated cloud (grows over time, never replaced) ───────────
  const accumPos = new Float32Array(MAX_ACCUM * 3);
  const accumCol = new Float32Array(MAX_ACCUM * 3);
  const accumGeo = new THREE.BufferGeometry();
  accumGeo.setAttribute("position", new THREE.BufferAttribute(accumPos, 3));
  accumGeo.setAttribute("color",    new THREE.BufferAttribute(accumCol, 3));
  accumGeo.setDrawRange(0, 0);
  const accumPoints = new THREE.Points(accumGeo, new THREE.PointsMaterial({
    // Chunkier accum points + much higher opacity in inspect mode.
    // The history cloud should be clearly visible underneath the
    // bright current-frame highlight, not a barely-perceptible smudge.
    // Additive blending here too so per-frame samples reinforce in
    // overlap regions (gives a natural density-based brightness ramp).
    size: inspectStyle ? 0.018 : 0.003,
    vertexColors: true, sizeAttenuation: true,
    transparent: inspectStyle,
    opacity: inspectStyle ? 0.85 : 1.0,
    blending: inspectStyle ? THREE.AdditiveBlending : THREE.NormalBlending,
    depthWrite: false,
  }));
  // Same culling-disable as livePoints — Three's stale boundingSphere
  // on a streaming BufferGeometry was the actual cause of the "black
  // walls" when the user panned away from origin.
  accumPoints.frustumCulled = false;
  scene.add(accumPoints);

  // ── Camera-pose marker (visible in "world" mode) ──────────────────
  // A wireframe view-frustum + RGB axes drawn at the iPad's current
  // world pose. The frustum's apex is at the camera position; the far
  // rectangle shows the depth-image bounds projected outward at a
  // chosen depth — i.e. it visually traces the cone of geometry that
  // produced the current frame's points.
  //
  // The frustum geometry is rebuilt by `setFrustum(intrinsics, depth)`
  // once we know the bag's actual intrinsics. Until then, a default
  // 60° × 50° box stands in so the marker doesn't pop on first load.
  const markerGroup = new THREE.Group();

  function buildFrustumPositions(fx, fy, cx, cy, w, h, depth) {
    const corner = (u, v) => {
      const z = depth;
      return [(u - cx) * z / fx, -(v - cy) * z / fy, -z];
    };
    const tl = corner(0, 0);
    const tr = corner(w, 0);
    const br = corner(w, h);
    const bl = corner(0, h);
    return new Float32Array([
      // 4 edges from camera origin to far-plane corners
      0,0,0,  ...tl,
      0,0,0,  ...tr,
      0,0,0,  ...br,
      0,0,0,  ...bl,
      // 4 edges of the far rectangle
      ...tl, ...tr,
      ...tr, ...br,
      ...br, ...bl,
      ...bl, ...tl,
    ]);
  }
  // Default placeholder — overwritten by setFrustum() once a bag loads.
  const frustumGeo = new THREE.BufferGeometry();
  frustumGeo.setAttribute(
    "position",
    new THREE.BufferAttribute(
      buildFrustumPositions(213, 213, 128, 96, 256, 192, 0.4), 3
    ),
  );
  const frustumMat = new THREE.LineBasicMaterial({
    color: 0xffcc00, transparent: true, opacity: 1.0, linewidth: 2,
    blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false,
  });
  const frustumLines = new THREE.LineSegments(frustumGeo, frustumMat);
  frustumLines.renderOrder = 999;     // draw on top of every cloud point
  markerGroup.add(frustumLines);

  // Glowy translucent fill on the far rectangle so the frustum reads
  // as a "view cone" even at a glance, not just four wireframe edges.
  const farFillGeo = new THREE.BufferGeometry();
  const farFillVerts = new Float32Array(18);   // 2 triangles × 3 verts × 3 floats
  farFillGeo.setAttribute("position", new THREE.BufferAttribute(farFillVerts, 3));
  const farFillMat = new THREE.MeshBasicMaterial({
    color: 0xffcc00, transparent: true, opacity: 0.18,
    side: THREE.DoubleSide, depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const farFill = new THREE.Mesh(farFillGeo, farFillMat);
  farFill.renderOrder = 998;
  markerGroup.add(farFill);

  // Update farFill positions whenever the frustum is resized (defined
  // in setFrustum below by mutating these buffers in place).
  function _updateFarFill(positions) {
    // positions[]: vertex order matches buildFrustumPositions —
    // first 4 line segments are origin→TL, origin→TR, origin→BR, origin→BL.
    // Far-plane corners are at indices 1, 3, 5, 7 (the second vertex
    // of each origin→corner segment).
    const tl = [positions[3], positions[4], positions[5]];
    const tr = [positions[9], positions[10], positions[11]];
    const br = [positions[15], positions[16], positions[17]];
    const bl = [positions[21], positions[22], positions[23]];
    // Two triangles forming the far rectangle.
    farFillVerts.set([
      ...tl, ...tr, ...br,
      ...tl, ...br, ...bl,
    ]);
    farFillGeo.attributes.position.needsUpdate = true;
    farFillGeo.computeBoundingSphere();
  }
  // Initial far-fill matches the placeholder frustum.
  _updateFarFill(frustumGeo.attributes.position.array);

  const axes = new THREE.AxesHelper(0.18);
  // Make axes draw on top of the cloud too — without this the
  // camera-origin marker gets buried inside dense world-frame clouds.
  axes.material.depthTest = false;
  axes.material.transparent = true;
  axes.material.opacity = 1.0;
  axes.renderOrder = 1000;
  markerGroup.add(axes);
  markerGroup.visible = (mode === "world");
  scene.add(markerGroup);

  // Camera trajectory (Studio: pose shown by default). A polyline through the recorded/recovered
  // camera positions in the same world frame as the accumulated cloud; drawn on top of the points.
  const trajGeo = new THREE.BufferGeometry();
  trajGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
  const trajLine = new THREE.Line(trajGeo, new THREE.LineBasicMaterial({
    color: 0x36d6ff, transparent: true, opacity: 0.95, depthTest: false, depthWrite: false }));
  trajLine.renderOrder = 998; trajLine.frustumCulled = false;
  scene.add(trajLine);
  // Fixed-size dots on every pose so the path reads at any zoom (WebGL ignores line widths).
  const trajDots = new THREE.Points(trajGeo, new THREE.PointsMaterial({
    color: 0x36d6ff, size: 5, sizeAttenuation: false, depthTest: false, depthWrite: false, transparent: true }));
  trajDots.renderOrder = 998; trajDots.frustumCulled = false;
  scene.add(trajDots);
  let poseVisible = true;

  let liveCount = 0;
  let accumOffset = 0;
  let alive = true;
  // MESH layer — populated lazily when INSPECT's MESH tab loads a
  // Poisson-reconstructed PLY for the current scan via `loadMesh()`.
  let meshLayer = null;
  let meshLightAdded = false;
  // URL → loaded {geometry, material} cache. Lets the user flip between
  // MESH and COLOR / POINTS without re-fetching the 60 MB mesh.glb each
  // round. Cleared by clearMesh() so a scan-switch tears it down cleanly.
  let meshCachedURL = null;
  // DEFECT overlay — bright-red wire loops + vertical flag-poles
  // with label sprites, one per detected crack cluster from
  // defects.json. Tap a flag (or hull) to orbit the camera so the
  // defect faces the user.
  const defectsGroup = new THREE.Group();
  defectsGroup.name = "defects-overlay";
  defectsGroup.visible = false;
  scene.add(defectsGroup);
  // Click-targets: pickable proxies (centroid dots + flag-head spheres)
  // that the raycaster filters against. Each carries .userData.defect
  // so the click handler can pull centroid + metadata back out.
  const defectPickables = [];
  // defect_id → { sprite, head, dot, defect, lines, image, imageHeight,
  //               tipY, cx, cy, cz } so updateDefectFlag() can find the
  // sprite, dispose its old texture, and swap in a freshly rebuilt one.
  const defectFlagMap = new Map();

  // MODEL A overlay — a parallel, independent copy of the DEFECT overlay
  // for the multi-class airframe detector (modela.json). Same hull-loop +
  // flag-pole + label-sprite geometry, but each defect is coloured by its
  // `modela_class` instead of the fixed crimson/amber DEFECT palette.
  // Lives in its own group + map so flipping MODEL A on/off never touches
  // the DEFECT overlay. Model-A flags are display-only for v1 — no
  // click/lightbox pickables.
  const MODELA_COLORS = {
    screws:  0xffc400,
    rust:    0xff5a46,
    scratch: 0x40e08c,
    spill:   0xc850ff,
    water:   0x50aaff,
    crack:   0x9aa0a6,
  };
  const MODELA_FALLBACK_COLOR = 0xffc400;   // unknown class → screws amber
  const modelaGroup = new THREE.Group();
  modelaGroup.name = "modela-overlay";
  modelaGroup.visible = false;
  scene.add(modelaGroup);
  // defect_id → { sprite, head, dot, pole, loop, defect } so
  // filterModela() can flip per-flag visibility without geometry teardown.
  const modelaFlagMap = new Map();
  // Tap-to-orbit callback storage. Defaults to a built-in animator
  // that lerps controls.target to the defect centroid over ~0.35 s
  // and slides the camera in along the current view direction.
  let onDefectClickCb = null;

  // ── Render loop ───────────────────────────────────────────────────
  // ── Defect-flag tap-to-orbit animator ─────────────────────────────
  // When the user clicks a flag (or its centroid dot / hull line), we
  // tween OrbitControls.target from its current position to the
  // defect's centroid over `orbitTweenDuration` ms. The camera slides
  // along the SAME view direction so the orbit angle is preserved —
  // user just gets re-centered on the defect, not whipped around.
  const orbitTween = {
    active: false,
    t0: 0,
    duration: 420,
    fromTarget: new THREE.Vector3(),
    toTarget:   new THREE.Vector3(),
    fromCamPos: new THREE.Vector3(),
    toCamPos:   new THREE.Vector3(),
  };
  function _focusDefectImpl(defect) {
    if (!defect || !defect.centroid_world) return;
    const ref = defectFlagMap.get(defect.defect_id);
    const [cx, cy, cz] = defect.centroid_world;
    // Build a world-space bounding box that includes BOTH the defect's
    // hull AND the flag (pole + label sprite). Previously the framing
    // used only the hull AABB diagonal — flags 1-2 m taller than the
    // hull would land outside the viewport. Now: y_min = hull bottom,
    // y_max = sprite top, x/z = hull span (the flag is camera-facing
    // so its horizontal extent is camera-dependent — using the hull
    // is a safe conservative bound).
    const aabb = defect.aabb_world;
    const hasAabb = Array.isArray(aabb) && aabb.length === 2 && Array.isArray(aabb[0]);
    const xmin = hasAabb ? aabb[0][0] : cx - 0.3;
    const ymin = hasAabb ? aabb[0][1] : cy - 0.3;
    const zmin = hasAabb ? aabb[0][2] : cz - 0.3;
    const xmax = hasAabb ? aabb[1][0] : cx + 0.3;
    const zmax = hasAabb ? aabb[1][2] : cz + 0.3;
    // Sprite top = sprite center + half-height. ref.sprite.position.y
    // already includes the pole + flag-head sphere offset.
    const spriteTopY = (ref?.sprite)
      ? ref.sprite.position.y + ref.sprite.scale.y * 0.5
      : (cy + 1.0);
    const ymax = Math.max(spriteTopY, ymin + 0.6);   // floor so degenerate hulls still frame
    // Center the camera target on the bbox centroid.
    const bcx = (xmin + xmax) * 0.5;
    const bcy = (ymin + ymax) * 0.5;
    const bcz = (zmin + zmax) * 0.5;
    // World extents we need to fit, with 30% headroom (× 1.3) per the
    // operator spec.
    const H  = (ymax - ymin) * 1.3;
    const Wx = (xmax - xmin) * 1.3;
    const Wz = (zmax - zmin) * 1.3;
    // Distance to fit a world extent E in the vertical viewport:
    //   distV = (H / 2) / tan(fov_y / 2)
    // Horizontal:
    //   distH = (W / 2) / tan(fov_y / 2) / aspect
    // Pick whichever requires the camera further back. The horizontal
    // bound uses max(Wx, Wz) — the camera might be looking down any
    // axis, so use the widest horizontal extent as a safe upper bound.
    const tanHalfFovY = Math.tan(((camera.fov || 55) * Math.PI / 180) / 2);
    const distV = (H / 2) / tanHalfFovY;
    const distH = (Math.max(Wx, Wz) / 2) / (tanHalfFovY * (camera.aspect || 1));
    let frameDist = Math.max(distV, distH);
    // Clamp away from degenerate extremes (zero-extent hulls and
    // anything wider than the scene).
    frameDist = Math.max(0.8, Math.min(8.0, frameDist));
    // Preserve the orbit angle the user was looking from — slide the
    // camera along the same view direction to the new framing distance.
    const dir = new THREE.Vector3().subVectors(camera.position, controls.target);
    if (dir.lengthSq() < 1e-6) dir.set(0, 0.3, 1);   // degenerate fallback
    dir.normalize();
    orbitTween.fromTarget.copy(controls.target);
    orbitTween.toTarget.set(bcx, bcy, bcz);
    orbitTween.fromCamPos.copy(camera.position);
    orbitTween.toCamPos
      .copy(orbitTween.toTarget)
      .add(dir.multiplyScalar(frameDist));
    orbitTween.t0 = performance.now();
    orbitTween.active = true;
    // Forward to any external listener too (the inspect panel may
    // want to surface details in a side card).
    try { onDefectClickCb?.(defect); } catch (_) {}
  }

  function loop() {
    if (!alive) return;
    if (orbitTween.active) {
      const t = (performance.now() - orbitTween.t0) / orbitTween.duration;
      const k = Math.min(1, Math.max(0, t));
      const e = k < 0.5
        ? 2 * k * k
        : 1 - Math.pow(-2 * k + 2, 2) / 2;  // ease-in-out
      controls.target.lerpVectors(orbitTween.fromTarget, orbitTween.toTarget, e);
      camera.position.lerpVectors(orbitTween.fromCamPos, orbitTween.toCamPos, e);
      if (k >= 1) orbitTween.active = false;
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(loop);
  }
  loop();

  // ── Tap-to-orbit raycaster ────────────────────────────────────────
  // pointerup on the canvas: raycast against the defect pickables
  // (centroid dot, flag-head sphere, label sprite). The raycaster's
  // hit list is sorted near-first so we lock onto the closest defect
  // and ignore deeper hits. OrbitControls eats pointerdown for its
  // drag logic, so we suppress the focus when the gesture exceeded
  // a small movement threshold (= the user was rotating, not tapping).
  const raycaster = new THREE.Raycaster();
  raycaster.params.Line.threshold = 0.05;
  raycaster.params.Points.threshold = 0.05;
  const pointer = new THREE.Vector2();
  let pointerDownXY = null;
  canvas.addEventListener("pointerdown", (e) => {
    pointerDownXY = { x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!defectsGroup.visible || !pointerDownXY) { pointerDownXY = null; return; }
    const dx = e.clientX - pointerDownXY.x;
    const dy = e.clientY - pointerDownXY.y;
    pointerDownXY = null;
    if (dx * dx + dy * dy > 36) return;  // dragged > ~6 px = orbit, not tap
    if (!defectPickables.length) return;
    const r = canvas.getBoundingClientRect();
    pointer.x = ((e.clientX - r.left) / r.width)  * 2 - 1;
    pointer.y = -((e.clientY - r.top)  / r.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(defectPickables, false);
    if (!hits.length) return;
    const defect = hits[0].object?.userData?.defect;
    if (defect) _focusDefectImpl(defect);
  });

  // ── Resize handling ───────────────────────────────────────────────
  const ro = new ResizeObserver(() => {
    const r = canvas.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  });
  ro.observe(canvas);

  // ──────────────────────────────────────────────────────────────────
  // Helpers
  // ──────────────────────────────────────────────────────────────────

  /** Compute centroid of the [x,y,z,...] tuples (in the first 3 fields). */
  function centroid(pts) {
    const n = pts.length;
    if (n === 0) return [0, 0, 0];
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < n; i++) {
      cx += pts[i][0]; cy += pts[i][1]; cz += pts[i][2];
    }
    return [cx / n, cy / n, cz / n];
  }

  function applyFrameToLive(pts, cx, cy, cz) {
    const n = Math.min(pts.length, MAX_LIVE);
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      livePos[i * 3 + 0] = p[0] - cx;
      livePos[i * 3 + 1] = p[1] - cy;
      livePos[i * 3 + 2] = p[2] - cz;
      liveCol[i * 3 + 0] = p[3] / 255;
      liveCol[i * 3 + 1] = p[4] / 255;
      liveCol[i * 3 + 2] = p[5] / 255;
    }
    liveGeo.attributes.position.needsUpdate = true;
    liveGeo.attributes.color.needsUpdate = true;
    liveGeo.setDrawRange(0, n);
    liveCount = n;
  }

  function appendToAccum(pts, cx, cy, cz) {
    const space = MAX_ACCUM - accumOffset;
    const toAdd = Math.min(pts.length, space);
    for (let i = 0; i < toAdd; i++) {
      const p = pts[i];
      const ai = (accumOffset + i) * 3;
      accumPos[ai + 0] = p[0] - cx;
      accumPos[ai + 1] = p[1] - cy;
      accumPos[ai + 2] = p[2] - cz;
      accumCol[ai + 0] = p[3] / 255;
      accumCol[ai + 1] = p[4] / 255;
      accumCol[ai + 2] = p[5] / 255;
    }
    accumOffset += toAdd;
    accumGeo.attributes.position.needsUpdate = true;
    accumGeo.attributes.color.needsUpdate = true;
    accumGeo.setDrawRange(0, accumOffset);
  }

  /** World-frame: paint absolute coordinates without recentering. The
   *  SLAMWorld layer has already done the pose math. */
  function setLiveAbsolute(pts) {
    const n = Math.min(pts.length, MAX_LIVE);
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      livePos[i * 3 + 0] = p[0];
      livePos[i * 3 + 1] = p[1];
      livePos[i * 3 + 2] = p[2];
      liveCol[i * 3 + 0] = p[3] / 255;
      liveCol[i * 3 + 1] = p[4] / 255;
      liveCol[i * 3 + 2] = p[5] / 255;
    }
    liveGeo.attributes.position.needsUpdate = true;
    liveGeo.attributes.color.needsUpdate = true;
    liveGeo.setDrawRange(0, n);
    liveCount = n;
  }

  /** Replace the entire accumulated buffer in absolute world coords.
   *  Used by the SLAMWorld path which owns the canonical map. */
  function setAccumAbsolute(pts) {
    const n = Math.min(pts.length, MAX_ACCUM);
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      const ai = i * 3;
      accumPos[ai + 0] = p[0];
      accumPos[ai + 1] = p[1];
      accumPos[ai + 2] = p[2];
      accumCol[ai + 0] = p[3] / 255;
      accumCol[ai + 1] = p[4] / 255;
      accumCol[ai + 2] = p[5] / 255;
    }
    accumOffset = n;
    accumGeo.attributes.position.needsUpdate = true;
    accumGeo.attributes.color.needsUpdate = true;
    accumGeo.setDrawRange(0, n);
  }

  return {
    /** Rotate the camera about the current orbit target's vertical axis.
     *  Powers scripted fly-arounds (360° capture) — same geometry as a
     *  user drag, so damping/limits stay consistent. */
    spin(rad) {
      const t = controls.target;
      const p = camera.position.clone().sub(t);
      const c = Math.cos(rad), s2 = Math.sin(rad);
      const nx = c * p.x + s2 * p.z, nz = -s2 * p.x + c * p.z;
      camera.position.set(t.x + nx, t.y + p.y, t.z + nz);
      camera.lookAt(t);
      controls.update();
    },

    /** Force one synchronous render — lets capture scripts produce frames
     *  even when the page is hidden and requestAnimationFrame is paused. */
    renderOnce() {
      controls.update();
      renderer.render(scene, camera);
    },

    /** Place the camera at an explicit world position looking at a target —
     *  used by scripted capture paths (e.g. replaying a recorded flight). */
    setCam(px, py, pz, tx, ty, tz) {
      camera.position.set(px, py, pz);
      controls.target.set(tx, ty, tz);
      camera.lookAt(tx, ty, tz);
      controls.update();
    },

    /** Switch render mode at runtime. ``"world"`` reveals the camera
     *  marker; ``"frame"`` hides it (since marker pose is meaningless in
     *  centroid-stabilised mode). */
    setMode(m) {
      mode = m;
      markerGroup.visible = poseVisible && (mode === "world");
    },
    getMode() { return mode; },

    /** Adjust the live (current-frame) point sprite size at runtime,
     *  used by INSPECT to differentiate POINTS mode (bright per-frame
     *  white highlight) from COLOR mode (suppress the highlight so
     *  the heatmap accumulator reads as a continuous surface). Pass 0
     *  to hide the live layer entirely. The effective size is the
     *  passed value multiplied by the current scene scale (set by
     *  frameView), so a single "show" value works at any scene size. */
    setLivePointSize(size) {
      if (typeof size !== "number" || size < 0) return;
      livePoints.material.size = size * sceneScale;
      livePoints.material.needsUpdate = true;
      livePoints.visible = size > 0;
      liveBaseSize = size;
    },

    /** Symmetrical control for the accumulated cloud's point size.
     *  As with setLivePointSize, the effective size is multiplied by
     *  the current scene scale so callers can pass a fixed value
     *  irrespective of the bbox radius. */
    setAccumPointSize(size) {
      if (typeof size !== "number" || size < 0) return;
      accumPoints.material.size = size * sceneScale;
      accumPoints.material.needsUpdate = true;
      accumBaseSize = size;
    },

    /** Debug helper: snapshot of scene/camera/material state. Used by
     *  headless Playwright probes to confirm what's actually happening
     *  in the GL scene. */
    _debugState() {
      const cam = camera;
      const tgt = controls.target;
      const ac = accumPoints;
      const lv = livePoints;
      // Sample first 5 accum positions to confirm geometry is populated
      const pos = accumGeo.attributes.position.array;
      const draw = accumGeo.drawRange.count;
      const sample = [];
      for (let i = 0; i < Math.min(5, draw); i++) {
        sample.push([pos[i*3], pos[i*3+1], pos[i*3+2]]);
      }
      // Compute simple bbox from drawn positions
      let xmin=+Infinity,xmax=-Infinity,ymin=+Infinity,ymax=-Infinity,zmin=+Infinity,zmax=-Infinity;
      for (let i = 0; i < draw; i++) {
        const x=pos[i*3], y=pos[i*3+1], z=pos[i*3+2];
        if (x<xmin)xmin=x; if (x>xmax)xmax=x;
        if (y<ymin)ymin=y; if (y>ymax)ymax=y;
        if (z<zmin)zmin=z; if (z>zmax)zmax=z;
      }
      return {
        sceneScale,
        camera: {
          position: cam.position.toArray(),
          up:       cam.up.toArray(),
          target:   tgt.toArray(),
          near:     cam.near,
          far:      cam.far,
          fov:      cam.fov,
        },
        accum: {
          drawCount: draw,
          size:      ac.material.size,
          visible:   ac.visible,
          opacity:   ac.material.opacity,
          sample,
          bbox: draw > 0
            ? { min: [xmin, ymin, zmin], max: [xmax, ymax, zmax] }
            : null,
        },
        live: {
          drawCount: liveGeo.drawRange.count,
          size:      lv.material.size,
          visible:   lv.visible,
        },
      };
    },

    /** Load a vertex-colored binary PLY mesh from a URL and add it to
     *  the scene as the new MESH layer. Replaces any prior mesh. The
     *  point-cloud + accum layers are hidden while the mesh is shown.
     *  Returns { vertexCount, triangleCount } on success or throws. */
    async loadMesh(url) {
      throw new Error("Mesh loading is separate from the Studio bag point-cloud preview");
      // Cache hit — toggling MESH back on after a flip to COLOR / POINTS
      // should be instant, not a 60 MB re-download. The cache key is the
      // full Vercel API URL: it carries site_id + scan_id + (optional)
      // model + device query params, so two different scans (or model
      // selections) get distinct keys. No AWS presign params land here
      // — those live on the S3 URL the API 302s to.
      const cacheKey = String(url || "");
      if (meshLayer && meshCachedURL && meshCachedURL === cacheKey) {
        meshLayer.visible = true;
        return {
          vertexCount:   meshLayer.geometry.getAttribute("position")?.count ?? 0,
          triangleCount: (meshLayer.geometry.index?.count ?? 0) / 3 || 0,
        };
      }
      // Fetch the asset ourselves so we can inspect Content-Type before
      // committing to a loader. The mesh endpoint may redirect to either
      // a .ply (desktop, full quality) or a Draco-compressed .glb
      // (mobile / tablet variants), and the two need different
      // Three.js loaders. We could've sniffed the file extension, but
      // S3 presigned URLs put the part name behind ?X-Amz-… query
      // parameters and Safari's URL parser doesn't always cooperate;
      // the response header is the unambiguous source of truth.
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`mesh fetch failed: HTTP ${resp.status}`);
      const ct = (resp.headers.get("content-type") || "").toLowerCase();
      const isGlb = ct.includes("gltf") || ct.includes("octet-stream") &&
                    (resp.url.includes(".glb") || resp.url.includes("mesh-mobile") || resp.url.includes("mesh-tablet"));
      const isPly = ct.includes("ply") || resp.url.includes(".ply") && !isGlb;
      const buf = await resp.arrayBuffer();

      let geo;
      if (isGlb || (!isPly && (buf.byteLength >= 4 &&
          new Uint8Array(buf, 0, 4).every((b, i) => b === 0x67 /* g */ || b === 0x6c /* l */ ||
                                                    b === 0x54 /* T */ || b === 0x46 /* F */)))) {
        // Magic-number sniff fallback: glTF binary starts with "glTF".
        const draco = new DRACOLoader();
        // Three.js ships the Draco wasm decoder via jsDelivr by default.
        // Wire it explicitly so we don't depend on the loader's defaults.
        draco.setDecoderPath("https://www.gstatic.com/draco/v1/decoders/");
        const gltf = new GLTFLoader();
        gltf.setDRACOLoader(draco);
        const parsed = await new Promise((resolve, reject) =>
          gltf.parse(buf, "", resolve, reject));
        // Hoist the first BufferGeometry we find — pipeline always
        // exports a single-mesh scene.
        let found = null;
        parsed.scene?.traverse?.(o => { if (!found && o.isMesh) found = o.geometry; });
        if (!found) throw new Error("glb contained no mesh geometry");
        geo = found;
      } else {
        const loader = new PLYLoader();
        geo = loader.parse(buf);
      }
      geo.computeVertexNormals();
      // Tear down a previous mesh, if any.
      if (meshLayer) {
        scene.remove(meshLayer);
        meshLayer.geometry?.dispose();
        meshLayer.material?.dispose();
        meshLayer = null;
      }
      const hasColor = !!geo.getAttribute("color");
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: hasColor,
        color:        hasColor ? 0xffffff : 0x9ea3aa,
        roughness:    0.85,
        metalness:    0.0,
        flatShading:  false,
        side:         THREE.DoubleSide,
        // Belt-and-suspenders: even if scene.fog is re-enabled later
        // the mesh material won't darken with distance. User explicitly
        // requested fog disabled for the mesh viewer.
        fog:          false,
      });
      meshLayer = new THREE.Mesh(geo, mat);
      meshLayer.castShadow = false;
      meshLayer.receiveShadow = false;
      scene.add(meshLayer);
      // Add a single soft directional light so the mesh isn't flat-
      // shaded into black on the side opposite the (implicit) light.
      if (!meshLightAdded) {
        const key  = new THREE.DirectionalLight(0xffffff, 0.9);
        key.position.set(2, 4, 2);
        const fill = new THREE.AmbientLight(0xffffff, 0.45);
        scene.add(key); scene.add(fill);
        meshLightAdded = true;
      }
      meshLayer.visible = true;
      meshCachedURL = cacheKey;
      return {
        vertexCount:   geo.getAttribute("position")?.count ?? 0,
        triangleCount: (geo.index?.count ?? 0) / 3,
      };
    },

    /** Toggle mesh vs point-cloud visibility. INSPECT calls
     *  `setMeshVisible(true)` when the user clicks MESH and the mesh
     *  PLY has loaded; `false` returns to POINTS/COLOR display. */
    setMeshVisible(v) {
      if (meshLayer) meshLayer.visible = !!v;
      livePoints.visible = !v && livePoints.material.size > 0;
      accumPoints.visible = !v;
    },

    /** Swap the accum cloud's blending mode at runtime.
     *
     *  POINTS / heatmap visuals want AdditiveBlending — overlapping
     *  per-frame samples reinforce, giving a natural density ramp +
     *  brilliant white per-frame highlights.
     *
     *  COLOR view-mode wants NormalBlending — when many real RGB
     *  samples land on the same screen pixel, additive blending sums
     *  their channels and saturates to white (loses the actual color).
     *  Normal blending preserves the rearmost color regardless of how
     *  many points overlap. Also reduces accum opacity so depth
     *  ordering still reads through the cloud.
     *
     *  mode = "additive" (default) | "normal" */
    setAccumBlending(mode) {
      const accumMat = accumPoints.material;
      const liveMat  = livePoints.material;
      if (!accumMat || !liveMat) return;
      if (mode === "normal") {
        accumMat.blending = THREE.NormalBlending;
        accumMat.opacity  = 1.0;
        accumMat.depthWrite = true;
        liveMat.blending  = THREE.NormalBlending;
        liveMat.opacity   = 1.0;
        liveMat.depthWrite = true;
      } else {
        accumMat.blending = THREE.AdditiveBlending;
        accumMat.opacity  = 0.85;
        accumMat.depthWrite = false;
        liveMat.blending  = THREE.AdditiveBlending;
        liveMat.opacity   = 1.0;
        liveMat.depthWrite = false;
      }
      accumMat.needsUpdate = true;
      liveMat.needsUpdate  = true;
    },

    /** Set the mesh material opacity (0..1). Used by DEFECT mode to
     *  fade the mesh down so the bright-red crack outlines pop. */
    setMeshOpacity(o) {
      if (!meshLayer?.material) return;
      const m = meshLayer.material;
      const op = Math.max(0, Math.min(1, +o));
      m.transparent = op < 1;
      m.opacity = op;
      m.depthWrite = op >= 1;     // keep correct z-fighting when fully solid
      m.needsUpdate = true;
    },

    /** Replace any existing defect overlay with bright-red hull lines,
     *  a vertical flag-pole rising from each centroid, and a label
     *  sprite at the top of each pole carrying defect_id + area.
     *
     *  `items` can be:
     *    - Array of full defect objects: { hull_world, centroid_world,
     *      defect_id, area_m2, volume_m3, max_confidence }
     *    - Legacy: array of bare `[[x,y,z], …]` hull arrays. Centroid
     *      is computed; label degrades to a short auto-id.
     *
     *  Flag-pole heights stagger across 3 tiers so labels don't pile
     *  on top of each other when defects cluster — close-in-world
     *  defects get different tiers based on a centroid hash. */
    setDefectHulls(items) {
      // Tear down whatever was previously displayed.
      while (defectsGroup.children.length) {
        const child = defectsGroup.children.pop();
        child.geometry?.dispose();
        if (child.material?.map) child.material.map.dispose();
        child.material?.dispose();
      }
      defectPickables.length = 0;
      defectFlagMap.clear();
      if (!Array.isArray(items) || items.length === 0) {
        defectsGroup.visible = false;
        return;
      }

      // Normalise to the rich shape. Legacy bare-hull arrays still work.
      const defects = items.map((d, i) => {
        if (Array.isArray(d)) {
          // Bare hull array — compute centroid ourselves.
          const n = d.length || 1;
          let cx = 0, cy = 0, cz = 0;
          for (const [x, y, z] of d) { cx += x; cy += y; cz += z; }
          return {
            hull_world: d,
            centroid_world: [cx / n, cy / n, cz / n],
            defect_id: `auto-${i}`,
            area_m2: null,
            volume_m3: null,
          };
        }
        return d;
      });

      // Shared materials — clone per child only where geometries differ
      // (the hull-loop and dot materials are mutated per cluster only
      // for colour, which we don't vary today).
      const hullMat = new THREE.LineBasicMaterial({
        color: 0xff2a2a,
        linewidth: 2,
        depthTest: false,
        transparent: true,
        opacity: 0.95,
        fog: false,
      });
      const poleMat = new THREE.LineBasicMaterial({
        color: 0xff8c1a,                    // amber — distinct from the crimson hulls
        depthTest: false,
        transparent: true,
        opacity: 0.85,
        fog: false,
      });
      const dotGeo = new THREE.SphereGeometry(0.04, 12, 8);
      const dotMat = new THREE.MeshBasicMaterial({
        color: 0xff2a2a, depthTest: false, transparent: true, opacity: 0.95, fog: false,
      });
      const flagHeadGeo = new THREE.SphereGeometry(0.07, 14, 10);
      const flagHeadMat = new THREE.MeshBasicMaterial({
        color: 0xffcc00, depthTest: false, transparent: true, opacity: 0.95, fog: false,
      });

      // Pole-height staggering. We pick a base height from the scene
      // scale (so flags read at the right size on both 2 m and 20 m
      // scans) and stagger across 3 tiers. Tier picked by a stable
      // hash of the centroid so neighbouring defects nearly always
      // land on different tiers — labels don't pile up in screen
      // space. Sorted-by-area helps too: the biggest defect always
      // gets the tallest pole and reads first.
      const sceneRadius = (() => {
        if (!defects.length) return 1.0;
        let cx = 0, cy = 0, cz = 0;
        for (const d of defects) {
          const [x, y, z] = d.centroid_world;
          cx += x; cy += y; cz += z;
        }
        cx /= defects.length; cy /= defects.length; cz /= defects.length;
        let r2 = 0;
        for (const d of defects) {
          const [x, y, z] = d.centroid_world;
          const dx = x - cx, dy = y - cy, dz = z - cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > r2) r2 = d2;
        }
        return Math.max(1.0, Math.sqrt(r2));
      })();
      const baseHeight = Math.max(0.45, Math.min(1.6, sceneRadius * 0.18));
      const tiers = [baseHeight, baseHeight * 1.35, baseHeight * 1.75];

      // Sort by area desc so the biggest cluster paints last + reads
      // on top of any overlapping smaller-cluster sprites.
      const sorted = defects.slice().sort((a, b) =>
        (Number(b.area_m2) || 0) - (Number(a.area_m2) || 0));

      sorted.forEach((d, idx) => {
        const hull = d.hull_world;
        const [cx, cy, cz] = d.centroid_world;

        // Stable per-defect tier index. Greedy collision avoidance:
        // sort all already-placed flag-heads by 2D distance to this
        // one in the world XZ plane, and pick the tier least used by
        // close neighbours. Falls back to a deterministic hash for
        // the first pass.
        let tierIdx;
        const neighbourTiers = [0, 0, 0];
        const NEAR_RADIUS_SQ = (baseHeight * 1.2) ** 2;
        for (let j = 0; j < idx; j++) {
          const prev = sorted[j];
          const [px, , pz] = prev.centroid_world;
          const dxz = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
          if (dxz < NEAR_RADIUS_SQ) {
            neighbourTiers[prev._tierIdx] += 1;
          }
        }
        if (neighbourTiers[0] + neighbourTiers[1] + neighbourTiers[2] === 0) {
          // No neighbours — pick by hash so the global pattern stays varied.
          const h = Math.floor((Math.abs(cx * 17 + cz * 31) * 1000)) % 3;
          tierIdx = h;
        } else {
          // Pick the tier with the fewest neighbours nearby.
          tierIdx = neighbourTiers.indexOf(Math.min(...neighbourTiers));
        }
        d._tierIdx = tierIdx;
        const flagHeight = tiers[tierIdx];

        // ── Hull line loop ─────────────────────────────────────────
        const verts = new Float32Array((hull.length + 1) * 3);
        for (let i = 0; i < hull.length; i++) {
          verts[i * 3 + 0] = hull[i][0];
          verts[i * 3 + 1] = hull[i][1];
          verts[i * 3 + 2] = hull[i][2];
        }
        verts[hull.length * 3 + 0] = hull[0][0];
        verts[hull.length * 3 + 1] = hull[0][1];
        verts[hull.length * 3 + 2] = hull[0][2];
        const lineGeo = new THREE.BufferGeometry();
        lineGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
        const loop = new THREE.Line(lineGeo, hullMat.clone());
        loop.renderOrder = 999;
        defectsGroup.add(loop);

        // ── Centroid dot (also clickable) ──────────────────────────
        const dot = new THREE.Mesh(dotGeo, dotMat.clone());
        dot.position.set(cx, cy, cz);
        dot.renderOrder = 1000;
        dot.userData.defect = d;
        defectsGroup.add(dot);
        defectPickables.push(dot);

        // ── Vertical flag-pole ─────────────────────────────────────
        const tipY = cy + flagHeight;
        const poleVerts = new Float32Array([cx, cy, cz, cx, tipY, cz]);
        const poleGeo = new THREE.BufferGeometry();
        poleGeo.setAttribute("position", new THREE.BufferAttribute(poleVerts, 3));
        const pole = new THREE.Line(poleGeo, poleMat.clone());
        pole.renderOrder = 1001;
        defectsGroup.add(pole);

        // ── Flag-head sphere (a tap target above the pole) ─────────
        const head = new THREE.Mesh(flagHeadGeo, flagHeadMat.clone());
        head.position.set(cx, tipY, cz);
        head.renderOrder = 1002;
        head.userData.defect = d;
        defectsGroup.add(head);
        defectPickables.push(head);

        // ── Label sprite ───────────────────────────────────────────
        // Compose the label text from real metadata. Falls back to a
        // short id when area / volume aren't set (legacy hulls).
        const shortId = (d.defect_id || "").toString().slice(0, 8);
        const areaTxt = Number.isFinite(d.area_m2) ? `${d.area_m2.toFixed(1)} m²` : null;
        const volTxt  = Number.isFinite(d.volume_m3) ? `${d.volume_m3.toFixed(2)} m³` : null;
        const lines = [
          `#${shortId || "—"}`,
          [areaTxt, volTxt].filter(Boolean).join(" · ") || "open",
        ];
        const sprite = makeLabelSprite(lines, { image: null, imageHeight: 60 });
        // Sit it just above the flag-head sphere.
        sprite.position.set(cx, tipY + sprite.scale.y * 0.55, cz);
        sprite.renderOrder = 1003;
        sprite.userData.defect = d;
        defectsGroup.add(sprite);
        defectPickables.push(sprite);
        // Record the per-defect parts so updateDefectFlag() can rebuild
        // just the sprite (image swap-in / expanded toggle) without
        // touching the hull, pole, or pickables.
        defectFlagMap.set(d.defect_id, {
          sprite, head, dot, pole, loop, defect: d,
          lines, image: null, imageHeight: 60, expanded: false,
          noImage: false,
          tipY, cx, cy, cz,
        });
      });

      defectsGroup.visible = true;
    },

    /** Rebuild a single defect's label sprite with a fresh image OR a
     *  flipped expansion state. Used by scan-inspect.js when the lazy
     *  image fetch lands (image swap) and when the operator taps a
     *  flag (expand toggle: 60 → 120 px). */
    updateDefectFlag(defectId, opts = {}) {
      const ref = defectFlagMap.get(defectId);
      if (!ref) return false;
      if (opts.image !== undefined) ref.image = opts.image;
      if (opts.noImage !== undefined) ref.noImage = !!opts.noImage;
      if (opts.expanded !== undefined) {
        ref.expanded = !!opts.expanded;
        // Triple the canvas image-area height when expanded — the
        // baseWorldH formula in makeLabelSprite() scales the sprite's
        // world size such that this also triples the visual flag size.
        ref.imageHeight = ref.expanded ? 180 : 60;
      }
      // When the pipeline never produced a closeup image, recolour the
      // hull / pole / dot / head to a softer lemon yellow so the
      // operator can read confidence at a glance — red+amber stays
      // reserved for image-backed detections.
      if (opts.noImage === true) {
        const YELLOW = 0xffdc00;
        ref.loop?.material?.color?.setHex?.(YELLOW);
        ref.pole?.material?.color?.setHex?.(YELLOW);
        ref.dot?.material?.color?.setHex?.(YELLOW);
        ref.head?.material?.color?.setHex?.(YELLOW);
      }
      // Build the replacement sprite, swap material + scale onto the
      // existing sprite (no scene.add / remove churn).
      const fresh = makeLabelSprite(ref.lines, {
        image: ref.image,
        imageHeight: ref.imageHeight,
        noImage: ref.noImage,
      });
      // Dispose the old texture before replacing.
      const oldMap = ref.sprite.material?.map;
      if (oldMap) oldMap.dispose();
      ref.sprite.material?.dispose();
      ref.sprite.material = fresh.material;
      ref.sprite.scale.copy(fresh.scale);
      // Re-anchor the sprite so its bottom edge still hugs the
      // flag-head sphere — scale changed, so the offset to centre does too.
      ref.sprite.position.set(ref.cx, ref.tipY + fresh.scale.y * 0.55, ref.cz);
      return true;
    },

    /** Iterate every loaded defect, fire `cb(defect)` for each. Lets
     *  scan-inspect.js batch-load thumbnail images at bag-load time
     *  without re-fetching defects.json. */
    eachDefect(cb) {
      for (const ref of defectFlagMap.values()) cb(ref.defect);
    },

    /** Hide / remove the defect overlay without changing mesh state. */
    clearDefectHulls() {
      while (defectsGroup.children.length) {
        const child = defectsGroup.children.pop();
        child.geometry?.dispose();
        child.material?.dispose();
      }
      defectsGroup.visible = false;
    },

    /** Cheap show/hide on already-built hulls. Used by the DEFECTS
     *  toggle in the inspect modebar so flipping the overlay on/off
     *  doesn't dispose + rebuild the geometry. */
    setDefectVisible(v) { defectsGroup.visible = !!v; },
    hasDefectHulls() { return defectsGroup.children.length > 0; },

    /** Per-defect visibility filter. Iterates every loaded flag and
     *  toggles `.visible` on each of its five THREE objects (hull, pole,
     *  dot, head, label sprite) based on `predicate(defect)`. Used by
     *  the left-edge MIN AREA slider + the YELLOW toggle in scan-inspect
     *  so dragging the slider doesn't dispose + rebuild geometry on
     *  every frame — it just flips visibility bits, which is O(N) with
     *  N ≈ 35 and stays smooth at 60 fps. */
    filterDefects(predicate) {
      if (typeof predicate !== "function") return;
      for (const ref of defectFlagMap.values()) {
        const v = !!predicate(ref.defect);
        if (ref.sprite) ref.sprite.visible = v;
        if (ref.head)   ref.head.visible   = v;
        if (ref.dot)    ref.dot.visible    = v;
        if (ref.pole)   ref.pole.visible   = v;
        if (ref.loop)   ref.loop.visible   = v;
      }
    },

    // ── MODEL A overlay ───────────────────────────────────────────────
    // Independent mirror of setDefectHulls() for the multi-class
    // airframe detector (modela.json). Identical hull-loop + flag-pole +
    // label-sprite geometry and pole-staggering, but each defect's loop /
    // dot / pole / flag-head is coloured by its `modela_class` via the
    // MODELA_COLORS lookup instead of the fixed crimson/amber DEFECT
    // palette. Builds into `modelaGroup`, caches into `modelaFlagMap`,
    // and (deliberately) registers NO click pickables — Model-A flags are
    // display-only for v1. Never touches the DEFECT group/map/pickables.
    setModelaHulls(items) {
      // Tear down whatever was previously displayed.
      while (modelaGroup.children.length) {
        const child = modelaGroup.children.pop();
        child.geometry?.dispose();
        if (child.material?.map) child.material.map.dispose();
        child.material?.dispose();
      }
      modelaFlagMap.clear();
      if (!Array.isArray(items) || items.length === 0) {
        modelaGroup.visible = false;
        return;
      }

      // Normalise to the rich shape. Legacy bare-hull arrays still work.
      const defects = items.map((d, i) => {
        if (Array.isArray(d)) {
          // Bare hull array — compute centroid ourselves.
          const n = d.length || 1;
          let cx = 0, cy = 0, cz = 0;
          for (const [x, y, z] of d) { cx += x; cy += y; cz += z; }
          return {
            hull_world: d,
            centroid_world: [cx / n, cy / n, cz / n],
            defect_id: `auto-${i}`,
            modela_class: null,
            area_m2: null,
          };
        }
        return d;
      });

      const dotGeo = new THREE.SphereGeometry(0.04, 12, 8);
      const flagHeadGeo = new THREE.SphereGeometry(0.07, 14, 10);

      // Pole-height staggering — same scheme as setDefectHulls().
      const sceneRadius = (() => {
        if (!defects.length) return 1.0;
        let cx = 0, cy = 0, cz = 0;
        for (const d of defects) {
          const [x, y, z] = d.centroid_world;
          cx += x; cy += y; cz += z;
        }
        cx /= defects.length; cy /= defects.length; cz /= defects.length;
        let r2 = 0;
        for (const d of defects) {
          const [x, y, z] = d.centroid_world;
          const dx = x - cx, dy = y - cy, dz = z - cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > r2) r2 = d2;
        }
        return Math.max(1.0, Math.sqrt(r2));
      })();
      const baseHeight = Math.max(0.45, Math.min(1.6, sceneRadius * 0.18));
      const tiers = [baseHeight, baseHeight * 1.35, baseHeight * 1.75];

      // Sort by area desc so the biggest cluster paints last + reads
      // on top of any overlapping smaller-cluster sprites.
      const sorted = defects.slice().sort((a, b) =>
        (Number(b.area_m2) || 0) - (Number(a.area_m2) || 0));

      sorted.forEach((d, idx) => {
        const hull = d.hull_world;
        const [cx, cy, cz] = d.centroid_world;

        // Per-class colour. Unknown / missing class → fallback amber.
        const cls = (d.modela_class || "").toString().toLowerCase();
        const color = MODELA_COLORS[cls] ?? MODELA_FALLBACK_COLOR;

        // Per-cluster materials (coloured by class).
        const hullMat = new THREE.LineBasicMaterial({
          color, linewidth: 2, depthTest: false,
          transparent: true, opacity: 0.95, fog: false,
        });
        const poleMat = new THREE.LineBasicMaterial({
          color, depthTest: false, transparent: true, opacity: 0.85, fog: false,
        });
        const dotMat = new THREE.MeshBasicMaterial({
          color, depthTest: false, transparent: true, opacity: 0.95, fog: false,
        });
        const flagHeadMat = new THREE.MeshBasicMaterial({
          color, depthTest: false, transparent: true, opacity: 0.95, fog: false,
        });

        // Stable per-defect tier index. Greedy collision avoidance —
        // identical logic to setDefectHulls().
        let tierIdx;
        const neighbourTiers = [0, 0, 0];
        const NEAR_RADIUS_SQ = (baseHeight * 1.2) ** 2;
        for (let j = 0; j < idx; j++) {
          const prev = sorted[j];
          const [px, , pz] = prev.centroid_world;
          const dxz = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
          if (dxz < NEAR_RADIUS_SQ) {
            neighbourTiers[prev._tierIdx] += 1;
          }
        }
        if (neighbourTiers[0] + neighbourTiers[1] + neighbourTiers[2] === 0) {
          const h = Math.floor((Math.abs(cx * 17 + cz * 31) * 1000)) % 3;
          tierIdx = h;
        } else {
          tierIdx = neighbourTiers.indexOf(Math.min(...neighbourTiers));
        }
        d._tierIdx = tierIdx;
        const flagHeight = tiers[tierIdx];

        // ── Hull line loop ─────────────────────────────────────────
        const verts = new Float32Array((hull.length + 1) * 3);
        for (let i = 0; i < hull.length; i++) {
          verts[i * 3 + 0] = hull[i][0];
          verts[i * 3 + 1] = hull[i][1];
          verts[i * 3 + 2] = hull[i][2];
        }
        verts[hull.length * 3 + 0] = hull[0][0];
        verts[hull.length * 3 + 1] = hull[0][1];
        verts[hull.length * 3 + 2] = hull[0][2];
        const lineGeo = new THREE.BufferGeometry();
        lineGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
        const loop = new THREE.Line(lineGeo, hullMat);
        loop.renderOrder = 999;
        modelaGroup.add(loop);

        // ── Centroid dot ───────────────────────────────────────────
        const dot = new THREE.Mesh(dotGeo, dotMat);
        dot.position.set(cx, cy, cz);
        dot.renderOrder = 1000;
        modelaGroup.add(dot);

        // ── Vertical flag-pole ─────────────────────────────────────
        const tipY = cy + flagHeight;
        const poleVerts = new Float32Array([cx, cy, cz, cx, tipY, cz]);
        const poleGeo = new THREE.BufferGeometry();
        poleGeo.setAttribute("position", new THREE.BufferAttribute(poleVerts, 3));
        const pole = new THREE.Line(poleGeo, poleMat);
        pole.renderOrder = 1001;
        modelaGroup.add(pole);

        // ── Flag-head sphere ───────────────────────────────────────
        const head = new THREE.Mesh(flagHeadGeo, flagHeadMat);
        head.position.set(cx, tipY, cz);
        head.renderOrder = 1002;
        modelaGroup.add(head);

        // ── Label sprite ───────────────────────────────────────────
        // CLASS (uppercased) on line 1, area on line 2.
        const classTxt = cls ? cls.toUpperCase() : "—";
        const areaTxt = Number.isFinite(d.area_m2) ? `${d.area_m2.toFixed(1)} m²` : "open";
        const lines = [classTxt, areaTxt];
        const sprite = makeLabelSprite(lines, { image: null, imageHeight: 60 });
        sprite.position.set(cx, tipY + sprite.scale.y * 0.55, cz);
        sprite.renderOrder = 1003;
        modelaGroup.add(sprite);

        modelaFlagMap.set(d.defect_id, {
          sprite, head, dot, pole, loop, defect: d,
          tipY, cx, cy, cz,
        });
      });

      modelaGroup.visible = true;
    },

    /** Hide / remove the Model-A overlay without changing mesh state. */
    clearModelaHulls() {
      while (modelaGroup.children.length) {
        const child = modelaGroup.children.pop();
        child.geometry?.dispose();
        if (child.material?.map) child.material.map.dispose();
        child.material?.dispose();
      }
      modelaFlagMap.clear();
      modelaGroup.visible = false;
    },

    /** Cheap show/hide on already-built Model-A hulls. Mirror of
     *  setDefectVisible() for the MODEL A toggle. */
    setModelaVisible(v) { modelaGroup.visible = !!v; },
    hasModelaHulls() { return modelaGroup.children.length > 0; },

    /** Per-defect visibility filter for the Model-A overlay. Mirror of
     *  filterDefects() — flips `.visible` on each flag's five THREE
     *  objects based on `predicate(defect)`. */
    filterModela(predicate) {
      if (typeof predicate !== "function") return;
      for (const ref of modelaFlagMap.values()) {
        const v = !!predicate(ref.defect);
        if (ref.sprite) ref.sprite.visible = v;
        if (ref.head)   ref.head.visible   = v;
        if (ref.dot)    ref.dot.visible    = v;
        if (ref.pole)   ref.pole.visible   = v;
        if (ref.loop)   ref.loop.visible   = v;
      }
    },

    /** Programmatic focus — equivalent to tapping a flag. Used when an
     *  external UI (e.g. a detail card on the side) wants to drive the
     *  camera. `defect` is the same shape passed to setDefectHulls(). */
    focusDefect(defect) { _focusDefectImpl(defect); },

    /** Set a callback fired whenever the user taps a defect flag.
     *  Receives the full defect object. Replaces any prior callback. */
    setOnDefectClick(cb) { onDefectClickCb = (typeof cb === "function") ? cb : null; },

    /** Remove the mesh from the scene entirely (used on scan switch
     *  so the next bag's mesh isn't sitting underneath the new cloud).
     *  Also resets the URL cache so a re-load of the SAME mesh after
     *  a clearMesh() goes through the fetch path again. */
    clearMesh() {
      meshCachedURL = null;
      if (meshLayer) {
        scene.remove(meshLayer);
        meshLayer.geometry?.dispose();
        meshLayer.material?.dispose();
        meshLayer = null;
      }
      while (defectsGroup.children.length) {
        const child = defectsGroup.children.pop();
        child.geometry?.dispose();
        child.material?.dispose();
      }
      defectsGroup.visible = false;
      // Tear down the Model-A overlay too so a scan-switch doesn't leave
      // the previous bag's class hulls sitting under the new cloud.
      while (modelaGroup.children.length) {
        const child = modelaGroup.children.pop();
        child.geometry?.dispose();
        if (child.material?.map) child.material.map.dispose();
        child.material?.dispose();
      }
      modelaFlagMap.clear();
      modelaGroup.visible = false;
    },

    /** True if a mesh has been loaded into the scene. */
    hasMesh() { return meshLayer != null; },

    /** Resize the camera-pose marker's frustum so it actually
     *  represents the FOV of the camera that captured the bag. Call
     *  this once per scan, after the parser has surfaced intrinsics.
     *
     *  intr = { fx, fy, cx, cy, width, height }
     *  depth = far-plane distance in metres (default 0.4 m).
     *
     *  Without this, the marker is a static placeholder cone — the
     *  user can't visually distinguish a wide D455 frustum from the
     *  iPad LiDAR's narrower one. */
    setFrustum(intr, depth = 0.4) {
      if (!intr) return;
      const { fx, fy, cx, cy, width, height } = intr;
      if (!Number.isFinite(fx) || !Number.isFinite(fy)) return;
      const positions = buildFrustumPositions(fx, fy, cx, cy, width, height, depth);
      frustumGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      frustumGeo.attributes.position.needsUpdate = true;
      frustumGeo.computeBoundingSphere();
      _updateFarFill(positions);
    },

    /** Hard reset of camera + OrbitControls state. Used between bags so
     *  rotations / zooms / momentum from the previous scan don't carry
     *  over. `frameView()` immediately after re-positions for the new
     *  bag; calling this first ensures we start from a clean slate
     *  regardless of how the user manipulated the camera mid-scrub on
     *  the previous bag. */
    resetView() {
      controls.target.set(0, 0, 0);
      camera.position.set(0, 0.6, 1.8);
      camera.zoom = 1;
      camera.up.set(0, 1, 0);
      camera.near = 0.01;
      camera.far  = 10000;
      camera.updateProjectionMatrix();
      // Drop any inertia / damping carry-over and clamp the OrbitControls
      // distance range back to a generous envelope — frameView will
      // re-set this with the new scene scale, but in the gap between
      // resetView and frameView we don't want tight defaults clipping
      // the previous scan's view.
      controls.minDistance = 0.05;
      controls.maxDistance = 10000;
      if (typeof controls.reset === "function") {
        // OrbitControls.reset() restores controls.target0/position0/zoom0
        // — which we set above — and clears any damping velocity.
        controls.target0?.copy(controls.target);
        controls.position0?.copy(camera.position);
        if ("zoom0" in controls) controls.zoom0 = 1;
        controls.reset();
      } else {
        controls.update();
      }
    },

    /** Frame the OrbitControls camera around an explicit world bounding
     *  box. INSPECT panel calls this after loading a bag so the cloud's
     *  full extent lands inside the viewport — without it the camera's
     *  hard-coded `(0, 0.6, 1.8)` preset misses scans whose data sits
     *  off-axis (e.g. iPad walks where the device travels meters away
     *  from origin, putting the cloud at z>0 *behind* the default
     *  camera).
     *
     *  bbox = { center: [x,y,z], radius: number } (extra fields ignored). */
    frameView(bbox) {
      if (!bbox || !Array.isArray(bbox.center)) return;
      const [cx, cy, cz] = bbox.center;
      const r = Math.max(0.5, bbox.radius || 1);
      // Distance from target so the bbox sphere fits within the FOV.
      // For a 55° vertical FOV, distance = r / sin(fov/2).
      const fov = camera.fov * Math.PI / 180;
      const dist = r / Math.sin(fov / 2) * 1.2;   // 1.2× for breathing room
      controls.target.set(cx, cy, cz);
      // Aspect-aware camera placement. For "flat-ish" scenes (wide city
      // blocks, tabletop tank scans) keep the current 3/4-overhead
      // angle so the user sees the layout. For tall narrow buildings
      // (towers, skyscrapers) we want a more eye-level side-on view so
      // the vertical extent reads as height instead of being
      // foreshortened into a smear of overlapping rooftop hits.
      let yOffset = 0.50;        // overhead bias
      let zOffset = 0.85;        // pull-back
      if (bbox.min && bbox.max) {
        const yExt = Math.max(0.01, bbox.max[1] - bbox.min[1]);
        const xExt = Math.max(0.01, bbox.max[0] - bbox.min[0]);
        const zExt = Math.max(0.01, bbox.max[2] - bbox.min[2]);
        const horiz = Math.max(xExt, zExt);
        const tallness = yExt / horiz;     // 0=flat, 1=cube, >1=tall
        // tallness 1   → yOffset 0.50  zOffset 0.85   (current)
        // tallness 2   → yOffset 0.32  zOffset 0.95
        // tallness 5   → yOffset 0.18  zOffset 0.98
        // tallness 0.3 → yOffset 0.65  zOffset 0.75   (wide → more top-down)
        const k = Math.max(0.3, Math.min(5, tallness));
        yOffset = Math.max(0.18, Math.min(0.65, 0.5 / Math.pow(k, 0.6)));
        zOffset = Math.max(0.75, Math.min(1.0,  0.85 + 0.13 * Math.log10(k)));
      }
      camera.position.set(cx, cy + dist * yOffset, cz + dist * zOffset);
      camera.near = Math.max(0.01, r * 0.005);
      // Generous absolute far-plane envelope (at least 5 km, or 200×
      // the scene radius, whichever is larger). The previous r*50
      // produced visible clipping "black walls" when the user panned
      // or zoomed past the scene's bounding-sphere radius — the cloud
      // would fall behind the far plane and disappear. 5 km is well
      // past anything an iPad LiDAR walk can plausibly cover, and the
      // depth-buffer precision penalty is negligible since `near` still
      // scales with r.
      camera.far  = Math.max(5000, r * 200);
      // OrbitControls clamps the camera distance — only clamp the
      // CLOSE side so the user can't intersect points; let zooming
      // OUT be unbounded so they can never "hit a wall" panning around
      // small scenes.
      controls.minDistance = Math.max(0.01, r * 0.05);
      controls.maxDistance = Math.max(5000, r * 200);
      camera.updateProjectionMatrix();
      controls.update();
      // Auto-scale point sprite sizes so they stay visible regardless
      // of scene extent. At r=1 m (indoor LiDAR), keep the baseline.
      // At r=200 m (city block), bump ~40× so a 1.8 cm baseline becomes
      // ~0.7 m points — visible against the larger backdrop.
      sceneScale = Math.max(1, r / 5);
      livePoints.material.size  = liveBaseSize  * sceneScale;
      accumPoints.material.size = accumBaseSize * sceneScale;
      livePoints.material.needsUpdate  = true;
      accumPoints.material.needsUpdate = true;
    },

    /** Wire-format frame from the network — used by the operator-side
     *  scan tab + bench tile. Decodes + sets as live preview only. */
    async setFrame(buf) {
      const decoded = await decodeWireFrame(buf);
      if (!decoded) return 0;
      const { count, dv } = decoded;
      if (count === 0 || !dv) {
        liveGeo.setDrawRange(0, 0); liveCount = 0; return 0;
      }
      const n = Math.min(count, MAX_LIVE);
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < n; i++) {
        cx += dv.getInt16(i * 9 + 0, true);
        cy += dv.getInt16(i * 9 + 2, true);
        cz += dv.getInt16(i * 9 + 4, true);
      }
      cx = cx / n / 1000; cy = cy / n / 1000; cz = cz / n / 1000;
      const raw = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
      for (let i = 0; i < n; i++) {
        livePos[i * 3 + 0] = dv.getInt16(i * 9 + 0, true) / 1000 - cx;
        livePos[i * 3 + 1] = dv.getInt16(i * 9 + 2, true) / 1000 - cy;
        livePos[i * 3 + 2] = dv.getInt16(i * 9 + 4, true) / 1000 - cz;
        liveCol[i * 3 + 0] = raw[i * 9 + 6] / 255;
        liveCol[i * 3 + 1] = raw[i * 9 + 7] / 255;
        liveCol[i * 3 + 2] = raw[i * 9 + 8] / 255;
      }
      liveGeo.attributes.position.needsUpdate = true;
      liveGeo.attributes.color.needsUpdate = true;
      liveGeo.setDrawRange(0, n);
      liveCount = n;
      return n;
    },

    /** Set the LIVE preview from a list of [x,y,z,r,g,b] tuples (camera
     *  or world frame — we re-centre on this frame's centroid). */
    setPoints(pts) {
      if (pts.length === 0) {
        liveGeo.setDrawRange(0, 0); liveCount = 0; return 0;
      }
      if (mode === "world") {
        setLiveAbsolute(pts);
      } else {
        const [cx, cy, cz] = centroid(pts);
        applyFrameToLive(pts, cx, cy, cz);
      }
      return liveCount;
    },

    /** Append a list of [x,y,z,r,g,b] tuples to the ACCUMULATED cloud.
     *  In ``"frame"`` mode (legacy) re-centres on the per-frame centroid
     *  so the cloud hangs around origin. In ``"world"`` mode appends the
     *  points unchanged — the SLAMWorld owns the coordinates. */
    addToAccum(pts) {
      if (pts.length === 0) return accumOffset;
      if (mode === "world") {
        // Append absolute, don't recenter
        const space = MAX_ACCUM - accumOffset;
        const toAdd = Math.min(pts.length, space);
        for (let i = 0; i < toAdd; i++) {
          const p = pts[i];
          const ai = (accumOffset + i) * 3;
          accumPos[ai + 0] = p[0];
          accumPos[ai + 1] = p[1];
          accumPos[ai + 2] = p[2];
          accumCol[ai + 0] = p[3] / 255;
          accumCol[ai + 1] = p[4] / 255;
          accumCol[ai + 2] = p[5] / 255;
        }
        accumOffset += toAdd;
        accumGeo.attributes.position.needsUpdate = true;
        accumGeo.attributes.color.needsUpdate = true;
        accumGeo.setDrawRange(0, accumOffset);
        // Live mirrors the same frame
        setLiveAbsolute(pts);
        return accumOffset;
      }
      const [cx, cy, cz] = centroid(pts);
      applyFrameToLive(pts, cx, cy, cz);
      appendToAccum(pts, cx, cy, cz);
      return accumOffset;
    },

    /** Unified SLAMWorld update — replace both layers in absolute world
     *  coordinates and update the camera marker. ``livePts`` is the
     *  current frame, ``accumPts`` is the canonical voxel map. */
    setWorldFrame(livePts, accumPts, pose) {
      if (mode !== "world") this.setMode("world");
      if (livePts && livePts.length) setLiveAbsolute(livePts);
      if (accumPts) setAccumAbsolute(accumPts);
      if (pose) this.setCameraMarker(pose);
    },

    /** Position the camera-frustum marker at the iPad's current world
     *  pose. Called every onPose tick by the scanner client AND by the
     *  INSPECT panel as the user scrubs through a recorded scan.
     *
     *  Accepts either layout for `position` / `quaternion`:
     *    - SLAMWorld scanner-client form: arrays
     *        position:   [px, py, pz]
     *        quaternion: [qw, qx, qy, qz]   (w-first)
     *    - scan-inspect form: Three.js-style objects
     *        position:   { x, y, z }
     *        quaternion: { x, y, z, w }
     *
     *  Without this dual-form the INSPECT panel throws "object is not
     *  iterable (cannot read property Symbol(Symbol.iterator))" trying
     *  to destructure the object form, the bag-load chain unwinds, and
     *  the user sees "load failed" instead of a point cloud. */
    setCameraMarker(pose) {
      if (!pose) return;
      let px = 0, py = 0, pz = 0;
      const p = pose.position;
      if (Array.isArray(p))         { [px, py, pz] = p; }
      else if (p && typeof p === "object") { px = p.x ?? 0; py = p.y ?? 0; pz = p.z ?? 0; }

      let qx = 0, qy = 0, qz = 0, qw = 1;
      const q = pose.quaternion;
      if (Array.isArray(q))         { [qw, qx, qy, qz] = q; }
      else if (q && typeof q === "object") {
        qx = q.x ?? 0; qy = q.y ?? 0; qz = q.z ?? 0; qw = q.w ?? 1;
      }
      markerGroup.position.set(px, py, pz);
      markerGroup.quaternion.set(qx, qy, qz, qw);
    },

    /** Camera path through [[x,y,z], …] world positions (empty clears it). */
    setTrajectory(points) {
      const pts = Array.isArray(points) ? points.filter(p => p && p.length >= 3 && p.every(Number.isFinite)) : [];
      const arr = new Float32Array(pts.length * 3);
      pts.forEach((p, i) => { arr[i * 3] = p[0]; arr[i * 3 + 1] = p[1]; arr[i * 3 + 2] = p[2]; });
      trajGeo.setAttribute("position", new THREE.BufferAttribute(arr, 3));
      trajGeo.setDrawRange(0, pts.length);
      trajLine.visible = trajDots.visible = poseVisible && pts.length > 1;
      return pts.length;
    },
    /** Show / hide the pose overlay (camera path + current-pose frustum). */
    setPoseVisible(on) {
      poseVisible = !!on;
      trajLine.visible = trajDots.visible = poseVisible && (trajGeo.attributes.position?.count ?? 0) > 1;
      markerGroup.visible = poseVisible && mode === "world";
    },
    /** Clear the accumulated cloud. Call on RESET. */
    resetAccum() {
      accumPos.fill(0); accumCol.fill(0);
      accumOffset = 0;
      accumGeo.setDrawRange(0, 0);
      accumGeo.attributes.position.needsUpdate = true;
      accumGeo.attributes.color.needsUpdate = true;
    },

    // ── Compat shims (older callers in app.js) ────────────────────
    resetFrame() { /* no-op — frame stabilisation is now per-call */ },
    setCameraPose(_q, _t) { /* no-op — OrbitControls is the truth */ },
    setCameraQuat(_q)     { /* no-op */ },

    pointCount() { return liveCount; },
    accumCount() { return accumOffset; },

    dispose() {
      alive = false;
      ro.disconnect();
      controls.dispose();
      try { renderer.dispose(); } catch (_) {}
    },
  };
}
