const TILE_SIZE = 256;
const tileImages = new Map();
const pendingDraw = new WeakMap();
const lastDraw = new WeakMap();

export function gpsPoints(cues, { max = 400 } = {}) {
  const points = (cues || []).filter((cue) => (
    Number.isFinite(cue?.latitude) && Number.isFinite(cue?.longitude)
  ));
  if (points.length <= max) return points;
  const step = Math.ceil(points.length / max);
  const sampled = points.filter((_, index) => index % step === 0);
  const last = points[points.length - 1];
  if (sampled[sampled.length - 1] !== last) sampled.push(last);
  return sampled;
}

export function lonToTileX(lon, z) {
  return ((Number(lon) + 180) / 360) * (2 ** z);
}

export function latToTileY(lat, z) {
  const rad = (Number(lat) * Math.PI) / 180;
  return (1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2 * (2 ** z);
}

export function worldPixel(lat, lon, z) {
  return {
    x: lonToTileX(lon, z) * TILE_SIZE,
    y: latToTileY(lat, z) * TILE_SIZE,
  };
}

export function fitOsmView(points, width, height, { minZ = 12, maxZ = 18, pad = 24 } = {}) {
  if (!points.length) return null;
  const lats = points.map((point) => point.latitude);
  const lons = points.map((point) => point.longitude);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);
  const spanLat = Math.max(maxLat - minLat, 1e-5);
  const spanLon = Math.max(maxLon - minLon, 1e-5);
  let z = maxZ;
  for (; z > minZ; z -= 1) {
    const a = worldPixel(minLat - spanLat * 0.08, minLon - spanLon * 0.08, z);
    const b = worldPixel(maxLat + spanLat * 0.08, maxLon + spanLon * 0.08, z);
    if (Math.abs(b.x - a.x) <= width - pad && Math.abs(b.y - a.y) <= height - pad) break;
  }
  const center = worldPixel((minLat + maxLat) / 2, (minLon + maxLon) / 2, z);
  return {
    z,
    originX: center.x - width / 2,
    originY: center.y - height / 2,
  };
}

export function tilesForView(view, width, height) {
  if (!view) return [];
  const n = 2 ** view.z;
  const minX = Math.floor(view.originX / TILE_SIZE);
  const maxX = Math.floor((view.originX + width) / TILE_SIZE);
  const minY = Math.floor(view.originY / TILE_SIZE);
  const maxY = Math.floor((view.originY + height) / TILE_SIZE);
  const tiles = [];
  for (let x = minX; x <= maxX; x += 1) {
    for (let y = minY; y <= maxY; y += 1) {
      if (y < 0 || y >= n) continue;
      const tx = ((x % n) + n) % n;
      tiles.push({
        z: view.z,
        x: tx,
        y,
        dx: x * TILE_SIZE - view.originX,
        dy: y * TILE_SIZE - view.originY,
      });
    }
  }
  return tiles;
}

export function screenPoint(view, lat, lon) {
  const pixel = worldPixel(lat, lon, view.z);
  return { x: pixel.x - view.originX, y: pixel.y - view.originY };
}

function tileUrl(tile, tileBase) {
  return `${tileBase.replace(/\/+$/, "")}/${tile.z}/${tile.x}/${tile.y}`;
}

function tileImage(url, onReady) {
  const hit = tileImages.get(url);
  if (hit?.complete && hit.naturalWidth) return hit;
  if (hit) return null;
  if (typeof Image === "undefined") return null;
  const img = new Image();
  img.decoding = "async";
  img.onload = () => onReady?.(url);
  img.onerror = () => onReady?.(url);
  img.src = url;
  tileImages.set(url, img);
  return img.complete && img.naturalWidth ? img : null;
}

function scheduleDraw(canvas) {
  if (pendingDraw.get(canvas)) return;
  pendingDraw.set(canvas, true);
  const redraw = () => {
    pendingDraw.delete(canvas);
    const saved = lastDraw.get(canvas);
    if (saved) drawOsmTrack(canvas, saved.cues, saved.time, saved.options);
  };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(redraw);
  else redraw();
}

export function drawOsmTrack(canvas, cues, currentTime = 0, options = {}) {
  const points = gpsPoints(cues);
  if (!canvas || !points.length) return false;
  const width = options.width || 520;
  const height = options.height || 220;
  const tileBase = options.tileBase || "/api/geo/tile";
  lastDraw.set(canvas, { cues, time: currentTime, options: { ...options, width, height, tileBase } });
  canvas.width = width;
  canvas.height = height;
  const view = fitOsmView(points, width, height);
  const context = canvas.getContext("2d");
  context.fillStyle = "#12161c";
  context.fillRect(0, 0, width, height);
  if (!view) return false;
  for (const tile of tilesForView(view, width, height)) {
    const img = tileImage(tileUrl(tile, tileBase), () => scheduleDraw(canvas));
    if (img) context.drawImage(img, tile.dx, tile.dy, TILE_SIZE, TILE_SIZE);
  }
  context.strokeStyle = "rgba(255,80,40,.92)";
  context.lineWidth = 2.5;
  context.beginPath();
  points.forEach((cue, index) => {
    const point = screenPoint(view, cue.latitude, cue.longitude);
    if (index) context.lineTo(point.x, point.y);
    else context.moveTo(point.x, point.y);
  });
  context.stroke();
  const active = points.reduce((best, cue) => (
    Math.abs(cue.start - currentTime) < Math.abs(best.start - currentTime) ? cue : best
  ), points[0]);
  const marker = screenPoint(view, active.latitude, active.longitude);
  context.fillStyle = "#fff";
  context.beginPath();
  context.arc(marker.x, marker.y, 5, 0, Math.PI * 2);
  context.fill();
  context.strokeStyle = "#ff2200";
  context.lineWidth = 2;
  context.stroke();
  return true;
}
