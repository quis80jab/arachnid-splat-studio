const OSM_UA = "ARACHNID-Splat-Studio/0.1 (https://arachnidsys.com; ben@arachnidsys.com)";
const tileCache = new Map();
const TILE_CACHE_MAX = 128;

export function areaFromNominatim(json) {
  const address = json?.address || {};
  return String(
    address.neighbourhood
    || address.suburb
    || address.quarter
    || address.city_district
    || address.village
    || address.hamlet
    || address.town
    || address.city
    || address.county
    || json?.name
    || ""
  ).trim();
}

export async function reverseGeocodeArea(lat, lon, { fetchImpl = fetch } = {}) {
  const latitude = Number(lat);
  const longitude = Number(lon);
  if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
    throw new Error("lat and lon required");
  }
  const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${encodeURIComponent(latitude)}&lon=${encodeURIComponent(longitude)}&zoom=16&addressdetails=1`;
  const response = await fetchImpl(url, {
    headers: { "User-Agent": OSM_UA, Accept: "application/json" },
    signal: AbortSignal.timeout(2500),
  });
  if (!response.ok) throw new Error(`nominatim HTTP ${response.status}`);
  const json = await response.json();
  return { area: areaFromNominatim(json), displayName: json.display_name || null };
}

export async function fetchOsmTile(z, x, y, { fetchImpl = fetch } = {}) {
  const zoom = Number(z);
  const tileX = Number(x);
  const tileY = Number(y);
  const n = 2 ** zoom;
  if (!Number.isInteger(zoom) || zoom < 0 || zoom > 19) throw new Error("bad tile zoom");
  if (!Number.isInteger(tileX) || !Number.isInteger(tileY) || tileX < 0 || tileY < 0 || tileX >= n || tileY >= n) {
    throw new Error("bad tile index");
  }
  const key = `${zoom}/${tileX}/${tileY}`;
  const cached = tileCache.get(key);
  if (cached) return cached;
  const response = await fetchImpl(`https://tile.openstreetmap.org/${zoom}/${tileX}/${tileY}.png`, {
    headers: { "User-Agent": OSM_UA, Accept: "image/png" },
    signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) throw new Error(`osm tile HTTP ${response.status}`);
  const bytes = Buffer.from(await response.arrayBuffer());
  const tile = { bytes, type: response.headers.get("content-type") || "image/png" };
  tileCache.set(key, tile);
  if (tileCache.size > TILE_CACHE_MAX) tileCache.delete(tileCache.keys().next().value);
  return tile;
}
