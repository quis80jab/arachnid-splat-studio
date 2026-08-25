import assert from "node:assert/strict";
import { test } from "node:test";
import {
  fitOsmView,
  gpsPoints,
  latToTileY,
  lonToTileX,
  screenPoint,
  tilesForView,
} from "../public/osm-map.js";
import { areaFromNominatim } from "../lib/geo.mjs";

test("projects GPS into OSM tile space", () => {
  assert.equal(lonToTileX(0, 1), 1);
  assert.equal(lonToTileX(-180, 3), 0);
  assert.ok(Math.abs(latToTileY(0, 1) - 1) < 1e-9);
});

test("fits a short DJI track and keeps the scrub point on canvas", () => {
  const cues = [
    { latitude: 25.7980, longitude: -80.1895, start: 0 },
    { latitude: 25.7984, longitude: -80.1891, start: 1 },
    { latitude: 25.7988, longitude: -80.1886, start: 2 },
  ];
  const points = gpsPoints(cues);
  const view = fitOsmView(points, 520, 220);
  assert.ok(view.z >= 12 && view.z <= 18);
  const tiles = tilesForView(view, 520, 220);
  assert.ok(tiles.length >= 1);
  const marker = screenPoint(view, cues[1].latitude, cues[1].longitude);
  assert.ok(marker.x >= 0 && marker.x <= 520);
  assert.ok(marker.y >= 0 && marker.y <= 220);
});

test("reads a neighbourhood from nominatim", () => {
  assert.equal(areaFromNominatim({
    name: "Miami",
    address: { suburb: "Brickell", city: "Miami", county: "Miami-Dade" },
  }), "Brickell");
});
