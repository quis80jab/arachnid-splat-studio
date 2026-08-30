import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ecefToEnu,
  ecefToWgs84,
  enuBasis,
  enuToWgs84,
  sniffTileFormat,
  trackBounds,
  trackColor,
  wgs84ToEcef,
  wgs84ToEnu,
} from "../public/geo-frame.js";

const SITE = [39.14523426399044, -84.5393804354736, 80.66084710743802];

test("WGS84 → ECEF matches the published equator and pole cases", () => {
  const equator = wgs84ToEcef(0, 0, 0);
  assert.ok(Math.abs(equator[0] - 6378137) < 1e-6);
  assert.ok(Math.abs(equator[1]) < 1e-6);
  assert.ok(Math.abs(equator[2]) < 1e-6);

  const pole = wgs84ToEcef(90, 0, 0);
  assert.ok(Math.abs(pole[0]) < 1e-6);
  assert.ok(Math.abs(pole[2] - 6356752.314245) < 1e-5);
});

test("ECEF round-trips back to geodetic within a micrometre", () => {
  for (const llh of [SITE, [0, 0, 0], [-33.87, 151.21, 42], [64.1, -21.9, 1200], [39.1, -84.5, -30]]) {
    const back = ecefToWgs84(...wgs84ToEcef(llh[0], llh[1], llh[2]));
    assert.ok(Math.abs(back.lat - llh[0]) < 1e-9, `lat ${back.lat} vs ${llh[0]}`);
    assert.ok(Math.abs(back.lon - llh[1]) < 1e-9, `lon ${back.lon} vs ${llh[1]}`);
    assert.ok(Math.abs(back.alt - llh[2]) < 1e-6, `alt ${back.alt} vs ${llh[2]}`);
  }
});

test("ENU round-trips and is oriented east/north/up", () => {
  const enu = [412.5, -207.25, 33.75];
  const llh = enuToWgs84(enu, SITE);
  const back = wgs84ToEnu(llh.lat, llh.lon, llh.alt, SITE);
  for (let i = 0; i < 3; i += 1) assert.ok(Math.abs(back[i] - enu[i]) < 1e-6);

  // The origin itself is the ENU zero.
  const zero = wgs84ToEnu(SITE[0], SITE[1], SITE[2], SITE);
  assert.ok(Math.hypot(...zero) < 1e-6);

  // A step east raises only E; a step north only N; a step up only U.
  const east = wgs84ToEnu(SITE[0], SITE[1] + 0.001, SITE[2], SITE);
  assert.ok(east[0] > 50 && Math.abs(east[1]) < 1);
  const north = wgs84ToEnu(SITE[0] + 0.001, SITE[1], SITE[2], SITE);
  assert.ok(north[1] > 100 && Math.abs(north[0]) < 1);
  const up = wgs84ToEnu(SITE[0], SITE[1], SITE[2] + 25, SITE);
  assert.ok(Math.abs(up[2] - 25) < 1e-6 && Math.hypot(up[0], up[1]) < 1e-6);
});

test("the ENU basis is orthonormal in ECEF", () => {
  const { east, north, up } = enuBasis(SITE[0], SITE[1]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const v of [east, north, up]) assert.ok(Math.abs(dot(v, v) - 1) < 1e-12);
  assert.ok(Math.abs(dot(east, north)) < 1e-12);
  assert.ok(Math.abs(dot(east, up)) < 1e-12);
  assert.ok(Math.abs(dot(north, up)) < 1e-12);
  // Up points away from the geocentre.
  assert.ok(dot(up, wgs84ToEcef(SITE[0], SITE[1], SITE[2])) > 0);
});

test("ecefToEnu is the inverse of the site placement", () => {
  const point = wgs84ToEcef(SITE[0] + 0.002, SITE[1] - 0.003, SITE[2] + 60);
  const enu = ecefToEnu(point, SITE);
  const llh = enuToWgs84(enu, SITE);
  assert.ok(Math.abs(llh.lat - (SITE[0] + 0.002)) < 1e-9);
  assert.ok(Math.abs(llh.alt - (SITE[2] + 60)) < 1e-6);
});

test("sniffTileFormat reads the container off the magic bytes, not the path", () => {
  const magic = (text, extra = 0) => {
    const bytes = new Uint8Array(4 + extra);
    for (let i = 0; i < text.length; i += 1) bytes[i] = text.charCodeAt(i);
    return bytes;
  };
  assert.equal(sniffTileFormat(magic("glTF")), "glb");
  assert.equal(sniffTileFormat(magic("b3dm")), "b3dm");
  assert.equal(sniffTileFormat(magic("i3dm")), "i3dm");
  assert.equal(sniffTileFormat(magic("pnts")), "pnts");
  assert.equal(sniffTileFormat(magic("cmpt")), "cmpt");
  assert.equal(sniffTileFormat(magic("subt")), "subt");
  assert.equal(sniffTileFormat(new TextEncoder().encode('{"asset":{}}')), "json");
  assert.equal(sniffTileFormat(new TextEncoder().encode('   {"asset":{}}')), "json");
  assert.equal(sniffTileFormat(new TextEncoder().encode("<html>")), null);
  assert.equal(sniffTileFormat(new Uint8Array([1, 2])), null);
  assert.equal(sniffTileFormat(null), null);
  // A Buffer (node) and a raw ArrayBuffer read the same as a Uint8Array.
  assert.equal(sniffTileFormat(Buffer.from("glTF\0\0\0\0")), "glb");
  assert.equal(sniffTileFormat(magic("glTF", 8).buffer), "glb");
});

test("the track ramp runs dim → armed and clamps outside 0..1", () => {
  const start = trackColor(0);
  const end = trackColor(1);
  assert.deepEqual(start.map((v) => Number(v.toFixed(2))), [0.42, 0.42, 0.42]);
  assert.ok(end[0] > 0.9 && end[2] < 0.05);
  assert.deepEqual(trackColor(-5), start);
  assert.deepEqual(trackColor(9), end);
});

test("trackBounds ignores frames without ENU", () => {
  assert.equal(trackBounds([]), null);
  const bounds = trackBounds([
    { enu: [0, 0, 0] },
    { enu: [100, 40, 10] },
    { name: "no-pose" },
    { enu: [null, 2, 3] },
  ]);
  assert.deepEqual(bounds.min, [0, 0, 0]);
  assert.deepEqual(bounds.max, [100, 40, 10]);
  assert.deepEqual(bounds.center, [50, 20, 5]);
  assert.ok(bounds.radius > 50);
});
