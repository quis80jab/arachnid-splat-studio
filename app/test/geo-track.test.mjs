import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  SPARSE_ANCHOR_MAX_RMS_M,
  anchorSparseToGps,
  buildGeoTrack,
  parseEnvFile,
  readSparseCenters,
  resolveTilesKey,
} from "../lib/geo-track.mjs";
import { cameraCenter, readImagesBin } from "../lib/colmap-bin.mjs";
import { enuToWgs84, wgs84ToEnu } from "../public/geo-frame.js";

const ORIGIN = [39.14523426399044, -84.5393804354736, 80.66084710743802];

function tempSite() {
  return fs.mkdtempSync(path.join(os.tmpdir(), "splat-geo-"));
}

/** A short synthetic flight: a climbing arc away from the origin. */
function syntheticFrames(count = 24) {
  const frames = [];
  for (let i = 0; i < count; i += 1) {
    const east = 140 - i * 12;
    const north = -30 + i * 9;
    const climb = i * 1.25;
    const llh = enuToWgs84([east, north, climb], ORIGIN);
    frames.push({
      name: `${String(i + 1).padStart(4, "0")}.jpg`,
      t: i * 1.25,
      lat: llh.lat,
      lon: llh.lon,
      // baro is relative: the first frame is the datum, not an AMSL fix.
      baro: 58.7 + climb,
      enuTruth: [east, north, climb],
    });
  }
  return frames;
}

function writeSite(dir, { geo = true, frames = syntheticFrames() } = {}) {
  fs.mkdirSync(path.join(dir, "meta"), { recursive: true });
  if (geo) {
    fs.writeFileSync(
      path.join(dir, "meta", "geo.json"),
      JSON.stringify({
        enu_origin_llh: ORIGIN,
        scale_source: "gps",
        gps_sigma_m: 3,
        baro_sigma_m: 1.5,
        enu_alignment: { mean_m: 3.4, median_m: 3.1, max_error_m: 12 },
      })
    );
  }
  fs.writeFileSync(
    path.join(dir, "meta", "frames.json"),
    JSON.stringify({
      frames: frames.map(({ enuTruth, ...frame }) => frame),
    })
  );
  return frames;
}

/** Write a COLMAP images.bin placing each camera at the given centre (R = I). */
function writeImagesBin(file, entries) {
  const chunks = [];
  const count = Buffer.alloc(8);
  count.writeBigUInt64LE(BigInt(entries.length));
  chunks.push(count);
  entries.forEach((entry, index) => {
    const head = Buffer.alloc(4 + 8 * 7 + 4);
    head.writeUInt32LE(index + 1, 0);
    // Identity quaternion (w x y z) → world→camera R = I, so t = -C.
    head.writeDoubleLE(1, 4);
    head.writeDoubleLE(0, 12);
    head.writeDoubleLE(0, 20);
    head.writeDoubleLE(0, 28);
    head.writeDoubleLE(-entry.center[0], 36);
    head.writeDoubleLE(-entry.center[1], 44);
    head.writeDoubleLE(-entry.center[2], 52);
    head.writeUInt32LE(1, 60);
    chunks.push(head, Buffer.from(`${entry.name}\0`, "utf8"));
    const numPoints = entry.points ?? 2;
    const tail = Buffer.alloc(8 + numPoints * 24);
    tail.writeBigUInt64LE(BigInt(numPoints));
    chunks.push(tail);
  });
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, Buffer.concat(chunks));
}

test("a site without meta/geo.json refuses rather than inventing an origin", () => {
  const site = tempSite();
  writeSite(site, { geo: false });
  const track = buildGeoTrack(site);
  assert.equal(track.ok, false);
  assert.equal(track.origin, null);
  assert.match(track.note, /geo\.json/);
  assert.deepEqual(track.frames, []);
  fs.rmSync(site, { recursive: true, force: true });
});

test("a geo site with no lat/lon says so instead of returning an empty track", () => {
  const site = tempSite();
  writeSite(site, { frames: [{ name: "0001.jpg", t: 0, baro: 12 }] });
  const track = buildGeoTrack(site);
  assert.equal(track.ok, false);
  assert.equal(track.count, 0);
  assert.match(track.note, /no lat\/lon/);
  assert.equal(track.origin.lat, ORIGIN[0]);
  fs.rmSync(site, { recursive: true, force: true });
});

test("the SRT track places every frame in ENU with baro-relative altitude", () => {
  const site = tempSite();
  const truth = writeSite(site);
  const track = buildGeoTrack(site);

  assert.equal(track.ok, true);
  assert.equal(track.source, "srt");
  assert.equal(track.scaleSource, "gps");
  assert.equal(track.count, truth.length);
  assert.equal(track.altitudeModel, "enu_origin_alt + (baro - baro[0])");
  assert.deepEqual(track.origin, { lat: ORIGIN[0], lon: ORIGIN[1], alt: ORIGIN[2] });

  // The first frame's altitude is exactly the origin altitude: baro is a datum.
  assert.ok(Math.abs(track.frames[0].alt - ORIGIN[2]) < 1e-6);
  const last = track.frames[track.frames.length - 1];
  assert.ok(Math.abs(last.alt - (ORIGIN[2] + truth[truth.length - 1].baro - truth[0].baro)) < 1e-6);

  // Tolerance is millimetres, not zero: the fixture stores baro (a plane
  // height above the origin) while the round trip goes through ellipsoidal
  // altitude, and the tangent plane drops ~1.6 mm at 145 m out.
  for (let i = 0; i < truth.length; i += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      assert.ok(
        Math.abs(track.frames[i].enu[axis] - truth[i].enuTruth[axis]) < 0.01,
        `frame ${i} axis ${axis}: ${track.frames[i].enu[axis]} vs ${truth[i].enuTruth[axis]}`
      );
    }
  }
  // No orientation in the SRT path — the panel must not draw an invented frustum.
  assert.equal(track.frames[0].q, undefined);
  fs.rmSync(site, { recursive: true, force: true });
});

test("sparse_geo centres win, anchored to the site origin by the median GPS offset", () => {
  const site = tempSite();
  const truth = writeSite(site);
  // The model carries its own origin — here 145 m east / 26 m north of the
  // site origin, which is what the real dji0014-0829 tree does.
  const modelOffset = [-145.3, 26.1, 0];
  writeImagesBin(
    path.join(site, "sparse_geo", "images.bin"),
    truth.map((frame, i) => ({
      name: frame.name,
      center: [
        frame.enuTruth[0] - modelOffset[0] + (i % 2 ? 0.4 : -0.4),
        frame.enuTruth[1] - modelOffset[1] + (i % 3 ? 0.3 : -0.3),
        frame.enuTruth[2] + 0.1,
      ],
    }))
  );

  const track = buildGeoTrack(site);
  assert.equal(track.source, "sparse_geo");
  assert.equal(track.count, truth.length);
  assert.equal(track.anchor.matchedFrames, truth.length);
  assert.ok(track.anchor.residualRmsM < 1);
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(Math.abs(track.anchor.offsetEnuM[axis] - modelOffset[axis]) < 1, `axis ${axis}`);
  }
  // Anchored ENU lands on the truth track, and the lat/lon derived from it
  // agrees with the ENU it came from.
  const first = track.frames[0];
  assert.ok(Math.abs(first.enu[0] - truth[0].enuTruth[0]) < 1.5);
  const back = wgs84ToEnu(first.lat, first.lon, first.alt, ORIGIN);
  for (let axis = 0; axis < 3; axis += 1) assert.ok(Math.abs(back[axis] - first.enu[axis]) < 1e-6);
  // sparse_geo carries orientation, so the panel can draw real frustums.
  assert.equal(first.q.length, 4);
  fs.rmSync(site, { recursive: true, force: true });
});

test("a sparse model that will not anchor falls back to SRT instead of shipping a displaced track", () => {
  const site = tempSite();
  const truth = writeSite(site);
  writeImagesBin(
    path.join(site, "sparse_geo", "images.bin"),
    truth.map((frame, i) => ({
      name: frame.name,
      // Scrambled: a translation cannot reconcile this with the GPS track.
      center: [frame.enuTruth[0] * (i % 2 ? 3 : -2), frame.enuTruth[1] + i * 40, i * 25],
    }))
  );

  const track = buildGeoTrack(site);
  assert.equal(track.source, "srt");
  assert.equal(track.anchor.rejected, true);
  assert.ok(track.anchor.residualRmsM > SPARSE_ANCHOR_MAX_RMS_M);
  assert.match(track.anchor.note, /exceeds/);
  fs.rmSync(site, { recursive: true, force: true });
});

test("too few name-matched frames leaves the sparse model unused", () => {
  const site = tempSite();
  const truth = writeSite(site);
  writeImagesBin(
    path.join(site, "sparse_geo", "images.bin"),
    truth.slice(0, 4).map((frame) => ({ name: frame.name, center: frame.enuTruth }))
  );
  const track = buildGeoTrack(site);
  assert.equal(track.source, "srt");
  assert.equal(track.anchor, null);
  fs.rmSync(site, { recursive: true, force: true });
});

test("the COLMAP reader recovers centres and caches on mtime", () => {
  const site = tempSite();
  const file = path.join(site, "sparse_geo", "images.bin");
  writeImagesBin(file, [
    { name: "0001.jpg", center: [1, 2, 3] },
    { name: "0002.jpg", center: [-4, 5, -6], points: 7 },
  ]);
  const { count, images } = readImagesBin(file);
  assert.equal(count, 2);
  assert.equal(images[1].name, "0002.jpg");
  assert.deepEqual(cameraCenter(images[0]).map(Math.round), [1, 2, 3]);
  assert.deepEqual(cameraCenter(images[1]).map(Math.round), [-4, 5, -6]);

  const first = readSparseCenters(path.join(site, "sparse_geo"));
  assert.equal(readSparseCenters(path.join(site, "sparse_geo")), first, "cached on mtime + size");
  assert.equal(readSparseCenters(path.join(site, "nope")), null);
  fs.rmSync(site, { recursive: true, force: true });
});

test("anchorSparseToGps needs enough frames and reports its residual", () => {
  assert.equal(anchorSparseToGps([[0, 0, 0]], [[1, 1, 1]]), null);
  const model = Array.from({ length: 12 }, (_, i) => [i, i * 2, i * 0.5]);
  const gps = model.map(([e, n, u]) => [e + 10, n - 4, u + 1]);
  const fit = anchorSparseToGps(model, gps);
  assert.equal(fit.count, 12);
  assert.ok(Math.abs(fit.offset[0] - 10) < 1e-9);
  assert.ok(Math.abs(fit.offset[1] + 4) < 1e-9);
  assert.ok(fit.rmsM < 1e-9);
});

test("parseEnvFile keeps KEY=VALUE lines and drops comments, blanks, and junk", () => {
  const parsed = parseEnvFile(
    [
      "# a comment",
      "",
      "#SPLAT_STUDIO_GOOGLE_TILES_KEY=",
      "SPLAT_STUDIO_GOOGLE_TILES_KEY=abc123",
      'export QUOTED="with spaces"',
      "SINGLE='sq'",
      "EMPTY=",
      "no-equals-here",
      "9BAD=value",
    ].join("\n")
  );
  assert.equal(parsed.SPLAT_STUDIO_GOOGLE_TILES_KEY, "abc123");
  assert.equal(parsed.QUOTED, "with spaces");
  assert.equal(parsed.SINGLE, "sq");
  assert.equal(parsed.EMPTY, undefined);
  assert.equal(parsed["9BAD"], undefined);
  assert.equal(Object.keys(parsed).length, 3);
});

test("resolveTilesKey prefers env, then the secrets file, and reports absence honestly", () => {
  const dir = tempSite();
  const secrets = path.join(dir, "arachnid-secrets.env");
  fs.writeFileSync(secrets, "# template\n#SPLAT_STUDIO_GOOGLE_TILES_KEY=\nOTHER=x\n");

  const missing = resolveTilesKey({ env: {}, secretsFile: path.join(dir, "absent.env") });
  assert.deepEqual(missing, { key: null, source: null });

  // A template line that is still commented out is not a key.
  assert.deepEqual(resolveTilesKey({ env: {}, secretsFile: secrets }), { key: null, source: null });

  fs.writeFileSync(secrets, "SPLAT_STUDIO_GOOGLE_TILES_KEY=from-file\n");
  const fromFile = resolveTilesKey({ env: {}, secretsFile: secrets });
  assert.equal(fromFile.key, "from-file");
  assert.match(fromFile.source, /^file:/);

  const fromEnv = resolveTilesKey({
    env: { SPLAT_STUDIO_GOOGLE_TILES_KEY: "from-env" },
    secretsFile: secrets,
  });
  assert.deepEqual(fromEnv, { key: "from-env", source: "env:SPLAT_STUDIO_GOOGLE_TILES_KEY" });

  // GOOGLE_MAPS_KEY is the documented alias used by the other in-house viewers.
  assert.equal(resolveTilesKey({ env: { GOOGLE_MAPS_KEY: "alias" }, secretsFile: secrets }).key, "alias");

  // SPLAT_STUDIO_SECRETS_FILE overrides where the file is looked for.
  assert.equal(
    resolveTilesKey({ env: { SPLAT_STUDIO_SECRETS_FILE: path.join(dir, "absent.env") }, secretsFile: secrets }).key,
    null
  );
  fs.rmSync(dir, { recursive: true, force: true });
});
