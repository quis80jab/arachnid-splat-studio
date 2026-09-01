#!/usr/bin/env node
/**
 * Sort a dump of capture files into takes via the take engine, and dump the
 * result into an output folder as:
 *
 *   <out>/RAW/<scope>/<original relative path>     verbatim copies
 *   <out>/sorted/<take-name>/<role>_<basename>     one folder per take
 *   <out>/sorted/<take-name>/group.json            groupId, identity, roles, evidence
 *   <out>/sorted/index.json                        every take, one line each
 *
 * Take names are the time/place identity: <YYYY-MM-DD_HHMM>_<lat>_<lon> from
 * SRT GPS, _<area> when the source folder names a place, _unknown otherwise.
 *
 * Copies, never symlinks — symlinks do not survive Google Drive sync. Uses
 * APFS clonefile when the filesystem allows, so a local dump is cheap.
 *
 *   node scripts/sort_captures.mjs --source "<dir>" --out "<dir>" [--dry] [--scope <name>]
 */
import fs from "node:fs";
import path from "node:path";
import { discoverClips, listDayMedia, srtWindow, slugArea } from "../lib/ingest-groups.mjs";
import {
  groupEntries,
  groupDisplayName,
  isNoise,
  sniffEntries,
  validGps,
} from "../lib/take-groups.mjs";

const args = process.argv.slice(2);
const flag = (name) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 ? args[index + 1] : null;
};
const has = (name) => args.includes(`--${name}`);

const SOURCE = flag("source");
const OUT = flag("out");
const DRY = has("dry");
const ONLY_SCOPE = flag("scope");
if (!SOURCE || (!OUT && !DRY)) {
  console.error('usage: sort_captures.mjs --source "<dir>" --out "<dir>" [--dry] [--scope <name>]');
  process.exit(2);
}

const VIDEO_EXT = /\.(mov|mp4|m4v|webm)$/i;
const SRT_EXT = /\.srt$/i;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Copy with retries: the Drive FileProvider throws transient EIO/ENOTCONN/
 *  ETIMEDOUT while it materializes dataless files or churns on sync. One
 *  flaky file must not kill a 30 GB run — after three attempts the failure
 *  is recorded and the run continues. Returns "copied" | "skipped" | Error. */
async function copyInto(src, dest) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  for (let attempt = 1; ; attempt += 1) {
    try {
      if (fs.existsSync(dest) && fs.statSync(dest).size === fs.statSync(src).size) return "skipped";
      fs.copyFileSync(src, dest, fs.constants.COPYFILE_FICLONE);
      return "copied";
    } catch (error) {
      fs.rmSync(dest, { force: true });
      if (attempt >= 3) return error;
      console.warn(`  retry ${attempt}/2 after ${error.code || error.message}: ${path.basename(src)}`);
      await sleep(2000 * attempt);
    }
  }
}

/** Entries for one scope directory: probed video clips (SRT window + GPS +
 *  resolution role), standalone SRTs, and non-video capture files. */
async function scopeEntries(scopeDir) {
  const clips = await discoverClips(scopeDir);
  const entries = [];
  const attachedSrts = new Set();
  for (const clip of clips) {
    entries.push({
      id: clip.video,
      name: path.basename(clip.video),
      dirId: path.dirname(clip.video),
      kind: "file",
      startMs: clip.startMs ?? null,
      endMs: clip.endMs ?? null,
      durationS: clip.duration ?? null,
      presetRole: clip.camera,
      gps: clip.gps ?? null,
      meta: { srt: clip.srt, cameraSource: clip.cameraSource },
    });
    if (clip.srt && !attachedSrts.has(clip.srt)) {
      attachedSrts.add(clip.srt);
      entries.push({
        id: clip.srt,
        name: path.basename(clip.srt),
        dirId: path.dirname(clip.srt),
        kind: "file",
        startMs: clip.recordedAt ? Date.parse(clip.recordedAt) : null,
        endMs: clip.endMs ?? null,
        presetRole: "srt",
        gps: clip.gps ?? null,
      });
    }
  }
  const videoIds = new Set(entries.map((entry) => entry.id));
  // listDayMedia skips srt/ (SRTs normally arrive via their video); a scope
  // of standalone SRTs (srt + stills day) still deserves SRT-anchored takes.
  const srtDir = path.join(scopeDir, "srt");
  const standaloneSrts = fs.existsSync(srtDir)
    ? fs.readdirSync(srtDir).filter((name) => SRT_EXT.test(name) && !isNoise(name)).map((name) => path.join(srtDir, name))
    : [];
  for (const file of [...listDayMedia(scopeDir, { log: (line) => console.warn(line) }), ...standaloneSrts]) {
    if (videoIds.has(file) || isNoise(file)) continue;
    if (SRT_EXT.test(file)) {
      let window = { startMs: null, endMs: null, cues: [] };
      try {
        window = srtWindow(file);
      } catch {
        /* unreadable SRT still lists */
      }
      const fix = window.cues?.find((cue) => validGps({ lat: cue.latitude, lon: cue.longitude }));
      entries.push({
        id: file,
        name: path.basename(file),
        dirId: path.dirname(file),
        kind: "file",
        startMs: window.startMs,
        endMs: window.endMs,
        presetRole: "srt",
        gps: fix ? { lat: fix.latitude, lon: fix.longitude } : null,
      });
      continue;
    }
    if (VIDEO_EXT.test(file)) continue; // discoverClips already saw it (or skipped it as noise)
    entries.push({
      id: file,
      name: path.basename(file),
      dirId: path.dirname(file),
      kind: "file",
    });
  }
  await sniffEntries(entries, async (entry) => {
    const fd = fs.openSync(entry.id, "r");
    try {
      const head = Buffer.alloc(13);
      fs.readSync(fd, head, 0, head.length, 0);
      return head;
    } finally {
      fs.closeSync(fd);
    }
  });
  return entries;
}

const START_SLOP_MS = 8_000;

function placesAgree(a, b) {
  if (!validGps(a) || !validGps(b)) return true; // no second opinion, no veto
  const dLat = Math.abs(a.lat - b.lat);
  const dLon = Math.abs(a.lon - b.lon) * Math.cos((a.lat * Math.PI) / 180);
  return Math.hypot(dLat, dLon) * 111_000 <= 300;
}

function stemSetOf(take) {
  return [...new Set(take.members.map((member) => member.stem))].sort().join("+");
}

function stemsIntersect(a, b) {
  const stems = new Set(a.members.map((member) => member.stem));
  return b.members.some((member) => stems.has(member.stem));
}

/** The same physical take, reached through two copies of the dump: same
 *  clock (± slop) at the same place AND sharing file stems — copies of one
 *  flight always share stems; two flights in the same minute never do.
 *  With no clock at all, only an identical stem set merges. A doubled name
 *  alone is never enough; the time decides. */
function sameTake(a, b) {
  const ta = a.identity?.startMs ?? null;
  const tb = b.identity?.startMs ?? null;
  if (ta != null && tb != null) {
    return Math.abs(ta - tb) <= START_SLOP_MS
      && placesAgree(a.identity?.gps, b.identity?.gps)
      && stemsIntersect(a, b);
  }
  if (ta == null && tb == null) return stemSetOf(a) === stemSetOf(b);
  return false;
}

function takeBaseName(take, { seconds = false } = {}) {
  const gps = take.identity?.gps;
  if (!seconds || take.identity?.startMs == null) {
    return groupDisplayName(take, validGps(gps) ? null : take.areaSlug || null);
  }
  const stamp = new Date(take.identity.startMs).toISOString().slice(0, 19)
    .replace("T", "_").replace(/:/g, "");
  const place = validGps(gps) ? `${gps.lat.toFixed(2)}_${gps.lon.toFixed(2)}` : take.areaSlug || "unknown";
  return `${stamp}_${place}`;
}

const sourceRoot = path.resolve(SOURCE);
const outRoot = OUT ? path.resolve(OUT) : null;
if (outRoot && (outRoot === sourceRoot || outRoot.startsWith(sourceRoot + path.sep))) {
  console.error("refusing: --out must live outside --source");
  process.exit(2);
}

const scopes = [];
for (const name of fs.readdirSync(sourceRoot)) {
  if (isNoise(name)) continue;
  const full = path.join(sourceRoot, name);
  if (!fs.statSync(full).isDirectory()) continue;
  if (ONLY_SCOPE && name !== ONLY_SCOPE) continue;
  scopes.push({ name, dir: full });
}

// ── phase 1: collect groups from every scope ───────────────────────────
const collected = [];
for (const scope of scopes) {
  const entries = await scopeEntries(scope.dir);
  if (!entries.length) continue;
  const groups = groupEntries(entries);
  console.log(`== ${scope.name} — ${entries.length} files → ${groups.length} takes`);
  for (const group of groups) {
    collected.push({
      ...group,
      areaSlug: slugArea(scope.name),
      members: group.members.map((member) => {
        let size = null;
        try {
          size = fs.statSync(member.id).size;
        } catch {
          /* unreadable file still lists */
        }
        return {
          ...member,
          size,
          scope: scope.name,
          sourceRel: `${scope.name}/${path.relative(scope.dir, member.id).split(path.sep).join("/")}`,
        };
      }),
      scopes: [scope.name],
    });
  }
}

/** The same bytes, wherever they were copied: normalized stem + extension +
 *  size. Role is deliberately absent — two scopes can classify one file
 *  differently, and it is still one file. */
function contentKey(member) {
  return `${member.stem}|${path.extname(member.id).toLowerCase()}|${member.size}`;
}

function mergeTakes(into, from, evidence) {
  into.members.push(...from.members);
  into.scopes.push(...from.scopes);
  into.evidence.push(...from.evidence, evidence);
  const ts = [into.identity.startMs, from.identity.startMs].filter((t) => t != null);
  into.identity.startMs = ts.length ? Math.min(...ts) : null;
  if (!into.areaSlug) into.areaSlug = from.areaSlug;
}

// ── phase 2: merge takes that are the SAME take seen through two copies ─
let takes = [];
for (const group of collected) {
  const existing = takes.find((take) => sameTake(take, group));
  if (existing) {
    mergeTakes(existing, group, `merged:${group.scopes.join("+")}:${group.groupId}`);
  } else {
    takes.push(group);
  }
}

// ── phase 2b: no overlaps — one file lives in exactly one take folder.
// Two takes holding the same bytes ARE the same take; the shared file is
// stronger evidence than a disagreeing (stale) GPS fix, so this merge runs
// transitively and ignores the place veto.
let overlapping = true;
while (overlapping) {
  overlapping = false;
  const byContent = new Map();
  for (const take of takes) {
    for (const member of take.members) {
      const key = contentKey(member);
      const holder = byContent.get(key);
      if (holder && holder !== take) {
        mergeTakes(holder, take, `merged:shared-content:${member.stem}`);
        takes = takes.filter((t) => t !== take);
        overlapping = true;
        break;
      }
      byContent.set(key, take);
    }
    if (overlapping) break;
  }
}

// Drop byte-identical duplicates inside a merged take: same normalized stem,
// extension, and size is the same file twice; the shortest name stays.
for (const take of takes) {
  const byKey = new Map();
  const duplicates = [];
  for (const member of take.members) {
    const key = contentKey(member);
    const kept = byKey.get(key);
    if (!kept) {
      byKey.set(key, member);
    } else if (path.basename(member.id).length < path.basename(kept.id).length) {
      duplicates.push(kept.sourceRel);
      byKey.set(key, member);
    } else {
      duplicates.push(member.sourceRel);
    }
  }
  take.members = [...byKey.values()];
  take.duplicates = duplicates;
}

// Identity time: SRT wall clock is best truth. Container creation stamps in
// stray copies have shown up 4 h off (local-vs-UTC confusion), so a merged
// take's stamp comes from its SRT members when it has any.
for (const take of takes) {
  const srtStarts = take.members
    .filter((member) => member.role === "srt" && member.startMs != null)
    .map((member) => member.startMs);
  if (srtStarts.length) take.identity.startMs = Math.min(...srtStarts);
}

// Identity place: a fix value repeating identically across many takes is a
// stale boot beacon from a previous site (live fixes are near-unique per
// take); prefer the least-repeated fix, then the wide/zoom track over the
// thermal, whose SRT is the one that goes stale.
const GPS_TRUST = ["xt2", "z30", "color", "video", "srt", "thermal"];
const fixKey = (gps) => `${gps.lat.toFixed(4)},${gps.lon.toFixed(4)}`;
const fixTakeCounts = new Map();
for (const take of takes) {
  for (const key of new Set(take.members.filter((m) => validGps(m.gps)).map((m) => fixKey(m.gps)))) {
    fixTakeCounts.set(key, (fixTakeCounts.get(key) || 0) + 1);
  }
}
for (const take of takes) {
  const fixes = take.members
    .filter((member) => validGps(member.gps))
    .sort((a, b) => {
      const stale = (fixTakeCounts.get(fixKey(a.gps)) >= 3 ? 1 : 0) - (fixTakeCounts.get(fixKey(b.gps)) >= 3 ? 1 : 0);
      if (stale) return stale;
      const ta = GPS_TRUST.indexOf(a.role);
      const tb = GPS_TRUST.indexOf(b.role);
      return (ta < 0 ? GPS_TRUST.length : ta) - (tb < 0 ? GPS_TRUST.length : tb);
    });
  take.identity.gps = fixes.length ? fixes[0].gps : validGps(take.identity.gps) ? take.identity.gps : null;
}

// ── phase 3: name — a doubled name means "check the time": true duplicates
// merged above; what still collides is a different take in the same minute,
// which gets its seconds back instead of a blind -2.
const byBase = new Map();
for (const take of takes) {
  const base = takeBaseName(take);
  if (!byBase.has(base)) byBase.set(base, []);
  byBase.get(base).push(take);
}
const usedNames = new Set();
for (const [base, sameBase] of byBase) {
  for (const take of sameBase) {
    let name = sameBase.length > 1 ? takeBaseName(take, { seconds: true }) : base;
    let n = 2;
    while (usedNames.has(name)) name = `${takeBaseName(take, { seconds: true })}-${n++}`;
    usedNames.add(name);
    take.title = name;
  }
}
takes.sort((a, b) => (a.identity.startMs ?? 1e15) - (b.identity.startMs ?? 1e15));

// ── phase 4: write ─────────────────────────────────────────────────────
const index = [];
const failedCopies = [];
let rawCopied = 0;
let sortedCopied = 0;
for (const take of takes) {
  const scopeList = [...new Set(take.scopes)].join(" + ");
  console.log(`  ${take.title}  [${take.kind}]  (${scopeList})  ${take.members.map((m) => `${m.role}:${m.name}`).join("  ")}`);
  if (DRY) continue;

  const takeDir = path.join(outRoot, "sorted", take.title);
  const clipsOut = [];
  const usedDest = new Set();
  for (const member of take.members) {
    const rawDest = path.join(outRoot, "RAW", member.sourceRel);
    const rawResult = await copyInto(member.id, rawDest);
    if (rawResult === "copied") rawCopied += 1;
    let destName = `${member.role}_${path.basename(member.id)}`.replace(/[^\w .()-]+/g, "_");
    let n = 2;
    while (usedDest.has(destName)) destName = destName.replace(/(\.[^.]+)$/, `_${n++}$1`);
    usedDest.add(destName);
    const sortResult = await copyInto(member.id, path.join(takeDir, destName));
    if (sortResult === "copied") sortedCopied += 1;
    const failure = [rawResult, sortResult].find((r) => r instanceof Error);
    if (failure) {
      failedCopies.push({ take: take.title, source: member.sourceRel, error: String(failure.code || failure.message) });
      console.warn(`  COPY FAILED ${member.sourceRel}: ${failure.code || failure.message}`);
    }
    clipsOut.push({
      file: destName,
      role: member.role,
      roleSource: member.roleSource,
      source: member.sourceRel,
      evidence: member.evidence,
      ...(failure ? { copy_failed: String(failure.code || failure.message) } : {}),
    });
  }
  fs.writeFileSync(
    path.join(takeDir, "group.json"),
    JSON.stringify({
      version: 2,
      title: take.title,
      groupId: take.groupId,
      kind: take.kind,
      identity: {
        start: take.identity.startMs ? new Date(take.identity.startMs).toISOString() : null,
        gps: take.identity.gps,
        area: take.areaSlug || null,
      },
      scopes: [...new Set(take.scopes)],
      evidence: take.evidence,
      clips: clipsOut,
      duplicates_dropped: take.duplicates,
    }, null, 2) + "\n"
  );
  index.push({
    title: take.title,
    groupId: take.groupId,
    kind: take.kind,
    scopes: [...new Set(take.scopes)],
    files: take.members.length,
    duplicatesDropped: take.duplicates.length,
  });
}

if (!DRY) {
  fs.mkdirSync(path.join(outRoot, "sorted"), { recursive: true });
  fs.writeFileSync(path.join(outRoot, "sorted", "index.json"), JSON.stringify(index, null, 2) + "\n");
}
if (!DRY && failedCopies.length) {
  console.error(`\n${failedCopies.length} file(s) FAILED to copy (recorded in group.json):`);
  for (const f of failedCopies) console.error(`  ${f.take}: ${f.source} — ${f.error}`);
}
console.log(DRY
  ? `\ndry run — ${takes.length} takes after cross-scope merge, nothing copied`
  : `\n${index.length} takes · ${rawCopied} files into RAW/ · ${sortedCopied} into sorted/`);
if (!DRY && failedCopies.length) process.exit(3);
