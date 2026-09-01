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

function copyInto(src, dest) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  if (fs.existsSync(dest) && fs.statSync(dest).size === fs.statSync(src).size) return false;
  fs.copyFileSync(src, dest, fs.constants.COPYFILE_FICLONE);
  return true;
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

function takeName(group, areaSlug, used) {
  const gps = group.identity?.gps;
  const base = groupDisplayName(group, gps ? null : areaSlug || null);
  let name = base;
  let n = 2;
  while (used.has(name)) name = `${base}-${n++}`;
  used.add(name);
  return name;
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

const index = [];
const usedNames = new Set();
let rawCopied = 0;
let sortedCopied = 0;

for (const scope of scopes) {
  const entries = await scopeEntries(scope.dir);
  if (!entries.length) continue;
  const groups = groupEntries(entries);
  const areaSlug = slugArea(scope.name);
  console.log(`\n== ${scope.name} — ${entries.length} files → ${groups.length} takes`);
  for (const group of groups) {
    const name = takeName(group, areaSlug, usedNames);
    const roles = group.members.map((member) => `${member.role}:${member.name}`).join("  ");
    console.log(`  ${name}  [${group.kind}]  ${roles}`);
    if (DRY) continue;

    const takeDir = path.join(outRoot, "sorted", name);
    const clipsOut = [];
    for (const member of group.members) {
      const relFromScope = path.relative(scope.dir, member.id).split(path.sep).join("/");
      const rawDest = path.join(outRoot, "RAW", scope.name, relFromScope);
      if (copyInto(member.id, rawDest)) rawCopied += 1;
      const destName = `${member.role}_${path.basename(member.id)}`.replace(/[^\w .()-]+/g, "_");
      if (copyInto(member.id, path.join(takeDir, destName))) sortedCopied += 1;
      clipsOut.push({
        file: destName,
        role: member.role,
        roleSource: member.roleSource,
        source: `${scope.name}/${relFromScope}`,
        evidence: member.evidence,
      });
    }
    fs.writeFileSync(
      path.join(takeDir, "group.json"),
      JSON.stringify({
        version: 2,
        title: name,
        groupId: group.groupId,
        kind: group.kind,
        identity: {
          start: group.identity.startMs ? new Date(group.identity.startMs).toISOString() : null,
          gps: group.identity.gps,
          area: areaSlug || null,
        },
        evidence: group.evidence,
        clips: clipsOut,
      }, null, 2) + "\n"
    );
    index.push({ title: name, groupId: group.groupId, kind: group.kind, scope: scope.name, files: group.members.length });
  }
}

if (!DRY) {
  fs.mkdirSync(path.join(outRoot, "sorted"), { recursive: true });
  fs.writeFileSync(path.join(outRoot, "sorted", "index.json"), JSON.stringify(index, null, 2) + "\n");
}
console.log(DRY ? "\ndry run — nothing copied" : `\n${index.length} takes · ${rawCopied} files into RAW/ · ${sortedCopied} into sorted/`);
