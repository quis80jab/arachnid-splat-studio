/**
 * Group color + thermal + Z30 from the same take.
 * Name first (DJI family, then adjacent numbers across cameras), then start time,
 * then duration leftovers. Camera folders are labels only — they never split a take.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { parseSrtMetadata } from "../public/srt-metadata.js";

const VIDEO_EXT = /\.(mov|mp4|m4v|webm)$/i;
const SKIP_DIR = new Set(["outputs", "srt", "stills", "other", "images", "sparse", "meta", "train"]);
const START_SLOP_MS = 8_000;
const DURATION_SLOP_S = 1.5;

export function classifyCamera(relPath) {
  const raw = String(relPath || "").replace(/\\/g, "/");
  const parts = raw.split("/").map((p) => p.toLowerCase());
  const name = path.basename(raw).toLowerCase();
  if (/\.srt$/i.test(name) || parts.includes("srt")) return "srt";
  if (parts.includes("thermal") || /(^|[._-])(xt2[_-]?thermal|thermal)([._-]|$)/.test(name)) return "thermal";
  if (parts.includes("z30") || /(^|[._-])z30([._-]|$)/.test(name)) return "z30";
  if (parts.includes("xt2") || /(^|[._-])xt2([._-]|$)/.test(name)) return "xt2";
  if (parts.includes("color")) return "color";
  return "video";
}

export function djiFamily(name) {
  const match = /^(DJI_\d+)/i.exec(path.basename(name, path.extname(name)));
  return match ? match[1].toUpperCase() : null;
}

export function djiNumber(name) {
  const match = /DJI_(\d+)/i.exec(path.basename(String(name)));
  return match ? Number(match[1]) : null;
}

function listingStamp(item) {
  if (item?.startMs != null) return Number(item.startMs);
  if (!item?.modifiedAt) return null;
  const value = Date.parse(item.modifiedAt);
  return Number.isFinite(value) ? value : null;
}

function isMetadataItem(item) {
  return item?.sourceType === "metadata" || item?.camera === "srt" || /\.srt$/i.test(item?.name || item?.id || "");
}

function stemOf(item) {
  return path.basename(item?.name || item?.id || "", path.extname(item?.name || item?.id || "")).toLowerCase();
}

function srtMatchesVideo(srtItem, videoItem) {
  if (!isMetadataItem(srtItem) || !videoItem) return false;
  const srtStem = stemOf(srtItem);
  const videoStem = stemOf(videoItem);
  if (srtStem === videoStem) return true;
  const family = djiFamily(videoItem.name || videoItem.id);
  return Boolean(family && djiFamily(srtItem.name || srtItem.id) === family);
}

export function relatedListingItems(items, selected, { startSlopMs = START_SLOP_MS } = {}) {
  if (!selected) return [];
  const selectedCam = selected.camera || classifyCamera(selected.id || selected.name);
  const selectedFamily = djiFamily(selected.name || selected.id);
  const selectedNum = djiNumber(selected.name || selected.id);
  const selectedMs = listingStamp(selected);
  const picked = [];
  const used = new Set([selected.id]);
  const byRole = new Set(selectedCam && selectedCam !== "srt" ? [selectedCam] : []);

  const take = (item, role) => {
    if (!item || used.has(item.id) || item.kind === "folder") return;
    const camera = role || item.camera || classifyCamera(item.id || item.name);
    if (camera !== "srt" && byRole.has(camera)) return;
    used.add(item.id);
    if (camera !== "srt") byRole.add(camera);
    picked.push({ ...item, camera });
  };

  for (const item of items) {
    if (item.id === selected.id || item.kind === "folder") continue;
    const camera = item.camera || classifyCamera(item.id || item.name);
    if (isMetadataItem(item) || camera === "srt") continue;
    const family = djiFamily(item.name || item.id);
    const num = djiNumber(item.name || item.id);
    const ms = listingStamp(item);
    const sameFamily = Boolean(selectedFamily && family === selectedFamily);
    const adjacent = selectedNum != null && num != null && Math.abs(selectedNum - num) === 1 && camera !== selectedCam;
    const closeTime = selectedMs != null && ms != null && Math.abs(selectedMs - ms) <= startSlopMs && camera !== selectedCam;
    if (sameFamily || adjacent || closeTime) take(item, camera);
  }

  for (const item of items) {
    if (item.id === selected.id || item.kind === "folder") continue;
    if (!isMetadataItem(item) && classifyCamera(item.id || item.name) !== "srt") continue;
    if (srtMatchesVideo(item, selected) || picked.some((video) => srtMatchesVideo(item, video))) {
      take(item, "srt");
    }
  }

  return picked;
}

export function findCaptureDay(filePath) {
  let dir = fs.statSync(filePath).isDirectory() ? path.resolve(filePath) : path.dirname(path.resolve(filePath));
  for (let i = 0; i < 6; i++) {
    const names = fs.existsSync(dir) ? new Set(fs.readdirSync(dir)) : new Set();
    if (["color", "thermal", "srt"].some((name) => names.has(name))) return dir;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

export function findSrtForVideo(dayDir, videoPath) {
  const stem = path.basename(videoPath, path.extname(videoPath));
  const family = djiFamily(stem);
  const srtDir = path.join(dayDir, "srt");
  const candidates = [
    videoPath.replace(VIDEO_EXT, ".srt"),
    path.join(srtDir, `${stem}.srt`),
    path.join(srtDir, `${stem} (1).srt`),
  ];
  if (family && family !== stem.toUpperCase()) {
    candidates.push(path.join(srtDir, `${family}.srt`), path.join(srtDir, `${family} (1).srt`));
  }
  for (const cand of candidates) {
    if (cand && fs.existsSync(cand)) return cand;
  }
  return null;
}

const MEDIA_EXT = /\.(mov|mp4|m4v|webm|srt|mcap|bag)$/i;
const THERMAL_BIN = /(^|[._-])thermal\.bin$/i;

export function listDayMedia(dayDir, { maxFiles = 400, maxDepth = 4 } = {}) {
  const out = [];
  const walk = (dir, depth) => {
    if (!dir || depth > maxDepth || out.length >= maxFiles) return;
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      if (out.length >= maxFiles) return;
      if (entry.name.startsWith(".") || entry.name.includes("Rendered")) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (!SKIP_DIR.has(entry.name.toLowerCase())) walk(full, depth + 1);
        continue;
      }
      if (MEDIA_EXT.test(entry.name) || THERMAL_BIN.test(entry.name)) out.push(full);
    }
  };
  walk(dayDir, 0);
  return out;
}

export function takeForFile(filePath) {
  const dayDir = findCaptureDay(filePath);
  if (!dayDir) return null;
  const stem = path.basename(filePath, path.extname(filePath));
  const family = djiFamily(stem);
  const outputs = path.join(dayDir, "outputs");
  if (fs.existsSync(outputs)) {
    for (const name of fs.readdirSync(outputs)) {
      const groupDir = path.join(outputs, name);
      const jsonPath = path.join(groupDir, "group.json");
      if (!fs.existsSync(jsonPath)) continue;
      let data;
      try {
        data = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
      } catch {
        continue;
      }
      const stems = (data.clips || []).map((clip) => clip.stem);
      if (!stems.includes(stem) && !(family && stems.some((value) => djiFamily(value) === family))) continue;
      return {
        dayDir,
        groupDir,
        stamp: data.stamp || null,
        area: data.area || slugArea(path.basename(dayDir)),
        title: data.title || name,
        cameras: (data.clips || []).map((clip) => clip.camera),
        stems,
      };
    }
  }
  return {
    dayDir,
    groupDir: null,
    stamp: null,
    area: slugArea(path.basename(dayDir)),
    title: null,
    cameras: [],
    stems: [stem],
  };
}

export function srtWindow(srtPath) {
  const handle = fs.openSync(srtPath, "r");
  try {
    const buf = Buffer.alloc(12_288);
    const bytes = fs.readSync(handle, buf, 0, buf.length, 0);
    const cues = parseSrtMetadata(buf.subarray(0, bytes).toString("utf8"));
    const timed = cues.filter((cue) => cue.recordedAt);
    if (!timed.length) {
      return { startMs: null, endMs: null, recordedAt: null, cues };
    }
    const startMs = Date.parse(timed[0].recordedAt);
    const last = timed[timed.length - 1];
    const endMs = Date.parse(last.recordedAt) + Math.round((last.end - last.start) * 1000);
    return { startMs, endMs, recordedAt: timed[0].recordedAt, cues };
  } finally {
    fs.closeSync(handle);
  }
}

function spawnText(cmd, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { stdio: ["ignore", "pipe", "pipe"] });
    let out = "";
    let err = "";
    child.stdout.on("data", (chunk) => { out += chunk; });
    child.stderr.on("data", (chunk) => { err += chunk; });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve(out);
      else reject(Object.assign(new Error(`${cmd} exited ${code}`), { stderr: err }));
    });
  });
}

export async function probeVideo(videoPath) {
  const raw = await spawnText("ffprobe", [
    "-v", "error",
    "-show_entries", "format=duration:format_tags=creation_time:stream_tags=creation_time",
    "-of", "json",
    videoPath,
  ]);
  const json = JSON.parse(raw);
  const duration = Number(json.format?.duration);
  const tag = json.format?.tags?.creation_time
    || json.streams?.find((stream) => stream.tags?.creation_time)?.tags?.creation_time
    || null;
  return {
    duration: Number.isFinite(duration) ? duration : null,
    creationTime: tag || null,
  };
}

function walkVideos(dir, root, out) {
  if (!fs.existsSync(dir)) return;
  for (const name of fs.readdirSync(dir)) {
    if (name.startsWith(".") || name.includes("Rendered")) continue;
    const full = path.join(dir, name);
    const stat = fs.statSync(full);
    if (stat.isDirectory()) {
      if (!SKIP_DIR.has(name.toLowerCase())) walkVideos(full, root, out);
      continue;
    }
    if (VIDEO_EXT.test(name)) out.push(full);
  }
}

export async function discoverClips(dayDir, { probe = probeVideo } = {}) {
  const videos = [];
  walkVideos(dayDir, dayDir, videos);
  const clips = [];
  for (const video of videos.sort()) {
    const rel = path.relative(dayDir, video).split(path.sep).join("/");
    const srt = findSrtForVideo(dayDir, video);
    const window = srt ? srtWindow(srt) : { startMs: null, endMs: null, recordedAt: null, cues: [] };
    let duration = null;
    let creationTime = null;
    try {
      const probed = await probe(video);
      duration = probed.duration;
      creationTime = probed.creationTime;
    } catch {
      // Drive files still group from SRT / duration fallback
    }
    let startMs = window.startMs;
    if (startMs == null && creationTime) startMs = Date.parse(creationTime);
    const endMs = startMs != null && duration != null
      ? startMs + Math.round(duration * 1000)
      : window.endMs;
    clips.push({
      video,
      srt,
      rel,
      camera: classifyCamera(rel),
      family: djiFamily(video),
      stem: path.basename(video, path.extname(video)),
      duration,
      creationTime,
      startMs,
      endMs,
      recordedAt: window.recordedAt,
    });
  }
  return clips;
}

function mergeGroups(groups, a, b) {
  if (a === b) return a;
  groups[a].push(...groups[b]);
  groups[b] = [];
  return a;
}

function adjacentNames(a, b) {
  const na = djiNumber(a.stem);
  const nb = djiNumber(b.stem);
  return na != null && nb != null && Math.abs(na - nb) === 1 && a.camera !== b.camera;
}

export function groupClips(clips, { startSlopMs = START_SLOP_MS, durationSlopS = DURATION_SLOP_S } = {}) {
  const groups = clips.map((clip) => [clip]);

  const find = (clip) => groups.findIndex((group) => group.includes(clip));

  for (let i = 0; i < clips.length; i++) {
    for (let j = i + 1; j < clips.length; j++) {
      const a = clips[i];
      const b = clips[j];
      if (!a.family || a.family !== b.family) continue;
      mergeGroups(groups, find(a), find(b));
    }
  }

  for (let i = 0; i < clips.length; i++) {
    for (let j = i + 1; j < clips.length; j++) {
      const a = clips[i];
      const b = clips[j];
      if (!adjacentNames(a, b)) continue;
      const close = a.startMs != null && b.startMs != null && Math.abs(a.startMs - b.startMs) <= startSlopMs;
      const missing = a.startMs == null || b.startMs == null;
      if (!close && !missing) continue;
      mergeGroups(groups, find(a), find(b));
    }
  }

  for (let i = 0; i < clips.length; i++) {
    for (let j = i + 1; j < clips.length; j++) {
      const a = clips[i];
      const b = clips[j];
      if (a.startMs == null || b.startMs == null) continue;
      if (Math.abs(a.startMs - b.startMs) <= startSlopMs) {
        mergeGroups(groups, find(a), find(b));
      }
    }
  }

  const grouped = new Set(groups.filter((group) => group.length > 1).flat());
  const leftovers = clips.filter((clip) => !grouped.has(clip) && clip.startMs == null && clip.duration != null);
  for (let i = 0; i < leftovers.length; i++) {
    const a = leftovers[i];
    if (grouped.has(a)) continue;
    const match = leftovers.find((b) => (
      b !== a
      && !grouped.has(b)
      && b.camera !== a.camera
      && b.duration != null
      && Math.abs(b.duration - a.duration) <= durationSlopS
    ));
    if (match) {
      mergeGroups(groups, find(a), find(match));
      grouped.add(a);
      grouped.add(match);
    }
  }

  return groups
    .filter((group) => group.length)
    .map((members) => {
      const startMs = members.reduce((min, clip) => (
        clip.startMs == null ? min : min == null ? clip.startMs : Math.min(min, clip.startMs)
      ), null);
      members.sort((a, b) => {
        const cam = a.camera.localeCompare(b.camera);
        return cam || a.stem.localeCompare(b.stem);
      });
      return { startMs, members };
    })
    .sort((a, b) => (a.startMs ?? 1e15) - (b.startMs ?? 1e15));
}

export function groupFolderName(group) {
  if (group?.stamp) return group.stamp;
  const recorded = group.members?.find((clip) => clip.recordedAt)?.recordedAt;
  if (recorded && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(recorded)) {
    return recorded.slice(0, 16).replace("T", "_").replace(":", "");
  }
  const stems = (group.members || []).map((clip) => clip.stem).sort().join("+");
  return stems ? `undated_${stems}` : "undated";
}

export function slugArea(area) {
  return String(area || "")
    .trim()
    .replace(/^\d{4}-\d{2}-\d{2}_/, "")
    .replace(/[^\w.-]+/g, "_")
    .replace(/^_|_$/g, "")
    .slice(0, 80);
}

export function takeStamp(value) {
  if (value && typeof value === "object") return value.stamp || groupFolderName(value);
  const match = /^(\d{4}-\d{2}-\d{2}_\d{4})/.exec(String(value || ""));
  return match ? match[1] : String(value || "");
}

export function groupTitle(group, area = "") {
  const stamp = takeStamp(group);
  const place = slugArea(area) || slugArea(group.area);
  return place ? `${stamp}_${place}` : stamp;
}

export function clipTitle(group, clip) {
  const ext = path.extname(clip.video);
  return `${groupFolderName(group)}_${clip.camera}_${clip.stem}${ext}`;
}

function writeWebloc(targetPath, dest) {
  const url = `file://${targetPath.split(path.sep).join("/")}`;
  fs.writeFileSync(
    dest,
    `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>URL</key><string>${url}</string></dict></plist>\n`
  );
}

export async function writeContactSheet(group, dest, log = () => {}) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "splat-sheet-"));
  try {
    const thumbs = [];
    for (const [i, clip] of group.members.entries()) {
      const thumb = path.join(tmp, `${String(i).padStart(2, "0")}.jpg`);
      try {
        await spawnText("ffmpeg", [
          "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
          "-ss", "1", "-i", clip.video, "-frames:v", "1",
          "-vf", "scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2",
          thumb,
        ]);
        if (fs.existsSync(thumb)) thumbs.push(thumb);
      } catch (error) {
        log(`contact skip ${clip.stem}: ${error.message}`);
      }
    }
    if (!thumbs.length) return null;
    const cols = Math.min(4, thumbs.length);
    const args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"];
    for (const thumb of thumbs) args.push("-i", thumb);
    args.push(
      "-filter_complex",
      `tile=${cols}x${Math.ceil(thumbs.length / cols)}`,
      dest
    );
    await spawnText("ffmpeg", args);
    return dest;
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

function clipStems(value) {
  if (Array.isArray(value?.members)) return value.members.map((clip) => clip.stem);
  if (Array.isArray(value?.clips)) return value.clips.map((clip) => clip.stem);
  return [];
}

export function findMaterializedGroup(dayDir, group) {
  const outputs = path.join(dayDir, "outputs");
  if (!fs.existsSync(outputs)) return null;
  const wanted = new Set(clipStems(group));
  if (!wanted.size) return null;
  for (const name of fs.readdirSync(outputs)) {
    const groupDir = path.join(outputs, name);
    const jsonPath = path.join(groupDir, "group.json");
    if (!fs.existsSync(jsonPath)) continue;
    const data = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
    const have = new Set(clipStems(data));
    if (![...wanted].every((stem) => have.has(stem))) continue;
    return { groupDir, ...data };
  }
  return null;
}

export function takeRecord(dayDir, group) {
  const existing = findMaterializedGroup(dayDir, group);
  const stamp = existing?.stamp || groupFolderName(group);
  const area = existing?.area || slugArea(path.basename(dayDir));
  return {
    dayDir,
    groupDir: existing?.groupDir || null,
    stamp,
    area: existing?.area || area || "",
    title: existing?.title || groupTitle({ ...group, stamp }, existing?.area || path.basename(dayDir)),
    cameras: (group.members || []).map((clip) => clip.camera),
    stems: clipStems(group),
  };
}

function writeCatalog(catalogRoot, title, groupDir, sheet) {
  if (!catalogRoot) return null;
  const catalogDir = path.join(catalogRoot, title);
  fs.mkdirSync(catalogDir, { recursive: true });
  const link = path.join(catalogDir, "group");
  try { fs.unlinkSync(link); } catch { fs.rmSync(link, { recursive: true, force: true }); }
  fs.symlinkSync(groupDir, link);
  writeWebloc(groupDir, path.join(catalogDir, "group.webloc"));
  if (sheet && fs.existsSync(sheet)) fs.copyFileSync(sheet, path.join(catalogDir, "contact.jpg"));
  fs.writeFileSync(path.join(catalogDir, "README.txt"), `${title}\n${groupDir}\n`);
  return catalogDir;
}

export function renameTakeFolder(groupDir, area, { catalogRoot } = {}) {
  const slug = slugArea(area);
  if (!slug) throw new Error("area name required");
  const jsonPath = path.join(groupDir, "group.json");
  if (!fs.existsSync(jsonPath)) throw new Error("not a take folder");
  const data = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
  const stamp = data.stamp || takeStamp(data.title) || takeStamp(path.basename(groupDir)) || path.basename(groupDir);
  const title = `${stamp}_${slug}`;
  const dest = path.join(path.dirname(groupDir), title);
  const oldTitle = data.title || path.basename(groupDir);
  if (path.resolve(dest) !== path.resolve(groupDir)) {
    if (fs.existsSync(dest)) throw new Error(`folder already exists: ${title}`);
    fs.renameSync(groupDir, dest);
  }
  data.title = title;
  data.stamp = stamp;
  data.area = String(area).trim();
  fs.writeFileSync(path.join(dest, "group.json"), JSON.stringify(data, null, 2));
  if (catalogRoot) {
    const oldCatalog = path.join(catalogRoot, oldTitle);
    const nextCatalog = path.join(catalogRoot, title);
    if (fs.existsSync(oldCatalog) && path.resolve(oldCatalog) !== path.resolve(nextCatalog)) {
      if (fs.existsSync(nextCatalog)) throw new Error(`catalog already exists: ${title}`);
      fs.renameSync(oldCatalog, nextCatalog);
    }
    if (fs.existsSync(nextCatalog)) writeCatalog(catalogRoot, title, dest, path.join(dest, "contact.jpg"));
  }
  return { groupDir: dest, title, area: data.area, stamp };
}

export async function applyTakeArea(dayDir, group, area, { catalogRoot, log = () => {} } = {}) {
  const existing = findMaterializedGroup(dayDir, group);
  if (!existing) {
    return materializeGroup(dayDir, group, { catalogRoot, log, area });
  }
  return { ...renameTakeFolder(existing.groupDir, area, { catalogRoot }), catalogDir: catalogRoot ? path.join(catalogRoot, groupTitle({ ...group, stamp: existing.stamp }, area)) : null };
}

export async function materializeGroup(dayDir, group, { catalogRoot, log = () => {}, area } = {}) {
  const stamp = groupFolderName(group);
  const place = area != null && String(area).trim() ? area : path.basename(dayDir);
  const title = groupTitle({ ...group, stamp }, place);
  const existing = findMaterializedGroup(dayDir, group);
  let groupDir = existing?.groupDir || path.join(dayDir, "outputs", title);
  fs.mkdirSync(groupDir, { recursive: true });

  const usedNames = new Set();
  const listing = [];
  for (const clip of group.members) {
    let name = clipTitle(group, clip);
    if (usedNames.has(name)) name = name.replace(/(\.[^.]+)$/, `_${clip.stem}$1`);
    usedNames.add(name);
    const dest = path.join(groupDir, name);
    fs.rmSync(dest, { force: true });
    fs.symlinkSync(clip.video, dest);
    if (clip.srt) {
      const srtName = name.replace(VIDEO_EXT, ".srt");
      const srtDest = path.join(groupDir, srtName);
      fs.rmSync(srtDest, { force: true });
      fs.symlinkSync(clip.srt, srtDest);
    }
    listing.push({
      file: name,
      camera: clip.camera,
      stem: clip.stem,
      source: clip.rel,
      srt: clip.srt ? path.relative(dayDir, clip.srt).split(path.sep).join("/") : null,
      recordedAt: clip.recordedAt,
      duration: clip.duration,
    });
  }

  const areaLabel = slugArea(place) ? String(place).trim().replace(/^\d{4}-\d{2}-\d{2}_/, "") : null;
  fs.writeFileSync(
    path.join(groupDir, "group.json"),
    JSON.stringify({
      title,
      stamp,
      area: areaLabel,
      start: group.startMs ? new Date(group.startMs).toISOString() : null,
      clips: listing,
    }, null, 2)
  );

  const sheet = path.join(groupDir, "contact.jpg");
  await writeContactSheet(group, sheet, log).catch((error) => log(`contact sheet: ${error.message}`));

  if (area != null && String(area).trim() && path.basename(groupDir) !== title) {
    const renamed = renameTakeFolder(groupDir, area, { catalogRoot });
    groupDir = renamed.groupDir;
  }

  const catalogDir = writeCatalog(catalogRoot, path.basename(groupDir), groupDir, sheet);

  log(`GROUP ${path.basename(groupDir)}  ${group.members.map((clip) => `${clip.camera}:${clip.stem}`).join(" + ")}`);
  return {
    title: path.basename(groupDir),
    groupDir,
    stamp,
    area: areaLabel,
    catalogDir,
  };
}

export async function organizeCaptureDay(dayDir, options = {}) {
  const clips = await discoverClips(dayDir, options);
  const groups = groupClips(clips, options);
  const written = [];
  for (const group of groups) {
    written.push(await materializeGroup(dayDir, group, options));
  }
  return { clips, groups, written };
}

export function defaultCatalogRoot(driveRoot) {
  return path.join(driveRoot || path.join(os.homedir(), "Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive"), "outputs");
}
