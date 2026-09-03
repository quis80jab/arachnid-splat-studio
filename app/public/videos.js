/**
 * The mcap-merge VIDEOS list — the model behind "add as many videos as the
 * take actually has".
 *
 * `mcap-merge` used to carry three fixed params: `color`, `z30`, `thermal`.
 * That is not a take, it is a guess about one rig. An XT2 flight with a
 * second aircraft, a Z30 pass and a thermal clip has four videos, and there
 * was nowhere to put the fourth. The schema is now ONE ordered list:
 *
 *   videos: [{ path, role, label }, …]
 *
 * `role` is the take engine's vocabulary narrowed to what the assembler can
 * act on — `rgb`, `z30`, `thermal`, or `unknown` when nothing classified it.
 * `unknown` is a refusal at assemble time, not a silent default: a video that
 * lands on the wrong topic is worse than one that never lands.
 *
 * Channel naming (HANDOFF §5 keeps its two named cameras, the rest are
 * numbered by their place in the list, which is the only stable name a third
 * camera has):
 *
 *   first rgb   → camera xt2    topic /xt2/color
 *   first z30   → camera z30    topic /z30/color
 *   any other   → camera colorN topic /color/N     (N = 1-based list index)
 *   thermal     → unchanged                        (/thermal/image)
 *
 * Legacy graphs are read, not broken: `migrateVideoParams` folds `color` /
 * `z30` / `thermal` into the list and drops the old keys, which is what runs
 * on every graph load and save.
 */

export const VIDEO_ROLES = ["rgb", "z30", "thermal"];
export const UNKNOWN_ROLE = "unknown";

/** One extraction + staging dir per stream; a list past this is a mistake. */
export const MAX_VIDEOS = 8;

const VIDEO_EXT = /\.(mov|mp4|m4v|webm|mkv)$/i;

/** Take-engine role words → the three roles the assembler can act on. */
export function roleFromTakeRole(role) {
  const key = String(role || "").toLowerCase();
  if (key === "thermal") return "thermal";
  if (key === "z30") return "z30";
  if (key === "xt2" || key === "color" || key === "video" || key === "rgb") return "rgb";
  return UNKNOWN_ROLE;
}

function cleanRole(role) {
  const key = String(role || "").toLowerCase();
  return VIDEO_ROLES.includes(key) ? key : UNKNOWN_ROLE;
}

function baseName(value) {
  return String(value || "").split("/").pop();
}

/**
 * Coerce whatever a graph or a client sent into the list contract: real
 * paths only, roles from the vocabulary, no duplicate path, bounded length.
 * Evidence fields the UI collected (clock, take id) ride along untouched so
 * the same-take verdict survives a save.
 */
export function normalizeVideos(input) {
  if (!Array.isArray(input)) return [];
  const seen = new Set();
  const out = [];
  for (const entry of input) {
    const source = typeof entry === "string" ? { path: entry } : entry;
    const path = String(source?.path || "").replace(/^\/+/, "").trim();
    if (!path || path.includes("..")) continue;
    if (seen.has(path)) continue;
    seen.add(path);
    const row = {
      path,
      role: cleanRole(source.role),
      label: String(source.label || baseName(path)),
    };
    for (const key of ["provider", "sourceId", "groupId", "timeSource", "roleSource"]) {
      if (source[key] != null) row[key] = String(source[key]).slice(0, 400);
    }
    for (const key of ["bytes", "startMs", "endMs", "durationS"]) {
      if (Number.isFinite(Number(source[key])) && source[key] != null) row[key] = Number(source[key]);
    }
    if (source.weakTime != null) row.weakTime = Boolean(source.weakTime);
    out.push(row);
    if (out.length >= MAX_VIDEOS) break;
  }
  return out;
}

/** Legacy `color` / `z30` / `thermal` params → list rows, in that order. */
export function videosFromLegacy(params = {}) {
  return normalizeVideos(
    [
      { path: params.color, role: "rgb" },
      { path: params.z30, role: "z30" },
      { path: params.thermal, role: "thermal" },
    ].filter((entry) => entry.path)
  );
}

/**
 * The mcap-merge half of the saved-graph migration: an explicit list wins,
 * otherwise the legacy trio becomes one, and the old keys go either way so
 * the params form cannot show two competing answers.
 */
export function migrateVideoParams(params) {
  if (!params || typeof params !== "object" || Array.isArray(params)) return params;
  const out = { ...params };
  const explicit = normalizeVideos(out.videos);
  const videos = explicit.length ? explicit : videosFromLegacy(out);
  delete out.color;
  delete out.z30;
  delete out.thermal;
  out.videos = videos;
  return out;
}

/** The list back down to the legacy keys, for a reader that still wants them. */
export function legacyFromVideos(videos) {
  const list = normalizeVideos(videos);
  return {
    color: list.find((entry) => entry.role === "rgb")?.path || "",
    z30: list.find((entry) => entry.role === "z30")?.path || "",
    thermal: list.find((entry) => entry.role === "thermal")?.path || "",
  };
}

/**
 * Colour rows with their channel identity resolved. Order is the list's own
 * order; the first rgb and the first z30 claim the two named channels and
 * everything else is numbered by its place in the list, so adding a fourth
 * camera never renames the first three.
 */
export function colourStreams(videos) {
  const list = normalizeVideos(videos);
  let rgbTaken = false;
  let z30Taken = false;
  const out = [];
  list.forEach((entry, index) => {
    if (entry.role === "thermal") return;
    if (entry.role === "rgb" && !rgbTaken) {
      rgbTaken = true;
      out.push({ ...entry, camera: "xt2", topic: "/xt2/color" });
      return;
    }
    if (entry.role === "z30" && !z30Taken) {
      z30Taken = true;
      out.push({ ...entry, camera: "z30", topic: "/z30/color" });
      return;
    }
    const n = index + 1;
    out.push({ ...entry, camera: `color${n}`, topic: `/color/${n}` });
  });
  return out;
}

export function thermalStream(videos) {
  return normalizeVideos(videos).find((entry) => entry.role === "thermal") || null;
}

/**
 * What the list refuses. A path that is not a video container, a row nobody
 * typed, and a list with nothing to assemble are all visible refusals — the
 * assembler must never be handed a guess.
 */
export function videoListProblems(videos, { exists = null } = {}) {
  const list = normalizeVideos(videos);
  const problems = [];
  if (!list.length) return problems;
  for (const entry of list) {
    if (!VIDEO_EXT.test(entry.path)) {
      problems.push(`${entry.label} is not a video container — mcap-merge assembles from video`);
    }
    if (entry.role === UNKNOWN_ROLE) {
      problems.push(`${entry.label} has no role — pick RGB, Z30 or THERMAL`);
    }
    if (exists && !exists(entry.path)) {
      problems.push(`${entry.label} is not on disk at ${entry.path}`);
    }
  }
  if (!colourStreams(list).length && !thermalStream(list)) {
    problems.push("no colour or thermal video in the list — there is nothing to assemble");
  }
  return problems;
}

/** Move a row, keeping the list a list. Out-of-range moves are no-ops. */
export function moveVideo(videos, from, to) {
  const list = normalizeVideos(videos);
  if (from < 0 || from >= list.length || to < 0 || to >= list.length || from === to) return list;
  const [row] = list.splice(from, 1);
  list.splice(to, 0, row);
  return list;
}

/** Add rows, refusing a path already in the list rather than duplicating it. */
export function addVideos(videos, rows) {
  const list = normalizeVideos(videos);
  const have = new Set(list.map((entry) => entry.path));
  const added = [];
  const refused = [];
  for (const row of normalizeVideos(rows)) {
    if (have.has(row.path)) {
      refused.push({ path: row.path, reason: "already in the list" });
      continue;
    }
    if (list.length + added.length >= MAX_VIDEOS) {
      refused.push({ path: row.path, reason: `the list carries at most ${MAX_VIDEOS} videos` });
      continue;
    }
    have.add(row.path);
    added.push(row);
  }
  return { videos: [...list, ...added], added, refused };
}

export function removeVideo(videos, path) {
  return normalizeVideos(videos).filter((entry) => entry.path !== path);
}
