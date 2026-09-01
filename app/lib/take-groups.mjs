/**
 * The one take-grouping engine. Everything that decides "these dumped files
 * are one take" lives here; ingest-groups.mjs, sources.mjs, and the runner
 * resolve through it instead of carrying their own rule sets.
 *
 * Identity model: a take is identified by TIME or PLACE, or both. The SRT is
 * best truth (wall clock + GPS track); DJI container creation_time is the
 * same clock (verified ±1 s on real captures, with a bogus trailing Z);
 * file mtime is never identity. Under-merge is the designed failure mode —
 * the user can multi-select, silent over-merge they cannot undo.
 *
 * Pure core: no fs. Callers build Entry objects from whatever they can list
 * (a local dir walk, a Drive folder, an S3 scan listing) and inject content
 * probes (magic bytes, ffprobe resolution) where they have them.
 */
import path from "node:path";
import { createHash } from "node:crypto";

export const START_SLOP_MS = 8_000;
/** Same-name (family) merges: the clocks must land within one span plus this. */
export const FAMILY_SLOP_MS = 30 * 60_000;
export const DURATION_SLOP_S = 1.5;
/** Two GPS fixes farther apart than this are different places. */
export const PLACE_SLOP_M = 250;

// ---------------------------------------------------------------------------
// Noise + names
// ---------------------------------------------------------------------------

const NOISE_SUFFIX = /\.(part|tmp|log|uploaded|done|db-journal|crdownload)$/i;
const NOISE_NAMES = new Set([".recorder.json", "upload.status", ".ds_store"]);
/** Derived pipeline artifacts — never members of a capture take. */
const DERIVED_NAMES = /^(mesh([.-].*)?\.(ply|glb)|defects\.json|report\.pdf|contact\.jpg|group\.json)$/i;

export function isNoise(name) {
  const base = path.basename(String(name || ""));
  if (!base || base.startsWith(".")) return true;
  if (NOISE_NAMES.has(base.toLowerCase())) return true;
  if (NOISE_SUFFIX.test(base)) return true;
  if (/\.source\.json$/i.test(base)) return true;   // provenance sidecar, not capture data
  if (String(name).includes("Rendered")) return true;
  return DERIVED_NAMES.test(base);
}

/** Extensions (and compound suffixes) stripped when computing the shared stem. */
const STEM_SUFFIXES = [
  ".source.json",
  ".thermal.bin", ".imu.jsonl", ".pose.jsonl", ".arkit.jsonl",
  ".bag.mcap.log", ".bag.log", ".bag.uploaded",
  ".mcap", ".bag", ".srt", ".mov", ".mp4", ".m4v", ".webm", ".mkv",
  ".bin", ".jsonl", ".json", ".yaml", ".db3", ".atr1", ".jpg", ".jpeg", ".png",
];

/** Canonical in-dir names whose stems must never match across directories. */
const CANONICAL_STEMS = new Set(["scan", "scan-preview", "scan-mobile", "raw", "meta", "metadata", "manifest", "thermal", "imu", "arkit"]);

export function normalizeStem(name) {
  let base = path.basename(String(name || "")).toLowerCase();
  let changed = true;
  while (changed) {
    changed = false;
    for (const suffix of STEM_SUFFIXES) {
      if (base.length > suffix.length && base.endsWith(suffix)) {
        base = base.slice(0, -suffix.length);
        changed = true;
        break;
      }
    }
  }
  // macOS duplicate-download suffix: "DJI_0001 (1)" → "dji_0001"
  base = base.replace(/ \(\d+\)$/, "");
  return base;
}

export function djiFamilyOf(name) {
  const match = /^(DJI_\d+)/i.exec(normalizeStem(name));
  return match ? match[1].toUpperCase() : null;
}

export function djiNumberOf(name) {
  const match = /DJI_(\d+)/i.exec(path.basename(String(name || "")));
  return match ? Number(match[1]) : null;
}

// ---------------------------------------------------------------------------
// Roles
// ---------------------------------------------------------------------------

export const CAMERA_ROLES = new Set(["xt2", "z30", "color", "thermal", "video"]);
export const SIDECAR_ROLES = new Set(["srt", "imu", "pose", "arkit", "meta", "thermal-bin"]);
export const CAPTURE_ROLES = new Set(["bag", "mcap", "thermal-bin", "imu", "pose", "arkit"]);

/**
 * Per-rig video resolution signatures. Content beats filenames: a probe
 * result (width×height) maps to a camera type here. Only unambiguous
 * signatures are listed — anything else stays null and falls back to the
 * filename heuristic. Extend per rig as new cameras appear.
 */
export const RESOLUTION_SIGNATURES = [
  { role: "thermal", label: "xt2-thermal", test: (w, h) => (w === 640 && h === 512) || (w === 512 && h === 640) },
  { role: "thermal", label: "m256", test: (w, h) => (w === 256 && h === 192) || (w === 192 && h === 256) },
  { role: "z30", label: "z30", test: (w, h) => w === 1920 && h === 1080 },
  { role: "xt2", label: "xt2-wide", test: (w, h) => (w === 3840 && h === 2160) || (w === 4056 && h === 3040) },
];

export function roleFromResolution(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height)) return null;
  const hit = RESOLUTION_SIGNATURES.find((sig) => sig.test(width, height));
  return hit ? { role: hit.role, label: hit.label } : null;
}

/**
 * Content-over-filename camera typing, guarded so common resolutions don't
 * mislabel arbitrary footage: a thermal-sensor resolution (640×512, 256×192)
 * always wins, and among DJI-named files the resolution is authoritative
 * (the aircraft's cameras are exactly the registry). A generic 1080p/4K
 * video with no DJI name keeps its filename role.
 */
export function refineCameraRole(nameRole, width, height, name) {
  const sig = roleFromResolution(width, height);
  if (!sig || sig.role === nameRole) return { role: nameRole, refined: false };
  if (sig.role === "thermal" || djiNumberOf(name) != null) {
    return { role: sig.role, refined: true, label: sig.label };
  }
  return { role: nameRole, refined: false };
}

const MAGIC_ROLES = [
  { role: "bag", bytes: Buffer.from("#ROSBAG ") },
  { role: "mcap", bytes: Buffer.from([0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a]) },
  { role: "thermal-bin", bytes: Buffer.from("ATH1") },
  { role: "thermal-bin", bytes: Buffer.from("ATR1") },
];

export function roleFromMagic(head) {
  if (!head || !head.length) return null;
  const buf = Buffer.isBuffer(head) ? head : Buffer.from(head);
  for (const { role, bytes } of MAGIC_ROLES) {
    if (buf.length >= bytes.length && buf.subarray(0, bytes.length).equals(bytes)) return role;
  }
  return null;
}

/**
 * Optional sniff pass: fill entry.sniffedRole from magic bytes.
 * `readMagic(entry)` → Buffer|null (first ≥8 bytes) or throws; failures are
 * evidence-free no-ops. Resolution sniffing is the caller's job (it already
 * has ffprobe results in hand) — set entry.sniffedRole via roleFromResolution.
 */
export async function sniffEntries(entries, readMagic) {
  if (typeof readMagic !== "function") return entries;
  for (const entry of entries) {
    if (entry.kind !== "file" || entry.sniffedRole) continue;
    if (!/\.(bag|mcap|bin|atr1)$/i.test(entry.name) && !isThermalBinLike(entry.name)) continue;
    try {
      const head = await readMagic(entry);
      const role = roleFromMagic(head);
      if (role) {
        entry.sniffedRole = role;
        (entry.evidence ??= []).push(`magic:${role}`);
      }
    } catch {
      /* unreadable head → no sniff evidence */
    }
  }
  return entries;
}

export function isThermalBinLike(name) {
  const base = path.basename(String(name || ""));
  return /^thermal\.bin$/i.test(base) || /\.thermal\.bin$/i.test(base) || /^raw\.atr1$/i.test(base);
}

/** Filename/path heuristic — the LAST tier of the role ladder. */
export function roleFromName(id, name) {
  const raw = String(id || name || "").replace(/\\/g, "/");
  const base = path.basename(raw).toLowerCase();
  const parts = raw.split("/").map((p) => p.toLowerCase());
  if (/\.srt$/i.test(base) || parts.includes("srt")) return "srt";
  if (isThermalBinLike(base)) return "thermal-bin";
  if (/\.imu\.jsonl$/i.test(base) || base === "imu.jsonl") return "imu";
  if (/\.pose\.jsonl$/i.test(base) || base === "scan.pose.jsonl") return "pose";
  if (/\.arkit\.jsonl$/i.test(base) || base === "arkit.jsonl") return "arkit";
  if (/^(meta\.json|metadata\.yaml|manifest\.json)$/i.test(base)) return "meta";
  if (/\.bag$/i.test(base)) return "bag";
  if (/\.(mcap|db3)$/i.test(base)) return "mcap";
  if (/\.(mov|mp4|m4v|webm|mkv)$/i.test(base)) {
    if (parts.includes("thermal") || /(^|[._-])(xt2[_-]?thermal|thermal)([._-]|$)/.test(base)) return "thermal";
    if (parts.includes("z30") || /(^|[._-])z30([._-]|$)/.test(base)) return "z30";
    if (parts.includes("xt2") || /(^|[._-])xt2([._-]|$)/.test(base)) return "xt2";
    if (parts.includes("color")) return "color";
    return "video";
  }
  return "other";
}

/**
 * Role authority ladder: explicit metadata → content sniff → filename.
 * Returns { role, roleSource, evidence } and never mutates the entry.
 */
export function detectRole(entry) {
  if (entry.explicitRole) {
    return { role: entry.explicitRole, roleSource: "explicit", evidence: [`explicit:${entry.explicitRole}`] };
  }
  if (entry.sniffedRole) {
    return { role: entry.sniffedRole, roleSource: "sniff", evidence: [`sniff:${entry.sniffedRole}`] };
  }
  const named = entry.presetRole || roleFromName(entry.id, entry.name);
  return { role: named, roleSource: "filename", evidence: [`filename:${named}`] };
}

// ---------------------------------------------------------------------------
// S3 part vocabulary (shape D) — explicit roles from the part name
// ---------------------------------------------------------------------------

export function s3PartRole(part) {
  const base = path.basename(String(part || ""));
  if (/^scan(-preview|-mobile)?\.bag$/i.test(base)) return "bag";
  if (/^scan(-preview|-mobile)?\.mcap$/i.test(base)) return "mcap";
  if (/^(thermal\.bin|raw\.atr1)$/i.test(base) || /\.thermal\.bin$/i.test(base)) return "thermal-bin";
  if (/^imu\.jsonl$/i.test(base)) return "imu";
  if (/^(scan\.pose\.jsonl)$/i.test(base) || /\.pose\.jsonl$/i.test(base)) return "pose";
  if (/^arkit\.jsonl$/i.test(base)) return "arkit";
  if (/^manifest\.json$/i.test(base)) return "meta";
  return null;
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

export function groupIdOf(members) {
  const hash = createHash("sha1");
  for (const id of members.map((m) => String(m.id)).sort()) hash.update(id).update("\n");
  return `tk_${hash.digest("hex").slice(0, 12)}`;
}

function haversineM(a, b) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const s = Math.sin(dLat / 2) ** 2
    + Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(s));
}

/** A usable fix — finite and not the null-island (0,0) some thermal SRTs
 *  emit before the aircraft has a lock. */
export function validGps(gps) {
  if (!gps || !Number.isFinite(gps.lat) || !Number.isFinite(gps.lon)) return false;
  return Math.abs(gps.lat) > 0.01 || Math.abs(gps.lon) > 0.01;
}

function gpsOf(group) {
  for (const m of group.members) {
    if (validGps(m.gps)) return m.gps;
  }
  return null;
}

function placesDisagree(a, b) {
  const ga = gpsOf(a);
  const gb = gpsOf(b);
  return Boolean(ga && gb && haversineM(ga, gb) > PLACE_SLOP_M);
}

function cameraRolesOf(group) {
  return group.members.map((m) => m.role).filter((role) => CAMERA_ROLES.has(role));
}

/** Camera roles must stay unique inside a merged group. */
function rolesComplementary(a, b) {
  const setA = new Set(cameraRolesOf(a));
  for (const role of cameraRolesOf(b)) if (setA.has(role)) return false;
  return true;
}

function startOf(group) {
  let min = null;
  for (const m of group.members) {
    if (m.startMs == null || m.weakTime) continue;
    if (min == null || m.startMs < min) min = m.startMs;
  }
  return min;
}

function weakStartOf(group) {
  const strong = startOf(group);
  if (strong != null) return { ms: strong, weak: false };
  let min = null;
  for (const m of group.members) {
    if (m.startMs == null) continue;
    if (min == null || m.startMs < min) min = m.startMs;
  }
  return min == null ? null : { ms: min, weak: true };
}

/** A group's recorded interval from whatever clocks it has (weak included). */
function spanOf(group) {
  let start = null;
  let end = null;
  for (const m of group.members) {
    if (m.startMs == null) continue;
    if (start == null || m.startMs < start) start = m.startMs;
    const e = m.endMs ?? (m.durationS != null ? m.startMs + m.durationS * 1000 : m.startMs);
    if (end == null || e > end) end = e;
  }
  return { start, end: end ?? start };
}

function anchorWindowOf(group) {
  let window = null;
  for (const m of group.members) {
    if (m.role !== "srt" || m.startMs == null) continue;
    const end = m.endMs ?? m.startMs;
    if (!window) window = { startMs: m.startMs, endMs: end };
    else {
      window.startMs = Math.min(window.startMs, m.startMs);
      window.endMs = Math.max(window.endMs, end);
    }
  }
  return window;
}

function mergeInto(target, source, evidence) {
  target.members.push(...source.members);
  target.evidence.push(...source.evidence, evidence);
  source.members = [];
  source.evidence = [];
  source.dead = true;
}

/**
 * The detector ladder. Entries in, Groups out. Earlier passes are final —
 * later passes only merge whole groups and never split earlier decisions.
 */
export function groupEntries(rawEntries, opts = {}) {
  const startSlopMs = opts.startSlopMs ?? START_SLOP_MS;
  const durationSlopS = opts.durationSlopS ?? DURATION_SLOP_S;
  const familySlopMs = opts.familySlopMs ?? FAMILY_SLOP_MS;

  const entries = [];
  for (const raw of rawEntries || []) {
    if (!raw || raw.kind === "dir" || raw.kind === "folder") continue;
    if (isNoise(raw.id ?? raw.name)) continue;
    const { role, roleSource, evidence } = detectRole(raw);
    entries.push({
      ...raw,
      role,
      roleSource,
      evidence: [...(raw.evidence || []), ...evidence],
      stem: normalizeStem(raw.name ?? raw.id),
      dirId: raw.dirId ?? dirOf(raw.id),
    });
  }

  // ── Pass 1: container identity ────────────────────────────────────────
  const groups = [];
  const claimed = new Set();

  if (opts.container) {
    // The caller already knows this listing IS one container (e.g. an S3
    // scan folder). Everything importable is one group.
    const members = entries.filter((entry) => entry.role !== "other" || isThermalBinLike(entry.name));
    if (members.length) {
      const g = makeGroup(opts.container.kind || "s3-scan", members, [
        `container:${opts.container.kind || "s3-scan"}${opts.container.site ? `:${opts.container.site}` : ""}`,
      ]);
      g.identity.site = opts.container.site ?? null;
      if (opts.container.startMs != null) g.identity.startMs ??= opts.container.startMs;
      for (const m of members) claimed.add(m);
      groups.push(g);
    }
  } else {
    const byDir = new Map();
    for (const entry of entries) {
      if (!byDir.has(entry.dirId)) byDir.set(entry.dirId, []);
      byDir.get(entry.dirId).push(entry);
    }
    for (const [dirId, dirEntries] of byDir) {
      const atRoot = dirId === "" || dirId === ".";
      // A listing root is only a container candidate when the caller says
      // the listing IS one directory (and names it) — a day-dump root full
      // of DJI files must never collapse into one group.
      if (atRoot && !opts.rootDirName) continue;
      const names = new Set(dirEntries.map((e) => e.name.toLowerCase()));
      const dirBase = atRoot ? String(opts.rootDirName) : path.basename(dirId);
      let kind = null;
      if (names.has("metadata.yaml") && dirEntries.some((e) => /\.(mcap|db3)$/i.test(e.name))) kind = "rosbag2-dir";
      else if (/^thermal-\d{4}-\d{2}-\d{2}t\d{2}-\d{2}-\d{2}z(-\d+)?$/i.test(dirBase)) kind = "thermal-dir";
      else if (names.has("scan.mcap") || names.has("scan.bag") || names.has("raw.atr1")) kind = "scan-dir";
      if (!kind) continue;
      const g = makeGroup(kind, dirEntries, [`container:${kind}:${dirBase}`]);
      for (const m of dirEntries) claimed.add(m);
      groups.push(g);
    }
  }

  // ── Pass 2: same-stem sidecar families ────────────────────────────────
  // Same-directory ONLY: the filesystem guarantees a name is unique inside
  // one directory, so a same-dir stem match is real evidence. Across
  // directories a name proves nothing — cameras overwrite and recycle
  // their DJI_NNNN counters and can stamp name timestamps wrongly, so
  // cross-dir joins must come from the time-gated passes below.
  const loose = entries.filter((entry) => !claimed.has(entry));
  const byStem = new Map();
  for (const entry of loose) {
    const key = `${entry.dirId}\u0000${entry.stem}`;
    if (!byStem.has(key)) byStem.set(key, []);
    byStem.get(key).push(entry);
  }
  for (const [, familyEntries] of byStem) {
    const g = makeGroup(
      familyEntries.length > 1 ? "stem-family" : "single",
      familyEntries,
      familyEntries.length > 1 ? [`stem:${familyEntries[0].stem}`] : []
    );
    groups.push(g);
  }

  const live = () => groups.filter((g) => !g.dead && g.members.length);

  // ── Pass 3: SRT anchor (best truth: time + place) ─────────────────────
  for (const anchor of live()) {
    const window = anchorWindowOf(anchor);
    if (!window) continue;
    const candidates = live()
      .filter((g) => g !== anchor && !anchorWindowOf(g))
      .map((g) => {
        const start = weakStartOf(g);
        return start && !start.weak ? { g, start: start.ms } : null;
      })
      .filter(Boolean)
      .filter(({ start }) => start >= window.startMs - startSlopMs && start <= window.endMs + startSlopMs)
      .sort((a, b) => Math.abs(a.start - window.startMs) - Math.abs(b.start - window.startMs));
    for (const { g } of candidates) {
      if (g.dead || !rolesComplementary(anchor, g) || placesDisagree(anchor, g)) continue;
      mergeInto(anchor, g, `srt-anchor:±${Math.round(startSlopMs / 1000)}s`);
    }
  }

  // ── Pass 4: DJI family + adjacency ────────────────────────────────────
  const familyOf = (g) => {
    const fams = new Set(g.members.map((m) => djiFamilyOf(m.name)).filter(Boolean));
    return fams.size === 1 ? [...fams][0] : null;
  };
  // A shared family name is a HINT, never identity: cameras recycle
  // DJI_NNNN counters across cards and days. The clocks must confirm —
  // continuation parts start within the first part's span (plus slop) —
  // or, with no clocks at all, the files must sit in one directory.
  for (const a of live()) {
    const fa = familyOf(a);
    if (!fa) continue;
    for (const b of live()) {
      if (b === a || b.dead) continue;
      if (familyOf(b) !== fa) continue;
      if (placesDisagree(a, b)) continue;
      const sa = weakStartOf(a);
      const sb = weakStartOf(b);
      if (sa && sb) {
        const spanA = spanOf(a);
        const spanB = spanOf(b);
        const gap = Math.max(spanA.start, spanB.start) - Math.min(spanA.end, spanB.end);
        if (gap > familySlopMs) continue; // recycled name from another take
        mergeInto(a, b, `dji-family:${fa}:gap=${Math.max(0, Math.round(gap / 1000))}s`);
      } else if (!sa && !sb) {
        const dirsA = new Set(a.members.map((m) => m.dirId));
        if (!b.members.some((m) => dirsA.has(m.dirId))) continue;
        mergeInto(a, b, `dji-family:${fa}:same-dir`);
      }
      // one side timed, the other not: no confirmation possible — no merge
    }
  }
  // Adjacency is member-level so chains merge (0014 wide + 0015 thermal +
  // 0016 z30), but the guards are group-level: roles must stay unique and
  // places must agree after the merge.
  let adjacencyMerged = true;
  while (adjacencyMerged) {
    adjacencyMerged = false;
    for (const a of live()) {
      for (const b of live()) {
        if (b === a || a.dead || b.dead) continue;
        const pair = adjacentMembers(a, b);
        if (!pair) continue;
        if (!rolesComplementary(a, b) || placesDisagree(a, b)) continue;
        // Adjacency is the strong name signal; time (weak mtime counts —
        // adjacency plus agreeing clocks is real evidence) or duration
        // agreement must CONFIRM it. A missing timestamp is never a match.
        const sa = weakStartOf(a);
        const sb = weakStartOf(b);
        let evidence = null;
        if (sa != null && sb != null) {
          if (Math.abs(sa.ms - sb.ms) <= startSlopMs) {
            evidence = `dji-adjacent:Δt=${Math.abs(sa.ms - sb.ms)}ms${sa.weak || sb.weak ? ":weak" : ""}`;
          }
        } else if (sa == null && sb == null) {
          const da = pair[0].durationS;
          const db = pair[1].durationS;
          if (da != null && db != null && Math.abs(da - db) <= durationSlopS) {
            evidence = `dji-adjacent:Δdur=${Math.abs(da - db).toFixed(2)}s`;
          }
        }
        if (evidence) {
          mergeInto(a, b, evidence);
          adjacencyMerged = true;
        }
      }
    }
  }

  // ── Pass 5: fuzzy time (role-complementary, real timestamps only) ─────
  for (const a of live()) {
    const sa = weakStartOf(a);
    if (!sa) continue;
    for (const b of live()) {
      if (b === a || b.dead) continue;
      const sb = weakStartOf(b);
      if (!sb) continue;
      if (Math.abs(sa.ms - sb.ms) > startSlopMs) continue;
      if (!rolesComplementary(a, b) || placesDisagree(a, b)) continue;
      if (sa.weak || sb.weak) {
        // mtime-derived time is weak evidence: allow only inside one
        // directory tree branch (same parent dir), never across.
        const dirsA = new Set(a.members.map((m) => m.dirId));
        if (![...new Set(b.members.map((m) => m.dirId))].some((d) => dirsA.has(d))) continue;
        mergeInto(a, b, "time-cluster:weak-mtime+role");
      } else {
        mergeInto(a, b, `time-cluster:Δt=${Math.abs(sa.ms - sb.ms)}ms`);
      }
    }
  }

  // ── Finalize ──────────────────────────────────────────────────────────
  const out = live().map((g) => finalizeGroup(g));
  out.sort((a, b) => (a.identity.startMs ?? 1e15) - (b.identity.startMs ?? 1e15));
  return out;
}

function dirOf(id) {
  const raw = String(id || "").replace(/\\/g, "/");
  return raw.includes("/") ? raw.slice(0, raw.lastIndexOf("/")) : "";
}

/** First pair of members (one from each group) with adjacent DJI numbers. */
function adjacentMembers(a, b) {
  for (const ma of a.members) {
    const na = djiNumberOf(ma.name);
    if (na == null) continue;
    for (const mb of b.members) {
      const nb = djiNumberOf(mb.name);
      if (nb != null && Math.abs(na - nb) === 1) return [ma, mb];
    }
  }
  return null;
}

function makeGroup(kind, members, evidence) {
  return {
    kind,
    members: [...members],
    evidence: [...evidence],
    identity: { startMs: null, gps: null, site: null },
  };
}

function finalizeGroup(g) {
  const start = weakStartOf(g);
  g.identity.startMs = g.identity.startMs ?? (start && !start.weak ? start.ms : null);
  g.identity.gps = g.identity.gps ?? gpsOf(g);
  if (g.kind === "single" && g.members.length > 1) g.kind = "time-cluster";
  g.groupId = groupIdOf(g.members);
  g.startMs = g.identity.startMs;
  delete g.dead;
  return g;
}

/** Group the listing, return the group containing `selectedId` (always a group). */
export function groupForSelection(entries, selectedId, opts = {}) {
  const groups = groupEntries(entries, opts);
  const hit = groups.find((g) => g.members.some((m) => m.id === selectedId));
  if (hit) return hit;
  const selected = (entries || []).find((e) => e.id === selectedId);
  if (!selected) return null;
  const { role, roleSource, evidence } = detectRole(selected);
  return finalizeGroup(makeGroup("single", [{
    ...selected,
    role,
    roleSource,
    evidence: [...(selected.evidence || []), ...evidence],
    stem: normalizeStem(selected.name ?? selected.id),
    dirId: selected.dirId ?? dirOf(selected.id),
  }], []));
}

// ---------------------------------------------------------------------------
// Binding + naming
// ---------------------------------------------------------------------------

/**
 * Which graph node each member belongs to. Videos assemble via video-ingest /
 * mcap-merge's video assembler; capture files (bag/mcap/sidecars) belong to
 * mcap-merge. A mixed group binds per member, not per take.
 */
export function bindingForGroup(group) {
  const perMember = new Map();
  let hasVideo = false;
  let hasCapture = false;
  for (const m of group.members) {
    if (CAMERA_ROLES.has(m.role) || m.role === "srt") {
      perMember.set(m.id, "video-ingest");
      if (m.role !== "srt") hasVideo = true;
    } else if (CAPTURE_ROLES.has(m.role)) {
      perMember.set(m.id, "mcap-merge");
      hasCapture = true;
    } else {
      perMember.set(m.id, "video-ingest");
    }
  }
  const boundNode = hasVideo ? "video-ingest" : hasCapture ? "mcap-merge" : "video-ingest";
  if (hasVideo) {
    // SRT rides with the videos; a mixed group's captures still go to mcap-merge.
    for (const m of group.members) {
      if (m.role === "srt") perMember.set(m.id, "video-ingest");
    }
  }
  return { boundNode, perMember, mixed: hasVideo && hasCapture };
}

/** "<YYYY-MM-DD_HHMM>_<lat>_<lon>" | "_<area>" | "_unknown" — the take's display identity. */
export function groupDisplayName(group, area = null) {
  const stampMs = group.identity?.startMs ?? group.startMs;
  const stamp = stampMs != null
    ? new Date(stampMs).toISOString().slice(0, 16).replace("T", "_").replace(":", "")
    : null;
  const gps = group.identity?.gps;
  const place = area
    ? String(area).trim().replace(/[^\w.-]+/g, "_")
    : gps
      ? `${gps.lat.toFixed(2)}_${gps.lon.toFixed(2)}`
      : group.identity?.site || null;
  if (stamp && place) return `${stamp}_${place}`;
  if (stamp) return `${stamp}_unknown`;
  if (place) return `undated_${place}`;
  const stems = [...new Set(group.members.map((m) => m.stem))].sort().join("+");
  return stems ? `undated_${stems}` : "undated";
}
