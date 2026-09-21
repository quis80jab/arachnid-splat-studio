import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawn } from "node:child_process";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import {
  applyTakeArea,
  classifyCamera,
  defaultCatalogRoot,
  discoverClips,
  findCaptureDay,
  groupClips,
  listDayMedia,
  relatedListingGroup,
  takeForFile,
  takeRecord,
} from "./ingest-groups.mjs";
import { groupEntries, isNoise, s3PartRole } from "./take-groups.mjs";

const MCAP_EXT = /\.mcap$/i;
const VIDEO_EXT = /\.(mov|mp4|m4v|webm)$/i;
const SRT_EXT = /\.srt$/i;
const BAG_EXT = /\.bag$/i;
const IMPORTABLE_EXT = /\.(mcap|bag|mov|mp4|m4v|webm|srt)$/i;

export function isThermalBinName(name) {
  const base = path.basename(String(name || ""));
  return /^thermal\.bin$/i.test(base) || /\.thermal\.bin$/i.test(base);
}

export function isImportableName(name) {
  return IMPORTABLE_EXT.test(name) || isThermalBinName(name);
}

function ingestPart(name) {
  return isImportableName(name);
}

/** JSON-safe summary of an engine group for the API / provenance. */
function groupSummary(group) {
  if (!group) return null;
  return {
    groupId: group.groupId,
    kind: group.kind,
    identity: group.identity,
    evidence: group.evidence,
    members: group.members.map((member) => ({
      id: member.id,
      name: member.name,
      role: member.role,
      roleSource: member.roleSource,
    })),
  };
}

const SAFE_SEGMENT = /^[A-Za-z0-9_.-]+$/;
const DEFAULT_FLIGHT_BASE = "https://arachnid-flight.vercel.app";
const DEFAULT_S3_DOWNLOAD_TIMEOUT_MS = 45 * 60 * 1000;
const DEFAULT_DRIVE_ROOT = path.join(
  os.homedir(),
  "Library",
  "CloudStorage",
  "GoogleDrive-ben@arachnidsys.com",
  "My Drive"
);

function jsonOrError(text, label) {
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(`${label} returned invalid JSON`);
  }
}

function safeRelative(root, relative = "") {
  const base = path.resolve(root);
  const full = path.resolve(base, String(relative).replace(/^[/\\]+/, ""));
  const rel = path.relative(base, full);
  if (rel.startsWith("..") || path.isAbsolute(rel)) throw new Error("path escapes source root");
  return full;
}

function sourceType(name) {
  if (MCAP_EXT.test(name)) return "mcap";
  if (BAG_EXT.test(name)) return "bag";
  if (isThermalBinName(name)) return "thermal";
  if (VIDEO_EXT.test(name)) return "video";
  if (SRT_EXT.test(name)) return "metadata";
  return "other";
}

function captureCamera(type, id, name) {
  if (type === "mcap" || type === "bag" || type === "thermal") return type;
  if (type === "metadata") return "srt";
  return cameraOf(id, name);
}

function cameraOf(id, name) {
  return classifyCamera(id || name || "");
}

function lightItem(root, full, provider) {
  const id = path.relative(root, full).split(path.sep).join("/");
  const type = sourceType(full);
  return {
    provider,
    id,
    name: path.basename(full),
    kind: "file",
    bytes: null,
    modifiedAt: null,
    sourceType: type,
    camera: captureCamera(type, id, path.basename(full)),
    previewable: isImportableName(full),
  };
}

function fileItem(root, full, provider) {
  const stat = fs.statSync(full);
  const id = path.relative(root, full).split(path.sep).join("/");
  const type = stat.isFile() ? sourceType(full) : "folder";
  return {
    provider,
    id,
    name: path.basename(full),
    kind: stat.isDirectory() ? "folder" : "file",
    bytes: stat.isFile() ? stat.size : null,
    modifiedAt: stat.mtime.toISOString(),
    sourceType: type,
    camera: type === "folder" ? null : captureCamera(type, id, path.basename(full)),
    previewable: stat.isFile() && isImportableName(full),
  };
}

function listDirectory(root, prefix = "", query = "", provider) {
  if (!fs.existsSync(root)) return [];
  const dir = safeRelative(root, prefix);
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) return [];
  const q = query.trim().toLowerCase();
  const items = [];

  if (!q) {
    for (const name of fs.readdirSync(dir)) {
      if (isNoise(name)) continue;
      const full = path.join(dir, name);
      const stat = fs.statSync(full);
      if (stat.isDirectory() || isImportableName(name)) items.push(fileItem(root, full, provider));
    }
  } else {
    const stack = [dir];
    let visited = 0;
    while (stack.length && visited < 5000 && items.length < 250) {
      const current = stack.pop();
      for (const name of fs.readdirSync(current)) {
        if (isNoise(name)) continue;
        visited += 1;
        const full = path.join(current, name);
        const stat = fs.statSync(full);
        if (stat.isDirectory()) {
          stack.push(full);
        } else if (isImportableName(name) && name.toLowerCase().includes(q)) {
          items.push(fileItem(root, full, provider));
        }
      }
    }
  }

  return items.sort((a, b) => {
    if (a.kind !== b.kind) return a.kind === "folder" ? -1 : 1;
    return a.name.localeCompare(b.name);
  });
}

export function defaultSpawnCapture(command, args, { maxBytes = 4 * 1024 * 1024 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ["ignore", "pipe", "pipe"] });
    const stdout = [];
    const stderr = [];
    let outBytes = 0;
    let errBytes = 0;
    child.stdout.on("data", (chunk) => {
      const remaining = Math.max(0, maxBytes - outBytes);
      if (remaining) stdout.push(chunk.subarray(0, remaining));
      outBytes += chunk.length;
    });
    child.stderr.on("data", (chunk) => {
      const remaining = Math.max(0, maxBytes - errBytes);
      if (remaining) stderr.push(chunk.subarray(0, remaining));
      errBytes += chunk.length;
    });
    child.on("error", reject);
    child.on("close", (code) => {
      const out = Buffer.concat(stdout).toString("utf8");
      const err = Buffer.concat(stderr).toString("utf8");
      if (code === 0) resolve({ stdout: out, stderr: err });
      else reject(Object.assign(new Error(err.trim() || `${command} exited ${code}`), { code, stdout: out, stderr: err }));
    });
  });
}

function parseS3Id(id) {
  const [siteId, scanId, ...partParts] = String(id).split("/");
  const part = partParts.join("/");
  if (!siteId || !scanId || !part) throw new Error("invalid S3 capture id");
  if (![siteId, scanId, ...partParts].every((value) => SAFE_SEGMENT.test(value))) {
    throw new Error("invalid S3 capture id");
  }
  return { siteId, scanId, part };
}

function ingestSummary(parts = []) {
  const ingest = parts.filter((part) => ingestPart(part.part));
  const labels = [];
  if (ingest.some((part) => MCAP_EXT.test(part.part))) labels.push("mcap");
  const videos = ingest.filter((part) => VIDEO_EXT.test(part.part)).length;
  if (videos) labels.push(`${videos} video${videos === 1 ? "" : "s"}`);
  const srts = ingest.filter((part) => SRT_EXT.test(part.part)).length;
  if (srts) labels.push(`${srts} srt`);
  if (ingest.some((part) => BAG_EXT.test(part.part))) labels.push("bag");
  if (ingest.some((part) => isThermalBinName(part.part))) labels.push("thermal");
  const cameras = [...new Set(
    ingest
      .filter((part) => VIDEO_EXT.test(part.part) || SRT_EXT.test(part.part))
      .map((part) => cameraOf(part.part, part.part))
      .filter((role) => role && role !== "video" && role !== "other")
  )];
  if (cameras.length) labels.push(cameras.join("+"));
  const other = parts.length - ingest.length;
  if (other) labels.push(`${other} artifacts`);
  return labels.join(" · ") || `${parts.length} objects`;
}

async function fetchJson(fetchImpl, url, label) {
  const response = await fetchImpl(url, { headers: { Accept: "application/json" } });
  const text = await response.text();
  const body = jsonOrError(text, label);
  if (!response.ok || body.ok === false) throw new Error(body.error || `${label} failed: HTTP ${response.status}`);
  return body;
}

function cleanDestinationName(name, camera) {
  const base = path.basename(String(name || "scan.mcap")).replace(/[^A-Za-z0-9_.-]+/g, "-");
  if (!isImportableName(base)) throw new Error("only MCAP, bag, thermal.bin, video, and SRT files can be imported");
  const role = camera && camera !== "video" ? String(camera).replace(/[^a-z0-9_-]+/gi, "") : "";
  if (role && !base.toLowerCase().includes(role.toLowerCase())) return `${role}-${base}`;
  return base;
}

async function copyResponseToFile(response, destination) {
  if (!response.ok || !response.body) throw new Error(`download failed: HTTP ${response.status}`);
  await pipeline(Readable.fromWeb(response.body), fs.createWriteStream(destination));
  return fs.statSync(destination).size;
}

export function createSourceRegistry({
  siteDir,
  env = process.env,
  fetchImpl = globalThis.fetch,
  spawnCapture = defaultSpawnCapture,
  s3DownloadTimeoutMs: configuredS3DownloadTimeoutMs,
} = {}) {
  if (!siteDir) throw new Error("siteDir is required");

  const localRoot = path.resolve(env.SPLAT_STUDIO_LOCAL_ROOT || siteDir);
  const driveRoot = path.resolve(env.SPLAT_STUDIO_GDRIVE_ROOT || DEFAULT_DRIVE_ROOT);
  const flightBase = String(env.SPLAT_STUDIO_FLIGHT_BASE || DEFAULT_FLIGHT_BASE).replace(/\/+$/, "");
  const requestedS3DownloadTimeoutMs = Number(
    configuredS3DownloadTimeoutMs ?? env.SPLAT_STUDIO_S3_DOWNLOAD_TIMEOUT_MS
  );
  const s3DownloadTimeoutMs = Number.isFinite(requestedS3DownloadTimeoutMs) && requestedS3DownloadTimeoutMs > 0
    ? requestedS3DownloadTimeoutMs
    : DEFAULT_S3_DOWNLOAD_TIMEOUT_MS;
  const inputDir = path.join(siteDir, "inputs");
  const signedUrlCache = new Map();
  const localAuthorizations = new Map();

  function authorizeLocalPath(selectedPath) {
    const full = path.resolve(selectedPath);
    if (!fs.existsSync(full) || !fs.statSync(full).isFile() || !isImportableName(full)) {
      throw new Error("selected capture source does not exist");
    }
    const token = randomUUID();
    localAuthorizations.set(token, { path: full, expiresAt: Date.now() + 5 * 60 * 1000 });
    return { token, name: path.basename(full) };
  }

  async function s3Presigned(id) {
    const cached = signedUrlCache.get(id);
    if (cached && cached.expiresAt > Date.now()) return cached.value;
    const { siteId, scanId, part } = parseS3Id(id);
    const query = new URLSearchParams({ site_id: siteId, scan_id: scanId, part });
    const body = await fetchJson(fetchImpl, `${flightBase}/api/aws/bag/get-url?${query}`, "S3 presign broker");
    const value = { ...body, siteId, scanId, part };
    signedUrlCache.set(id, {
      value,
      expiresAt: Date.now() + Math.max(30, Math.min(540, Number(body.expires_in_s) || 600) - 30) * 1000,
    });
    return value;
  }

  function s3ScanFolder(siteId, scan) {
    return {
      provider: "s3",
      id: `${siteId}/${scan.scanId}`,
      name: scan.scanId,
      kind: "folder",
      bytes: scan.size || null,
      modifiedAt: scan.ts ? new Date(scan.ts).toISOString() : null,
      detail: ingestSummary(scan.parts),
      sourceType: "folder",
      previewable: false,
    };
  }

  function s3PartItem(siteId, scanId, part) {
    const type = sourceType(part.part);
    const camera = captureCamera(type, part.part, part.part);
    const ingestible = isImportableName(part.part);
    return {
      provider: "s3",
      id: `${siteId}/${scanId}/${part.part}`,
      name: part.part,
      kind: "file",
      bytes: part.size || null,
      modifiedAt: part.lastModified || null,
      detail: camera && camera !== "video" ? camera : type,
      sourceType: type,
      camera,
      previewable: ingestible,
    };
  }

  const providers = {
    local: {
      label: "Local",
      async status() {
        return { ready: fs.existsSync(localRoot), detail: localRoot };
      },
      async list({ prefix = "", query = "" } = {}) {
        return listDirectory(localRoot, prefix, query, "local");
      },
    },
    gdrive: {
      label: "Google Drive",
      async status() {
        return {
          ready: fs.existsSync(driveRoot),
          detail: fs.existsSync(driveRoot) ? driveRoot : "Google Drive sync root not found",
        };
      },
      async list({ prefix = "", query = "" } = {}) {
        return listDirectory(driveRoot, prefix, query, "gdrive");
      },
    },
    s3: {
      label: "S3",
      async status() {
        try {
          const body = await fetchJson(fetchImpl, `${flightBase}/api/aws/site/list?with_stats=1`, "S3 broker");
          return { ready: true, detail: `${body.sites?.length || 0} sites via presign broker` };
        } catch (error) {
          return { ready: false, detail: error.message };
        }
      },
      async list({ prefix = "", query = "" } = {}) {
        if (!prefix) {
          const body = await fetchJson(fetchImpl, `${flightBase}/api/aws/site/list?with_stats=1`, "S3 site list");
          const sites = body.sites || [];
          const matchingSites = sites
            .filter((site) => !query || site.siteId.toLowerCase().includes(query.toLowerCase()))
            .map((site) => ({
              provider: "s3",
              id: site.siteId,
              name: site.siteId,
              kind: "folder",
              bytes: null,
              modifiedAt: site.newestTs ? new Date(site.newestTs).toISOString() : null,
              detail: `${site.scanCount || 0} scans`,
              previewable: false,
            }));
          if (!query || matchingSites.length) return matchingSites;

          const matches = [];
          for (let offset = 0; offset < sites.length && matches.length < 100; offset += 8) {
            const batch = sites.slice(offset, offset + 8);
            const results = await Promise.all(batch.map(async (site) => {
              try {
                const params = new URLSearchParams({ site_id: site.siteId });
                const scans = await fetchJson(fetchImpl, `${flightBase}/api/aws/bag/list?${params}`, "S3 scan search");
                return (scans.scans || [])
                  .filter((scan) => scan.scanId.toLowerCase().includes(query.toLowerCase()))
                  .map((scan) => s3ScanFolder(site.siteId, scan));
              } catch {
                return [];
              }
            }));
            matches.push(...results.flat());
          }
          return matches.sort((a, b) => String(b.modifiedAt).localeCompare(String(a.modifiedAt)));
        }
        const segments = prefix.split("/");
        if (segments.length > 2 || !segments.every((segment) => SAFE_SEGMENT.test(segment))) {
          throw new Error("invalid S3 tree path");
        }
        const [siteId, scanId] = segments;
        const queryString = new URLSearchParams({ site_id: siteId });
        const body = await fetchJson(fetchImpl, `${flightBase}/api/aws/bag/list?${queryString}`, "S3 scan list");
        if (!scanId) {
          return (body.scans || [])
            .filter((scan) => !query || scan.scanId.toLowerCase().includes(query.toLowerCase()))
            .map((scan) => s3ScanFolder(siteId, scan))
            .sort((a, b) => String(b.modifiedAt).localeCompare(String(a.modifiedAt)));
        }
        const scan = (body.scans || []).find((entry) => entry.scanId === scanId);
        if (!scan) return [];
        const ingest = (scan.parts || []).filter((part) => ingestPart(part.part));
        const items = ingest
          .filter((part) => !query || part.part.toLowerCase().includes(query.toLowerCase()))
          .map((part) => s3PartItem(siteId, scanId, part))
          .sort((a, b) => {
            if (a.previewable !== b.previewable) return a.previewable ? -1 : 1;
            const cam = String(a.camera || "").localeCompare(String(b.camera || ""));
            return cam || a.name.localeCompare(b.name);
          });
        const unlabeled = items.filter((item) => item.sourceType === "video" && (!item.camera || item.camera === "video"));
        const movs = unlabeled.filter((item) => /\.mov$/i.test(item.name));
        const others = unlabeled.filter((item) => !/\.mov$/i.test(item.name));
        if (movs.length && others.length) {
          for (const item of movs) {
            item.camera = "thermal";
            item.detail = "thermal";
          }
        }
        return items;
      },
    },
    gcs: {
      label: "Google Cloud",
      async status() {
        try {
          await spawnCapture("gcloud", ["auth", "print-access-token"], { maxBytes: 128 });
          return { ready: true, detail: "gcloud authenticated" };
        } catch (error) {
          return { ready: false, detail: error.message.split("\n")[0] };
        }
      },
      async list({ prefix = "", query = "" } = {}) {
        const target = prefix || "gs://";
        if (!target.startsWith("gs://") || target.includes("..")) throw new Error("invalid GCS prefix");
        const { stdout } = await spawnCapture("gcloud", ["storage", "ls", target, "--format=json"]);
        const parsed = jsonOrError(stdout || "[]", "gcloud storage");
        const rows = Array.isArray(parsed) ? parsed : parsed.items || [];
        return rows
          .map((row) => {
            const id = row.url || row.storageUrl || row.name || "";
            const name = id.replace(/\/$/, "").split("/").pop();
            const folder = id.endsWith("/");
            return {
              provider: "gcs",
              id,
              name,
              kind: folder ? "folder" : "file",
              bytes: Number(row.size) || null,
              modifiedAt: row.updated || row.timeCreated || null,
              sourceType: folder ? "folder" : sourceType(name),
              camera: folder ? null : captureCamera(sourceType(name), id, name),
              previewable: !folder && isImportableName(name),
            };
          })
          .filter((item) => item.kind === "folder" || item.previewable)
          .filter((item) => !query || item.name.toLowerCase().includes(query.toLowerCase()));
      },
    },
  };

  async function statuses() {
    return Promise.all(
      Object.entries(providers).map(async ([id, provider]) => ({
        id,
        label: provider.label,
        ...(await provider.status()),
      }))
    );
  }

  async function list(providerId, options) {
    const provider = providers[providerId];
    if (!provider) throw new Error("unknown source provider");
    return provider.list(options);
  }

  async function content(providerId, id, range) {
    if (providerId === "local" || providerId === "gdrive" || providerId === "project") {
      const root = providerId === "project" ? siteDir : providerId === "local" ? localRoot : driveRoot;
      const full = safeRelative(root, id);
      if (!fs.existsSync(full) || !fs.statSync(full).isFile() || !isImportableName(full)) {
        throw new Error("capture source not found");
      }
      return { kind: "file", path: full, size: fs.statSync(full).size };
    }
    if (providerId === "s3") {
      const signed = await s3Presigned(id);
      const headers = range ? { Range: range } : {};
      const response = await fetchImpl(signed.url, { headers, redirect: "follow" });
      return { kind: "response", response };
    }
    throw new Error("provider must be cached before preview");
  }

  async function importSource({ provider: providerId, id, name, camera, localToken, groupId, groupKind, role, roleSource } = {}) {
    fs.mkdirSync(inputDir, { recursive: true });
    const destinationName = cleanDestinationName(name || path.basename(id || "scan.mcap"), camera);
    const destination = path.join(inputDir, destinationName);
    const temporary = `${destination}.part`;
    let bytes = 0;

    try {
      if (localToken) {
        const authorization = localAuthorizations.get(localToken);
        localAuthorizations.delete(localToken);
        if (!authorization || authorization.expiresAt < Date.now()) throw new Error("local file authorization expired");
        const full = authorization.path;
        fs.copyFileSync(full, temporary);
        bytes = fs.statSync(temporary).size;
        providerId = "local";
        id = full;
      } else if (providerId === "local" || providerId === "gdrive") {
        const root = providerId === "local" ? localRoot : driveRoot;
        const full = safeRelative(root, id);
        if (!fs.existsSync(full) || !fs.statSync(full).isFile() || !isImportableName(full)) {
          throw new Error("capture source not found");
        }
        fs.copyFileSync(full, temporary);
        bytes = fs.statSync(temporary).size;
      } else if (providerId === "s3") {
        const signed = await s3Presigned(id);
        // Listing and presign calls stay short-lived, but the object download
        // may be a multi-gigabyte bag. Give that stream its own deadline so a
        // small broker timeout cannot abandon a healthy import mid-copy.
        const signal = AbortSignal.timeout(s3DownloadTimeoutMs);
        bytes = await copyResponseToFile(
          await fetchImpl(signed.url, { redirect: "follow", signal }),
          temporary
        );
      } else if (providerId === "gcs") {
        if (!String(id).startsWith("gs://") || String(id).includes("..") || !isImportableName(id)) {
          throw new Error("invalid GCS capture id");
        }
        await spawnCapture("gcloud", ["storage", "cp", id, temporary], { maxBytes: 1024 * 1024 });
        bytes = fs.statSync(temporary).size;
      } else {
        throw new Error("unknown source provider");
      }

      fs.renameSync(temporary, destination);
      const resolvedRole = role || camera || captureCamera(sourceType(destinationName), id, destinationName);
      const provenance = {
        version: 2,
        provider: providerId,
        sourceId: id,
        importedAt: new Date().toISOString(),
        bytes,
        // `camera` kept equal to `role` so version-1 readers keep working.
        camera: resolvedRole,
        role: resolvedRole,
        roleSource: roleSource || (role ? "explicit" : "filename"),
        groupId: groupId || null,
        groupKind: groupKind || null,
        relativePath: path.relative(siteDir, destination).split(path.sep).join("/"),
      };
      fs.writeFileSync(`${destination}.source.json`, JSON.stringify(provenance, null, 2) + "\n");
      return provenance;
    } catch (error) {
      fs.rmSync(temporary, { force: true });
      if (providerId === "s3" && (error?.name === "TimeoutError" || error?.name === "AbortError")) {
        throw new Error(`S3 download timed out after ${Math.ceil(s3DownloadTimeoutMs / 60000)} minutes; partial import removed`);
      }
      throw error;
    }
  }

  async function uploadSource(name, readable) {
    fs.mkdirSync(inputDir, { recursive: true });
    const destinationName = cleanDestinationName(name);
    const destination = path.join(inputDir, destinationName);
    const temporary = `${destination}.part`;
    try {
      await pipeline(readable, fs.createWriteStream(temporary));
      const bytes = fs.statSync(temporary).size;
      if (!bytes) throw new Error("uploaded MCAP is empty");
      fs.renameSync(temporary, destination);
      const uploadRole = captureCamera(sourceType(destinationName), name, destinationName);
      const provenance = {
        version: 2,
        provider: "local",
        sourceId: `browser-upload:${destinationName}`,
        importedAt: new Date().toISOString(),
        bytes,
        camera: uploadRole,
        role: uploadRole,
        roleSource: "filename",
        groupId: null,
        groupKind: null,
        relativePath: path.relative(siteDir, destination).split(path.sep).join("/"),
      };
      fs.writeFileSync(`${destination}.source.json`, JSON.stringify(provenance, null, 2) + "\n");
      return provenance;
    } catch (error) {
      fs.rmSync(temporary, { force: true });
      throw error;
    }
  }

  async function relatedGroup(providerId, id) {
    if (!id) return { items: [], group: null };

    if (providerId === "local" || providerId === "gdrive") {
      const root = providerId === "local" ? localRoot : driveRoot;
      const full = safeRelative(root, id);
      if (!fs.existsSync(full) || !fs.statSync(full).isFile()) return { items: [], group: null };
      const selected = lightItem(root, full, providerId);
      const day = findCaptureDay(full);
      if (day) {
        const listed = listDayMedia(day).map((media) => lightItem(root, media, providerId));
        const folder = selected.id.includes("/") ? selected.id.slice(0, selected.id.lastIndexOf("/")) : "";
        for (const item of listed) {
          const itemFolder = item.id.includes("/") ? item.id.slice(0, item.id.lastIndexOf("/")) : "";
          if (itemFolder !== folder) continue;
          try {
            item.modifiedAt = fs.statSync(path.join(root, item.id)).mtime.toISOString();
          } catch {
            /* Drive placeholders can fail; name grouping still works */
          }
        }
        if (selected.modifiedAt == null) {
          const match = listed.find((item) => item.id === selected.id);
          if (match?.modifiedAt) selected.modifiedAt = match.modifiedAt;
        }
        const { related: members, group } = relatedListingGroup(listed, selected);
        return { items: [selected, ...members], group: groupSummary(group) };
      }
      // No capture-day markers: the listing is exactly the selection's
      // folder, so canonical scan files (scan.bag + thermal.bin …) may make
      // it a container group — pass the folder's name.
      const prefix = id.includes("/") ? id.slice(0, id.lastIndexOf("/")) : "";
      const listed = await list(providerId, { prefix });
      const rootDirName = path.basename(prefix || root);
      const { related: members, group } = relatedListingGroup(listed, selected, { rootDirName });
      return { items: [selected, ...members], group: groupSummary(group) };
    }

    if (providerId === "s3") {
      const { siteId, scanId } = parseS3Id(id);
      const listed = await list("s3", { prefix: `${siteId}/${scanId}` });
      const selected = listed.find((item) => item.id === id);
      // An S3 scan folder IS one take: the part vocabulary gives explicit roles.
      const entries = listed
        .filter((item) => item.previewable)
        .map((item) => ({
          id: item.id,
          name: item.name,
          kind: "file",
          bytes: item.bytes,
          modifiedAt: item.modifiedAt,
          startMs: null,
          explicitRole: s3PartRole(item.name),
          presetRole: item.camera === "srt" || item.sourceType === "metadata" ? "srt" : item.camera,
        }));
      const scanTs = Date.parse(selected?.modifiedAt || "");
      const [group] = groupEntries(entries, {
        container: { kind: "s3-scan", site: siteId, startMs: Number.isFinite(scanTs) ? scanTs : null },
      });
      const roleById = new Map((group?.members || []).map((member) => [member.id, member]));
      const decorate = (item) => {
        const member = roleById.get(item.id);
        return member ? { ...item, camera: member.role === "thermal-bin" ? item.camera : member.role, roleSource: member.roleSource } : item;
      };
      const siblings = listed.filter((item) => item.previewable && item.id !== id).map(decorate);
      const items = selected ? [decorate(selected), ...siblings] : siblings;
      return { items, group: groupSummary(group) };
    }

    if (providerId === "gcs") {
      const prefix = id.includes("/") ? id.slice(0, id.lastIndexOf("/") + 1) : id;
      const listed = await list("gcs", { prefix }).catch(() => []);
      const selected = listed.find((item) => item.id === id);
      if (!selected) return { items: [], group: null };
      const { related: members, group } = relatedListingGroup(listed, selected);
      return { items: [selected, ...members], group: groupSummary(group) };
    }

    return { items: [], group: null };
  }

  async function related(providerId, id) {
    return (await relatedGroup(providerId, id)).items;
  }

  async function groupForSource(providerId, id) {
    if (providerId !== "local" && providerId !== "gdrive") return null;
    const root = providerId === "local" ? localRoot : driveRoot;
    const full = safeRelative(root, id);
    if (!fs.existsSync(full)) return null;
    const day = findCaptureDay(full);
    if (!day) return null;
    const clips = await discoverClips(day, { probe: async () => ({ duration: null, creationTime: null }) });
    const groups = groupClips(clips);
    const group = groups.find((entry) =>
      entry.members.some((clip) => clip.video === full || clip.srt === full)
    );
    if (!group) return null;
    return { dayDir: day, group, take: takeRecord(day, group) };
  }

  async function takeFor(providerId, id) {
    if (providerId !== "local" && providerId !== "gdrive") return null;
    const root = providerId === "local" ? localRoot : driveRoot;
    const full = safeRelative(root, id);
    if (!fs.existsSync(full)) return null;
    return takeForFile(full);
  }

  async function renameTakeArea(providerId, id, area) {
    const found = await groupForSource(providerId, id);
    if (!found) throw new Error("capture day not found — pick a local or Drive take");
    const placed = await applyTakeArea(found.dayDir, found.group, area, {
      catalogRoot: defaultCatalogRoot(driveRoot),
    });
    return { ...takeRecord(found.dayDir, found.group), ...placed };
  }

  return {
    statuses,
    list,
    content,
    related,
    relatedGroup,
    takeFor,
    renameTakeArea,
    importSource,
    uploadSource,
    authorizeLocalPath,
    roots: { local: localRoot, gdrive: driveRoot },
  };
}

export { IMPORTABLE_EXT, MCAP_EXT, SRT_EXT, VIDEO_EXT, safeRelative, sourceType };
