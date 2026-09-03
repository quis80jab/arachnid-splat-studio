#!/usr/bin/env node
/**
 * ARACHNID Splat Studio — local shell server.
 * UI + artifact host + dispatch (mac local runners | 2080/L4 via SSH+rsync).
 * Viewer fence: stripped viewer + THERMAL only — not arachnid-flight / FLOW.
 */
import { migrateParams } from "./lib/param-migrations.mjs";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import {
  ARTIFACT_BINDINGS,
  resolveBindings,
  runNodeJob,
  emitLichtfeldConfig,
} from "./lib/runners.mjs";
import { buildOutputRecord, buildSiteOutput } from "./lib/output.mjs";
import { createSourceRegistry } from "./lib/sources.mjs";
import {
  authorizeModelPath,
  cachedProbe,
  consumeModelToken,
  copyIntoRegistry,
  importModel,
  listModels,
  modelRoots,
  probeModel,
  readRegistry,
  resolveModelId,
  segmentRuntime,
  storeProbe,
} from "./lib/models.mjs";
import { encodeFrameForWire, fileSource, firstFrames, indexBag } from "./lib/rosbag.mjs";
import { fetchOsmTile, reverseGeocodeArea } from "./lib/geo.mjs";
import { buildGeoTrack, resolveTilesKey } from "./lib/geo-track.mjs";
import {
  defaultAppDir,
  listPipelines,
  readPipeline,
  readRecent,
  slugPipelineName,
  touchRecent,
  writePipeline,
} from "./lib/pipelines.mjs";
import { posesSiteCandidates } from "./lib/poses-sites.mjs";
import { clearOutputs, clearPlan } from "./lib/clear-outputs.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;
const PUBLIC = path.join(ROOT, "public");
const THREE_ROOT = path.join(ROOT, "node_modules", "three");
const TILES_ROOT = path.join(ROOT, "node_modules", "3d-tiles-renderer");
const DEFAULT_GRAPH = path.join(ROOT, "graph", "default-graph.json");
const TARGETS = path.join(ROOT, "dispatch", "targets.json");
const JOBDIR = process.env.SPLAT_STUDIO_JOB_DIR
  ? path.resolve(process.env.SPLAT_STUDIO_JOB_DIR)
  : path.join(ROOT, "jobs");
const PORT = Number(process.env.SPLAT_STUDIO_PORT || 8787);
const SITE = process.env.SPLAT_STUDIO_SITE
  ? path.resolve(process.env.SPLAT_STUDIO_SITE)
  : path.join(ROOT, "..", "samples");
// Pipelines the user named: per site, plus an app-wide library that outlives
// any one capture. `recent.json` lives beside the library so the FILE menu's
// history spans sites.
const APP_DIR = defaultAppDir();
const pipelineRoots = () => ({ siteDir: SITE, appDir: APP_DIR });

fs.mkdirSync(JOBDIR, { recursive: true });

const jobs = new Map();
const sources = createSourceRegistry({ siteDir: SITE });

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, "utf8"));
}

function projectGraphPath() {
  return path.join(SITE, "studio-graph.json");
}

function readGraph() {
  const defaults = readJson(DEFAULT_GRAPH);
  const saved = projectGraphPath();
  if (!fs.existsSync(saved)) return defaults;
  const current = readJson(saved);
  const submitted = new Map((current.nodes || []).map((node) => [node?.id, node]));
  const nodes = defaults.nodes.map((base) => {
    const edit = submitted.get(base.id) || {};
    const where = base.whereOptions?.includes(edit.where) ? edit.where : base.where;
    const position =
      Number.isFinite(edit.position?.x) && Number.isFinite(edit.position?.y)
        ? { x: edit.position.x, y: edit.position.y }
        : base.position;
    return {
      ...base,
      label: typeof edit.label === "string" && edit.label.trim() ? edit.label.trim() : base.label,
      where,
      params:
        edit.params && typeof edit.params === "object" && !Array.isArray(edit.params)
          ? { ...base.params, ...migrateParams(base.id, edit.params) }
          : base.params,
      ...(position ? { position } : {}),
    };
  });
  return {
    ...defaults,
    ...current,
    nodes,
    edges: Array.isArray(current.edges) ? current.edges : defaults.edges,
    inputs: current.inputs || [],
  };
}

const GROUP_ID = /^(tk|cb)_[0-9a-f]{6,40}$/;
const POSE_SOURCES = new Set(["srt", "reconstruction", "both"]);
const COMBINE_VERDICTS = new Set(["empty", "single", "same-take", "overlapping", "no-overlap", "unverified"]);

/**
 * The COMBINE tray's record of what a user deliberately welded together, and
 * whether they overrode a NO OVERLAP verdict to do it. Persisted verbatim in
 * shape but never trusted in content — every field is coerced here.
 */
function sanitizeCombine(input) {
  if (!input || typeof input !== "object" || Array.isArray(input)) return null;
  const str = (value, max = 400) => (value == null ? null : String(value).slice(0, max));
  const num = (value) => (Number.isFinite(Number(value)) ? Number(value) : null);
  return {
    version: 1,
    groupId: GROUP_ID.test(input.groupId || "") ? input.groupId : null,
    poseSource: POSE_SOURCES.has(input.poseSource) ? input.poseSource : "srt",
    reconstruction: str(input.reconstruction),
    verdict: COMBINE_VERDICTS.has(input.verdict) ? input.verdict : "empty",
    verdictDetail: str(input.verdictDetail),
    verdictEvidence: Array.isArray(input.verdictEvidence)
      ? input.verdictEvidence.slice(0, 8).map((entry) => str(entry, 120))
      : [],
    forced: Boolean(input.forced),
    forcedAt: str(input.forcedAt, 40),
    slots: Array.isArray(input.slots)
      ? input.slots.slice(0, 8).map((slot) => ({
          slot: str(slot?.slot, 16),
          name: str(slot?.name, 200),
          provider: str(slot?.provider, 24),
          sourceId: str(slot?.sourceId, 600),
          relativePath: str(slot?.relativePath, 400),
          role: str(slot?.role, 24),
          roleSource: str(slot?.roleSource, 24),
          originGroupId: GROUP_ID.test(slot?.originGroupId || "") ? slot.originGroupId : null,
          startMs: num(slot?.startMs),
          endMs: num(slot?.endMs),
          timeSource: str(slot?.timeSource, 32),
          detail: slot?.detail && typeof slot.detail === "object" && !Array.isArray(slot.detail)
            ? {
                width: num(slot.detail.width),
                height: num(slot.detail.height),
                durationS: num(slot.detail.durationS),
                cues: num(slot.detail.cues),
                recordedAt: str(slot.detail.recordedAt, 40),
              }
            : null,
        }))
      : [],
  };
}

/**
 * Coerce a submitted graph into the shape the app runs. Node ids, where
 * targets and params come from the defaults; only positions, labels, params,
 * edges between known nodes, imported inputs and the COMBINE record survive
 * from the caller. Shared by the project graph and by named pipeline files so
 * a hand-edited pipeline cannot introduce a node the runners do not know.
 */
function normalizeGraph(input) {
  const defaults = readJson(DEFAULT_GRAPH);
  if (!input || !Array.isArray(input.nodes) || !Array.isArray(input.edges)) {
    throw new Error("graph requires nodes[] and edges[]");
  }

  const submitted = new Map(input.nodes.map((node) => [node?.id, node]));
  const allowedIds = new Set(defaults.nodes.map((node) => node.id));
  const nodes = defaults.nodes.map((base) => {
    const edit = submitted.get(base.id) || {};
    const where = base.whereOptions?.includes(edit.where) ? edit.where : base.where;
    const position =
      Number.isFinite(edit.position?.x) && Number.isFinite(edit.position?.y)
        ? { x: edit.position.x, y: edit.position.y }
        : base.position;
    return {
      ...base,
      label: typeof edit.label === "string" && edit.label.trim() ? edit.label.trim() : base.label,
      where,
      params:
        edit.params && typeof edit.params === "object" && !Array.isArray(edit.params)
          ? { ...base.params, ...migrateParams(base.id, edit.params) }
          : base.params,
      ...(position ? { position } : {}),
    };
  });

  const seen = new Set();
  const edges = input.edges
    .filter(
      (edge) =>
        Array.isArray(edge) &&
        edge.length === 2 &&
        allowedIds.has(edge[0]) &&
        allowedIds.has(edge[1]) &&
        edge[0] !== edge[1]
    )
    .filter((edge) => {
      const key = `${edge[0]}\0${edge[1]}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });

  const inputs = Array.isArray(input.inputs)
    ? input.inputs.slice(0, 100).map((entry) => ({
        relativePath: String(entry?.relativePath || "").replace(/^\/+/, ""),
        provider: String(entry?.provider || ""),
        sourceId: String(entry?.sourceId || ""),
        importedAt: String(entry?.importedAt || ""),
        bytes: Number(entry?.bytes) || 0,
        camera: String(entry?.camera || ""),
        role: String(entry?.role || entry?.camera || ""),
        roleSource: String(entry?.roleSource || ""),
        // `tk_` is a take the grouping engine found; `cb_` is an assembly the
        // user built in the COMBINE tray. Both are real bindings.
        groupId: GROUP_ID.test(entry?.groupId || "") ? entry.groupId : null,
        originGroupId: GROUP_ID.test(entry?.originGroupId || "") ? entry.originGroupId : null,
        groupKind: String(entry?.groupKind || "").slice(0, 32) || null,
        combineSlot: String(entry?.combineSlot || "").slice(0, 16) || null,
        boundNode: allowedIds.has(entry?.boundNode) ? entry.boundNode : "video-ingest",
      })).filter((entry) => entry.relativePath.startsWith("inputs/") && !entry.relativePath.includes(".."))
    : [];
  const graph = { ...defaults, version: Math.max(1, Number(defaults.version) || 1), nodes, edges, inputs };
  const combine = sanitizeCombine(input.combine);
  if (combine) graph.combine = combine;
  return graph;
}

function saveGraph(input) {
  const graph = normalizeGraph(input);
  fs.mkdirSync(SITE, { recursive: true });
  const destination = projectGraphPath();
  const temporary = `${destination}.tmp`;
  fs.writeFileSync(temporary, JSON.stringify(graph, null, 2) + "\n");
  fs.renameSync(temporary, destination);
  return graph;
}

function mime(p) {
  const ext = path.extname(p).toLowerCase();
  return (
    {
      ".html": "text/html; charset=utf-8",
      ".js": "text/javascript; charset=utf-8",
      ".css": "text/css; charset=utf-8",
      ".json": "application/json; charset=utf-8",
      ".mcap": "application/octet-stream",
      ".ply": "application/octet-stream",
      ".spz": "application/octet-stream",
      ".sog": "application/octet-stream",
      ".png": "image/png",
      ".jpg": "image/jpeg",
      ".wasm": "application/wasm",
      ".mov": "video/quicktime",
      ".mp4": "video/mp4",
      ".m4v": "video/x-m4v",
      ".webm": "video/webm",
      ".srt": "application/x-subrip",
      ".txt": "text/plain; charset=utf-8",
      ".log": "text/plain; charset=utf-8",
    }[ext] || "application/octet-stream"
  );
}

function send(res, code, body, type = "application/json; charset=utf-8") {
  const buf = typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body, null, 2);
  res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(buf);
}

function safeJoin(root, rel) {
  const base = path.resolve(root);
  const full = path.resolve(base, rel.replace(/^\/+/, ""));
  const fromBase = path.relative(base, full);
  if (fromBase.startsWith("..") || path.isAbsolute(fromBase)) return null;
  return full;
}

function listArtifacts(siteDir) {
  const out = [];
  if (!fs.existsSync(siteDir)) return out;
  const walk = (dir, prefix = "") => {
    for (const name of fs.readdirSync(dir)) {
      if (name.startsWith(".")) continue;
      const full = path.join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      const st = fs.statSync(full);
      if (st.isDirectory()) walk(full, rel);
      else if (/\.(ply|spz|sog|png|json|bin|licht|txt|log|mcap|mov|mp4|m4v|webm|srt)$/i.test(name)) {
        out.push({ path: rel, bytes: st.size, mtime: st.mtime.toISOString() });
      }
    }
  };
  walk(siteDir);
  return out;
}

function deriveNodeState(graph, siteDir) {
  const done = new Set();
  if (fs.existsSync(siteDir)) {
    for (const name of fs.readdirSync(siteDir)) {
      const m = /^\.(.+)\.done$/.exec(name);
      if (m) done.add(m[1]);
    }
  }
  const arts = listArtifacts(siteDir);
  const has = (re) => arts.some((a) => re.test(a.path));
  return graph.nodes.map((n) => {
    let status = "idle";
    const aliases = [n.run, n.id, n.id === "video-ingest" ? "frames" : null, n.id === "poses" ? "colmap" : null, n.id === "georef" ? "geo" : null].filter(Boolean);
    if (aliases.some((a) => done.has(a))) status = "done";
    else if (n.id === "viewer" && (has(/\.ply$/i) || has(/\.spz$/i))) status = "ready";
    else if (n.id === "train" && has(/train\/.*\.ply$|splat.*\.ply$/i)) status = "done";

    // Live job state is the only source of "running" and "failed": the UI
    // blinks orange off this, so it has to be a job record, never a guess.
    // The newest job for the stage wins — a rerun that succeeds clears the
    // red from the one before it.
    const latest = [...jobs.values()]
      .filter((j) => j.nodeId === n.id)
      .sort((a, b) => String(a.createdAt).localeCompare(String(b.createdAt)))
      .at(-1);
    if (latest && /running|queued/.test(latest.status)) status = "running";
    else if (latest?.status === "failed" && status !== "done") status = "failed";

    const bindings = resolveBindings(siteDir, n.id);
    return {
      id: n.id,
      status,
      where: n.where,
      gate: n.gate,
      doneFlag: n.run ? `.${n.run}.done` : null,
      bindings,
    };
  });
}

async function readBody(req) {
  const chunks = [];
  let bytes = 0;
  for await (const c of req) {
    bytes += c.length;
    if (bytes > 1024 * 1024) throw new Error("request body too large");
    chunks.push(c);
  }
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

function sendFileRange(req, res, filePath, size) {
  const range = req.headers.range;
  if (!range) {
    res.writeHead(200, {
      "Content-Type": mime(filePath),
      "Content-Length": size,
      "Accept-Ranges": "bytes",
      "Cache-Control": "no-store",
    });
    fs.createReadStream(filePath).pipe(res);
    return;
  }
  const match = /^bytes=(\d*)-(\d*)$/.exec(range);
  if (!match) return send(res, 416, { error: "invalid byte range" });
  const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2] || 0));
  const end = match[2] && match[1] ? Math.min(size - 1, Number(match[2])) : size - 1;
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start > end || start >= size) {
    return send(res, 416, { error: "range outside file" });
  }
  res.writeHead(206, {
    "Content-Type": mime(filePath),
    "Content-Length": end - start + 1,
    "Content-Range": `bytes ${start}-${end}/${size}`,
    "Accept-Ranges": "bytes",
    "Cache-Control": "no-store",
  });
  fs.createReadStream(filePath, { start, end }).pipe(res);
}

/**
 * A random-access byte source for a `.bag` behind ANY provider.
 *
 * File-backed providers open the file. A remote provider is served through
 * the source registry's own ranged reads — the bag index is a few kilobytes
 * off the file tail, so a 700 MB capture is listed without pulling it down.
 * A provider that cannot do ranges refuses by name rather than downloading.
 */
async function bagSourceFor(providerId, id) {
  if (!/\.bag$/i.test(id)) throw new Error("not a .bag capture");
  const probe = await sources.content(providerId, id, "bytes=0-0");
  if (probe.kind === "file") return fileSource(probe.path);

  const total = /\/(\d+)$/.exec(probe.response.headers.get("content-range") || "");
  if (probe.response.status !== 206 || !total) {
    throw new Error(`${providerId} did not honour a byte range — import the bag to the project first`);
  }
  const size = Number(total[1]);
  return {
    size,
    label: `${providerId}:${id}`,
    async read(offset, length) {
      if (length <= 0) return Buffer.alloc(0);
      const end = Math.min(size - 1, offset + length - 1);
      const ranged = await sources.content(providerId, id, `bytes=${offset}-${end}`);
      if (ranged.kind === "file") throw new Error("provider changed shape mid-read");
      return Buffer.from(await ranged.response.arrayBuffer());
    },
    close() {},
  };
}

function resolveWhere(where, targets) {
  // mac→2080: default to remote half for "Run"; UI can force mac for probes via where=mac
  const key = where.includes("→") ? where.split("→").pop() : where;
  const t = targets.targets[key] || targets.targets.mac;
  if (key === "2080" && process.env.SPLAT_STUDIO_2080_HOST) {
    return { ...t, host: process.env.SPLAT_STUDIO_2080_HOST };
  }
  if (key === "l4" && process.env.SPLAT_STUDIO_L4_HOST) {
    return { ...t, host: process.env.SPLAT_STUDIO_L4_HOST };
  }
  if (key === "hostinger" && process.env.SPLAT_STUDIO_HOSTINGER_HOST) {
    return { ...t, host: process.env.SPLAT_STUDIO_HOSTINGER_HOST };
  }
  return t;
}

/**
 * A job's identity beside its log. Without this the jobs directory is a pile
 * of anonymous `<id>.log` files: nothing on disk says which node produced one,
 * so a log outlives the process that could explain it. The OUTPUT surface
 * reads these back to attribute a log to a stage.
 */
function writeJobRecord(job) {
  const record = {
    id: job.id,
    nodeId: job.nodeId,
    run: job.run || null,
    where: job.where,
    target: job.target,
    site: job.site,
    status: job.status,
    createdAt: job.createdAt,
    finishedAt: job.finishedAt || null,
    error: job.error || null,
  };
  try {
    fs.writeFileSync(path.join(JOBDIR, `${job.id}.json`), JSON.stringify(record, null, 2) + "\n");
  } catch {
    /* a job record is evidence, never a precondition for the run */
  }
}

function appendJobLog(job, line) {
  job.log.push(line);
  if (job.log.length > 2000) job.log.splice(0, job.log.length - 2000);
  fs.appendFileSync(job.logFile, line + "\n");
}

async function executeJob(job, graphNode) {
  job.status = "running";
  const targets = readJson(TARGETS);
  const target = resolveWhere(job.where, targets);
  job.target = { id: target.id, kind: target.kind, host: target.host || null };
  writeJobRecord(job);
  try {
    const result = await runNodeJob({
      nodeId: job.nodeId,
      run: graphNode?.run,
      where: job.where,
      target,
      siteDir: job.site,
      siteName: path.basename(job.site),
      params: job.params,
      onLog: (line) => appendJobLog(job, line),
    });
    job.result = result;
    job.status = "complete";
    appendJobLog(job, `complete ${JSON.stringify(result)}`);
  } catch (err) {
    job.status = "failed";
    job.error = String(err?.message || err);
    appendJobLog(job, `FAILED ${job.error}`);
    if (err.stderr) appendJobLog(job, err.stderr.slice(-2000));
  }
  job.finishedAt = new Date().toISOString();
  writeJobRecord(job);
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const { pathname } = url;

  try {
    if (pathname === "/api/health") {
      const address = server.address();
      return send(res, 200, {
        ok: true,
        site: SITE,
        port: typeof address === "object" && address ? address.port : PORT,
        bindings: Object.keys(ARTIFACT_BINDINGS),
        dryRun: process.env.SPLAT_STUDIO_DRY_RUN === "1",
      });
    }

    // ---------------------------------------------------------------------
    // Named pipelines. A pipeline file is the same JSON as the site's
    // studio-graph.json; opening one goes back through PUT /api/graph, so the
    // param migrations and node normalisation run exactly once, in one place.
    // ---------------------------------------------------------------------
    if (pathname === "/api/pipelines" && req.method === "GET") {
      return send(res, 200, {
        site: SITE,
        appDir: APP_DIR,
        pipelines: listPipelines(pipelineRoots()),
        recent: readRecent(APP_DIR),
      });
    }

    const pipelineMatch = /^\/api\/pipelines\/([^/]+)\/([^/]+)$/.exec(pathname);
    if (pipelineMatch) {
      const scope = decodeURIComponent(pipelineMatch[1]);
      const name = decodeURIComponent(pipelineMatch[2]);
      try {
        if (req.method === "GET") {
          const graph = readPipeline(scope, name, pipelineRoots());
          const recent = touchRecent(APP_DIR, { site: SITE, scope, name: slugPipelineName(name) });
          return send(res, 200, { scope, name: slugPipelineName(name), graph, recent });
        }
        if (req.method === "PUT") {
          const graph = normalizeGraph(await readBody(req));
          const record = writePipeline(scope, name, graph, pipelineRoots());
          record.recent = touchRecent(APP_DIR, { site: SITE, scope, name: record.name });
          return send(res, 200, record);
        }
        return send(res, 405, { error: `${req.method} not allowed on a pipeline` });
      } catch (error) {
        return send(res, /no pipeline named/.test(error.message) ? 404 : 400, { error: error.message });
      }
    }

    if (pathname === "/api/recent") {
      if (req.method === "GET") return send(res, 200, { recent: readRecent(APP_DIR) });
      if (req.method === "POST") {
        const body = await readBody(req);
        try {
          const scope = String(body.scope || "");
          const name = slugPipelineName(body.name);
          // Only a pipeline that exists gets into the history; a typo should
          // not leave a dead row in the FILE menu forever.
          readPipeline(scope, name, pipelineRoots());
          return send(res, 200, { recent: touchRecent(APP_DIR, { site: SITE, scope, name }) });
        } catch (error) {
          return send(res, 400, { error: error.message });
        }
      }
      return send(res, 405, { error: `${req.method} not allowed on recent` });
    }

    if (pathname === "/api/graph") {
      // NEW starts from the pristine graph the app ships, not from whatever
      // this site has drifted to.
      if (req.method === "GET" && url.searchParams.get("defaults") === "1") {
        const defaults = readJson(DEFAULT_GRAPH);
        defaults.site = SITE;
        defaults.bindings = ARTIFACT_BINDINGS;
        return send(res, 200, defaults);
      }
      if (req.method === "PUT") {
        const graph = saveGraph(await readBody(req));
        graph.site = SITE;
        graph.bindings = ARTIFACT_BINDINGS;
        return send(res, 200, graph);
      }
      const graph = readGraph();
      graph.site = SITE;
      graph.bindings = ARTIFACT_BINDINGS;
      return send(res, 200, graph);
    }

    if (pathname === "/api/targets") return send(res, 200, readJson(TARGETS));

    if (pathname === "/api/sources" && req.method === "GET") {
      return send(res, 200, { providers: await sources.statuses() });
    }

    const sourceItemsMatch = /^\/api\/sources\/([^/]+)\/items$/.exec(pathname);
    if (sourceItemsMatch && req.method === "GET") {
      try {
        const items = await sources.list(sourceItemsMatch[1], {
          prefix: url.searchParams.get("prefix") || "",
          query: url.searchParams.get("q") || "",
        });
        return send(res, 200, { provider: sourceItemsMatch[1], items });
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    const sourceRelatedMatch = /^\/api\/sources\/([^/]+)\/related$/.exec(pathname);
    if (sourceRelatedMatch && req.method === "GET") {
      try {
        const provider = sourceRelatedMatch[1];
        const id = url.searchParams.get("id") || "";
        const { items, group } = await sources.relatedGroup(provider, id);
        const take = await sources.takeFor(provider, id).catch(() => null);
        return send(res, 200, { provider, items, take, group });
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/takes/area" && req.method === "POST") {
      try {
        const body = await readBody(req);
        return send(res, 200, await sources.renameTakeArea(body.provider, body.id, body.area));
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/geo/area" && req.method === "GET") {
      try {
        return send(res, 200, await reverseGeocodeArea(url.searchParams.get("lat"), url.searchParams.get("lon")));
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/geo/config" && req.method === "GET") {
      // The key is resolved server-side (env, then the iCloud secrets file) and
      // handed to the panel at runtime for GoogleCloudAuthPlugin. It is never
      // written into a file this repo tracks; `hasKey:false` is a supported
      // state and the panel degrades to graticule + OSM.
      const { key, source } = resolveTilesKey();
      const track = buildGeoTrack(SITE);
      return send(res, 200, {
        ok: true,
        hasKey: Boolean(key),
        key: key || null,
        keySource: source,
        keyEnv: "SPLAT_STUDIO_GOOGLE_TILES_KEY",
        tilesetUrl: key ? "https://tile.googleapis.com/v1/3dtiles/root.json" : null,
        attribution: "Google · Landsat / Copernicus",
        site: SITE,
        origin: track.origin,
        note: key ? null : "SPLAT_STUDIO_GOOGLE_TILES_KEY not set — photorealistic tiles are off",
      });
    }

    if (pathname === "/api/geo/track" && req.method === "GET") {
      return send(res, 200, buildGeoTrack(SITE));
    }

    const tileMatch = /^\/api\/geo\/tile\/(\d+)\/(\d+)\/(\d+)$/.exec(pathname);
    if (tileMatch && req.method === "GET") {
      try {
        const tile = await fetchOsmTile(tileMatch[1], tileMatch[2], tileMatch[3]);
        res.writeHead(200, {
          "Content-Type": tile.type,
          "Cache-Control": "public, max-age=86400",
        });
        res.end(tile.bytes);
        return;
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if ((pathname === "/api/bag/index" || pathname === "/api/bag/frames") && req.method === "GET") {
      let source = null;
      try {
        source = await bagSourceFor(url.searchParams.get("provider") || "", url.searchParams.get("id") || "");
        if (pathname === "/api/bag/index") return send(res, 200, await indexBag(source));
        const maxWidth = Math.max(32, Math.min(640, Number(url.searchParams.get("maxWidth")) || 320));
        const result = await firstFrames(source, { maxWidth });
        return send(res, 200, {
          ok: true,
          index: { ...result.index, connections: undefined, chunks: undefined },
          chunksRead: result.chunksRead,
          errors: result.errors,
          frames: result.frames.map(encodeFrameForWire),
        });
      } catch (error) {
        return send(res, 400, { error: error.message });
      } finally {
        source?.close?.();
      }
    }

    const sourceContentMatch = /^\/api\/sources\/([^/]+)\/content$/.exec(pathname);
    if (sourceContentMatch && req.method === "GET") {
      try {
        const source = await sources.content(
          sourceContentMatch[1],
          url.searchParams.get("id") || "",
          req.headers.range
        );
        if (source.kind === "file") return sendFileRange(req, res, source.path, source.size);
        const upstream = source.response;
        if (!upstream.ok || !upstream.body) {
          return send(res, upstream.status || 502, { error: `source read failed: HTTP ${upstream.status}` });
        }
        const headers = {
          "Content-Type": upstream.headers.get("content-type") || "application/octet-stream",
          "Cache-Control": "no-store",
          "Accept-Ranges": upstream.headers.get("accept-ranges") || "bytes",
        };
        for (const header of ["content-length", "content-range"]) {
          const value = upstream.headers.get(header);
          if (value) headers[header] = value;
        }
        res.writeHead(upstream.status, headers);
        Readable.fromWeb(upstream.body).pipe(res);
        return;
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/sources/import" && req.method === "POST") {
      try {
        return send(res, 201, await sources.importSource(await readBody(req)));
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/sources/upload" && req.method === "POST") {
      try {
        const name = url.searchParams.get("name") || "";
        return send(res, 201, await sources.uploadSource(name, req));
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    // ── models ────────────────────────────────────────────────────────────
    // Enumeration is cheap and never spawns: a model shows its cached probe
    // or an unprobed state, never an invented card. POST /api/models/probe
    // is what actually loads a file, out of process.
    if (pathname === "/api/models" && req.method === "GET") {
      return send(res, 200, {
        roots: modelRoots({ siteDir: SITE }),
        models: listModels({ siteDir: SITE }),
        runtime: segmentRuntime(process.env),
      });
    }

    if (pathname === "/api/models/probe" && req.method === "POST") {
      try {
        const body = await readBody(req);
        const resolved = resolveModelId(body.id, { siteDir: SITE });
        const registry = readRegistry();
        const cached = body.force ? null : cachedProbe(registry, resolved);
        const probe = cached || (await probeModel(resolved.path));
        if (!cached) storeProbe(resolved, probe);
        return send(res, 200, { id: resolved.id, cached: Boolean(cached), probe });
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/models/import" && req.method === "POST") {
      try {
        const body = await readBody(req);
        if (body.token) {
          const full = consumeModelToken(body.token);
          return send(res, 201, await copyIntoRegistry(full, { sourceRoot: "picker" }));
        }
        return send(res, 201, await importModel({ id: body.id, siteDir: SITE }));
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    // Reconstruction trees the mcap-merge `reconstruction` param may name —
    // this site and its siblings, and only ones that actually carry a
    // sparse_geo model the assembler could read.
    if (pathname === "/api/sites/poses" && req.method === "GET") {
      return send(res, 200, { sites: posesSiteCandidates(SITE) });
    }

    // CLEAR OUTPUTS — re-do a stage. GET returns the plan so the UI can show
    // exactly what goes before anything goes; POST executes it. The plan is
    // re-derived from disk on POST, so a doctored body cannot widen the
    // delete beyond lib/clear-outputs.mjs's per-stage table.
    if (pathname === "/api/outputs/clear") {
      try {
        if (req.method === "GET") {
          const nodeId = url.searchParams.get("nodeId") || "";
          return send(res, 200, clearPlan(SITE, nodeId));
        }
        if (req.method === "POST") {
          const body = await readBody(req);
          const running = [...jobs.values()].some(
            (job) => job.nodeId === body.nodeId && /running|queued/.test(job.status)
          );
          if (running) {
            return send(res, 409, { error: `clear refused: a ${body.nodeId} job is still running` });
          }
          return send(res, 200, clearOutputs(SITE, body.nodeId));
        }
      } catch (error) {
        return send(res, 400, { error: error.message });
      }
    }

    if (pathname === "/api/state") {
      const graph = readGraph();
      return send(res, 200, {
        site: SITE,
        nodes: deriveNodeState(graph, SITE),
        artifacts: listArtifacts(SITE),
      });
    }

    // OUTPUT — what a stage actually produced, and whether its gate is met.
    // The whole site for the RUN REPORT; one node for the inspector's tab.
    if (pathname === "/api/output" && req.method === "GET") {
      const graph = readGraph();
      return send(res, 200, buildSiteOutput(SITE, graph, { jobDir: JOBDIR, jobs: [...jobs.values()] }));
    }

    const outputNodeMatch = /^\/api\/output\/([^/]+)$/.exec(pathname);
    if (outputNodeMatch && req.method === "GET") {
      const graph = readGraph();
      const node = graph.nodes.find((n) => n.id === decodeURIComponent(outputNodeMatch[1]));
      if (!node) return send(res, 404, { error: `unknown node ${outputNodeMatch[1]}` });
      const tailLines = Math.max(1, Math.min(500, Number(url.searchParams.get("tail")) || 80));
      return send(
        res,
        200,
        buildOutputRecord(SITE, node, { jobDir: JOBDIR, jobs: [...jobs.values()], tailLines })
      );
    }

    if (pathname === "/api/lichtfeld/config" && req.method === "POST") {
      const body = await readBody(req);
      const siteDir = body.site ? path.resolve(body.site) : SITE;
      const { cfgPath, cfg } = emitLichtfeldConfig(siteDir, body.params || {});
      return send(res, 200, { cfgPath, cfg });
    }

    if (pathname === "/api/dispatch/submit" && req.method === "POST") {
      const body = await readBody(req);
      const graph = readGraph();
      const graphNode = graph.nodes.find((n) => n.id === body.nodeId);
      if (!graphNode) return send(res, 400, { error: `unknown node ${body.nodeId}` });
      if (!graphNode.run && body.nodeId !== "viewer") {
        /* viewer has no run */
      }
      if (body.nodeId === "viewer") return send(res, 400, { error: "viewer node has no run action" });

      const where = body.where || graphNode.where || "mac";
      const targets = readJson(TARGETS);
      const target = resolveWhere(where, targets);
      const id = randomUUID().slice(0, 8);
      const logFile = path.join(JOBDIR, `${id}.log`);
      const job = {
        id,
        nodeId: body.nodeId,
        where,
        target: { id: target.id, kind: target.kind, host: target.host || null },
        site: body.site || SITE,
        params: { ...graphNode.params, ...(body.params || {}) },
        status: target.kind === "local" ? "queued-local" : "queued-remote",
        createdAt: new Date().toISOString(),
        log: [],
        logFile,
        note:
          target.kind === "remote" && !target.host
            ? `Remote host unset. Set SPLAT_STUDIO_${String(target.id).toUpperCase()}_HOST.`
            : null,
      };
      job.run = graphNode.run || null;
      fs.writeFileSync(logFile, "");
      jobs.set(id, job);
      writeJobRecord(job);

      if (target.kind === "remote" && !target.host) {
        job.status = "failed";
        job.error = job.note;
        appendJobLog(job, job.error);
        job.finishedAt = new Date().toISOString();
        writeJobRecord(job);
        return send(res, 409, job);
      }

      // Fire and forget — poll /api/dispatch/job/:id
      setImmediate(() => executeJob(job, graphNode));
      return send(res, 202, {
        id: job.id,
        nodeId: job.nodeId,
        where: job.where,
        target: job.target,
        status: job.status,
        createdAt: job.createdAt,
        logFile: `/api/dispatch/job/${id}/log`,
      });
    }

    if (pathname.match(/^\/api\/dispatch\/job\/[^/]+\/log$/)) {
      const id = pathname.split("/")[4];
      const job = jobs.get(id);
      if (!job) return send(res, 404, { error: "unknown job" });
      const text = fs.existsSync(job.logFile) ? fs.readFileSync(job.logFile, "utf8") : job.log.join("\n");
      return send(res, 200, text, "text/plain; charset=utf-8");
    }

    if (pathname.startsWith("/api/dispatch/job/")) {
      const id = pathname.slice("/api/dispatch/job/".length).replace(/\/$/, "");
      const job = jobs.get(id);
      if (!job) return send(res, 404, { error: "unknown job" });
      return send(res, 200, {
        id: job.id,
        nodeId: job.nodeId,
        where: job.where,
        target: job.target,
        status: job.status,
        createdAt: job.createdAt,
        finishedAt: job.finishedAt || null,
        error: job.error || null,
        result: job.result || null,
        logTail: job.log.slice(-80),
      });
    }

    if (pathname.startsWith("/artifacts/")) {
      const rel = pathname.slice("/artifacts/".length);
      const full = safeJoin(SITE, rel);
      if (!full || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        return send(res, 404, { error: "not found" });
      }
      res.writeHead(200, { "Content-Type": mime(full) });
      fs.createReadStream(full).pipe(res);
      return;
    }

    const vendorRoots = [
      ["/vendor/three/", THREE_ROOT],
      ["/vendor/3d-tiles-renderer/", TILES_ROOT],
    ];
    for (const [prefix, root] of vendorRoots) {
      if (!pathname.startsWith(prefix)) continue;
      const full = safeJoin(root, pathname.slice(prefix.length));
      if (!full || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        return send(res, 404, { error: "not found" });
      }
      res.writeHead(200, { "Content-Type": mime(full), "Cache-Control": "public, max-age=31536000" });
      fs.createReadStream(full).pipe(res);
      return;
    }

    let rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const full = safeJoin(PUBLIC, rel);
    if (!full || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      return send(res, 404, { error: "not found" });
    }
    // The shell's own modules carried no cache directive, so a browser applied
    // heuristic caching and kept serving the previous studio.js after an edit —
    // the app looked broken until a hard reload. Vendored libraries above are
    // still cached for a year; these files are the ones that change.
    res.writeHead(200, { "Content-Type": mime(full), "Cache-Control": "no-cache" });
    fs.createReadStream(full).pipe(res);
  } catch (err) {
    send(res, 500, { error: String(err?.message || err) });
  }
});

export const ready = new Promise((resolve, reject) => {
  server.once("error", reject);
  server.listen(PORT, "127.0.0.1", () => {
    const address = server.address();
    const port = typeof address === "object" && address ? address.port : PORT;
    const url = `http://127.0.0.1:${port}`;
    console.log(`Splat Studio  ${url}`);
    console.log(`Site dir      ${SITE}`);
    console.log(`Dispatch      mac runners | 2080/l4/hostinger SSH+rsync when host set`);
    console.log(`LichtFeld     LICHTFELD_BIN=${process.env.LICHTFELD_BIN || "lichtfeld-studio"}`);
    resolve({ port, url, site: SITE });
  });
});

export const authorizeLocalSource = (selectedPath) => sources.authorizeLocalPath(selectedPath);
export const authorizeModelFile = (selectedPath) => authorizeModelPath(selectedPath);
export { server };
