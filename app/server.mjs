#!/usr/bin/env node
/**
 * ARACHNID Splat Studio — local shell server.
 * UI + artifact host + dispatch (mac local runners | 2080/L4 via SSH+rsync).
 * Viewer fence: stripped viewer + THERMAL only — not arachnid-flight / FLOW.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import {
  ARTIFACT_BINDINGS,
  resolveBindings,
  runNodeJob,
  emitLichtfeldConfig,
} from "./lib/runners.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;
const PUBLIC = path.join(ROOT, "public");
const GRAPH = path.join(ROOT, "graph", "default-graph.json");
const TARGETS = path.join(ROOT, "dispatch", "targets.json");
const JOBDIR = path.join(ROOT, "jobs");
const PORT = Number(process.env.SPLAT_STUDIO_PORT || 8787);
const SITE = process.env.SPLAT_STUDIO_SITE
  ? path.resolve(process.env.SPLAT_STUDIO_SITE)
  : path.join(ROOT, "..", "samples");

fs.mkdirSync(JOBDIR, { recursive: true });

const jobs = new Map();

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, "utf8"));
}

function mime(p) {
  const ext = path.extname(p).toLowerCase();
  return (
    {
      ".html": "text/html; charset=utf-8",
      ".js": "text/javascript; charset=utf-8",
      ".css": "text/css; charset=utf-8",
      ".json": "application/json; charset=utf-8",
      ".ply": "application/octet-stream",
      ".spz": "application/octet-stream",
      ".sog": "application/octet-stream",
      ".png": "image/png",
      ".jpg": "image/jpeg",
      ".mov": "video/quicktime",
      ".mp4": "video/mp4",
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
  const full = path.resolve(root, rel.replace(/^\/+/, ""));
  if (!full.startsWith(path.resolve(root))) return null;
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
      else if (/\.(ply|spz|sog|png|json|bin|licht|txt|log|mov|mp4|srt)$/i.test(name)) {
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

    const running = [...jobs.values()].find((j) => j.nodeId === n.id && /running|queued/.test(j.status));
    if (running) status = "running";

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
  for await (const c of req) chunks.push(c);
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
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
  return t;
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
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const { pathname } = url;

  try {
    if (pathname === "/api/health") {
      return send(res, 200, {
        ok: true,
        site: SITE,
        port: PORT,
        bindings: Object.keys(ARTIFACT_BINDINGS),
        dryRun: process.env.SPLAT_STUDIO_DRY_RUN === "1",
      });
    }

    if (pathname === "/api/graph") {
      const graph = readJson(GRAPH);
      graph.site = SITE;
      graph.bindings = ARTIFACT_BINDINGS;
      return send(res, 200, graph);
    }

    if (pathname === "/api/targets") return send(res, 200, readJson(TARGETS));

    if (pathname === "/api/state") {
      const graph = readJson(GRAPH);
      return send(res, 200, {
        site: SITE,
        nodes: deriveNodeState(graph, SITE),
        artifacts: listArtifacts(SITE),
      });
    }

    if (pathname === "/api/lichtfeld/config" && req.method === "POST") {
      const body = await readBody(req);
      const siteDir = body.site ? path.resolve(body.site) : SITE;
      const { cfgPath, cfg } = emitLichtfeldConfig(siteDir, body.params || {});
      return send(res, 200, { cfgPath, cfg });
    }

    if (pathname === "/api/dispatch/submit" && req.method === "POST") {
      const body = await readBody(req);
      const graph = readJson(GRAPH);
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
            ? "Remote host unset. Set SPLAT_STUDIO_2080_HOST or SPLAT_STUDIO_L4_HOST."
            : null,
      };
      fs.writeFileSync(logFile, "");
      jobs.set(id, job);

      if (target.kind === "remote" && !target.host) {
        job.status = "failed";
        job.error = job.note;
        appendJobLog(job, job.error);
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

    let rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const full = safeJoin(PUBLIC, rel);
    if (!full || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      return send(res, 404, { error: "not found" });
    }
    res.writeHead(200, { "Content-Type": mime(full) });
    fs.createReadStream(full).pipe(res);
  } catch (err) {
    send(res, 500, { error: String(err?.message || err) });
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Splat Studio  http://127.0.0.1:${PORT}`);
  console.log(`Site dir      ${SITE}`);
  console.log(`Dispatch      mac runners | 2080/l4 SSH+rsync when host set`);
  console.log(`LichtFeld     LICHTFELD_BIN=${process.env.LICHTFELD_BIN || "lichtfeld-studio"}`);
});
