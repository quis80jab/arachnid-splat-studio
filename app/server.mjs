#!/usr/bin/env node
/**
 * ARACHNID Splat Studio — local shell server.
 * Serves the studio UI + artifact files. Dispatch is a stub with one
 * submit/sync contract for mac | 2080 | l4 (HANDOFF §4.0).
 *
 * Viewer fence: this process is a file host for the stripped viewer +
 * pipeline artifacts — not arachnid-flight / FLOW / /api/studio/*.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;
const PUBLIC = path.join(ROOT, "public");
const GRAPH = path.join(ROOT, "graph", "default-graph.json");
const TARGETS = path.join(ROOT, "dispatch", "targets.json");
const PORT = Number(process.env.SPLAT_STUDIO_PORT || 8787);
const SITE = process.env.SPLAT_STUDIO_SITE
  ? path.resolve(process.env.SPLAT_STUDIO_SITE)
  : path.join(ROOT, "..", "samples");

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
    }[ext] || "application/octet-stream"
  );
}

function send(res, code, body, type = "application/json; charset=utf-8") {
  const buf = typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body, null, 2);
  res.writeHead(code, {
    "Content-Type": type,
    "Cache-Control": "no-store",
  });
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
      else if (/\.(ply|spz|sog|png|json|bin)$/i.test(name)) {
        out.push({ path: rel, bytes: st.size, mtime: st.mtime.toISOString() });
      }
    }
  };
  walk(siteDir);
  return out;
}

function deriveNodeState(graph, siteDir) {
  // Disk-derived state (HANDOFF): .done flags + artifact presence. No stored node state.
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
    if (done.has(n.run || n.id) || done.has(n.id)) status = "done";
    else if (n.id === "viewer" && (has(/\.ply$/i) || has(/\.spz$/i))) status = "ready";
    else if (n.id === "train" && has(/splat|30000|\.ply$/i)) status = "done";
    else if (n.id === "mesh" && has(/mesh|\.ply$/i) && done.has("mesh")) status = "done";
    return {
      id: n.id,
      status,
      where: n.where,
      gate: n.gate,
      doneFlag: n.run ? `.${n.run}.done` : null,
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

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const { pathname } = url;

  try {
    if (pathname === "/api/health") {
      return send(res, 200, { ok: true, site: SITE, port: PORT });
    }

    if (pathname === "/api/graph") {
      const graph = readJson(GRAPH);
      graph.site = SITE;
      return send(res, 200, graph);
    }

    if (pathname === "/api/targets") {
      return send(res, 200, readJson(TARGETS));
    }

    if (pathname === "/api/state") {
      const graph = readJson(GRAPH);
      return send(res, 200, {
        site: SITE,
        nodes: deriveNodeState(graph, SITE),
        artifacts: listArtifacts(SITE),
      });
    }

    if (pathname === "/api/dispatch/submit" && req.method === "POST") {
      const body = await readBody(req);
      const targets = readJson(TARGETS);
      const where = body.where || "mac";
      const target = resolveWhere(where, targets);
      const id = randomUUID().slice(0, 8);
      const job = {
        id,
        nodeId: body.nodeId,
        where,
        target: { id: target.id, kind: target.kind, host: target.host || null },
        site: body.site || SITE,
        params: body.params || {},
        status: target.kind === "local" ? "queued-local" : "queued-remote",
        createdAt: new Date().toISOString(),
        note:
          target.kind === "remote" && !target.host
            ? "Remote host unset — stub only. Set SPLAT_STUDIO_2080_HOST or SPLAT_STUDIO_L4_HOST."
            : "Stub: no real compute yet. Artifacts sync back into site dir when wired.",
      };
      jobs.set(id, job);
      // Local stub: immediately mark as accepted; real runners come later.
      setTimeout(() => {
        const j = jobs.get(id);
        if (j) j.status = "stub-complete";
      }, 400);
      return send(res, 202, job);
    }

    if (pathname.startsWith("/api/dispatch/job/")) {
      const id = pathname.slice("/api/dispatch/job/".length);
      const job = jobs.get(id);
      if (!job) return send(res, 404, { error: "unknown job" });
      return send(res, 200, job);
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

    // Static UI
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
  console.log(`Dispatch      mac | 2080 | l4 (stub — one submit/sync contract)`);
  console.log(`Viewer fence  stripped PLY/splat + THERMAL only`);
});
