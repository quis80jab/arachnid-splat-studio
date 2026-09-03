/**
 * CLEAR OUTPUTS — the "re-do this stage" delete, with a safety list.
 *
 * A stage is `done` because a `.<run>.done` marker exists beside artifacts it
 * wrote. Re-running is only honest if both go: leaving the marker makes the
 * app claim a result the new run has not produced yet, and leaving the old
 * artifacts lets a half-failed re-run be read as the new one.
 *
 * What may be deleted is an EXPLICIT per-stage table, not the stage's
 * `ARTIFACT_BINDINGS.post` globs. Those globs are a display contract and are
 * deliberately loose — `viewer.post` is `**\/*.ply`, which would sweep the
 * whole site, and `mcap-merge.post` ends in `inputs/*.mcap`, which would eat a
 * capture the user imported. The table below names only what the stage's own
 * runner writes.
 *
 * Two further fences:
 *  - `inputs/` is never clearable except for the two files mcap-merge itself
 *    writes there (`assembled.mcap`, `assembled.report.json`);
 *  - anything that escapes the site, and `studio-graph.json`, is refused even
 *    if a table entry named it.
 *
 * `KEEPS` is the honest other half: expensive caches a re-run rebuilds on its
 * own. They are reported to the user, not silently deleted or silently left.
 */
import fs from "node:fs";
import path from "node:path";

/** Paths that may never be cleared, whatever a table says. */
export const NEVER_CLEAR = new Set(["studio-graph.json", "inputs", "."]);

const ASSEMBLY_OUTPUTS = new Set(["inputs/assembled.mcap", "inputs/assembled.report.json"]);

export const STAGE_OUTPUTS = {
  "video-ingest": {
    done: ["ingest", "frames"],
    paths: ["images", "meta/frames.json"],
  },
  "mcap-merge": {
    done: ["mcap-merge"],
    paths: ["inputs/assembled.mcap", "inputs/assembled.report.json", ".assemble-staging"],
    keeps: ["inputs/ — the imported captures the assembly reads"],
  },
  poses: {
    done: ["poses", "colmap"],
    paths: ["sparse", "sparse-rejected", "pairs_gps.txt"],
    keeps: ["db.db — the COLMAP feature database; a re-run reuses it instead of re-extracting"],
  },
  georef: {
    done: ["georef", "geo"],
    paths: ["sparse_geo", "meta/geo.json", "geo_refs.txt"],
  },
  depth: {
    done: ["depth"],
    paths: ["depth", "conf", "meta/depth-audit.json"],
  },
  train: {
    done: ["train"],
    paths: ["train"],
  },
  mesh: {
    done: ["mesh"],
    paths: ["mesh"],
  },
  thermal: {
    done: ["thermal"],
    paths: ["thermal"],
  },
  segment: {
    done: ["segment"],
    paths: ["seg", "modela.json"],
  },
  // The viewer reads; it writes nothing of its own, so it has nothing to clear.
  viewer: null,
};

/** Would deleting this relative path be a mistake, whatever asked for it? */
export function isSafeClearPath(rel) {
  const value = String(rel || "");
  if (!value || value.startsWith("/") || value.startsWith("~")) return false;
  if (path.isAbsolute(value)) return false;
  if (value.split("/").some((part) => part === "..")) return false;
  if (NEVER_CLEAR.has(value)) return false;
  if (value.startsWith("inputs/") && !ASSEMBLY_OUTPUTS.has(value)) return false;
  return true;
}

/**
 * What CLEAR OUTPUTS would remove for one stage, as a plan the UI shows before
 * anything is deleted. `entries`/`markers` are only the members that exist.
 */
export function clearPlan(siteDir, nodeId, { exists = fs.existsSync, sizeOf = null } = {}) {
  const table = STAGE_OUTPUTS[nodeId];
  if (!table) {
    return { nodeId, clearable: false, reason: `${nodeId} writes no outputs of its own`, entries: [], markers: [], keeps: [], refused: [] };
  }
  const refused = [];
  const entries = [];
  for (const rel of table.paths) {
    if (!isSafeClearPath(rel)) {
      refused.push({ path: rel, reason: "outside the stage's own outputs" });
      continue;
    }
    const full = path.join(siteDir, rel);
    if (!exists(full)) continue;
    entries.push({ path: rel, bytes: sizeOf ? sizeOf(full) : treeBytes(full) });
  }
  const markers = table.done
    .map((run) => `.${run}.done`)
    .filter((name) => exists(path.join(siteDir, name)));
  return {
    nodeId,
    clearable: true,
    entries,
    markers,
    keeps: table.keeps || [],
    refused,
    bytes: entries.reduce((sum, entry) => sum + (entry.bytes || 0), 0),
  };
}

function treeBytes(full) {
  let total = 0;
  const walk = (target) => {
    let stat;
    try {
      stat = fs.statSync(target);
    } catch {
      return;
    }
    if (!stat.isDirectory()) {
      total += stat.size;
      return;
    }
    let names = [];
    try {
      names = fs.readdirSync(target);
    } catch {
      return;
    }
    for (const name of names) walk(path.join(target, name));
  };
  walk(full);
  return total;
}

/**
 * Execute a plan. Re-derives it from disk rather than trusting a plan the
 * client sends back, so a doctored request cannot widen what is deleted.
 */
export function clearOutputs(siteDir, nodeId) {
  const plan = clearPlan(siteDir, nodeId);
  if (!plan.clearable) throw new Error(`clear refused: ${plan.reason}`);
  const removed = [];
  for (const entry of plan.entries) {
    const full = path.join(siteDir, entry.path);
    // Belt and braces: the join must stay inside the site.
    if (path.relative(siteDir, full).startsWith("..")) {
      plan.refused.push({ path: entry.path, reason: "resolves outside the site" });
      continue;
    }
    fs.rmSync(full, { recursive: true, force: true });
    removed.push(entry.path);
  }
  for (const marker of plan.markers) {
    fs.rmSync(path.join(siteDir, marker), { force: true });
  }
  return { ...plan, removed, ok: true };
}
