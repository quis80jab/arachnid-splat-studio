// Saved-graph parameter migrations. `studio-graph.json` is merged over the
// default graph on every load; stale keys from older node schemas would
// otherwise survive forever in the params form. Renames carry a value across;
// drops discard keys that no longer mean anything. Unknown keys are KEPT —
// several nodes carry dynamic params (mcap-merge `group`/`area`, combine
// slots) that the default graph does not declare.
import { migrateVideoParams } from "../public/videos.js";

export const PARAM_MIGRATIONS = {
  "mcap-merge": {
    // The three fixed video params became one ordered `videos` list; the
    // transform is a whole-shape rewrite, not a rename, so it is a function.
    transform: migrateVideoParams,
  },
  segment: {
    rename: { tileSize: "tile" },
    // `modelVersion` was the stub's free-text label ("stub-identity"); it is
    // not a registry id, so it is dropped rather than bound as `model`.
    drop: ["modelVersion"],
  },
};

export function migrateParams(nodeId, params) {
  if (!params || typeof params !== "object" || Array.isArray(params)) return params;
  const rules = PARAM_MIGRATIONS[nodeId];
  if (!rules) return params;
  let out = { ...params };
  const applied = [];
  if (rules.transform) {
    out = rules.transform(out);
    applied.push("transform");
  }
  for (const [from, to] of Object.entries(rules.rename || {})) {
    if (from in out) {
      if (!(to in out) || out[to] === "" || out[to] == null) out[to] = out[from];
      delete out[from];
      applied.push(`${from}→${to}`);
    }
  }
  for (const key of rules.drop || []) {
    if (key in out) { delete out[key]; applied.push(`-${key}`); }
  }
  return applied.length ? Object.assign(out, {}) : out;
}
