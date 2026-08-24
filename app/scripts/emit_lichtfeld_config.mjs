#!/usr/bin/env node
/** Emit LichtFeld train config for a site dir. */
import path from "node:path";
import { emitLichtfeldConfig } from "../lib/runners.mjs";

const site = path.resolve(process.argv[2] || process.env.SPLAT_STUDIO_SITE || "../samples");
const params = {};
for (let i = 3; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a === "--iters") params.iters = Number(process.argv[++i]);
  else if (a === "--strategy") params.strategy = process.argv[++i];
  else if (a === "--dry") params.dryRun = true;
}

const { cfgPath, cfg } = emitLichtfeldConfig(site, params);
console.log(cfgPath);
console.log(JSON.stringify(cfg, null, 2));
