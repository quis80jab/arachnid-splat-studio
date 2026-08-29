#!/usr/bin/env node
import path from "node:path";
import { runResplatPass } from "../lib/resplat-pass.mjs";

const src = process.argv[2];
const dest = process.argv[3] || src.replace(/\.ply$/i, ".resplat.ply");
if (!src) {
  console.error("usage: node scripts/resplat_pass.mjs <splat.ply> [out.ply]");
  process.exit(1);
}
const thumbsDir = path.join(path.dirname(dest), `${path.basename(dest, path.extname(dest))}-thumbs`);
const audit = runResplatPass(path.resolve(src), path.resolve(dest), { thumbsDir });
console.log(JSON.stringify(audit, null, 2));
