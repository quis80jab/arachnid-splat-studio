/**
 * Reconstruction trees the `reconstruction` param can legitimately name.
 *
 * `resolveAssembleInputs` resolves that param against the site directory and
 * refuses a path that is not there, so the picker must only ever offer trees
 * that exist. A poses site is any directory carrying `sparse_geo/images.bin`
 * (the georeferenced COLMAP model the assembler reads) — the current site
 * first, then its siblings, because a take is usually assembled beside the
 * flight whose poses it borrows.
 *
 * Nothing here walks deeper than the sibling level: an unbounded scan of the
 * user's disk is not a candidate list, it is a stall.
 */
import fs from "node:fs";
import path from "node:path";

const MODEL_MARKER = path.join("sparse_geo", "images.bin");

function imageCount(dir) {
  try {
    return fs.readdirSync(path.join(dir, "images")).filter((name) => /\.(jpe?g|png)$/i.test(name)).length;
  } catch {
    return null;
  }
}

/** Is this directory a reconstruction the assembler could actually read? */
export function isPosesSite(dir, exists = fs.existsSync) {
  return Boolean(dir) && exists(path.join(dir, MODEL_MARKER));
}

/**
 * Candidates for `mcap-merge.reconstruction`, as paths RELATIVE to `siteDir`
 * (which is how the param is resolved). The site itself is offered as "" —
 * the same blank the runner already reads as "this site's own sparse_geo".
 */
export function posesSiteCandidates(siteDir, { readdir = fs.readdirSync, exists = fs.existsSync } = {}) {
  const out = [];
  if (!siteDir) return out;
  if (isPosesSite(siteDir, exists)) {
    out.push({
      relative: "",
      path: siteDir,
      name: path.basename(siteDir),
      self: true,
      images: imageCount(siteDir),
    });
  }
  const parent = path.dirname(siteDir);
  let names = [];
  try {
    names = readdir(parent);
  } catch {
    return out;
  }
  for (const name of names.sort()) {
    const full = path.join(parent, name);
    if (full === siteDir || !isPosesSite(full, exists)) continue;
    out.push({
      relative: path.relative(siteDir, full),
      path: full,
      name,
      self: false,
      images: imageCount(full),
    });
  }
  return out;
}
