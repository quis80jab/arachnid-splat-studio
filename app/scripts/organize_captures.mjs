#!/usr/bin/env node
import path from "node:path";
import os from "node:os";
import { defaultCatalogRoot, organizeCaptureDay } from "../lib/ingest-groups.mjs";

const drive = process.env.SPLAT_STUDIO_GDRIVE_ROOT
  || path.join(os.homedir(), "Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive");
const captures = process.argv[2]
  || path.join(drive, "Captures");
const catalogRoot = process.env.SPLAT_STUDIO_OUTPUTS || defaultCatalogRoot(drive);
const only = process.argv[3];

const { readdirSync, statSync } = await import("node:fs");
const days = statSync(captures).isDirectory() && readdirSync(captures).some((name) => ["color", "thermal", "srt"].includes(name))
  ? [captures]
  : readdirSync(captures)
      .filter((name) => !name.startsWith(".") && !name.startsWith("_") && name !== "outputs")
      .map((name) => path.join(captures, name))
      .filter((dir) => statSync(dir).isDirectory() && (!only || path.basename(dir).includes(only)));

for (const day of days) {
  console.log(`ORGANIZE ${path.basename(day)}`);
  const result = await organizeCaptureDay(day, {
    catalogRoot,
    log: (line) => console.log(`  ${line}`),
  });
  console.log(`  ${result.written.length} groups · ${result.clips.length} clips`);
}
console.log(`catalog ${catalogRoot}`);
