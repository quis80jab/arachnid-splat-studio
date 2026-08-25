import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const appRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const developmentRoot = path.resolve(appRoot, "..", "..");
const sourceRoot = path.join(developmentRoot, "orin-drone", "flight-ui-static", "static");
const destinationRoot = path.join(appRoot, "public", "mcap");

const copies = [
  ["scan-viewer.js", "scan-viewer.js"],
  [path.join("vendor", "fzstd.js"), path.join("vendor", "fzstd.js")],
];

fs.mkdirSync(path.join(destinationRoot, "vendor"), { recursive: true });
for (const [source, destination] of copies) {
  const from = path.join(sourceRoot, source);
  const to = path.join(destinationRoot, destination);
  if (!fs.existsSync(from)) throw new Error(`MCAP reader source missing: ${from}`);
  let contents = fs.readFileSync(from);
  if (destination === "scan-viewer.js") {
    const original = contents.toString("utf8");
    const patched = original.replace(
      `async function loadIndexedMcap(url, { onProgress, fetchImpl, requestLog } = {}) {\n  let src;\n  try {\n    src = await IndexedMcapSource.open(url, { fetchImpl, requestLog });\n  } catch (e) {\n    console.warn(\`[scan-viewer] indexed mcap open threw (\${e.message}) — full-file fallback\`);\n    return null;\n  }`,
      `async function loadIndexedMcap(url, { onProgress, fetchImpl, requestLog, source } = {}) {\n  let src = source || null;\n  if (!src) {\n    try {\n      src = await IndexedMcapSource.open(url, { fetchImpl, requestLog });\n    } catch (e) {\n      console.warn(\`[scan-viewer] indexed mcap open threw (\${e.message}) — full-file fallback\`);\n      return null;\n    }\n  }`
    );
    if (patched === original) throw new Error("MCAP reader source-reuse patch no longer applies");
    contents = Buffer.from(patched);
  }
  fs.writeFileSync(to, contents);
  console.log(`${path.relative(appRoot, from)} -> ${path.relative(appRoot, to)}`);
}
