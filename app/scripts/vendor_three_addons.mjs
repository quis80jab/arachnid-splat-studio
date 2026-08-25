import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const appRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sourceRoot = path.join(appRoot, "node_modules", "three", "examples", "jsm");
const destinationRoot = path.join(appRoot, "public", "three-addons");
const files = [
  path.join("controls", "OrbitControls.js"),
  path.join("loaders", "PLYLoader.js"),
];

for (const relative of files) {
  const source = path.join(sourceRoot, relative);
  const destination = path.join(destinationRoot, relative);
  if (!fs.existsSync(source)) throw new Error(`Three.js addon missing: ${source}`);
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.copyFileSync(source, destination);
  console.log(`${path.relative(appRoot, source)} -> ${path.relative(appRoot, destination)}`);
}
