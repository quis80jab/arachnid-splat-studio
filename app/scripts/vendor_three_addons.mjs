import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const appRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sourceRoot = path.join(appRoot, "node_modules", "three", "examples", "jsm");
const destinationRoot = path.join(appRoot, "public", "three-addons");
const files = [
  path.join("controls", "OrbitControls.js"),
  path.join("loaders", "PLYLoader.js"),
  // GEO panel: 3d-tiles-renderer pulls these three through `three/addons/`,
  // and Google's Photorealistic 3D Tiles arrive Draco-compressed.
  path.join("loaders", "GLTFLoader.js"),
  path.join("loaders", "DRACOLoader.js"),
  path.join("utils", "BufferGeometryUtils.js"),
  path.join("utils", "SkeletonUtils.js"),
  path.join("postprocessing", "Pass.js"),
  path.join("libs", "draco", "draco_decoder.js"),
  path.join("libs", "draco", "draco_decoder.wasm"),
  path.join("libs", "draco", "draco_wasm_wrapper.js"),
];

for (const relative of files) {
  const source = path.join(sourceRoot, relative);
  const destination = path.join(destinationRoot, relative);
  if (!fs.existsSync(source)) throw new Error(`Three.js addon missing: ${source}`);
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.copyFileSync(source, destination);
  console.log(`${path.relative(appRoot, source)} -> ${path.relative(appRoot, destination)}`);
}
