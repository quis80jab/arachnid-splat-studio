/**
 * Real depth (VGGT via depth_export.py) + mesh (TSDF) runners.
 *
 * The tools themselves live outside this repo and are read-only to it, so the
 * contract we own is tested against fake executables: the argv we hand them,
 * the progress lines we parse back, the artifacts we insist on before writing
 * a `.done`, and — the point of the whole stage — that a refusal stays a
 * refusal instead of becoming a fake completion.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  buildDepthArgs,
  buildMeshArgs,
  formatToolProgress,
  mergeDepthFrames,
  parseToolProgress,
  refusalDetail,
  resolveBindings,
  resolveMeshTool,
  runNodeJob,
  validateMeshPly,
} from "../lib/runners.mjs";

const MAC = { id: "mac", kind: "local", host: null };
const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

const DEPTH_FAKE = `#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
const argv = process.argv.slice(2);
if (process.env.FAKE_ARGV_OUT) fs.writeFileSync(process.env.FAKE_ARGV_OUT, JSON.stringify(argv));
if (process.env.FAKE_ENV_OUT) fs.writeFileSync(process.env.FAKE_ENV_OUT, String(process.env.VGGT_REPO || ""));
const mode = process.env.FAKE_MODE || "ok";
if (mode === "refuse") {
  process.stderr.write("Traceback (most recent call last):\\n");
  process.stderr.write("depth_export.py: torch is not installed — depth_export.py refuses to fabricate depth without the real model.\\n");
  process.exit(2);
}
const out = argv[argv.indexOf("--out") + 1];
for (const d of ["depth", "conf", "meta"]) fs.mkdirSync(path.join(out, d), { recursive: true });
const png = Buffer.from([${PNG_SIG.join(",")}, 0, 0, 0, 13]);
console.log(JSON.stringify({ stage: "depth_export", event: "select", total: 3, processed: 1, skipped: 2 }));
console.log(JSON.stringify({ stage: "depth_export", event: "model-loaded", device: "mps" }));
for (const n of ["0001", "0002", "0003"]) {
  fs.writeFileSync(path.join(out, "depth", n + ".png"), png);
  fs.writeFileSync(path.join(out, "conf", n + ".png"), png);
}
console.log(JSON.stringify({ stage: "depth_export", event: "frame", name: "0001.jpg", inliers: 120, total: 200, rms_m: 0.081 }));
console.log(JSON.stringify({ stage: "depth_export", event: "refused", name: "0002.jpg", reason: "skipped by --stride/--max-frames" }));
const fit = mode === "no-affine" ? null : 3.2;
const frames = [
  { name: "0001.jpg", a: fit, b: fit === null ? null : 0.4, pose_source: fit === null ? "vggt-refused" : "vggt",
    ...(fit === null ? {} : { depth_fit: { inliers: 120, total: 200, rms_m: 0.081 } }) },
  { name: "0002.jpg", a: null, b: null, pose_source: "vggt-refused" },
  { name: "0003.jpg", a: null, b: null, pose_source: "vggt-refused" },
];
fs.writeFileSync(path.join(out, "meta", "frames.json"), JSON.stringify({ frames }));
console.log(JSON.stringify({ stage: "depth_export", event: "done", frames: 3, fitted: fit === null ? 0 : 1, refused: fit === null ? 3 : 2 }));
`;

const MESH_FAKE = `#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
const argv = process.argv.slice(2);
if (process.env.FAKE_ARGV_OUT) fs.writeFileSync(process.env.FAKE_ARGV_OUT, JSON.stringify(argv));
const mode = process.env.FAKE_MODE || "ok";
if (mode === "refuse") {
  console.log(JSON.stringify({ event: "progress", stage: "failed", error: "No module named 'open3d'" }));
  process.stderr.write("splat_tsdf_mesh.py: No module named 'open3d'\\n");
  process.exit(1);
}
const meshIdx = argv.indexOf("--mesh");
const outIdx = argv.indexOf("--out");
const meshPly = meshIdx >= 0 ? argv[meshIdx + 1] : path.join(argv[outIdx + 1], "mesh.ply");
fs.mkdirSync(path.dirname(meshPly), { recursive: true });
console.log(JSON.stringify({ event: "progress", stage: "tsdf-integrate", integrated: 12 }));
if (mode === "empty-mesh") {
  fs.writeFileSync(meshPly, "ply\\nformat ascii 1.0\\nelement vertex 0\\nend_header\\n");
} else {
  fs.writeFileSync(meshPly, "ply\\nformat ascii 1.0\\nelement vertex 2\\nproperty float x\\nproperty float y\\nproperty float z\\nend_header\\n0 0 0\\n1 1 1\\n");
  fs.writeFileSync(path.join(path.dirname(meshPly), "mesh.meta.json"), JSON.stringify({ verts: 2, tris: 1, voxel_m: 0.02 }));
}
console.log(JSON.stringify({ event: "progress", stage: "done", verts: 2, tris: 1 }));
`;

function fakeExecutable(dir, name, body) {
  const file = path.join(dir, name);
  fs.writeFileSync(file, body);
  fs.chmodSync(file, 0o755);
  return file;
}

/** A site tree with everything the depth stage insists on upstream. */
function posesSite() {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-depth-"));
  fs.mkdirSync(path.join(siteDir, "images"), { recursive: true });
  fs.mkdirSync(path.join(siteDir, "sparse", "0"), { recursive: true });
  fs.mkdirSync(path.join(siteDir, "meta"), { recursive: true });
  for (const n of ["0001", "0002", "0003"]) {
    fs.writeFileSync(path.join(siteDir, "images", `${n}.jpg`), "jpeg-fixture");
  }
  for (const bin of ["cameras.bin", "images.bin", "points3D.bin"]) {
    fs.writeFileSync(path.join(siteDir, "sparse", "0", bin), "colmap-fixture");
  }
  // What video-ingest wrote: top-level manifest keys the depth merge must keep.
  fs.writeFileSync(
    path.join(siteDir, "meta", "frames.json"),
    JSON.stringify({
      source_video: "inputs/dji0014.mov",
      fps: 2,
      count: 3,
      pose_source: "srt-gps",
      frames: [
        { id: 1, name: "0001.jpg", t: 0, lat: 33.5, lon: -112.3, pose_source: "srt-gps" },
        { id: 2, name: "0002.jpg", t: 0.5, lat: 33.5, lon: -112.3, pose_source: "srt-gps" },
        { id: 3, name: "0003.jpg", t: 1, lat: 33.5, lon: -112.3, pose_source: "srt-gps" },
      ],
    })
  );
  return siteDir;
}

function withEnv(vars, fn) {
  const saved = Object.fromEntries(Object.keys(vars).map((k) => [k, process.env[k]]));
  for (const [k, v] of Object.entries(vars)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  const restore = () => {
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  };
  const out = fn();
  return out && typeof out.then === "function" ? out.finally(restore) : (restore(), out);
}

function runDepthNode(siteDir, params, lines) {
  return runNodeJob({
    nodeId: "depth",
    run: "depth",
    where: "mac",
    target: MAC,
    siteDir,
    params,
    onLog: (line) => lines.push(line),
  });
}

function runMeshNode(siteDir, params, lines) {
  return runNodeJob({
    nodeId: "mesh",
    run: "mesh",
    where: "mac",
    target: MAC,
    siteDir,
    params,
    onLog: (line) => lines.push(line),
  });
}

// ---------------------------------------------------------------- pure parts

test("progress lines parse and format for both tool shapes", () => {
  assert.equal(parseToolProgress("loading weights…"), null);
  assert.equal(parseToolProgress("{not json}"), null);
  assert.deepEqual(parseToolProgress('{"stage":"depth_export","event":"model-loaded","device":"mps"}'), {
    stage: "depth_export",
    event: "model-loaded",
    device: "mps",
  });
  assert.equal(
    formatToolProgress("depth", { stage: "depth_export", event: "select", total: 3, processed: 1, skipped: 2 }),
    "depth · 3 frames · 1 through the model · 2 skipped"
  );
  assert.match(
    formatToolProgress("depth", { stage: "depth_export", event: "frame", name: "0001.jpg", inliers: 120, total: 200, rms_m: 0.081 }),
    /0001\.jpg · affine 120\/200 inliers · rms 0\.081 m/
  );
  assert.match(
    formatToolProgress("depth", { stage: "depth_export", event: "refused", name: "0002.jpg", reason: "no pose" }),
    /0002\.jpg REFUSED — no pose/
  );
  // splat_tsdf_mesh.py's {"event":"progress","stage":…} shape
  assert.equal(
    formatToolProgress("mesh", { event: "progress", stage: "tsdf-integrate", integrated: 12 }),
    "mesh · tsdf-integrate · integrated=12"
  );
  assert.equal(refusalDetail("Traceback…\ndepth_export.py: torch is not installed\n"), "depth_export.py: torch is not installed");
  assert.equal(refusalDetail(""), null);
});

test("depth argv follows depth_export.py's poses-tree contract", () => {
  const args = buildDepthArgs({
    tool: "/tools/depth_export.py",
    siteDir: "/site",
    outDir: "/site/.depth-staging",
    params: { stride: 60, maxFrames: 4, confPct: 40 },
  });
  assert.deepEqual(args, [
    "/tools/depth_export.py",
    "/site",
    "--images",
    "/site/images",
    "--sparse",
    "/site/sparse/0",
    "--out",
    "/site/.depth-staging",
    "--model",
    "vggt",
    "--stride",
    "60",
    "--max-frames",
    "4",
    "--conf-pct",
    "40",
  ]);
  // The tool's SUPPORTED_MODELS is ("vggt",) — never the HF repo id.
  assert.equal(buildDepthArgs({ tool: "t", siteDir: "/s", outDir: "/o" }).includes("facebook/VGGT-1B"), false);
});

test("depth affine merge keeps the ingest manifest instead of overwriting it", () => {
  const siteDoc = {
    source_video: "inputs/a.mov",
    fps: 2,
    pose_source: "srt-gps",
    frames: [
      { name: "0001.jpg", t: 0, lat: 1, pose_source: "srt-gps" },
      { name: "0002.jpg", t: 0.5, lat: 1, pose_source: "srt-gps" },
    ],
  };
  const staged = {
    frames: [
      { name: "0001.jpg", a: 3.2, b: 0.4, pose_source: "vggt", depth_fit: { inliers: 9, total: 10, rms_m: 0.05 } },
      { name: "0002.jpg", a: null, b: null, pose_source: "vggt-refused" },
      { name: "0004.jpg", a: 2.0, b: 0.1, pose_source: "vggt" },
    ],
  };
  const merged = mergeDepthFrames(siteDoc, staged);
  assert.equal(merged.source_video, "inputs/a.mov");
  assert.equal(merged.fps, 2);
  assert.equal(merged.frames[0].a, 3.2);
  assert.equal(merged.frames[0].lat, 1, "the ingest's own per-frame keys survive");
  assert.equal(merged.frames[0].pose_source, "srt-gps", "SRT provenance is not clobbered by the depth model");
  assert.equal(merged.frames[0].depth_source, "vggt");
  assert.equal(merged.frames[1].a, null);
  assert.equal(merged.frames[2].name, "0004.jpg", "a frame the ingest never named is appended, not dropped");
});

test("mesh.ply validation refuses non-PLY and vertex-less output", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-meshval-"));
  try {
    const p = path.join(dir, "mesh.ply");
    assert.throws(() => validateMeshPly(p), /was never written/);
    fs.writeFileSync(p, "");
    assert.throws(() => validateMeshPly(p), /zero bytes/);
    fs.writeFileSync(p, "<html>gateway timeout</html>");
    assert.throws(() => validateMeshPly(p), /no PLY magic/);
    fs.writeFileSync(p, "ply\nformat ascii 1.0\nelement vertex 0\nend_header\n");
    assert.throws(() => validateMeshPly(p), /0 vertices/);
    fs.writeFileSync(p, "ply\nformat ascii 1.0\nelement vertex 2\nend_header\n0 0 0\n1 1 1\n");
    assert.ok(validateMeshPly(p).bytes > 0);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// ------------------------------------------------------------ depth end-to-end

test("depth spawns the real tool's argv, parses its progress, and installs artifacts", async () => {
  const siteDir = posesSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  const argvOut = path.join(toolDir, "argv.json");
  const envOut = path.join(toolDir, "env.txt");
  const lines = [];
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", DEPTH_FAKE);
    const tool = fakeExecutable(toolDir, "depth_export.py", "# stand-in for the real tool\n");
    const result = await withEnv(
      {
        SPLAT_STUDIO_DEPTH_TOOL: tool,
        SPLAT_STUDIO_DEPTH_PYTHON: python,
        VGGT_REPO: "/tmp/vggt-repo-fixture",
        FAKE_ARGV_OUT: argvOut,
        FAKE_ENV_OUT: envOut,
        FAKE_MODE: "ok",
      },
      () => runDepthNode(siteDir, { stride: 60, maxFrames: 4 }, lines)
    );

    const argv = JSON.parse(fs.readFileSync(argvOut, "utf8"));
    assert.deepEqual(argv.slice(0, 10), [
      tool,
      siteDir,
      "--images",
      path.join(siteDir, "images"),
      "--sparse",
      path.join(siteDir, "sparse", "0"),
      "--out",
      path.join(siteDir, ".depth-staging"),
      "--model",
      "vggt",
    ]);
    assert.deepEqual(argv.slice(10), ["--stride", "60", "--max-frames", "4"]);
    assert.equal(fs.readFileSync(envOut, "utf8"), "/tmp/vggt-repo-fixture", "VGGT_REPO passes through to the tool");

    const log = lines.join("\n");
    assert.match(log, /depth · 3 frames · 1 through the model · 2 skipped/);
    assert.match(log, /depth · model loaded on mps/);
    assert.match(log, /0001\.jpg · affine 120\/200 inliers/);
    assert.match(log, /0002\.jpg REFUSED/);

    assert.equal(result.ok, true);
    assert.equal(result.fitted, 1);
    assert.equal(result.refused, 2);
    assert.equal(fs.readdirSync(path.join(siteDir, "depth")).length, 3);
    assert.equal(fs.readdirSync(path.join(siteDir, "conf")).length, 3);
    assert.equal(fs.existsSync(path.join(siteDir, ".depth.done")), true);
    assert.equal(fs.existsSync(path.join(siteDir, ".depth-staging")), false, "staging is cleaned up");

    const frames = JSON.parse(fs.readFileSync(path.join(siteDir, "meta", "frames.json"), "utf8"));
    assert.equal(frames.source_video, "inputs/dji0014.mov", "the ingest manifest is merged, not replaced");
    assert.equal(frames.frames[0].a, 3.2);
    assert.equal(frames.frames[0].lat, 33.5);
    const audit = JSON.parse(fs.readFileSync(path.join(siteDir, "meta", "depth-audit.json"), "utf8"));
    assert.equal(audit.model, "facebook/VGGT-1B");

    const bind = resolveBindings(siteDir, "depth");
    assert.ok(bind.post.includes("depth/0001.png"));
    assert.ok(bind.post.includes("conf/0001.png"));
    assert.ok(bind.post.includes("meta/frames.json"), "the affines are visible as a post artifact");
    assert.equal(bind.post.some((p) => p.startsWith(".depth-staging")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("depth exit 2 (no torch) is the stage's visible failure, never a fake .done", async () => {
  const siteDir = posesSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", DEPTH_FAKE);
    const tool = fakeExecutable(toolDir, "depth_export.py", "#\n");
    await withEnv(
      { SPLAT_STUDIO_DEPTH_TOOL: tool, SPLAT_STUDIO_DEPTH_PYTHON: python, FAKE_MODE: "refuse" },
      () =>
        assert.rejects(
          () => runDepthNode(siteDir, {}, []),
          /depth refused \(exit 2\): depth_export\.py: torch is not installed/
        )
    );
    assert.equal(fs.existsSync(path.join(siteDir, ".depth.done")), false);
    assert.equal(fs.existsSync(path.join(siteDir, "depth")), false);
    assert.equal(fs.existsSync(path.join(siteDir, ".depth-staging")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("depth refuses a clean exit that produced no metric affine at all", async () => {
  const siteDir = posesSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", DEPTH_FAKE);
    const tool = fakeExecutable(toolDir, "depth_export.py", "#\n");
    await withEnv(
      { SPLAT_STUDIO_DEPTH_TOOL: tool, SPLAT_STUDIO_DEPTH_PYTHON: python, FAKE_MODE: "no-affine" },
      () => assert.rejects(() => runDepthNode(siteDir, {}, []), /0 of 3 frames carry a finite affine/)
    );
    assert.equal(fs.existsSync(path.join(siteDir, ".depth.done")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("depth refuses before spawning when poses never ran", async () => {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-depth-"));
  try {
    fs.mkdirSync(path.join(siteDir, "images"));
    await assert.rejects(() => runDepthNode(siteDir, {}, []), /sparse\/0\/cameras\.bin missing/);
    assert.equal(fs.existsSync(path.join(siteDir, ".depth.done")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
  }
});

// ------------------------------------------------------------- mesh end-to-end

test("mesh picks splat_tsdf_mesh.py when a splat exists and tsdf_fuse.py when it does not", () => {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-mesh-"));
  try {
    withEnv({ SPLAT_STUDIO_MESH_TOOL: undefined }, () => {
      const fuse = resolveMeshTool(siteDir, {});
      assert.equal(fuse.mode, "fuse");
      assert.match(fuse.tool, /tsdf_fuse\.py$/);

      fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
      fs.writeFileSync(
        path.join(siteDir, "train", "splat.ply"),
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"
      );
      const splat = resolveMeshTool(siteDir, {});
      assert.equal(splat.mode, "splat");
      assert.match(splat.tool, /splat_tsdf_mesh\.py$/);

      const { args, meshPly } = buildMeshArgs({
        tool: splat.tool,
        mode: "splat",
        siteDir,
        splat: splat.splat,
        params: { voxel: 0.02, minConfidence: 0.5, orbitViews: 0 },
      });
      assert.deepEqual(args, [
        splat.tool,
        "--splat",
        splat.splat,
        "--out",
        path.join(siteDir, "mesh"),
        "--depth-mode",
        "median",
        "--poses",
        siteDir,
        "--voxel",
        "0.02",
        "--orbit-views",
        "0",
        "--min-confidence",
        "0.5",
      ]);
      assert.equal(meshPly, path.join(siteDir, "mesh", "mesh.ply"));
    });

    const fuseArgs = buildMeshArgs({
      tool: "/tools/tsdf_fuse.py",
      mode: "fuse",
      siteDir,
      mcap: "/site/inputs/scan.mcap",
      params: { voxel: 0.25 },
    }).args;
    assert.deepEqual(fuseArgs, [
      "/tools/tsdf_fuse.py",
      "/site/inputs/scan.mcap",
      path.join(siteDir, "mesh", "fused.ply"),
      "--mesh",
      path.join(siteDir, "mesh", "mesh.ply"),
      "--voxel",
      "0.25",
    ]);
    assert.throws(
      () => buildMeshArgs({ tool: "/tools/tsdf_fuse.py", mode: "fuse", siteDir, mcap: null, params: {} }),
      /fuses a scan \.mcap and none is bound/
    );
    assert.throws(
      () => buildMeshArgs({ tool: "/tools/splat_tsdf_mesh.py", mode: "splat", siteDir, splat: null, params: {} }),
      /no trained splat PLY/
    );
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
  }
});

function splatSite() {
  const siteDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-mesh-"));
  fs.mkdirSync(path.join(siteDir, "train"), { recursive: true });
  fs.writeFileSync(
    path.join(siteDir, "train", "splat.ply"),
    ["ply", "format ascii 1.0", "element vertex 2", "property float x", "property float y", "property float z", "end_header", "0 0 0", "1 1 1", ""].join("\n")
  );
  return siteDir;
}

test("mesh spawns the TSDF tool, validates mesh.ply, and earns .mesh.done", async () => {
  const siteDir = splatSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  const argvOut = path.join(toolDir, "argv.json");
  const lines = [];
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", MESH_FAKE);
    const tool = fakeExecutable(toolDir, "splat_tsdf_mesh.py", "#\n");
    const result = await withEnv(
      { SPLAT_STUDIO_MESH_TOOL: tool, SPLAT_STUDIO_MESH_PYTHON: python, FAKE_ARGV_OUT: argvOut, FAKE_MODE: "ok" },
      () => runMeshNode(siteDir, { voxel: 0.02, minConfidence: 0.5 }, lines)
    );
    const argv = JSON.parse(fs.readFileSync(argvOut, "utf8"));
    assert.equal(argv[0], tool);
    assert.equal(argv[argv.indexOf("--poses") + 1], siteDir);
    assert.equal(argv[argv.indexOf("--depth-mode") + 1], "median");
    assert.match(lines.join("\n"), /mesh · tsdf-integrate · integrated=12/);

    assert.equal(result.ok, true);
    assert.equal(result.mode, "splat");
    assert.equal(result.ply, "mesh/mesh.ply");
    assert.equal(fs.existsSync(path.join(siteDir, ".mesh.done")), true);
    const audit = JSON.parse(fs.readFileSync(path.join(siteDir, "mesh", "audit.json"), "utf8"));
    assert.equal(audit.preview, false);
    assert.equal(audit.output.meta.tris, 1);

    const bind = resolveBindings(siteDir, "mesh");
    assert.equal(bind.post.filter((p) => /\.ply$/i.test(p))[0], "mesh/mesh.ply", "the real surface outranks any preview");
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("a mesher that cannot import Open3D fails the stage instead of falling back", async () => {
  const siteDir = splatSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", MESH_FAKE);
    const tool = fakeExecutable(toolDir, "splat_tsdf_mesh.py", "#\n");
    await withEnv(
      { SPLAT_STUDIO_MESH_TOOL: tool, SPLAT_STUDIO_MESH_PYTHON: python, FAKE_MODE: "refuse" },
      () => assert.rejects(() => runMeshNode(siteDir, {}, []), /mesh refused \(exit 1\).*open3d/i)
    );
    assert.equal(fs.existsSync(path.join(siteDir, ".mesh.done")), false);
    assert.equal(fs.existsSync(path.join(siteDir, "mesh", "mesh.ply")), false);
    assert.equal(fs.existsSync(path.join(siteDir, "mesh", "audit.json")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("a mesher that exits 0 with an empty surface still does not earn .mesh.done", async () => {
  const siteDir = splatSite();
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-tools-"));
  try {
    const python = fakeExecutable(toolDir, "fake-python.mjs", MESH_FAKE);
    const tool = fakeExecutable(toolDir, "splat_tsdf_mesh.py", "#\n");
    await withEnv(
      { SPLAT_STUDIO_MESH_TOOL: tool, SPLAT_STUDIO_MESH_PYTHON: python, FAKE_MODE: "empty-mesh" },
      () => assert.rejects(() => runMeshNode(siteDir, {}, []), /0 vertices/)
    );
    assert.equal(fs.existsSync(path.join(siteDir, ".mesh.done")), false);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
    fs.rmSync(toolDir, { recursive: true, force: true });
  }
});

test("the decimated splat preview is still reachable under method=preview", async () => {
  const siteDir = splatSite();
  const lines = [];
  try {
    const result = await runMeshNode(siteDir, { method: "preview", pointStride: 1, maxPoints: 10 }, lines);
    assert.equal(result.ply, "mesh/preview.ply");
    assert.equal(fs.existsSync(path.join(siteDir, ".mesh.done")), true);
  } finally {
    fs.rmSync(siteDir, { recursive: true, force: true });
  }
});
