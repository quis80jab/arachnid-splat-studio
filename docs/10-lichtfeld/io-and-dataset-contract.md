# IO loaders & dataset contract binding

How the ARACHNID `poses/` output contract binds to LichtFeld-Studio's real loaders and
exporters: which loader ingests `sparse/0/*.bin`, how `transforms.json` would drive the
Blender loader, how the `depth/`/`conf/`/mask/`meta/` sidecars are (and are not) picked up
as supervision, the `.licht` working container, and the export formats we hand back to the
:8797 console.

## Purpose

The whole point of the `poses/` contract (`CONTRACT.md`) is that any front-end
(`colmap-tuned | gsfm | depthfirst`) emits one identical on-disk layout, and the trainer
ingests it with **zero glue code**. That only works if the layout matches what LichtFeld's
loaders actually look for on disk — folder names, file names, sentinels, coordinate
conventions, units. This doc pins each contract field to the exact loader symbol that reads
it, verified against the fork, so the front-end authors and the console integration
(`docs/10-lichtfeld/automation-console-integration.md`) never guess. Getting this wrong is a
silent failure mode: LichtFeld logs "depth maps present but unused" and trains a worse splat
rather than erroring.

## Current state

LichtFeld registers nine loaders in one place, `LoaderService` ctor, in fixed order:
PLY, SOG, SPZ, USD, RAD, Checkpoint, **COLMAP**, **Blender**, Mesh
(`src/io/loader_service.cpp:32-40`). `LoaderService::load` finds the first loader whose
`canLoad` matches and delegates (`src/io/loader_service.cpp:157-220`). The user-facing
"unsupported format" message enumerates the accepted inputs:
`.ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz` splats, `.obj/.fbx/.gltf/.glb/.stl/.dae`
meshes, `.resume` checkpoints, `.json` NeRF transforms, and COLMAP/Blender **directories**
(`src/io/loader_service.cpp:176-196`).

For our video pipeline only two of these matter as **dataset** inputs (poses + images, not a
pre-baked splat): the COLMAP directory loader and the Blender/NeRF loader.

- **ColmapLoader** (`src/io/loaders/colmap_loader.cpp:31`). Directory-based, `priority() == 5`,
  no file extension (`:442-448`). `canLoad` returns true if any of
  `cameras.bin|cameras.txt|images.bin|images.txt` is found (`:417-436`). The search path list is
  `{base/"sparse"/"0", base/"sparse", base}` — standard COLMAP, alternative, then flat/Reality-
  Capture — from `get_colmap_search_paths` (`src/io/include/io/filesystem_utils.hpp:297-303`).
  So **`sparse/0/{cameras,images,points3D}.bin` is the first place it looks**. Binary is
  preferred over text when both exist (`colmap_loader.cpp:92-98`). Point cloud precedence is
  `points3D.ply > points3D.bin > points3D.txt`, except when `min_track_length > 0` the binary/
  text records are preferred because track filtering needs the COLMAP sparse structure
  (`:257-357`). Missing `points3D.*` is a warning, not an error — the trainer falls back to
  random initialization (`:354-357, 392-394`).
- **BlenderLoader** (`src/io/loaders/blender_loader.cpp`). `canLoad` accepts a directory
  containing `transforms.json` or `transforms_train.json`, or a direct `.json` file
  (`:372-383`); `supportedExtensions() == {".json"}` (`:391-392`), `priority() == 5`
  (`:395-396`). It parses via `read_transforms_cameras_and_images`
  (`src/io/formats/transforms.hpp:16`, impl `src/io/formats/transforms.cpp`). Each frame needs
  a string `file_path` and a 4x4 `transform_matrix` (validated affine, last row `[0,0,0,1]`,
  non-singular — `transforms.cpp:87-162`); intrinsics come from `fl_x/fl_y/cx/cy`, `w/h`, and an
  optional `camera_model` string (`transforms.cpp:238-333`). **Poses are camera-to-world in
  OpenGL/Blender axes** and the loader flips them to COLMAP world basis (`c2w[:3,1:3] *= -1`,
  `transforms.cpp:547-552`; point cloud flipped by `convert_transforms_point_cloud_to_colmap_world`,
  a `diag(1,-1,-1)` on Y/Z, `:571-572, 819`).

Both loaders build the same `Camera` objects, and **both** attach optional mask/depth/normal
sidecars per camera (Blender at `blender_loader.cpp:235,246,257`; COLMAP through the caches
below). Sidecar discovery uses fixed folder-name arrays
(`src/io/include/io/filesystem_utils.hpp`):
- masks: `{"masks","mask","segmentation","dynamic_masks"}` ext `{".png",".jpg",".jpeg",".mask.png"}` (`:57-69`)
- depth: `{"depth","depths"}` ext `{".png",".jpg",".jpeg",".tif",".tiff",".depth.png"}` (`:71-83`)
- normals: `{"normal","normals"}` ext `{".png",".tif",".tiff"}` (`:85-94`)

These feed `MaskDirCache`/`DepthDirCache`/`NormalDirCache` (`:326-529`) and the aggregate
`detect_dataset_info` → `DatasetInfo{sparse_path,masks_path,depths_path,normals_path,has_*}`
(`:585-638`). Sidecars are matched to each image by basename, and an **ambiguous** match across
folders is a hard error, not a silent pick (COLMAP: `colmap.cpp:960-967`; masks:
`:765-773`). Loading of each sidecar family is gated by `LoadOptions`
(`src/io/include/io/loader.hpp:62-73`): `load_masks`, `load_depths`, `load_normals`,
`images_folder="images"`, `min_track_length=0`, `centralize`. Those flags are derived from the
training params in `training_setup.cpp:516-519` (and `:917-920`):
`load_masks = mask_mode != None`, `load_depths = use_depth_loss && ...`,
`load_normals = use_normal_loss && ...`. If a sidecar directory exists but its flag is off,
COLMAP logs "depth/normal/mask maps present but unused" (`colmap.cpp:887-894`) — the
canonical silent-miss symptom.

Depth decode: a 16-bit PNG is read through OpenImageIO as **normalized float in [0,1]**
(`load_image_gray_high_bitdepth` → `read_image(..., FLOAT, ...)`,
`src/core/image_io.cpp:600-628`), RGB collapsed to gray, resized to match the image pyramid,
cached on GPU (`Camera::load_and_get_depth`, `src/core/camera.cpp:590-681`). The
per-file quantization step is `1/65535` for uint16, `1/255` for uint8
(`image_quantization_step`, `image_io.cpp:663-678`; consumed at `camera.cpp:820-824`).

Depth supervision is **scale-and-shift-invariant (SSI)**, default `depth_loss_mode = "ssi"`
with `use_depth_loss=false`, `depth_loss_weight=2.0`
(`src/core/include/core/parameters.hpp:170-172`). The kernel fits a robust per-view affine
(scale `a`, shift `b`) via MAD in either disparity or depth space, and treats a target pixel as
valid only when `target > 0 && isfinite(...)` (`src/training/kernels/depth_loss.cu:59-63,
566, 757-812`; anchor model enum `depth_loss.hpp:21,59`). **Zero is the invalid sentinel,
enforced by the loss itself.**

## What we take / change

- **We emit `sparse/0/*.bin` and feed ColmapLoader directly, unmodified.** This is the whole
  reason the contract's `sparse/0/{cameras,images,points3D}.bin` layout is COLMAP-binary: it
  lands on `get_colmap_search_paths`'s first entry with zero adaptation. All three front-ends
  (colmap-tuned/gsfm/depthfirst) write COLMAP-binary, never transforms.json, for the shipped
  path.
- **We keep `transforms.json` documented as the alternate, not the primary.** The BlenderLoader
  is real and works, but the OpenGL→COLMAP axis flip (`transforms.cpp:547-552`) is an extra
  convention our front-end would have to satisfy exactly (c2w, Y-up/Z-back). Emitting COLMAP
  binary avoids that failure surface. We reserve transforms.json only for external/synthetic
  datasets (atlas-synth) that already speak NeRF.
- **We rename our contract sidecars to LichtFeld's real folder names at the trainer boundary.**
  The contract writes `depth/%04d.png` — which **already matches** `DEPTH_SEARCH_FOLDERS`
  ("depth"). But `conf/%04d.png` is **NOT a folder LichtFeld reads** — there is no confidence
  sidecar family in the tree. Confidence is consumed by our own front-end/mesher
  (`docs/20-references/come-integration.md`), never by the trainer, and must not be expected to
  reach LichtFeld. Masks, if used, must live under `masks/` (not `conf/`, not `mask_ignore/`).
- **We rely on LichtFeld's SSI depth fit, so we do NOT need metric depth for training.** The
  contract's "metric after per-frame affine (a,b)" in `meta/frames.json` is for **meshing/geo**
  (TSDF/occupancy in `docs/30-pipeline/meshing-pipeline.md`), not for the depth loss, which
  refits its own per-view affine. Our `depth/*.png` needs only monotone-correct depth (or
  disparity) with `0` = invalid; absolute mm scale is free. This is the single most important
  simplification: it means a de-bowed but not perfectly-scaled depth prior
  (`docs/20-references/nsl-slam-integration.md`) still supervises correctly.
- **We do not author `.licht` by hand.** It is the app's working container, written only by
  LichtFeld. We treat it as an opaque resumable session and hand the console the one-way export
  bakes instead.

## Design

### 1. Dataset directory the trainer sees

The front-end writes the contract layout; the trainer is pointed at `<site>/` with
`--data-path <site> --images images`. Resolution:

```
<site>/                         LichtFeld symbol that reads it
  images/                       LoadOptions.images_folder="images"  (loader.hpp:65)
  sparse/0/cameras.bin          get_colmap_search_paths[0]          (filesystem_utils.hpp:299)
  sparse/0/images.bin           ColmapLoader::load find_file_in_paths (colmap_loader.cpp:62-64)
  sparse/0/points3D.bin         points precedence ply>bin>txt        (colmap_loader.cpp:257-357)
  depth/%04d.png                DepthDirCache / DEPTH_SEARCH_FOLDERS  (filesystem_utils.hpp:71-73,510-518)
  conf/%04d.png                 (NOT read by LichtFeld — front-end/mesher only)
  masks/%04d.png    (optional)  MaskDirCache / MASK_SEARCH_FOLDERS    (filesystem_utils.hpp:57-62,326-339)
  meta/geo.json                 (NOT read by LichtFeld — georef for mesher/console)
  meta/frames.json              (NOT read by LichtFeld — affine+provenance for our tools)
```

Depth/mask basenames must match the image basenames the sidecar cache keys on
(`build_lookup_keys` over stem + full name, `filesystem_utils.hpp:481-503`). Because our
images are `%04d.<ext>` and depth is `%04d.png`, the stem match (`0007` ↔ `0007`) is exact.
Keep them one-to-one; a stray extra depth file that basename-collides across `depth/`+`depths/`
trips the ambiguity error (`colmap.cpp:963-967`).

### 2. Flag wiring (front-end contract → trainer flags)

```
contract field present     ->  trainer flags the console must add        ->  LoadOptions derived
depth/*.png                    --use-depth-loss [--depth-loss-mode ssi]      load_depths=true
                                 --depth-loss-weight 2.0 (default)            (training_setup.cpp:517)
masks/*.png                    --mask-mode <ignore|segment|...>              load_masks=true
                                                                             (training_setup.cpp:516)
normal/*.png (rare)            --use-normal-loss                            load_normals=true
sparse/0/*.bin track filter    --min-track-length N                         min_track_length=N
```

CLI bindings verified: `--use-depth-loss`, `--depth-loss-weight`, `--depth-loss-mode`,
`--use-normal-loss`, `--mask-mode`, `--invert-masks`
(`src/core/argument_parser.cpp:60-67, 439-446, 428-437`); `--images`, `--min-track-length`,
`--centralize` (`:399, 411, 415-417`); `-d/--data-path` (`:339`), `--output-path` pairing
(`:839-859`). There is **no** `conf` flag and **no** metric-depth flag — reinforcing that
confidence and absolute scale never cross into the trainer. Depth supervision defaults OFF
(`parameters.hpp:170`), so the console must pass `--use-depth-loss` explicitly whenever
`depth/` is present, or the maps sit unused (`colmap.cpp:887-889`).

### 3. Coordinate & format conventions our front-end must satisfy

| Field | Requirement | Enforced by |
|-------|-------------|-------------|
| camera model | COLMAP `PINHOLE`/`SIMPLE_PINHOLE` (+ radial/tangential we don't emit); Blender path also `FISHEYE`/`EQUIRECTANGULAR` | `colmap.cpp` reader; `transforms.cpp:322-333` |
| pose basis (COLMAP) | world-to-camera COLMAP convention (Y down, Z fwd) in `images.bin` | ColmapLoader (native, no flip) |
| pose basis (transforms.json) | camera-to-world OpenGL/Blender (Y up, Z back); loader flips | `transforms.cpp:547-552` |
| depth encoding | 16-bit gray PNG; read as [0,1] via OIIO; quantum `1/65535` | `image_io.cpp:600-628, 663-678` |
| depth invalid sentinel | pixel value `0` = invalid (loss requires `target > 0`) | `depth_loss.cu:59-63` |
| depth scale | free — SSI refits per-view affine; metric affine `(a,b)` stays in `meta/frames.json` for meshing only | `depth_loss.cu:566, 796-812` |
| normal encoding | RGB PNG/TIF, decoded by `load_and_get_normal` with a `NormalPriorDecode` (Y/Z flip option) | `camera.cpp:683+`, `image_io.cpp:680-700` |
| mask basename | one-to-one with image basename, under `masks/`; no cross-folder duplicates | `colmap.cpp:765-773, 960-961` |

### 4. `.licht` as the working format

During training LichtFeld writes a `.licht` project (`docs/licht_format.md`): a chunked,
append-only, CRC32c-checksummed container that is "your whole session" — trained model at its
iteration, scene graph, layout, camera, sequencer — replacing scattered `checkpoint.resume` +
`layout.json` sidecars (`licht_format.md:1-11, 71-90`). Splat tensors live in `SPLT` chapters
(`LFSPLT2\0` payload) inside a `LFSZFRM\0` framed-Zstandard stream at ~64 MiB record
boundaries (`:40-47, 32-38`). A `CKPT` chapter is resumable **only** while `SCNG` binds the
training node to it (`:54-69`). Grammar is 1.0 on this branch (`:99`).

Our use of `.licht`:
- The console launches headless training and lets LichtFeld own the `.licht` for that run's
  scratch dir. We resume with `--headless --resume <run>.licht`; a newer complete autosave is
  recovered automatically (`licht_format.md:92-97`).
- We treat `.licht` as an internal artifact of a run, **not** a contract deliverable. It is not
  portable across LichtFeld versions (no pre-framed compatibility promise, `:99-100`) and the
  future Metal port must read it as its parity oracle only after we pin a grammar. Nothing in
  `arachnid-ops` parses `.licht`; the console consumes exports instead (below).

### 5. Export bakes we hand back to the :8797 console

Exports are one-way, never project state (`licht_format.md:10-11`). The canonical export
surface is the C++ exporter API (`src/io/include/io/exporter.hpp`):

| console needs | exporter symbol | notes |
|---------------|-----------------|-------|
| splat for viewer/QA | `save_ply` (`exporter.hpp:59-60`) | binary default; `extra_attributes` can append per-vertex floats (`:32-52`) — our hook for a thermal channel, see `docs/30-pipeline/thermal-ride-along.md` |
| compact web splat | `save_sog` (`:80`) | SuperSplat; k-means quantized |
| Niantic compressed | `save_spz` (`:114`) | v4 zstd (default) / v3 gzip (`:105`) |
| standalone viewer | `export_html` (`:97`) | self-contained HTML |
| Omniverse/USD | `save_usd` (`:130`), `save_nurec_usdz` (`:146`) | |
| streamable LOD | `save_rad` (`:169`) | chunked random-access, `chunk_size` default 65536 (`:154, 160`) |

Every option struct carries an optional `ProvenanceStamp` written into the format's metadata
slot (`:51, 73, 90, 107, 123, 139, 162`). The console drives these through the Python wrapper
`lfs.export_scene(format, path, node_names, sh_degree, ...)`
(`src/python/lfs/module.cpp:1351-1366`; runtime `python_runtime.cpp:1263-1283`), whose format
enum is **`0=PLY, 1=SOG, 2=SPZ, 3=HTML, 4=USD, 5=USDZ NuRec, 6=RAD, 7=COLMAP`**
(docstring `module.cpp:1363`). Format 7 (COLMAP) round-trips poses back out, useful for
handing refined poses to the mesher. `--no-provenance` / `include_provenance=false` strips
identifying metadata but always leaves a minimal build stamp (`argument_parser.cpp:348`;
`module.cpp:1365`).

The shipped deliverable to the console is `save_ply` (splat) + a COLMAP re-export of the
trained/refined poses + our mesh from `docs/30-pipeline/meshing-pipeline.md`.

## Interfaces & contract touchpoints

- **Reads** (`poses/` → LichtFeld): `images/` (via `images_folder`), `sparse/0/*.bin` (ColmapLoader),
  `depth/*.png` (DepthDirCache, when `--use-depth-loss`), `masks/*.png` (MaskDirCache, when
  `--mask-mode`), optional `normal/*.png`.
- **Ignored by LichtFeld** (front-end/mesher/console only): `conf/*.png`, `meta/geo.json`,
  `meta/frames.json`. The console (`docs/10-lichtfeld/automation-console-integration.md`) is
  responsible for reading `frames.json` affine + `geo.json` and passing the right flags.
- **Writes** (LichtFeld → console): `.licht` (internal run state), and export bakes via the
  exporter API / `lfs.export_scene`.
- **CLI/params driven**: `-d/--data-path`, `--images`, `--min-track-length`, `--centralize`,
  `--use-depth-loss`, `--depth-loss-weight`, `--depth-loss-mode`, `--use-normal-loss`,
  `--mask-mode`, `--headless --resume`. Loss-hookpoint detail lives in
  `docs/10-lichtfeld/training-losses-hookpoints.md`.
- **Reused ARACHNID scripts**: the front-ends under
  `arachnid-ops/apps/engine/scripts/poses/` produce the layout; `make_splat_sample.py` (the
  :8797 fixture bridge, `CONTRACT.md`) must emit `sparse/0/*.bin` + `depth/` with `0`-sentinel
  to be trainer-valid. End-to-end flow: `docs/00-overview/pipeline-and-gates.md`.

## Risks & open questions

- **"Present but unused" silent miss.** If the console forgets `--use-depth-loss` when `depth/`
  exists, training silently ignores supervision (`colmap.cpp:887-889`). Mitigation: the console
  must assert flag/sidecar agreement; a gate in `docs/00-overview/pipeline-and-gates.md` should
  fail the run if `depth/` is non-empty but the flag is off.
- **`conf/` is a dead drop for the trainer.** Front-end authors may assume confidence supervises
  the splat; it does not. Confidence only steers our meshing (CoMe) and depth de-bowing. Keep it
  out of any trainer-facing folder.
- **Depth read as [0,1], not mm.** Because OIIO normalizes 16-bit, a naive "write raw mm as
  uint16" works only up to 65.535 m before clipping. Scenes deeper than that must store disparity
  or a scaled depth; the SSI loss doesn't care, but the `meta/frames.json` affine must record the
  scale used so the mesher can recover metric. Open: pick one encoding (proposal: normalized
  inverse-depth) and pin it in `meta/frames.json`.
- **transforms.json axis flip.** If we ever ship the Blender path, the front-end must emit
  c2w in OpenGL/Blender axes; emitting COLMAP-convention poses there would be double-flipped and
  silently wrong. COLMAP-binary is the safer default.
- **`.licht` portability.** No cross-version compatibility promise (`licht_format.md:99-100`);
  do not archive `.licht` as the durable artifact — archive the PLY/SOG/COLMAP exports.
- **Ambiguous sidecars.** Recursive datasets with images in subdirs need depth in matching
  relative subdirs or unique names, else the ambiguity error aborts the load
  (`colmap.cpp:963-967`). Our flat `%04d` layout avoids this, but nested captures must respect it.

## Citations

- `src/io/loader_service.cpp:32-40` — nine loaders registered (PLY/SOG/SPZ/USD/RAD/Checkpoint/COLMAP/Blender/Mesh)
- `src/io/loader_service.cpp:157-220` — `LoaderService::load` dispatch + renderer-storage migration
- `src/io/loader_service.cpp:176-196` — supported-input message (accepted formats)
- `src/io/loaders/colmap_loader.cpp:31, 92-98, 257-357, 392-394, 417-448, 960-967` — COLMAP dataset load, bin>txt, point precedence, canLoad/priority, ambiguity error
- `src/io/include/io/filesystem_utils.hpp:57-94` — MASK/DEPTH/NORMAL search folders + extensions
- `src/io/include/io/filesystem_utils.hpp:297-303` — `get_colmap_search_paths` (`sparse/0` first)
- `src/io/include/io/filesystem_utils.hpp:326-529` — Mask/Depth/NormalDirCache, `build_lookup_keys`
- `src/io/include/io/filesystem_utils.hpp:585-638` — `DatasetInfo` / `detect_dataset_info`
- `src/io/formats/colmap.cpp:765-773, 887-894, 960-967` — mask-ambiguity error, "present but unused" logs, depth ambiguity
- `src/io/loaders/blender_loader.cpp:60-70, 235-257, 372-396` — transforms file discovery, mask/depth/normal attach, canLoad/name/priority
- `src/io/formats/transforms.hpp:16` / `transforms.cpp:87-162, 238-333, 547-572, 819` — transforms parse, intrinsics, OpenGL→COLMAP flip
- `src/io/include/io/loader.hpp:62-73` — `LoadOptions` (images_folder, load_masks/depths/normals, min_track_length, centralize)
- `src/training/training_setup.cpp:516-519, 917-920` — load flags derived from params
- `src/core/camera.cpp:590-681, 683+, 820-824` — `load_and_get_depth`, `load_and_get_normal`, quantization step
- `src/core/image_io.cpp:600-628, 663-678` — high-bitdepth gray read (OIIO FLOAT), `image_quantization_step` (1/65535, 1/255)
- `src/core/include/core/parameters.hpp:170-172` — depth loss defaults (`use_depth_loss=false`, weight 2.0, mode "ssi")
- `src/training/kernels/depth_loss.hpp:21, 59` / `depth_loss.cu:59-63, 566, 757-812` — SSI affine fit, `target>0` valid sentinel
- `src/core/argument_parser.cpp:60-67, 339, 399, 411, 415-417, 428-446, 839-859` — CLI flags (data-path, images, depth/mask/normal, centralize)
- `src/io/include/io/exporter.hpp:32-52, 59-60, 80, 97, 114, 130, 146, 154, 160, 169` — `save_ply/save_sog/export_html/save_spz/save_usd/save_nurec_usdz/save_rad`, provenance, extra_attributes
- `src/python/lfs/module.cpp:1351-1366` / `src/python/python_runtime.cpp:1263-1283` — `lfs.export_scene` wrapper + format enum (0=PLY…7=COLMAP)
- `src/io/loaders/checkpoint_loader.cpp:117, 139-140` — `.resume` checkpoint loader
- `docs/licht_format.md:1-11, 32-47, 54-69, 71-100` — `.licht` container, SPLT/CKPT chapters, append-only, resume/recovery, grammar 1.0
- `CONTRACT.md` — `poses/` output contract, glossary, reference summaries
- Cross-refs: `docs/00-overview/pipeline-and-gates.md`, `docs/10-lichtfeld/training-losses-hookpoints.md`,
  `docs/10-lichtfeld/automation-console-integration.md`, `docs/20-references/come-integration.md` (depth-bridge),
  `docs/20-references/nsl-slam-integration.md`, `docs/30-pipeline/meshing-pipeline.md`, `docs/30-pipeline/thermal-ride-along.md`
