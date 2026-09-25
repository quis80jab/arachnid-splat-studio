# Browser compute (WebGPU)

This folder runs the Studio's per-frame models on the visitor's GPU, so the Studio can be hosted without the Mac backend. Models run in a Web Worker through onnxruntime-web 1.30, using the WebGPU execution provider with a WASM fallback.

The primary model is the user's best checkpoint: **RF-DETR Seg 2XL (bolt / rivet / screw)**.

| Model | Manifest id | Checkpoint | Input |
|---|---|---|---|
| RF-DETR Seg 2XL (primary) | `rfdetr-seg-2xl-fasteners` | `checkpoint_best_total.pth`, sha256 `aa50f5de…`, rfdetr 1.10.1, EMA weights, step 33600 | 768² (the training resolution, `RFDETRSeg2XLargeConfig.resolution`) |
| CrackSeg YOLOv8n-seg | `crackseg-yolov8n-seg-384x640` | sha256 `cce8b307…` | 640×384 |
| SegFormer MiT-b2, 3 classes | `segformer-mitb2` | sha256 `a74ca3a8…` | 512² |

Depth Anything 3 Small and the JS depth grounding are also here. They are secondary.

| File | Role |
|---|---|
| `compute-worker.js` | Module worker that owns the ORT sessions. Messages: `init`, `load`, `depth`, `segment`, `unload`. Downloads are checked against the manifest sha256, then cached with the Cache API under a URL+sha256 key. |
| `compute-client.js` | Main-thread promise API: `createBrowserCompute({modelBase})`. |
| `model-host-runners.js` | `registerWebgpuRunners(window.studioModelHost, {modelBase})` registers one runner per segmentation model with the web build's `web/model-host.js`. The primary runner also matches requests for `checkpoint_best_total.pth`. It reads frames through `/api/bag/index` and `/api/bag/message`, applies `request.tiling`, and returns `{result: {frames: [{…, prediction}]}, report}`. |
| `seg-post.js` | Per-model preprocessing that matches each PyTorch runtime: RF-DETR float bilinear without antialias; Ultralytics letterbox with cv2 INTER_LINEAR; Pillow antialiased bilinear for SegFormer; DA3 two-step INTER_AREA. Also the decoders: RF-DETR top-k with whole-image masks, YOLO-seg NMS with retina masks, and SegFormer softmax. |
| `tiling.js` | Tiled inference. `normalizeTiling`, `tileGrid`, `mergeNms`, `createStitcher`. |
| `parity.js` | Parity metrics: instance matching, mask IoU, union IoU, semantic agreement and mIoU. |
| `depth-ground.js` | JS port of `tools/depth_ground.py`. Matches the Python fits exactly on real D455 frames. |
| `models.json` | Manifest: input size, classes, bytes and sha256 for each model. The `.onnx` files are **not in git**; `file` resolves against `modelBase`. |
| `../webgpu-lab.html` | Test and benchmark page. Controls for tiling and PyTorch parity. |
| `../tools/webgpu_export_models.py` | ONNX export for YOLO, SegFormer and DA3, plus fp16 conversion. |
| `../tools/webgpu_parity_ref.py` | PyTorch reference outputs (YOLO, SegFormer, RF-DETR through the Studio's own `RfdetrAdapter`) using the same tiling. |

## Prediction contract (Annotation node)
- **Instance models** (RF-DETR, YOLO) return one `arachnid.model-node/v1` frame per image: `{schema, key, width, height, task:'segment', classes, predictions: [{name, class, confidence, box: {x1, y1, x2, y2}, segments: {x, y}, maskPixels, tile?}], report}`.
  - Coordinates are in full-frame pixels.
  - `annotation-core.instancesFromPrediction` reads this unchanged; the tests check it.
  - The worker also returns `labels` and `mask` rasters and per-instance `instanceMasks`.
- **Semantic models** (SegFormer) return `labels` (uint8 argmax) and `confidence` (uint8, round(p·255); 0 below the threshold). This is the input `annotation-core.instancesFromSemantic` expects.

## Tiling
`tiling: {grid: [cols, rows] | null, overlap: 0..<0.5, merge, nmsIou}` has the same names and validation as `web/sw/model-runs.js`. The tile geometry is identical to that file's `tileRects()`:
- tile size `tw = W / (cols - (cols-1)·overlap)`
- tile start `round(c·tw·(1-overlap))`
- tile end `min(W, round(start + tw))`

Each tile goes through the model's normal whole-image preprocessing. Merge options:
- Instance models:
  - `nms` (default): class-aware box NMS at `nmsIou`, run after tiles are shifted to full-frame pixels.
  - `concat`: keep every tile's instances.
- Semantic models:
  - `stitch` (default): linear feather across each overlap band.
  - `mean`
  - `max`
- If a request names a merge that does not apply to the model kind, the kind's default is used instead.

## Run the lab / the parity check
1. `webgpu_parity_ref.py --images DIR --out REF/pt-ref --rfdetr … --yolo … --segformer … --tiling off --tiling 2x2:0.2 --tiling 3x3:0.2`. Use the rfdetr venv for `--rfdetr` and the crackseg venv for the others.
2. Serve a directory that contains `glass/`, `models/`, a `rig_bag_sample.mjs` output folder and REF.
3. Open `/glass/webgpu-lab.html?frames=../sample/&models=../models/&ref=../ref/[&m=id,id]`.

Background tabs are CPU-throttled. Take timings from a visible tab or headless Chrome.

## Notes
- **RF-DETR input size.** Run it at 768. The Mac adapter's default `imgsz 512` gives 504, which is below the 648–888 multi-scale training range. At 576 in the browser, parity with PyTorch at 768 collapses (20–33 % of instances match).
- **fp16.** RF-DETR fp16 must be converted with `onnxruntime.transformers.float16`; the onnxconverter-common output fails to create a session. The fp16 file is half the download, but a few near-threshold detections differ. DA3 fp16 conversion is broken, so DA3 ships as fp32.
- **CrackSeg input size.** For 16:9 frames and tiles, use the `384x640` CrackSeg export. It reproduces the `.pt` runtime's rect letterbox.

## Web build (Vercel)
`web/web-boot.js` registers these runners with `modelBase: '/models/'`. `/models/*.onnx` is answered by `web/middleware.js` behind the Basic-auth gate: it rewrites to the **private** Vercel Blob store (`arachnid-studio-models`) and adds the store token server-side, so neither the token nor the store URL reaches the browser, and the store refuses unauthenticated reads (403). Every download is still checked against the sha256 in `models.json`. Uploaded: RF-DETR 768 fp32 (default) and fp16 (the "FAST" option), CrackSeg 640 / 640×384 (+fp16), SegFormer (+fp16). Not uploaded: the 576 RF-DETR (hidden in the web build) and DA3 depth.

Frames are read through the same `/api/*` shim: rosbag via `/api/bag/*`, MCAP via `/api/topics/:id` + Range reads of `/api/content/:id` (`IndexedMcapSource`). Each frame's exact model input is kept as an RGB PNG (`png.js`) so the Annotation node can draw overlays and export training data in the browser (`web/sw/annotations.js`).
