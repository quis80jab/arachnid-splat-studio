# Browser compute (WebGPU)

Runs the Studio's per-frame compute on the visitor's GPU so the Studio can be hosted without the Mac backend.
Depth Anything 3 Small, CrackSeg (YOLOv8n-seg) and SegFormer run in a Web Worker through
onnxruntime-web 1.30 (WebGPU EP, WASM fallback). The depth grounding is a JS port of `tools/depth_ground.py`.

| File | Role |
|---|---|
| `compute-worker.js` | Module worker. Owns the ORT sessions; `init` / `load` / `depth` / `segment` / `unload` messages. Models are cached with the Cache API. |
| `compute-client.js` | Main-thread promise API: `createBrowserCompute({modelBase})`. This is the seam for the Studio API shim. |
| `depth-ground.js` | Huber IRLS affine fit (same constants and refusals as `compare_depth.robust_affine`), `groundFrame`, mask-aware resize. |
| `seg-post.js` | Preprocessing that matches each Python runtime (DA3 two-step INTER_AREA, Ultralytics letterbox with INTER_LINEAR, Pillow antialiased bilinear for SegFormer), YOLOv8-seg decode + NMS + retina masks + polygons, SegFormer softmax/argmax. |
| `models.json` | Model manifest: input size, preprocessing, classes, bytes, sha256. The `.onnx` files are not in git. `file` resolves against `modelBase`. |
| `../webgpu-lab.html` | Test page: runs frames, paints depth with `depth-colormap.js`, and prints timings and parity with Mac-backend outputs. |
| `../tools/webgpu_export_models.py` | ONNX export for all three models, with a numeric check against the source network. |

## Output contracts
- **Depth** returns `relative` (Float32, native frame size, representation `depth`, units relative) and, when registered sensor depth is supplied, `grounded = {fit, metric}`. `metric` is metres, 0 = invalid. `fit` has the same fields as `depth_ground.py`. A frame that cannot be grounded returns `refusal` and is never labelled metres. Paint with `paintDepth(canvas, {values, metric})`.
- **YOLO** returns an `arachnid.model-node/v1` frame (`{schema, key, width, height, task, classes, predictions: [{name, class, confidence, box, segments}]}`) plus `labels`/`mask` rasters. This is the instance shape `annotation-core.instancesFromPrediction` reads.
- **SegFormer** returns `labels` (uint8 argmax) and `confidence` (uint8 round(p·255), 0 below threshold). This is the semantic sidecar pair `annotation-core.instancesFromSemantic` reads.

## Run the lab locally
Serve a directory that contains `glass/` (this folder), `models/` (the exported .onnx files) and a `rig_bag_sample.mjs` output folder. Open:
`/glass/webgpu-lab.html?frames=../sample/&models=../models/[&ref=../ref/][&m=id,id][&auto]`

`ref` points at Mac-backend outputs (`da3-w1/`, `grounded-w1/`, `seg-*`) for the parity table.

## Notes
- Choose the model input that matches the frame aspect: DA3 `280x504` for 16:9, `378x504` for 4:3. CrackSeg `384x640` for 16:9 reproduces the `.pt` runtime's rect letterbox exactly. The `640x640` square export finds different low-confidence instances.
- DA3 fp16 conversion currently produces an invalid Cast node, so DA3 ships as fp32 (100 MB). CrackSeg and SegFormer have fp16-weight variants that are about half the download.
- Transferring an `ImageBitmap` to `depth()`/`segment()` detaches it. Pass a fresh bitmap per call.
