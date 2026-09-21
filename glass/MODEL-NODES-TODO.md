# Model nodes → WEAVE

- [x] Add NN / Transformer nodes to image topics and workspace Add menu.
- [x] Model upload, adapter selection, output type and model settings on node.
- [x] Real batch adapters: Depth Anything, YOLO, SegFormer and custom ONNX.
- [x] Model output preview synchronized with source PRE frame.
- [x] Connect completed output to WEAVE: add topic or replace source topic.
- [x] Preserve u64 clocks, source identity and other topic payloads; reject incomplete replacements.
- [x] Restore model nodes and their completed jobs when reopening a recording.
- [x] Verify adapters, MCAP round-trip and visible browser workflow with a real capture.
- [x] Restore RTX connectivity and correct desktop-only GPU occupancy check.

## Verification — 2026-09-10 EDT

- `npm test`: 387 tests, 386 passed, one existing optional large-bag fixture skipped. Log: `workspace/model-nodes-final-tests.log`.
- Python model adapters: 86 tests passed. RTX worker: 61 passed, one opt-in remote test skipped; 37 read-only Windows/Python guard cases agreed.
- Real cached iPad tank MCAP: SegFormer processed all 64 color frames. CrackSeg YOLO and Depth Anything 3 Small each processed one frame on MPS. YOLO returned zero detections at confidence 0.25; this verifies an honest empty result, not model quality.
- Final combined MCAP: 197 messages, 14,604,985 bytes. All 131 untouched original messages preserved payload bytes, logTime, publishTime and sequence exactly; generated outputs also matched their verified model-run MCAPs. Report: `workspace/model-node-smoke/2026-09-11T03-11-45-213Z/verification.json`.
- Custom ONNX adapter: an isolated, untrained identity fixture processed one real iPad frame on CPU through inference and MCAP verification. Report: `workspace/onnx-node-check-0dd5sj/verification.json`. The fixture was not added to the user's model registry.
- Browser: restored the saved SegFormer node, created and ran a Depth Anything node, checked PRE/POST frame matching, connected its output port, and wove replaced color + new depth + original sensor topics. The app reopened that 196-message MCAP and displayed native 256×192 float depth, labelled relative. No console errors.
- RTX 2080 reports connected and idle. Availability and the actual PowerShell launch guard now share the same desktop-process policy. No remote training was started during this check.

## Deliberate boundaries

Model inference currently runs on this computer; RTX connectivity is for LichtFeld. Depth Anything has independent relative scale per frame, not metric depth. Custom single-image networks use explicit ONNX input/output contracts; unknown checkpoint architectures and multi-input models need an adapter. Preview/stride-limited results may be added as new topics, but cannot replace an entire source topic. Rosbag model output can be added as MCAP; direct replacement inside a rosbag collector source is refused.

The demo is maintained in `/Users/ben/work/splat-glass-mockup`, which is not a Git checkout. Existing edited files were backed up under `workspace/backups/model-nodes/`.
