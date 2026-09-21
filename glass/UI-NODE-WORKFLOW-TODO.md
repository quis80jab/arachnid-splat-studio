# Node workflow upgrade

Original work is preserved in workspace/backups/ui-*-20260921.

- [x] Right viewer rail: indexed bag/SLAM above, actual SuperSplat below; resize, collapse, expand.
- [x] Recording imports show transfer progress, measured ETA, indexing state and cancellation.
- [x] Fit imported nodes within the available workspace.
- [x] Independent NN branches from one topic, persistent configs and output identities.
- [x] Move topics, multi-select and move node groups.
- [x] Upload/probe supported .pth models; explicit unsupported architecture results.
- [x] Connected SLAM preview node.
- [x] Depth topic action creates Depth Anything enhancement node with valid RGB input.
- [x] Weaver uses visible persisted graph connections; disconnects stay disconnected.
- [x] Regression tests and real recording browser verification.

Final suite: 1,350 passed, 0 failed, 1 skipped for an unavailable recording fixture.
Real checks: Tank MCAP, native S3 iPad bag, YOLO + SegFormer + Depth Anything on the
same frame, exact timestamp retention in a three-topic woven MCAP, and rendered
ARACHNID / SuperSplat viewers. See [verification and boundaries](UI-NODE-WORKFLOW-VERIFICATION.md).

Depth Anything produces relative depth from RGB with a separate sensor-depth
reference edge; this does not perform metric depth fusion. SLAM preview shows
recorded geometry and validated pose associations, not newly estimated trajectories.

Native CUDA/Mac parity remains open. Existing native staging and evidence are preserved while this user-requested workflow work is in progress.
