# Unit manifest — 22 design docs

Model: **O5** = Opus 5 (broad strokes/overviews), **4.8** = Opus 4.8 (finer work).

| # | Doc | Model | One-line |
|---|-----|-------|----------|
| 1 | `docs/00-overview/vision-and-architecture.md` | O5 | New-version vision + full block diagram; why current pipeline fails; Brush retired. |
| 2 | `docs/00-overview/lichtfeld-subcomponent-inventory.md` | O5 | Complete map of every LichtFeld `src/` module. The "figure out all subcomponents" deliverable. |
| 3 | `docs/00-overview/how-the-five-references-fit.md` | O5 | How the five references compose into one pipeline. |
| 4 | `docs/00-overview/pipeline-and-gates.md` | O5 | End-to-end `splat_all_v2` flow, output contract, gates table. |
| 5 | `docs/00-overview/FUTURE-metal-port.md` | O5 | Metal port tagged for later — condensed strategy + blockers, out of scope now. |
| 6 | `docs/10-lichtfeld/training-losses-hookpoints.md` | 4.8 | depth/mask/normal/bilateral/MCMC as supervision hookpoints; strategy choice. |
| 7 | `docs/10-lichtfeld/io-and-dataset-contract.md` | 4.8 | How our sidecars feed LichtFeld loaders; `.licht`; export formats. |
| 8 | `docs/10-lichtfeld/automation-console-integration.md` | 4.8 | nanobind hooks + MCP + CLI → `splat_all_v2` + stripped viewer load (PLY/splat, thermal toggle). |
| 9 | `docs/10-lichtfeld/deploy-lichtfeld-cuda-l4.md` | 4.8 | Build & run LichtFeld CUDA on L4 as the trainer; golden runs = future parity oracle. |
| 10 | `docs/20-references/glob3r-approach.md` | 4.8 | Glob3r global SfM w/ 3D-foundation priors; released-parts reproduction. |
| 11 | `docs/20-references/glob3r-integration.md` | 4.8 | `gsfm.py` stages, COLMAP-DB interfaces, reuse `vggt_run.py`, gates. |
| 12 | `docs/20-references/nsl-slam-approach.md` | 4.8 | Depth-centric SLAM, neural structured-light, mono-prior fusion. |
| 13 | `docs/20-references/nsl-slam-integration.md` | 4.8 | Depth-primary path (D455/iPad), depth de-bowing, 46cm→≤15cm target. |
| 14 | `docs/20-references/prism-vo-approach.md` | 4.8 | Photometric sliding-window BA, joint pose+inv-depth, metric scale. |
| 15 | `docs/20-references/prism-vo-integration.md` | 4.8 | Photometric pose polish, gauge held by GPS/ARKit priors, metric anchoring. |
| 16 | `docs/20-references/gaussianwrapping-approach.md` | 4.8 | Gaussians as oriented surface elements, occupancy isosurface, PAM. |
| 17 | `docs/20-references/gaussianwrapping-integration.md` | 4.8 | Occupancy-field meshing (CUDA on L4), spatial hash, PAM descent, mesh v2. |
| 18 | `docs/20-references/come-approach.md` | 4.8 | Confidence framework, color/normal variance losses, FMT. |
| 19 | `docs/20-references/come-integration.md` | 4.8 | Confidence-weighted depth scheduling, per-gaussian accumulators, FMT vs TSDF. |
| 20 | `docs/30-pipeline/meshing-pipeline.md` | 4.8 | Unifies GaussianWrapping+CoMe: v1 TSDF → v2 occupancy+FMT+PAM; exit metrics. |
| 21 | `docs/30-pipeline/thermal-ride-along.md` | 4.8 | Thermal as appearance on RGB geometry: v0 offline projection, v1 gaussian channel. |
| 22 | `docs/30-pipeline/parity-and-e2e-verification.md` | 4.8 | Gates, reuse wall_metric/mesh_chamfer, e2e proof in stripped viewer with thermal on/off. |
