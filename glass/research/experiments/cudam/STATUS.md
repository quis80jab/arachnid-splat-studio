CUDAM sidecar, 2026-09-11 local time. Work in progress.

- Current upstream pinned to 8ca0c3b728770ac68f9af8c1462c35d14fb957a0.
- Stock install and both entrypoints fail; minimal import repair reaches absent CUDANode / CUDAKernel AST definitions. No source-to-Metal vector translation achieved.
- Real Apple M1 Pro execution: exact upstream emitted SIMD helper literal fails numerical mixed-lane ballot/all/any and all four shuffle checks. Logs/gpu_upstream_helpers.log has every case and first differing output.
- Unqualified helper invocation also fails Metal compile due ambiguous simd_ballot/all/any overloads.
- A separately authored, restricted helper correction passes nine full-group GPU cases. This is component repair evidence, NOT working CUDAM translation.
- Handwritten vector hardware control passes seven lengths (1,31,32,33,127,257,1025) exactly with sentinel guards. NOT CUDAM-generated code.
- Finishing reproducible scripts, fail-closed patch and machine-readable report. No app/LichtFeld/system changes.
