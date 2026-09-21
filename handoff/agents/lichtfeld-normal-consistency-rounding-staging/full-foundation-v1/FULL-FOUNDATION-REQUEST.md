# Full Foundation tangent-FMA experiment: ready, not executed

The user resolved the acceptance conflict with this exact choice:

> Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.

`acceptance-policy.json` records the scoped change. Pinned CUDA behavior is the primary qualification criterion. Both immutable captured repeats and all existing field tolerances, metadata/numerical refusals, input-mutation checks, and explicit public-API gaps are unchanged. A candidate still needs zero failed primary checks to qualify. The independent objective, high-precision and finite-difference tests remain independent diagnostics with their original numeric bounds and results. The original native 144 failures were measured for the baseline; this is not a new candidate measurement. The disjoint depth[14] interval gap remains 3.0317807920277745e-5. Earlier reports saying to defer solely because of that conflict remain immutable historical evidence; this explicit user policy supersedes that deferral.

## Smallest next device experiment

Use the byte-identical existing parent public-API comparator and Foundation. Only its `--shader-dir` changes to the staged tangent-FMA candidate. No central build or comparator-source change. Run all 119 immutable fixture cases twice on Apple, each time comparing against both stored CUDA repeats. Preserve the four frozen-final API exclusions. This executes stats, finalize, gradient, loss, gather and output publication, unlike the earlier isolated local-contribution probe. Reports preserve every raw output word and all discrepancies. A numerical exit code 1 is a completed failed comparison, and still gets its predeclared repeat; a structural failure or timeout stops the attempt without retry.

The experiment changes only two generic tangent expressions to the already delivered positive-product FMA helper. It does not change dot-product contraction, division, sqrt, cross products, reductions, source validity rules, deterministic gather order, seeds, fixture identities or tolerances. No PriorDepth shader is in the patch or proposed device workload. The pinned CUDA helper is shared, but this request makes no new PriorDepth qualification claim.

The offline hypothesis has 1,668 failed depth-gradient comparisons across 33 cases, of which 526 are not explained by any enumerated serial-add order. Details are in `predicted-failure-focus.json`. These are predictions, not actual full-Foundation Apple results. If the device output confirms them, the next source-consistent investigation is the explicit PTX dot-product FMA order and approximate reciprocal/division sites. Captured PTX lines1497–1553 contain `mul`, `fma.rn.ftz.f32`, `add`, `rcp.approx.ftz.f32` and atomic add. RN reciprocal multiplication is only a CPU hypothesis, not an established implementation of NVIDIA approximate reciprocal. No adaptive second candidate will run under this request.

## Identity and limits

- Pin: `02f40876803a2cfb78c9602be2dc05a4e433280f`.
- Parent build: `efe39f2cb03ede87f622c6b9fa86b96498a58868fd0147ac30a46c7df35fe3f6`.
- Parent/copied comparator SHA256: `ed3ba4fa9d6723ecfe6bce5a7c307e58722c8235466282dd3c4fb32209c682c0`.
- Candidate Slang SHA256: `b13cee7913fa687dacdfb69fcc5083847d1a96f835cedd95908825c69069efad`.
- Pinned CUDA source SHA256: `77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1`.
- Request SHA256: `d9c4236cf2ef20569123d9472536f068987fc802170814bc294f31f6de0758ba`.
- 1339 source/compiler/runtime/artifact hashes and 12 resolved library/ICD aliases checked immediately before launch.
- Apple only; one attempt with two predeclared repeats. No remote access or device/process discovery.
- <=60s reserved slot, hard30s total device deadline across both children, each child reaped before the next.
- Existing unmodified comparator has a256MiB Session ceiling. Maximum fixture1056pixels; <=117 Foundation calls and585 compute dispatches per repeat, <=1170 total. These are conservative upper bounds including metadata refusals which dispatch nothing. This request does not reuse the earlier diagnostic's32MiB Session limit.
- Report monitoring limit16MiB each (two reports), aggregate logs256KiB. The stored initial full report is7,086,246bytes; prior central comparison time1.17s. Expected device work2–5s, with30s hard limit.
- Clear inherited Vulkan/MoltenVK/DYLD/preview overrides; use the previously admitted explicit MoltenVK ICD.
- On completion, refusal or timeout write `prepared/attempt/gpu-slot-release.json` immediately after owned-child reap. No actual attempt/release file exists yet. CPU controller mock tests create and delete separately named temporary directories; they are not device evidence.

## Validation performed without GPU

All five SPIR-V modules compile and pass `spirv-val`. Stats and gradient contain six explicit FMA instructions each; the other stages contain zero. No nativeFloat64 operation was introduced. The source audit proves the candidate differs from current parent shader bytes only at the two tangent expressions and helper include. The narrow patch is `prepared/candidate-only.patch`.

Ten CPU/static tests pass, including exact user-policy split, unchanged source/fixtures/tolerances, complete hash admission, shader validation records, refusal before child launch, mock numerical-failure retention across the designed repeat, mock timeout/reap/no-retry, and preservation of the completed earlier actual Apple probe. Mock process tests are explicitly not actual execution evidence. Logs: `cpu-static-tests-v2.log` (the earlier eight-test log is retained).

Read-only admission / CPU tests:

```sh
cd /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/full-foundation-v1
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_full_foundation_preparation
PYTHONDONTWRITEBYTECODE=1 python3 full_foundation_probe.py --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/full-foundation-v1/prepared/request.json --request-sha256 d9c4236cf2ef20569123d9472536f068987fc802170814bc294f31f6de0758ba
```

## Exact execution request — new coordinator grant required

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/full-foundation-v1/full_foundation_probe.py \
  --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/full-foundation-v1/prepared/request.json \
  --request-sha256 d9c4236cf2ef20569123d9472536f068987fc802170814bc294f31f6de0758ba \
  --execute-after-coordinator-grant
```

The request has not been executed. No GPU slot is held and no owned remote/device child is live. Masked CLI work is parked; its proposed staging directory was not created and no fork or Studio files were edited. Parent owns integration after the actual primary CUDA result; the current staged candidate is not yet qualified.
