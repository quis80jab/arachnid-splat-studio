# Source-operation candidates: offline ready, new grant required

## Measured starting point

The tangent-only full Foundation was measured on Apple under requestd9c4236c…: two byte-identical reports, each162,022checks/1,668failures, all remaining failures interior depth gradients across33cases. Versus the original baseline it resolved3,742failed comparisons, retained1,586, and introduced82. All actual words, fixed criteria and failures are preserved in `../full-foundation-v1/`. Its device phase ended04:46:27.073027UTC, slot released, no live owned child. No new GPU or remote execution occurred here.

## Generic arithmetic diagnosis

`site_model.py` is an explicitly labeled binary32 hypothesis model derived from the earlier model; the unchanged control now matches **all80,079unique actual full-Foundation Apple output words**. Source-site ablations change one generic arithmetic operation class, not any fixture-dependent branch. Results compare against both immutable CUDA repeats with the original bounds:

| CPU hypothesis | Predicted failed comparisons |
|---|---:|
| Measured tangent-only path |1668|
| Reciprocal multiplication at expected-depth only |1668|
| Reciprocal multiplication at ray division only |1496|
| Reciprocal multiplication at depth-adjoint scale only |1224|
| Reciprocal multiplication at all float-division sites |1048|
| Dot-product FMA only |1668|
| Reciprocal multiplication plus dot FMA |1048|

These are **CPU predictions**, not new device results. The pinned source uses division in pixel_ray, expected_depth_at and accumulate_depth_normal_backward. Captured NVRTC PTX lowers these to `div.approx.ftz.f32`, with separate `rcp.approx.ftz.f32` inverse-alpha operations; the current Slang path measured as correctly rounded direct division. Static anchors: pinned normal_consistency_loss.cu:49–73,130–167,234–267; captured compiled.ptx:1203–1240,1424–1449,1472–1553. Pinned CUDA file SHA25677ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1.

`division-witnesses.json` shows the distinct rounding boundaries. For a source depth-adjoint-scale example, operands974234292/747420874 yield RN-division word1292137582 versus RN-reciprocal/product1292137581. For a ray example with focal length immediately below1, operands1069547520/1065353215 yield1069547521 versus1069547522. These are CPU witnesses, not captured NVIDIA scalar outputs. RN reciprocal multiplication is a grounded experiment for the fast-division path, **not a bit-exact implementation claim for NVIDIA rcp.approx**. Sqrt approximation remains unchanged and unproven.

The division-only candidate changes just the generic `divv` helper (on top of the existing tangent FMA). All other arithmetic and gather remain unchanged. `incremental-division.patch` is the narrow incremental patch; `candidate-from-baseline.patch` includes the original tangent correction.

## Generic accumulation diagnosis and second variant

Under the reciprocal-multiply CPU hypothesis, all524remaining receivers (1048comparisons across both CUDA repeats) receive contributions from multiple32-lane CUDA warps. Every one has some serial order compatible with **both** fixed captured repeats. Fixed center ascending/descending orders predict3572/3426failures; fixed warp ascending/descending then source direction predict1536/1532, worse than the existing direction gather's1048. These diagnostic schedules are authored hypotheses, not source-specified order guarantees; none is proposed as a production fix.

The pinned source instead performs `atomicAdd` from each center in +x,-x,+y,-y order. `atomic-candidate-v2/` implements that addition structure with core32-bit float-bit CAS atomics, using the division candidate's local contributions. It does not select a serial order to fit the oracle. Destination seeds are copied to **private GPU buffers**, atomic destinations are declared **ComputeReadWrite**, and caller publication still follows the existing global numerical-status check. Source barriers, alias checks, budgets, shape guards, stats/reduction, loss, refusal convention, and all public API fields remain unchanged. The existing accumulation entry name is retained for binary shader ABI compatibility; its new implementation is explicitly CAS, not deterministic gather.

CAS is linearizable addition but does **not** imply CUDA thread scheduling. It may fail the unchanged CUDA bounds. Both actual repeats and all failures/differences will be retained, without demanding fabricated repeat equality. No PriorDepth changes or claims are included.

A static review withdrew the first unexecuted preparation (`prepared/`, request37d3ae5f…) because the private atomic destinations were still taggedComputeWrite. The corrected source/controller/preparation are new files (`atomic-candidate-v2/`, `operation_probe_v2.py`, `prepared-v2/`); the withdrawn version remains immutable and has no device attempt. `preparation-review-v1.json` records the reason.

## Validation completed

- Both sets of five shaders compile and pass SPIR-V validation. The four non-accumulation modules are byte-identical between the new variants. Only the atomic accumulation module adds two compare-exchange and two atomic-read instructions. All float division instructions have numerator1; explicit tangent FMA count remains six in stats/gradient. No nativeFloat64 shader arithmetic added.
- Atomic C++ passes strict syntax checks; corrected atomic Foundation plus **unmodified parent comparator source** links in an isolated executable against current central libraries. This is not a central build and neither executable was invoked.
- Independent CPU rounding/CAS-mechanism checks pass22checks normally and22withASan/UBSan. They test two division-rounding witnesses and legal serial outcomes of concurrent additions; they are not GPU or CUDA scheduling evidence.
- Eight preparation tests pass in `preparation-tests-v2.log`. The retained first test log has one documentation-string case mismatch (`NOT` versus `not`), corrected only in the assertion; failed log and test revision retained. No numerical expectation, shader, source bound or GPU evidence changed to fix it.
- The earlier full-Foundation handoff's10tests refer to its `cpu-static-tests-v2.log`; its older8-test log remains intact. These are distinct historical test runs.

Independent ideal-math/long-double/Decimal/finite-difference evidence is unchanged and remains a **separate diagnostic** under the exact user choice: “Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.” The CUDA primary policy still requires zero failed comparisons. Neither candidate is qualified or integrated.

## Sealed request

Parent baseline: `e19d9063848acccfb2aab6239b4afb3224911703a89df35bdd96c7c31f29f8a3`.
Request: `/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2/prepared-v2/request.json`.
SHA256: `853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836`.
Admission: 1399input hashes, 12resolved aliases; same fixed two CUDA fixtures and unmodified comparator.
Atomic executable SHA256: `4de3a65f481884becdbb6736f7ed04297d9e86a9066ad556706c5042839a1306`.

One **Apple-only** attempt, **two declared variants × two repeats**, all119cases per child. No remote, central build, real-site job, installer, process inventory or adaptive retry. <=60s slot; hard30s total device deadline;256MiB Session ceiling per sequential child; <=468Foundation calls/2340compute dispatches total. This doubles the previous1170dispatch ceiling because it adds the control/atomic comparison. Max1056pixels per case. Reports<=16MiB each (four), logs<=256KiB total. Expected device phase6–12s; hard deadline applies regardless. Any structural failure stops remaining children, numerical exit1 is retained and proceeds only through the declared matrix. Every owned child is reaped; release marker written before offline packaging.

Read-only admission:

```sh
cd /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2
PYTHONDONTWRITEBYTECODE=1 python3 operation_probe_v2.py --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2/prepared-v2/request.json --request-sha256 853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836
```

**Do not execute without this request's new coordinator grant:**

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2/operation_probe_v2.py \
  --request /Users/ben/work/lichtfeld-normal-consistency-rounding-staging/source-ops-v2/prepared-v2/request.json \
  --request-sha256 853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836 \
  --execute-after-coordinator-grant
```

Expected release file: `prepared-v2/attempt/gpu-slot-release.json` (not present; no device attempt). Existing capture/evidence/fork/Studio/build files remain unmodified; masked CLI remains parked.
