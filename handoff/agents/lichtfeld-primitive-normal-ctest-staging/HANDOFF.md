# Retained native comparison reports

`run_mac_comparison.py` gives each native comparison a fresh private directory
under a caller-selected report root and appends `--report` with a new absolute
path. This matches the primitive-normal comparator's exclusive-create contract
and allows CTest reruns without overwriting prior evidence.

The wrapper preserves the comparator's numerical exit status. A missing, empty,
linked or oversized report cannot become a successful test. Child stdout/stderr
stay in `process.log`; the console receives its final 8 KiB and the evidence
path. A deadline, excessive output or signal stops and reaps the owned process
group. `attempt.json` retains the exit code, report hash, elapsed time and reason.
There is no automatic retry and no change to numerical acceptance.

Example integration after actual CUDA fixture review:

```cmake
add_test(NAME mac_primitive_normal_cuda
    COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_mac_comparison.py"
        --reports-dir "${CMAKE_BINARY_DIR}/comparison-reports"
        --name primitive-normal-cuda --timeout 120 --
        "$<TARGET_FILE:lichtfeld_mac_primitive_normal_cuda_test>"
        --shader-dir "${CMAKE_BINARY_DIR}/training-shaders")
```

Verified on 2026-09-21: nine CPU-only subprocess tests pass in 1.45 s. They cover
repeat preservation, native numeric failure/refusal, absent/empty/symlinked
reports, time/output bounds, signal cleanup and invalid admission. The fake
children do not initialize a GPU or stand in for a native comparison. Central
native files/build were not changed by preparation.
