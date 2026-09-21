# Original Apple executable, shader and startup library observations

New Apple jobs use the native `runtimeFileInventory: apple-runtime-files-v1`
capability when advertised. Studio invokes `--runtime-files-json` on its
configured binary before preparation; no HTTP request can provide the
descriptor, roots, binary or build identity.

`apple-training-runtime-provenance.mjs` validates the descriptor and observes
the executable and all declared renderer/training shader files using bounded,
no-follow, single-link streaming IO. The immutable original record is saved
as `runtime-provenance.json` beside the job. It includes SHA-256, file identity,
nanosecond stat observations and the native declaration. Checks before training
and after native exit withhold outputs if any original file changed. Cancelled
jobs also require this check before publishing a checkpoint.

Restoration authenticates the saved record against its job descriptor, retaining
it as historical evidence. It neither checks the current installation against
the historical runtime nor grants resume. Legacy jobs and executables are not
retroactively given original observations.

Limits: 256 files; 128 MiB executable; 16 MiB per shader; 384 MiB aggregate;
bounded streaming and per-root IO deadlines from the resume IO adapter. The
native list comes from actual renderer path resolution and CMake's training
shader outputs. Some listed shader foundations are not yet reachable training
features.

Native descriptors may additionally supply `startupLibraries` with schema
`apple-startup-libraries-v1`. It records dyld image names and loaded Mach-O UUIDs
before GPU initialization. Non-system library files are hashed and rechecked
alongside the primary inventory, including loaded-path alias resolution.
System shared-cache images remain metadata only. Late-loaded libraries and
loaded-memory-versus-file equality are not observed. The extension has a separate
budget of 64 file libraries, 128 MiB each, 256 MiB total, and at most 511 library
image records. Old descriptors still retain their original scope.

Remaining work: complete dynamic-library and Vulkan driver/OS identity, original process
loading evidence, exclusive writer/launch lease, and actual checkpoint admission.
This does not prevent an uncooperative writer changing and restoring bytes
between observations. `runtimeAttested` and `resumeAuthorized` remain false.

Verification: 258 runtime/source/orchestration tests pass (fake child tests do
not train). Actual native build
`efe39f2cb03ede87f622c6b9fa86b96498a58868fd0147ac30a46c7df35fe3f6`
declared 114 files totaling 4,775,500 bytes; original capture plus revalidation
took 1.27 seconds with Vulkan ICD loading disabled. Evidence is
`/Users/ben/work/lichtfeld-local-build/training-evidence/runtime-files-real-20260921.json`.

Full Studio regression: 1,399 passed, zero failed, one skipped (missing opt-in
real-rig recording), 27.18 seconds. Log: `workspace/apple-runtime-full-tests.log`.
Full native regression: 50/55 passed; the existing two exact SH codec and three
normal/depth-gradient gates still fail. This feature does not close them.

Current startup-library build:
`8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61`.
With invalid Vulkan ICD paths, real capture and revalidation observed 114 primary
files plus 5 startup library files (9,060,652 bytes) and 484 metadata-only system
images in 1.64 seconds. Record:
`/Users/ben/work/lichtfeld-local-build/training-evidence/startup-libraries-real-20260921.json`.
294 focused tests and the full Studio suite (1,435 passed, zero failed, one
missing-recording skip) pass. The native regression is now 54/59 targets with
the same five pre-existing failures. Studio was refreshed while idle and all
eight saved workspace records were unchanged. No training or resume was
automatically started by this refresh.
