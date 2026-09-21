# Static SLAM / viewer rail review

## Resolution — 2026-09-21 UTC

All eight findings below were fixed and regression-tested after this review. They are
retained as the original defect record; the quoted locations and hashes describe the
pre-fix sources.

1. CameraInfo requires the selected stream's verified identity, including `image_rect`
   and native librealsense names; unrelated or ambiguous calibration is refused.
2. Supported K-only calibration is normalized before validation.
3. Native Transform poses use ordinal pairing only for the proven matching-count,
   physical-order producer profile. Decimated bags remain explicitly unpaired.
4. Rail selection compares the effective depth topic and source identity.
5. Overview cancellation has an invocation-specific revision token.
6. Result discovery has its own revision token and explicit failure state.
7. A loaded result removed from the verified inventory is unloaded; highlighted and
   actually rendered result state are separate.
8. Frame loads coalesce pending reads and bound the cache; the rail queues only the
   newest pending playhead request while a frame is decoding.

The follow-up also restricts RGB to a unique matching camera/device-family stream;
foreign or ambiguous color uses a depth heatmap. The SLAM adapter suite passed 62/62,
and parent asynchronous, first-frame and viewer tests passed. Real Tank MCAP and native
S3 iPad bag browser checks are documented in `UI-NODE-WORKFLOW-VERIFICATION.md`.

## Original review

Scope: `slam-preview-data.js`, `viewer-rail.js`, `viewer-rail-state.js`, with read-only inspection of their immediate decoder, graph event, renderer, and artifact-serving contracts. No parent source edits, browser/UI execution, network requests, server restart, GPU work, or real-recording mutation. The deliberately disabled mesh methods are excluded.

Validation: bounded Node in-memory fixtures exercised the actual exported SLAM helpers. Additional Node checks extracted the actual overview, refresh, and selection function bodies from `viewer-rail.js` and supplied deferred promises and plain state objects; these are control-flow reproductions, **not rendered UI tests**. No regression test files were added. Findings below are defects, not completed fixes.

Reviewed source SHA-256:

| File | SHA-256 |
| --- | --- |
| `slam-preview-data.js` | `ee4f296e026639ceea49e9e060800b35e85cb9eb44b664d9eeb9b3fdac1e8ef4` |
| `viewer-rail.js` | `abda04bf440a83f67e40edc69436f5827ae28f51ed6c25dfecfecb2543703b0b` |
| `viewer-rail-state.js` | `e10694c22817dce72386a650a36dabe9cfc6c27b538a2d9fe512553033bcd534` |

## 1. P1 — Calibration fallback silently selects another depth camera

Location: [slam-preview-data.js:16](/Users/ben/work/splat-glass-mockup/slam-preview-data.js:16), especially the fallback on line 17.

The namespace reduction omits the common `image_rect` suffix. When the namespace match fails, it accepts the first CameraInfo containing `depth`, or the sole CameraInfo regardless of identity. This can pair a selected depth stream with a different camera's valid calibration. Matching dimensions do not protect against different focal lengths or principal points, so the point cloud is silently deprojected incorrectly.

**Repro:** put these channels in insertion order: `/device/depth2/image_rect` (DepthImage), `/device/depth1/camera_info` (CameraInfo), `/device/depth2/camera_info` (CameraInfo). Call `previewChannels(source, '/device/depth2/image_rect')`. **Observed:** `.info.topic` is `/device/depth1/camera_info`, despite the correct depth2 calibration being present. Giving both calibrations the same image size, but fx=1 and fx=2 respectively, avoids the downstream dimension guard while producing different x coordinates.

Fix direction: route calibration by a verified stream association; normalize supported image suffixes and refuse ambiguous/foreign fallbacks. Do not treat matching dimensions or a unique unrelated CameraInfo as proof of calibration identity.

## 2. P2 — Valid K-only MCAP CameraInfo is rejected

Location: [slam-preview-data.js:63](/Users/ben/work/splat-glass-mockup/slam-preview-data.js:63).

`decodeMessage()` returns the decoded JSON object, but this path immediately requires scalar fx/fy/cx/cy. The existing MCAP calibration decoder explicitly supports a row-major `K` matrix in [reader/scan-viewer.js:1391](/Users/ben/work/splat-glass-mockup/reader/scan-viewer.js:1391). The new path bypasses that supported normalization.

**Repro:** return `{width:1,height:1,K:[1,0,0,0,1,0,0,0,1]}` for an `arachnid.sensor.CameraInfo` message and supply a valid one-pixel Z16 depth stream. **Observed:** `createSlamSource()` rejects with `Depth CameraInfo is invalid`; the existing `decodeMcapCameraInfo()` accepts the exact same JSON and returns fx=fy=1, cx=cy=0.

Fix direction: apply the established calibration normalization before validation, preserving missing/invalid-value refusal rather than supplying guessed intrinsics.

## 3. P2 — Raw librealsense Transform poses lose the existing ordinal pairing contract

Location: [slam-preview-data.js:71](/Users/ben/work/splat-glass-mockup/slam-preview-data.js:71), pose lookup on line 77.

All poses are paired by message timestamp with a 150 ms gate. The existing `ScanViewer.poseFor()` documents why native `geometry_msgs/Transform` bag streams need lock-step ordinal pairing: their record clocks can be librealsense sentinel/chunk times, not image acquisition times ([reader/scan-viewer.js:1800](/Users/ben/work/splat-glass-mockup/reader/scan-viewer.js:1800)). `readBagMessage()` returns those authoritative record times. Constructing a one-frame/one-pose ScanViewer after timestamp selection cannot recover the original correspondence.

**Repro:** a supported bag source has two depth frames at 1000 and 2000 ms and two recorded Transform poses with translations x=0 and x=1, both indexed at the `2^29 ns` sentinel (536.870912 ms). Ask for depth frame 1. **Observed:** the new source returns `pose:null` although ordinal pose 1 exists. Overview then refuses the recording. When sentinel/chunk times happen to fall within the gate, timestamp selection can instead reuse the wrong pose.

Fix direction: distinguish the verified native lock-step producer contract from real timestamped pose streams. Restore appropriate ordinal correspondence only for the former; do not apply index pairing to arbitrary independent pose topics.

## 4. P2 — Selecting a different depth topic in the same capture retains the old source

Location: [viewer-rail.js:117](/Users/ben/work/splat-glass-mockup/viewer-rail.js:117), early return on line 119.

The selection identity consists only of `capture.id`. Graph `focusRecord()` emits `studio-recording-selected` with a new `detail.topic` for topic selections ([graph-main.js:143](/Users/ben/work/splat-glass-mockup/graph-main.js:143)). The rail ignores that event when its capture ID is unchanged, so selecting another camera's depth topic continues displaying the first camera. The explicitly forced SLAM-node event bypasses this guard, but ordinary topic selection does not.

**Repro:** select `/cameraA/depth/image_raw`, then `/cameraB/depth/image_raw` from the same capture through ordinary graph focus. In the extracted real `selectCapture()` function, pass the same capture ID and a different topic/source. **Observed:** zero calls to `createSlamSource()`; the previous `slam` is retained.

Fix direction: include the effective depth topic and relevant source identity in selection equality. Preserve the existing generation guard for stale asynchronous opens.

## 5. P2 — Stop followed by Overview revives the cancelled loop and stops its replacement

Location: [viewer-rail.js:78](/Users/ben/work/splat-glass-mockup/viewer-rail.js:78), loop guards at lines 82–86 and cleanup at line 90.

Overview cancellation uses one shared boolean. Stop sets it false; immediately starting another overview sets it true again while the first loop can still await a frame or renderer. Both loops share the capture generation. The old loop therefore passes its cancellation check, renders old work, and its `finally` sets the new loop's running flag false.

**Repro:** defer the first `s.frame()` promise in overview A; press Stop and start overview B for the same capture; then resolve A's frame before B's. **Observed in the actual extracted handler:** cancelled A rendered its two samples `[10,11]`, reset `overviewRunning=false`, and B rendered no samples when its promise resolved. This is reproducible without timing guesses by controlling the frame promises.

Fix direction: give each overview invocation its own revision/cancellation token. Only the currently owned run may render or change shared controls in `finally`.

## 6. P2 — Older refresh responses overwrite newer SuperSplat results

Location: [viewer-rail.js:105](/Users/ben/work/splat-glass-mockup/viewer-rail.js:105), generation check at line 108.

Refresh guards against capture changes, but not another refresh for the same capture. Initial discovery and the enabled Refresh button can overlap. A slower older Apple-job response replaces the newer `choices` and selector state.

**Repro:** start refresh A and defer its Apple-jobs response; start refresh B and return verified job `new`; then resolve A with its earlier verified job `old`. **Observed:** choices first contain `new`, then lose `new` and contain `old`, although the capture never changed.

Fix direction: add a refresh-request revision, checked after each asynchronous boundary and in the failure branch, separately from capture generation.

## 7. P2 — Refresh leaves a no-longer-verified loaded artifact attached to a different selector entry

Location: [viewer-rail.js:109](/Users/ben/work/splat-glass-mockup/viewer-rail.js:109) through line 113; loaded identity is assigned at line 93.

When refresh removes the currently loaded Apple job from `choices`, it rebuilds the selector but does not clear `selectedSplat` or the iframe. This occurs when the server rejects a changed/missing artifact, or when an Apple-job request fails: `Promise.allSettled()` currently turns that failed request into an empty job list. The old artifact remains visible while the selector points at another result and the status can advertise a count of verified results. With no results, the old iframe still remains. Subsequent renderer messages for the removed selection are ignored because `choices.find()` no longer finds it.

**Repro:** load verified Apple job A. Next refresh returns the valid CUDA parent run and no longer returns A. **Observed in the extracted refresh:** selector value becomes the CUDA run ID while `selectedSplat` and the existing iframe remain A. This does not bypass server artifact validation; it is stale client display/identity after the validated inventory changes.

Fix direction: reconcile loaded identity with the new verified inventory, unloading or explicitly marking a retained stale result. Preserve a distinct discovery-error state rather than interpreting failed job discovery as successful absence. Keep loaded artifact identity separate from a merely highlighted, not-yet-loaded selector option.

## 8. P2 — Frame cache does not coalesce pending loads; superseded requests continue decoding

Location: [slam-preview-data.js:65](/Users/ben/work/splat-glass-mockup/slam-preview-data.js:65) through line 80; caller [viewer-rail.js:63](/Users/ben/work/splat-glass-mockup/viewer-rail.js:63).

The cache is populated only after all asynchronous depth/color/pose work completes. Repeated playhead events that map to the same uncached depth index each start another read/decode and construct another ScanViewer. `frameRevision` discards obsolete display results but does not cancel or coalesce that work. This is reachable when the viewed color/other topic has a higher rate than depth or users scrub faster than a large bag chunk can be decoded. The eight-entry cache bound only limits completed entries, not pending decodes.

**Repro:** defer `source.indexedMessage(depthId,0)`, then call `frame(0)` twice before resolving either read. **Observed:** two depth reads start immediately and the two promises produce distinct ScanViewer objects for the same frame. More simultaneous calls repeat this work without a pending-request bound. On the real bag adapter, serial chunk work can consequently queue obsolete requests and delay the newest selection.

Fix direction: cache/coalesce the pending promise by frame index, evict rejected entries, and prevent disposed sources from repopulating their completed cache. Consider a bounded newest-frame scheduling policy at the display caller for distinct superseded indexes.

## Verification boundary

All eight reproductions above were checked with local in-memory inputs or extracted actual control flow; none used network, DOM/browser execution, GPU, or actual recording mutations.

No separate defect was established in `viewer-rail-state.js` itself within this bounded pass. The artifact server revalidates the PLY/report identity, and the window-message handler checks current iframe source and origin; finding 7 concerns stale loaded client state rather than a demonstrated foreign-file access. Full renderer qualification and parent integration tests remain outside this review.
