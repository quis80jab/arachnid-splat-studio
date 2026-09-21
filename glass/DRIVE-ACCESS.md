# Google Drive access — 2026-09-20

## Current result

Drive browsing remains blocked by an OS-level `EPERM` while Studio reads the
synced folder. This is not an S3 broker, cloud billing, or missing-root error.
The failing root is:

`/Users/ben/Library/CloudStorage/GoogleDrive-ben@arachnidsys.com/My Drive`

Google Drive is running. Finder can list this root and its Captures folder.
The Studio server, launched under ChatGPT/Codex, can stat the folder but cannot
read its entries. Files & Folders in macOS Settings already shows Full Disk
Access for ChatGPT; a disabled permission toggle was not established as the
cause. Restarting Studio alone did not restore access. Restarting the host app
may refresh its access state but has not been tested, because it would interrupt
ongoing work. No permissions, accounts, ACLs, or privacy databases were changed.

## Implemented

- Probe directory opening and reading before declaring Drive ready.
- Distinguish denied access, missing mount, and other provider failures in status,
  listing, and import responses. Existing path validation remains in force.
- Replace the raw scandir error with readable recovery controls in Sources.
- Retry performs a fresh check. Recovery actions open only the configured folder,
  Google Drive, or the fixed macOS Files & Folders settings pane.
- Ignore stale source responses after switching providers or searches.

`GET /api/drive-check` reports `ready: false`, `code: DRIVE_ACCESS_DENIED`, and
`systemCode: EPERM` on this host. The corresponding list response is HTTP 403.
Recovery will be verified only when listing succeeds and a real capture imports
through the normal provider adapter.

## Verification

- `npm test`: 976 passed, 0 failed, 1 skipped (977 total).
- Focused source/import checks: 26 passed, including 16 new access/UI tests.
- Lifecycle checks: 6 passed, including process-group shutdown and import drain.
- A temporary readable Drive tree exercises the actual shared source registry:
  listing and SRT import preserve the source bytes.
- Live Chrome check on port 8798: Drive displays the recovery card; Retry rereads
  and retains the accurate denied state; Open Drive folder opens the configured
  root and reports success. No application JavaScript errors were reported.
- The user's existing tab and unsaved workspace were not reloaded or discarded.

The server was restarted with the patch. Existing browser tabs need a refresh
after preserving their workspace to load the new controls. A working simulated
mount and green tests do not establish restored access to the real Drive mount.

## File-picker recovery follow-up

Sources → Drive now offers **Choose capture files…** from the denied-access
panel. It opens the existing multiple-file picker synchronously in the click
gesture and imports chosen files into topic nodes (MCAP/bag) or Weave
(video/SRT). Browser-selected files remain labelled Local import: the browser
does not attest that they came from the configured Drive root.

`capture-upload.js` checks a bounded 64-byte prefix before starting the upload.
Unavailable File Provider files now show a readable download/access explanation
instead of only “Failed to fetch.” An unreadable selection allocates no server
import. An actual upload failure remains a failure, and cancellation during the
prefix read prevents upload. Failed MCAP/bag imports also surface their node
error through the upload caller.

The focused source/upload/import suite passes **33/33**. In a separate browser
session, selecting the known Drive SRT still failed at the browser read check;
this is not evidence of restored Drive access. Importing the real, fully local
18,914,591-byte `tank-real.mcap` succeeded through the same picker: six topic
nodes, the 256×192 color preview, and the ARKit pose track rendered without
application JavaScript errors. The copied recording's SHA-256 equals the
original. Evidence: `workspace/drive-picker-verification-20260920.json`,
`workspace/drive-picker-recovery.png`, and
`workspace/drive-picker-local-tank.png`.

Only static assets changed; no server or host-app restart was needed. Existing
user tabs and unsaved workspaces were not refreshed or replaced. A fresh tab
loads the controls; preserve an existing workspace before refreshing it.
Direct Drive listing still returns `DRIVE_ACCESS_DENIED` / `EPERM`. Testing a
host-app restart remains outstanding and would interrupt the active agents.

## Live follow-up — 2026-09-21 02:04 UTC

The live `/api/drive-check` still reports `ready:false`, `status:403`,
`systemCode:EPERM`. The user's open Tank workspace had unsaved changes and an
older source UI, which showed only the diagnostic text. It was not reloaded.
Switching that tab to Drive reproduced the denial without an application
JavaScript error.

A fresh Studio tab loaded the current code. Its workspace-recovery dialog was
closed with **Close workspace dialog**, not **Start empty**, preserving the
saved draft. The Drive panel now visibly offers **Choose capture files…**,
**Retry connection**, **Open Google Drive**, **Open Drive folder**, and
**Folder access settings**. No application JavaScript errors were reported.
This verifies the controls in the in-app browser, not restored Drive access.
The fresh tab is retained; the original workspace remains open and unchanged.

No host/server restart or privacy/ACL/account change occurred. The two native
training workers continue their independent tasks. A host-app restart is still
an untested recovery step, not a promised fix for this OS denial.

## Cloud API verified — 2026-09-21

The separate connected Google Drive API successfully authenticated as
`ben@arachnidsys.com` and listed the real Captures folder
`1eWfkt3I9o0Rx3CalMkh3-wOtxnvhE0pX`, including `8/29/26`, `100MEDIA`, and the
dated capture groups. This is live cloud metadata access, independent of the
denied local File Provider mount; no capture download was tested in this check.

Studio's current shared `lib/sources.mjs` adapter still calls local filesystem
listing/copy for `gdrive`. No Google Drive OAuth configuration was present in
Studio's environment or its documented secrets file (only key names/presence
were inspected; no values were printed). The Codex connector's authorization
is not an OAuth token exposed to the standalone Studio server.

The durable app fix is a directly authenticated Drive API adapter: list/search
folders with `files.list`, download recording bytes with `files.get?alt=media`
into Studio's import staging area, preserve Drive file identity/checksum in
provenance, then use the existing MCAP/topic import path. It requires Studio's
own OAuth setup and consent flow. Prefer a read-only browsing authorization for
the existing hierarchy; Google Picker plus per-file authorization is an
alternative with narrower access. This adapter is **not implemented yet**.

References: [files.list](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list),
[downloads](https://developers.google.com/workspace/drive/api/guides/manage-downloads),
[authorization scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth).
