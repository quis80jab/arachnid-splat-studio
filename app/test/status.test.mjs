import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  POLL_IDLE_MS,
  POLL_RUNNING_MS,
  TONES,
  anyRunning,
  pollDelay,
  statusLabel,
  statusTone,
} from "../public/status.js";
import { STATUS_LABEL } from "../public/output-report.js";

test("every server status paints one of the four tones", () => {
  for (const status of Object.keys(STATUS_LABEL)) {
    assert.ok(TONES.includes(statusTone(status)), `${status} has a tone`);
  }
});

test("green is produced work, orange is work in flight, red is failure", () => {
  assert.equal(statusTone("done"), "live");
  assert.equal(statusTone("ready"), "live");
  assert.equal(statusTone("running"), "busy");
  assert.equal(statusTone("failed"), "failed");
  assert.equal(statusTone("idle"), "idle");
});

test("an unknown status is dim, never green and never blinking", () => {
  for (const value of ["", null, undefined, "queued-remote", "weird"]) {
    assert.equal(statusTone(value), "idle");
  }
});

test("status matching is case-insensitive", () => {
  assert.equal(statusTone("RUNNING"), "busy");
  assert.equal(statusLabel("Done"), "DONE");
});

test("labels say what happened; ready reads as LIVE because it is rendered", () => {
  assert.equal(statusLabel("ready"), "LIVE");
  assert.equal(statusLabel("running"), "RUNNING");
  assert.equal(statusLabel("failed"), "FAILED");
  assert.equal(statusLabel(undefined), "IDLE");
  assert.equal(statusLabel("queued-remote"), "QUEUED-REMOTE");
});

test("the poll speeds up only while a stage is actually running", () => {
  const quiet = [{ id: "a", status: "done" }, { id: "b", status: "idle" }];
  const busy = [{ id: "a", status: "done" }, { id: "b", status: "running" }];
  assert.equal(anyRunning(quiet), false);
  assert.equal(anyRunning(busy), true);
  assert.equal(pollDelay(quiet), POLL_IDLE_MS);
  assert.equal(pollDelay(busy), POLL_RUNNING_MS);
  assert.equal(pollDelay(undefined), POLL_IDLE_MS);
  assert.ok(POLL_RUNNING_MS < POLL_IDLE_MS);
});

test("the stylesheet defines each tone and blinks only the busy one", () => {
  const css = fs.readFileSync(
    path.join(import.meta.dirname, "..", "public", "studio.css"),
    "utf8"
  );
  assert.match(css, /@keyframes status-blink\b/);
  assert.match(css, /\.status-dot\.live \{[^}]*var\(--live\)/);
  assert.match(css, /\.status-dot\.failed \{[^}]*var\(--armed\)/);
  assert.match(css, /\.status-dot\.busy \{[^}]*animation: status-blink/);
  assert.ok(
    !/\.status-dot\.live \{[^}]*animation/.test(css),
    "a finished stage never blinks"
  );
  assert.match(css, /prefers-reduced-motion: reduce/);
  const reduced = css.slice(css.indexOf("prefers-reduced-motion: reduce"));
  assert.match(reduced, /animation: none/);
});
