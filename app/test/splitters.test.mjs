import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  LAYOUT_SPECS,
  clampSize,
  dragSize,
  layoutKey,
  readLayout,
  resolveSpec,
} from "../public/splitters.js";

const spec = { id: "inspector", min: 300, max: 800, dir: -1 };

test("a size is kept inside its pane's limits", () => {
  assert.equal(clampSize(500, spec), 500);
  assert.equal(clampSize(10, spec), 300);
  assert.equal(clampSize(5000, spec), 800);
  assert.equal(clampSize(420.6, spec), 421);
});

test("a size that is not a number is refused, not guessed", () => {
  for (const value of [null, undefined, "", "wide", NaN, {}]) {
    assert.equal(clampSize(value, spec), null);
  }
  assert.equal(clampSize(400, { min: 800, max: 300 }), null, "inverted limits");
  assert.equal(clampSize(400, {}), null, "no limits");
});

test("dragging toward a handle's own side grows its pane", () => {
  // The inspector's handle is on its left edge: dragging left widens it.
  assert.equal(dragSize(400, -120, spec), 520);
  assert.equal(dragSize(400, 120, spec), 280 < 300 ? 300 : 280);
  // The viewer's handle is below it: dragging down makes it taller.
  const viewer = { min: 140, max: 700, dir: 1 };
  assert.equal(dragSize(250, 90, viewer), 340);
  assert.equal(dragSize(250, -90, viewer), 160);
});

test("a drag can never collapse a pane past its minimum", () => {
  assert.equal(dragSize(400, 10000, spec), 300);
  assert.equal(dragSize(400, -10000, spec), 800);
});

test("a stored layout survives a round trip and drops what it does not know", () => {
  const specs = [spec, { id: "viewer", min: 140, max: 700, dir: 1 }];
  const stored = JSON.stringify({ inspector: 512, viewer: 300, ghost: 99 });
  assert.deepEqual(readLayout(stored, specs), { inspector: 512, viewer: 300 });
});

test("a size stored on a bigger screen is pulled back in, not dropped", () => {
  const specs = [spec];
  assert.deepEqual(readLayout('{"inspector":1600}', specs), { inspector: 800 });
});

test("unreadable storage boots to defaults instead of throwing", () => {
  for (const raw of ["", "{", "null", "[1,2]", undefined, 7]) {
    assert.deepEqual(readLayout(raw, [spec]), {});
  }
  assert.deepEqual(readLayout('{"inspector":"wide"}', [spec]), {});
});

test("layouts are keyed per site", () => {
  assert.equal(layoutKey("/a/site"), "arachnid.splat-studio.layout:/a/site");
  assert.notEqual(layoutKey("/a/site"), layoutKey("/b/site"));
  assert.equal(layoutKey(null), "arachnid.splat-studio.layout:default");
});

test("viewport-relative limits resolve to numbers a clamp can use", () => {
  for (const raw of LAYOUT_SPECS) {
    const live = resolveSpec(raw, { width: 1440, height: 900 });
    assert.ok(Number.isFinite(live.min) && Number.isFinite(live.max), `${raw.id} limits`);
    assert.ok(live.max > live.min, `${raw.id} has room to move`);
    assert.equal(typeof clampSize(live.min + 10, live), "number");
  }
});

test("even a phone-sized window leaves every pane a workable range", () => {
  for (const raw of LAYOUT_SPECS) {
    const live = resolveSpec(raw, { width: 900, height: 500 });
    assert.ok(live.max > live.min, `${raw.id} still has room at 900x500`);
  }
});

test("every spec has a handle in the markup and a variable in the stylesheet", () => {
  const dir = path.join(import.meta.dirname, "..", "public");
  const html = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  const css = fs.readFileSync(path.join(dir, "studio.css"), "utf8");
  for (const spec of LAYOUT_SPECS) {
    assert.ok(html.includes(`data-splitter="${spec.id}"`), `${spec.id} handle`);
    assert.match(css, new RegExp(`${spec.cssVar}:`), `${spec.cssVar} default`);
    assert.match(css, new RegExp(`var\\(${spec.cssVar}\\)`), `${spec.cssVar} used`);
  }
});
