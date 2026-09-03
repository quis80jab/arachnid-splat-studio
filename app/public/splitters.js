/**
 * Adjustable windows.
 *
 * Four panes had sizes baked into the stylesheet: the inspector column, the
 * capture drawer, the artifact viewer, and the stage bar. A 13" laptop and a
 * 32" display got the same 430px inspector and the same 250px viewer, and a
 * user reading a splat could not trade the drawer for more of it. Each of
 * those edges is now a drag handle: drag to resize, double-click to put it
 * back, and the size is remembered per site.
 *
 * The arithmetic lives here, pure, because that is the part worth pinning:
 * a clamp that silently lets a pane collapse to nothing, or a stored size
 * that survives a screen change and leaves a pane off the edge, is the sort
 * of bug you only find by resizing a window at the wrong moment.
 */

/** localStorage key. Sizes are per site — a survey site and a hangar scan
 *  want different room, and they are different projects. */
export function layoutKey(site) {
  return `arachnid.splat-studio.layout:${site || "default"}`;
}

/** Keep a size inside its pane's limits. Garbage in gives you the default. */
export function clampSize(value, spec) {
  // `Number(null)` and `Number("")` are both 0, which would clamp a missing
  // size confidently to the pane's minimum. Absent is absent.
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  const min = Number(spec?.min);
  const max = Number(spec?.max);
  if (!Number.isFinite(min) || !Number.isFinite(max) || max < min) return null;
  return Math.round(Math.min(max, Math.max(min, n)));
}

/**
 * The size a drag lands on. `dir` is which way the handle grows its pane:
 * the inspector's handle is on its left edge, so dragging left (-dx) makes it
 * wider and its dir is -1.
 */
export function dragSize(startSize, delta, spec) {
  return clampSize(startSize + delta * (spec?.dir ?? 1), spec);
}

/**
 * Read a stored layout back. Unknown keys are dropped, out-of-range sizes are
 * pulled back inside the current limits rather than discarded (the window may
 * simply be smaller today), and unparseable storage yields an empty layout
 * instead of throwing on boot.
 */
export function readLayout(raw, specs = []) {
  let parsed = raw;
  if (typeof raw === "string") {
    try {
      parsed = JSON.parse(raw);
    } catch {
      return {};
    }
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
  const out = {};
  for (const spec of specs) {
    const size = clampSize(parsed[spec.id], spec);
    if (size !== null) out[spec.id] = size;
  }
  return out;
}

/** Resolve a spec's min/max against the current viewport. */
export function resolveSpec(spec, view = { width: 1440, height: 900 }) {
  return {
    ...spec,
    min: typeof spec.min === "function" ? spec.min(view) : spec.min,
    max: typeof spec.max === "function" ? Math.round(spec.max(view)) : spec.max,
  };
}

/**
 * The shell's four adjustable edges. `measure` reads the pane's real size at
 * pointer-down instead of parsing the CSS variable, so a drag continues from
 * what is on screen even when the pane is still at its stylesheet default.
 */
export const LAYOUT_SPECS = [
  {
    id: "inspector",
    cssVar: "--inspector-w",
    axis: "x",
    dir: -1,
    min: 300,
    max: (view) => Math.max(360, Math.min(860, view.width * 0.62)),
    target: ".inspector",
    dimension: "width",
  },
  {
    id: "feeds",
    cssVar: "--feeds-h",
    axis: "y",
    dir: -1,
    min: 180,
    max: (view) => Math.max(220, view.height - 150),
    target: "#feeds-drawer",
    dimension: "height",
  },
  {
    id: "viewer",
    cssVar: "--viewer-h",
    axis: "y",
    dir: 1,
    min: 140,
    max: (view) => Math.max(200, view.height - 220),
    target: "#viewer",
    dimension: "height",
  },
  {
    id: "stage-bar",
    cssVar: "--stage-bar-h",
    axis: "y",
    dir: -1,
    min: 48,
    max: 220,
    target: ".stage-bar",
    dimension: "height",
  },
];

/**
 * Bind the handles. Every `[data-splitter="<id>"]` element in the document
 * drives its spec, so a pane can carry a handle in more than one place (the
 * capture drawer and the model drawer share one height).
 */
export function mountSplitters({
  specs = LAYOUT_SPECS,
  site = null,
  storage = globalThis.localStorage,
  doc = globalThis.document,
  onResize = null,
} = {}) {
  const root = doc?.documentElement;
  if (!root) return { apply() {}, sizes: () => ({}) };
  const key = layoutKey(site);
  const view = () => ({ width: globalThis.innerWidth || 1440, height: globalThis.innerHeight || 900 });

  let sizes = {};
  try {
    sizes = readLayout(storage?.getItem(key), specs.map((spec) => resolveSpec(spec, view())));
  } catch {
    sizes = {};
  }

  function persist() {
    try {
      storage?.setItem(key, JSON.stringify(sizes));
    } catch {
      /* Private windows and full disks are not a reason to refuse a resize. */
    }
  }

  function apply() {
    for (const spec of specs) {
      const size = sizes[spec.id];
      // No stored size means no inline override: the pane keeps whatever the
      // stylesheet says, which is also what a double-click resets it to.
      if (size == null) root.style.removeProperty(spec.cssVar);
      else root.style.setProperty(spec.cssVar, `${size}px`);
    }
    onResize?.();
  }

  function measure(spec) {
    const el = doc.querySelector(spec.target);
    if (!el) return sizes[spec.id] ?? resolveSpec(spec, view()).min;
    const rect = el.getBoundingClientRect();
    return spec.dimension === "width" ? rect.width : rect.height;
  }

  function startDrag(spec, event) {
    if (event.button !== 0) return;
    event.preventDefault();
    const live = resolveSpec(spec, view());
    const start = measure(spec);
    const origin = spec.axis === "x" ? event.clientX : event.clientY;
    doc.body.classList.add("splitting", `splitting-${spec.axis}`);
    const move = (next) => {
      const delta = (spec.axis === "x" ? next.clientX : next.clientY) - origin;
      const size = dragSize(start, delta, live);
      if (size === null) return;
      sizes[spec.id] = size;
      root.style.setProperty(spec.cssVar, `${size}px`);
      onResize?.();
    };
    const up = () => {
      globalThis.removeEventListener("pointermove", move);
      globalThis.removeEventListener("pointerup", up);
      doc.body.classList.remove("splitting", `splitting-${spec.axis}`);
      persist();
      onResize?.();
    };
    globalThis.addEventListener("pointermove", move);
    globalThis.addEventListener("pointerup", up);
  }

  function reset(spec) {
    delete sizes[spec.id];
    root.style.removeProperty(spec.cssVar);
    persist();
    onResize?.();
  }

  for (const spec of specs) {
    for (const handle of doc.querySelectorAll(`[data-splitter="${spec.id}"]`)) {
      handle.addEventListener("pointerdown", (event) => startDrag(spec, event));
      handle.addEventListener("dblclick", () => reset(spec));
      handle.title = "Drag to resize · double-click to reset";
    }
  }

  // A stored size can outlive the screen it was chosen on. Re-clamp against
  // the window that exists now rather than leaving a pane off the edge.
  globalThis.addEventListener("resize", () => {
    let changed = false;
    for (const spec of specs) {
      if (sizes[spec.id] == null) continue;
      const clamped = clampSize(sizes[spec.id], resolveSpec(spec, view()));
      if (clamped !== sizes[spec.id]) {
        sizes[spec.id] = clamped;
        changed = true;
      }
    }
    if (changed) apply();
    onResize?.();
  });

  apply();
  return { apply, reset, sizes: () => ({ ...sizes }) };
}
