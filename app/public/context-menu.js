/**
 * NODE CONTEXT MENU — right-click a stage and act on it where you are.
 *
 * The inspector already holds every one of these actions, but only for the
 * ONE node it is showing, and only after a click that scrolls the operator
 * away from the graph. This puts the same actions on the node itself:
 *
 *   SETTINGS / TWEAK…   select the node and put the caret in its params
 *   RUN                 the node alone
 *   RUN FROM HERE       this node and everything downstream, in order,
 *                       stopping at the first failure
 *   CLEAR OUTPUTS…      delete what this stage wrote AND its `.done`, after
 *                       showing exactly what will go (server-side safety
 *                       list — lib/clear-outputs.mjs)
 *   OPEN OUTPUTS        the inspector's OUTPUT tab
 *   CHOOSE MODEL…       segment only — the picker in model mode
 *
 * `openNodeMenu(nodeId, x, y)` is the entry point; the canvas binds it to
 * contextmenu, and any other stage surface (a bottom-bar chip) can call it.
 *
 * The top half of this file is pure and node-testable; the browser UI below
 * only touches `document` inside function bodies.
 */

// ---------------------------------------------------------------------------
// Menu model (pure)
// ---------------------------------------------------------------------------

/** Stages with no outputs of their own — nothing to clear, nothing to run. */
const NO_OUTPUT_STAGES = new Set(["viewer"]);

/**
 * The menu for one node. Every entry is always PRESENT; an entry that cannot
 * act is disabled and says why, because a menu that changes shape per node
 * teaches the operator nothing about what a stage can do.
 */
export function nodeMenuItems(node, { downstream = [], running = false } = {}) {
  if (!node) return [];
  const runnable = Boolean(node.run);
  const chain = downstream.filter((id) => id !== node.id);
  const items = [
    { id: "settings", label: "SETTINGS / TWEAK…", enabled: true },
    { id: "sep-run", separator: true },
    {
      id: "run",
      label: "RUN",
      enabled: runnable && !running,
      reason: !runnable ? `${node.id} has no runner` : running ? "a job for this stage is already running" : null,
    },
    {
      id: "run-from-here",
      label: chain.length ? `RUN FROM HERE (${chain.length + (runnable ? 1 : 0)} STAGES)` : "RUN FROM HERE",
      enabled: runnable && !running && chain.length > 0,
      reason: !runnable
        ? `${node.id} has no runner`
        : running
          ? "a job for this stage is already running"
          : !chain.length
            ? "nothing downstream of this stage"
            : null,
      chain: runnable ? [node.id, ...chain] : chain,
    },
    { id: "sep-out", separator: true },
    {
      id: "clear-outputs",
      label: "CLEAR OUTPUTS…",
      danger: true,
      enabled: runnable && !NO_OUTPUT_STAGES.has(node.id) && !running,
      reason: NO_OUTPUT_STAGES.has(node.id) || !runnable ? `${node.id} writes no outputs of its own` : running ? "a job for this stage is running" : null,
    },
    { id: "open-outputs", label: "OPEN OUTPUTS", enabled: true },
  ];
  if (node.id === "segment") {
    items.push({ id: "sep-model", separator: true });
    items.push({ id: "choose-model", label: "CHOOSE MODEL…", enabled: true });
  }
  return items;
}

/**
 * This node and everything reachable from it, in an order that never runs a
 * stage before something it depends on. Kahn over the induced subgraph, so a
 * diamond (georef and depth both into train) runs train last exactly once;
 * a cycle cannot stall the walk because only nodes actually emitted are
 * removed and the remainder is appended in discovery order.
 */
export function downstreamOrder(graph, nodeId) {
  const edges = (graph?.edges || []).filter((edge) => Array.isArray(edge) && edge.length === 2);
  const out = new Map();
  for (const [from, to] of edges) {
    if (!out.has(from)) out.set(from, []);
    out.get(from).push(to);
  }
  // Reachable set, discovery order.
  const reachable = [];
  const seen = new Set([nodeId]);
  const queue = [nodeId];
  while (queue.length) {
    const current = queue.shift();
    reachable.push(current);
    for (const next of out.get(current) || []) {
      if (seen.has(next)) continue;
      seen.add(next);
      queue.push(next);
    }
  }
  const inSet = new Set(reachable);
  const indegree = new Map(reachable.map((id) => [id, 0]));
  for (const [from, to] of edges) {
    if (!inSet.has(from) || !inSet.has(to)) continue;
    indegree.set(to, (indegree.get(to) || 0) + 1);
  }
  const order = [];
  const ready = reachable.filter((id) => (indegree.get(id) || 0) === 0);
  while (ready.length) {
    const id = ready.shift();
    order.push(id);
    for (const next of out.get(id) || []) {
      if (!inSet.has(next)) continue;
      indegree.set(next, indegree.get(next) - 1);
      if (indegree.get(next) === 0) ready.push(next);
    }
  }
  // Anything a cycle held back still belongs to the chain; append it rather
  // than dropping a stage the operator asked to run.
  for (const id of reachable) if (!order.includes(id)) order.push(id);
  return order;
}

/** The stages a RUN FROM HERE actually submits: the chain, minus the runnerless. */
export function runnableChain(graph, nodeId) {
  const byId = new Map((graph?.nodes || []).map((node) => [node.id, node]));
  return downstreamOrder(graph, nodeId).filter((id) => byId.get(id)?.run);
}

/** Position a menu of this size so it stays fully inside the viewport. */
export function clampToViewport(x, y, width, height, viewportW, viewportH, pad = 8) {
  return {
    left: Math.max(pad, Math.min(x, viewportW - width - pad)),
    top: Math.max(pad, Math.min(y, viewportH - height - pad)),
  };
}

/** Human line for the CLEAR OUTPUTS confirm. */
export function clearConfirmLines(plan, formatBytes = (n) => `${n} B`) {
  if (!plan?.clearable) return [plan?.reason || "nothing to clear"];
  const lines = [];
  if (!plan.entries.length && !plan.markers.length) {
    lines.push("nothing on disk to clear — this stage has not written anything here");
    return lines;
  }
  for (const entry of plan.entries) {
    lines.push(`DELETE ${entry.path}${entry.bytes ? ` · ${formatBytes(entry.bytes)}` : ""}`);
  }
  for (const marker of plan.markers) lines.push(`DELETE ${marker} (the done marker)`);
  for (const keep of plan.keeps || []) lines.push(`KEEP ${keep}`);
  for (const refusal of plan.refused || []) lines.push(`REFUSED ${refusal.path} · ${refusal.reason}`);
  return lines;
}

// ---------------------------------------------------------------------------
// Browser UI — nothing below runs at import time.
// ---------------------------------------------------------------------------

const runtime = { ctx: null, open: null };

function ctx() {
  if (!runtime.ctx) throw new Error("node context menu is not initialised");
  return runtime.ctx;
}

/** One call from studio.js boot(). */
export function initNodeMenu(context) {
  runtime.ctx = context;
}

export function closeNodeMenu() {
  if (!runtime.open) return;
  const { root, onKey } = runtime.open;
  document.removeEventListener("keydown", onKey, true);
  root.remove();
  runtime.open = null;
}

function statusOf(nodeId) {
  return ctx().state.nodeState?.find((entry) => entry.id === nodeId)?.status || "idle";
}

async function confirmClear(node) {
  const { apiJson, formatBytes } = ctx();
  const plan = await apiJson(`/api/outputs/clear?nodeId=${encodeURIComponent(node.id)}`);
  const lines = clearConfirmLines(plan, formatBytes);
  if (!plan.clearable) {
    ctx().report(`CLEAR REFUSED · ${plan.reason}`);
    return;
  }
  if (!plan.entries.length && !plan.markers.length) {
    ctx().report(`CLEAR ${node.id.toUpperCase()} · ${lines[0]}`);
    return;
  }
  // A destructive action states exactly what goes, before it goes.
  if (!window.confirm(`CLEAR OUTPUTS · ${node.label}\n\n${lines.join("\n")}\n\nThis cannot be undone.`)) return;
  const result = await apiJson("/api/outputs/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodeId: node.id }),
  });
  ctx().report(
    `CLEARED ${node.id.toUpperCase()} · ${result.removed.length} path(s) + ${result.markers.length} marker(s)\n` +
      result.removed.map((entry) => `  ${entry}`).join("\n")
  );
  await ctx().refreshState();
}

/**
 * Open the menu for a node at viewport coordinates. The export a bottom-bar
 * chip calls: `openNodeMenu(nodeId, event.clientX, event.clientY)`.
 */
export function openNodeMenu(nodeId, x = 0, y = 0) {
  const { state } = ctx();
  const node = state.graph?.nodes.find((entry) => entry.id === nodeId);
  if (!node) return;
  closeNodeMenu();

  const chain = runnableChain(state.graph, nodeId);
  const items = nodeMenuItems(node, {
    downstream: chain.filter((id) => id !== nodeId),
    running: statusOf(nodeId) === "running",
  });

  const root = document.createElement("div");
  root.className = "node-menu-layer";
  const menu = document.createElement("nav");
  menu.className = "node-menu";
  menu.setAttribute("role", "menu");
  menu.setAttribute("aria-label", `${node.label} actions`);
  const head = document.createElement("div");
  head.className = "node-menu-head mono";
  head.textContent = node.label.toUpperCase();
  menu.appendChild(head);

  const buttons = [];
  for (const item of items) {
    if (item.separator) {
      const hr = document.createElement("hr");
      hr.className = "node-menu-sep";
      menu.appendChild(hr);
      continue;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = `node-menu-item${item.danger ? " danger" : ""}`;
    button.setAttribute("role", "menuitem");
    button.textContent = item.label;
    button.disabled = !item.enabled;
    if (item.reason) button.title = item.reason;
    button.onclick = () => {
      closeNodeMenu();
      Promise.resolve(runAction(item.id, node, item)).catch((error) =>
        ctx().report(`${item.label} FAILED · ${error.message || error}`)
      );
    };
    menu.appendChild(button);
    buttons.push(button);
  }

  const onKey = (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      closeNodeMenu();
      return;
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const live = buttons.filter((button) => !button.disabled);
    if (!live.length) return;
    const index = live.indexOf(document.activeElement);
    const next = event.key === "ArrowDown" ? index + 1 : index - 1;
    live[(next + live.length) % live.length].focus();
  };
  document.addEventListener("keydown", onKey, true);
  root.addEventListener("pointerdown", (event) => {
    if (!menu.contains(event.target)) closeNodeMenu();
  });
  root.addEventListener("contextmenu", (event) => event.preventDefault());

  root.appendChild(menu);
  document.body.appendChild(root);
  runtime.open = { root, onKey };

  const rect = menu.getBoundingClientRect();
  const { left, top } = clampToViewport(x, y, rect.width, rect.height, window.innerWidth, window.innerHeight);
  menu.style.left = `${left}px`;
  menu.style.top = `${top}px`;
  buttons.find((button) => !button.disabled)?.focus();
}

function runAction(action, node, item) {
  const c = ctx();
  switch (action) {
    case "settings":
      return c.focusParams(node.id);
    case "run":
      return c.runNodes([node.id]);
    case "run-from-here":
      return c.runNodes(item.chain?.length ? item.chain : runnableChain(c.state.graph, node.id));
    case "clear-outputs":
      return confirmClear(node);
    case "open-outputs":
      return c.openOutputs(node.id);
    case "choose-model":
      return c.chooseModel(node.id);
    default:
      return undefined;
  }
}
