/**
 * The stage bar.
 *
 * The pipeline node list used to live in a left rail that ate 190px of canvas
 * on every screen and showed every stage at once whether or not you cared.
 * It is now one compact strip along the bottom: a chip per stage, in pipeline
 * order, each carrying its where-target and its status. Clicking a chip does
 * exactly what the rail did — select the node and bring it into view.
 *
 * `pipelineOrder` is pure and exported so the ordering contract is testable
 * without a browser: a stage never appears before something it depends on.
 */
import { railNodeIdFrom } from "./inspector-ux.js";
import { openNodeMenu } from "./context-menu.js";
import { statusLabel, statusTone } from "./status.js";

/**
 * Nodes in pipeline order: a topological layering of the edge list, ties
 * broken by the order the graph itself declares. Cycles cannot be produced by
 * the editor (it refuses them) but a hand-edited file could carry one, so the
 * layering is bounded and any node the sweep never settles keeps its declared
 * position rather than vanishing from the bar.
 */
export function pipelineOrder(nodes = [], edges = []) {
  const index = new Map(nodes.map((node, i) => [node.id, i]));
  const level = new Map(nodes.map((node) => [node.id, 0]));
  for (let pass = 0; pass < nodes.length; pass++) {
    let moved = false;
    for (const edge of edges) {
      const [from, to] = Array.isArray(edge) ? edge : [];
      if (!level.has(from) || !level.has(to)) continue;
      const next = level.get(from) + 1;
      if (next > level.get(to)) {
        level.set(to, next);
        moved = true;
      }
    }
    if (!moved) break;
  }
  return [...nodes].sort((a, b) => {
    const dl = level.get(a.id) - level.get(b.id);
    return dl !== 0 ? dl : index.get(a.id) - index.get(b.id);
  });
}

/**
 * Mount the bar. `render` is called on every graph/state change; it rebuilds
 * only what changed so a chip is never destroyed under a click in flight.
 */
export function mountStageBar({ host, onSelect }) {
  if (!host) return { render() {} };
  const chips = new Map();

  // Right-click a chip: the same stage actions as on the canvas node (T6).
  host.addEventListener("contextmenu", (event) => {
    const id = railNodeIdFrom(event.target);
    if (!id) return;
    event.preventDefault();
    openNodeMenu(id, event.clientX, event.clientY);
  });
  host.addEventListener("click", (event) => {
    const id = railNodeIdFrom(event.target);
    if (id) onSelect?.(id);
  });

  function chipFor(node) {
    let el = chips.get(node.id);
    if (el) return el;
    el = document.createElement("button");
    el.type = "button";
    el.className = "stage-chip";
    el.dataset.nodeId = node.id;
    el.innerHTML =
      '<i class="status-dot"></i>' +
      '<span class="stage-chip-text"><b></b><small></small></span>';
    chips.set(node.id, el);
    return el;
  }

  return {
    render(graph, nodeState = [], selectedId = null) {
      if (!graph?.nodes) return;
      const byId = new Map(nodeState.map((entry) => [entry.id, entry]));
      const ordered = pipelineOrder(graph.nodes, graph.edges);
      const wanted = [];
      for (const node of ordered) {
        const el = chipFor(node);
        const status = byId.get(node.id)?.status || "idle";
        const tone = statusTone(status);
        const label = statusLabel(status);
        el.className = `stage-chip ${tone}${selectedId === node.id ? " selected" : ""}`;
        el.querySelector(".status-dot").className = `status-dot ${tone}`;
        el.querySelector("b").textContent = node.label;
        el.querySelector("small").textContent = `${node.where} · ${label}`;
        el.title = `${node.label} · where=${node.where} · ${label}`;
        wanted.push(el);
      }
      // Reorder in place; appendChild moves an existing node without
      // recreating it, so hover and focus survive a refresh poll.
      for (const el of wanted) host.appendChild(el);
      for (const [id, el] of chips) {
        if (!graph.nodes.some((node) => node.id === id)) {
          el.remove();
          chips.delete(id);
        }
      }
    },
  };
}
