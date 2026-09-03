/**
 * The FILE menu.
 *
 * The app could only ever hold one graph: whatever `<site>/studio-graph.json`
 * happened to contain, saved over in place. There was no way to keep a working
 * recipe, try a variation, and go back — and no way to carry a pipeline from
 * one capture to the next. This adds the four verbs a document deserves:
 *
 *   NEW       the graph the app ships, applied to this site
 *   OPEN…     any pipeline under `<site>/pipelines/` or the app-wide library
 *   SAVE      the current graph, into the open pipeline if there is one
 *   SAVE AS…  under a new name, in this site or in the library
 *   RECENT    the last ten opened or saved, across every site
 *
 * A pipeline file is the same JSON as `studio-graph.json`, and opening one
 * applies it through `PUT /api/graph` — the same path the SAVE GRAPH button
 * takes — so node normalisation and param migrations run once, on the server,
 * and a pipeline written by an older build still loads.
 */

const $ = (sel, root = document) => root.querySelector(sel);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

async function apiJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
  return body;
}

/**
 * The label beside the FILE button. `●` is the same dirty state the SAVE
 * GRAPH button reports — one truth, shown where the document's name is.
 */
export function pipelineTitle(current, dirty) {
  const name = current ? `${current.name}${current.scope === "library" ? " · LIBRARY" : ""}` : "STUDIO GRAPH";
  return `${dirty ? "● " : ""}${name}`;
}

/**
 * A recent entry from another site cannot be opened here — this server serves
 * one site — so say which, rather than offering a row that would fail.
 */
export function recentRowState(entry, site) {
  const foreign = Boolean(entry.site) && entry.site !== site;
  const where = entry.scope === "library" ? "LIBRARY" : "SITE";
  return {
    label: entry.name,
    detail: foreign ? `${where} · ${entry.site.split("/").filter(Boolean).at(-1) || entry.site}` : where,
    disabled: foreign && entry.scope === "site",
    title: foreign && entry.scope === "site"
      ? `Saved in another site (${entry.site}) — open that site to load it`
      : `${where} · ${entry.name}`,
  };
}

export function mountFileMenu({
  button,
  label,
  site,
  getGraph,
  applyGraph,
  isDirty = () => false,
  onStatus = () => {},
}) {
  if (!button) return { refresh() {}, current: () => null, render() {} };

  const state = { current: null, open: false, catalog: { pipelines: [], recent: [] } };
  const menu = el("div", "file-menu");
  menu.hidden = true;
  document.body.append(menu);

  function renderLabel() {
    if (label) {
      label.textContent = pipelineTitle(state.current, isDirty());
      label.classList.toggle("dirty", isDirty());
      label.title = state.current ? state.current.path || state.current.name : "Unsaved project graph for this site";
    }
  }

  // -------------------------------------------------------------------------
  // A small overlay used for both OPEN (a list) and SAVE AS (a name).
  // -------------------------------------------------------------------------
  function dialog(title, build) {
    const overlay = el("div", "file-overlay");
    const box = el("section", "file-dialog");
    const head = el("header", "file-dialog-head");
    head.append(el("span", "section-label", title));
    const close = el("button", "tool", "CLOSE");
    close.type = "button";
    close.onclick = () => overlay.remove();
    head.append(close);
    box.append(head);
    const body = el("div", "file-dialog-body");
    box.append(body);
    overlay.append(box);
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) overlay.remove();
    });
    document.addEventListener(
      "keydown",
      (event) => {
        if (event.key === "Escape") overlay.remove();
      },
      { once: true }
    );
    document.body.append(overlay);
    build(body, () => overlay.remove());
    return overlay;
  }

  async function refresh() {
    try {
      state.catalog = await apiJson("/api/pipelines");
    } catch (error) {
      state.catalog = { pipelines: [], recent: [], error: error.message };
    }
    renderLabel();
    return state.catalog;
  }

  // -------------------------------------------------------------------------
  // Verbs
  // -------------------------------------------------------------------------

  async function doNew() {
    if (!(await confirmDiscard())) return;
    const defaults = await apiJson("/api/graph?defaults=1");
    await applyGraph(defaults);
    state.current = null;
    onStatus("NEW · default pipeline applied");
    renderLabel();
  }

  async function openPipeline(scope, name) {
    const record = await apiJson(`/api/pipelines/${encodeURIComponent(scope)}/${encodeURIComponent(name)}`);
    await applyGraph(record.graph);
    state.current = { scope, name: record.name };
    onStatus(`OPENED ${record.name} (${scope})`);
    await refresh();
  }

  async function savePipeline(scope, name) {
    const record = await apiJson(`/api/pipelines/${encodeURIComponent(scope)}/${encodeURIComponent(name)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getGraph()),
    });
    state.current = { scope: record.scope, name: record.name, path: record.path };
    onStatus(`SAVED ${record.name} → ${record.path}`);
    await refresh();
    return record;
  }

  async function doSave() {
    // The project graph is always written: a pipeline file is a copy under a
    // name, never a replacement for the site's own working graph.
    await applyGraph(getGraph(), { keepSelection: true });
    if (state.current) await savePipeline(state.current.scope, state.current.name);
    else onStatus("SAVED · project graph");
    renderLabel();
  }

  function doSaveAs() {
    dialog("SAVE PIPELINE AS", (body, close) => {
      const form = el("form", "file-form");
      const field = el("label", "file-field");
      field.append(el("span", null, "NAME"));
      const input = el("input");
      input.type = "text";
      input.placeholder = "orbit-tuned";
      input.value = state.current?.name || "";
      field.append(input);
      form.append(field);

      const scopeField = el("label", "file-field");
      scopeField.append(el("span", null, "WHERE"));
      const scope = el("select");
      for (const [value, text] of [["site", "THIS SITE"], ["library", "APP LIBRARY"]]) {
        const option = el("option", null, text);
        option.value = value;
        scope.append(option);
      }
      scope.value = state.current?.scope || "site";
      scopeField.append(scope);
      form.append(scopeField);

      const note = el("div", "file-note mono", "Saved as <where>/pipelines/<name>.json");
      form.append(note);
      const save = el("button", "tool primary", "SAVE");
      save.type = "submit";
      form.append(save);
      form.onsubmit = async (event) => {
        event.preventDefault();
        try {
          await savePipeline(scope.value, input.value);
          renderLabel();
          close();
        } catch (error) {
          note.textContent = error.message;
          note.classList.add("error");
        }
      };
      body.append(form);
      input.focus();
    });
  }

  async function doOpen() {
    const catalog = await refresh();
    dialog("OPEN PIPELINE", (body, close) => {
      if (catalog.error) {
        body.append(el("div", "file-note error mono", catalog.error));
        return;
      }
      if (!catalog.pipelines.length) {
        body.append(
          el(
            "div",
            "file-note mono",
            "No named pipelines yet. SAVE AS… writes the first one to <site>/pipelines/."
          )
        );
        return;
      }
      const list = el("div", "file-list");
      for (const entry of catalog.pipelines) {
        const row = el("button", "file-row");
        row.type = "button";
        row.append(el("b", null, entry.name));
        row.append(
          el(
            "small",
            "mono",
            `${entry.scope === "library" ? "LIBRARY" : "SITE"} · ${entry.savedAt.replace("T", " ").slice(0, 16)} · ${entry.bytes} B`
          )
        );
        row.onclick = async () => {
          if (!(await confirmDiscard())) return;
          try {
            await openPipeline(entry.scope, entry.name);
            close();
          } catch (error) {
            onStatus(`OPEN FAILED · ${error.message}`);
          }
        };
        list.append(row);
      }
      body.append(list);
    });
  }

  /** Unsaved edits are worth one question, and only when there are any. */
  function confirmDiscard() {
    if (!isDirty()) return Promise.resolve(true);
    return new Promise((resolve) => {
      let answered = false;
      const overlay = dialog("UNSAVED CHANGES", (body, close) => {
        body.append(
          el("div", "file-note mono", "This graph has edits that are not written to disk yet.")
        );
        const row = el("div", "file-actions");
        const discard = el("button", "tool", "DISCARD AND CONTINUE");
        discard.type = "button";
        discard.onclick = () => {
          answered = true;
          resolve(true);
          close();
        };
        const keep = el("button", "tool primary", "KEEP EDITING");
        keep.type = "button";
        keep.onclick = () => {
          answered = true;
          resolve(false);
          close();
        };
        row.append(discard, keep);
        body.append(row);
      });
      // Dismissing the dialog any other way means "keep editing".
      new MutationObserver((_records, observer) => {
        if (!overlay.isConnected) {
          observer.disconnect();
          if (!answered) resolve(false);
        }
      }).observe(document.body, { childList: true });
    });
  }

  // -------------------------------------------------------------------------
  // The dropdown
  // -------------------------------------------------------------------------
  function renderMenu() {
    menu.innerHTML = "";
    const items = [
      ["NEW", doNew],
      ["OPEN…", doOpen],
      ["SAVE", doSave],
      ["SAVE AS…", doSaveAs],
    ];
    for (const [text, action] of items) {
      const item = el("button", "file-item", text);
      item.type = "button";
      item.onclick = async () => {
        hide();
        try {
          await action();
        } catch (error) {
          onStatus(`${text} FAILED · ${error.message}`);
        }
      };
      menu.append(item);
    }
    menu.append(el("div", "file-sep section-label", "RECENT"));
    const recent = state.catalog.recent || [];
    if (!recent.length) {
      menu.append(el("div", "file-empty mono", "NONE YET"));
      return;
    }
    for (const entry of recent) {
      const row = recentRowState(entry, site);
      const item = el("button", "file-item file-recent");
      item.type = "button";
      item.disabled = row.disabled;
      item.title = row.title;
      item.append(el("span", null, row.label));
      item.append(el("small", "mono", row.detail));
      item.onclick = async () => {
        hide();
        if (!(await confirmDiscard())) return;
        try {
          await openPipeline(entry.scope, entry.name);
        } catch (error) {
          onStatus(`OPEN FAILED · ${error.message}`);
        }
      };
      menu.append(item);
    }
  }

  function place() {
    const rect = button.getBoundingClientRect();
    menu.style.left = `${Math.round(rect.left)}px`;
    menu.style.top = `${Math.round(rect.bottom + 4)}px`;
  }

  function hide() {
    state.open = false;
    menu.hidden = true;
    button.setAttribute("aria-expanded", "false");
  }

  async function show() {
    await refresh();
    renderMenu();
    place();
    state.open = true;
    menu.hidden = false;
    button.setAttribute("aria-expanded", "true");
  }

  button.setAttribute("aria-haspopup", "menu");
  button.setAttribute("aria-expanded", "false");
  button.onclick = (event) => {
    event.stopPropagation();
    if (state.open) hide();
    else show();
  };
  document.addEventListener("click", (event) => {
    if (state.open && !menu.contains(event.target)) hide();
  });
  window.addEventListener("resize", () => state.open && place());

  refresh();
  return {
    refresh,
    render: renderLabel,
    current: () => (state.current ? { ...state.current } : null),
  };
}
