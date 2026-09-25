// Web build: model-run progress under the playback bar (the Mac build gets its own bar on the
// claude/nn-tiling branch). Shows the newest in-browser NN run: model, stage, n/N frames (or MB while
// the weights download), percent, and Cancel. Stays for a few seconds after a run ends, then hides.
(() => {
  const rail = () => document.querySelector('#playback-rail');
  const bar = document.createElement('div');
  bar.id = 'model-run-progress'; bar.hidden = true; bar.setAttribute('role', 'status'); bar.setAttribute('aria-live', 'polite');
  bar.innerHTML = `<style>
    #model-run-progress{display:grid;grid-template-columns:1fr auto;gap:4px 10px;align-items:center;margin:6px 0 2px;font:11px/1.3 'JetBrains Mono',ui-monospace,monospace;color:var(--muted,#9aa4b2)}
    #model-run-progress .mrp-label{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    #model-run-progress .mrp-label b{color:var(--text,#e8eef5);font-weight:600}
    #model-run-progress .mrp-track{grid-column:1/-1;height:6px;border-radius:3px;background:rgba(255,255,255,.08);overflow:hidden}
    #model-run-progress .mrp-fill{height:100%;width:0;background:#00ff88;transition:width .25s}
    #model-run-progress[data-state=indeterminate] .mrp-fill{width:30%;animation:mrp 1.1s ease-in-out infinite alternate}
    #model-run-progress[data-state=failed] .mrp-fill{background:#ff4d5e}#model-run-progress[data-state=cancelled] .mrp-fill{background:#ffb020}
    @keyframes mrp{from{margin-left:0}to{margin-left:70%}}
  </style><span class="mrp-label"></span><button type="button" class="small-btn mrp-cancel">Cancel</button><div class="mrp-track"><div class="mrp-fill"></div></div>`;
  const label = bar.querySelector('.mrp-label'), fill = bar.querySelector('.mrp-fill'), cancel = bar.querySelector('.mrp-cancel');
  let current = null, hideAt = 0;
  cancel.onclick = async () => { if (!current) return; cancel.disabled = true; try { await fetch(`/api/model-nodes/runs/${current.id}/cancel`, {method: 'POST'}); } finally { cancel.disabled = false; } };
  const mb = b => (b / 1e6).toFixed(0);
  function paint(job) {
    const host = rail(); if (!host) return;
    if (!bar.isConnected) (host.querySelector('.transport-row.playback') || host.firstChild)?.after(bar);
    const active = ['processing', 'cancelling'].includes(job.state), bytes = job.unit === 'bytes';
    const known = Number.isFinite(job.total) && job.total > 0, pct = known ? Math.min(100, Math.round(100 * (job.completed || 0) / job.total)) : null;
    const model = String(job.request?.modelId || '').split('/').at(-1), tiled = job.request?.tiling?.grid ? ` · ${job.request.tiling.grid.join('×')} tiles` : '';
    const count = known ? (bytes ? `${mb(job.completed || 0)}/${mb(job.total)} MB` : `${job.completed || 0}/${job.total} frames`) : '';
    const done = job.state === 'done' && job.timing ? ` · ${job.timing.frames} frames in ${(job.timing.runMs / 1000).toFixed(1)} s · ${job.timing.perFrameMs.median} ms/frame` : '';
    label.innerHTML = '';
    const b = document.createElement('b'); b.textContent = `NN ${model}${tiled}`;
    // Numbers first: the stage text is long and the label truncates on narrow rails.
    label.append(b, document.createTextNode(`${count ? ' · ' + count : ''}${pct != null ? ` · ${pct}%` : ''}${done} · ${job.state === 'failed' ? 'Failed: ' + (job.error || '') : job.stage || job.state}`));
    label.title = label.textContent;
    bar.dataset.state = !active ? job.state : pct == null ? 'indeterminate' : 'running';
    fill.style.width = active ? (pct == null ? '' : pct + '%') : '100%';
    cancel.hidden = !active; bar.hidden = false;
  }
  async function tick() {
    try {
      const r = await fetch('/api/model-nodes/runs?view=progress', {cache: 'no-store'});
      const jobs = r.ok ? (await r.json()).jobs || [] : [];
      const active = jobs.filter(j => ['processing', 'cancelling'].includes(j.state)).sort((a, b) => b.started.localeCompare(a.started))[0];
      if (active) { current = active; hideAt = 0; paint(active); }
      else if (current) {
        const last = jobs.find(j => j.id === current.id) || current;
        if (!hideAt) { hideAt = Date.now() + (last.state === 'done' ? 8000 : 15000); paint(last); }
        if (Date.now() > hideAt) { bar.hidden = true; current = null; hideAt = 0; }
      }
    } catch {}
    setTimeout(tick, current ? 500 : 1500);
  }
  window.studioModelProgress = {element: bar};
  tick();
})();
