// Web build boot: the Studio's /api/* calls are answered by a service worker
// (sw.js), so the app's entry scripts load only once this page is controlled
// by it. Order matches glass/index.html: studio-shell.js (classic), then the
// mcap.js and viewer-rail.js modules.
(async () => {
  const status = document.querySelector('#workspace-status-detail');
  const fail = message => { if (status) status.textContent = message; const empty = document.querySelector('#empty p'); if (empty) empty.textContent = message; };
  const load = (src, module) => new Promise((resolve, reject) => {
    const script = document.createElement('script');
    if (module) script.type = 'module';
    script.src = src; script.onload = resolve; script.onerror = () => reject(new Error(`Could not load ${src}`));
    document.body.append(script);
  });
  let backend = 'service worker';
  try {
    if (!('serviceWorker' in navigator)) throw new Error('service workers are unsupported here');
    if (status) status.textContent = 'Starting web backend…';
    const registration = await navigator.serviceWorker.register('/sw.js', {scope: '/'});
    if (!navigator.serviceWorker.controller) {
      await navigator.serviceWorker.ready;
      const controlled = new Promise(resolve => navigator.serviceWorker.addEventListener('controllerchange', resolve, {once: true}));
      // A hard reload bypasses the worker; ask the active worker to claim this page.
      registration.active?.postMessage('claim');
      await Promise.race([controlled, new Promise(resolve => setTimeout(resolve, 4000))]);
      if (!navigator.serviceWorker.controller) { location.reload(); return; }
    }
    // A new worker version takes over on its own (skipWaiting + claim); reload
    // so the page and its /api/* backend stay on the same build.
    navigator.serviceWorker.addEventListener('controllerchange', () => location.reload());
  } catch (error) {
    // No service worker (unsupported, blocked, or an embedded webview): run
    // the same /api/* router inside this page instead.
    console.warn(`Studio web build: service worker unavailable (${error.message}); using the in-page API shim`);
    try { await load('./page-shim.js', false); backend = 'in-page shim'; }
    catch (shimError) { return fail(`Web backend failed to start: ${error.message}; ${shimError.message}`); }
  }
  document.documentElement.dataset.studioBackend = backend;
  // Download links to /api/* (annotation dataset.tar, counts.csv, …) are answered by the service
  // worker, but browsers may send <a download> navigations straight to the network. Fetch them
  // through the worker instead and save the Blob.
  document.addEventListener('click', async event => {
    const a = event.target.closest?.('a[href^="/api/"]');
    if (!a || !a.hasAttribute('download') || event.defaultPrevented || event.button !== 0) return;
    event.preventDefault();
    try {
      const response = await fetch(a.getAttribute('href'));
      if (!response.ok) throw new Error((await response.json().catch(() => null))?.error || `HTTP ${response.status}`);
      const name = /filename="([^"]+)"/.exec(response.headers.get('content-disposition') || '')?.[1] || a.getAttribute('download') || a.getAttribute('href').split('/').pop().split('?')[0];
      const url = URL.createObjectURL(await response.blob()), save = Object.assign(document.createElement('a'), {href: url, download: name});
      document.body.append(save); save.click(); save.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch (error) { window.toast?.(`Download failed · ${error.message}`); }
  }, true);
  if (status) status.textContent = 'Ready';
  try { await load('./model-host.js', false); } catch (error) { console.warn(error.message); }
  // WebGPU runners (RF-DETR Seg 2XL fasteners = primary; fp16 = fast variant; CrackSeg; SegFormer).
  // Weights come from /models/* behind the login and are sha256-checked against webgpu/models.json.
  // Uploaded models (Blob registry, /api/web/models) are merged in; studioWebModelsReload() re-reads the list after an
  // upload or delete so every NN node's weights list updates without a page reload.
  Promise.all([import('./webgpu/model-host-runners.js'), import('./webgpu/compute-client.js')]).then(async ([runners, client]) => {
    const uploaded = async () => { const r = await fetch('/api/web/models', {cache: 'no-store'}); if (!r.ok) throw new Error(`HTTP ${r.status}`); return (await r.json()).models; };
    const compute = client.createBrowserCompute({modelBase: '/models/', extraModels: uploaded});
    const options = {modelBase: '/models/', compute, include: model => !/-576$/.test(model.id)};
    let unregister = await runners.registerWebgpuRunners(window.studioModelHost, options);
    window.studioWebModelsReload = async () => { compute.invalidate(); unregister(); unregister = await runners.registerWebgpuRunners(window.studioModelHost, options); };
  }).catch(error => console.warn(`WebGPU model runners unavailable: ${error.message}`));
  try { await load('./model-upload.js', false); } catch (error) { console.warn(error.message); }
  try { await load('./studio-shell.js', false); await Promise.all([load('./mcap.js', true), load('./viewer-rail.js', true)]); }
  catch (error) { fail(error.message); }
})();
