// Personal display preferences, deliberately separate from a shared workspace.
export const APPEARANCE_KEY = 'arachnid-studio:appearance:v1';
export const APPEARANCE_DEFAULTS = Object.freeze({textSize:13, browserSize:14, density:'comfortable', wrapNames:true});

export function normalizeAppearance(value) {
  const input = value && typeof value === 'object' ? value : {};
  const size = (key, min, max) => typeof input[key] === 'number' && Number.isFinite(input[key])
    ? Math.max(min, Math.min(max, Math.round(input[key]))) : APPEARANCE_DEFAULTS[key];
  return {textSize:size('textSize',12,18), browserSize:size('browserSize',12,20),
    density:input.density === 'compact' ? 'compact' : 'comfortable',
    wrapNames:typeof input.wrapNames === 'boolean' ? input.wrapNames : true};
}
export function readAppearance(storage) {
  try { return normalizeAppearance(JSON.parse(storage.getItem(APPEARANCE_KEY))); }
  catch { return {...APPEARANCE_DEFAULTS}; }
}
export function writeAppearance(storage, value) {
  try { storage.setItem(APPEARANCE_KEY,JSON.stringify(normalizeAppearance(value))); return true; }
  catch { return false; }
}
let state = {...APPEARANCE_DEFAULTS};
const subscribers = new Set();
function apply() {
  const root = document.documentElement;
  root.style.setProperty('--ui-scale',String(state.textSize / 12));
  root.style.setProperty('--browser-text',`${state.browserSize}px`);
  root.style.setProperty('--browser-small',`${Math.max(11,state.browserSize - 2)}px`);
  root.dataset.browserDensity = state.density;
  root.dataset.wrapNames = String(state.wrapNames);
  document.dispatchEvent(new Event('studio-appearance-change'));
  for (const fn of subscribers) fn();
}
function localStore() { try { return window.localStorage; } catch { return null; } }
if (typeof document !== 'undefined') {
  state = readAppearance(localStore()); apply();
  window.addEventListener('storage',event => {
    if (event.key !== APPEARANCE_KEY && event.key !== null) return;
    state = readAppearance(localStore()); apply();
  });
}

export function mountAppearanceSettings(parent) {
  const field = document.createElement('fieldset');
  field.className = 'appearance-settings'; field.dataset.studioPaneControl = '';
  field.innerHTML = `<legend>Text &amp; readability</legend>
    <label for="ui-text-size">Interface text <output id="ui-text-value" for="ui-text-size"></output></label>
    <input id="ui-text-size" aria-label="Interface text size" type="range" min="12" max="18" step="1">
    <label for="browser-text-size">File browser text <output id="browser-text-value" for="browser-text-size"></output></label>
    <input id="browser-text-size" aria-label="File browser text size" type="range" min="12" max="20" step="1">
    <label for="browser-density">File spacing</label>
    <select id="browser-density"><option value="comfortable">Comfortable</option><option value="compact">Compact</option></select>
    <label class="appearance-wrap"><input type="checkbox" id="browser-wrap"> Wrap full filenames</label>
    <button type="button" class="studio-pane-button" id="appearance-reset">Reset text settings</button>
    <p id="appearance-save-state" role="status">Saved on this device. Applies to every workspace.</p>`;
  const query = selector => field.querySelector(selector);
  const interfaceRange = query('#ui-text-size'), browserRange = query('#browser-text-size');
  function render() {
    interfaceRange.value=state.textSize; browserRange.value=state.browserSize;
    interfaceRange.setAttribute('aria-valuetext',`${state.textSize} pixels`);
    browserRange.setAttribute('aria-valuetext',`${state.browserSize} pixels`);
    query('#ui-text-value').textContent=`${state.textSize} px`;
    query('#browser-text-value').textContent=`${state.browserSize} px`;
    query('#browser-density').value=state.density; query('#browser-wrap').checked=state.wrapNames;
  }
  function commit(change) {
    state=normalizeAppearance({...state,...change});
    const saved=writeAppearance(localStore(),state); apply();
    query('#appearance-save-state').textContent=saved
      ? 'Saved on this device. Applies to every workspace.'
      : 'Applied for this session. Browser storage is unavailable.';
  }
  interfaceRange.addEventListener('input',()=>commit({textSize:Number(interfaceRange.value)}));
  browserRange.addEventListener('input',()=>commit({browserSize:Number(browserRange.value)}));
  query('#browser-density').addEventListener('change',event=>commit({density:event.target.value}));
  query('#browser-wrap').addEventListener('change',event=>commit({wrapNames:event.target.checked}));
  query('#appearance-reset').addEventListener('click',()=>commit(APPEARANCE_DEFAULTS));
  subscribers.add(render); render(); parent.append(field);
}
