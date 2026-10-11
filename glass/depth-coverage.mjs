// Which colour frames a depth study / Depth Enhance run covers. Pure (no I/O), shared by the MCAP
// sampler (depth-pipeline.sampleMcapColor), the rig bag sampler (tools/rig_bag_sample.mjs), the
// server grounding route and the Studio page.
//
//   {mode:'sampled', maxFrames}                 the original quick check: 1–32 evenly spaced frames
//   {mode:'dense', stride, startSec?, endSec?}  every `stride`-th colour frame (1/2/3/5/10) inside an
//                                               optional window, capped at DENSE_FRAME_CAP frames
// Window times are seconds relative to the colour topic's FIRST message, so the browser (index
// timeline) and the server (MCAP logTime / bag capture header) agree without sharing a clock domain.
export const DENSE_STRIDES = Object.freeze([1, 2, 3, 5, 10]);
export const DENSE_FRAME_CAP = 800;
export const SAMPLED_MAX = 32;

export function normalizeCoverage(raw, {legacyMaxFrames} = {}) {
  if (raw == null || raw === '') {
    const n = Number(legacyMaxFrames ?? 8);
    if (!Number.isInteger(n) || n < 1 || n > SAMPLED_MAX) throw Error(`Choose 1–${SAMPLED_MAX} frames for a depth study`);
    return {mode: 'sampled', maxFrames: n};
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) throw Error('Coverage must be an object');
  if (raw.mode === 'sampled') return normalizeCoverage(null, {legacyMaxFrames: raw.maxFrames ?? legacyMaxFrames ?? 8});
  if (raw.mode !== 'dense') throw Error('Coverage mode must be "sampled" or "dense"');
  const stride = Number(raw.stride ?? 3);
  if (!DENSE_STRIDES.includes(stride)) throw Error(`Stride must be one of ${DENSE_STRIDES.join(', ')}`);
  const num = (v, name) => { if (v == null || v === '') return null; const n = Number(v); if (!Number.isFinite(n) || n < 0) throw Error(`${name} must be a non-negative number of seconds`); return n; };
  const startSec = num(raw.startSec, 'Window start'), endSec = num(raw.endSec, 'Window end');
  if (startSec != null && endSec != null && endSec <= startSec) throw Error('Window end must be after its start');
  const cap = raw.cap == null ? DENSE_FRAME_CAP : Number(raw.cap);
  if (!Number.isInteger(cap) || cap < 1 || cap > DENSE_FRAME_CAP) throw Error(`Dense coverage is capped at ${DENSE_FRAME_CAP} frames`);
  return {mode: 'dense', stride, startSec, endSec, cap};
}

/** Stable key fragment for caches (study cache, Studio "output for current settings"). */
export function coverageKey(c) {
  return c.mode === 'sampled' ? `sampled:${c.maxFrames}` : `dense:${c.stride}:${c.startSec ?? ''}:${c.endSec ?? ''}:${c.cap}`;
}

/** Streaming selector: call in capture order with (ordinal, relSec); returns true for chosen frames.
 *  Dense: inside the window, the first in-window frame and every stride-th after it, until the cap.
 *  Sampled needs the total count up front: pass {count}. */
export function coverageSelector(c, {count} = {}) {
  if (c.mode === 'sampled') {
    if (!Number.isInteger(count) || count < 1) throw Error('No image messages in this topic');
    const n = Math.min(count, c.maxFrames), picks = new Set(Array.from({length: n}, (_, i) => n === 1 ? 0 : Math.round(i * (count - 1) / (n - 1))));
    const select = ordinal => picks.has(ordinal);
    select.expected = picks.size;
    return select;
  }
  let first = null, taken = 0;
  const select = (ordinal, relSec) => {
    if (taken >= c.cap) return false;
    if (c.startSec != null && relSec < c.startSec) return false;
    if (c.endSec != null && relSec > c.endSec) return false;
    if (first == null) first = ordinal;
    if ((ordinal - first) % c.stride !== 0) return false;
    taken++; return true;
  };
  select.expected = null;
  return select;
}

/** Whole-array selection (bags, tests): times are seconds (any origin); returns chosen indices. */
export function selectCoverage(times, c) {
  if (!times.length) throw Error('No image messages in this topic');
  const origin = times[0], select = coverageSelector(c, {count: times.length}), out = [];
  times.forEach((t, i) => { if (select(i, t - origin)) out.push(i); });
  return out;
}

/** Index of the element of ascending `sorted` (BigInt or Number keys via `key`) nearest to `target`. */
export function nearestSortedIndex(sorted, target, key = v => v) {
  if (!sorted.length) return -1;
  let lo = 0, hi = sorted.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (key(sorted[mid]) < target) lo = mid + 1; else hi = mid; }
  if (lo > 0) { const a = key(sorted[lo - 1]), b = key(sorted[lo]); const da = target - a, db = b - target; if ((da < 0 ? -da : da) <= (db < 0 ? -db : db)) return lo - 1; }
  return lo;
}
