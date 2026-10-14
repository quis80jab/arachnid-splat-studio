// Front-end build id for the "Studio was updated — reload" notice (studio-sketch.js). A page opened
// before the browser modules on disk changed keeps running the old ES modules; it polls
// GET /api/build-id on focus and compares. The id is a hash of the name, size and mtime of every
// browser-served .js / .css / .html file (top level + reader/), so copying new files into the live
// mirror changes it even without a server restart. Cached briefly: focus events come in bursts.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';

export function frontendBuildId(dir, {subdirs = ['reader'], fsImpl = fs} = {}) {
  const hash = createHash('sha1');
  for (const sub of ['', ...subdirs]) {
    const base = path.join(dir, sub);
    let names = [];
    try { names = fsImpl.readdirSync(base).filter(n => /\.(js|css|html)$/.test(n) && !/\.test\./.test(n)).sort(); } catch { continue; }
    for (const name of names) {
      try { const st = fsImpl.statSync(path.join(base, name)); hash.update(`${sub}/${name}:${st.size}:${Math.round(st.mtimeMs)}\n`); } catch {}
    }
  }
  return hash.digest('hex').slice(0, 16);
}

export function createBuildIdRoute(dir, {ttlMs = 2000, now = Date.now} = {}) {
  let cached = null, at = 0;
  return () => { if (!cached || now() - at > ttlMs) { cached = frontendBuildId(dir); at = now(); } return {buildId: cached}; };
}
