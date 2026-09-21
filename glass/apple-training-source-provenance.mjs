/** Original dataset observations for new Apple jobs. Trusted server inputs only.
 * This does not attest the runtime, authorize resume, or adopt historical jobs. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';

const optional = ['sparse/0/points3D.bin', 'meta/evaluation-split.json'];
const required = ['sparse/0/cameras.bin', 'sparse/0/images.bin'];
const fail = message => { throw Object.assign(Error(message), {code:'APPLE_SOURCE_CHANGED',statusCode:422}); };
const freeze = value => { if (value && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value); } return value; };

/** Capture before preparation, then retain this live object's revalidator through
 * child exit. Hashes written after a run cannot substitute for this observation.
 * Uses bounded, no-follow, single-link streaming IO. Existing data is read only. */
export async function captureAppleTrainingSource({root, runId, signal, hooks} = {}) {
  if (typeof root !== 'string' || !path.isAbsolute(root) || path.normalize(root)!==root ||
      typeof runId !== 'string' || !/^[A-Za-z0-9_-]{1,120}$/.test(runId)) fail('Invalid trusted Apple source configuration');
  const discovery = await createAppleResumeIO({root,
    files:Object.fromEntries(required.map((relative,i)=>['model'+i,{relative}])),
    directories:{images:'images'},hooks});
  async function discover(currentSignal) {
    currentSignal?.throwIfAborted();
    const images = await discovery.listDirectory('images',{signal:currentSignal});
    if (!images.files.length || images.files.length > 1020) fail('Source images must contain 1..1020 bounded regular files');
    const extras = [];
    for (const relative of optional) {
      try { await fs.lstat(path.join(root,relative)); extras.push(relative); }
      catch (e) { if (e.code!=='ENOENT') throw e; }
    }
    return [...required,...extras,...images.files.map(name=>'images/'+name)].sort();
  }
  const names = await discover(signal);
  const files = Object.fromEntries(names.map((relative,i)=>['source'+i,{relative}]));
  const io = await createAppleResumeIO({root,files,hooks});
  const keys = Object.keys(files);
  const first = await io.inventory(keys,{signal});
  if (!equal(names,await discover(signal))) fail('Source file set changed during original capture');
  const record = freeze({schema:'apple-training-source-v1',runId,root,
    capturedAt:new Date().toISOString(),identity:first.identity,bytes:first.bytes,
    files:first.files,scope:'all-images-and-COLMAP-with-optional-evaluation-split',
    runtimeAttested:false,resumeAuthorized:false});
  return Object.freeze({record,async revalidate(options={}) {
    if (!options || Object.keys(options).some(k=>k!=='signal')) fail('Unknown source revalidation option');
    if (!equal(names,await discover(options.signal))) fail('Original source file set changed');
    const current = await io.inventory(keys,{signal:options.signal});
    if (!equal(first,current)) fail('Original source identity or bytes changed during preparation or training');
    if (!equal(names,await discover(options.signal))) fail('Source file set changed during revalidation');
    return record;
  }});
}
