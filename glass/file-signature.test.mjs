// Stable file signatures: macOS renumbers APFS st_dev across reboots, so a stored
// signature must keep matching an untouched file whatever its device id was.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileSignature,legacyFileSignature,normalizeFileSignature,sameFileSignature,matchesCapture} from './server-history.mjs';
import {captureCacheIssue} from './import-storage.mjs';
import {captureRevision,sameCaptureRevision} from './model-node-weave.mjs';

function temp(t){const dir=fs.mkdtempSync(path.join(os.tmpdir(),'file-signature-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));return dir}
// The pre-v2 form for the same file as written under a different (pre-reboot) device id.
function legacyFromOtherBoot(file,dev=16777231n){
  const s=fs.statSync(file,{bigint:true}),other=s.dev===dev?dev+3n:dev;
  return [other,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':');
}

test('new signatures are explicit v2 and omit the device id',t=>{
  const file=path.join(temp(t),'a.mcap');fs.writeFileSync(file,'payload');
  const s=fs.statSync(file,{bigint:true}),sig=fileSignature(file);
  assert.equal(sig,['v2',s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':'));
  assert.equal(sig.split(':').length,6);assert.ok(!sig.includes(String(s.dev)+':'+s.ino));
  assert.equal(legacyFileSignature(file),[s.dev,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':'));
});

test('comparator: legacy and v2 forms of the same file match across a device renumber',t=>{
  const file=path.join(temp(t),'a.mcap');fs.writeFileSync(file,'payload');
  const current=fileSignature(file),legacyNow=legacyFileSignature(file),legacyOld=legacyFromOtherBoot(file);
  for(const [a,b] of [[legacyOld,current],[current,legacyOld],[legacyNow,current],[legacyOld,legacyNow],[current,current]])assert.equal(sameFileSignature(a,b),true,`${a} vs ${b}`);
  assert.equal(normalizeFileSignature(legacyOld),current);
});

test('comparator: any change of inode, size, mtime or ctime does not match',()=>{
  const base=['v2','418120241','33188','1028166071','1795201993164726102','1795201993202514847'];
  const legacy=['16777231',...base.slice(1)].join(':');
  for(let i=1;i<base.length;i++){
    const changed=[...base];changed[i]=String(BigInt(changed[i])+1n);
    assert.equal(sameFileSignature(legacy,changed.join(':')),false,`field ${i}`);
    assert.equal(sameFileSignature(base.join(':'),changed.join(':')),false,`field ${i}`);
    const legacyChanged=['16777234',...changed.slice(1)].join(':');
    assert.equal(sameFileSignature(legacyChanged,base.join(':')),false,`legacy field ${i}`);
  }
  // mode participates too (replacement by a file with other permissions)
  assert.equal(sameFileSignature(legacy,['v2','418120241','33261',...base.slice(3)].join(':')),false);
});

test('comparator: non-stat identities, partial forms and empties only equal themselves',()=>{
  const pinned='depth-anything/DA3@abc:'+'f'.repeat(64)+':rev1';
  assert.equal(sameFileSignature(pinned,pinned),true);assert.equal(sameFileSignature(pinned,pinned+'x'),false);
  assert.equal(sameFileSignature(undefined,undefined),true);assert.equal(sameFileSignature(undefined,'v2:1:2:3:4:5'),false);
  assert.equal(sameFileSignature(null,'v2:1:2:3:4:5'),false);assert.equal(sameFileSignature('','v2:1:2:3:4:5'),false);
  // 5-field legacy-looking (dev:ino:size:mtime:ctime) or size:mtime forms are not reinterpreted
  assert.equal(sameFileSignature('1:2:3:4:5','v2:2:3:4:5'),false);assert.equal(sameFileSignature('12:1700000000000','v2:12:1700000000000'),false);
  assert.equal(sameFileSignature('v2:1:2:3:4:5','1:2:3:4:5'),false);
});

test('real file mutations are still detected: append, same-size rewrite with restored mtime, and replacement',t=>{
  const dir=temp(t),file=path.join(dir,'a.mcap');fs.writeFileSync(file,'payload-1');fs.utimesSync(file,1700000000,1700000000);
  const legacy=legacyFromOtherBoot(file);
  fs.writeFileSync(file,'payload-2');fs.utimesSync(file,1700000000,1700000000);   // same size + mtime, new ctime
  assert.equal(sameFileSignature(legacy,fileSignature(file)),false);
  const legacy2=legacyFromOtherBoot(file),replacement=path.join(dir,'b.mcap');
  fs.writeFileSync(replacement,'payload-2');fs.utimesSync(replacement,1700000000,1700000000);fs.renameSync(replacement,file);
  assert.equal(sameFileSignature(legacy2,fileSignature(file)),false);
  const legacy3=legacyFromOtherBoot(file);fs.appendFileSync(file,'x');
  assert.equal(sameFileSignature(legacy3,fileSignature(file)),false);
});

test('regression: capture lookups accept a catalog signature stored before a reboot',t=>{
  const file=path.join(temp(t),'wag5a3_depth.mcap');fs.writeFileSync(file,'capture bytes');
  const capture={id:'wag5a3-depth',path:file,kind:'mcap',fileSignature:legacyFromOtherBoot(file)};
  assert.equal(captureCacheIssue(capture),null);
  const stat=fs.statSync(file);
  assert.equal(matchesCapture({id:capture.id,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:capture.fileSignature},capture),true);
  fs.appendFileSync(file,'CHANGED');
  assert.match(captureCacheIssue(capture),/Cached recording changed/);
  assert.equal(matchesCapture({id:capture.id,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:capture.fileSignature},capture),false);
});

test('regression: model-node capture proofs stored before a reboot still validate',t=>{
  const file=path.join(temp(t),'a.mcap');fs.writeFileSync(file,'capture bytes');
  const capture={id:'capture',kind:'mcap',path:file,name:'a.mcap'},live=captureRevision(capture);
  const stored={...live,fileSignature:legacyFromOtherBoot(fs.realpathSync(file))};
  assert.equal(sameCaptureRevision(stored,live),true);
  fs.appendFileSync(file,'x');assert.equal(sameCaptureRevision(stored,captureRevision(capture)),false);
});
