import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {isolatedImportSpec,captureCacheIssue} from './import-storage.mjs';
import {fileSignature} from './server-history.mjs';
test('same-name provider imports have independent destinations without changing source identity',()=>{
  const input={provider:'s3',id:'site/take/scan.bag',name:'scan.bag',camera:'rgb'};
  const a=isolatedImportSpec(input),b=isolatedImportSpec(input);
  assert.notEqual(a.spec.name,b.spec.name);assert.equal(a.displayName,'scan.bag');assert.match(a.spec.name,/^[a-f0-9-]{36}--scan\.bag$/);
  assert.equal(a.spec.id,input.id);assert.equal(a.spec.camera,'rgb');assert.equal(input.name,'scan.bag');
});
test('overwritten legacy cache rows cannot masquerade as the originally selected S3 take',t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'capture-cache-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const file=path.join(root,'scan.bag');fs.writeFileSync(file,'NEW TAKE');
  fs.writeFileSync(file+'.source.json',JSON.stringify({provider:'s3',sourceId:'ipad/later/scan.bag'}));
  assert.match(captureCacheIssue({path:file,siteId:'orin',scanId:'earlier'}),/replaced/);
  assert.equal(captureCacheIssue({path:file,siteId:'ipad',scanId:'later'}),null);
  const saved={path:file,fileSignature:fileSignature(file)};assert.equal(captureCacheIssue(saved),null);fs.appendFileSync(file,'CHANGED');assert.match(captureCacheIssue(saved),/changed/);
});
