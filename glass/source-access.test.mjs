import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {driveDiagnostic,probeDriveAccess,withDriveAccess,sourceErrorPayload,openDriveRecovery} from './source-access.mjs';

const root='/configured/Drive';
const denied=code=>Object.assign(Error('raw OS error'),{code});
function setup(fsImpl,overrides={}){
 let listCalls=0,importCalls=0;
 const raw={roots:{gdrive:root},statuses:async()=>[{id:'gdrive',ready:true},{id:'s3',ready:true}],
  list:async()=>{listCalls++;return []},importSource:async()=>{importCalls++;return {ok:true}},...overrides};
 return {adapter:withDriveAccess(raw,{fsImpl,platform:'darwin'}),calls:()=>({listCalls,importCalls})};
}
const readable={opendirSync(){return {readSync(){return null},closeSync(){}}}};
test('a real empty folder is readable; a missing path and a file are unavailable',t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-drive-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
 assert.equal(probeDriveAccess(dir).ready,true);
 assert.equal(probeDriveAccess(path.join(dir,'missing')).code,'DRIVE_NOT_MOUNTED');
 fs.writeFileSync(path.join(dir,'file'),'x');assert.equal(probeDriveAccess(path.join(dir,'file')).code,'DRIVE_NOT_MOUNTED');
});
test('existence is not readiness: EPERM and EACCES refuse listing and importing',async()=>{
 for(const code of ['EPERM','EACCES']){
  const h=setup({opendirSync(){throw denied(code)}});
  assert.equal((await h.adapter.statuses())[0].ready,false);
  await assert.rejects(h.adapter.list('gdrive'),e=>e.status===403&&e.code==='DRIVE_ACCESS_DENIED'&&e.diagnostic.root===root);
  await assert.rejects(h.adapter.importSource({provider:'gdrive',id:'capture.mcap'}),{code:'DRIVE_ACCESS_DENIED'});
  assert.deepEqual(h.calls(),{listCalls:0,importCalls:0});
 }
});
test('permission can fail on directory read after open; the handle is still closed',()=>{
 let closed=0;
 const result=probeDriveAccess(root,{fsImpl:{opendirSync(){return {readSync(){throw denied('EPERM')},closeSync(){closed++}}}}});
 assert.equal(result.ready,false);assert.equal(closed,1);
});
test('retry observes restored access without caching a denied result',async()=>{
 let blocked=true;
 const h=setup({opendirSync(){if(blocked)throw denied('EPERM');return readable.opendirSync()}});
 assert.equal(h.adapter.driveStatus().ready,false);blocked=false;
 assert.equal(h.adapter.driveStatus().ready,true);await h.adapter.list('gdrive');assert.equal(h.calls().listCalls,1);
});
test('nested-folder and import denial retain a structured recovery diagnostic',async()=>{
 const h=setup(readable,{list:async()=>{throw denied('EACCES')},importSource:async()=>{throw denied('EPERM')}});
 for(const operation of [()=>h.adapter.list('gdrive',{prefix:'Captures'}),()=>h.adapter.importSource({provider:'gdrive'})]){
  await assert.rejects(operation,e=>{
   const payload=sourceErrorPayload(e);assert.equal(payload.diagnostic.provider,'gdrive');
   assert.match(payload.error,/macOS denied/);assert.ok(payload.diagnostic.actions.includes('folder-access'));return true;
  });
 }
});
test('Drive path validation errors are not mislabeled as permission errors',async()=>{
 const h=setup(readable,{list:async()=>{throw Error('path escapes source root')}});
 await assert.rejects(h.adapter.list('gdrive',{prefix:'../../'}),e=>e.message==='path escapes source root'&&!e.diagnostic);
});
test('other source providers and unrelated statuses are preserved when Drive is denied',async()=>{
 const h=setup({opendirSync(){throw denied('EPERM')}});
 await h.adapter.list('s3');await h.adapter.importSource({provider:'local'});
 assert.deepEqual(h.calls(),{listCalls:1,importCalls:1});
 assert.deepEqual((await h.adapter.statuses())[1],{id:'s3',ready:true});
});
test('mount, IO, and permission failures have distinct diagnoses; non-Mac has no OS buttons',()=>{
 assert.equal(driveDiagnostic(denied('ENOENT'),root).code,'DRIVE_NOT_MOUNTED');
 assert.equal(driveDiagnostic(denied('EIO'),root).code,'DRIVE_UNAVAILABLE');
 const linux=driveDiagnostic(denied('EPERM'),root,{platform:'linux'});
 assert.deepEqual(linux.actions,['retry']);assert.doesNotMatch(linux.detail,/macOS|ChatGPT/);
});
test('generic API errors retain their prior structured message behavior',()=>{
 assert.deepEqual(sourceErrorPayload({message:{error:'structured'}}),{error:'{"error":"structured"}'});
 assert.deepEqual(sourceErrorPayload(Error('validation')),{error:'validation'});
});
test('recovery actions use fixed argv, never a shell or caller-supplied URL',async()=>{
 const calls=[],options={platform:'darwin',run:async(...args)=>calls.push(args)};
 for(const action of ['open-drive','open-folder','folder-access'])await openDriveRecovery(action,root,options);
 assert.deepEqual(calls.map(c=>c.slice(0,2)),[
  ['/usr/bin/open',['-a','Google Drive']],['/usr/bin/open',[root]],
  ['/usr/bin/open',['x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders']],
 ]);
 for(const action of ['chmod','__proto__','https://example.com',null])await assert.rejects(openDriveRecovery(action,root,options));
 await assert.rejects(openDriveRecovery('open-drive',root,{...options,platform:'linux'}));
 assert.equal(calls.length,3);
});
test('recovery launcher failures remain visible instead of reporting opened',async()=>{
 await assert.rejects(openDriveRecovery('open-drive',root,{platform:'darwin',run:async()=>{throw Error('app not installed')}}),/app not installed/);
});
test('actual source adapter lists and imports readable Drive captures after access check',async t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-drive-import-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
 const drive=path.join(dir,'Drive'),site=path.join(dir,'site');fs.mkdirSync(path.join(drive,'Captures'),{recursive:true});
 const bytes=Buffer.from('1\n00:00:00,000 --> 00:00:01,000\nflight pose\n');fs.writeFileSync(path.join(drive,'Captures','flight.srt'),bytes);
 const app=process.env.SPLAT_STUDIO_APP||'/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio/app';
 const {createSourceRegistry}=await import(pathToFileURL(path.join(app,'lib/sources.mjs')));
 const registry=withDriveAccess(createSourceRegistry({siteDir:site,env:{SPLAT_STUDIO_GDRIVE_ROOT:drive}}));
 const entries=await registry.list('gdrive',{prefix:'Captures'});assert.equal(entries.length,1);assert.equal(entries[0].name,'flight.srt');
 const result=await registry.importSource({provider:'gdrive',id:entries[0].id,name:entries[0].name});
 assert.deepEqual(fs.readFileSync(path.join(site,result.relativePath)),bytes);assert.equal(result.provider,'gdrive');
});
