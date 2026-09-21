import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {captureAppleTrainingRuntime} from './apple-training-runtime-provenance.mjs';

async function fixture(t){
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'apple-runtime-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  const roots={executable:root,renderer:path.join(root,'render'),training:path.join(root,'training')};
  await fs.mkdir(roots.renderer);await fs.mkdir(roots.training);
  const files=[{kind:'executable',root:'executable',relative:'native',bytes:16},
    {kind:'shader',root:'renderer',relative:'projection.spv',bytes:20},
    {kind:'shader',root:'training',relative:'adam.spv',bytes:20}];
  for(const row of files)await fs.writeFile(path.join(roots[row.root],row.relative),Buffer.alloc(row.bytes,4));
  const descriptor={schema:'apple-runtime-files-v1',pinnedRevision:'02f40876803a2cfb78c9602be2dc05a4e433280f',buildIdentity:'a'.repeat(64),
    scope:'executable-and-declared-shaders',gpuInitialized:false,runtimeAttested:false,resumeAuthorized:false,
    roots,files,unobserved:['dynamic-libraries','Vulkan-driver-and-OS','exclusive-writer-lease']};
  return {descriptor,binary:path.join(root,'native'),buildIdentity:descriptor.buildIdentity,runId:'synthetic-runtime'};
}
test('executable and both shader roots receive immutable original observations without authority',async t=>{
  const config=await fixture(t),captured=await captureAppleTrainingRuntime(config);
  assert.equal(captured.record.bytes,56);assert.equal(captured.record.inventories.length,3);
  assert.equal(captured.record.runtimeAttested,false);assert.equal(captured.record.resumeAuthorized,false);
  assert.ok(Object.isFrozen(captured.record.declaration.files));
  assert.ok(Object.isFrozen(captured.record.inventories[0].files[0]));
  const saved=JSON.stringify(captured.record);config.descriptor.files[0].bytes=1;
  assert.equal(await captured.revalidate(),captured.record);assert.equal(JSON.stringify(captured.record),saved);
});
test('native runtime declarations reject malformed versions, scope, roots, limits and identity',async t=>{
  const cases={
    schema:c=>c.descriptor.schema='future',pin:c=>c.descriptor.pinnedRevision='b'.repeat(40),
    build:c=>c.descriptor.buildIdentity='b'.repeat(64),flag:c=>c.descriptor.runtimeAttested=true,
    resume:c=>c.descriptor.resumeAuthorized=true,gpu:c=>c.descriptor.gpuInitialized=true,
    scope:c=>c.descriptor.scope='everything',unknown:c=>c.descriptor.extra=true,
    omissions:c=>c.descriptor.unobserved=[],unknownRoot:c=>c.descriptor.roots.driver='/other',
    relativeRoot:c=>c.descriptor.roots.renderer='relative',rootSlash:c=>c.descriptor.roots.renderer='/',
    escape:c=>c.descriptor.files[1].relative='../outside',absolute:c=>c.descriptor.files[1].relative='/outside',
    duplicate:c=>c.descriptor.files.push({...c.descriptor.files[1]}),missingGroup:c=>c.descriptor.files=c.descriptor.files.slice(0,2),
    wrongBinary:c=>c.binary=path.join(path.dirname(c.binary),'other'),twoBinaries:c=>c.descriptor.files.push({...c.descriptor.files[0],relative:'other'}),
    oversize:c=>c.descriptor.files[1].bytes=17*1024**2,zero:c=>c.descriptor.files[1].bytes=0,
    wrongKind:c=>c.descriptor.files[1].kind='executable',hugeCount:c=>c.descriptor.files=Array(257).fill(c.descriptor.files[1]),
    badRun:c=>c.runId='../run',field:c=>c.descriptor.files[1].arbitrary='field',
  };
  for(const [name,mutate] of Object.entries(cases))await t.test(name,async t=>{
    const config=await fixture(t);mutate(config);await assert.rejects(captureAppleTrainingRuntime(config),e=>e.code==='APPLE_RUNTIME_CHANGED');
  });
});
test('shader edits, rewrites and same-byte replacement invalidate original observation',async t=>{
  for(const mode of ['edit','rewrite','replace','delete','extent'])await t.test(mode,async t=>{
    const config=await fixture(t),captured=await captureAppleTrainingRuntime(config),saved=JSON.stringify(captured.record);
    const file=path.join(config.descriptor.roots.training,'adam.spv'),before=await fs.readFile(file);
    if(mode==='edit')await fs.writeFile(file,Buffer.alloc(20,8));
    if(mode==='rewrite')await fs.writeFile(file,before);
    if(mode==='replace'){await fs.rename(file,file+'.old');await fs.writeFile(file,before);await fs.unlink(file+'.old');}
    if(mode==='delete')await fs.unlink(file);
    if(mode==='extent')await fs.appendFile(file,'extra');
    await assert.rejects(captured.revalidate());assert.equal(JSON.stringify(captured.record),saved);
  });
});
test('links and original size discrepancies cannot be captured',async t=>{
  for(const mode of ['symlink','hardlink','rootSymlink','short','empty'])await t.test(mode,async t=>{
    const config=await fixture(t),root=config.descriptor.roots.training,file=path.join(root,'adam.spv');
    if(mode==='symlink'||mode==='hardlink'){
      const target=path.join(config.descriptor.roots.renderer,'projection.spv');await fs.unlink(file);
      if(mode==='symlink')await fs.symlink(target,file);else await fs.link(target,file);
    }
    if(mode==='rootSymlink'){await fs.rename(root,root+'.real');await fs.symlink(root+'.real',root);}
    if(mode==='short')await fs.truncate(file,19);
    if(mode==='empty')await fs.truncate(file,0);
    await assert.rejects(captureAppleTrainingRuntime(config));
  });
});
test('cross-root edits while a later root is read cannot pass capture',async t=>{
  const config=await fixture(t);let changed=false;
  await assert.rejects(captureAppleTrainingRuntime({...config,hooks:async event=>{
    if(!changed&&event.phase==='afterRead'&&event.path.endsWith('adam.spv')){
      changed=true;await fs.writeFile(config.binary,Buffer.alloc(16,7));
    }
  }}));assert.equal(changed,true);
});
test('cancel capture/revalidation, reject extra options, and permit terminal verification',async t=>{
  const config=await fixture(t),controller=new AbortController();controller.abort();
  await assert.rejects(captureAppleTrainingRuntime({...config,signal:controller.signal}));
  const c=await captureAppleTrainingRuntime(config);
  await assert.rejects(c.revalidate({signal:controller.signal}));await assert.rejects(c.revalidate({arbitrary:true}));
  assert.equal(await c.revalidate(),c.record);
});

async function withLibraries(t) {
  const config=await fixture(t),root=config.descriptor.roots.executable;
  const directory=path.join(root,'lib'),alias=path.join(root,'current-lib.dylib');
  await fs.mkdir(directory);const file=path.join(directory,'dependency.dylib');
  await fs.writeFile(file,Buffer.alloc(64,9));await fs.symlink(file,alias);
  config.descriptor.startupLibraries={schema:'apple-startup-libraries-v1',phase:'pre-gpu',loadedImageBytesHashed:false,
    images:[{kind:'system-image',loadedPath:'/usr/lib/libSystem.B.dylib',uuid:'1'.repeat(32)},
      {kind:'file',loadedPath:alias,uuid:'2'.repeat(32),file:{root:directory,relative:'dependency.dylib',bytes:64}}],
    unobserved:['system-shared-cache-bytes','late-loaded-libraries','loaded-image-versus-file-equality']};
  return {config,file,alias};
}
test('startup dylib files are hashed while system UUIDs remain metadata, without loaded-page authority',async t=>{
  const {config,file}=await withLibraries(t),captured=await captureAppleTrainingRuntime(config);
  assert.equal(captured.record.bytes,120);
  assert.equal(captured.record.inventories.length,4);
  const library=captured.record.inventories.find(row=>row.key==='library1');
  assert.equal(library.files[0].path,file);
  assert.equal(library.files[0].bytes,64);
  // Independently checked with Python hashlib over bytes([9]) * 64.
  assert.equal(library.files[0].sha256,'aa725e51a9d8e9a8abe3cefa68561d19a4b06c6f1526e46e3a55a23aef753c73');
  assert.equal(captured.record.declaration.startupLibraries.loadedImageBytesHashed,false);
  assert.ok(captured.record.unobserved.includes('dynamic-libraries'));
  assert.equal(captured.record.runtimeAttested,false);
  assert.equal(await captured.revalidate(),captured.record);
});
test('startup library rewrites, replacements and alias changes invalidate the original observation',async t=>{
  for(const mode of ['edit','rewrite','replace','delete','retarget'])await t.test(mode,async t=>{
    const {config,file,alias}=await withLibraries(t),captured=await captureAppleTrainingRuntime(config);
    if(mode==='edit')await fs.writeFile(file,Buffer.alloc(64,1));
    if(mode==='rewrite')await fs.writeFile(file,Buffer.alloc(64,9));
    if(mode==='replace'){await fs.rename(file,file+'.old');await fs.writeFile(file,Buffer.alloc(64,9));}
    if(mode==='delete')await fs.unlink(file);
    if(mode==='retarget'){
      await fs.writeFile(file+'.new',Buffer.alloc(64,9));await fs.unlink(alias);await fs.symlink(file+'.new',alias);
    }
    await assert.rejects(captured.revalidate());
  });
});
test('startup library declarations cannot invent complete attestation or bypass path and byte limits',async t=>{
  const cases={
    schema:c=>c.startupLibraries.schema='next',phase:c=>c.startupLibraries.phase='after-training',
    authority:c=>c.startupLibraries.loadedImageBytesHashed=true,missing:c=>c.startupLibraries.unobserved=[],
    extra:c=>c.startupLibraries.additional=true,empty:c=>c.startupLibraries.images=[],
    huge:c=>c.startupLibraries.images=Array(512).fill(c.startupLibraries.images[0]),
    uuid:c=>c.startupLibraries.images[1].uuid='bad',
    duplicate:c=>c.startupLibraries.images.push(structuredClone(c.startupLibraries.images[1])),
    nonSystem:c=>c.startupLibraries.images[0].loadedPath='/somewhere/invented.dylib',
    misclassified:c=>c.startupLibraries.images[1].kind='system-image',
    systemFile:c=>c.startupLibraries.images[1].loadedPath='/usr/lib/invented.dylib',
    zero:c=>c.startupLibraries.images[1].file.bytes=0,
    oversize:c=>c.startupLibraries.images[1].file.bytes=129*1024**2,
    escape:c=>c.startupLibraries.images[1].file.relative='../dependency.dylib',
    slash:c=>c.startupLibraries.images[1].file.root='/',
    directory:c=>c.startupLibraries.images[1].file.relative='subdir/dependency.dylib',
    binaryAlias:c=>c.startupLibraries.images[1].file={root:c.roots.executable,relative:'native',bytes:16},
  };
  for(const [name,mutate] of Object.entries(cases))await t.test(name,async t=>{
    const {config}=await withLibraries(t);mutate(config.descriptor);
    await assert.rejects(captureAppleTrainingRuntime(config),e=>e.code==='APPLE_RUNTIME_CHANGED');
  });
});
test('late edits to shaders or library aliases during another file read refuse capture',async t=>{
  for(const mode of ['shader','alias'])await t.test(mode,async t=>{
    const {config,file,alias}=await withLibraries(t);let mutated=false;
    await assert.rejects(captureAppleTrainingRuntime({...config,hooks:async event=>{
      if(!mutated&&event.phase==='afterRead'&&event.path===file){
        mutated=true;
        if(mode==='shader')await fs.writeFile(path.join(config.descriptor.roots.training,'adam.spv'),Buffer.alloc(20,7));
        else{await fs.writeFile(file+'.new',Buffer.alloc(64,9));await fs.unlink(alias);await fs.symlink(file+'.new',alias);}
      }
    }}));assert.equal(mutated,true);
  });
});
