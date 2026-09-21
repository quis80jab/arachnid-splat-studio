import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {captureAppleTrainingSource} from './apple-training-source-provenance.mjs';

async function fixture(t) {
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'apple-source-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  for(const dir of ['images','sparse/0','meta'])await fs.mkdir(path.join(root,dir),{recursive:true});
  for(const name of ['images/a.png','images/b.png','sparse/0/cameras.bin','sparse/0/images.bin'])await fs.writeFile(path.join(root,name),'synthetic '+name);
  return {root,runId:'synthetic-source'};
}
test('original source inventory contains every image and both models; revalidation is read only',async t=>{
  const config=await fixture(t),captured=await captureAppleTrainingSource(config);
  assert.equal(captured.record.files.length,4);
  assert.equal(captured.record.resumeAuthorized,false);assert.equal(captured.record.runtimeAttested,false);
  assert.equal(await captured.revalidate(),captured.record);
  assert.ok(Object.isFrozen(captured.record.files));assert.ok(Object.isFrozen(captured.record.files[0]));
  const rows=captured.record.files.map(f=>[f.path.slice(config.root.length+1),f.bytes,f.sha256]).sort((a,b)=>a[0].localeCompare(b[0]));
  assert.equal(captured.record.identity,createHash('sha256').update(JSON.stringify(rows)).digest('hex'));
  assert.deepEqual((await fs.readdir(config.root)).sort(),['images','meta','sparse']);
});
test('saved split and points are part of the original source observation',async t=>{
  const config=await fixture(t);
  for(const name of ['meta/evaluation-split.json','sparse/0/points3D.bin'])await fs.writeFile(path.join(config.root,name),'synthetic '+name);
  const c=await captureAppleTrainingSource(config);assert.equal(c.record.files.length,6);
  await fs.writeFile(path.join(config.root,'meta/evaluation-split.json'),'new split');
  await assert.rejects(c.revalidate());
});
test('source mutations and file-set changes fail without replacing the original proof',async t=>{
  const actions={
    pixel:async root=>fs.writeFile(path.join(root,'images/a.png'),'changed pixels'),
    sameBytes:async root=>{const p=path.join(root,'images/a.png');await fs.writeFile(p,await fs.readFile(p));},
    model:async root=>fs.writeFile(path.join(root,'sparse/0/images.bin'),'changed poses'),
    newImage:async root=>fs.writeFile(path.join(root,'images/c.png'),'new'),
    removed:async root=>fs.unlink(path.join(root,'images/b.png')),
    newSplit:async root=>fs.writeFile(path.join(root,'meta/evaluation-split.json'),'new'),
    newPoints:async root=>fs.writeFile(path.join(root,'sparse/0/points3D.bin'),'new'),
    sameByteReplacement:async root=>{const p=path.join(root,'images/a.png'),bytes=await fs.readFile(p);await fs.rename(p,p+'.old');await fs.writeFile(p,bytes);await fs.unlink(p+'.old');},
  };
  for(const [name,change] of Object.entries(actions))await t.test(name,async t=>{
    const config=await fixture(t),c=await captureAppleTrainingSource(config),original=JSON.stringify(c.record);
    await change(config.root);await assert.rejects(c.revalidate());assert.equal(JSON.stringify(c.record),original);
  });
});
test('links, special entries, empty inputs and escaped roots refuse',async t=>{
  for(const mode of ['symlink','hardlink','empty','directorySymlink','rootSymlink'])await t.test(mode,async t=>{
    const config=await fixture(t),p=path.join(config.root,'images/a.png');
    if(mode==='symlink'){await fs.unlink(p);await fs.symlink(path.join(config.root,'images/b.png'),p);}
    if(mode==='hardlink'){await fs.unlink(p);await fs.link(path.join(config.root,'images/b.png'),p);}
    if(mode==='empty')await fs.truncate(p,0);
    if(mode==='directorySymlink'){await fs.rename(path.join(config.root,'images'),path.join(config.root,'original-images'));await fs.symlink('original-images',path.join(config.root,'images'));}
    if(mode==='rootSymlink'){const alias=config.root+'-alias';await fs.symlink(config.root,alias);t.after(()=>fs.unlink(alias));config.root=alias;}
    await assert.rejects(captureAppleTrainingSource(config));
  });
});
test('cancellation can stop capture or revalidation; a terminal verification can use a fresh signal',async t=>{
  const config=await fixture(t),controller=new AbortController();controller.abort();
  await assert.rejects(captureAppleTrainingSource({...config,signal:controller.signal}));
  const c=await captureAppleTrainingSource(config);
  await assert.rejects(c.revalidate({signal:controller.signal}));assert.equal(await c.revalidate(),c.record);
});
test('a file replaced during streaming never yields an accepted original identity',async t=>{
  const config=await fixture(t);let changed=false;
  await assert.rejects(captureAppleTrainingSource({...config,hooks:async event=>{
    if(!changed&&event.phase==='afterRead'&&event.path.endsWith('/images/a.png')){
      changed=true;await fs.writeFile(event.path,'different bytes');
    }
  }}));assert.equal(changed,true);
});
