import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {acquireAppleTrainingLease as acquire} from './apple-training-launch-lease.mjs';

const id=()=>`apple-${randomUUID()}`,lock=root=>path.join(root,'.apple-training-lease.json');
function fixture(t){const root=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-lease-')));fs.chmodSync(root,0o700);t.after(()=>fs.rmSync(root,{recursive:true,force:true}));return root;}
test('real exclusive reservation is private, job-bound and released only once',t=>{
  const jobsRoot=fixture(t),job=id(),lease=acquire({jobsRoot,id:job});t.after(()=>lease.release());
  assert.equal(fs.statSync(lock(jobsRoot)).mode&0o777,0o600);
  const value=JSON.parse(fs.readFileSync(lock(jobsRoot)));assert.equal(value.id,job);assert.equal(value.pid,process.pid);
  assert.ok(Object.isFrozen(lease));assert.equal(lease.scope,'cooperating-studio-processes');
  assert.equal(lease.isHeldFor(id()),false);assert.equal(lease.isHeldFor(job),true);lease.assertHeld();
  assert.throws(()=>acquire({jobsRoot,id:id()}),e=>e.code==='APPLE_LEASE_BUSY');
  assert.equal(lease.release(),true);assert.equal(lease.release(),false);assert.equal(lease.isHeldFor(job),false);
  assert.equal(fs.existsSync(lock(jobsRoot)),false);
  const next=acquire({jobsRoot,id:id(),purpose:'resume'});assert.equal(next.purpose,'resume');next.release();
});
test('another real Node process cannot acquire a held reservation',t=>{
  const jobsRoot=fixture(t),lease=acquire({jobsRoot,id:id()});t.after(()=>lease.release());
  const script=`import {acquireAppleTrainingLease as acquire} from ${JSON.stringify(new URL('./apple-training-launch-lease.mjs',import.meta.url).href)};
  try{const lease=acquire({jobsRoot:process.argv[1],id:process.argv[2]});lease.release();console.log('ACQUIRED')}
  catch(e){console.log(e.code);process.exitCode=e.code==='APPLE_LEASE_BUSY'?0:2}`;
  const child=()=>execFileSync(process.execPath,['--input-type=module','-e',script,jobsRoot,id()],{encoding:'utf8',timeout:3000});
  assert.equal(child().trim(),'APPLE_LEASE_BUSY');lease.release();assert.equal(child().trim(),'ACQUIRED');
});
test('process exit leaves a visible stale reservation and never authorizes lock stealing',t=>{
  const jobsRoot=fixture(t);
  const script=`import {acquireAppleTrainingLease as acquire} from ${JSON.stringify(new URL('./apple-training-launch-lease.mjs',import.meta.url).href)};
    acquire({jobsRoot:process.argv[1],id:process.argv[2]});process.exit(0);`;
  execFileSync(process.execPath,['--input-type=module','-e',script,jobsRoot,id()],{timeout:3000});
  const before=fs.readFileSync(lock(jobsRoot));
  assert.throws(()=>acquire({jobsRoot,id:id()}),e=>e.code==='APPLE_LEASE_BUSY');
  assert.deepEqual(fs.readFileSync(lock(jobsRoot)),before);
});
test('lease file mutation or replacement permanently invalidates ownership without deleting foreign files',async t=>{
  for(const mode of ['edit','same-byte-rewrite','replace','delete','link','permission'])await t.test(mode,t=>{
    const jobsRoot=fixture(t),job=id(),lease=acquire({jobsRoot,id:job}),file=lock(jobsRoot),before=fs.readFileSync(file);
    if(mode==='edit')fs.appendFileSync(file,'x');
    if(mode==='same-byte-rewrite')fs.writeFileSync(file,before);
    if(mode==='replace'){fs.renameSync(file,file+'.old');fs.writeFileSync(file,before,{mode:0o600});}
    if(mode==='delete')fs.unlinkSync(file);
    if(mode==='link')fs.linkSync(file,file+'.alias');
    if(mode==='permission')fs.chmodSync(file,0o640);
    assert.equal(lease.isHeldFor(job),false);
    assert.throws(()=>lease.assertHeld.call({isHeldFor:()=>true}),e=>e.code==='APPLE_LEASE_LOST');
    const current=fs.existsSync(file)?fs.readFileSync(file):null;
    assert.throws(()=>lease.release(),e=>e.code==='APPLE_LEASE_LOST');
    if(current)assert.deepEqual(fs.readFileSync(file),current);else assert.equal(fs.existsSync(file),false);
    assert.equal(lease.release(),false);
  });
});
test('changed root or ancestors revoke the reservation without following replacement trees',t=>{
  const base=fixture(t),jobsRoot=path.join(base,'jobs');fs.mkdirSync(jobsRoot,{mode:0o700});
  const lease=acquire({jobsRoot,id:id()});fs.renameSync(jobsRoot,jobsRoot+'.old');fs.mkdirSync(jobsRoot,{mode:0o700});
  fs.writeFileSync(lock(jobsRoot),'FOREIGN');assert.equal(lease.isHeldFor(lease.id),false);
  assert.throws(()=>lease.release(),e=>e.code==='APPLE_LEASE_LOST');assert.equal(fs.readFileSync(lock(jobsRoot),'utf8'),'FOREIGN');
  assert.ok(fs.existsSync(lock(jobsRoot+'.old')));
});
test('unsafe roots, symlinks, permissions and caller options refuse before reservation',async t=>{
  for(const mode of ['missing','relative','traversal','root','symlink','writable','id','purpose','extra','null'])await t.test(mode,t=>{
    const root=fixture(t),actual=path.join(root,'jobs');fs.mkdirSync(actual,{mode:0o700});
    const config={jobsRoot:actual,id:id()};
    if(mode==='missing')config.jobsRoot=path.join(root,'missing');
    if(mode==='relative')config.jobsRoot='relative';
    if(mode==='traversal')config.jobsRoot=actual+'/../jobs';
    if(mode==='root')config.jobsRoot='/';
    if(mode==='symlink'){fs.symlinkSync(actual,path.join(root,'alias'));config.jobsRoot=path.join(root,'alias');}
    if(mode==='writable')fs.chmodSync(actual,0o777);
    if(mode==='id')config.id='../../job';
    if(mode==='purpose')config.purpose='invented';
    if(mode==='extra')config.trusted=true;
    assert.throws(()=>acquire(mode==='null'?null:config));assert.equal(fs.existsSync(lock(actual)),false);
  });
});
test('pre-existing files, directories and symlinks at the reservation are never adopted or changed',async t=>{
  for(const type of ['file','directory','symlink'])await t.test(type,t=>{
    const jobsRoot=fixture(t),file=lock(jobsRoot);
    if(type==='file')fs.writeFileSync(file,'FOREIGN');
    if(type==='directory')fs.mkdirSync(file);
    if(type==='symlink'){fs.writeFileSync(path.join(jobsRoot,'target'),'FOREIGN');fs.symlinkSync('target',file);}
    const before=fs.lstatSync(file,{bigint:true});assert.throws(()=>acquire({jobsRoot,id:id()}),e=>e.code==='APPLE_LEASE_BUSY');
    assert.equal(fs.lstatSync(file,{bigint:true}).ino,before.ino);
  });
});
test('unrelated job files may change while ownership remains held',t=>{
  const jobsRoot=fixture(t),lease=acquire({jobsRoot,id:id()});t.after(()=>lease.release());
  fs.mkdirSync(path.join(jobsRoot,'different-job'));fs.writeFileSync(path.join(jobsRoot,'different-job','job.json'),'{}');
  assert.equal(lease.isHeldFor(lease.id),true);lease.release();
});
