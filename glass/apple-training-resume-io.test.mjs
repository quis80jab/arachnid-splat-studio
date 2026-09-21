import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {existsSync} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {createAppleResumeIO,AppleResumeIOError,APPLE_RESUME_IO_LIMITS} from './apple-training-resume-io.mjs';
import {appleResumeInventoryIdentity,appleResumeRecipeArguments} from './apple-training-resume.mjs';

const hash=b=>createHash('sha256').update(b).digest('hex');
const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f';
const B=s=>Buffer.from(s);
async function sandbox(t) {
  // macOS /var and /tmp are symlinks; the trusted test scope uses the actual path.
  const base=await fs.realpath(os.tmpdir()),outer=await fs.mkdtemp(path.join(base,'apple-resume-io-'));
  const root=path.join(outer,'approved');await fs.mkdir(root,{mode:0o700});
  t.after(()=>fs.rm(outer,{recursive:true,force:true}));
  const write=async(name,data)=>{const file=path.join(root,name);await fs.mkdir(path.dirname(file),{recursive:true});await fs.writeFile(file,data);return file;};
  return {root,outer,write};
}
async function refusal(codes,fn) {
  const expected=Array.isArray(codes)?codes:[codes];
  await assert.rejects(fn,e=>e instanceof AppleResumeIOError&&expected.includes(e.code),expected.join('/'));
}
const races=['UNSTABLE_FILE','UNSTABLE_PATH','UNSAFE_FILE','UNSAFE_PATH','ROOT_CHANGED','MISSING_FILE','SIZE_LIMIT'];

// Independent synthetic LFVKCP01 framing; no production writer is called and
// no test presents these bytes as native/GPU-produced continuation evidence.
function crc(data) {let c=0xffffffff;for(const b of data){c^=b;for(let k=0;k<8;k++)c=(c>>>1)^((c&1)?0xedb88320:0);}return (c^0xffffffff)>>>0;}
function checkpoint(version=1) {
  const arrays=[];
  for(const [g,n] of [['xyz',3],['sh0',3],['shN',4],['scaling',3],['rotation',4],['opacity',1]])for(const p of ['scene.','m.','v.'])arrays.push({name:p+g,count:n});
  if(version===2)arrays.push({name:'strategy.refinement_scores',count:1});
  const metadata={format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration:2,random_state:{mt19937_64:'synthetic: native state intentionally not certified'},schedule_state:{recipe:{version:1}},scene:{count:1,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
  const raw=Buffer.from(JSON.stringify(metadata)),header=Buffer.from('4c46564b43503031010000002000000000000000000000000000000000000000','hex');
  const payload=Buffer.alloc(version===1?216:220);for(let i=0;i<payload.length;i+=4)payload.writeFloatLE((i+1)/256,i);
  header.writeUInt32LE(version,8);header.writeBigUInt64LE(BigInt(raw.length),16);header.writeBigUInt64LE(BigInt(payload.length),24);
  const body=Buffer.concat([header,raw,payload]),tail=Buffer.alloc(4);tail.writeUInt32LE(crc(body));
  return {bytes:Buffer.concat([body,tail]),header,metadata:raw};
}

test('streaming proof uses real descriptor identity, exact bytes, bounded chunks and a known SHA vector',async t=>{
  const s=await sandbox(t);await s.write('abc',B('abc'));const reads=[];
  const io=await createAppleResumeIO({root:s.root,files:{input:{relative:'abc',maxBytes:3}},chunkBytes:2,hooks:e=>{if(e.phase==='afterRead')reads.push(e);}});
  const p=await io.hashFile('input'),stat=await fs.stat(`${s.root}/abc`,{bigint:true});
  assert.equal(p.sha256,'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(p.inode,String(stat.ino));assert.equal(p.device,String(stat.dev));assert.equal(p.bytes,3);
  assert.equal(p.canonicalPath,`${s.root}/abc`);assert.equal(p.links,1);assert.equal(p.kind,'file');assert.equal(p.stable,true);
  assert.ok(p.stamp.includes(String(stat.ctimeNs)));assert.ok(p.stamp.includes(String(stat.mtimeNs)));
  assert.deepEqual(reads.map(e=>[e.position,e.bytesRead]),[[0,2],[2,1],[3,0]]);
  assert.ok(Object.isFrozen(p));assert.deepEqual(await io.revalidate('input',p),p);
});
test('larger actual file is streamed without retaining payload data',async t=>{
  const s=await sandbox(t),data=Buffer.alloc(2*1024*1024+17,0x61);await s.write('large',data);let max=0,count=0;
  const io=await createAppleResumeIO({root:s.root,files:{large:{relative:'large'}},chunkBytes:8192,hooks:e=>{if(e.phase==='beforeRead'){count++;max=Math.max(max,e.length);}}});
  const p=await io.hashFile('large');assert.equal(p.sha256,hash(data));assert.ok(count>256);assert.equal(max,8192);assert.equal(p.data,undefined);
});
test('JSON proof binds returned exact bytes, parses strictly, and owns its buffer',async t=>{
  const s=await sandbox(t),data=B('{"name":"test","n":0.25}\n');await s.write('job.json',data);
  const io=await createAppleResumeIO({root:s.root,files:{job:{relative:'job.json',expected:{bytes:data.length,sha256:hash(data)}}},chunkBytes:3});
  const p=await io.readJSON('job');assert.deepEqual(p.value,{name:'test',n:.25});assert.deepEqual(p.data,data);assert.equal(p.sha256,hash(p.data));
  p.data.fill(0);const reread=await io.readJSON('job');assert.deepEqual(reread.data,data);assert.equal(reread.sha256,p.sha256);
});
for(const [label,data,code] of [
  ['duplicate keys',B('{"x":1,"x":2}'),'CORRUPT_JSON'],
  ['escaped duplicate keys',B('{"x":1,"\\u0078":2}'),'CORRUPT_JSON'],
  ['unsafe integer',B('{"x":9007199254740993}'),'CORRUPT_JSON'],
  ['invalid UTF8',Buffer.from([0xff]),'CORRUPT_JSON'],
  ['null root',B('null'),'CORRUPT_JSON'],['array root',B('[]'),'CORRUPT_JSON'],
  ['trailing bytes',B('{}x'),'CORRUPT_JSON']
])test(`JSON refuses ${label}`,async t=>{
  const s=await sandbox(t);await s.write('j',data);const io=await createAppleResumeIO({root:s.root,files:{j:{relative:'j'}}});
  await assert.rejects(()=>io.readJSON('j'),e=>e.code===code);
});
for(const version of [1,2])test(`synthetic checkpoint v${version} reads metadata and hashes the entire same opened file`,async t=>{
  const s=await sandbox(t),c=checkpoint(version);await s.write('state.lfapple',c.bytes);const reads=[];
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'state.lfapple',expected:{bytes:c.bytes.length,sha256:hash(c.bytes)}}},chunkBytes:31,hooks:e=>{if(e.phase==='afterRead')reads.push(e);}});
  const result=await io.readCheckpoint('cp');assert.equal(result.file.sha256,hash(c.bytes));assert.equal(result.file.bytes,c.bytes.length);
  assert.deepEqual(result.header,c.header);assert.deepEqual(result.metadataBytes,c.metadata);assert.equal(result.envelope.version,version);
  assert.equal(result.fullValidation,false);assert.equal(result.envelope.fullValidation,false);
  assert.equal(reads.reduce((n,e)=>n+e.bytesRead,0),c.bytes.length,'no second path read or skipped payload');
  assert.equal(reads.at(-1).bytesRead,0);assert.ok(reads.every(e=>e.bytesRead<=31));
});
test('prefix-only result cannot impersonate a file proof or checked expected hash',async t=>{
  const s=await sandbox(t),c=checkpoint();await s.write('cp',c.bytes);let read=0;
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'cp',expected:{bytes:c.bytes.length,sha256:'0'.repeat(64)}}},hooks:e=>{if(e.phase==='afterRead')read+=e.bytesRead;}});
  const p=await io.readCheckpointPrefix('cp');assert.equal(p.kind,'checkpoint-prefix-only');assert.equal(p.file,undefined);assert.equal(p.sha256,undefined);
  assert.equal(p.expectedHashChecked,false);assert.equal(p.fullValidation,false);assert.equal(read,32+c.metadata.length);assert.equal(p.bytesRead,read);
  assert.throws(()=>appleResumeInventoryIdentity(s.root,[p]),e=>e.code==='UNSAFE_PATH');
  await refusal('IDENTITY_MISMATCH',()=>io.readCheckpoint('cp'));
});
test('whole-file SHA detects a payload change that leaves metadata unchanged',async t=>{
  const s=await sandbox(t),c=checkpoint(),expected=hash(c.bytes);c.bytes[c.bytes.length-8]^=1;await s.write('cp',c.bytes);
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'cp',expected:{bytes:c.bytes.length,sha256:expected}}}});
  assert.equal((await io.readCheckpointPrefix('cp')).envelope.fullValidation,false);
  await refusal('IDENTITY_MISMATCH',()=>io.readCheckpoint('cp'));
});
test('IO alone never claims CRC/payload semantic validity, even for observed corrupt CRC bytes',async t=>{
  const s=await sandbox(t),c=checkpoint();c.bytes[c.bytes.length-1]^=1;await s.write('cp',c.bytes);
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'cp'}}}),p=await io.readCheckpoint('cp');
  assert.equal(p.file.sha256,hash(c.bytes));assert.equal(p.fullValidation,false);assert.equal(p.crc32,undefined);
});
for(const [label,change,code] of [
  ['CUDA magic',b=>b.write('LFKP'),'FOREIGN_CHECKPOINT'],['high-bit magic',b=>b[0]|=128,'FOREIGN_CHECKPOINT'],
  ['unknown version',b=>b.writeUInt32LE(99,8),'UNSUPPORTED_CHECKPOINT'],['bad header length',b=>b.writeUInt32LE(40,12),'UNSUPPORTED_CHECKPOINT'],
  ['huge metadata uint64',b=>b.writeBigUInt64LE(0xffffffffffffffffn,16),'SIZE_LIMIT'],
  ['huge payload uint64',b=>b.writeBigUInt64LE(0xffffffffffffffffn,24),'SIZE_LIMIT'],
  ['empty metadata',b=>b.writeBigUInt64LE(0n,16),'SIZE_LIMIT'],
  ['declared extent mismatch',b=>b.writeBigUInt64LE(215n,24),'CORRUPT_CHECKPOINT']
])test(`checkpoint rejects ${label} before metadata/payload allocation/read`,async t=>{
  const s=await sandbox(t),c=checkpoint();change(c.bytes);await s.write('cp',c.bytes);let read=0;
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'cp'}},hooks:e=>{if(e.phase==='afterRead')read+=e.bytesRead;}});
  await refusal(code,()=>io.readCheckpoint('cp'));assert.ok(read<=32);
});
test('short actual checkpoints and appended bytes refuse',async t=>{
  const s=await sandbox(t),c=checkpoint();await s.write('short',c.bytes.subarray(0,31));await s.write('truncated',c.bytes.subarray(0,-1));await s.write('extra',Buffer.concat([c.bytes,B('x')]));
  const io=await createAppleResumeIO({root:s.root,files:{short:{relative:'short'},truncated:{relative:'truncated'},extra:{relative:'extra'}}});
  for(const k of ['short','truncated','extra'])await refusal('CORRUPT_CHECKPOINT',()=>io.readCheckpoint(k));
});
test('bounds reject zero/oversized files and oversized JSON before any read',async t=>{
  const s=await sandbox(t);await s.write('empty',B(''));await s.write('large',B('12345'));await s.write('json',B('{}'));
  await fs.truncate(`${s.root}/json`,APPLE_RESUME_IO_LIMITS.jsonBytes+1);let reads=0;
  const io=await createAppleResumeIO({root:s.root,files:{empty:{relative:'empty'},large:{relative:'large',maxBytes:4},json:{relative:'json'}},hooks:e=>{if(e.phase==='beforeRead')reads++;}});
  for(const k of ['empty','large'])await refusal('SIZE_LIMIT',()=>io.hashFile(k));
  await refusal('SIZE_LIMIT',()=>io.readJSON('json'));assert.equal(reads,0);
});
test('expected size fails before reading and a supplied expected hash is never auto-authorized',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let reads=0;
  let io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a',expected:{bytes:4,sha256:hash(B('abc'))}}},hooks:e=>{if(e.phase==='beforeRead')reads++;}});
  await refusal('IDENTITY_MISMATCH',()=>io.hashFile('a'));assert.equal(reads,0);
  io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}}});const p=await io.hashFile('a');assert.equal(p.authorized,undefined);assert.equal(p.verified,undefined);
});
test('unknown keys and absolute/traversal/ambiguous paths cannot extend the server allowlist',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}}});
  for(const key of ['../a',`${s.root}/a`,'unregistered','constructor',null])await refusal('NOT_ALLOWLISTED',()=>io.hashFile(key));
  for(const name of ['/etc/passwd','../a','x/../a','./a','x//a','x/','x\\a','a\0b','a\nb'])await refusal('INVALID_ALLOWLIST',()=>createAppleResumeIO({root:s.root,files:{a:{relative:name}}}));
  await refusal('UNSAFE_PATH',()=>createAppleResumeIO({root:s.root+'/',files:{a:{relative:'a'}}}));
  await refusal('UNSAFE_PATH',()=>createAppleResumeIO({root:'/',files:{a:{relative:'etc/passwd'}}}));
});
test('configuration is copied, unknown options and excessive bounds are refused',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));const config={root:s.root,files:{a:{relative:'a'}}};
  const io=await createAppleResumeIO(config);config.files.a.relative='../secret';assert.equal((await io.hashFile('a')).sha256,hash(B('abc')));
  for(const options of [{chunkBytes:0},{chunkBytes:2**21},{inventoryBytes:2**40},{directoryEntries:2049},{timeoutMs:0},{spawn:()=>{}}])await refusal('INVALID_OPTIONS',()=>createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},...options}));
  await refusal('INVALID_ALLOWLIST',()=>createAppleResumeIO({root:s.root,files:{a:{relative:'a'},b:{relative:'a'}}}));
});
test('root, ancestor, descendant and leaf symlinks are refused even if they resolve inside the approved tree',async t=>{
  const s=await sandbox(t);await s.write('dir/a',B('abc'));
  await fs.symlink(s.root,`${s.outer}/alias`);await fs.symlink(`${s.root}/dir`,`${s.root}/alias`);await fs.symlink(`${s.root}/dir/a`,`${s.root}/leaf`);
  await refusal('UNSAFE_PATH',()=>createAppleResumeIO({root:`${s.outer}/alias`,files:{a:{relative:'dir/a'}}}));
  await refusal('UNSAFE_PATH',()=>createAppleResumeIO({root:`${s.outer}/alias/dir`,files:{a:{relative:'a'}}}));
  const io=await createAppleResumeIO({root:s.root,files:{dir:{relative:'alias/a'},leaf:{relative:'leaf'}}});
  await refusal('UNSAFE_PATH',()=>io.hashFile('dir'));await refusal('UNSAFE_FILE',()=>io.hashFile('leaf'));
});
test('hardlink aliases (inside or outside scope), directories and missing files refuse',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));await fs.link(`${s.root}/a`,`${s.outer}/outside-link`);await fs.mkdir(`${s.root}/dir`);
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'},dir:{relative:'dir'},missing:{relative:'missing'}}});
  await refusal('UNSAFE_FILE',()=>io.hashFile('a'));await refusal('UNSAFE_FILE',()=>io.hashFile('dir'));await refusal('MISSING_FILE',()=>io.hashFile('missing'));
});
test('FIFO is refused before open/read and cannot block hashing',async t=>{
  const s=await sandbox(t);execFileSync('/usr/bin/mkfifo',[`${s.root}/pipe`]);
  const events=[],io=await createAppleResumeIO({root:s.root,files:{a:{relative:'pipe'}},hooks:e=>events.push(e.phase)});
  await refusal('UNSAFE_FILE',()=>io.hashFile('a'));assert.ok(!events.includes('beforeOpen'));
});
test('root replacement after adapter creation refuses despite identical names/content',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}}});
  await fs.rename(s.root,`${s.outer}/old`);await fs.mkdir(s.root);await s.write('a',B('abc'));
  await refusal('ROOT_CHANGED',()=>io.hashFile('a'));
});
for(const [label,phase,mutate] of [
  ['leaf symlink swap before open','beforeOpen',async(s)=>{await fs.rename(`${s.root}/a`,`${s.root}/old`);await fs.symlink(`${s.root}/old`,`${s.root}/a`);}],
  ['FIFO swap before open','beforeOpen',async(s)=>{await fs.unlink(`${s.root}/a`);execFileSync('/usr/bin/mkfifo',[`${s.root}/a`]);}],
  ['leaf inode replacement after open','afterOpen',async(s)=>{await fs.rename(`${s.root}/a`,`${s.root}/old`);await s.write('a',B('abcdefgh'));}],
  ['in-place same-size mutation','afterRead',async(s)=>{const f=await fs.open(`${s.root}/a`,'r+');try{await f.write(B('Z'),0,1,7);}finally{await f.close();}}],
  ['truncation during read','afterRead',async(s)=>fs.truncate(`${s.root}/a`,1)],
  ['append during read','afterRead',async(s)=>fs.appendFile(`${s.root}/a`,B('extra'))],
  ['hardlink creation during read','afterRead',async(s)=>fs.link(`${s.root}/a`,`${s.outer}/link`)],
  ['chmod during read','afterRead',async(s)=>fs.chmod(`${s.root}/a`,0o400)],
  ['leaf replacement after last read','beforeValidate',async(s)=>{await fs.rename(`${s.root}/a`,`${s.root}/old`);await s.write('a',B('abcdefgh'));}]
])test(`deterministic real race refuses ${label}`,async t=>{
  const s=await sandbox(t);await s.write('a',B('abcdefgh'));let done=false,closed=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},chunkBytes:2,hooks:async e=>{
    if(e.phase==='fileClosed')closed++;
    if(!done&&e.phase===phase){done=true;await mutate(s);}
  }});
  await refusal(races,()=>io.hashFile('a'));assert.equal(done,true);if(phase!=='beforeOpen')assert.equal(closed,1);
});
test('restoring mtime cannot hide a write because the stamp includes ctime nanoseconds',async t=>{
  const s=await sandbox(t);await s.write('a',B('abcdefgh'));const original=await fs.stat(`${s.root}/a`);let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},chunkBytes:2,hooks:async e=>{
    if(e.phase==='afterRead'&&!done){done=true;await fs.writeFile(`${s.root}/a`,B('ABCDEFGH'));await fs.utimes(`${s.root}/a`,original.atime,original.mtime);}
  }});await refusal('UNSTABLE_FILE',()=>io.hashFile('a'));
});
test('ancestor directory swap after open is detected before reading file contents',async t=>{
  const s=await sandbox(t);await s.write('dir/a',B('abc'));let done=false,reads=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'dir/a'}},hooks:async e=>{
    if(e.phase==='afterRead')reads++;
    if(e.phase==='afterOpen'&&!done){done=true;await fs.rename(`${s.root}/dir`,`${s.root}/saved`);await fs.symlink(`${s.root}/saved`,`${s.root}/dir`);}
  }});await refusal(races,()=>io.hashFile('a'));assert.equal(reads,0);
});
test('ancestor redirect to an outside same-size file before open yields no payload reads',async t=>{
  const s=await sandbox(t);await s.write('dir/a',B('abc'));await fs.mkdir(`${s.outer}/outside`);await fs.writeFile(`${s.outer}/outside/a`,B('XYZ'));
  let done=false,reads=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'dir/a'}},hooks:async e=>{
    if(e.phase==='afterRead')reads++;
    if(e.phase==='beforeOpen'&&!done){done=true;await fs.rename(`${s.root}/dir`,`${s.root}/saved`);await fs.symlink(`${s.outer}/outside`,`${s.root}/dir`);}
  }});await refusal(races,()=>io.hashFile('a'));assert.equal(reads,0);
});
test('checkpoint replaced after metadata read cannot mix one header with another payload proof',async t=>{
  const s=await sandbox(t),c=checkpoint();await s.write('cp',c.bytes);let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{cp:{relative:'cp'}},hooks:async e=>{
    if(e.phase==='afterRead'&&e.position===32&&!done){done=true;await fs.rename(`${s.root}/cp`,`${s.root}/old`);await s.write('cp',c.bytes);}
  }});await refusal(races,()=>io.readCheckpoint('cp'));assert.equal(done,true);
});
test('real permission error fails closed without manufacturing a proof',async t=>{
  if(process.getuid?.()===0){t.skip('root bypasses file read permissions');return;}
  const s=await sandbox(t);await s.write('a',B('abc'));const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}}});
  await fs.chmod(`${s.root}/a`,0);
  try{await refusal('ACCESS_DENIED',()=>io.hashFile('a'));}finally{await fs.chmod(`${s.root}/a`,0o600);}
});
test('injected IO fault closes the real file and does not poison the adapter',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let fault=true,closed=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},hooks:e=>{
    if(e.phase==='fileClosed')closed++;
    if(e.phase==='beforeRead'&&fault){fault=false;throw Object.assign(new Error('injected read failure'),{code:'EIO'});}
  }});await refusal('IO_FAILURE',()=>io.hashFile('a'));assert.equal(closed,1);assert.equal((await io.hashFile('a')).sha256,hash(B('abc')));assert.equal(closed,2);
});
test('abort before/during streaming refuses and releases descriptors',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));const early=new AbortController();early.abort();let closed=0;
  const signal=new AbortController(),io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},hooks:e=>{if(e.phase==='afterRead')signal.abort();if(e.phase==='fileClosed')closed++;}});
  await refusal('ABORTED',()=>io.hashFile('a',{signal:early.signal}));assert.equal(closed,0);
  await refusal('ABORTED',()=>io.hashFile('a',{signal:signal.signal}));assert.equal(closed,1);
});
test('deadline exceeded by a test hook fails closed and closes the file',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let closed=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},timeoutMs:100,hooks:async e=>{
    if(e.phase==='beforeRead')await new Promise(resolve=>setTimeout(resolve,150));
    if(e.phase==='fileClosed')closed++;
  }});await refusal('TIME_LIMIT',()=>io.hashFile('a'));assert.equal(closed,1);
});
test('inventory digest matches independent exact wire JSON and existing policy',async t=>{
  const s=await sandbox(t);await s.write('a',B('a'));await s.write('Z',B('Z'));await s.write('sub/b',B('bb'));
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'},z:{relative:'Z'},b:{relative:'sub/b'}}});
  const inv=await io.inventory(['b','a','z']);assert.equal(inv.bytes,4);assert.equal(inv.completeTree,false);
  assert.deepEqual(inv.files.map(p=>path.relative(s.root,p.path)),['sub/b','a','Z']);
  const wire=JSON.stringify([['Z',1,hash(B('Z'))],['a',1,hash(B('a'))],['sub/b',2,hash(B('bb'))]]);
  assert.equal(inv.identity,hash(B(wire)));assert.equal(inv.identity,appleResumeInventoryIdentity(s.root,inv.files));
  assert.equal((await io.inventory(['z','b','a'])).identity,inv.identity);
  await refusal('INVALID_INVENTORY',()=>io.inventory(['a','a']));await refusal('INVALID_INVENTORY',()=>io.inventory([]));await refusal('NOT_ALLOWLISTED',()=>io.inventory(['other']));
});
test('aggregate inventory byte cap is checked before streaming any file',async t=>{
  const s=await sandbox(t);await s.write('a',B('abcd'));await s.write('b',B('efgh'));let reads=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'},b:{relative:'b'}},inventoryBytes:7,hooks:e=>{if(e.phase==='beforeRead')reads++;}});
  await refusal('SIZE_LIMIT',()=>io.inventory(['a','b']));assert.equal(reads,0);
});
test('inventory rechecks earlier files after later reads and fails the entire result on a race',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));await s.write('b',B('def'));let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'},b:{relative:'b'}},hooks:async e=>{
    if(e.phase==='beforeInventoryValidate'&&!done){done=true;await fs.writeFile(`${s.root}/a`,B('ABC'));}
  }});await refusal('UNSTABLE_FILE',()=>io.inventory(['a','b']));
});
test('file changed between inventory preflight and hashing is refused even if its bytes still fit',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let opens=0;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},hooks:async e=>{
    if(e.phase==='fileClosed'&&++opens===1)await fs.writeFile(`${s.root}/a`,B('ABC'));
  }});await refusal('UNSTABLE_FILE',()=>io.inventory(['a']));
});
test('full revalidation detects replacement and rejects forged prior content identity',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}}}),p=await io.hashFile('a');
  await refusal('UNSTABLE_FILE',()=>io.revalidate('a',{...p,sha256:'0'.repeat(64)}));
  await fs.rename(`${s.root}/a`,`${s.root}/old`);await s.write('a',B('abc'));await refusal('UNSTABLE_FILE',()=>io.revalidate('a',p));
});
test('explicit bounded directory scope lists nested files AND empty directories without calling it a hash proof',async t=>{
  const s=await sandbox(t);await s.write('prepared/0.rgb32',B('rgb'));await s.write('output/report.json',B('{}'));await fs.mkdir(`${s.root}/empty`);
  const io=await createAppleResumeIO({root:s.root,files:{report:{relative:'output/report.json'}},directories:{job:''}}),d=await io.listDirectory('job');
  assert.deepEqual(d.files,['output/report.json','prepared/0.rgb32']);assert.deepEqual(d.directories,['empty','output','prepared']);assert.equal(d.completeTree,true);assert.equal(d.hashed,false);assert.equal(d.mode,0o700);assert.equal(d.sha256,undefined);
  await refusal('NOT_ALLOWLISTED',()=>io.listDirectory('../'));
});
test('directory inventory rejects symlinks, hardlinks, FIFOs and empty files',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},directories:{job:''}});
  await fs.symlink(`${s.root}/a`,`${s.root}/bad`);await refusal('UNSAFE_PATH',()=>io.listDirectory('job'));await fs.unlink(`${s.root}/bad`);
  await fs.link(`${s.root}/a`,`${s.root}/bad`);await refusal('UNSAFE_FILE',()=>io.listDirectory('job'));await fs.unlink(`${s.root}/bad`);
  execFileSync('/usr/bin/mkfifo',[`${s.root}/bad`]);await refusal('UNSAFE_PATH',()=>io.listDirectory('job'));await fs.unlink(`${s.root}/bad`);
  await s.write('bad',B(''));await refusal('SIZE_LIMIT',()=>io.listDirectory('job'));
});
test('directory entry/depth limits fail closed rather than returning a partial listing',async t=>{
  const s=await sandbox(t);await s.write('a/b/c/file',B('abc'));
  const a=await createAppleResumeIO({root:s.root,files:{f:{relative:'a/b/c/file'}},directories:{job:''},directoryDepth:1});
  await refusal('SIZE_LIMIT',()=>a.listDirectory('job'));
  const b=await createAppleResumeIO({root:s.root,files:{f:{relative:'a/b/c/file'}},directories:{job:''},directoryEntries:2});
  await refusal('SIZE_LIMIT',()=>b.listDirectory('job'));
});
for(const phase of ['afterDirectoryOpen','afterDirectoryRead','beforeDirectoryValidate'])test(`directory addition race at ${phase} refuses`,async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},directories:{job:''},hooks:async e=>{
    if(e.phase===phase&&!done){done=true;await s.write('added',B('x'));}
  }});await refusal('UNSTABLE_PATH',()=>io.listDirectory('job'));
});
test('directory discovery rechecks a nested file changed after its directory was enumerated',async t=>{
  const s=await sandbox(t);await s.write('nested/a',B('abc'));let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'nested/a'}},directories:{job:''},hooks:async e=>{
    if(e.phase==='beforeDirectoryValidate'&&!done){done=true;await fs.writeFile(`${s.root}/nested/a`,B('ABC'));}
  }});await refusal('UNSTABLE_PATH',()=>io.listDirectory('job'));
});
test('absence observation uses a registered leaf under existing verified parents; never reserves it',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},directories:{output:'output',root:'',missingParent:'missing/output'}});
  const p=await io.checkAbsent('output');assert.equal(p.absent,true);assert.equal(p.reserved,false);assert.equal(p.path,`${s.root}/output`);assert.equal(existsSync(p.path),false);
  await refusal('NOT_ALLOWLISTED',()=>io.checkAbsent('/untrusted/path'));
  await refusal('UNSAFE_PATH',()=>io.checkAbsent('root'));await refusal('MISSING_FILE',()=>io.checkAbsent('missingParent'));
  await fs.mkdir(p.path);await refusal('PATH_EXISTS',()=>io.checkAbsent('output'));
  await fs.rmdir(p.path);await fs.symlink(`${s.root}/does-not-exist`,p.path);await refusal('PATH_EXISTS',()=>io.checkAbsent('output'));
});
test('directory creation after an absence probe invalidates that observation',async t=>{
  const s=await sandbox(t);await s.write('a',B('abc'));let done=false;
  const io=await createAppleResumeIO({root:s.root,files:{a:{relative:'a'}},directories:{output:'output'},hooks:async e=>{
    if(e.phase==='afterAbsenceCheck'&&!done){done=true;await fs.mkdir(`${s.root}/output`);}
  }});await refusal('UNSTABLE_PATH',()=>io.checkAbsent('output'));
});

// Fixed, previously observed local evidence only. No scan for alternative jobs.
const repo=path.dirname(fileURLToPath(import.meta.url));
const realJob=path.join(repo,'workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48');
test('real saved job: bounded JSON, one prepared tensor and checkpoint prefix only', {skip:!existsSync(`${realJob}/output/state.lfapple`)},async()=>{
  let cpBytes=0;
  const io=await createAppleResumeIO({root:realJob,files:{job:{relative:'job.json'},manifest:{relative:'prepared/dataset.json'},rgb:{relative:'prepared/0000.rgb32',maxBytes:589824},cp:{relative:'output/state.lfapple'}},hooks:e=>{if(e.key==='cp'&&e.phase==='afterRead')cpBytes+=e.bytesRead;}});
  const record=await io.readJSON('job'),manifest=await io.readJSON('manifest'),rgb=await io.hashFile('rgb'),cp=await io.readCheckpointPrefix('cp');
  assert.equal(record.value.job.id,'apple-03254992-dfde-406e-8459-3c0d2add8c48');assert.equal(manifest.value.frames.length,256);
  assert.equal(rgb.sha256,manifest.value.frames[0].sha256);assert.equal(rgb.bytes,256*192*3*4);
  assert.equal(cp.envelope.metadata.iteration,63);assert.equal(cp.fullValidation,false);assert.equal(cp.file,undefined);
  assert.equal(cpBytes,32+7861);assert.equal(cp.fileBytes,372007897);
  assert.throws(()=>appleResumeRecipeArguments(cp.envelope.metadata),e=>e.code==='UNSUPPORTED_RECIPE');
});
const shaderRoot='/Users/ben/work/lichtfeld-local-build/training/training-shaders';
test('real known runtime shader: bounded read-only proof; no build/device invocation', {skip:!existsSync(`${shaderRoot}/depth_loss.spv`)},async()=>{
  const io=await createAppleResumeIO({root:shaderRoot,files:{depth:{relative:'depth_loss.spv',maxBytes:1024*1024}}});
  const p=await io.hashFile('depth');assert.match(p.sha256,/^[a-f0-9]{64}$/);assert.ok(p.bytes>20);assert.equal(p.bytes%4,0);assert.equal(p.authorized,undefined);
});
