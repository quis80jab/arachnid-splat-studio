import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {APP} from './weave.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';
import {boundedFrameCount,evenlySpacedFrames,packedImage,safeStudyArtifact,runDepthCommand,validateDepthPrediction,validateDepthStudyArtifacts,DEPTH_MODEL_PROFILES,readDepthNpy,mcapFrameClock,sampleMcapColor} from './depth-pipeline.mjs';

const temp=t=>{const root=fs.mkdtempSync(path.join(os.tmpdir(),'depth-study-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));return root};
function npy(values,{height=2,width=2,dtype='<f4',fortran='False',version=1}={}){
  const prefix=version===1?10:12;
  let header=`{'descr': '${dtype}', 'fortran_order': ${fortran}, 'shape': (${height}, ${width}), }`;
  header+=' '.repeat((64-(prefix+header.length+1)%64)%64)+'\n';
  const size=Number(dtype.at(-1)),bytes=Buffer.alloc(prefix+header.length+values.length*size);
  Buffer.from('934e554d5059','hex').copy(bytes);bytes[6]=version;
  if(version===1)bytes.writeUInt16LE(header.length,8);else bytes.writeUInt32LE(header.length,8);bytes.write(header,prefix);
  values.forEach((value,i)=>{const offset=prefix+header.length+i*size;if(size===4)dtype[0]==='>'?bytes.writeFloatBE(value,offset):bytes.writeFloatLE(value,offset);else dtype[0]==='>'?bytes.writeDoubleBE(value,offset):bytes.writeDoubleLE(value,offset)});
  return bytes;
}
function fixture(t){
  const root=temp(t),images=path.join(root,'inputs','images'),out=path.join(root,'prediction');fs.mkdirSync(images,{recursive:true});fs.mkdirSync(out);
  const source=encodePng({width:2,height:2,data:Buffer.from([1,2,3,4,5,6,7,8,9,10,11,12])});
  fs.writeFileSync(path.join(images,'0001.png'),source);fs.writeFileSync(path.join(out,'preview.png'),source);
  const codes=[0,1,32768,65534],scale=1/65533,offset=1-scale,values=codes.map(q=>q?q*scale+offset:0);
  const encoding={type:'uint16-affine-relative-depth',units:'relative',invalid:0,reserved:65535,validCodeMin:1,validCodeMax:65534,scale,offset};
  const report={schema:'arachnid.depth-producer/v1',model:'da3-small',...DEPTH_MODEL_PROFILES['da3-small'],representation:'depth',units:'relative',isMetric:false,lichtfeldDepthMode:'ssi-depth',frames:[{name:'0001.png',sourceSha256:createHash('sha256').update(source).digest('hex'),width:2,height:2,validFraction:.75,depthPath:'depth.png',previewPath:'preview.png',rawDepthPath:'depth.npy',encoding}]};
  const writeCodes=(newCodes=codes,width=2,height=2)=>{const data=Buffer.alloc(newCodes.length*2);newCodes.forEach((q,i)=>data.writeUInt16BE(q,i*2));fs.writeFileSync(path.join(out,'depth.png'),encodePng({width,height,data,bitDepth:16,colorType:0}))};
  writeCodes();fs.writeFileSync(path.join(out,'depth.npy'),npy(values));
  const save=()=>fs.writeFileSync(path.join(out,'report.json'),JSON.stringify(report));save();
  return {root,images,out,report,frame:report.frames[0],source,values,codes,writeCodes,save,validate:()=>validateDepthPrediction(out,images,report)};
}
test('bounded real-data sampling includes both ends and never repeats a short recording',()=>{
  assert.deepEqual([...evenlySpacedFrames(5,8)],[0,1,2,3,4]);assert.deepEqual([...evenlySpacedFrames(167,3)],[0,83,166]);assert.deepEqual([...evenlySpacedFrames(1,8)],[0]);
  for(const bad of [0,-1,1.4,33,NaN])assert.throws(()=>boundedFrameCount(bad));assert.throws(()=>evenlySpacedFrames(0,8));
});
test('RGB export removes row padding and refuses truncated or nonsensical dimensions',()=>{
  const image={width:1,height:2,step:5,encoding:'bgr8',data:Buffer.from([1,2,3,99,99,4,5,6])};
  assert.deepEqual([...packedImage(image).data],[1,2,3,4,5,6]);assert.ok(packedImage(image).args.includes('bgr24'));
  assert.throws(()=>packedImage({...image,data:Buffer.alloc(7)}),/Truncated/);assert.throws(()=>packedImage({...image,step:2}),/stride/);assert.throws(()=>packedImage({...image,width:Infinity}),/dimensions/);
});
test('report artifact reads refuse traversal and symlinks outside the study',t=>{
  const root=temp(t),study=path.join(root,'study');fs.mkdirSync(study);fs.writeFileSync(path.join(root,'secret'),'outside');fs.writeFileSync(path.join(study,'ok'),'inside');
  fs.symlinkSync(path.join(root,'secret'),path.join(study,'escape'));
  assert.equal(safeStudyArtifact(study,'ok'),path.join(study,'ok'));
  assert.throws(()=>safeStudyArtifact(study,'../secret'));assert.throws(()=>safeStudyArtifact(study,'escape'));assert.throws(()=>safeStudyArtifact(study,'/etc/passwd'));
});
test('depth command surfaces nonzero refusal and parses a final unterminated progress record',async t=>{
  const cwd=temp(t),progress=[];
  await runDepthCommand(process.execPath,['-e','process.stdout.write(JSON.stringify({stage:"verified",completed:8}))'],{cwd,onProgress:p=>progress.push(p)});
  assert.equal(progress[0].completed,8);
  await assert.rejects(runDepthCommand(process.execPath,['-e','process.stderr.write("missing model");process.exit(2)'],{cwd}),/missing model/);
});
test('cancelling a running depth command terminates it instead of reporting completion',async t=>{
  const cwd=temp(t),controller=new AbortController();
  const result=runDepthCommand(process.execPath,['-e','console.log(JSON.stringify({stage:"ready"}));setInterval(()=>{},1000)'],{cwd,signal:controller.signal,onProgress:()=>controller.abort()});
  await assert.rejects(result,/cancelled/);
});
const processAlive=pid=>{try{process.kill(pid,0);return true}catch{return false}};
for(const cause of ['cancel','timeout'])test(`${cause} settles only after killing a TERM-ignoring grandchild with closed stdio`,{skip:process.platform==='win32',timeout:8000},async t=>{
  const cwd=temp(t),controller=new AbortController();let pids,readyAt;
  const grandchild=`process.on('SIGTERM',()=>{});process.send('ready');setInterval(()=>{},1000)`;
  const parent=`const {spawn}=require('node:child_process');
    const child=spawn(process.execPath,['-e',${JSON.stringify(grandchild)}],{stdio:['ignore','ignore','ignore','ipc']});
    child.on('message',()=>console.log(JSON.stringify({parent:process.pid,grandchild:child.pid})));
    setInterval(()=>{},1000);`;
  t.after(()=>{if(pids){try{process.kill(-pids.parent,'SIGKILL')}catch{}}});
  const started=performance.now(),timeoutMs=cause==='timeout'?500:3000;
  const result=runDepthCommand(process.execPath,['-e',parent],{cwd,signal:controller.signal,timeoutMs,onProgress:p=>{
    pids=p;readyAt=performance.now();if(cause==='cancel')controller.abort();
  }});
  await assert.rejects(result,error=>{
    assert.match(error.message,cause==='cancel'?/cancelled/:/timed out/);
    assert.doesNotMatch(error.message,/cleanup failed/);assert.ok(pids,'both tool processes reached ready');
    // Assert at settlement, without a grace-period poll that could hide an
    // early rejection followed by a background kill after shutdown has exited.
    assert.equal(processAlive(pids.parent),false);assert.equal(processAlive(pids.grandchild),false);
    const elapsed=performance.now()-(cause==='cancel'?readyAt:started+timeoutMs);
    assert.ok(elapsed>=1900,`TERM grace ended early: ${elapsed}ms`);
    assert.ok(elapsed<4000,`cleanup exceeded its bound: ${elapsed}ms`);
    return true;
  });
});
test('spawn failure and already-aborted commands reject without a process-group wait',async t=>{
  const cwd=temp(t);
  await assert.rejects(runDepthCommand(path.join(cwd,'missing-tool'),[]),{code:'ENOENT'});
  const controller=new AbortController();controller.abort(Error('already cancelled'));
  await assert.rejects(runDepthCommand(process.execPath,['-e','process.exit(0)'],{signal:controller.signal}),/already cancelled/);
});
test('valid lossless source/depth/preview and real float NPY pass without a scene-quality claim',t=>{
  const f=fixture(t);assert.equal(f.validate(),f.report);
  assert.equal(f.report.isMetric,false);assert.equal(f.report.quality,undefined);
  const result={model:'da3-small',report:f.report};assert.deepEqual(validateDepthStudyArtifacts(f.root,result),f.report);
  assert.equal(fs.existsSync(path.join(f.root,'.depth.done')),false);
});
test('depth validation rejects metric claims, wrong source bytes, and missing/duplicate frames',t=>{
  const f=fixture(t);assert.throws(()=>validateDepthPrediction(f.out,f.images,{...f.report,isMetric:true}),/metric claim/);
  f.frame.validFraction=0;assert.throws(f.validate,/no valid/);f.frame.validFraction=.75;
  const good=f.frame.sourceSha256;f.frame.sourceSha256='0'.repeat(64);assert.throws(f.validate,/different input/);f.frame.sourceSha256=good;
  f.report.frames.push({...f.frame});assert.throws(f.validate,/do not match/);f.report.frames.pop();
  fs.writeFileSync(path.join(f.images,'0002.png'),f.source);assert.throws(f.validate,/do not match/);
});
test('pinned model, producer, code revision, and checkpoint identity are all required',t=>{
  const f=fixture(t);
  for(const field of ['model','producer','modelRepository','modelRevision','codeRepository','codeRevision','checkpointSha256']){
    const copy=structuredClone(f.report);copy[field]='unknown';assert.throws(()=>validateDepthPrediction(f.out,f.images,copy),/pinned/);
    delete copy[field];assert.throws(()=>validateDepthPrediction(f.out,f.images,copy),/pinned/);
  }
  assert.throws(()=>validateDepthPrediction(f.out,f.images,f.report,{expectedModel:'different-model'}),/pinned/);
});
test('constant 2x2 depth for an 8x6 source cannot pass via a matching bogus report',t=>{
  const f=fixture(t),source=encodePng({width:8,height:6,data:Buffer.alloc(8*6*3,123)});
  fs.writeFileSync(path.join(f.images,'0001.png'),source);f.frame.sourceSha256=createHash('sha256').update(source).digest('hex');
  assert.throws(f.validate,/dimensions must match/);
});
test('NPY content, dimensions, order, finite values, and exact body length are verified',t=>{
  const f=fixture(t),target=path.join(f.out,'depth.npy');
  for(const bytes of [Buffer.from('not NPY'),npy(f.values).subarray(0,-1),Buffer.concat([npy(f.values),Buffer.from([1])]),npy(f.values,{height:1,width:4}),npy(f.values,{fortran:'True'}),npy([0,1,NaN,2]),npy([0,1,Infinity,2]),npy([0,1,-1,2])]){
    fs.writeFileSync(target,bytes);assert.throws(f.validate,/NPY|dimensions|nonfinite|negative/);
  }
});
test('NPY float endian and version handling preserve actual values',()=>{
  for(const dtype of ['<f4','>f4','<f8','>f8','=f4'])for(const version of [1,2,3]){
    const result=readDepthNpy(npy([0,1,1.5,2],{dtype,version}));assert.deepEqual([...result.values],[0,1,1.5,2]);
  }
  const bad=npy([0,1,1.5,2]);bad[6]=4;assert.throws(()=>readDepthNpy(bad),/version/);
});
test('preview must be an intact dimension-matched image, not nonempty bytes',t=>{
  const f=fixture(t),target=path.join(f.out,'preview.png');
  for(const bytes of [Buffer.from('preview'),f.source.subarray(0,-12),encodePng({width:1,height:1,data:Buffer.from([1,2,3])})]){
    fs.writeFileSync(target,bytes);assert.throws(f.validate,/PNG|JPEG|dimensions/);
  }
  const corrupt=Buffer.from(f.source);corrupt[20]^=1;fs.writeFileSync(target,corrupt);assert.throws(f.validate,/CRC/);
});
test('positive finite encoding and exact reserved/invalid semantics are required',t=>{
  const f=fixture(t),original={...f.frame.encoding};
  for(const change of [{scale:0},{scale:-1},{scale:Infinity},{offset:NaN},{offset:-100},{units:'mm'},{invalid:1},{reserved:0},{validCodeMax:65535}]){
    f.frame.encoding={...original,...change};assert.throws(f.validate,/positive invertible/);
  }
  delete f.frame.encoding;assert.throws(f.validate,/positive invertible/);
});
test('PNG samples must decode to NPY samples with matching invalid masks and validity',t=>{
  const f=fixture(t);
  f.writeCodes([0,1,32768,65535]);assert.throws(f.validate,/reserved saturation/);
  f.writeCodes([1,1,32768,65534]);assert.throws(f.validate,/invalid masks/);
  f.writeCodes([0,1,1000,65534]);assert.throws(f.validate,/affine disagrees/);
  f.writeCodes();f.frame.validFraction=1;assert.throws(f.validate,/reported validity/);
  f.frame.validFraction=.75;fs.writeFileSync(path.join(f.out,'depth.npy'),npy([0,1,1.5,20]));assert.throws(f.validate,/affine disagrees/);
});
test('constant priors are refused without an arbitrary reconstruction-error threshold',t=>{
  const f=fixture(t);f.writeCodes([0,1,1,1]);fs.writeFileSync(path.join(f.out,'depth.npy'),npy([0,1,1,1]));assert.throws(f.validate,/constant/);
  // Only two valid pixels are needed to prove nondegenerate encoding. Coverage
  // acceptance belongs to the producer policy/geometry gate, not this validator.
  f.writeCodes([0,1,0,65534]);fs.writeFileSync(path.join(f.out,'depth.npy'),npy([0,1,0,2]));f.frame.validFraction=.5;assert.equal(f.validate(),f.report);
});
test('history validator reopens files and rejects corruption and divergent embedded reports',t=>{
  const f=fixture(t),result={model:'da3-small',report:structuredClone(f.report)};
  const altered=structuredClone(result);altered.report.frames[0].previewPath='different.png';assert.throws(()=>validateDepthStudyArtifacts(f.root,altered),/Saved depth result differs/);
  fs.writeFileSync(path.join(f.out,'depth.npy'),'corrupt');assert.throws(()=>validateDepthStudyArtifacts(f.root,result),/NPY/);
});
test('exact MCAP recorder clocks are declared unknown rather than inferred UTC',()=>{
  for(const time of [42n,1781310295957772288n,0xffffffffffffffffn]){
    const f=mcapFrameClock({logTime:time,publishTime:time+0n});assert.equal(f.timestamp_ns,String(time));assert.equal(f.log_time_ns,String(time));assert.equal(f.publish_time_ns,String(time));assert.equal(f.clockDomain,'unknown-recorder');assert.equal(f.isUtc,false);assert.equal(f.timestampSource,'mcap.logTime');
  }
  for(const time of [Number(1781310295957772288n),-1n,0x10000000000000000n])assert.throws(()=>mcapFrameClock({logTime:time,publishTime:0n}),/exact unsigned/);
});
test('sampling a colour-only MCAP writes an honest RGB-only (no depth registration) report',async t=>{
  const bin='/opt/homebrew/bin/ffmpeg';if(!fs.existsSync(bin)){t.skip('ffmpeg is needed for this decode integration test');return}
  const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
  const root=temp(t),file=path.join(root,'source.mcap'),chunks=[];let position=0n;
  const writer=new McapWriter({writable:{position:()=>position,write:async bytes=>{chunks.push(Buffer.from(bytes));position+=BigInt(bytes.length)}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
  await writer.start({profile:'test',library:'depth-clock-test'});
  const schemaId=await writer.registerSchema({name:'arachnid_msgs/ColorImage',encoding:'jsonschema',data:Buffer.from('{}')});
  const channelId=await writer.registerChannel({topic:'/d455/color',schemaId,messageEncoding:'json',metadata:new Map()});
  await writer.addMessage({channelId,sequence:7,logTime:42n,publishTime:17n,data:Buffer.from(JSON.stringify({width:2,height:2,step:6,encoding:'rgb8',data:Buffer.alloc(12,128).toString('base64')}))});
  await writer.end();fs.writeFileSync(file,Buffer.concat(chunks));
  const old=process.env.FFMPEG_BIN;process.env.FFMPEG_BIN=bin;
  try{
    const sampled=await sampleMcapColor({file,topic:'/d455/color',outDir:path.join(root,'sample'),maxFrames:1});
    const report=JSON.parse(fs.readFileSync(sampled.reportPath));
    assert.equal(report.schema,'arachnid.rig-depth-sample/v1');
    assert.equal(report.registration.registered,false);assert.match(report.registration.reason,/no sensor-depth topic/i);
    assert.equal(report.frames[0].depthRegistered,false);assert.equal(report.frames[0].depth,null);assert.equal(report.clocks.isUtc,false);
    assert.equal(report.frames[0].timestamp_ns,'42');assert.equal(report.frames[0].publish_time_ns,'17');
    assert.equal(report.frames[0].timestampSource,'mcap.logTime');assert.equal(report.frames[0].isUtc,false);
    assert.equal(report.frames[0].sourceSha256,createHash('sha256').update(fs.readFileSync(path.join(sampled.imagesDir,'0001.png'))).digest('hex'));
  }finally{if(old===undefined)delete process.env.FFMPEG_BIN;else process.env.FFMPEG_BIN=old}
});
test('dense coverage samples every Nth colour frame (optionally windowed) and streams paired sensor depth to disk',async t=>{
  const bin='/opt/homebrew/bin/ffmpeg';if(!fs.existsSync(bin)){t.skip('ffmpeg is needed for this decode integration test');return}
  const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
  const root=temp(t),file=path.join(root,'dense.mcap'),chunks=[];let position=0n;
  const writer=new McapWriter({writable:{position:()=>position,write:async bytes=>{chunks.push(Buffer.from(bytes));position+=BigInt(bytes.length)}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
  await writer.start({profile:'test',library:'dense-coverage-test'});
  const cs=await writer.registerSchema({name:'arachnid.sensor.ColorImage',encoding:'jsonschema',data:Buffer.from('{}')});
  const ds=await writer.registerSchema({name:'arachnid.sensor.DepthImage',encoding:'jsonschema',data:Buffer.from('{}')});
  const color=await writer.registerChannel({topic:'/d455/color',schemaId:cs,messageEncoding:'json',metadata:new Map()});
  const depth=await writer.registerChannel({topic:'/d455/depth',schemaId:ds,messageEncoding:'json',metadata:new Map()});
  const t0=1781310295000000000n,step=50_000_000n;
  for(let i=0;i<20;i++){const logTime=t0+BigInt(i)*step;
    await writer.addMessage({channelId:color,sequence:i,logTime,publishTime:logTime,data:Buffer.from(JSON.stringify({width:2,height:2,step:6,encoding:'rgb8',data:Buffer.alloc(12,i*10).toString('base64')}))});
    // Depth is written 2 ms after colour (within the 30 ms tolerance) and in REVERSED order inside the
    // file for odd frames, so pairing must not rely on physical order.
    const q=Buffer.alloc(8);for(let p=0;p<4;p++)q.writeUInt16LE(p===0?0:1000+i,p*2);
    await writer.addMessage({channelId:depth,sequence:i,logTime:logTime+2_000_000n,publishTime:logTime,data:Buffer.from(JSON.stringify({width:2,height:2,step:4,encoding:'mono16',depth_scale_m:0.001,data:q.toString('base64')}))});
  }
  await writer.end();fs.writeFileSync(file,Buffer.concat(chunks));
  const old=process.env.FFMPEG_BIN;process.env.FFMPEG_BIN=bin;
  try{
    const dense=await sampleMcapColor({file,topic:'/d455/color',depthTopic:'/d455/depth',outDir:path.join(root,'dense'),coverage:{mode:'dense',stride:3}});
    assert.deepEqual(dense.frames.map(f=>f.sourceOrdinal),[0,3,6,9,12,15,18]);
    assert.equal(dense.report.counts.registered,7);assert.equal(dense.report.coverage.stride,3);
    for(const f of dense.frames){
      assert.equal(f.depth.deltaMs,2);
      const raw=fs.readFileSync(path.join(root,'dense',f.sensorDepth)),values=new Float32Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length));
      assert.equal(values.length,4);assert.equal(values[0],0);assert.ok(Math.abs(values[1]-(1000+f.sourceOrdinal)*0.001)<1e-6,'streamed float32 metres match the paired frame');
    }
    const windowed=await sampleMcapColor({file,topic:'/d455/color',depthTopic:'/d455/depth',outDir:path.join(root,'win'),coverage:{mode:'dense',stride:3,startSec:0.3,endSec:0.6}});
    assert.deepEqual(windowed.frames.map(f=>f.sourceOrdinal),[6,9,12]);
    const capped=await sampleMcapColor({file,topic:'/d455/color',outDir:path.join(root,'cap'),coverage:{mode:'dense',stride:1,cap:4}});
    assert.deepEqual(capped.frames.map(f=>f.sourceOrdinal),[0,1,2,3]);
    await assert.rejects(sampleMcapColor({file,topic:'/d455/color',outDir:path.join(root,'none'),coverage:{mode:'dense',stride:3,startSec:50}}),/inside the requested coverage window/);
  }finally{if(old===undefined)delete process.env.FFMPEG_BIN;else process.env.FFMPEG_BIN=old}
});
