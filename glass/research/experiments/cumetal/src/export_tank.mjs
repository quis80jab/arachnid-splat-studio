// Read-only MCAP export using the app's existing indexed reader/decoder.
// Writes only the explicit experiment artifacts directory.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {openRecording} from '../../../../weave.mjs';
import {decodeArachnidPayload} from '../../../../reader/scan-viewer.js';
const root=path.resolve(import.meta.dirname,'..');
const source=path.resolve(root,'../../../workspace/tank-test/ipad-may27-256-split/tank-real.mcap');
const reportPath=path.join(path.dirname(source),'report.json');
const report=JSON.parse(fs.readFileSync(reportPath));
const before=fs.statSync(source);
const sha=b=>createHash('sha256').update(b).digest('hex');
const hasher=createHash('sha256');for await(const b of fs.createReadStream(source))hasher.update(b);
const sourceHash=hasher.digest('hex');
if(sourceHash!==report.sampleMcap.sha256)throw Error('MCAP SHA differs from preparation report');
const r=await openRecording(source);let frame,cam,message,channel,schema;
try {for await(const m of r.reader.readMessages({topics:['/d455/depth/camera_info','/d455/depth']})) {
  const ch=r.reader.channelsById.get(m.channelId),sc=r.reader.schemasById.get(ch.schemaId);
  const d=decodeArachnidPayload(sc.name,ch.messageEncoding,m.data);
  if(ch.topic.endsWith('camera_info'))cam=d;
  else if(!frame){frame=d;message=m;channel=ch;schema=sc;}
  if(frame&&cam)break;
}} finally {await r.close();}
if(!frame||!cam)throw Error('missing depth/calibration');
if(frame.width!==cam.width||frame.height!==cam.height||cam.D.some(x=>x!==0))throw Error('unsupported calibration/shape');
const raw=typeof frame.data==='string'?Buffer.from(frame.data,'base64'):Buffer.from(frame.data);
if(raw.length!==frame.width*frame.height*2)throw Error('depth byte length mismatch');
if(sha(raw)!==report.frames[0].sourceDepthPayloadSha256)throw Error('decoded depth does not match source frame provenance');
if(String(message.logTime)!==report.frames[0].timestamp_ns)throw Error('frame time differs from source provenance');
const values=Buffer.alloc(frame.width*frame.height*4);let zeros=0,sentinels=0,min=65535,max=0;
for(let i=0;i<raw.length/2;++i){const v=raw.readUInt16LE(2*i);values.writeFloatLE(v,4*i);if(v===0)zeros++;else if(v===65535)sentinels++;else {min=Math.min(min,v);max=Math.max(max,v);}}
const params=Buffer.alloc(40);[frame.width,frame.height,frame.width].forEach((v,i)=>params.writeInt32LE(v,4*i));
[frame.depth_scale_m,0,cam.fx,cam.fy,cam.cx,cam.cy,65.535].forEach((v,i)=>params.writeFloatLE(v,12+4*i));
const after=fs.statSync(source);if(after.size!==before.size||after.mtimeMs!==before.mtimeMs)throw Error('source changed during export');
fs.mkdirSync(path.join(root,'artifacts/tank'),{recursive:true});
for(const [name,bytes] of Object.entries({'depth.u16le':raw,'depth.f32':values,'depth.params':params,'depth.cdr':message.data}))fs.writeFileSync(path.join(root,'artifacts/tank',name),bytes);
const metadata={schema:'arachnid.cumetal.real-depth-fixture/v1',source,source_sha256:sourceHash,source_bytes:before.size,source_unchanged:true,source_topic:channel.topic,message_encoding:channel.messageEncoding,schema_name:schema.name,sequence:message.sequence,log_time_ns:String(message.logTime),publish_time_ns:String(message.publishTime),payload_sha256:sha(message.data),raw_depth_sha256:sha(raw),float_depth_sha256:sha(values),params_sha256:sha(params),width:frame.width,height:frame.height,depth_scale_m:frame.depth_scale_m,calibration:cam,zeros,sentinels,valid:raw.length/2-zeros-sentinels,min_raw:min,max_raw:max,preparation_report_sha256:sha(fs.readFileSync(reportPath)),source_frame_report:report.frames[0],scope:'One recorded frame, camera-coordinate depth deprojection, no pose/registration or scene-quality qualification. Raw uint16 values exactly converted to float32; recorded scale and intrinsics cast to float32. Affine bias zero, max z 65.535m.',reader_files:['weave.mjs','reader/scan-viewer.js','reader/vendor/fzstd.js'].map(p=>({path:p,sha256:sha(fs.readFileSync(path.resolve(root,'../../..',p)))}))};
fs.writeFileSync(path.join(root,'artifacts/tank/metadata.json'),JSON.stringify(metadata,null,2)+'\n');
console.log(JSON.stringify({source_sha256:sourceHash,width:frame.width,height:frame.height,zeros,sentinels,valid:metadata.valid,min_raw:min,max_raw:max,log_time_ns:metadata.log_time_ns,raw_depth_sha256:metadata.raw_depth_sha256,source_unchanged:true},null,2));
