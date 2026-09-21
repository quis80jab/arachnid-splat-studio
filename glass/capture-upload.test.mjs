import test from 'node:test';
import assert from 'node:assert/strict';
import {uploadCaptureFile} from './capture-upload.js';

test('uploads the original File after only a bounded prefix read',async()=>{
 const file=new File(['capture bytes'],'take with spaces.srt');let calls=0;
 const result=await uploadCaptureFile(file,{fetchImpl:async(url,options)=>{
  calls++;assert.equal(url,'/api/upload?name=take%20with%20spaces.srt');assert.equal(options.body,file);
  assert.equal(options.method,'POST');return {ok:true,json:async()=>({id:'new-capture'})};
 }});
 assert.equal(calls,1);assert.equal(result.id,'new-capture');
});
test('denied or partially readable File Provider captures never start an upload',async()=>{
 for(const mode of ['denied','short']){
  let calls=0;const file={name:'drive.mcap',size:100,slice(start,end){assert.equal(start,0);assert.equal(end,64);return {arrayBuffer:async()=>{if(mode==='denied')throw new DOMException('Denied','NotReadableError');return new ArrayBuffer(12)}}}};
  await assert.rejects(uploadCaptureFile(file,{fetchImpl:()=>{calls++}}),/cannot read the selected capture/);
  assert.equal(calls,0);
 }
});
test('empty and oversized selections are refused before reading or network activity',async()=>{
 for(const size of [0,8*1024**3+1])await assert.rejects(uploadCaptureFile({size},{fetchImpl:()=>assert.fail('no upload')}),/empty or unavailable|8 GB/);
});
test('cancel during a pending browser read prevents upload and preserves cancellation',async()=>{
 const controller=new AbortController(),reason=Error('User cancelled');let release;
 const file={name:'flight.mcap',size:64,slice(){return {arrayBuffer:()=>new Promise(r=>{release=r})}}};
 const pending=uploadCaptureFile(file,{signal:controller.signal,fetchImpl:()=>assert.fail('no upload')});
 controller.abort(reason);release(new ArrayBuffer(64));await assert.rejects(pending,e=>e===reason);
});
test('server validation and interrupted uploads remain failures with actionable messages',async()=>{
 const file=new File(['capture'],'take.mcap');
 await assert.rejects(uploadCaptureFile(file,{fetchImpl:async()=>({ok:false,json:async()=>({error:'No indexed messages'})})}),/No indexed messages/);
 await assert.rejects(uploadCaptureFile(file,{fetchImpl:async()=>{throw TypeError('Failed to fetch')}}),/Check that Studio is running/);
});

test('XHR byte progress shows moving ETA then indeterminate indexing until server success',async()=>{
 const file=new File(['1234567890'],'capture.mcap');let xhr,time=0;const seen=[];
 const pending=uploadCaptureFile(file,{now:()=>time,onProgress:p=>seen.push(p),xhrFactory:()=>xhr={upload:{},open(){},send(body){assert.equal(body,file)},abort(){this.onabort()}}});
 await new Promise(r=>setImmediate(r));time=1000;xhr.upload.onprogress({loaded:5,total:10,lengthComputable:true});assert.equal(seen.at(-1).etaSeconds,1);
 xhr.upload.onload();assert.equal(seen.at(-1).phase,'indexing');assert.equal(seen.at(-1).fraction,null);assert.equal(seen.at(-1).terminal,false);
 xhr.status=200;xhr.responseText='{"id":"new"}';xhr.onload();assert.equal((await pending).id,'new');assert.equal(seen.at(-1).phase,'done');
});
test('XHR abort and unreadable/failed responses never emit done',async()=>{
 const file=new File(['bytes'],'a.bag');for(const failure of ['abort','json','http']){
  let xhr;const controller=new AbortController(),seen=[];
  const pending=uploadCaptureFile(file,{signal:controller.signal,onProgress:p=>seen.push(p),xhrFactory:()=>xhr={upload:{},open(){},send(){},abort(){this.onabort()}}});await new Promise(r=>setImmediate(r));
  if(failure==='abort')controller.abort();else{xhr.status=failure==='http'?422:200;xhr.responseText=failure==='json'?'oops':'{"error":"invalid capture"}';xhr.onload()}
  await assert.rejects(pending);assert.equal(seen.some(p=>p.phase==='done'),false);assert.equal(seen.at(-1).phase,'failed');
  if(failure==='abort')assert.match(seen.at(-1).error,/completion is unconfirmed/);
 }
});
