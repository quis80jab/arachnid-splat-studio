import {createImportProgress} from './import-progress.js';
// Prefix check catches unreadable File Provider selections before an import exists.
export async function uploadCaptureFile(file,{signal,onProgress=()=>{},xhrFactory,fetchImpl,now}={}){
 const progress=createImportProgress({onChange:onProgress,...(now?{now}:{})});progress.phase('preparing');
 let dispatched=false;
 try{
  signal?.throwIfAborted();
  if(!file||!Number.isSafeInteger(file.size)||file.size<1)throw Error('The selected capture is empty or unavailable. Download it in Google Drive or Finder, then choose it again.');
  if(file.size>8*1024**3)throw Error('Capture exceeds the 8 GB import limit.');
  const prefixBytes=Math.min(64,file.size);
  try{const prefix=await file.slice(0,prefixBytes).arrayBuffer();if(prefix.byteLength!==prefixBytes)throw Error('Incomplete file read')}
  catch(error){signal?.throwIfAborted();throw Error('This browser cannot read the selected capture. In Finder, make the Drive file available offline, or download a local copy, then choose it again.',{cause:error})}
  signal?.throwIfAborted();progress.phase('uploading');progress.transfer(0,file.size);
  const url='/api/upload?name='+encodeURIComponent(file.name);let result;
  if(fetchImpl){
   // Compatibility/test transport has no upload byte events; never invent a rate.
   let response;try{dispatched=true;response=await fetchImpl(url,{method:'POST',body:file,signal})}
   catch(error){signal?.throwIfAborted();throw Error('Capture upload could not finish. Check that Studio is running and the selected file is fully downloaded, then retry.',{cause:error})}
   result=await response.json();if(!response.ok)throw Error(result.error||'Capture import was refused');
  }else result=await new Promise((resolve,reject)=>{
   const xhr=(xhrFactory||(()=>new XMLHttpRequest()))();let settled=false;
   const timer=setInterval(()=>onProgress(progress.snapshot()),1000);
   const cleanup=()=>{clearInterval(timer);signal?.removeEventListener('abort',abort)};
   const finish=(error,value)=>{if(settled)return;settled=true;cleanup();error?reject(error):resolve(value)};
   const abort=()=>{xhr.abort();finish(signal.reason||new DOMException('Import cancelled','AbortError'))};
   try{
    xhr.open('POST',url);xhr.timeout=0; // Large transfers have no invented short overall deadline.
    xhr.upload.onprogress=e=>progress.transfer(e.loaded,e.lengthComputable?e.total:file.size);
    xhr.upload.onload=()=>{progress.transfer(file.size,file.size);progress.phase(/\.mcap$/i.test(file.name)?'indexing':'preparing')};
    xhr.onload=()=>{let data;try{data=JSON.parse(xhr.responseText)}catch{return finish(Error('Capture import returned an unreadable response. Refresh recordings before retrying.'))}
     if(xhr.status<200||xhr.status>=300)return finish(Error(data.error||`Capture import failed (HTTP ${xhr.status})`));finish(null,data)};
    xhr.onerror=()=>finish(Error('Capture upload lost its connection. Refresh recordings before retrying.'));
    xhr.ontimeout=()=>finish(Error('Capture import timed out. Refresh recordings before retrying.'));
    xhr.onabort=()=>finish(signal?.reason||new DOMException('Import cancelled','AbortError'));
    signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)return abort();dispatched=true;xhr.send(file);
   }catch(error){finish(error)}
  });
  progress.finish('done');return result;
 }catch(error){
  const cancelled=signal?.aborted||error?.name==='AbortError';
  // Aborting a local request has no server acknowledgement. Publication might
  // already have won the race; never claim the imported recording was removed.
  if(cancelled&&dispatched)progress.finish('failed','Upload stopped. Server import completion is unconfirmed; refresh recordings before retrying.');
  else progress.finish(cancelled?'cancelled':'failed',error.message);
  throw error;
 }
}
