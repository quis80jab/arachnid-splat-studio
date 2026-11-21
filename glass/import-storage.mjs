import path from 'node:path';
import fs from 'node:fs';
import {randomUUID} from 'node:crypto';
import {fileSignature,sameFileSignature} from './server-history.mjs';

// Provider objects commonly share scan.bag/scan.mcap names. Give every import
// independent storage while retaining the original name in the catalog UI.
export function isolatedImportSpec(spec){
  const displayName=path.basename(String(spec?.name||spec?.id||'capture.mcap'));
  return {displayName,spec:{...spec,name:randomUUID()+'--'+displayName}};
}

export function captureCacheIssue(capture){
  if(!fs.existsSync(capture.path))return 'Cached recording is missing. Import this take again.';
  if(capture.fileSignature&&!sameFileSignature(capture.fileSignature,fileSignature(capture.path)))return 'Cached recording changed. Import this take again.';
  // Recover the old shared-filename bug without relabeling the newer file as
  // an older take. Keep the catalog row so the intended source stays visible.
  const sidecar=capture.path+'.source.json';
  if(capture.siteId&&capture.scanId&&fs.existsSync(sidecar)){
    try{
      const source=JSON.parse(fs.readFileSync(sidecar));
      if(source.provider==='s3'&&!String(source.sourceId).startsWith(`${capture.siteId}/${capture.scanId}/`))return 'This cached recording was replaced by another import. Import this take again from S3.';
    }catch{return 'Capture provenance is unreadable. Import this take again.'}
  }
  return null;
}
