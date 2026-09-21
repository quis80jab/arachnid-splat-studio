import fs from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';

const runFile=promisify(execFile);
const permissionCodes=new Set(['EPERM','EACCES']);

export function driveDiagnostic(error,root,{platform=process.platform}={}) {
 const systemCode=String(error?.code||'');
 let code='DRIVE_UNAVAILABLE',title='Google Drive is unavailable',status=503;
 let detail='Open Google Drive and check its sync status, then retry.';
 if(permissionCodes.has(systemCode)) {
  code='DRIVE_ACCESS_DENIED';title='Studio cannot read this Drive folder';status=403;
  detail=platform==='darwin'
   ? 'macOS denied folder access to the app running Studio. Drive may still open in Finder. Check Files & Folders access for the app that started Studio (ChatGPT/Codex or Terminal). If access is already enabled, restart that app and Studio, then retry.'
   : 'The app running Studio does not have permission to read this folder. Check the folder permissions, then retry.';
 } else if(systemCode==='ENOENT'||systemCode==='ENOTDIR') {
  code='DRIVE_NOT_MOUNTED';title='The synced Drive folder is unavailable';
  detail='Open Google Drive and check that this account is connected. If its folder moved, update SPLAT_STUDIO_GDRIVE_ROOT and restart Studio.';
 }
 return {provider:'gdrive',label:'Google Drive',ready:false,code,status,systemCode,title,detail,root,
  actions:platform==='darwin'?['retry','open-drive','open-folder',...(permissionCodes.has(systemCode)?['folder-access']:[])]:['retry']};
}

export function probeDriveAccess(root,{fsImpl=fs,platform=process.platform}={}) {
 let directory;
 try {
  // Existence/stat succeeds for denied File Provider directories. Opening AND
  // reading a directory is required before reporting that Drive is connected.
  directory=fsImpl.opendirSync(root);
  directory.readSync();
  return {provider:'gdrive',label:'Google Drive',ready:true,code:null,status:200,root,detail:'Synced Drive folder is readable'};
 } catch(error) {return driveDiagnostic(error,root,{platform})}
 finally {try{directory?.closeSync()}catch{}}
}

function accessError(diagnostic) {
 return Object.assign(Error(diagnostic.title+'. '+diagnostic.detail),{
  status:diagnostic.status,code:diagnostic.code,diagnostic,
 });
}

export function withDriveAccess(registry,{fsImpl=fs,platform=process.platform}={}) {
 const root=registry.roots.gdrive,options={fsImpl,platform};
 const status=()=>probeDriveAccess(root,options);
 function requireAccess(){const result=status();if(!result.ready)throw accessError(result)}
 function translate(error){
  // Keep contract/path validation failures distinct from mount/permission errors.
  if(typeof error?.code==='string'&&/^(?:EPERM|EACCES|ENOENT|ENOTDIR|EIO|ETIMEDOUT|ENOTCONN|ENXIO)$/.test(error.code))
   throw accessError(driveDiagnostic(error,root,options));
  throw error;
 }
 return {...registry,driveStatus:status,
  async statuses(){return (await registry.statuses()).map(p=>p.id==='gdrive'?{...p,...status()}:p)},
  async list(provider,options){
   if(provider!=='gdrive')return registry.list(provider,options);
   requireAccess();try{return await registry.list(provider,options)}catch(error){return translate(error)}
  },
  async importSource(spec){
   if(spec.provider!=='gdrive')return registry.importSource(spec);
   requireAccess();try{return await registry.importSource(spec)}catch(error){return translate(error)}
  },
 };
}

export function sourceErrorPayload(error) {
 const message=typeof error?.message==='string'&&error.message!=='[object Object]'?error.message:
  typeof error==='string'?error:JSON.stringify(error?.message||error);
 return {error:message,
  ...(error?.diagnostic?.provider==='gdrive'?{code:error.code,diagnostic:error.diagnostic}:{})};
}

// Only fixed, user-clicked recovery destinations. No shell, caller path, chmod,
// TCC reset, login, or permission mutation. macOS permission choices stay manual.
export async function openDriveRecovery(action,root,{platform=process.platform,run=runFile}={}) {
 if(platform!=='darwin')throw Object.assign(Error('These recovery actions are available on macOS'),{status:400});
 const commands={
  'open-drive':['-a','Google Drive'],
  'open-folder':[root],
  'folder-access':['x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders'],
 };
 if(!Object.hasOwn(commands,action))throw Object.assign(Error('Unknown Drive recovery action'),{status:400});
 await run('/usr/bin/open',commands[action],{timeout:10000,maxBuffer:16384});
 return {opened:action};
}
