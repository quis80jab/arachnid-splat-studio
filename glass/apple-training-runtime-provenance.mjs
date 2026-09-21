/** Original executable/shader observations from the configured native binary.
 * Server-only inputs: never accept this descriptor or its roots from HTTP.
 * This is not full runtime attestation, a launch lease, or resume authority. */
import path from 'node:path';
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {isDeepStrictEqual as equal} from 'node:util';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';

const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f';
const ROOTS=['executable','renderer','training'];
const UNOBSERVED=['dynamic-libraries','Vulkan-driver-and-OS','exclusive-writer-lease'];
const LIBRARY_UNOBSERVED=['system-shared-cache-bytes','late-loaded-libraries','loaded-image-versus-file-equality'];
const fail=message=>{throw Object.assign(Error(message),{code:'APPLE_RUNTIME_CHANGED',statusCode:422});};
const requireValue=(condition,message)=>{if(!condition)fail(message);};
const object=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
const exact=(value,keys)=>object(value)&&equal(Object.keys(value).sort(),[...keys].sort());
const hash=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');
const frozen=value=>{if(value&&typeof value==='object'){Object.values(value).forEach(frozen);Object.freeze(value);}return value;};
const absolute=value=>typeof value==='string'&&value!=='/'&&path.isAbsolute(value)&&path.normalize(value)===value&&!/[\\\x00-\x1f\x7f]/.test(value);
const relative=value=>typeof value==='string'&&value.length<=4096&&!path.isAbsolute(value)&&!/[\\\x00-\x1f\x7f]/.test(value)&&value.split('/').every(p=>p&&p!=='.'&&p!=='..');

export async function captureAppleTrainingRuntime({descriptor,binary,buildIdentity,runId,signal,hooks}={}) {
  requireValue(absolute(binary)&&/^[a-f0-9]{64}$/.test(buildIdentity||'')&&/^[A-Za-z0-9_-]{1,120}$/.test(runId||''),'Invalid trusted runtime configuration');
  const hasLibraries=object(descriptor)&&Object.hasOwn(descriptor,'startupLibraries');
  requireValue(exact(descriptor,['schema','pinnedRevision','buildIdentity','scope','gpuInitialized','runtimeAttested','resumeAuthorized','roots','files','unobserved',...(hasLibraries?['startupLibraries']:[])]), 'Invalid native runtime descriptor');
  requireValue(descriptor.schema==='apple-runtime-files-v1'&&descriptor.pinnedRevision===PIN&&descriptor.buildIdentity===buildIdentity&&
    descriptor.scope==='executable-and-declared-shaders'&&descriptor.gpuInitialized===false&&descriptor.runtimeAttested===false&&descriptor.resumeAuthorized===false&&
    equal(descriptor.unobserved,UNOBSERVED),'Native runtime descriptor does not match the approved experimental build');
  requireValue(exact(descriptor.roots,ROOTS)&&ROOTS.every(key=>absolute(descriptor.roots[key])),'Invalid runtime roots');
  requireValue(Array.isArray(descriptor.files)&&descriptor.files.length>=3&&descriptor.files.length<=256,'Runtime inventory must contain 3..256 files');
  const declaration=structuredClone(descriptor),paths=new Set();
  const groups=Object.fromEntries(ROOTS.map(key=>[key,[]]));let total=0;
  for(const row of declaration.files) {
    requireValue(exact(row,['kind','root','relative','bytes'])&&ROOTS.includes(row.root)&&relative(row.relative),'Invalid runtime file declaration');
    const maximum=row.root==='executable'?128*1024**2:16*1024**2;
    requireValue(row.kind===(row.root==='executable'?'executable':'shader')&&Number.isSafeInteger(row.bytes)&&row.bytes>0&&row.bytes<=maximum,'Invalid runtime file extent or kind');
    const file=path.join(declaration.roots[row.root],row.relative);
    requireValue(!paths.has(file),'Duplicate runtime file');paths.add(file);total+=row.bytes;
    requireValue(total<=384*1024**2,'Runtime inventory exceeds aggregate limit');
    groups[row.root].push(row);
  }
  requireValue(groups.executable.length===1&&path.join(declaration.roots.executable,groups.executable[0].relative)===binary&&groups.renderer.length>0&&groups.training.length>0,'Runtime inventory does not name the configured executable and both shader roots');
  const roots={...declaration.roots},aliases=[];
  if(hasLibraries) {
    const libraries=declaration.startupLibraries;
    requireValue(exact(libraries,['schema','phase','loadedImageBytesHashed','images','unobserved'])&&
      libraries.schema==='apple-startup-libraries-v1'&&libraries.phase==='pre-gpu'&&libraries.loadedImageBytesHashed===false&&
      equal(libraries.unobserved,LIBRARY_UNOBSERVED)&&Array.isArray(libraries.images)&&libraries.images.length>=1&&libraries.images.length<=511,'Invalid startup library descriptor');
    let libraryBytes=0,libraryCount=0;const loadedNames=new Set();
    for(const image of libraries.images) {
      const file=object(image)&&image.kind==='file';
      requireValue(exact(image,['loadedPath','uuid','kind',...(file?['file']:[])])&&absolute(image.loadedPath)&&
        /^[a-f0-9]{32}$/.test(image.uuid||'')&&!loadedNames.has(image.loadedPath),'Invalid or duplicate startup image');
      loadedNames.add(image.loadedPath);
      const system=image.loadedPath.startsWith('/System/Library/')||image.loadedPath.startsWith('/usr/lib/');
      requireValue(system?image.kind==='system-image':file,'Startup library file cannot be classified as system metadata');
      if(system)continue;
      const entry=image.file;
      requireValue(exact(entry,['root','relative','bytes'])&&absolute(entry.root)&&relative(entry.relative)&&
        !entry.relative.includes('/')&&Number.isSafeInteger(entry.bytes)&&entry.bytes>0&&entry.bytes<=128*1024**2,'Invalid startup library file extent or path');
      const actual=path.join(entry.root,entry.relative);
      requireValue(!paths.has(actual),'Duplicate startup library file');paths.add(actual);
      libraryBytes+=entry.bytes;
      requireValue(++libraryCount<=64&&libraryBytes<=256*1024**2,'Startup library inventory exceeds limits');
      const key='library'+libraryCount;
      roots[key]=entry.root;groups[key]=[{...entry,kind:'library',root:key}];
      aliases.push({loaded:image.loadedPath,actual});
    }
  }
  const readers=[];
  for(const key of Object.keys(groups)) {
    groups[key].sort((a,b)=>a.relative<b.relative?-1:a.relative>b.relative?1:0);
    const files=Object.fromEntries(groups[key].map((row,i)=>['file'+i,{relative:row.relative,maxBytes:row.bytes}]));
    const io=await createAppleResumeIO({root:roots[key],files,inventoryBytes:384*1024**2,hooks});
    readers.push({key,io,keys:Object.keys(files)});
  }
  async function observe(currentSignal) {
    async function checkAliases() {
      for(const {loaded,actual} of aliases) {
        currentSignal?.throwIfAborted();
        requireValue(await fs.realpath(loaded)===actual,'Startup library alias changed');
      }
    }
    await checkAliases();
    const result=[],seenInodes=new Set();
    for(const {key,io,keys} of readers) {
      currentSignal?.throwIfAborted();const inventory=await io.inventory(keys,{signal:currentSignal});
      for(let i=0;i<inventory.files.length;i++) {
        const proof=inventory.files[i],inode=proof.device+':'+proof.inode;
        requireValue(!seenInodes.has(inode)&&proof.bytes===groups[key][i].bytes,'Runtime files alias an inode or changed extent');seenInodes.add(inode);
      }
      result.push({key,...inventory});
    }
    // Each root was read sequentially. Recheck all original observations after
    // the last root so a late edit of the first root cannot pass capture.
    for(let r=0;r<readers.length;r++)for(let i=0;i<readers[r].keys.length;i++)
      await readers[r].io.revalidate(readers[r].keys[i],result[r].files[i],{signal:currentSignal});
    await checkAliases();
    return result;
  }
  const first=await observe(signal);
  const record=frozen({schema:'apple-training-runtime-v1',runId,capturedAt:new Date().toISOString(),
    declaration,identity:hash([declaration,first.map(row=>[row.key,row.identity])]),
    bytes:first.reduce((sum,row)=>sum+row.bytes,0),inventories:first,
    scope:declaration.scope,runtimeAttested:false,resumeAuthorized:false,unobserved:[...UNOBSERVED]});
  return Object.freeze({record,async revalidate(options={}) {
    requireValue(object(options)&&Object.keys(options).every(k=>k==='signal'),'Unknown runtime revalidation option');
    requireValue(equal(first,await observe(options.signal)),'Original executable, shaders or startup libraries changed during preparation or training');
    return record;
  }});
}
