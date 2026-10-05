import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {randomUUID,createHash} from 'node:crypto';
import {Transform} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {APP} from './weave.mjs';
import {rfdetrPython as rfdetrPythonFor,rfdetrPythonEnvName} from './rfdetr-interpreters.mjs';
const registry=await import(pathToFileURL(path.join(APP,'lib/models.mjs')));
export const MAX_MODEL_BYTES=1024**3;
const fail=(message,status=400)=>Object.assign(Error(message),{status});
export function uploadModelName(value){
  if(typeof value!=='string'||!value||value.includes('/')||value.includes('\\')||value.startsWith('.')||/[\x00-\x1f]/.test(value)||value.length>180)throw fail('Choose a model filename without folders');
  if(!/\.(pt|pth|onnx)$/i.test(value))throw fail('Upload a .pt, .pth or .onnx model file');
  return value;
}
export function modelCard(model){
  // A previous Ultralytics-only probe cannot describe the new Transformers runner.
  const stalePth=/\.pth$/i.test(model.name)&&model.probe?.probePolicy!=='glass-safe-checkpoint-v1';
  const p=stalePth||model.probe?.framework==='transformers'&&model.probe.runtimeVersion!=='segformer-v1'?null:model.probe;
  const probe=p?{ok:p.ok===true,supported:p.supported===true,framework:p.framework,task:p.task,classes:p.classes,imgsz:p.imgsz,reason:p.reason,format:p.format,architecture:p.architecture,version:p.version,assumptions:p.assumptions,runtimeVersion:p.runtimeVersion}:null;
  const legacyPth=probe?.framework==='ultralytics'&&/\.pth$/i.test(model.name);
  if(legacyPth)probe.reason='This YOLO .pth works in model nodes. Upload it to create a compatible .pt registry copy for the segmentation picker.';
  const rfdetr=probe?.framework==='rfdetr';
  if(rfdetr&&probe.supported===true)probe.reason='RF-DETR checkpoints run in NN / Transformer model nodes (adapter RF-DETR or automatic). The segmentation picker stays YOLO / SegFormer.';
  return {id:model.id,name:model.name,source:model.source,sourceLabel:model.sourceLabel,bytes:model.bytes,mtime:model.mtime,probe,
    sha256:model.provenance?.sha256||null,selectable:!legacyPth&&!rfdetr&&probe?.ok===true&&probe?.supported===true&&probe?.task==='segment'};
}
async function hashFile(file){const h=createHash('sha256');for await(const chunk of fs.createReadStream(file))h.update(chunk);return h.digest('hex')}
// Glass-only extension bridge. Do not mutate the external app's MODEL_EXT or files.
function pthEntries(api,options){
 const out=[],cache=api.readRegistry(options.env);
 for(const root of api.modelRoots(options)){
  function walk(dir,prefix='',depth=0){
   let entries;try{entries=fs.readdirSync(dir,{withFileTypes:true})}catch{return}
   for(const d of entries){if(d.name.startsWith('.')||d.name==='node_modules'||d.isSymbolicLink())continue;const rel=prefix+d.name,full=path.join(dir,d.name);
    if(d.isDirectory()){if(depth<4)walk(full,rel+'/',depth+1);continue}
    if(!d.isFile()||!/\.pth$/i.test(d.name))continue;
    let stat;try{stat=fs.statSync(full)}catch{continue}const entry={path:full,bytes:stat.size,mtime:stat.mtime.toISOString()};let provenance=null;
    try{provenance=JSON.parse(fs.readFileSync(full+'.model.json','utf8'))}catch{}
    out.push({...entry,id:root.id+'/'+rel,name:d.name,rel,source:root.id,sourceLabel:root.label,probe:api.cachedProbe(cache,entry),provenance});
   }
  }
  if(root.exists)walk(root.path);
 }
 return out;
}

// The interpreter follows the checkpoint's own rfdetr_version (rfdetr-interpreters.mjs).
export const rfdetrPython=(env=process.env,version=null)=>rfdetrPythonFor(version,env);
export function createSegmentationModels({siteDir,env=process.env,api=registry,maxBytes=MAX_MODEL_BYTES}={}){
  env={...env,SPLAT_STUDIO_MODEL_PROBE_TOOL:env.SPLAT_STUDIO_MODEL_PROBE_TOOL||fileURLToPath(new URL('./tools/model_node_runtime.py',import.meta.url))};
  let busy=false;
  // The default (crackseg) interpreter recognizes an RF-DETR container but cannot
  // build it; it answers a structured handoff and the RF-DETR interpreter re-probes.
  async function probeAny(file){
    const first=await api.probeModel(file,{env});
    if(first?.framework!=='rfdetr'||first?.requiresInterpreter!=='rfdetr')return first;
    const python=rfdetrPython(env,first.version);
    if(!fs.existsSync(python))return {...first,reason:`${first.reason||'RF-DETR checkpoint'} RF-DETR interpreter for rfdetr ${first.version||'(unknown version)'} not found at ${python}; set ${rfdetrPythonEnvName(first.version)}.`};
    return api.probeModel(file,{env,python});
  }
  // We share weights with the parked Electron app, whose runner is still YOLO-only.
  // Keep Glass runtime capabilities separate so that app cannot promise SegFormer.
  const cacheFile=path.join(api.localModelsRoot(env),'.glass-probes.json');let runtimeProbes={};
  try{runtimeProbes=JSON.parse(fs.readFileSync(cacheFile))}catch{}
  const glassOnly=p=>p?.framework==='transformers'||p?.framework==='rfdetr';
  const legacyProbe=p=>glassOnly(p)?{...p,supported:false,reason:p.framework==='rfdetr'?'RF-DETR requires the Studio Glass model-node runner':'SegFormer requires the Studio Glass Transformers runner'}:p;
  function storeValidation(entry,p){
    if(!glassOnly(p)){api.storeProbe(entry,p,env);return}
    runtimeProbes[entry.path]={bytes:entry.bytes,mtime:entry.mtime,probe:p};fs.mkdirSync(path.dirname(cacheFile),{recursive:true});fs.writeFileSync(cacheFile+'.tmp',JSON.stringify(runtimeProbes,null,2));fs.renameSync(cacheFile+'.tmp',cacheFile);
    api.storeProbe(entry,legacyProbe(p),env);
  }
  // Move capabilities written by the first prototype revision into its own cache.
  for(const entry of api.listModels({siteDir,env}))if(entry.probe?.framework==='transformers'&&entry.probe.supported&&entry.probe.runtimeVersion==='segformer-v1')storeValidation(entry,entry.probe);
  const entries=()=>[...new Map([...api.listModels({siteDir,env}),...pthEntries(api,{siteDir,env})].map(entry=>[entry.id,entry])).values()].map(entry=>{const saved=runtimeProbes[entry.path];return saved?.bytes===entry.bytes&&saved?.mtime===entry.mtime?{...entry,probe:saved.probe}:entry});
  const list=()=>({models:entries().map(modelCard),maxUploadBytes:maxBytes,acceptedExtensions:['.pt','.pth','.onnx']});
  const find=id=>{const entry=entries().find(m=>m.id===id);if(!entry)throw fail('Choose a model from the registry',404);return entry};
  async function probe(id){
    if(busy)throw fail('A model is being uploaded or checked. Try again when it finishes.',409);
    busy=true;
    try{
      const entry=find(id),before=fs.statSync(entry.path),result=await probeAny(entry.path),after=fs.statSync(entry.path);
      if(before.size!==after.size||before.mtimeMs!==after.mtimeMs)throw fail('Model changed during validation. Try again.');
      storeValidation(entry,result);return modelCard({...entry,probe:result});
    }finally{busy=false}
  }
  async function upload(input,{name,contentLength}={}){
    name=uploadModelName(name);
    if(contentLength!=null&&(!/^\d+$/.test(String(contentLength))||Number(contentLength)<=0||Number(contentLength)>maxBytes))throw fail(`Model must be non-empty and at most ${Math.round(maxBytes/1024**2)} MB`,413);
    if(busy)throw fail('A model is being uploaded or checked. Try again when it finishes.',409);
    busy=true;
    const root=api.localModelsRoot(env),incoming=path.join(root,'.incoming',randomUUID()),file=path.join(incoming,name);let bytes=0;
    try{
      fs.mkdirSync(incoming,{recursive:true});
      const limit=new Transform({transform(chunk,_encoding,done){bytes+=chunk.length;done(bytes>maxBytes?fail('Model exceeds the upload size limit',413):null,chunk)}});
      await pipeline(input,limit,fs.createWriteStream(file,{flags:'wx',mode:0o600}));
      if(!bytes)throw fail('The model file is empty');
      if(contentLength!=null&&bytes!==Number(contentLength))throw fail('Model upload was incomplete');
      const sha256=await hashFile(file);
      // Probe the real extension in staging; an incomplete/invalid upload never
      // replaces a working model or appears in the registry's picker.
      const taken=await probeAny(file);
      if(taken?.ok!==true)throw fail('Model validation failed: '+(taken?.reason||'unreadable checkpoint'),422);
      // Ultralytics dispatches by .pt suffix. Normalize only AFTER its safe
      // architecture probe succeeds; preserve bytes and the original upload id.
      const uploadName=name;let source=file;
      if(/\.pth$/i.test(name)&&taken.framework==='ultralytics'&&taken.supported===true){name=name.slice(0,-4)+'.pt';source=path.join(incoming,name);fs.renameSync(file,source)}
      const original=path.join(root,name);
      if(fs.existsSync(original)){
        if(await hashFile(original)===sha256){
          const entry=find('local/'+name);storeValidation(entry,taken);
          return {model:modelCard({...entry,probe:taken}),duplicate:true,normalizedFrom:uploadName!==name?uploadName:null};
        }
        const ext=path.extname(name),renamed=name.slice(0,-ext.length)+'-'+sha256.slice(0,12)+ext;
        const renamedSource=path.join(incoming,renamed);fs.renameSync(source,renamedSource);source=renamedSource;
        const existing=path.join(root,renamed);
        if(fs.existsSync(existing)){
          if(await hashFile(existing)!==sha256)throw fail('Model destination conflicts; rename the file and retry',409);
          const entry=find('local/'+renamed);storeValidation(entry,taken);return {model:modelCard({...entry,probe:taken}),duplicate:true,normalizedFrom:uploadName!==name?uploadName:null};
        }
      }
      const result=await api.copyIntoRegistry(source,{env,probe:legacyProbe(taken),sourceId:'browser-upload:'+uploadName,sourceRoot:'upload'});
      storeValidation(find(result.id),taken);
      return {model:modelCard(find(result.id)),duplicate:false,normalizedFrom:uploadName!==name?uploadName:null};
    }finally{fs.rmSync(incoming,{recursive:true,force:true});busy=false}
  }
  function resolve(id){const entry=find(id),card=modelCard(entry);if(!card.selectable)throw fail(card.probe?.reason||'Validate this model in the picker first',422);return {...entry,...card}}
  // A model node owns its own task/shape validation. The segmentation picker
  // keeps its stricter task=segment gate; generic nodes may use detection/ONNX.
  function resolveFile(id){
    const entry=find(id),stat=fs.statSync(entry.path);
    if(!stat.isFile()||!stat.size)throw fail('Registered model is missing or empty',422);
    return {...entry,...modelCard(entry)};
  }
  return {list,probe,upload,resolve,resolveFile};
}
