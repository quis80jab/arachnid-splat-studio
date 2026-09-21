import fs from 'node:fs';
import path from 'node:path';
import {matchesCapture} from './server-history.mjs';

// The browser chooses an opaque id from this local inventory, never a host or path.
export function createDatasetRegistry({workRoot,inspectDataset}) {
  const roots={prepared:path.join(workRoot,'reconstruction'),tank:path.join(workRoot,'tank-test')};
  async function entries(capture) {
    const result=[];
    for(const [kind,root] of Object.entries(roots)){
      if(!fs.existsSync(root))continue;
      for(const dir of fs.readdirSync(root,{withFileTypes:true})){
        if(!dir.isDirectory()||dir.name.endsWith('.part')||! /^[A-Za-z0-9_-]+$/.test(dir.name))continue;
        const base=path.join(root,dir.name),datasetDir=path.join(base,'dataset'),requestFile=path.join(base,'request.json');
        if(!fs.existsSync(requestFile)||!fs.lstatSync(requestFile).isFile()||!fs.existsSync(datasetDir)||fs.lstatSync(datasetDir).isSymbolicLink())continue;
        let previous;
        try{previous=JSON.parse(fs.readFileSync(requestFile,'utf8'));if(!matchesCapture(previous.source,capture))continue}catch{continue}
        const id=kind+':'+dir.name;
        try{
          const info=await inspectDataset(datasetDir);
          const shortName=/^[a-f0-9-]{36}$/.test(dir.name)?dir.name.slice(0,8):dir.name;
          const seed=info.initializationProvenance?.kind==='rgb-depth-seeded'?'RGB-D seed':'SfM';
          result.push({id,label:`${info.frames} frames · ${shortName} · ${seed}`,
            available:true,profileId:'lichtfeld-v0.5.3-windows-cuda',...info,datasetDir});
        }catch(error){result.push({id,label:dir.name,available:false,reason:error.message,datasetDir})}
      }
    }
    return result.sort((a,b)=>(b.frames||0)-(a.frames||0)||a.id.localeCompare(b.id));
  }
  return {
    async list(capture){return (await entries(capture)).map(({datasetDir,...item})=>item)},
    async resolve(capture,id){
      const item=(await entries(capture)).find(item=>item.id===id);
      if(!item)throw Error('Choose a prepared dataset belonging to the current capture');
      if(!item.available)throw Error(item.reason||'Prepared dataset is not valid');
      return item;
    }
  };
}
