// Opt-in integration check against the running local Studio. Only its own
// temporary workspace is edited; existing workspaces and media are read-only.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createWorkspaceStore} from '../workspace-store.mjs';
import {normalizeWorkspaceState,readSharedWorkspace} from '../workspace-state.js';

const root=fileURLToPath(new URL('../',import.meta.url));
const base='http://127.0.0.1:8798';
const sourceId=process.argv[2];
assert.match(sourceId||'',/^[a-f0-9-]{36}$/,'Pass a saved real workspace UUID');
const request=async(url,body,extra={})=>{
 const response=await fetch(base+url,{method:body?'POST':'GET',...extra,...(body?{headers:{'Content-Type':'application/json',Origin:base,...extra.headers},body:JSON.stringify(body)}:{})});
 return {status:response.status,data:await response.json()};
};
const source=await request('/api/workspaces/'+sourceId);assert.equal(source.status,200);
const before=JSON.stringify(source.data);
const checks=[];let temporary;
try{
 const created=await request('/api/workspaces',{name:'Workspace acceptance — temporary',state:source.data.state});
 assert.equal(created.status,200);temporary=created.data;
 assert.equal(temporary.revision,1);assert.deepEqual(temporary.state,normalizeWorkspaceState(source.data.state));checks.push('real snapshot roundtrip');
 const updated=await request('/api/workspaces',{id:temporary.id,baseRevision:1,name:'Review — 日本語 🟢',state:temporary.state});
 assert.equal(updated.status,200);temporary=updated.data;assert.equal(temporary.revision,2);assert.equal(temporary.name,'Review — 日本語 🟢');checks.push('update and Unicode names');
 const stale=await request('/api/workspaces',{id:temporary.id,baseRevision:1,name:'stale writer',state:{}});assert.equal(stale.status,409);
 assert.deepEqual((await request('/api/workspaces/'+temporary.id)).data,temporary);checks.push('stale writer rejected without data loss');
 const bad=await request('/api/workspaces',{id:temporary.id,baseRevision:2,name:'bad version',state:{version:999}});assert.equal(bad.status,400);
 assert.deepEqual((await request('/api/workspaces/'+temporary.id)).data,temporary);checks.push('invalid version leaves saved state intact');
 const shared=await request('/api/workspaces/'+temporary.id+'/share');assert.equal(shared.status,200);
 const recipe=readSharedWorkspace(shared.data);assert.ok(recipe.state.captures.every(c=>c.ref===null));assert.ok(recipe.state.models.every(m=>!m.modelId&&!m.lastJobId&&!m.connected));assert.equal(recipe.state.weave.replacements.length,0);checks.push('share endpoint strips bindings and trusted jobs');
 const foreign=await request('/api/workspaces',undefined,{headers:{Origin:'https://example.org'}});assert.equal(foreign.status,403);checks.push('foreign origin refused');
 const large=await request('/api/workspaces',{name:'oversized',state:{notes:'x'.repeat(2*1024**2+5000)}});assert.equal(large.status,413);checks.push('oversized input refused');
 assert.equal(JSON.stringify((await request('/api/workspaces/'+sourceId)).data),before);checks.push('original workspace unchanged');
 const output=path.join(root,'workspace','pro-overhaul');fs.mkdirSync(output,{recursive:true});
 fs.writeFileSync(path.join(output,'http-verification.json'),JSON.stringify({at:new Date().toISOString(),sourceId,captures:source.data.state.captures.length,models:source.data.state.models.length,checks,pass:true},null,2)+'\n');
 console.log(JSON.stringify({pass:true,checks:checks.length,report:path.join(output,'http-verification.json')}));
}finally{
 if(temporary)createWorkspaceStore({dir:path.join(root,'workspace','workspaces'),normalizeState:normalizeWorkspaceState}).remove(temporary.id,{baseRevision:temporary.revision});
}
