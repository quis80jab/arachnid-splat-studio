// Explicit real-GPU acceptance check against the running local Studio.
// Writes its own evidence directory; source captures and trained PLYs are read-only.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {PNG} from 'pngjs';
const runId=process.argv[2],imageName=process.argv[3];
assert.match(runId||'',/^[A-Za-z0-9_-]{1,120}$/,'Pass a verified training run id');
assert.ok(imageName,'Pass an exact recorded camera name');
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const output=path.join(root,'workspace','local-lichtfeld-verification');fs.mkdirSync(output,{recursive:true});
const base='http://127.0.0.1:8798',route=`/api/lichtfeld/runs/${runId}/local-preview`;
const request=(url,body,headers={})=>fetch(base+url,{method:body===undefined?'GET':'POST',headers:{Origin:base,...(body!==undefined?{'Content-Type':'application/json'}:{}),...headers},...(body===undefined?{}:{body:JSON.stringify(body)}),signal:AbortSignal.timeout(60000)});
const tests=[];
const capability=await request('/api/lichtfeld/local');assert.equal(capability.status,200);const caps=await capability.json();assert.equal(caps.available,true);assert.equal(caps.training,false);tests.push('Mac renderer available; training false');
const inventory=await request(route);assert.equal(inventory.status,200);const data=await inventory.json();assert.ok(data.cameras.some(c=>c.name===imageName));tests.push('exact camera belongs to verified run');
for(const [body,headers,status] of [[{path:'/tmp/other.ply'},{},400],[{imageName},{Origin:'https://example.org'},403],[{imageName},{'Content-Type':'text/plain'},403],[{imageName},{'Sec-Fetch-Site':'cross-site'},403]]){
 const response=await request(route,body,headers);assert.equal(response.status,status,await response.text());
}tests.push('arbitrary paths, foreign origin and simple cross-site launch refused');
const invalid=await request(route,{imageName:'../not-a-camera.png'});assert.ok(invalid.status>=400);tests.push('unknown/escaping camera refused');
const started=performance.now(),first=await request(route,{imageName});assert.equal(first.status,200,first.status!==200?await first.text():'');assert.match(first.headers.get('content-type'),/^image\/png/);
const bytes=Buffer.from(await first.arrayBuffer()),png=PNG.sync.read(bytes);assert.ok(png.width>0&&png.width<=960&&png.height>0&&png.height<=720);
let bright=0;for(let i=0;i<png.data.length;i+=4)if(png.data[i]+png.data[i+1]+png.data[i+2]>30)bright++;
assert.ok(bright/(png.width*png.height)>.05,'Real model should not render as a blank image');
const seconds=(performance.now()-started)/1000;fs.writeFileSync(path.join(output,'tank-native.png'),bytes);tests.push('actual GPU PNG is nonempty with bounded dimensions');
const second=await request(route,{imageName});assert.equal(second.status,200);assert.deepEqual(Buffer.from(await second.arrayBuffer()),bytes);tests.push('repeated same-camera result is byte-identical');
const report={time:new Date().toISOString(),runId,imageName,width:png.width,height:png.height,seconds,checks:tests,pass:true};
fs.writeFileSync(path.join(output,'http-result.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
