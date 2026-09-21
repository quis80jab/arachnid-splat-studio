import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorkspaceImports,topicEntriesForView} from './workspace-imports.js';

const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}};
const source=()=>({channels:new Map([[1,{topic:'/color'}]]),chanTimeline:new Map([[1,[{t:'1700000000000000001'}]]])});
test('real bag image feeds precede diagnostic metadata without changing channel identities',()=>{
  const source={channels:new Map([[1,{topic:'/device/Color_0/image/metadata',schemaId:1}],[2,{topic:'/device/Depth_0/image/data',schemaId:2}],[3,{topic:'/device/Color_0/image/data',schemaId:2}],[4,{topic:'/empty',schemaId:1}]]),schemas:new Map([[1,{name:'diagnostic_msgs/KeyValue'}],[2,{name:'sensor_msgs/Image'}]]),chanTimeline:new Map([[1,[{}]],[2,[{}]],[3,[{}]],[4,[]]])};
  assert.deepEqual(topicEntriesForView(source).map(([id])=>id),[3,2,1,4]);
  assert.deepEqual([...source.channels.keys()],[1,2,3,4]);
});
function harness(overrides={}) {
  const events=[];
  const manager=createWorkspaceImports({
    keyOf:item=>item.id,create:r=>events.push(['create',r.key]),
    resolve:async item=>item,decode:async()=>source(),
    ready:r=>events.push(['ready',r.key]),failed:(r,e)=>events.push(['error',r.key,e.message]),
    focus:(r,t)=>events.push(['focus',r.key,t]),remove:r=>events.push(['remove',r.key]),...overrides
  });return {manager,events};
}
test('workspace starts empty and imports retain earlier recording nodes',async()=>{
  const {manager,events}=harness();assert.equal(manager.records.size,0);assert.deepEqual(events,[]);
  await manager.add({id:'ipad'});await manager.add({id:'orin'});
  assert.deepEqual([...manager.records.keys()],['ipad','orin']);assert.equal(events.filter(e=>e[0]==='remove').length,0);
});
test('reopening a recording focuses its requested topic without decoding or recreating nodes',async()=>{
  let reads=0;const {manager,events}=harness({decode:async()=>{reads++;return source()}});
  const first=await manager.add({id:'ipad'});const second=await manager.add({id:'ipad'},{topic:'/depth'});
  assert.equal(first,second);assert.equal(reads,1);assert.deepEqual(events.at(-1),['focus','ipad','/depth']);
});
test('node exists during download; concurrent imports finish independently without stealing focus',async()=>{
  const slow=deferred(),{manager,events}=harness({resolve:item=>item.id==='slow'?slow.promise:Promise.resolve(item)});
  const first=manager.add({id:'slow'});
  assert.deepEqual(events,[['create','slow']]);
  await manager.add({id:'fast'});slow.resolve({id:'slow'});await first;
  assert.deepEqual(events.filter(e=>e[0]==='focus'),[['focus','fast',null]]);
  assert.equal(manager.records.get('slow').state,'ready');assert.equal(manager.records.size,2);
});
test('two clicks while one import is pending decode once and honor the latest topic',async()=>{
  const slow=deferred(),{manager,events}=harness({decode:()=>slow.promise});
  const a=manager.add({id:'ipad'}),b=manager.add({id:'ipad'},{topic:'/depth'});slow.resolve(source());await Promise.all([a,b]);
  assert.equal(events.filter(e=>e[0]==='create').length,1);assert.deepEqual(events.filter(e=>e[0]==='focus'),[['focus','ipad','/depth']]);
});
test('reset cancels imports and late index responses cannot resurrect nodes or previews',async()=>{
  const slow=deferred();let signal;const {manager,events}=harness({resolve:async(item,s)=>{signal=s;return item},decode:()=>slow.promise});
  const pending=manager.add({id:'ipad'});await Promise.resolve();manager.clear();assert.equal(signal.aborted,true);
  slow.resolve(source());await pending;
  assert.equal(manager.records.size,0);assert.deepEqual(events,[['create','ipad'],['remove','ipad']]);
});
test('unreadable and zero-message recordings fail on their own node, leaving another recording ready',async()=>{
  const {manager,events}=harness({decode:async item=>item.id==='bad'?{channels:new Map([[1,{}]]),chanTimeline:new Map()}:source()});
  await manager.add({id:'good'});const bad=await manager.add({id:'bad'});
  assert.equal(bad.state,'error');assert.match(bad.error.message,/No indexed messages/);
  assert.equal(manager.records.get('good').state,'ready');assert.deepEqual(events.filter(e=>e[0]==='focus'),[['focus','good',null]]);
  manager.discard(bad);assert.deepEqual([...manager.records.keys()],['good']);
});
test('failed imports can be removed and retried without dropping other recordings',async()=>{
  let attempt=0;const {manager}=harness({decode:async()=>{if(++attempt===1)throw Error('Download interrupted');return source()}});
  const bad=await manager.add({id:'retry'});assert.equal(bad.state,'error');manager.discard(bad);
  const good=await manager.add({id:'retry'});assert.equal(good.state,'ready');assert.notEqual(good,bad);
});
