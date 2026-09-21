import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizeWorkspaceState,shareWorkspaceDocument,readSharedWorkspace,relinkWorkspaceCapture,topicIsVisual} from './workspace-state.js';
const id='bb48ae79-dcd2-4637-9c07-198ff54d131c',run='aa48ae79-dcd2-4637-9c07-198ff54d131c';
const state=()=>({version:1,captures:[{captureId:'tank',ref:{id:'tank'},identity:{name:'tank.mcap',kind:'mcap',bytes:123},topics:[{topic:'/rgb',expanded:false,box:{x:320,y:20}}]}],models:[{nodeId:id,captureId:'tank',topic:'/rgb',modelId:'local/weights.pt',outputTopic:'/rgb',route:'replace',lastJobId:run,connected:true}],weave:{sources:[{captureId:'tank',topics:['/rgb','/pose'],prefix:''}],replacements:[{runId:run,sourceId:'tank',sourceTopic:'/rgb'}]},reviews:[{captureId:'tank',topic:'/rgb',frameIndex:4,relativeSec:2,markers:[{topic:'/rgb',frame:4,relativeSec:2,name:'Inspect'}]}],view:{captureId:'tank',modelNodeId:id},panes:{sourceWidth:312,hidden:{post:false}}});
test('saved workspace keeps nodes, replacement, pane layout, playhead and markers',()=>{const x=normalizeWorkspaceState(state());assert.equal(x.models[0].lastJobId,run);assert.equal(x.weave.replacements.length,1);assert.equal(x.reviews[0].markers[0].name,'Inspect');assert.equal(x.panes.sourceWidth,312);assert.deepEqual(normalizeWorkspaceState(x),x)});
test('portable share removes local bindings, paths, signed URLs, model IDs and trusted jobs',()=>{const s=state();s.captures[0].ref.url='https://host/file?X-Amz-Credential=secret';s.captures[0].identity.path='/Users/ben/private';s.models[0].env={TOKEN:'secret'};const shared=shareWorkspaceDocument('Tank review',s),json=JSON.stringify(shared);for(const secret of ['secret','/Users/','lastJobId":"','local/weights.pt','https://'])assert.equal(json.includes(secret),false);assert.equal(shared.state.models[0].requiredModel,'weights.pt');assert.equal(shared.state.captures[0].ref,null);assert.equal(shared.state.models[0].connected,false);assert.deepEqual(shared.state.weave.replacements,[]);assert.equal(shared.state.reviews[0].captureId,'media-1');assert.equal(shared.state.view.captureId,'media-1')});
test('importing a shared recipe never trusts injected local recording or job bindings',()=>{const s=shareWorkspaceDocument('Tank',state());s.state.captures[0].ref={id:'somebody-elses-capture'};s.state.models[0].modelId='local/secret.pt';s.state.models[0].lastJobId=run;s.state.models[0].connected=true;const read=readSharedWorkspace(s);assert.equal(read.state.captures[0].ref,null);assert.equal(read.state.models[0].modelId,'');assert.equal(read.state.models[0].lastJobId,null)});
test('relink is explicit and file kinds must agree',()=>{const s=shareWorkspaceDocument('Tank',state()).state;assert.throws(()=>relinkWorkspaceCapture(s,'media-1',{id:'file',kind:'video'}),/same file type/);const x=relinkWorkspaceCapture(s,'media-1',{id:'chosen-tank',kind:'mcap'});assert.equal(x.captures[0].ref.id,'chosen-tank');assert.equal(x.captures[0].captureId,'media-1');assert.equal(s.captures[0].ref,null)});
test('workspace refuses unknown versions, duplicate records, invalid IDs and dangling models',()=>{assert.throws(()=>normalizeWorkspaceState({version:2}),/version/);const s=state();s.captures.push(s.captures[0]);assert.throws(()=>normalizeWorkspaceState(s),/Duplicate/);assert.throws(()=>normalizeWorkspaceState({...state(),models:[{...state().models[0],captureId:'absent'}]}),/absent/);assert.throws(()=>normalizeWorkspaceState({...state(),models:[{...state().models[0],modelId:'/Users/ben/weights.pt'}]}),/registry/)});
test('dimensions are bounded, NaN clocks cannot persist, inherited/prototype payloads refuse',()=>{const s=state();s.captures[0].sourceBox={x:-100,y:Infinity,width:1e9};s.reviews[0].relativeSec=NaN;const x=normalizeWorkspaceState(s);assert.deepEqual(x.captures[0].sourceBox,{x:0,y:0,width:4000,height:0});assert.equal(x.reviews[0].relativeSec,0);s.panes=JSON.parse('{"__proto__":{"bad":true}}');assert.throws(()=>normalizeWorkspaceState(s),/Invalid workspace key/)});
test('camera metadata is data while real ROS and ARACHNID image schemas remain visual',()=>{assert.equal(topicIsVisual({topic:'/d455/color/camera_info'},'sensor_msgs/CameraInfo'),false);assert.equal(topicIsVisual({topic:'/imu'},'sensor_msgs/Imu'),false);assert.equal(topicIsVisual({topic:'/custom'},'sensor_msgs/msg/Image'),true);assert.equal(topicIsVisual({topic:'/nn/output'},'arachnid.model.Image'),true)});
test('weave-only records accept absent canvas boxes and built-in models need no weight hint',()=>{const s=state();s.captures[0].inFlow=false;s.captures[0].sourceBox=null;s.captures[0].dataBox=null;s.models[0].adapter='depth-anything';s.models[0].modelId='';const doc=shareWorkspaceDocument('Built-in depth',s);assert.equal(doc.state.captures[0].sourceBox.width,260);assert.equal(doc.state.models[0].requiredModel,'')});
test('portable pane preferences cannot smuggle private URLs or credentials',()=>{const s=state();s.panes={sourceWidth:300,private:{TOKEN:'secret',url:'https://host/signed'},visible:{map:false,token:'secret'}};const json=JSON.stringify(shareWorkspaceDocument('Review',s));assert.equal(json.includes('secret'),false);assert.equal(json.includes('https://'),false);assert.equal(JSON.parse(json).state.panes.visible.map,false)});
test('distinct references cannot silently collapse onto one relinked recording',()=>{const s=state();s.captures.push({...s.captures[0],captureId:'other'});assert.throws(()=>normalizeWorkspaceState(s),/different media/);s.captures.forEach(c=>c.ref=null);assert.equal(normalizeWorkspaceState(s).captures.length,2)});

test('explicit empty graph does not migrate stale selections or reconnect models',()=>{
 const s=state();s.graph={version:1,edges:[],slam:[]};s.captures[0].removedTopics=['/pose'];
 const x=normalizeWorkspaceState(s);assert.deepEqual(x.graph.edges,[]);assert.deepEqual(normalizeWorkspaceState(JSON.parse(JSON.stringify(x))).graph,x.graph);
});
test('graph edges and SLAM layout round trip and relink without trusting model jobs',()=>{
 const s=state();s.graph={version:1,slam:[{id:'slam-1',captureId:'tank',topic:'/rgb',box:{x:900,y:40}}],edges:[
  {from:{kind:'topic',captureId:'tank',topic:'/rgb'},to:{kind:'model',nodeId:id}},
  {from:{kind:'model',nodeId:id},to:{kind:'weave'}},
  {from:{kind:'topic',captureId:'tank',topic:'/pose'},to:{kind:'weave'}},
  {from:{kind:'capture',captureId:'tank'},to:{kind:'slam',nodeId:'slam-1'}}]};
 const normalized=normalizeWorkspaceState(s);assert.deepEqual(normalizeWorkspaceState(JSON.parse(JSON.stringify(normalized))),normalized);
 const shared=shareWorkspaceDocument('Graph',s).state;assert.equal(shared.graph.edges.length,3);assert.equal(shared.graph.edges[0].from.captureId,'media-1');assert.equal(shared.graph.slam[0].captureId,'media-1');assert.equal(shared.graph.slam[0].box.x,900);
});
test('dangling, duplicate, mismatched, incompatible and removed-topic graph edges refuse',()=>{
 const edge={from:{kind:'topic',captureId:'tank',topic:'/rgb'},to:{kind:'model',nodeId:id}};
 for(const [edges,pattern]of [[[{...edge,from:{...edge.from,captureId:'missing'}}],/Dangling/],[[edge,edge],/Duplicate/],[[{...edge,from:{...edge.from,topic:'/other'}}],/disagrees/],[[{from:{kind:'weave'},to:{kind:'model',nodeId:id}}],/Incompatible/]])assert.throws(()=>normalizeWorkspaceState({...state(),graph:{edges}}),pattern);
 const s=state();s.graph={edges:[edge]};s.captures[0].removedTopics=['/rgb'];assert.throws(()=>normalizeWorkspaceState(s),/removed/);
});
test('known normal/tensor schema is never promoted to visual by a color/depth topic name',()=>{
 for(const schema of ['arachnid.Tensor','arachnid.Normal','sensor_msgs/PointCloud2','sensor_msgs/CameraInfo'])assert.equal(topicIsVisual({topic:'/rgb'},schema),false);
 assert.equal(topicIsVisual({topic:'/depth'},'sensor_msgs/msg/Image'),true);
});

test('fit zoom below 35 percent and centering origin survive workspace normalization',()=>{const s=state();s.canvas={zoom:.1522,origin:{x:1430,y:65},scrollLeft:0,scrollTop:19};const saved=normalizeWorkspaceState(s);assert.deepEqual(saved.canvas,s.canvas);assert.deepEqual(normalizeWorkspaceState(JSON.parse(JSON.stringify(saved))).canvas,s.canvas)});

test('normalizer detaches preprocessing arrays for two branches sharing a caller config',()=>{
 const s=state(),shared={mean:[.1,.2,.3],std:[1,2,3]};s.models[0].onnx=shared;s.models.push({...s.models[0],nodeId:'00000000-0000-0000-0000-000000000002',outputTopic:'/nn/two',onnx:shared});
 const normalized=normalizeWorkspaceState(s);normalized.models[1].onnx.mean[0]=99;normalized.models[1].onnx.std[0]=88;assert.equal(normalized.models[0].onnx.mean[0],.1);assert.equal(normalized.models[0].onnx.std[0],1);assert.deepEqual(shared,{mean:[.1,.2,.3],std:[1,2,3]});
});

test('depth reference and RGB input are distinct persisted ports, independently disconnected and portable',()=>{
 const s=state(),m=s.models[0];Object.assign(m,{depthEnhancement:true,depthSourceTopic:'/d455/depth',topic:'/d455/color',inputConnected:true,requiresAlignedColor:false,lastJobId:null,connected:false});
 const input={from:{kind:'topic',captureId:m.captureId,topic:m.topic},to:{kind:'model',nodeId:m.nodeId}},reference={from:{kind:'topic',captureId:m.captureId,topic:m.depthSourceTopic},to:{kind:'model',nodeId:m.nodeId,port:'depth-reference'}};
 s.graph={edges:[input,reference],slam:[]};const saved=normalizeWorkspaceState(s);assert.equal(saved.models[0].inputConnected,true);assert.equal(saved.models[0].depthReferenceConnected,true);assert.deepEqual(normalizeWorkspaceState(JSON.parse(JSON.stringify(saved))),saved);
 const portable=shareWorkspaceDocument('Depth',saved).state;assert.equal(portable.graph.edges.length,2);assert.equal(portable.graph.edges[1].to.port,'depth-reference');assert.equal(portable.graph.edges[1].from.captureId,'media-1');
 s.graph.edges=[input];const noRef=normalizeWorkspaceState(s);assert.equal(noRef.models[0].depthReferenceConnected,false);assert.deepEqual(normalizeWorkspaceState(noRef).graph.edges,[input]);
 s.graph.edges=[reference];const noRgb=normalizeWorkspaceState(s);assert.equal(noRgb.models[0].inputConnected,false);assert.equal(noRgb.models[0].depthReferenceConnected,true);
 s.graph.edges=[input,{...reference,to:{...reference.to,port:'unknown'}}];assert.throws(()=>normalizeWorkspaceState(s),/Unknown model input port/);
});
test('legacy blocked raw-depth input migrates to reference only without fabricating an RGB connection',()=>{
 const s=state(),m=s.models[0];Object.assign(m,{depthEnhancement:true,depthSourceTopic:'/d455/depth',topic:'/d455/depth',requiresAlignedColor:true,lastJobId:null,connected:false});
 s.graph={edges:[{from:{kind:'topic',captureId:m.captureId,topic:m.topic},to:{kind:'model',nodeId:m.nodeId}}],slam:[]};
 const migrated=normalizeWorkspaceState(s);assert.equal(migrated.graph.edges[0].to.port,'depth-reference');assert.equal(migrated.models[0].inputConnected,false);assert.equal(migrated.models[0].depthReferenceConnected,true);assert.deepEqual(normalizeWorkspaceState(migrated),migrated);
 s.graph={edges:[],slam:[]};const empty=normalizeWorkspaceState(s);assert.equal(empty.models[0].inputConnected,false);assert.equal(empty.models[0].depthReferenceConnected,false);assert.deepEqual(empty.graph.edges,[]);
});
