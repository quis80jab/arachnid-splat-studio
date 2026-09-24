import test from 'node:test';
import assert from 'node:assert/strict';
import {outputsForMode,modeForOutputs,normalizeAnnotationConfig,exportSettings,settingsQuery,countsLabel,nearestFrameIndex,frameIndexForOrdinal,nextDetection,reviewJob,timelineBars} from './annotation-state.js';

const selected=[{modelClassId:0,name:'crack'},{modelClassId:2,name:'corrosion'}];
const frames=[{index:0,sourceOrdinal:3,timestampNs:'1000000000',counts:{0:0,2:0},total:0},{index:1,sourceOrdinal:5,timestampNs:'1066000000',counts:{0:3,2:1},total:4},{index:2,sourceOrdinal:7,timestampNs:'1133000000',counts:{0:0,2:0},total:0},{index:3,sourceOrdinal:9,timestampNs:'1200000000',counts:{0:1,2:0},total:1}];

test('output modes map to the export products and back',()=>{
  assert.deepEqual(outputsForMode('all'),['colored','masked','json']);assert.deepEqual(outputsForMode('json'),['json']);assert.deepEqual(outputsForMode('bogus'),['colored']);
  assert.equal(modeForOutputs(['colored','masked','json']),'all');assert.equal(modeForOutputs(['masked']),'masked');
});

test('node config is sanitized and becomes the export body / preview query',()=>{
  const c=normalizeAnnotationConfig({mode:'all',confidence:.4,minArea:12,classes:[2,0,2,-1],binaryMasks:true,lastExportId:'2533be9e-90ba-4330-a4cc-a54105afdb31',junk:1});
  assert.deepEqual(c,{mode:'all',confidence:.4,minArea:12,classes:[0,2],binaryMasks:true,lastExportId:'2533be9e-90ba-4330-a4cc-a54105afdb31'});
  assert.deepEqual(exportSettings(c),{confidence:.4,minArea:12,classes:[0,2],outputs:['colored','masked','json'],binaryMasks:true});
  assert.equal(settingsQuery(c),'confidence=0.4&minArea=12&classes=0%2C2');
  assert.equal(settingsQuery({}),'confidence=0.25&minArea=0');
  assert.deepEqual(normalizeAnnotationConfig({confidence:3,minArea:1.5}).confidence,.25);
});

test('per-frame counts label, nearest frame by capture time, and detection stepping',()=>{
  assert.equal(countsLabel(frames[1].counts,selected),'crack 3 · corrosion 1');
  assert.equal(countsLabel({},selected),'crack 0 · corrosion 0');
  assert.equal(nearestFrameIndex(frames,'1070000000'),1);assert.equal(nearestFrameIndex(frames,'5000000000'),3);assert.equal(nearestFrameIndex([], '1'),-1);
  assert.equal(frameIndexForOrdinal(frames,7),2);assert.equal(frameIndexForOrdinal(frames,8),-1);
  assert.equal(nextDetection(frames,1,1),3);assert.equal(nextDetection(frames,3,1),-1);assert.equal(nextDetection(frames,3,-1),1);assert.equal(nextDetection(frames,1,-1),-1);
});

test('the review-dock job points every processed frame at the annotated overlay for the current settings',()=>{
  const summary={source:{captureId:'cap',topic:'/cam',model:{id:'local/crack.pt',name:'crack.pt'}},frames};
  const job=reviewJob(summary,{runId:'run-1',output:{url:'/api/content/model-run-1',name:'x.mcap'},config:{confidence:.5}});
  assert.equal(job.state,'done');assert.equal(job.request.captureId,'cap');assert.equal(job.request.topic,'/cam');
  assert.equal(job.result.frames[1].sourceOrdinal,5);assert.equal(job.result.frames[1].preview,'/api/annotations/source/run-1/frames/1.png?confidence=0.5&minArea=0');
  assert.match(job.model.name,/^Annotations · crack\.pt/);
});

test('timeline bars stack per class relative to the busiest frame',()=>{
  const bars=timelineBars(frames,selected);
  assert.equal(bars[0].length,0);assert.deepEqual(bars[1],[{modelClassId:0,from:0,to:.75},{modelClassId:2,from:.75,to:1}]);assert.deepEqual(bars[3],[{modelClassId:0,from:0,to:.25}]);
});

test('saved workspaces keep annotation nodes and their model-output edge; bad wiring is refused',async()=>{
  const {normalizeWorkspaceState}=await import('./workspace-state.js');
  const model='11111111-1111-4111-8111-111111111111',annot='22222222-2222-4222-8222-222222222222';
  const base=()=>({version:1,captures:[{captureId:'cap',ref:{id:'cap'},identity:{name:'cap.mcap',kind:'mcap',bytes:1},topics:[{topic:'/rgb',box:{x:1,y:1}}]}],
    models:[{nodeId:model,captureId:'cap',topic:'/rgb',modelId:'local/w.pt',output:'json',outputTopic:'/nn/rgb',route:'add'}],
    graph:{version:1,edges:[{from:{kind:'topic',captureId:'cap',topic:'/rgb'},to:{kind:'model',nodeId:model}},{from:{kind:'model',nodeId:model},to:{kind:'annotation',nodeId:annot}}],slam:[],
      annotations:[{id:annot,captureId:'cap',box:{x:10,y:20,width:300},config:{mode:'all',confidence:.4,classes:[1],binaryMasks:true,lastExportId:'33333333-3333-4333-8333-333333333333',bogus:1}}]}});
  const x=normalizeWorkspaceState(base());
  assert.deepEqual(x.graph.annotations[0].config,{mode:'all',confidence:.4,minArea:0,classes:[1],binaryMasks:true,lastExportId:'33333333-3333-4333-8333-333333333333'});
  assert.ok(x.graph.edges.some(e=>e.from.kind==='model'&&e.to.kind==='annotation'&&e.to.nodeId===annot));
  assert.deepEqual(normalizeWorkspaceState(x).graph.annotations,x.graph.annotations);
  const topicToAnnotation=base();topicToAnnotation.graph.edges[1]={from:{kind:'topic',captureId:'cap',topic:'/rgb'},to:{kind:'annotation',nodeId:annot}};
  assert.throws(()=>normalizeWorkspaceState(topicToAnnotation),/Incompatible/);
  const absent=base();absent.graph.annotations[0].captureId='gone';assert.throws(()=>normalizeWorkspaceState(absent),/absent recording/);
  const dangling=base();dangling.graph.annotations=[];assert.throws(()=>normalizeWorkspaceState(dangling),/Dangling/);
});
