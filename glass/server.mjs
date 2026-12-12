import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash,randomUUID} from 'node:crypto';
import {pipeline} from 'node:stream/promises';
import {Transform} from 'node:stream';
import {APP,describeRecording,weaveTopics} from './weave.mjs';
import {recoverPose} from './recover-pose.mjs';
import {normalizeLibrary} from './library-state.js';
import {FRONTEND,inspectCapture,recoveredModel,prepareRecoveredDataset} from './reconstruction.mjs';
import {DEPTH_MODELS,DEPTH_MODEL_PROFILES,inspectBagCapture,runDepthStudy,safeStudyArtifact,validateDepthStudyArtifacts} from './depth-pipeline.mjs';
import {runDepthGround,depthEnhanceAggression} from './depth-ground.mjs';
import {normalizeCoverage,coverageKey} from './depth-coverage.mjs';
import {prepareSlamViewerDataset} from './slam-viewer-dataset.mjs';
import {createSlamRefineService} from './slam-refine-service.mjs';
import {createBuildIdRoute} from './studio-build-id.mjs';
import {runRgbdOdometry,normalizeRgbdRequest,RGBD_POSE_TOPIC,RGBD_POSE_LABEL,RGBD_PYTHON} from './rgbd-odometry.mjs';
import {createRos2Cache,writeOdometryPoseMcap,ROS2_POSE_TOPIC} from './ros2-recording.mjs';
import {viewerSettings,adaptViewerTemplate} from './lichtfeld-viewer.mjs';
import {createLocalLichtfeld} from './local-lichtfeld.mjs';
import {ingestVideoToMcap} from './video-ingest.mjs';
import {createAppleTraining} from './apple-training.mjs';
import {createAppleCapabilityAdvertisement} from './apple-capability-advertisement.mjs';
import {createAppleTrainingSnapshots} from './apple-training-snapshot.mjs';
import {createAppleResumeControls} from './apple-training-resume-controls.mjs';
import {createAppleTrainingBudget} from './apple-training-budget.mjs';
import {handleAppleResumeRoute} from './apple-training-resume-launch.mjs';
import {createHistoryReader,fileSignature,legacyFileSignature,sameFileSignature} from './server-history.mjs';
import {createServerLifecycle} from './server-lifecycle.mjs';
import {createReconstructionService} from './reconstruction-service.mjs';
import {createPreparationService} from './reconstruction-prepare.mjs';
import {createCudaReconstructionService} from './cuda-trainer-service.mjs';
import {readBagIndex,readBagMessage} from './bag-review.mjs';
import {isolatedImportSpec,captureCacheIssue} from './import-storage.mjs';
import {createImportJobStore} from './import-progress.js';
import {withDriveAccess,sourceErrorPayload,openDriveRecovery} from './source-access.mjs';
import {createSegmentationModels} from './segmentation-models.mjs';
import {createFrameInference,FRAME_BYTES_LIMIT} from './segmentation-inference.mjs';
import {createModelNodeService} from './model-node-service.mjs';
import {createModelNodeMaxSource,pickMaxSibling} from './model-node-max-source.mjs';
import {createRemoteNnExecutor,createRemoteModelRunner,createFullScanResolver,remoteConfigFromEnv} from './model-node-remote.mjs';
import {createAnnotationService,settingsFromQuery} from './annotation-node-service.mjs';
import {createWorkspaceStore} from './workspace-store.mjs';
import {normalizeWorkspaceState,shareWorkspaceDocument} from './workspace-state.js';
import {createThumbnailService,handleThumbnailRequest} from './bag-thumbnail.mjs';
import {createCustomNodeStore,createCustomNodeRunner,dryRunCustomNode,draftAdapterWithClaude,claudeDraftStatus,adapterTemplate,pythonFor,ADAPTER_CONTRACT,CUSTOM_LABEL} from './custom-nodes.mjs';
import {createBagMcapCache,setDefaultBagMcapCache,rgbdPair,convertedTopic} from './bag-to-mcap.mjs';
import {requestedPoseConvention,recordedPoseConvention,resolvePoseConvention} from './pose-convention.mjs';
import {withThermalChannel,withThermalChannelAligned,isThermalChannel,readThermalMessage,attachThermalSidecar,stageBagForWeave} from './thermal-sidecar.mjs';
import {createResearchAckStore,depthLicenseFields,requireDepthModel,datasetLicenseFor,writeDatasetLicense,readDatasetLicense,RESEARCH_LICENSE,RESEARCH_NOTICE} from './depth-model-registry.mjs';
const readDatasetLicenseOrNull=dir=>readDatasetLicense(dir)||{};
const ROOT=path.dirname(fileURLToPath(import.meta.url)),WORK=path.join(ROOT,'workspace'),PORT=Number(process.env.PORT)||8798;
const buildIdRoute=createBuildIdRoute(ROOT);
fs.mkdirSync(WORK,{recursive:true});
const workspaces=createWorkspaceStore({dir:path.join(WORK,'workspaces'),normalizeState:normalizeWorkspaceState});
const {createSourceRegistry}=await import(pathToFileURL(path.join(APP,'lib/sources.mjs')));
const {assembleMcap,verifyMcap}=await import(pathToFileURL(path.join(APP,'lib/assembler.mjs')));
function readEnv(file){
 const values={};if(!fs.existsSync(file))return values;
 for(const line of fs.readFileSync(file,'utf8').split(/\r?\n/)){const match=/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/.exec(line.trim());if(!match)continue;let value=match[2].trim();if((value.startsWith('"')&&value.endsWith('"'))||(value.startsWith("'")&&value.endsWith("'")))value=value.slice(1,-1);values[match[1]]=value}
 return values;
}
const secretsFile=process.env.SPLAT_STUDIO_SECRETS_FILE||path.join(os.homedir(),'Library','Mobile Documents','com~apple~CloudDocs','ARACHNID','secrets','arachnid-secrets.env');
const sourceEnv={...readEnv(secretsFile),...process.env};
sourceEnv.SPLAT_STUDIO_FLIGHT_BASE ||= sourceEnv.ARACHNID_PRESIGN_BASE;
const flightBase=String(sourceEnv.SPLAT_STUDIO_FLIGHT_BASE||'https://arachnid-flight.vercel.app').replace(/\/+$/,'');
const upstreamFetch=(url,opts={})=>fetch(url,{...opts,signal:opts.signal||AbortSignal.timeout(20000)});
const registry=withDriveAccess(createSourceRegistry({siteDir:WORK,env:sourceEnv,fetchImpl:upstreamFetch}));
const segmentationModels=createSegmentationModels({siteDir:WORK,env:sourceEnv});
const segmentationFrames=createFrameInference({workRoot:WORK,models:segmentationModels,getCapture:item,env:sourceEnv});
const catalogFile=path.join(WORK,'catalog.json');
const catalog=new Map(fs.existsSync(catalogFile)?JSON.parse(fs.readFileSync(catalogFile)):[]);
const libraryFile=path.join(WORK,'library-state.json');
let library=normalizeLibrary(fs.existsSync(libraryFile)?JSON.parse(fs.readFileSync(libraryFile)):{});
const native='/Users/ben/Library/Application Support/arachnid-splat-studio-app/samples/inputs/scan.mcap';
if(fs.existsSync(native))catalog.set('orin-jun13',{id:'orin-jun13',name:'orin-2026-06-13T00-24-52Z.mcap',path:native,kind:'mcap',source:'Orin rig · cached recording',scanId:'orin-2026-06-13T00-24-52Z',siteId:'drone-orin-01'});
const jobs=new Map();const save=()=>fs.writeFileSync(catalogFile,JSON.stringify([...catalog],null,2));
const saveLibrary=()=>fs.writeFileSync(libraryFile,JSON.stringify(library,null,2));
// ROSBAG → MCAP (bag-to-mcap.mjs): every MCAP-only feature (RGB-D odometry, SLAM drift/refine/optimise
// feeds, recorded-pose tracks, the metric dataset) reads a .bag through ONE cached conversion per bag
// signature under WORK/bag-mcap, registered as a hidden derived catalog item bagmcap-<captureId>.
const bagMcap=createBagMcapCache({root:path.join(WORK,'bag-mcap'),fileSignature,register:entry=>{const prev=catalog.get(entry.id);if(!prev||prev.path!==entry.path||!sameFileSignature(prev.fileSignature,entry.fileSignature)){catalog.set(entry.id,entry);save()}return catalog.get(entry.id)}});
setDefaultBagMcapCache(bagMcap);
function cachedRecovery(id,topic){const capture=item(id),s=fs.statSync(capture.path),root=path.join(WORK,'recovery');if(!fs.existsSync(root))return null;
 const matches=[];for(const name of fs.readdirSync(root)){try{const j=JSON.parse(fs.readFileSync(path.join(root,name,'result.json')));if(j.state==='done'&&j.sourceId===id&&j.sourceTopic===topic&&j.sourceSignature===`${s.size}:${s.mtimeMs}`&&(!j.fileSignature||sameFileSignature(j.fileSignature,fileSignature(capture.path)))&&fs.existsSync(j.result.out))matches.push(j)}catch{}}
 return matches.sort((a,b)=>(b.finished||'').localeCompare(a.finished||''))[0]||null;
}
async function startRecovery(spec){
 if(lifecycle.stopping)throw Error('Server is shutting down');
 const capture=item(spec.id);if(!['mcap','bag'].includes(capture.kind))throw Error('Choose an MCAP or rosbag recording');
 const id=randomUUID(),dir=path.join(WORK,'recovery',id),job={id,state:'processing',stage:'Reading camera topic'};jobs.set(id,job);
 lifecycle.track((async()=>{try{const result=await recoverPose({file:capture.path,kind:capture.kind,topic:spec.topic,dir,maxFrames:Number(spec.maxFrames)||32,onProgress:p=>Object.assign(job,p)});
  const output={id:'recovered-'+id,name:'recovered-poses.mcap',path:result.out,kind:'mcap',source:'COLMAP · unscaled recovered poses'};catalog.set(output.id,output);save();const s=fs.statSync(capture.path);Object.assign(job,{state:'done',stage:'verified',result,output:publicItem(output),sourceId:spec.id,sourceTopic:spec.topic,maxFrames:Number(spec.maxFrames)||32,sourceSignature:`${s.size}:${s.mtimeMs}`,finished:new Date().toISOString()});fs.writeFileSync(path.join(dir,'result.json'),JSON.stringify(job,null,2));
 }catch(error){Object.assign(job,{state:'failed',error:error.message})}})());return job;
}
const publicItem=item=>({provider:'catalog',id:item.id,name:item.name,kind:item.kind,source:captureCacheIssue(item)?item.source+' · cache replaced — reimport':item.source,cacheIssue:captureCacheIssue(item),bytes:fs.existsSync(item.path)?fs.statSync(item.path).size:0,url:`/api/content/${item.id}`,scanId:item.scanId,siteId:item.siteId,
  // Depth model provenance on derived items: licence (research-only flag), metric, and the metric-correction quality signal.
  ...(item.license?{license:item.license,...(item.researchOnly?{researchOnly:true,licenseNotice:item.licenseNotice}:{})}:{}),...(item.depthModel?{depthModel:item.depthModel}:{}),...(item.metricCorrection?{metricCorrection:item.metricCorrection}:{}),...(item.kind==='bag'&&!captureCacheIssue(item)?{thumbnail:`/api/thumbnail?id=${encodeURIComponent(item.id)}`}:{})});
function catalogKind(name){const ext=path.extname(name||'').toLowerCase();return ext==='.mcap'?'mcap':ext==='.bag'?'bag':ext==='.srt'?'srt':'video'}
// Old imports treated rosbag files as videos. Repair the in-memory catalog on load.
for(const capture of catalog.values())if(path.extname(capture.path).toLowerCase()==='.bag')capture.kind='bag';
// Bag thumbnails: bounded ranged reads through the presign broker; cached under workspace/thumbnails.
const thumbnails=createThumbnailService({dir:path.join(WORK,'thumbnails'),registry,getCapture:id=>{try{return item(id)}catch{return null}},log:line=>console.log(line)});
// Custom node types (CUSTOM-NODES.md): `custom:<id>` model ids resolve to a validated user script and run through the same service.
const customNodesRoot=path.join(WORK,'custom-nodes'),customNodes=createCustomNodeStore({dir:customNodesRoot}),customRunner=createCustomNodeRunner({store:customNodes,models:segmentationModels,env:sourceEnv});
// NN Run on max = the node's request on scanstation2's RTX 2080 against the full-res scan
// (model-node-remote.mjs). The host fetches the scan itself from a presigned S3 URL.
async function presignS3(id){
 const [siteId,scanId,...rest]=String(id).split('/');const query=new URLSearchParams({site_id:siteId,scan_id:scanId,part:rest.join('/')});
 const r=await upstreamFetch(`${flightBase}/api/aws/bag/get-url?${query}`);if(!r.ok)throw Error(`S3 presign broker → HTTP ${r.status}`);return r.json();
}
const nnRemoteExecutor=createRemoteNnExecutor(remoteConfigFromEnv(sourceEnv));
const nnRemote=createRemoteModelRunner({executor:nnRemoteExecutor,resolveSource:createFullScanResolver({
 discover:id=>modelNodeMax.discover(id),listS3:async prefix=>{const out=await registry.list('s3',{prefix});return out.items||out},pickMax:pickMaxSibling,presign:presignS3})});
let nnRemoteProbe=null;
async function nnRemoteStatus({fresh=false}={}){if(!fresh&&nnRemoteProbe&&Date.now()-nnRemoteProbe.at<20000)return nnRemoteProbe.value;const value=await nnRemote.probe().catch(error=>({id:'rtx2080',label:'RTX 2080 · scanstation2',available:false,reason:error.message}));nnRemoteProbe={at:Date.now(),value};return value}
const modelNodeJobs=createModelNodeService({workRoot:WORK,models:customRunner.models,run:customRunner.run,getCapture:item,env:sourceEnv,remote:nnRemote,requireResearchAck:id=>researchAcks.require(id),registerOutput:output=>{catalog.set(output.id,output);save();return publicItem(output)}});
// Annotation node: overlays + per-frame counts + colored/masked/JSON training exports
// from a verified model-node JSON run. Exports register in the catalog like model-node outputs.
const annotationJobs=createAnnotationService({workRoot:WORK,modelNodes:modelNodeJobs,listModelRuns:captureId=>modelNodeJobs.list(captureId),registerOutput:output=>{catalog.set(output.id,output);save();return publicItem(output)}});

// Research-only depth weights (Depth Pro 2) need this workspace's explicit acknowledgement.
const researchAcks=createResearchAckStore(WORK);
const researchAckResponse=(res,error)=>{if(error?.code!=='RESEARCH_ACK_REQUIRED')return false;json(res,428,{error:error.message,code:error.code,license:error.license,notice:error.notice});return true};
const depthRoot=path.join(WORK,'depth-studies'),depthControllers=new Map(),depthTasks=new Map();
function depthStudyDir(id){if(!/^[a-f0-9-]{36}$/.test(id))throw Error('Invalid study id');return path.join(depthRoot,id)}
function startDepthStudy(spec){
 if(lifecycle.stopping)throw Error('Server is shutting down');
 requireDepthModel(spec.model||'da3-small');researchAcks.require(spec.model||'da3-small');
 const capture=item(spec.id);if(!['mcap','bag'].includes(capture.kind))throw Error('Choose an MCAP or rosbag recording');
 const sourceSignature=fileSignature(capture.path);
 const id=randomUUID(),dir=depthStudyDir(id),controller=new AbortController(),job={id,kind:'depth',state:'processing',stage:'Reading capture',started:new Date().toISOString()};
 jobs.set(id,job);depthControllers.set(id,controller);
 const task=Promise.resolve().then(async()=>{try{const result=await runDepthStudy({capture,topic:spec.topic,outDir:dir,model:spec.model,maxFrames:spec.maxFrames,acknowledged:!!researchAcks.get(),signal:controller.signal,onProgress:p=>{if(p.stage)job.stage=p.stage;if(p.completed!=null)job.completed=p.completed;if(p.total!=null)job.total=p.total;if(p.message)job.detail=p.message}});controller.signal.throwIfAborted();if(!sameFileSignature(fileSignature(capture.path),sourceSignature))throw Error('Capture changed during depth study');Object.assign(job,result,{provenance:{...result.provenance,fileSignature:sourceSignature}})}
 catch(error){Object.assign(job,{state:controller.signal.aborted?'cancelled':'failed',error:error.message,finished:new Date().toISOString()})}
 finally{try{if(fs.existsSync(dir)){const resultFile=path.join(dir,'result.json'),previous=fs.existsSync(resultFile)?JSON.parse(fs.readFileSync(resultFile)):{};fs.writeFileSync(resultFile+'.server-tmp',JSON.stringify({...previous,...job},null,2));fs.renameSync(resultFile+'.server-tmp',resultFile)}}finally{depthControllers.delete(id);depthTasks.delete(id)}}});
 depthTasks.set(id,task);task.catch(error=>console.error('Could not persist depth job:',error.message));return job;
}
// Metric-grounding producer: dense Depth-Anything depth scaled+shifted to the recorded metric
// depth topic → a verified /arachnid/depth_grounded MCAP, registered as a catalog capture the
// advanced SLAM viewer's depth feed can consume. Mirrors startDepthStudy's job lifecycle.
const groundRoot=path.join(WORK,'depth-grounded'),groundControllers=new Map(),groundTasks=new Map();
function groundStudyDir(id){if(!/^[a-f0-9-]{36}$/.test(id))throw Error('Invalid grounding id');return path.join(groundRoot,id)}
function startDepthGround(spec){
 if(lifecycle.stopping)throw Error('Server is shutting down');
 const capture=item(spec.id);if(!['mcap','bag'].includes(capture.kind))throw Error('Choose an MCAP or rosbag recording');
 if(typeof spec.topic!=='string'||!spec.topic.startsWith('/'))throw Error('Choose a colour topic to ground');
 const maxFrames=Number(spec.maxFrames)||8,model=spec.model||'da3-small',sourceSignature=fileSignature(capture.path);
 // Never a silent fallback: an unknown model is refused, a research-only one needs the workspace acknowledgement.
 requireDepthModel(model);const acknowledged=!!researchAcks.require(model);
 const depthTopic=typeof spec.depthTopic==='string'&&spec.depthTopic.startsWith('/')?spec.depthTopic:undefined;
 const maxDeltaMs=Number.isFinite(Number(spec.maxDeltaMs))?Number(spec.maxDeltaMs):30;
 // Depth Enhance (Studio sketch page): optional 0..1 sensor⊕model blend; absent = plain grounding.
 const aggression=depthEnhanceAggression(spec.aggression);
 // Coverage: {mode:'dense',stride,startSec,endSec} feeds SLAM (every Nth frame, capped); absent = sampled maxFrames.
 const coverage=normalizeCoverage(spec.coverage,{legacyMaxFrames:maxFrames});
 const id=randomUUID(),dir=groundStudyDir(id),controller=new AbortController(),job={id,kind:'depth-ground',...(aggression==null?{}:{aggression}),coverage,state:'processing',stage:'Reading capture',started:new Date().toISOString()};
 jobs.set(id,job);groundControllers.set(id,controller);
 const task=Promise.resolve().then(async()=>{try{
   const studyKeyFor=signature=>createHash('sha256').update(JSON.stringify([signature,spec.topic,depthTopic??null,model,coverageKey(coverage),maxDeltaMs,DEPTH_MODEL_PROFILES[model]?.checkpointSha256??null])).digest('hex').slice(0,32);
   // Study caches written before v2 (dev-free) signatures were keyed by the dev-prefixed form; reuse one from this boot.
   let studyDir=path.join(groundRoot,'study-cache',studyKeyFor(sourceSignature));
   if(!fs.existsSync(studyDir)){const legacyDir=path.join(groundRoot,'study-cache',studyKeyFor(legacyFileSignature(capture.path)));if(fs.existsSync(legacyDir))studyDir=legacyDir}
   const result=await runDepthGround({capture,topic:spec.topic,depthTopic,outDir:dir,model,maxFrames,coverage,maxDeltaMs,aggression,acknowledged,studyCache:{dir:studyDir},signal:controller.signal,onProgress:p=>{if(p.stage)job.stage=p.stage;if(p.completed!=null)job.completed=p.completed;if(p.total!=null)job.total=p.total}});
   controller.signal.throwIfAborted();if(!sameFileSignature(fileSignature(capture.path),sourceSignature))throw Error('Capture changed during grounding');
   const output={id:'grounded-'+id,name:`${path.basename(capture.name,path.extname(capture.name))}-grounded.mcap`,path:result.out,kind:'mcap',fileSignature:fileSignature(result.out),source:(aggression==null?`Metric-grounded depth · ${spec.topic}`:`Depth Enhance · aggression ${aggression} · ${spec.topic}`)+(coverage.mode==='dense'?` · every ${coverage.stride} frame(s) · ${result.frames} frames`:'')+` · ${model}`+(depthLicenseFields(model).researchOnly?` · ${RESEARCH_NOTICE}`:''),sourceCaptureId:capture.id,...(aggression==null?{}:{aggression}),coverage,
     depthModel:model,...depthLicenseFields(model),...(result.provenance?.metricCorrection?{metricCorrection:result.provenance.metricCorrection}:{})};
   catalog.set(output.id,output);save();
   Object.assign(job,{state:'done',stage:'Grounded metric depth ready',output:publicItem(output),depthTopic:result.depthTopic,infoTopic:result.infoTopic,frames:result.frames,verified:result.verified,counts:result.counts,depthSync:result.depthSync,provenance:{...result.provenance,fileSignature:sourceSignature},finished:new Date().toISOString()});
 }catch(error){Object.assign(job,{state:controller.signal.aborted?'cancelled':'failed',error:error.message,finished:new Date().toISOString()})}
 finally{groundControllers.delete(id);groundTasks.delete(id)}});
 groundTasks.set(id,task);task.catch(error=>console.error('Could not persist grounding job:',error.message));return job;
}
// "Make LichtFeld dataset" for the advanced SLAM viewer: metric VIO/ARKit poses + grounded-depth
// seeds → a prepared:<uuid> COLMAP dataset under WORK/reconstruction that inspectPreparedDataset
// accepts (mode 'slam-metric'). Mirrors startDepthGround's job lifecycle. No training is launched.
const slamDatasetControllers=new Map(),slamDatasetTasks=new Map();
function startSlamViewerDataset(spec){
 if(lifecycle.stopping)throw Error('Server is shutting down');
 if(!spec||typeof spec!=='object')throw Error('Expected a SLAM-viewer dataset request');
 const colorSpec=spec.color||{},depthSpec=spec.depth||{},poseSpec=spec.pose||{};
 const colorCapture=item(colorSpec.id),depthCapture=item(depthSpec.id),poseCapture=item(poseSpec.id);
 const colorTopic=colorSpec.topic,depthTopic=depthSpec.topic||'/arachnid/depth_grounded',poseTopic=poseSpec.topic;
 if(typeof colorTopic!=='string'||!colorTopic.startsWith('/'))throw Error('Choose a colour topic');
 if(typeof poseTopic!=='string'||!poseTopic.startsWith('/'))throw Error('Choose a metric pose topic (VIO/ARKit)');
 const requestedConvention=requestedPoseConvention(poseSpec.convention);
 if(!poseSpec.metric)throw Error('The advanced SLAM dataset must be anchored on a metric pose (VIO/ARKit). Set the pose mode to VIO/iPad, or supply a metric-rescaled COLMAP track.');
 const maxFrames=Number(spec.maxFrames)||32,seedStride=Number(spec.seedStride)||4,maxSeedDepthM=Number(spec.maxSeedDepthM)||20;
 const id=randomUUID(),outDir=path.join(WORK,'reconstruction',id),controller=new AbortController();
 const sig={color:fileSignature(colorCapture.path),depth:fileSignature(depthCapture.path),pose:fileSignature(poseCapture.path)};
 const job={id,kind:'slam-viewer-dataset',state:'processing',stage:'Preparing metric SLAM dataset',datasetId:'prepared:'+id,started:new Date().toISOString()};
 jobs.set(id,job);slamDatasetControllers.set(id,controller);
 const task=Promise.resolve().then(async()=>{try{
   const derived={id:colorCapture.id,name:colorCapture.name,path:colorCapture.path,bytes:fs.statSync(colorCapture.path).size,mtimeMs:fs.statSync(colorCapture.path).mtimeMs,format:colorCapture.kind==='bag'?'bag':'mcap'};
   // Rosbag colour / depth are read from the shared conversion; bag sensor depth must be registered to
   // the colour camera (identical calibration, or the converter's depth-onto-colour topic).
   const conv={signal:controller.signal,onProgress:p=>{if(p.stage)job.stage=p.stage}};
   const poseConvention=resolvePoseConvention(requestedConvention,await recordedPoseConvention(poseCapture,poseTopic),poseTopic);
   const color=await bagMcap.mcapFor(colorCapture,conv),depth=depthCapture.path===colorCapture.path?color:await bagMcap.mcapFor(depthCapture,conv);
   let readDepthTopic=depthTopic;
   if(color.manifest)convertedTopic(color.manifest,colorTopic,{role:'color'});
   if(depth.manifest){if(depth.manifest!==color.manifest)throw Error('Rosbag sensor depth must come from the same recording as the colour feed (its registration to colour is recorded there)');readDepthTopic=rgbdPair(depth.manifest,colorTopic,depthTopic).depthTopic}
   const result=await prepareSlamViewerDataset({
     colorCapture:{path:color.capture.path,kind:'mcap',id:colorCapture.id,name:colorCapture.name},colorTopic,
     depthCapture:{path:depth.capture.path},depthTopic:readDepthTopic,
     poseCapture:{path:poseCapture.path,kind:poseCapture.kind},poseTopic,poseMode:poseSpec.mode||'vio',poseMetric:!!poseSpec.metric,poseConvention,
     outDir,maxFrames,seedStride,maxSeedDepthM,source:derived,signal:controller.signal,
     onProgress:p=>{if(p.stage)job.stage=p.stage}});
   controller.signal.throwIfAborted();
   for(const [k,c] of [['colour',colorCapture],['grounded depth',depthCapture],['pose',poseCapture]])if(!sameFileSignature(fileSignature(c.path),sig[k==='grounded depth'?'depth':k==='colour'?'color':'pose']))throw Error(`The ${k} recording changed during dataset preparation`);
   // A dataset built from research-only depth stays research-only (sidecar read again by every run that trains on it).
   const datasetLicense=datasetLicenseFor([colorCapture,depthCapture,poseCapture]);if(datasetLicense)writeDatasetLicense(outDir,datasetLicense);
   Object.assign(job,{state:'done',stage:'Metric SLAM dataset ready',datasetId:'prepared:'+id,...(datasetLicense||{}),dataset:{...(datasetLicense||{}),frames:result.summary.images,cameras:result.summary.cameras,points3D:result.summary.points3D,scaleSource:result.scale_source,mode:result.mode,metric:true,poseMode:result.poseMode,maxSelfProjectionResidualPx:result.maxSelfProjectionResidualPx,framesSkipped:result.framesSkipped},warnings:result.warnings,finished:new Date().toISOString()});
 }catch(error){Object.assign(job,{state:controller.signal.aborted?'cancelled':'failed',error:error.message,finished:new Date().toISOString()})}
 finally{slamDatasetControllers.delete(id);slamDatasetTasks.delete(id)}});
 slamDatasetTasks.set(id,task);task.catch(error=>console.error('Could not persist SLAM dataset job:',error.message));return job;
}
// SLAM drift tools (drift check / frame-to-map ICP / pose-graph loop closure) → metric pose MCAPs
// registered as catalog captures the SLAM viewer consumes as a pose feed. See slam-refine.mjs.
const slamRefine=createSlamRefineService({workRoot:WORK,jobs,getCapture:item,catalog,save,publicItem,fileSignature,mcapFor:bagMcap.mcapFor,lifecycle:{get stopping(){return lifecycle.stopping},track:t=>lifecycle.track(t)}});
// RGB-D odometry pose source (SLAM node "RGB-D odometry (metric)"): colour + METRIC depth →
// tools/rgbd_odometry.py (Open3D) → a verified /arachnid/pose_rgbd MCAP in metres, registered as a
// catalog capture the SLAM viewer consumes like a device VIO track. Mirrors startDepthGround.
const rgbdRoot=path.join(WORK,'rgbd-odometry'),rgbdControllers=new Map(),rgbdTasks=new Map();
function startRgbdOdometry(spec){
 if(lifecycle.stopping)throw Error('Server is shutting down');
 const request=normalizeRgbdRequest(spec),colorCapture=item(request.id),depthCapture=item(request.depthId);
 const sig={color:fileSignature(colorCapture.path),depth:fileSignature(depthCapture.path)};
 const id=randomUUID(),outDir=path.join(rgbdRoot,id),controller=new AbortController();
 const job={id,kind:'rgbd-odometry',state:'processing',stage:'Queued · RGB-D odometry',request,started:new Date().toISOString()};
 jobs.set(id,job);rgbdControllers.set(id,controller);
 const task=Promise.resolve().then(async()=>{try{
   const result=await runRgbdOdometry({colorCapture,depthCapture,request,outDir,signal:controller.signal,
     mcapFor:bagMcap.mcapFor,onProgress:p=>{if(p.stage)job.stage=p.stage;if(p.completed!=null){job.completed=p.completed;job.total=p.total;job.stage=`RGB-D odometry · frame ${p.completed}/${p.total}`}}});
   controller.signal.throwIfAborted();
   if(!sameFileSignature(fileSignature(colorCapture.path),sig.color)||!sameFileSignature(fileSignature(depthCapture.path),sig.depth))throw Error('A source recording changed during RGB-D odometry');
   const len=result.stats?.trajectoryLengthM,base=path.basename(colorCapture.name,path.extname(colorCapture.name));
   const output={id:'rgbd-'+id,name:`${base}-rgbd-poses.mcap`,path:result.out,kind:'mcap',fileSignature:fileSignature(result.out),
     source:`${RGBD_POSE_LABEL} · ${result.request.colorTopic} + ${result.request.depthTopic} · ${result.poses} poses${Number.isFinite(len)?` · ${len.toFixed(2)} m`:''}`,
     sourceCaptureId:colorCapture.id,depthCaptureId:depthCapture.id,poseTopic:result.topic};
   catalog.set(output.id,output);save();
   Object.assign(job,{state:'done',stage:`Metric poses ready · ${result.poses} poses`,output:publicItem(output),topic:result.topic,poses:result.poses,stats:result.stats,verified:result.verified,notes:result.notes,usedTopics:{color:result.request.colorTopic,depth:result.request.depthTopic},finished:new Date().toISOString()});
 }catch(error){Object.assign(job,{state:controller.signal.aborted?'cancelled':'failed',error:error.message,finished:new Date().toISOString()})}
 finally{rgbdControllers.delete(id);rgbdTasks.delete(id)}});
 rgbdTasks.set(id,task);task.catch(error=>console.error('Could not persist RGB-D odometry job:',error.message));return job;
}
// ROS 2 recordings (ros2 bag MCAPs): cached summary (topics, /tf, odometry conventions, GPS /
// dead-reckoned reference, track comparison) and nav_msgs/Odometry → metric pose-source captures
// (cuVSLAM). Sparse index reads only — the camera topics are never streamed. See ros2-recording.mjs.
const ros2Cache=createRos2Cache({workRoot:WORK,fileSignature,legacyFileSignature});
async function ros2OdometryPose(spec){
 const capture=item(spec?.id),topic=spec?.topic;
 if(capture.kind!=='mcap')throw Error('ROS 2 odometry pose sources read MCAP recordings');
 if(typeof topic!=='string'||!topic.startsWith('/'))throw Error('Choose a nav_msgs/Odometry topic');
 const summary=await ros2Cache.summary(capture),odom=summary.odometry.find(o=>o.topic===topic);
 if(!odom)throw Error(`${topic} is not a nav_msgs/Odometry topic in ${capture.name}`);
 const sigFor=signature=>createHash('sha256').update(JSON.stringify([capture.id,signature,topic,odom.convention,summary.version])).digest('hex').slice(0,20);
 // Outputs made before v2 (dev-free) signatures were keyed by the dev-prefixed form; reuse one from this boot.
 let sig=sigFor(fileSignature(capture.path));
 if(!catalog.get('ros2odom-'+sig)){const legacy=sigFor(legacyFileSignature(capture.path)),prior=catalog.get('ros2odom-'+legacy);if(prior&&fs.existsSync(prior.path))sig=legacy}
 const id='ros2odom-'+sig,existing=catalog.get(id);
 const label=`${odom.run||topic} · ROS 2 odometry (metric) · ${odom.convention.toUpperCase()} child axes`;
 if(existing&&fs.existsSync(existing.path))return {output:publicItem(existing),topic:ROS2_POSE_TOPIC,convention:odom.convention,evidence:odom.evidence,extrinsicNote:odom.extrinsicNote,stats:odom.stats,cached:true};
 const poses=await ros2Cache.poses(capture,topic),out=path.join(WORK,'ros2-odometry',sig,'pose_ros2odom.mcap');
 const written=await writeOdometryPoseMcap(out,{poses,convention:odom.convention,extrinsic:odom.colorExtrinsic,provenance:{topic,frame:odom.frame,child:odom.child,tfChild:odom.tfChild,sourceCaptureId:capture.id,convention:odom.convention}});
 const base=path.basename(capture.name,path.extname(capture.name));
 const output={id,name:`${base}-${(odom.run||'odometry').replace(/[^\w.-]+/g,'_')}-poses.mcap`,path:written.out,kind:'mcap',fileSignature:fileSignature(written.out),
  source:`${label} · ${written.poses} poses · ${odom.stats.lengthM.toFixed(2)} m`,sourceCaptureId:capture.id,poseTopic:ROS2_POSE_TOPIC,odometryTopic:topic};
 catalog.set(id,output);save();
 return {output:publicItem(output),topic:ROS2_POSE_TOPIC,convention:odom.convention,evidence:odom.evidence,extrinsicNote:odom.extrinsicNote,stats:odom.stats,poses:written.poses,cached:false};
}
const trainedRoot=path.join(WORK,'lichtfeld-test');
const viewerRoot=process.env.SPLAT_STUDIO_LICHTFELD_VIEWER||path.join(os.homedir(),'dev','arachnid-lichtfeld','src','visualizer','gui','resources','viewer');
function trainedRunDir(id){if(!/^[A-Za-z0-9_-]{1,120}$/.test(id))throw Error('Invalid training run id');return path.join(trainedRoot,id)}
const history=createHistoryReader({depthRoot,trainedRoot,jobs,getCapture:item,validateDepthStudyArtifacts,safeArtifact:safeStudyArtifact,validateTrainingRun:id=>reconstructionJobs.validateOutput(id)});
const {previousDepthStudies,trainedRuns}=history;
const localLichtfeld=createLocalLichtfeld({workRoot:WORK,validatedTraining:history.validatedTraining,binaryPath:sourceEnv.SPLAT_STUDIO_LOCAL_LICHTFELD_BIN});
const appleTraining=createAppleTraining({workRoot:WORK,validatedTraining:history.validatedTraining,binaryPath:sourceEnv.SPLAT_STUDIO_APPLE_TRAIN_BIN,prepareScriptPath:sourceEnv.SPLAT_STUDIO_APPLE_PREPARE_SCRIPT,pythonPath:sourceEnv.SPLAT_STUDIO_APPLE_PREPARE_PYTHON||path.join(os.homedir(),'.venvs','vggt312a','bin','python')});
// C15: Apple backend capability advertisement, live snapshots, resume controls, budget-exhaustion handling.
const appleAdvertisement=createAppleCapabilityAdvertisement({capabilities:()=>appleTraining.capabilities(),fallbackPath:path.join(ROOT,'apple-capabilities-fallback.json')});
const appleSnapshots=createAppleTrainingSnapshots({workRoot:WORK,getJob:id=>appleTraining.get(id)});
const appleResumeControls=createAppleResumeControls({appleTraining});
const appleBudget=createAppleTrainingBudget({workRoot:WORK});
const reconstructionJobs=createReconstructionService({workRoot:WORK,getCapture:item});
// scanstation2 CUDA reference backend (Q:\lfs-ref\build LichtFeld-Studio.exe). Additive; the strict reconstruct_v2 worker is untouched.
const cudaReconstruction=createCudaReconstructionService({workRoot:WORK,resolveDataset:spec=>{
 const m=/^prepared:([a-f0-9-]{36})$/.exec(String(spec&&spec.datasetId||''));
 if(!m)return null;
 const datasetDir=path.join(WORK,'reconstruction',m[1],'dataset');
 if(!fs.existsSync(datasetDir))return null;
 return {datasetDir,datasetId:'prepared:'+m[1],captureId:spec&&spec.id||null,...readDatasetLicenseOrNull(path.join(WORK,'reconstruction',m[1]))};
}});
let cudaRefCache=null;
async function cudaRefTargets({fresh=false}={}){
 if(!fresh&&cudaRefCache&&Date.now()-cudaRefCache.at<30000)return cudaRefCache.value;
 const value=(await cudaReconstruction.capabilities({fresh})).targets;cudaRefCache={at:Date.now(),value};return value;
}
const preparationJobs=createPreparationService({workRoot:WORK,getCapture:item,getRecovery:cachedRecovery,
 isBusy:()=>[...jobs.values()].some(j=>j.state==='processing'),
 onRecovery:recovery=>{const output={id:'recovered-'+recovery.id,name:'recovered-poses.mcap',path:recovery.result.out,kind:'mcap',source:'COLMAP · unscaled recovered poses'};catalog.set(output.id,output);save()}});
function errorText(error){return typeof error?.message==='string'&&error.message!=='[object Object]'?error.message:typeof error==='string'?error:JSON.stringify(error?.message||error)}
let s3ProbeCache=null;
async function probeS3({fresh=false}={}){
 if(!fresh&&s3ProbeCache&&Date.now()-s3ProbeCache.at<30000)return s3ProbeCache.value;
 const endpoint=(()=>{try{return new URL(flightBase).host}catch{return 'configured broker'}})();
 let value;
 try{
  const response=await fetch(`${flightBase}/api/aws/site/list?with_stats=1`,{headers:{Accept:'application/json'},signal:AbortSignal.timeout(20000)});const raw=await response.text();let parsed=null;try{parsed=JSON.parse(raw)}catch{}
  if(!response.ok||parsed?.ok===false){const code=response.headers.get('x-vercel-error');const reason=code==='DEPLOYMENT_DISABLED'?'deployment disabled':parsed?.error||raw.trim().split(/\r?\n/)[0]||response.statusText;value={ready:false,detail:`${reason} · HTTP ${response.status}`,status:response.status,code:code||null,endpoint}}
  else value={ready:true,detail:`${parsed?.sites?.length||0} sites via presign broker`,status:response.status,code:null,endpoint};
 }catch(error){value={ready:false,detail:error.name==='TimeoutError'?'connection timed out':errorText(error),status:null,code:null,endpoint}}
 s3ProbeCache={at:Date.now(),value};return value;
}
async function catalogImported(provenance,name){
 const full=path.join(WORK,provenance.relativePath);const id=randomUUID();
 const parts=provenance.provider==='s3'?String(provenance.sourceId||'').split('/'):[];
 if(catalogKind(full)==='video'){
  const ingest=await ingestVideoToMcap({videoPath:full,name:path.basename(name||full)});
  const vrec={id,name:path.basename(name||full),path:ingest.path,kind:'mcap',fileSignature:fileSignature(ingest.path),source:(parts.length>=3?`S3 · ${parts[0]}/${parts[1]}`:`${provenance.provider} import`)+` · video ${ingest.frames}f@${ingest.fps}fps`,scanId:parts[1]||provenance.groupId,siteId:parts[0]||null,sourceVideo:full,thumbnail:ingest.thumbnail};
  catalog.set(id,vrec);save();return publicItem(vrec);
 }
 const result={id,name:path.basename(name||full),path:full,kind:catalogKind(full),fileSignature:fileSignature(full),source:parts.length>=3?`S3 · ${parts[0]}/${parts[1]}`:`${provenance.provider} import`,scanId:parts[1]||provenance.groupId,siteId:parts[0]||null};
 catalog.set(id,result);save();return publicItem(result);
}
// BEGIN IMPORT PROGRESS: isolated destinations; no changes to training/job routes.
const captureImports=createImportJobStore({idFactory:randomUUID});
async function receiveCloudImport(spec,{id,signal,progress,spawnGcs}){
 const provider=spec.provider,displayName=path.basename(String(spec.name||spec.id||'capture.mcap'));
 if(!['s3','gdrive','local','gcs'].includes(provider))throw Error('Choose S3, synced Drive, local, or GCS recording');
 if(!/\.(mcap|bag|mp4|mov|m4v|webm|mkv|srt|bin)$/i.test(displayName))throw Error('Choose a recording, video, or SRT file');
 const dir=path.join(WORK,'inputs',id),full=path.join(dir,displayName),sidecar=full+'.source.json';
 signal.throwIfAborted();fs.mkdirSync(dir,{recursive:true,mode:0o700});let bytes=0,total=null;
 try{
  progress.phase('downloading');progress.transfer(0,null);
  if(provider==='gcs'){
   if(!String(spec.id).startsWith('gs://')||String(spec.id).includes('..'))throw Error('Invalid GCS recording id');
   const spawn=spawnGcs||(await import('node:child_process')).spawn;signal.throwIfAborted();
   await new Promise((resolve,reject)=>{
    const child=spawn('gcloud',['storage','cp',spec.id,full],{stdio:'ignore',shell:false});let killTimer,settled=false,stopping=false,refusal=null;
    const abort=()=>{if(stopping||settled)return;stopping=true;child.kill('SIGTERM');killTimer=setTimeout(()=>child.kill('SIGKILL'),5000);killTimer.unref()};
    const sample=()=>{try{bytes=fs.statSync(full).size;progress.transfer(bytes,null);if(bytes>8*1024**3){refusal=Error('File exceeds 8 GB');abort()}}catch{}};
    const timer=setInterval(sample,250);
    const deadline=setTimeout(()=>{refusal=Error('GCS download timed out; no recording was imported.');abort()},30*60*1000);deadline.unref();
    const finish=error=>{if(settled)return;settled=true;clearInterval(timer);clearTimeout(killTimer);clearTimeout(deadline);signal.removeEventListener('abort',abort);error?reject(error):resolve()};
    signal.addEventListener('abort',abort,{once:true});if(signal.aborted)abort();
    child.once('error',()=>finish(Error('GCS import could not start; check the configured gcloud connection.')));
    child.once('exit',code=>{sample();finish(signal.aborted?signal.reason:refusal|| (code!==0?Error('GCS download failed; check source access and retry.'):null))});
   });
  }else{
   const scoped=withDriveAccess(createSourceRegistry({siteDir:WORK,env:sourceEnv,fetchImpl:(address,options={})=>upstreamFetch(address,{...options,signal:AbortSignal.any([signal,options.signal||AbortSignal.timeout(30*60*1000)])})}));
   if(provider==='gdrive'){const status=scoped.driveStatus();if(!status.ready)throw Object.assign(Error(status.title+'. '+status.detail),{status:status.status,diagnostic:status})}
   const source=await scoped.content(provider,spec.id);signal.throwIfAborted();let readable;
   if(source.kind==='file'){total=source.size;readable=fs.createReadStream(source.path)}
   else{
    const response=source.response;if(!response?.ok||!response.body)throw Error(`Download failed (HTTP ${response?.status||'unavailable'})`);
    const length=response.headers.get('content-length'),encoding=response.headers.get('content-encoding');
    total=(!encoding||encoding==='identity')&&/^\d+$/.test(length||'')&&Number.isSafeInteger(Number(length))?Number(length):null;
    const {Readable}=await import('node:stream');readable=Readable.fromWeb(response.body);
   }
   if(total!=null&&total>8*1024**3){readable.destroy();throw Error('File exceeds 8 GB')}
   progress.transfer(0,total);
   const limit=new Transform({transform(chunk,_encoding,done){bytes+=chunk.length;progress.transfer(bytes,total);done(bytes>8*1024**3?Error('File exceeds 8 GB'):null,chunk)}});
   await pipeline(readable,limit,fs.createWriteStream(full,{flags:'wx',mode:0o600}),{signal});
   if(total!=null&&bytes!==total)throw Error('Download was incomplete or changed size; no recording was imported.');
  }
  signal.throwIfAborted();bytes=fs.statSync(full).size;if(!bytes||bytes>8*1024**3)throw Error('Recording is empty or exceeds 8 GB');
  progress.phase(/\.mcap$/i.test(full)?'indexing':'preparing');
  if(/\.mcap$/i.test(full))await describeRecording(full);
  signal.throwIfAborted();
  const provenance={version:2,provider,sourceId:spec.id,importedAt:new Date().toISOString(),bytes,camera:spec.camera||null,role:spec.role||spec.camera||null,groupId:spec.groupId||null,groupKind:spec.groupKind||null,relativePath:path.relative(WORK,full).split(path.sep).join('/')};
  fs.writeFileSync(sidecar,JSON.stringify(provenance,null,2),{flag:'wx',mode:0o600});
  const imported=await catalogImported(provenance,displayName);
  // THERMAL SIDECAR: an S3 bag scan folder may carry thermal.bin; fetch it beside the
  // bag with its own provenance. A missing or invalid sidecar never fails the bag import.
  if(provider==='s3'&&/\.bag$/i.test(displayName)){
   try{progress.phase('thermal sidecar');const attached=await attachThermalSidecar({registry:withDriveAccess(createSourceRegistry({siteDir:WORK,env:sourceEnv,fetchImpl:(address,options={})=>upstreamFetch(address,{...options,signal:AbortSignal.any([signal,options.signal||AbortSignal.timeout(10*60*1000)])})})),capture:catalog.get(imported.id),dir,source:{provider:'s3',id:String(spec.id).replace(/\/[^/]+$/,'/thermal.bin')},signal});
    catalog.get(imported.id).thermal=attached.catalog;save()}
   catch(error){console.warn(`thermal.bin not attached for ${displayName}: ${error.message}`)}
  }
  return imported;
 }catch(error){for(const file of [sidecar,full])try{fs.unlinkSync(file)}catch{}try{fs.rmdirSync(dir)}catch{}throw error}
}
// END IMPORT PROGRESS
// NN Run-on-max: run the same model-node config against the largest sibling scan.
const modelNodeMax=createModelNodeMaxSource({
 getCapture:item,
 sizeOf:r=>{try{return fs.existsSync(r.path)?fs.statSync(r.path).size:0}catch{return 0}},
 listS3:prefix=>registry.list('s3',{prefix}),
 findImported:(siteId,scanId,name)=>[...catalog.values()].find(c=>c.siteId===siteId&&c.scanId===scanId&&c.name===name&&!captureCacheIssue(c))||null,
 async importCapture({key,name}){
  const request={provider:'s3',id:key,name};
  const started=captureImports.start(name,ctx=>receiveCloudImport(request,ctx));lifecycle.track(started.task);await started.task;
  const job=captureImports.get(started.job.id);
  if(job.state!=='done'||!job.item)throw Object.assign(Error('Importing the full scan failed'+(job.error?': '+job.error:'')),{status:502});
  return job.item;
 },
 async topicsOf(id){const c=item(id);if(c.kind==='bag'){const idx=await readBagIndex(c.path);return [...new Set(idx.channels.map(ch=>ch.topic))]}const d=await describeRecording(c.path);return d.topics.map(t=>t.topic)},
 submitRun:spec=>modelNodeJobs.submit(spec)
});
const json=(res,status,value)=>{res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'});res.end(JSON.stringify(value))};
async function body(req,max=200000){const chunks=[];let bytes=0;for await(const chunk of req){bytes+=chunk.length;if(bytes>max)throw Object.assign(Error('Request too large'),{status:413});chunks.push(chunk)}return JSON.parse(Buffer.concat(chunks).toString('utf8')||'{}')}
async function frameBody(req){const chunks=[];let bytes=0;for await(const chunk of req){bytes+=chunk.length;if(bytes>FRAME_BYTES_LIMIT)throw Object.assign(Error('Frame exceeds 32 MB'),{status:413});chunks.push(chunk)}return Buffer.concat(chunks)}
function sendFile(req,res,file){const stat=fs.statSync(file);let start=0,end=stat.size-1,status=200;
 if(req.headers.range){const match=/^bytes=(\d*)-(\d*)$/.exec(req.headers.range);if(!match||(!match[1]&&!match[2])){res.writeHead(416);res.end();return}if(!match[1])start=Math.max(0,stat.size-Number(match[2]));else{start=Number(match[1]);if(match[2])end=Math.min(end,Number(match[2]))}if(start>end||start>=stat.size){res.writeHead(416,{'Content-Range':`bytes */${stat.size}`});res.end();return}status=206}
 const types={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css','.json':'application/json','.md':'text/plain; charset=utf-8','.png':'image/png','.jpg':'image/jpeg','.ttf':'font/ttf','.mp4':'video/mp4','.mov':'video/quicktime','.mcap':'application/octet-stream'};
 res.writeHead(status,{'Content-Type':types[path.extname(file)]||'application/octet-stream','Content-Length':end-start+1,'Accept-Ranges':'bytes','Cache-Control':'no-cache',...(status===206?{'Content-Range':`bytes ${start}-${end}/${stat.size}`}:{})});if(req.method==='HEAD'){res.end();return}fs.createReadStream(file,{start,end}).pipe(res);
}
function item(id){const result=catalog.get(id);if(!result)throw Error('Unknown source');const issue=captureCacheIssue(result);if(issue)throw Error(issue);return result}
async function startJob(spec){if(lifecycle.stopping)throw Error('Server is shutting down');const id=randomUUID(),dir=path.join(WORK,'outputs',id),out=path.join(dir,'woven.mcap');fs.mkdirSync(dir,{recursive:true});const job={id,state:'processing',stage:'reading',messages:0};jobs.set(id,job);
 lifecycle.track((async()=>{try{let result;
  if(spec.kind==='videos'){
   const videos=(spec.videos||[]).map(v=>({...v,item:item(v.id)}));if(videos.some(v=>v.item.kind!=='video'))throw Error('Choose video files');
   const thermal=videos.find(v=>v.role==='thermal');if(videos.filter(v=>v.role==='thermal').length>1)throw Error('Only one thermal video per assembly');
   const colors=videos.filter(v=>v.role!=='thermal').map((v,i)=>({path:v.item.path,camera:i?'color'+(i+1):'xt2'}));
   const srt=item(spec.srt);if(srt.kind!=='srt')throw Error('Choose an SRT pose file');
   const raw=await assembleMcap({siteDir:dir,out,colors,thermal:thermal?{path:thermal.item.path}:null,poseSource:'srt',srt:srt.path,fps:Number(spec.fps)||2,maxFrames:Number(spec.maxFrames)||0,maxWidth:1280,ffmpegThreads:2,log:line=>{job.stage=line}});
   const verified=await verifyMcap(out,{expect:raw.topics});if(!verified.ok)throw Error(verified.issues.join('; '));result={...raw,verified,bytes:fs.statSync(out).size};
  }else{
   const effectiveSources=await modelNodeJobs.resolveReplacements({sources:spec.sources||[],replacements:spec.replacements||[],startSec:Number(spec.startSec)||0,durationSec:Number(spec.durationSec)||0});
   const sources=[];
   for(const s of effectiveSources){const c=item(s.id);if(s.prefix&&!/^\/[A-Za-z0-9_/-]+$/.test(s.prefix))throw Error('Prefix must start with / and contain letters, digits, - or _');
    // THERMAL SIDECAR: rosbag sources are staged into an indexed MCAP first (ROS bytes and
    // clocks unchanged, thermal.bin as /thermal/image), then woven by the unchanged weaver.
    if(c.kind==='bag'){job.stage='staging rosbag';const staged=await stageBagForWeave({capture:c,topics:s.topics,dir,onProgress:p=>Object.assign(job,p)});sources.push({...s,path:staged.path,name:c.name});continue}
    if(c.kind!=='mcap')throw Error(`Topic weaving reads MCAP or rosbag recordings; ${c.name} is a ${c.kind} source`);sources.push({...s,path:c.path,name:c.name})}
   result=await weaveTopics({sources,out,startSec:Number(spec.startSec)||0,durationSec:Number(spec.durationSec)||0,onProgress:p=>Object.assign(job,p)});
  }
  const output={id:'woven-'+id,name:'woven.mcap',path:out,kind:'mcap',source:'Woven output · verified'};catalog.set(output.id,output);save();Object.assign(job,{state:'done',stage:'verified',result,output:publicItem(output)});
 }catch(error){Object.assign(job,{state:'failed',error:error.message})}})());return job;
}
async function handleRequest(req,res){try{
 const url=new URL(req.url,'http://127.0.0.1');
 if(lifecycle.stopping)return json(res,503,{error:'Server is shutting down; retry after restart'});
 // Module scripts send an Origin header; a Studio instance on a free port
 // (PORT=…) is still the local app: accept the configured port or its own host.
 if(req.headers.origin&&!new RegExp(`^http://(127\\.0\\.0\\.1|localhost):${PORT}$`).test(req.headers.origin)&&req.headers.origin!==`http://${req.headers.host}`)return json(res,403,{error:'Local app requests only'});
 if(url.pathname==='/api/custom-nodes'&&req.method==='GET')return json(res,200,{types:customNodes.list(),claude:claudeDraftStatus(sourceEnv),runtime:{python:pythonFor(sourceEnv),exists:fs.existsSync(pythonFor(sourceEnv))},label:CUSTOM_LABEL});
 if(url.pathname==='/api/custom-nodes'&&req.method==='POST')return json(res,201,customNodes.save(await body(req,2*1024**2)));
 if(url.pathname==='/api/custom-nodes/contract'&&req.method==='GET'){const raw=url.searchParams.get('definition');return json(res,200,{contract:ADAPTER_CONTRACT,template:adapterTemplate(raw?JSON.parse(raw):{name:'Custom node'})})}
 if(url.pathname==='/api/custom-nodes/dry-run'&&req.method==='POST'){
  // Runs local user code: only from this Studio window, never cross-site.
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Run custom node dry runs from this Studio window'});
  const spec=await body(req,2*1024**2);return json(res,200,await dryRunCustomNode({root:customNodesRoot,definition:spec.definition,script:spec.script,sample:spec.sample,models:segmentationModels,getCapture:item,env:sourceEnv}));
 }
 if(url.pathname==='/api/custom-nodes/draft'&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Request drafts from this Studio window'});
  const spec=await body(req,1024**2);return json(res,200,await draftAdapterWithClaude({definition:spec.definition,script:spec.script,notes:spec.notes,env:sourceEnv}));
 }
 if(/^\/api\/custom-nodes\/[a-z0-9-]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,customNodes.get(url.pathname.split('/')[3]));
 if(/^\/api\/custom-nodes\/[a-z0-9-]+$/.test(url.pathname)&&req.method==='DELETE')return json(res,200,customNodes.remove(url.pathname.split('/')[3]));
 if(url.pathname==='/api/workspaces'&&req.method==='GET')return json(res,200,{workspaces:workspaces.list()});
 if(url.pathname==='/api/workspaces'&&req.method==='POST')return json(res,200,workspaces.save(await body(req,2*1024**2+4096)));
 if(/^\/api\/workspaces\/[a-f0-9-]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,workspaces.get(url.pathname.split('/')[3]));
 if(/^\/api\/workspaces\/[a-f0-9-]+\/share$/.test(url.pathname)&&req.method==='GET'){const doc=workspaces.get(url.pathname.split('/')[3]);return json(res,200,shareWorkspaceDocument(doc.name,doc.state))}
 if(url.pathname==='/api/model-nodes/runs'&&req.method==='POST')return json(res,202,modelNodeJobs.submit(await body(req)));
 if(url.pathname==='/api/model-nodes/max-source'&&req.method==='GET')return json(res,200,await modelNodeMax.discover(url.searchParams.get('captureId')));
 // Run on max: the same request (frame selection + tiling) on the RTX 2080 against the full-res scan.
 if(url.pathname==='/api/model-nodes/run-on-max'&&req.method==='POST'){const request=await body(req);return json(res,202,modelNodeJobs.submit({...request,target:'rtx2080'}))}
 if(url.pathname==='/api/model-nodes/remote'&&req.method==='GET')return json(res,200,await nnRemoteStatus({fresh:url.searchParams.get('fresh')==='1'}));
 // Previous behaviour, kept as an option: import the largest sibling scan and run it on this computer.
 if(url.pathname==='/api/model-nodes/run-on-max-local'&&req.method==='POST')return json(res,202,await modelNodeMax.runOnMax(await body(req)));
 if(/^\/api\/model-nodes\/runs\/[a-f0-9-]+\/plan$/.test(url.pathname)&&req.method==='GET')return json(res,200,modelNodeJobs.plan(url.pathname.split('/')[4]));
 if(url.pathname==='/api/model-nodes/runs'&&req.method==='GET')return json(res,200,{jobs:modelNodeJobs.list(url.searchParams.get('captureId'))});
 if(/^\/api\/model-nodes\/runs\/[a-f0-9-]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,modelNodeJobs.get(url.pathname.split('/')[4]));
 if(/^\/api\/model-nodes\/runs\/[a-f0-9-]+\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,modelNodeJobs.cancel(url.pathname.split('/')[4]));
 if(/^\/api\/model-nodes\/runs\/[a-f0-9-]+\/artifact$/.test(url.pathname)&&req.method==='GET'){sendFile(req,res,modelNodeJobs.artifact(url.pathname.split('/')[4],url.searchParams.get('path')));return}
 // BEGIN ANNOTATION NODE: new endpoints only; model-node routes above are unchanged.
 if(url.pathname==='/api/annotations/runs'&&req.method==='GET')return json(res,200,{runs:annotationJobs.eligibleRuns(url.searchParams.get('captureId'))});
 if(/^\/api\/annotations\/source\/[a-f0-9-]{36}$/.test(url.pathname)&&req.method==='GET')return json(res,200,annotationJobs.summary(url.pathname.split('/')[4],settingsFromQuery(k=>url.searchParams.get(k))));
 if(/^\/api\/annotations\/source\/[a-f0-9-]{36}\/frames\/\d+\.png$/.test(url.pathname)&&req.method==='GET'){const parts=url.pathname.split('/');const png=annotationJobs.renderFrame(parts[4],Number(parts[6].slice(0,-4)),settingsFromQuery(k=>url.searchParams.get(k)),url.searchParams.get('product')||'colored');res.writeHead(200,{'Content-Type':'image/png','Content-Length':png.length,'Cache-Control':'no-store'});res.end(png);return}
 if(url.pathname==='/api/annotations/exports'&&req.method==='POST')return json(res,202,annotationJobs.submit(await body(req)));
 if(url.pathname==='/api/annotations/exports'&&req.method==='GET')return json(res,200,{jobs:annotationJobs.list(url.searchParams.get('runId'))});
 if(/^\/api\/annotations\/exports\/[a-f0-9-]{36}$/.test(url.pathname)&&req.method==='GET')return json(res,200,annotationJobs.get(url.pathname.split('/')[4]));
 if(/^\/api\/annotations\/exports\/[a-f0-9-]{36}\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,annotationJobs.cancel(url.pathname.split('/')[4]));
 if(/^\/api\/annotations\/exports\/[a-f0-9-]{36}\/artifact$/.test(url.pathname)&&req.method==='GET'){sendFile(req,res,annotationJobs.artifact(url.pathname.split('/')[4],url.searchParams.get('path')));return}
 if(/^\/api\/annotations\/exports\/[a-f0-9-]{36}\/dataset\.tar$/.test(url.pathname)&&req.method==='GET'){const id=url.pathname.split('/')[4],archive=annotationJobs.datasetArchive(id);res.writeHead(200,{'Content-Type':'application/x-tar','Content-Length':archive.size,'Content-Disposition':`attachment; filename="${archive.name}"`,'Cache-Control':'no-store'});if(req.method==='HEAD'){res.end();return}try{await annotationJobs.writeArchive(id,res);res.end()}catch(error){res.destroy(error)}return}
 // END ANNOTATION NODE
 if(url.pathname==='/api/segmentation/run'&&req.method==='POST')return json(res,202,segmentationFrames.submit(JSON.parse(url.searchParams.get('spec')||'{}'),await frameBody(req)));
 if(/^\/api\/segmentation\/runs\/[a-f0-9-]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,segmentationFrames.get(url.pathname.split('/')[4]));
 if(/^\/api\/segmentation\/runs\/[a-f0-9-]+\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,segmentationFrames.cancel(url.pathname.split('/')[4]));
 if(/^\/api\/segmentation\/runs\/[a-f0-9-]+\/[^/]+$/.test(url.pathname)&&req.method==='GET'){sendFile(req,res,segmentationFrames.artifact(url.pathname.split('/')[4],url.pathname.split('/')[5]));return}
 if(url.pathname==='/WORKER-V2-INTEGRATION.md'){res.writeHead(200,{'Content-Type':'text/plain; charset=utf-8','Cache-Control':'no-store'});res.end(fs.readFileSync(path.join(FRONTEND,'WORKER-V2-INTEGRATION.md')));return}
 if(url.pathname==='/api/build-id'&&req.method==='GET')return json(res,200,buildIdRoute());
 if(url.pathname==='/api/catalog')return json(res,200,{items:[...catalog.values()].filter(i=>!i.hidden&&fs.existsSync(i.path)).map(publicItem),defaultId:null});
 if(url.pathname==='/api/library'&&req.method==='GET')return json(res,200,library);
 if(url.pathname==='/api/library'&&req.method==='PUT'){library=normalizeLibrary(await body(req));saveLibrary();return json(res,200,library)}
 if(url.pathname==='/api/s3-check')return json(res,200,await probeS3({fresh:true}));
 if(url.pathname==='/api/drive-check'&&req.method==='GET')return json(res,200,registry.driveStatus());
 if(url.pathname==='/api/source-recovery/gdrive'&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Open recovery controls from this Studio window'});
  const {action}=await body(req,1024);
  return json(res,200,await openDriveRecovery(action,registry.roots.gdrive));
 }
 if(url.pathname==='/api/source-statuses'){
  const providers=(await registry.statuses()).map(p=>({...p,detail:typeof p.detail==='string'?p.detail:errorText(p.detail)}));const s3=await probeS3();const at=providers.findIndex(p=>p.id==='s3');if(at>=0)providers[at]={...providers[at],...s3};
  return json(res,200,{providers});
 }
 if(url.pathname.startsWith('/api/source-list/')){
  const provider=url.pathname.split('/').at(-1);
  try{
   let items=await registry.list(provider,{prefix:url.searchParams.get('prefix')||'',query:url.searchParams.get('q')||''});
   if(provider==='s3'){items=thumbnails.decorate(items);thumbnails.prefetch(items)}
   return json(res,200,{provider,prefix:url.searchParams.get('prefix')||'',items});
  }catch(error){
   if(provider==='s3'){const s3=await probeS3();return json(res,503,{error:`S3 ${s3.detail}. Use a cached or local recording.`,diagnostic:s3})}
   return json(res,error.status||400,sourceErrorPayload(error));
  }
 }
 if(url.pathname==='/api/source-import'&&req.method==='POST'){
  const request=await body(req);
  if(request.async===true){const started=captureImports.start(path.basename(String(request.name||request.id||'recording')),context=>receiveCloudImport(request,context));lifecycle.track(started.task);return json(res,202,started.job)}
  const {spec,displayName}=isolatedImportSpec(request);
  const provenance=await registry.importSource(spec);
  return json(res,200,{item:await catalogImported(provenance,displayName),provenance});
 }
 if(url.pathname==='/api/source-import'&&req.method==='GET')return json(res,200,{jobs:captureImports.list()});
 if(/^\/api\/source-import\/[a-f0-9-]{36}$/.test(url.pathname)&&req.method==='GET')return json(res,200,captureImports.get(url.pathname.split('/')[3]));
 if(/^\/api\/source-import\/[a-f0-9-]{36}\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,captureImports.cancel(url.pathname.split('/')[3]));
 if(url.pathname==='/api/s3'){
  try{return json(res,200,{items:thumbnails.decorate(await registry.list('s3',{prefix:url.searchParams.get('prefix')||''}))})}catch{return json(res,503,{error:'S3 presign broker is unavailable. Use a cached or local recording.'})}
 }
 if(url.pathname==='/api/thumbnail'&&req.method==='GET')return handleThumbnailRequest(thumbnails,url.searchParams,req,res,{json,sendFile});
 if(url.pathname.startsWith('/api/content/')){sendFile(req,res,item(url.pathname.split('/').at(-1)).path);return}
 if(url.pathname==='/api/bag/index'&&req.method==='GET'){
  const capture=item(url.searchParams.get('id'));if(capture.kind!=='bag')throw Error('Choose a rosbag recording');
  return json(res,200,(await withThermalChannelAligned(capture,await readBagIndex(capture.path))).index);
 }
 if(url.pathname==='/api/bag/message'&&req.method==='GET'){
  const capture=item(url.searchParams.get('id'));if(capture.kind!=='bag')throw Error('Choose a rosbag recording');
  const channel=url.searchParams.get('channel'),index=url.searchParams.get('index');
  if(!/^\d+$/.test(channel||'')||!/^\d+$/.test(index||''))throw Error('A channel and frame index are required');
  if(isThermalChannel(withThermalChannel(capture,await readBagIndex(capture.path)).index,Number(channel)))return json(res,200,readThermalMessage(capture,Number(index)));
  return json(res,200,await readBagMessage(capture.path,Number(channel),Number(index)));
 }
 // BEGIN THERMAL SIDECAR: status of, and explicit attach for, a cached bag's thermal.bin.
 if(url.pathname==='/api/bag/thermal'&&req.method==='GET'){
  const capture=item(url.searchParams.get('id'));if(capture.kind!=='bag')throw Error('Choose a rosbag recording');
  return json(res,200,(await withThermalChannelAligned(capture,await readBagIndex(capture.path))).thermal);
 }
 if(url.pathname==='/api/bag/thermal/attach'&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Attach thermal sidecars from this Studio window'});
  const {id}=await body(req,4096),capture=item(id);if(capture.kind!=='bag')throw Error('Choose a rosbag recording');
  const attached=await attachThermalSidecar({registry,capture});capture.thermal=attached.catalog;save();
  return json(res,201,{thermal:(await withThermalChannelAligned(capture,await readBagIndex(capture.path))).thermal,provenance:attached.provenance});
 }
 // END THERMAL SIDECAR
 if(url.pathname.startsWith('/api/topics/'))return json(res,200,await describeRecording(item(url.pathname.split('/').at(-1)).path));
 if(url.pathname==='/api/reconstruction'&&req.method==='GET'){
  const capture=item(url.searchParams.get('id'));if(!['mcap','bag'].includes(capture.kind))throw Error('Reconstruction starts from an indexed MCAP or rosbag recording');
  const audit=await (capture.kind==='bag'?inspectBagCapture(capture.path):inspectCapture(capture.path));
  const colors=audit.topics.filter(t=>t.role==='color'&&t.count>0);
  audit.recoveries=colors.map(t=>{const job=cachedRecovery(capture.id,t.topic);if(!job)return {topic:t.topic,ready:false,reason:'Run Recover poses · COLMAP first'};
   try{const model=recoveredModel(path.dirname(job.result.out));return {topic:t.topic,ready:true,registered:model.images.length,points:model.points,meanReprojPx:model.meanReprojPx,scale_source:'none'}}catch(error){return {topic:t.topic,ready:false,reason:error.message}}});
  return json(res,200,audit);
 }
 if(url.pathname==='/api/depth/research-ack'&&req.method==='GET')return json(res,200,{license:RESEARCH_LICENSE,notice:RESEARCH_NOTICE,acknowledgement:researchAcks.get()});
 if(url.pathname==='/api/depth/research-ack'&&req.method==='POST'){const b=await body(req);return json(res,200,{license:RESEARCH_LICENSE,notice:RESEARCH_NOTICE,acknowledgement:researchAcks.acknowledge({license:b?.license,notice:b?.notice})})}
 if(url.pathname==='/api/depth/models')return json(res,200,{models:DEPTH_MODELS,researchAck:researchAcks.get(),researchNotice:RESEARCH_NOTICE,
  runtimes:{da3:fs.existsSync(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python')),depthpro2:fs.existsSync(process.env.SPLAT_STUDIO_DEPTH_PRO2_PYTHON||path.join(os.homedir(),'.venvs','depthpro2','bin','python'))},runtimeReady:fs.existsSync(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python'))&&fs.existsSync(path.join(ROOT,'tools','depth_anything_export.py'))});
 if(url.pathname==='/api/reconstruction/prepare-jobs'&&req.method==='POST')return json(res,202,preparationJobs.submit(await body(req)));
 if(url.pathname==='/api/reconstruction/prepare-jobs'&&req.method==='GET'){const capture=item(url.searchParams.get('id'));return json(res,200,{jobs:preparationJobs.list(capture.id)})}
 if(/^\/api\/reconstruction\/prepare-jobs\/[^/]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,preparationJobs.get(url.pathname.split('/')[4]));
 if(/^\/api\/reconstruction\/prepare-jobs\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,preparationJobs.cancel(url.pathname.split('/')[4]));
 if(url.pathname==='/api/reconstruction/worker'&&req.method==='GET'){const fresh=url.searchParams.get('fresh')==='1';const base=await reconstructionJobs.capabilities({fresh});const refs=await cudaRefTargets({fresh}).catch(error=>[{id:'scanstation2-ref',available:false,reason:error.message}]);return json(res,200,{...base,targets:[...base.targets,...refs]})}
 if(url.pathname==='/api/reconstruction/datasets'&&req.method==='GET')return json(res,200,{datasets:await reconstructionJobs.listDatasets(item(url.searchParams.get('id')))});
 if(url.pathname==='/api/reconstruction/run'&&req.method==='POST')return json(res,202,await reconstructionJobs.submit(await body(req)));
 if(url.pathname==='/api/reconstruction/jobs'&&req.method==='GET'){const capture=item(url.searchParams.get('id'));return json(res,200,{jobs:reconstructionJobs.list(capture.id)})}
 if(/^\/api\/reconstruction\/jobs\/[^/]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,reconstructionJobs.get(url.pathname.split('/')[4]));
 if(/^\/api\/reconstruction\/jobs\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,reconstructionJobs.cancel(url.pathname.split('/')[4]));
 if(url.pathname==='/api/reconstruction/cuda-ref/worker'&&req.method==='GET')return json(res,200,await cudaReconstruction.capabilities({fresh:url.searchParams.get('fresh')==='1'}));
 if(url.pathname==='/api/reconstruction/cuda-ref/run'&&req.method==='POST')return json(res,202,cudaReconstruction.submit(await body(req)));
 if(url.pathname==='/api/reconstruction/cuda-ref/jobs'&&req.method==='GET'){const capture=item(url.searchParams.get('id'));return json(res,200,{jobs:cudaReconstruction.list(capture.id)})}
 if(/^\/api\/reconstruction\/cuda-ref\/jobs\/[^/]+$/.test(url.pathname)&&req.method==='GET')return json(res,200,cudaReconstruction.get(url.pathname.split('/')[5]));
 if(/^\/api\/reconstruction\/cuda-ref\/jobs\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST')return json(res,202,cudaReconstruction.cancel(url.pathname.split('/')[5]));
 if(url.pathname==='/api/lichtfeld'&&req.method==='GET')return json(res,200,{runs:trainedRuns(item(url.searchParams.get('id')))});
 if(url.pathname==='/api/lichtfeld/apple'&&req.method==='GET')return json(res,200,await appleTraining.capabilities());
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/apple-depth$/.test(url.pathname)&&req.method==='GET')return json(res,200,await appleTraining.depthCapabilities(url.pathname.split('/')[4]));
 if(url.pathname==='/api/lichtfeld/apple/jobs'&&req.method==='GET')return json(res,200,appleTraining.list(url.searchParams.get('runId')));
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/apple-train$/.test(url.pathname)&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Start local training from this Studio window'});
  return json(res,202,appleTraining.start(url.pathname.split('/')[4],await body(req,4096)));
 }
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+$/.test(url.pathname)&&req.method==='GET'){
  const job=appleTraining.get(url.pathname.split('/')[5]),artifact=url.searchParams.get('artifact');
  if(artifact){if(!['report','trainedPLY','checkpoint'].includes(artifact)||!job.artifacts?.[artifact])return json(res,404,{error:'No verified artifact with that name'});return sendFile(req,res,job.artifacts[artifact].path)}
  const budgetExhaustion=appleBudget.classifyAndRecord(job);
  return json(res,200,budgetExhaustion?{...job,budgetExhaustion}:job);
 }
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Cancel local training from this Studio window'});
  return json(res,202,appleTraining.cancel(url.pathname.split('/')[5]));
 }
 if(url.pathname==='/api/lichtfeld/apple/advertisement'&&req.method==='GET')return json(res,200,await appleAdvertisement.advertise());
 if(url.pathname==='/api/lichtfeld/apple/exhaustions'&&req.method==='GET')return json(res,200,{exhaustions:appleBudget.list()});
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/apple-resumable$/.test(url.pathname)&&req.method==='GET')return json(res,200,{jobs:appleResumeControls.resumable(url.pathname.split('/')[4])});
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+\/snapshots$/.test(url.pathname)&&req.method==='GET')return json(res,200,{snapshots:appleSnapshots.list(url.pathname.split('/')[5])});
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+\/snapshots\/latest$/.test(url.pathname)&&req.method==='GET'){const snap=appleSnapshots.latest(url.pathname.split('/')[5]);return json(res,snap?200:404,snap||{error:'No snapshot yet'})}
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+\/snapshot$/.test(url.pathname)&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Capture training snapshots from this Studio window'});
  return json(res,200,appleSnapshots.capture(url.pathname.split('/')[5]));
 }
 if(/^\/api\/lichtfeld\/apple\/jobs\/[^/]+\/resume-preview$/.test(url.pathname)&&req.method==='POST'){
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Preview experimental resume from this Studio window'});
  return json(res,200,await appleResumeControls.previewResume(url.pathname.split('/')[5],await body(req,4096)));
 }
 // Apple resume: GET .../resume-admission (read-only dry run) and POST .../resume {totalIterations} (4 KB cap).
 if(await handleAppleResumeRoute({req,res,url,body,json,appleTraining}))return;
 if(url.pathname==='/api/lichtfeld/local'&&req.method==='GET')return json(res,200,await localLichtfeld.capabilities());
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/(local-preview|local-open)$/.test(url.pathname)){
  const runId=url.pathname.split('/')[4],action=url.pathname.split('/')[5];
  if(action==='local-preview'&&req.method==='GET')return json(res,200,await localLichtfeld.describe(runId));
  if(req.method!=='POST')return json(res,405,{error:'Use POST for local rendering or opening the native viewer'});
  if(req.headers['sec-fetch-site']==='cross-site'||!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,403,{error:'Launch local rendering from this Studio window'});
  const spec=await body(req,4096);
  if(!spec||typeof spec!=='object'||Array.isArray(spec)||Object.keys(spec).some(k=>k!=='imageName'))return json(res,400,{error:'Select a recorded camera; filesystem paths and renderer arguments are not accepted'});
  if(action==='local-open')return json(res,200,await localLichtfeld.open(runId,spec));
  const abort=new AbortController(),cancel=()=>abort.abort();req.once('aborted',cancel);res.once('close',cancel);
  try{const frame=await localLichtfeld.render(runId,{...spec,signal:abort.signal});if(!res.destroyed)sendFile(req,res,frame.pngPath)}
  finally{req.off('aborted',cancel);res.off('close',cancel)}
  return;
 }
 if(url.pathname==='/splat-viewer/viewer_template.html'){
  const html=adaptViewerTemplate(fs.readFileSync(path.join(viewerRoot,'viewer_template.html'),'utf8'));
  res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-cache','Content-Length':Buffer.byteLength(html)});res.end(req.method==='HEAD'?undefined:html);return;
 }
 if(['/splat-viewer/index.js','/splat-viewer/index.css'].includes(url.pathname)){sendFile(req,res,path.join(viewerRoot,path.basename(url.pathname)));return}
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/(scene\.ply|viewer-settings)$/.test(url.pathname)){
  const {root,report,splat:ply}=history.validatedTraining(url.pathname.split('/')[4]);
  if(url.pathname.endsWith('/viewer-settings'))return json(res,200,viewerSettings(report.sourceDataset,{imageName:url.searchParams.get('camera')}));
  sendFile(req,res,safeStudyArtifact(root,'artifacts/'+ply.path));return;
 }
 if(/^\/api\/lichtfeld\/runs\/[^/]+\/artifact$/.test(url.pathname)){
  const id=url.pathname.split('/')[4],rel=url.searchParams.get('path');
  if(path.extname(rel||'').toLowerCase()==='.ply'){const {report}=history.validatedTraining(id);if(!report.artifacts.some(a=>'artifacts/'+a.path===rel))throw Error('PLY is not in the validated training report')}
  sendFile(req,res,safeStudyArtifact(trainedRunDir(id),rel));return;
 }
 if(url.pathname==='/reused/gaussian-ply.js'){sendFile(req,res,path.join(APP,'public','gaussian-ply.js'));return}
 if(url.pathname==='/api/depth'&&req.method==='GET')return json(res,200,{studies:previousDepthStudies(item(url.searchParams.get('id')))});
 if(url.pathname==='/api/depth/run'&&req.method==='POST'){
  if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'Wait for the current processing job to finish'});
  try{return json(res,202,startDepthStudy(await body(req)))}catch(error){if(!researchAckResponse(res,error))throw error;return}
 }
 if(url.pathname==='/api/slam-viewer/dataset'&&req.method==='POST'){
  if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'Wait for the current processing job to finish'});
  return json(res,202,startSlamViewerDataset(await body(req)));
 }
 if(url.pathname.startsWith('/api/slam/refine/')&&await slamRefine.handle(req,res,url,{json,body,busy:()=>preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing')}))return;
 if(url.pathname==='/api/depth/ground/run'&&req.method==='POST'){
  if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'Wait for the current processing job to finish'});
  try{return json(res,202,startDepthGround(await body(req)))}catch(error){if(!researchAckResponse(res,error))throw error;return}
 }
 if(/^\/api\/depth\/ground\/studies\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST'){
  const id=url.pathname.split('/')[5],controller=groundControllers.get(id);if(!controller)return json(res,409,{error:'This grounding is not processing'});controller.abort();return json(res,202,{id,state:'cancelling'});
 }
 if(url.pathname==='/api/ros2/summary'&&req.method==='GET'){const capture=item(url.searchParams.get('id'));if(capture.kind!=='mcap')return json(res,200,{ros2:false});return json(res,200,{ros2:true,...await ros2Cache.summary(capture)})}
 if(url.pathname==='/api/ros2/odometry-pose'&&req.method==='POST')return json(res,200,await ros2OdometryPose(await body(req)));
 if(url.pathname==='/api/slam/rgbd-odometry'&&req.method==='GET'){const python=process.env.SPLAT_STUDIO_SLAM_REFINE_PYTHON||RGBD_PYTHON;return json(res,200,{label:RGBD_POSE_LABEL,topic:RGBD_POSE_TOPIC,python,runtimeReady:fs.existsSync(python)&&fs.existsSync(path.join(ROOT,'tools','rgbd_odometry.py'))})}
 if(url.pathname==='/api/slam/rgbd-odometry/run'&&req.method==='POST'){
  if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'Wait for the current processing job to finish'});
  return json(res,202,startRgbdOdometry(await body(req)));
 }
 if(/^\/api\/slam\/rgbd-odometry\/[a-f0-9-]{36}\/cancel$/.test(url.pathname)&&req.method==='POST'){
  const id=url.pathname.split('/')[4],controller=rgbdControllers.get(id);if(!controller)return json(res,409,{error:'This RGB-D odometry run is not processing'});controller.abort();return json(res,202,{id,state:'cancelling'});
 }
 if(/^\/api\/depth\/studies\/[^/]+\/cancel$/.test(url.pathname)&&req.method==='POST'){
  const id=url.pathname.split('/')[4],controller=depthControllers.get(id);if(!controller)return json(res,409,{error:'This depth study is not processing'});controller.abort();return json(res,202,{id,state:'cancelling'});
 }
 if(/^\/api\/depth\/studies\/[^/]+\/artifact$/.test(url.pathname)){
  sendFile(req,res,safeStudyArtifact(depthStudyDir(url.pathname.split('/')[4]),url.searchParams.get('path')));return;
 }
 if(url.pathname==='/api/reconstruction/prepare'&&req.method==='POST'){
  const spec=await body(req),capture=item(spec.id);if(!['mcap','bag'].includes(capture.kind))throw Error('Choose an MCAP or rosbag recording');
  const recovery=cachedRecovery(capture.id,spec.topic);if(!recovery)throw Error('No current COLMAP recovery for this camera topic');
  const id=randomUUID(),outDir=path.join(WORK,'reconstruction',id),stat=fs.statSync(capture.path);
  return json(res,201,prepareRecoveredDataset({recoveryDir:path.dirname(recovery.result.out),outDir,mode:spec.mode,
   source:{id:capture.id,name:capture.name,topic:spec.topic,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:fileSignature(capture.path),recoveryId:recovery.id}}));
 }
 if(url.pathname==='/api/segmentation/models'&&req.method==='GET')return json(res,200,segmentationModels.list());
 if(url.pathname==='/api/segmentation/models/probe'&&req.method==='POST'){
  const {id}=await body(req);return json(res,200,{model:await segmentationModels.probe(id)});
 }
 if(url.pathname==='/api/segmentation/models/upload'&&req.method==='POST'){
  // Raw file bytes, not a caller-supplied filesystem path or multipart parser.
  const origin=req.headers.origin;
  if(origin&&origin!==`http://${req.headers.host}`)return json(res,403,{error:'Upload models from this Studio window'});
  return json(res,201,await segmentationModels.upload(req,{name:url.searchParams.get('name'),contentLength:req.headers['content-length']}));
 }
 if(url.pathname==='/api/upload'&&req.method==='POST'){
  const name=path.basename(url.searchParams.get('name')||'capture.mcap'),ext=path.extname(name).toLowerCase();if(!['.mcap','.bag','.mp4','.mov','.m4v','.webm','.mkv','.srt'].includes(ext))throw Error('Choose MCAP, rosbag, video, or SRT');
  const length=req.headers['content-length'];if(length!=null&&(!/^\d+$/.test(length)||!Number.isSafeInteger(Number(length))||Number(length)<1||Number(length)>8*1024**3))throw Error('Recording must be non-empty and at most 8 GB');
  const controller=new AbortController(),cancel=()=>{if(!res.writableEnded)controller.abort(new DOMException('Import cancelled','AbortError'))};req.once('aborted',cancel);res.once('close',cancel);
  const id=randomUUID(),dir=path.join(WORK,'inputs',id);fs.mkdirSync(dir,{recursive:true,mode:0o700});const full=path.join(dir,name);let bytes=0;
  const limit=new Transform({transform(chunk,enc,done){bytes+=chunk.length;if(bytes>8*1024**3)return done(Error('File exceeds 8 GB'));done(null,chunk)}});
  try{await pipeline(req,limit,fs.createWriteStream(full,{flags:'wx',mode:0o600}),{signal:controller.signal});if(!bytes)throw Error('Empty file');if(length!=null&&bytes!==Number(length))throw Error('Upload was incomplete');if(ext==='.mcap')await describeRecording(full);controller.signal.throwIfAborted()}
  catch(e){if(fs.existsSync(full))fs.unlinkSync(full);try{fs.rmdirSync(dir)}catch{}throw e}
  finally{req.removeListener('aborted',cancel);res.removeListener('close',cancel)}
  if(catalogKind(full)==='video'){
   const ingest=await ingestVideoToMcap({videoPath:full,name});
   const vrec={id,name,path:ingest.path,kind:'mcap',fileSignature:fileSignature(ingest.path),source:`Local import · video ${ingest.frames}f@${ingest.fps}fps`,sourceVideo:full,thumbnail:ingest.thumbnail};
   catalog.set(id,vrec);save();return json(res,200,publicItem(vrec));
  }
  const result={id,name,path:full,kind:catalogKind(full),fileSignature:fileSignature(full),source:'Local import'};catalog.set(id,result);save();return json(res,200,publicItem(result));
 }
 if(url.pathname==='/api/weave'&&req.method==='POST'){if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'An assembly is already processing'});return json(res,202,await startJob(await body(req)))}
 if(url.pathname==='/api/recover-pose'&&req.method==='GET')return json(res,200,{job:cachedRecovery(url.searchParams.get('id'),url.searchParams.get('topic'))});
 if(url.pathname==='/api/recover-pose'&&req.method==='POST'){if(preparationJobs.busy||[...jobs.values()].some(j=>j.state==='processing'))return json(res,409,{error:'Wait for the current job to finish'});return json(res,202,await startRecovery(await body(req)))}
 if(url.pathname.startsWith('/api/jobs/')){let job=jobs.get(url.pathname.split('/').at(-1));if(job?.kind==='depth'&&job.state==='done'){job=history.readDepthStudy(job.id,item(job.provenance?.captureId))||{...job,state:'failed',error:'Capture changed since this depth study',report:undefined,comparison:undefined}}return json(res,job?200:404,job||{error:'Unknown job'})}
 if(url.pathname.startsWith('/api/'))return json(res,404,{error:'No such API'});
 const rel=decodeURIComponent(url.pathname==='/'?'index.html':url.pathname.slice(1));const full=path.resolve(ROOT,rel);
 if(!full.startsWith(ROOT+path.sep)||rel.startsWith('workspace/')||rel.includes('/.')||rel.startsWith('.')||!fs.existsSync(full)||!fs.statSync(full).isFile())return json(res,404,{error:'File not found'});
 sendFile(req,res,full);
 }catch(error){const status=error.status??error.statusCode;if(!res.headersSent)json(res,Number.isInteger(status)&&status>=400&&status<600?status:400,sourceErrorPayload(error));else res.destroy()}}
const server=http.createServer((req,res)=>{lifecycle.track(handleRequest(req,res))});
const lifecycle=createServerLifecycle({server,depthControllers,depthTasks,managedJobs:[reconstructionJobs.managedGroup,preparationJobs.managedGroup,cudaReconstruction.managedGroup,segmentationFrames.managedGroup,modelNodeJobs.managedGroup,annotationJobs.managedGroup],onStopping:()=>{captureImports.cancelAll();for(const c of slamRefine.controllers.values())c.abort();lifecycle.track(localLichtfeld.dispose());lifecycle.track(appleTraining.dispose());reconstructionJobs.stopAccepting();preparationJobs.stopAccepting();cudaReconstruction.stopAccepting();segmentationFrames.stopAccepting();modelNodeJobs.stopAccepting();annotationJobs.stopAccepting()}});
lifecycle.install();
reconstructionJobs.reconcileInterrupted();
server.listen(PORT,'127.0.0.1',()=>console.log(`Studio review + feed weave: http://127.0.0.1:${PORT}`));
