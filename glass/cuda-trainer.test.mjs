import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  createCudaTrainer,cudaTrainerConfigFromEnv,DEFAULTS,STRATEGIES,
  remotePaths,sshInvocation,scpInvocation,buildProbeCommand,buildWrapperScript,
  buildLaunchCommand,buildPollCommand,buildLogCommand,buildMkdirCommand,buildKillCommand,
  parseVersion,parseGpu,parseWmic,parseProgressLine,scanProgress,parseFinalMetrics,verifyOutputs,
} from './cuda-trainer.mjs';

const tmp=()=>fs.mkdtempSync(path.join(os.tmpdir(),'cuda-test-'));
function datasetFixture(){
  const d=tmp();
  fs.mkdirSync(path.join(d,'images'));fs.mkdirSync(path.join(d,'sparse','0'),{recursive:true});
  fs.writeFileSync(path.join(d,'images','a.jpg'),'x');
  fs.writeFileSync(path.join(d,'sparse','0','cameras.bin'),'x');
  return d;
}
const VERSION_OUT='Crash diagnostics: C:\\Users\\VFL\\AppData\\Local\\Temp\\lichtfeld-studio-crash-7668.log\nLichtFeld Studio v0.5.3-269-g02f40876 (02f40876)\n';
const GPU_OUT='NVIDIA GeForce RTX 2080, 0, 135, 8192\n';
const LOG_OUT='Loading dataset\nTraining [====>   ] 43% | iter 3010/7000 | Loss 0.0421 | Splats 240113\nTraining completed successfully\nFinal splats: 240113\n';

// A scripted transport: routes ssh/scp calls by content, records every call, and
// writes fake output artifacts when the download scp is issued.
function scripted(overrides={}){
  const calls=[];let polls=0;
  async function run(cmd,args,opts={}){
    const rc=args[args.length-1];
    calls.push({cmd,rc,args,opts});
    if(cmd==='scp'){
      const dest=args[args.length-1],src=args[args.length-2];
      if(String(src).includes(':')){ // download
        const out=path.join(dest,'out');fs.mkdirSync(out,{recursive:true});
        fs.writeFileSync(path.join(out,'splat_7000.ply'),'ply-bytes');
        if(overrides.metrics!==false)fs.writeFileSync(path.join(out,'metrics.csv'),'iteration,psnr,ssim,time_per_image,num_gaussians\n7000,28.5,0.83,0.01,240113\n');
        if(overrides.project!==false)fs.writeFileSync(path.join(out,'project.licht'),'licht');
      }
      return {code:0,stdout:'',stderr:'',timedOut:false};
    }
    if(rc.includes('--version'))return {code:0,stdout:VERSION_OUT+(overrides.gpu??GPU_OUT),stderr:'',timedOut:false};
    if(rc.startsWith('if not exist'))return {code:0,stdout:'',stderr:'',timedOut:false};
    if(rc.startsWith('wmic'))return overrides.launch??{code:0,stdout:'\n\tProcessId = 4300;\n\tReturnValue = 0;\n',stderr:'',timedOut:false};
    if(rc.includes('exit.code')){polls++;return {code:0,stdout:polls<2?'__RUNNING__\r\n':(overrides.exit??'0')+'\r\n',stderr:'',timedOut:false}}
    if(rc.includes('train.log'))return {code:0,stdout:LOG_OUT,stderr:'',timedOut:false};
    if(rc.startsWith('rmdir')||rc.startsWith('taskkill'))return {code:0,stdout:'',stderr:'',timedOut:false};
    return {code:0,stdout:'',stderr:'',timedOut:false};
  }
  return {run,calls,sleep:async()=>{}};
}

test('remotePaths builds win + forward-slash paths and rejects bad ids',()=>{
  const r=remotePaths(DEFAULTS,'abc-1');
  assert.equal(r.dir,'Q:\\lfs-ref\\studio-runs\\abc-1');
  assert.equal(r.datasetDir,'Q:\\lfs-ref\\studio-runs\\abc-1\\dataset');
  assert.equal(r.datasetFwd,'Q:/lfs-ref/studio-runs/abc-1/dataset');
  assert.throws(()=>remotePaths(DEFAULTS,'../evil'),/Invalid run id/);
  assert.throws(()=>remotePaths(DEFAULTS,'a b'),/Invalid run id/);
});

test('ssh/scp invocations carry the ssh options, host and command',()=>{
  const s=sshInvocation(DEFAULTS,'echo hi');
  assert.equal(s.cmd,'ssh');
  assert.equal(s.args.at(-1),'echo hi');
  assert.equal(s.args.at(-2),'scanstation2');
  assert.ok(s.args.includes('BatchMode=yes'));
  const c=scpInvocation(DEFAULTS,{recursive:true,src:'/a',dest:'scanstation2:Q:/b'});
  assert.equal(c.cmd,'scp');
  assert.ok(c.args.includes('-r'));
  assert.deepEqual(c.args.slice(-2),['/a','scanstation2:Q:/b']);
});

test('buildProbeCommand sets PATH, versions the pinned binary and queries the GPU',()=>{
  const cmd=buildProbeCommand(DEFAULTS);
  assert.match(cmd,/set "PATH=/);
  assert.match(cmd,/Q:\\lfs-ref\\build\\LichtFeld-Studio\.exe" --version/);
  assert.match(cmd,/nvidia-smi --query-gpu=name,utilization\.gpu/);
});

test('buildWrapperScript emits a CRLF cmd wrapper with the exact CLI and exit sentinel',()=>{
  const w=buildWrapperScript(DEFAULTS,{runId:'r1',iterations:7000,strategy:'mrnf',eval:true});
  assert.ok(w.includes('\r\n'),'uses CRLF');
  assert.match(w,/^@echo off/);
  assert.match(w,/-d "Q:\\lfs-ref\\studio-runs\\r1\\dataset" --images images --headless --eval -i 7000 --strategy mrnf -o "Q:\\lfs-ref\\studio-runs\\r1\\out"/);
  assert.match(w,/> "Q:\\lfs-ref\\studio-runs\\r1\\train\.log" 2>&1/);
  assert.match(w,/echo %ERRORLEVEL% > "Q:\\lfs-ref\\studio-runs\\r1\\exit\.code"/);
  assert.throws(()=>buildWrapperScript(DEFAULTS,{runId:'r1',iterations:7000,strategy:'bogus'}),/strategy must be/);
  assert.throws(()=>buildWrapperScript(DEFAULTS,{runId:'r1',iterations:0,strategy:'mrnf'}),/iterations must be/);
  assert.throws(()=>buildWrapperScript(DEFAULTS,{runId:'r1',iterations:10,strategy:'mrnf',extraArgs:['; rm -rf']}),/Unsafe extra/);
});

test('launch/poll/log/kill commands use wmic, the sentinel and taskkill',()=>{
  assert.match(buildLaunchCommand(DEFAULTS,'r1'),/^wmic process call create "cmd \/c Q:\\lfs-ref\\studio-runs\\r1\\run\.cmd"$/);
  assert.match(buildPollCommand(DEFAULTS,'r1'),/exit\.code".*__RUNNING__/);
  assert.match(buildLogCommand(DEFAULTS,'r1'),/type "Q:\\lfs-ref\\studio-runs\\r1\\train\.log"/);
  assert.match(buildMkdirCommand(DEFAULTS,'r1'),/if not exist "Q:\\lfs-ref\\studio-runs\\r1" mkdir/);
  assert.match(buildKillCommand(4300),/taskkill \/PID 4300 \/T \/F/);
});

test('parseVersion ignores the crash-diagnostics line and reads version + commit',()=>{
  assert.deepEqual(parseVersion(VERSION_OUT),{version:'v0.5.3-269-g02f40876',sourceCommit:'02f40876'});
  assert.equal(parseVersion('nothing here'),null);
});

test('parseGpu reads the nvidia-smi csv row',()=>{
  assert.deepEqual(parseGpu(GPU_OUT),{name:'NVIDIA GeForce RTX 2080',utilizationPct:0,memoryUsedMiB:135,memoryTotalMiB:8192});
  assert.equal(parseGpu('garbage'),null);
});

test('parseWmic reads ProcessId and ReturnValue',()=>{
  assert.deepEqual(parseWmic('\n\tProcessId = 4300;\n\tReturnValue = 0;\n'),{pid:4300,returnValue:0});
  assert.deepEqual(parseWmic('ReturnValue = 8;'),{pid:null,returnValue:8});
});

test('progress parsing reads percent/iter/loss/splats and completion',()=>{
  const p=parseProgressLine('Training [====>  ] 43% | iter 3010/7000 | Loss 0.0421 | Splats 240113');
  assert.equal(p.percent,43);assert.equal(p.iteration,3010);assert.equal(p.total,7000);
  assert.equal(p.loss,0.0421);assert.equal(p.splats,240113);
  const s=scanProgress(LOG_OUT);
  assert.equal(s.done,true);assert.equal(s.finalSplats,240113);assert.equal(s.latest.iteration,3010);
  assert.equal(parseProgressLine('unrelated line'),null);
});

test('parseFinalMetrics returns header + last row',()=>{
  const m=parseFinalMetrics('iteration,psnr,ssim,time_per_image,num_gaussians\n1000,20,0.5,0.02,100\n7000,28.5,0.83,0.01,240113\n');
  assert.deepEqual(m.header,['iteration','psnr','ssim','time_per_image','num_gaussians']);
  assert.equal(m.row.iteration,7000);assert.equal(m.row.psnr,28.5);assert.equal(m.row.num_gaussians,240113);
  assert.equal(parseFinalMetrics('only-header'),null);
});

test('verifyOutputs requires a non-empty ply, metrics and project',()=>{
  const d=tmp();
  assert.throws(()=>verifyOutputs(d),/No non-empty trained \.ply/);
  fs.writeFileSync(path.join(d,'splat_7000.ply'),'body');
  assert.throws(()=>verifyOutputs(d),/metrics\.csv is missing/);
  fs.writeFileSync(path.join(d,'metrics.csv'),'h\n1');
  assert.throws(()=>verifyOutputs(d),/project\.licht is missing/);
  fs.writeFileSync(path.join(d,'project.licht'),'p');
  const v=verifyOutputs(d);
  assert.ok(v.ply.endsWith('splat_7000.ply'));assert.equal(v.plyBytes,4);
  assert.ok(v.metricsCsv&&v.projectLicht);
  // empty ply is rejected
  const e=tmp();fs.writeFileSync(path.join(e,'x.ply'),'');
  assert.throws(()=>verifyOutputs(e),/No non-empty trained \.ply/);
  // metrics can be made optional
  const o=tmp();fs.writeFileSync(path.join(o,'x.ply'),'b');
  assert.doesNotThrow(()=>verifyOutputs(o,{requireMetrics:false,requireProject:false}));
});

test('probe reports available with version + gpu',async()=>{
  const t=createCudaTrainer(scripted());
  const cap=await t.probe();
  assert.equal(cap.available,true);
  assert.equal(cap.version,'v0.5.3-269-g02f40876');
  assert.equal(cap.sourceCommit,'02f40876');
  assert.equal(cap.gpu.name,'NVIDIA GeForce RTX 2080');
  assert.match(cap.label,/RTX 2080 · scanstation2/);
});

test('probe reports unreachable on ssh exit 255',async()=>{
  const t=createCudaTrainer({run:async()=>({code:255,stdout:'',stderr:'ssh: connect to host',timedOut:false}),sleep:async()=>{}});
  const cap=await t.probe();
  assert.equal(cap.available,false);
  assert.match(cap.reason,/unreachable over SSH/);
});

test('probe reports unavailable when the binary prints no version',async()=>{
  const t=createCudaTrainer({run:async()=>({code:0,stdout:'some other tool',stderr:'',timedOut:false}),sleep:async()=>{}});
  const cap=await t.probe();
  assert.equal(cap.available,false);
  assert.match(cap.reason,/did not report a LichtFeld Studio version/);
});

test('train uploads, launches, polls, downloads and verifies a real result',async()=>{
  const s=scripted();const t=createCudaTrainer(s);
  const dataset=datasetFixture(),outDir=tmp();
  const states=[];
  const res=await t.train({runId:'job1',datasetDir:dataset,outDir,iterations:7000,strategy:'mrnf',onProgress:p=>states.push(p.state)});
  assert.equal(res.ok,true);
  assert.ok(res.ply.endsWith('splat_7000.ply'));
  assert.equal(res.finalSplats,240113);
  assert.equal(res.metrics.row.num_gaussians,240113);
  assert.equal(res.version,'v0.5.3-269-g02f40876');
  assert.equal(res.strategy,'mrnf');
  // lifecycle states in order, ending completed
  for(const st of ['preflight','uploading','training','collecting','verifying','completed'])assert.ok(states.includes(st),`missing state ${st}`);
  assert.equal(states.at(-1),'completed');
  // an upload scp and a download scp both happened
  const scps=s.calls.filter(c=>c.cmd==='scp');
  assert.ok(scps.some(c=>c.args.at(-1).includes(':')),'dataset upload');
  assert.ok(scps.some(c=>c.args.at(-2).includes(':')),'output download');
  // detached launch used wmic
  assert.ok(s.calls.some(c=>c.rc?.startsWith('wmic')));
});

test('train refuses when the GPU is busy (never disrupts the console)',async()=>{
  const t=createCudaTrainer(scripted({gpu:'NVIDIA GeForce RTX 2080, 91, 5000, 8192\n'}));
  const dataset=datasetFixture(),outDir=tmp();
  await assert.rejects(()=>t.train({runId:'busy1',datasetDir:dataset,outDir,iterations:100,strategy:'mrnf'}),/GPU is busy/);
});

test('train fails honestly on a non-zero trainer exit code',async()=>{
  const t=createCudaTrainer(scripted({exit:'1'}));
  const dataset=datasetFixture(),outDir=tmp();
  await assert.rejects(()=>t.train({runId:'fail1',datasetDir:dataset,outDir,iterations:100,strategy:'mrnf'}),/exited with code 1/);
});

test('train fails when the trainer never launches',async()=>{
  const t=createCudaTrainer(scripted({launch:{code:0,stdout:'ReturnValue = 8;',stderr:'',timedOut:false}}));
  const dataset=datasetFixture(),outDir=tmp();
  await assert.rejects(()=>t.train({runId:'nolaunch1',datasetDir:dataset,outDir,iterations:100,strategy:'mrnf'}),/did not launch/);
});

test('train validates the dataset shape and options',async()=>{
  const t=createCudaTrainer(scripted());
  await assert.rejects(()=>t.train({runId:'x',datasetDir:'/no/such',outDir:tmp(),iterations:100,strategy:'mrnf'}),/existing absolute path/);
  const empty=tmp();
  await assert.rejects(()=>t.train({runId:'x',datasetDir:empty,outDir:tmp(),iterations:100,strategy:'mrnf'}),/images\/ and sparse\//);
  await assert.rejects(()=>t.train({runId:'x',datasetDir:datasetFixture(),outDir:tmp(),iterations:100,strategy:'nope'}),/strategy must be/);
});

test('train stops when the caller aborts',async()=>{
  const t=createCudaTrainer(scripted());
  const ac=new AbortController();ac.abort();
  await assert.rejects(()=>t.train({runId:'ab1',datasetDir:datasetFixture(),outDir:tmp(),iterations:100,strategy:'mrnf',signal:ac.signal}),/cancelled/);
});

test('cudaTrainerConfigFromEnv overrides host/binary/paths',()=>{
  const cfg=cudaTrainerConfigFromEnv({STUDIO_CUDA_HOST:'other',STUDIO_CUDA_BINARY:'X:\\lfs.exe',STUDIO_CUDA_GPU_BUSY_PCT:'75'});
  assert.equal(cfg.host,'other');
  assert.equal(cfg.binary,'X:\\lfs.exe');
  assert.equal(cfg.gpuBusyPercent,75);
  assert.deepEqual(cfg.sshOptions,DEFAULTS.sshOptions);
});

test('STRATEGIES are the three supported by the reference binary',()=>{
  assert.deepEqual(STRATEGIES,['mcmc','mrnf','igs+']);
});

// Guarded integration: really SSH to scanstation2 and run --version. Skips when
// the host is unreachable. Never runs a full training.
test('integration: scanstation2 reference binary reports its version',async t=>{
  if(process.env.STUDIO_CUDA_SKIP_INTEGRATION==='1'){t.skip('integration disabled');return}
  const trainer=createCudaTrainer(cudaTrainerConfigFromEnv());
  const cap=await trainer.probe();
  if(!cap.available){t.skip('scanstation2 unreachable: '+cap.reason);return}
  assert.match(cap.version,/^v0\.5\.3-/);
  assert.equal(cap.sourceCommit.length>=6,true);
  assert.ok(cap.gpu,'nvidia-smi returned a GPU row');
});
