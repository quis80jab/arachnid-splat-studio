// Opt-in adapter integration test on a real capture. The deliberately untrained
// identity ONNX fixture stays in this isolated test directory, not the registry.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {createModelNodeService} from '../model-node-service.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const out=fs.mkdtempSync(path.join(root,'workspace','onnx-node-check-'));
const weights=path.join(out,'untrained-identity-fixture.onnx');
const python=path.join(os.homedir(),'.venvs/crackseg/bin/python');
execFileSync(python,['-c',`import onnx,sys
from onnx import helper,TensorProto
x=helper.make_tensor_value_info('rgb',TensorProto.FLOAT,[1,3,192,256])
y=helper.make_tensor_value_info('image',TensorProto.FLOAT,[1,3,192,256])
graph=helper.make_graph([helper.make_node('Identity',['rgb'],['image'])],'UNTRAINED_ADAPTER_TEST',[x],[y])
model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',18)]);model.ir_version=9
onnx.checker.check_model(model);onnx.save(model,sys.argv[1])`,weights]);
const capture=new Map(JSON.parse(fs.readFileSync(path.join(root,'workspace/catalog.json'),'utf8'))).get('ipad-tank-may27');
const captures=new Map([[capture.id,capture]]);
const service=createModelNodeService({workRoot:out,getCapture:id=>{if(!captures.has(id))throw Error('Unexpected capture '+id);return captures.get(id)},
 models:{resolveFile:id=>({id,path:weights,name:'UNTRAINED adapter test',bytes:fs.statSync(weights).size,mtime:fs.statSync(weights).mtimeMs})},
 registerOutput:output=>{captures.set(output.id,output);return {...output,url:'/test-only'}}});
let job=service.submit({captureId:capture.id,topic:'/d455/color',adapter:'onnx',modelId:'test/identity.onnx',output:'overlay',outputTopic:'/nn/test/identity',confidence:.25,imgsz:256,stride:1,maxFrames:1,startSec:0,durationSec:0,device:'cpu',
 onnx:{task:'image',layout:'NCHW',outputLayout:'NCHW',scale:1/255,mean:[0,0,0],std:[1,1,1],inputName:'rgb',outputName:'image'}});
await service.managedGroup.tasks.get(job.id);job=service.get(job.id);
if(job.state!=='done'||!job.result.verified.payloadHashes)throw Error(job.error||'Unverified ONNX result');
fs.writeFileSync(path.join(out,'verification.json'),JSON.stringify({fixture:'Untrained identity network; adapter verification only',...job},null,2));
console.log(JSON.stringify({verified:true,adapter:job.report.model.framework,frames:job.result.frameCount,device:job.report.model.device,report:path.join(out,'verification.json')}));
