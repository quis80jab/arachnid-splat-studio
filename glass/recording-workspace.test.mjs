import test from 'node:test';
import assert from 'node:assert/strict';
import {classifyTopics,requestJson} from './recording-workspace.js';

test('topics are grouped into RGB, depth, thermal and pose feeds for the workspace sections',()=>{
  const schemas=new Map([[1,{name:'sensor_msgs/msg/Image'}],[2,{name:'geometry_msgs/msg/PoseStamped'}],[3,{name:'sensor_msgs/msg/CameraInfo'}],[4,{name:'arachnid.sensor.ThermalImage'}]]);
  const channels=new Map([[1,{topic:'/camera/color/image_raw',schemaId:1}],[2,{topic:'/camera/depth/image_rect_raw',schemaId:1}],[3,{topic:'/arkit/pose',schemaId:2}],[4,{topic:'/camera/color/camera_info',schemaId:3}],[5,{topic:'/thermal/image',schemaId:4}],[6,{topic:'/empty/color',schemaId:1}]]);
  const chanTimeline=new Map([[1,[{}]],[2,[{}]],[3,[{}]],[4,[{}]],[5,[{}]],[6,[]]]);
  const t=classifyTopics({channels,schemas,chanTimeline});
  assert.deepEqual(t.rgb.map(r=>r.topic),['/camera/color/image_raw']);
  assert.deepEqual(t.depth.map(r=>r.topic),['/camera/depth/image_rect_raw']);
  assert.deepEqual(t.thermal.map(r=>r.topic),['/thermal/image']);
  assert.deepEqual(t.pose.map(r=>r.topic),['/arkit/pose']);
  assert.deepEqual(classifyTopics(null),{depth:[],rgb:[],thermal:[],pose:[]});
});

test('a gateway 403 becomes a clear error naming the method and endpoint, not a JSON parse failure',async t=>{
  const original=globalThis.fetch;t.after(()=>{globalThis.fetch=original});
  globalThis.fetch=async()=>({ok:false,status:403,statusText:'Forbidden',text:async()=>'<html>Forbidden</html>'});
  await assert.rejects(requestJson('/api/model-nodes/run-on-max',{method:'POST'}),e=>/POST \/api\/model-nodes\/run-on-max → HTTP 403 · forbidden by the gateway/.test(e.message)&&e.status===403);
  globalThis.fetch=async()=>({ok:true,status:200,text:async()=>'{"models":[]}'});
  assert.deepEqual(await requestJson('/api/depth/models'),{models:[]});
});
