import {createHash} from 'node:crypto';
import {openRecording} from './weave.mjs';
import {readBagIndex,readBagMessage} from './bag-review.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import path from 'node:path';
import {pathToFileURL as toUrl} from 'node:url';
import {APP as ROS_APP} from './weave.mjs';
// ROS1-encoded topics (e.g. video imports stored as sensor_msgs/CompressedImage) use the app's rosbag decoders.
const ros = await import(toUrl(path.join(ROS_APP, 'lib/rosbag.mjs')).href);
import {captureImageFamily, decodeCapturePayload} from './capture-image-decode.mjs';
export function decodeRecoveryPayload(schemaName, messageEncoding, data, schemaRecord = null) {
  // ROS 2 CDR (sensor_msgs/msg/*) goes through the shared capture decoder.
  if (captureImageFamily(schemaRecord || {name: schemaName}, messageEncoding) === 'ros2') return decodeCapturePayload(schemaRecord || {name: schemaName}, messageEncoding, data);
  if (messageEncoding !== 'ros1') return decodeArachnidPayload(schemaName, messageEncoding, data);
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength), schema = (schemaName || '').replace('/msg/', '/');
  if (schema === 'sensor_msgs/CompressedImage') {
    const c = ros.decodeRosCompressedImage(bytes);
    return {encoding: /png/i.test(c.format) ? 'png' : 'jpeg', data: c.data};
  }
  if (schema === 'sensor_msgs/Image') { const i = ros.decodeRosImage(bytes); return {width: i.width, height: i.height, encoding: i.encoding, step: i.step, data: i.data}; }
  if (schema === 'sensor_msgs/CameraInfo') { const k = ros.decodeRosCameraInfo(bytes); return k; }
  throw Error(`Unsupported ROS1 message type for recovery: ${schemaName}`);
}
import {readImageDimensions} from './depth-pipeline.mjs';

export function recoveryImage(decoded){
  if(!decoded?.data)throw Error('Choose a color image topic');
  const original=typeof decoded.data==='string'?Buffer.from(decoded.data,'base64'):Buffer.from(decoded.data);
  const sourceColorPayloadSha256=createHash('sha256').update(original).digest('hex');
  let {width,height}=decoded;
  if(/^(jpeg|jpg|png)$/i.test(decoded.encoding||'')){
    const dimensions=readImageDimensions(original);
    if((width&&width!==dimensions.width)||(height&&height!==dimensions.height))throw Error('Compressed image dimensions disagree with the message');
    ({width,height}=dimensions);
    if(width*height>32e6)throw Error('Recovery image exceeds 32 megapixels');
    return {width,height,sourceColorPayloadSha256,input:original,args:['-f','image2pipe','-i','pipe:0']};
  }
  const format={bgr8:['bgr24',3],rgb8:['rgb24',3],bgra8:['bgra',4],rgba8:['rgba',4],mono8:['gray',1]}[decoded.encoding];
  if(!format)throw Error('Choose a color image topic; unsupported encoding: '+decoded.encoding);
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width*height>32e6)throw Error('Invalid recovery image dimensions');
  const row=width*format[1],step=decoded.step||row;
  if(!Number.isInteger(step)||step<row||original.length<step*(height-1)+row)throw Error('Incomplete color image or invalid row stride');
  const input=step===row?original.subarray(0,row*height):Buffer.concat(Array.from({length:height},(_,y)=>original.subarray(y*step,y*step+row)));
  return {width,height,sourceColorPayloadSha256,input,channels:format[1],args:['-f','rawvideo','-pixel_format',format[0],'-video_size',`${width}x${height}`,'-i','pipe:0']};
}

// Pose-like streams a failed COLMAP run could fall back to (existing-pose
// preparation). A single static transform is calibration, not a track.
const POSE_SCHEMA=/^(?:geometry_msgs\/(?:msg\/)?Pose(?:WithCovariance)?Stamped|nav_msgs\/(?:msg\/)?Odometry|arachnid\.geometry\.PoseStamped)$/;
// Bags have one recorded message clock. The derived MCAP's publish time uses
// that clock explicitly; it is not evidence of a second timestamp in the bag.
export async function openRecoverySource({file,kind,topic,signal}){
  signal?.throwIfAborted();
  if(kind==='bag'){
    const index=await readBagIndex(file),channel=index.channels.find(c=>c.topic===topic);
    if(!channel)throw Error('Color topic is missing');
    const type=index.schemas.find(s=>s.id===channel.schemaId)?.name;
    if(!/^sensor_msgs\/(?:Compressed)?Image$/.test(type||''))throw Error('Choose a color image topic');
    const timeline=new Map(index.timelines).get(channel.id)||[];
    // RealSense bags record the color calibration beside the stream
    // (.../Color_0/image/data -> .../Color_0/info/camera_info).
    const infoTopics=new Set([topic.replace(/\/image\/data$/,'/info/camera_info'),topic.replace(/\/image(?:_raw)?$/,'/camera_info'),topic+'/camera_info']);
    const info=index.channels.find(c=>c.topic!==topic&&infoTopics.has(c.topic)&&index.schemas.find(s=>s.id===c.schemaId)?.name==='sensor_msgs/CameraInfo');
    let camera=null;
    if(info&&(new Map(index.timelines).get(info.id)||[]).length){
      const d=(await readBagMessage(file,info.id,0)).decoded;
      if([d.width,d.height,d.fx,d.fy,d.cx,d.cy].every(Number.isFinite)&&d.fx>0&&d.fy>0)
        camera={width:d.width,height:d.height,fx:d.fx,fy:d.fy,cx:d.cx,cy:d.cy,distortion_model:d.distortion_model||'unknown',D:Array.isArray(d.D)?d.D:null,topic:info.topic};
    }
    // A geometry_msgs/Transform TRACK (the iPad's Pose_0) is a pose source too: readPoseTrack reads it
    // through the shared bag→MCAP conversion. Single static tfs never reach 8 messages.
    const timelines=new Map(index.timelines),poseTopics=index.channels.filter(c=>(POSE_SCHEMA.test(index.schemas.find(s=>s.id===c.schemaId)?.name||'')||/^geometry_msgs\/(?:msg\/)?Transform$/.test(index.schemas.find(s=>s.id===c.schemaId)?.name||''))&&(timelines.get(c.id)||[]).length>=8).map(c=>c.topic);
    return {count:timeline.length,camera,poseTopics,close:async()=>{},async *selected(ordinals){
      for(const ordinal of ordinals){
        signal?.throwIfAborted();
        const message=await readBagMessage(file,channel.id,ordinal);
        yield {decoded:message.decoded,sourceOrdinal:ordinal,logTime:message.timeNs,publishTime:message.timeNs,sequence:ordinal};
      }
    }};
  }
  if(kind!=='mcap')throw Error('Choose an MCAP or rosbag recording');
  const recording=await openRecording(file);
  try{
    const {reader}=recording,channel=[...reader.channelsById.values()].find(c=>c.topic===topic);
    if(!channel)throw Error('Color topic is missing');
    // A topic without an /image suffix must not match itself as its own calibration.
    const info=[...reader.channelsById.values()].find(c=>c.topic!==topic&&(c.topic===topic+'/camera_info'||c.topic===topic.replace(/\/image$/,'/camera_info')));
    let camera=null;
    if(info)for await(const m of reader.readMessages({topics:[info.topic]})){
      signal?.throwIfAborted();camera=decodeRecoveryPayload(reader.schemasById.get(info.schemaId)?.name,info.messageEncoding,m.data);if(camera&&typeof camera==='object')camera={...camera,topic:info.topic};break;
    }
    const poseTopics=[...reader.channelsById.values()].filter(c=>POSE_SCHEMA.test(reader.schemasById.get(c.schemaId)?.name||'')&&Number(reader.statistics?.channelMessageCounts.get(c.id)||0n)>=8).map(c=>c.topic);
    return {count:Number(reader.statistics?.channelMessageCounts.get(channel.id)||0n),camera,poseTopics,close:()=>recording.close(),async *selected(ordinals){
      let ordinal=0;
      for await(const m of reader.readMessages({topics:[topic]})){
        signal?.throwIfAborted();
        if(!ordinals.has(ordinal++))continue;
        yield {decoded:decodeRecoveryPayload(reader.schemasById.get(channel.schemaId)?.name,channel.messageEncoding,m.data,reader.schemasById.get(channel.schemaId)),sourceOrdinal:ordinal-1,logTime:String(m.logTime),publishTime:String(m.publishTime),sequence:m.sequence};
      }
    }};
  }catch(error){await recording.close();throw error}
}
