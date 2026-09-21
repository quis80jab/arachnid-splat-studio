import {createHash} from 'node:crypto';
import {openRecording} from './weave.mjs';
import {readBagIndex,readBagMessage} from './bag-review.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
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
  return {width,height,sourceColorPayloadSha256,input,args:['-f','rawvideo','-pixel_format',format[0],'-video_size',`${width}x${height}`,'-i','pipe:0']};
}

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
    return {count:timeline.length,camera:null,close:async()=>{},async *selected(ordinals){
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
    const info=[...reader.channelsById.values()].find(c=>c.topic===topic+'/camera_info'||c.topic===topic.replace(/\/image$/,'/camera_info'));
    let camera=null;
    if(info)for await(const m of reader.readMessages({topics:[info.topic]})){
      signal?.throwIfAborted();camera=decodeArachnidPayload(reader.schemasById.get(info.schemaId)?.name,info.messageEncoding,m.data);break;
    }
    return {count:Number(reader.statistics?.channelMessageCounts.get(channel.id)||0n),camera,close:()=>recording.close(),async *selected(ordinals){
      let ordinal=0;
      for await(const m of reader.readMessages({topics:[topic]})){
        signal?.throwIfAborted();
        if(!ordinals.has(ordinal++))continue;
        yield {decoded:decodeArachnidPayload(reader.schemasById.get(channel.schemaId)?.name,channel.messageEncoding,m.data),sourceOrdinal:ordinal-1,logTime:String(m.logTime),publishTime:String(m.publishTime),sequence:m.sequence};
      }
    }};
  }catch(error){await recording.close();throw error}
}
