/* SPDX-License-Identifier: GPL-3.0-or-later */
// Port of pinned depth_loss.cu:444-502. Authored status guards and zero padding
// are NOT CUDA authority. Keep atomic append, source stride/grid and floor sampling.
struct Push {
    uint sample_count, stride, grid_threads, width, height, reserved;
    float fx, fy, cx, cy;
    float lo_x, lo_y, lo_z, hi_x, hi_y, hi_z;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<float> points;
[[vk::binding(1,0)]] StructuredBuffer<float> pose;
[[vk::binding(2,0)]] StructuredBuffer<float> prior;
[[vk::binding(3,0)]] RWStructuredBuffer<float> pairs;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> control; // accepted, status
bool subnormal(float x) { uint bits=asuint(x)&0x7fffffffu;return bits!=0&&bits<0x00800000u; }
void refuse(uint flag) { uint old;InterlockedOr(control[1],flag,old); }
[numthreads(256,1,1)]
void ssi_anchor_collect_main(uint3 tid:SV_DispatchThreadID) {
    for(uint k=0;k<12;++k)if(!isfinite(pose[k])||subnormal(pose[k])) {refuse(1);return;}
    for(uint s=tid.x;s<p.sample_count;s+=p.grid_threads){
        uint idx=s*p.stride*3;
        float x=points[idx],y=points[idx+1],zw=points[idx+2];
        if(!isfinite(x)||!isfinite(y)||!isfinite(zw))continue;
        if(x<p.lo_x||x>p.hi_x||y<p.lo_y||y>p.hi_y||zw<p.lo_z||zw>p.hi_z)continue;
        if(subnormal(x)||subnormal(y)||subnormal(zw)){refuse(2);continue;}
        precise float z=pose[8]*x+pose[9]*y+pose[10]*zw+pose[11];
        if(!(z>.01f)||!isfinite(z))continue;
        precise float xc=pose[0]*x+pose[1]*y+pose[2]*zw+pose[3];
        precise float yc=pose[4]*x+pose[5]*y+pose[6]*zw+pose[7];
        precise float uf=floor(p.fx*xc/z+p.cx),vf=floor(p.fy*yc/z+p.cy);
        // CUDA source float->int conversion is not portable for these values.
        if(!isfinite(uf)||!isfinite(vf)||uf < -2147483648.0f||uf>=2147483648.0f||
            vf < -2147483648.0f||vf>=2147483648.0f){refuse(4);continue;}
        int u=int(uf),v=int(vf);
        if(u<0||u>=int(p.width)||v<0||v>=int(p.height))continue;
        float t=prior[uint(v)*p.width+uint(u)];
        if(!(t>0)||!isfinite(t))continue;
        if(subnormal(t)){refuse(8);continue;}
        uint slot;InterlockedAdd(control[0],1,slot);
        if(slot<262144){pairs[2*slot]=t;pairs[2*slot+1]=z;}
    }
}
