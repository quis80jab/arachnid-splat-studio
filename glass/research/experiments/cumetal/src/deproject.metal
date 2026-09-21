// Original direct Metal comparison of the same ARACHNID operation.
#include <metal_stdlib>
using namespace metal;
struct Params { int width,height,stride; float scale,bias,fx,fy,cx,cy,max_z; };
kernel void arachnid_deproject_direct(device const float* depth [[buffer(0)]],device float* xyzv [[buffer(1)]],constant Params& p [[buffer(2)]],uint gid [[thread_position_in_grid]]) {
    int i=int(gid); if(i>=p.width*p.height) return;
    int x=i%p.width, y=i/p.width;
    float raw=depth[y*p.stride+x]; float z=raw*p.scale+p.bias;
    bool valid=raw>0.0f && raw<65535.0f && z>0.0f && z<p.max_z;
    xyzv[4*i+0]=valid?(float(x)-p.cx)*z/p.fx:0.0f;
    xyzv[4*i+1]=valid?(float(y)-p.cy)*z/p.fy:0.0f;
    xyzv[4*i+2]=valid?z:0.0f; xyzv[4*i+3]=valid?1.0f:0.0f;
}
