"""Exact pinned device excerpts plus explicitly authored CUDA seam wrappers."""
from primitive_normal_common import *

def prepare_source():
    verify_sources();records=[]
    base='src/training/rasterization/fastgs/'
    fw=base+'rasterization/include/kernels_forward.cuh';bw=base+'rasterization/include/kernels_backward.cuh'
    def fragment(path,start,end):
        source=(ROOT/'sources'/path).read_text();a=source.index(start);b=source.index(end,a);body=source[a:b]
        records.append(dict(path=path,first_line=source[:a].count('\n')+1,last_line=source[:b].count('\n'),sha256=sha(body.encode()),full_source_sha256=sha(source.encode()),text=body))
        return body
    matrix=fragment(base+'rasterization/include/buffer_utils.h','    struct mat3x3 {','    struct __align__(8) mat3x3_triu')
    helpers=''.join(fragment(base+'utils/helper_math.h',s,e) for s,e in [
        ('inline __host__ __device__ float3 operator-(float3 a, float3 b)','inline __host__ __device__ void operator-=(float3& a, float3 b)'),
        ('inline __host__ __device__ float4 operator*(float b, float4 a)','inline __host__ __device__ void operator*=(float4& a, float b)'),
        ('inline __host__ __device__ float4 operator/(float4 a, float b)','inline __host__ __device__ void operator/=(float4& a, float b)'),
        ('inline __host__ __device__ float dot(float3 a, float3 b)','inline __host__ __device__ float dot(float4 a, float4 b)')])
    clamp=fragment(bw,'    constexpr float GRAD_CLAMP_MAX','    // minBlocks=3')
    config=fragment(base+'rasterization/include/rasterization_config.h','    DEF float max_raw_scale','\n',)
    fgeo=fragment(fw,'        const float3 raw_scale = active ?','        const mat3x3 rotation_scaled')
    # Null-normal allocation guard is deliberately outside this seam: output always exists.
    fout=fragment(fw,'            const float3 axis = (variance.x','\n        }\n    }\n\n    // based on')
    visibility=fragment(bw,'        const bool invisible =','\n        // Compute SH backward')
    bgeo=fragment(bw,'            const float3 raw_scale = raw_scales','            const mat3x3 rotation_scaled')
    bout=fragment(bw,'            if (grad_normal != nullptr) {','\n            if (densification_info != nullptr)')
    preamble='''// Extracted pinned scalar/device math; AUTHOR wrappers below are NOT complete rasterizer kernels.
#include <cuda/std/cstdint>
namespace std { using cuda::std::uint64_t; }
using uint=unsigned int;
static_assert(sizeof(float)==4 && sizeof(uint)==4 && sizeof(std::uint64_t)==8);
static_assert(sizeof(float3)==12 && alignof(float3)==4 && sizeof(float4)==16 && alignof(float4)==16);
// Authored aggregate constructors for NVRTC builtin vector types, not a fake vector ABI.
__device__ inline float3 make_float3(float x,float y,float z){return {x,y,z};}
__device__ inline float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
#define DEF constexpr
namespace config {
'''+config+'''\n}
#undef DEF
namespace oracle {
'''+matrix+helpers+clamp+'''
// AUTHOR observation only: source intermediate variables, no influence on math.
__device__ void trace(float* out,uint i,float Q,float D,float3 v,const mat3x3& R){
 const float values[14]={Q,D,v.x,v.y,v.z,R.m11,R.m12,R.m13,R.m21,R.m22,R.m23,R.m31,R.m32,R.m33};
 for(uint c=0;c<14;++c)out[14*i+c]=values[c];
}
'''
    common='''const float3* raw_scales,const float4* raw_rotations,const float3* means,
 const std::uint64_t* primitive_n_touched_tiles,const float4* w2c,const float3* cam_position'''
    forward='''// AUTHOR seam: final source visibility is injected, not recomputed from covariance/tile rasterization.
__global__ void forward('''+common+''',float3* primitive_normals,uint* written,float* observations,uint n_primitives){
 const uint index=blockIdx.x*blockDim.x+threadIdx.x;
 uint primitive_idx=index<n_primitives?index:n_primitives-1;
 bool active=index<n_primitives && primitive_n_touched_tiles[primitive_idx]!=0;
 const float3 mean3d=means[primitive_idx];
 const float4 w2c_r1=w2c[0],w2c_r2=w2c[1],w2c_r3=w2c[2];
'''+fgeo+'''
 // AUTHOR guard corresponds to final source visible-only normal store. Real CUDA ballot above is unchanged.
 if(!active || index>=n_primitives)return;
'''+fout+'''
 written[primitive_idx]=1;
 trace(observations,primitive_idx,q_norm_sq,q_norm_sq_safe,variance,rotation);
}
'''
    backward='''// AUTHOR seam: other dR is supplied at the covariance-to-rotation boundary, never recomputed on CPU.
__global__ void backward('''+common+''',const float3* grad_normal,const float* matrix,
 float4* raw_out,float4* clamped_out,uint* written,float* observations,uint n_primitives,uint mode){
 const uint primitive_idx=blockIdx.x*blockDim.x+threadIdx.x;
 if(primitive_idx>=n_primitives)return;
 const bool in_range=true;
'''+visibility+'''
 if(!visible)return;
 const float3 mean3d=means[primitive_idx];
 const float4 w2c_r1=w2c[0],w2c_r2=w2c[1],w2c_r3=w2c[2];
'''+bgeo+'''
 const uint b=9*primitive_idx;
 mat3x3 dL_drotation{};
 if(mode==1u)dL_drotation={matrix[b],matrix[b+1],matrix[b+2],matrix[b+3],matrix[b+4],matrix[b+5],matrix[b+6],matrix[b+7],matrix[b+8]};
 float rotation_grads[4]={0,0,0,0};
'''+bout+'''
 raw_out[primitive_idx]=dL_draw_rotation;
 clamped_out[primitive_idx]=make_float4(rotation_grads[0],rotation_grads[1],rotation_grads[2],rotation_grads[3]);
 written[primitive_idx]=1;
 trace(observations,primitive_idx,q_norm_sq,q_norm_sq_safe,variance,rotation);
}
// AUTHOR adapter accumulation, NOT pinned fused Adam. Separately launched so original source results remain observable.
__global__ void accumulate(const float4* raw,const float4* clamped,const std::uint64_t* touched,
 float* accumulation,uint n,uint mode){
 uint row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n || touched[row]==0)return;
 float4 d=mode==1u?clamped[row]:raw[row];float v[4]={d.x,d.y,d.z,d.w};
 for(uint c=0;c<4;++c)if(v[c]!=0.0f)accumulation[4*row+c]+=v[c];
}
} // namespace oracle
'''
    text=preamble+forward+backward
    return dict(pinned_ref=PIN,text=text,sha256=sha(text.encode()),excerpts=records,
                symbols=dict(forward='oracle::forward',backward='oracle::backward',accumulate='oracle::accumulate'),
                seam='Unmodified pinned device excerpts with authored final-count inputs, covariance-matrix inputs, intermediate observation and separate additive accumulation. Not full preprocess/renderer/Adam.')
