// cumetal-provenance: generic_nvvm_lowering
// cumetal-semantic-quality: exact

#include <metal_stdlib>
using namespace metal;

typedef bool __attribute__((may_alias)) cm_alias_bool;
typedef bool2 __attribute__((may_alias)) cm_alias_bool2;
typedef bool3 __attribute__((may_alias)) cm_alias_bool3;
typedef bool4 __attribute__((may_alias)) cm_alias_bool4;
typedef char __attribute__((may_alias)) cm_alias_char;
typedef char2 __attribute__((may_alias)) cm_alias_char2;
typedef char3 __attribute__((may_alias)) cm_alias_char3;
typedef char4 __attribute__((may_alias)) cm_alias_char4;
typedef uchar __attribute__((may_alias)) cm_alias_uchar;
typedef uchar2 __attribute__((may_alias)) cm_alias_uchar2;
typedef uchar3 __attribute__((may_alias)) cm_alias_uchar3;
typedef uchar4 __attribute__((may_alias)) cm_alias_uchar4;
typedef short __attribute__((may_alias)) cm_alias_short;
typedef short2 __attribute__((may_alias)) cm_alias_short2;
typedef short3 __attribute__((may_alias)) cm_alias_short3;
typedef short4 __attribute__((may_alias)) cm_alias_short4;
typedef ushort __attribute__((may_alias)) cm_alias_ushort;
typedef ushort2 __attribute__((may_alias)) cm_alias_ushort2;
typedef ushort3 __attribute__((may_alias)) cm_alias_ushort3;
typedef ushort4 __attribute__((may_alias)) cm_alias_ushort4;
typedef int __attribute__((may_alias)) cm_alias_int;
typedef int2 __attribute__((may_alias)) cm_alias_int2;
typedef int3 __attribute__((may_alias)) cm_alias_int3;
typedef int4 __attribute__((may_alias)) cm_alias_int4;
typedef uint __attribute__((may_alias)) cm_alias_uint;
typedef uint2 __attribute__((may_alias)) cm_alias_uint2;
typedef uint3 __attribute__((may_alias)) cm_alias_uint3;
typedef uint4 __attribute__((may_alias)) cm_alias_uint4;
typedef long __attribute__((may_alias)) cm_alias_long;
typedef long2 __attribute__((may_alias)) cm_alias_long2;
typedef long3 __attribute__((may_alias)) cm_alias_long3;
typedef long4 __attribute__((may_alias)) cm_alias_long4;
typedef ulong __attribute__((may_alias)) cm_alias_ulong;
typedef ulong2 __attribute__((may_alias)) cm_alias_ulong2;
typedef ulong3 __attribute__((may_alias)) cm_alias_ulong3;
typedef ulong4 __attribute__((may_alias)) cm_alias_ulong4;
typedef half __attribute__((may_alias)) cm_alias_half;
typedef half2 __attribute__((may_alias)) cm_alias_half2;
typedef half3 __attribute__((may_alias)) cm_alias_half3;
typedef half4 __attribute__((may_alias)) cm_alias_half4;
typedef float __attribute__((may_alias)) cm_alias_float;
typedef float2 __attribute__((may_alias)) cm_alias_float2;
typedef float3 __attribute__((may_alias)) cm_alias_float3;
typedef float4 __attribute__((may_alias)) cm_alias_float4;

kernel void _Z10vector_addPKfS0_Pfi(
    device uchar* arg0 [[buffer(0)]],
    device uchar* arg1 [[buffer(1)]],
    device uchar* arg2 [[buffer(2)]],
    constant uint& arg3 [[buffer(3)]],
    uint3 cm_thread_position [[thread_position_in_threadgroup]],
    uint3 cm_threadgroup_position [[threadgroup_position_in_grid]],
    uint3 cm_threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint v5;
    uint v6;
    uint v7;
    uint v8;
    uint v9;
    bool v10;
    ulong v11;
    ulong v20;
    device uchar* v12;
    float v13;
    ulong v14;
    ulong v21;
    device uchar* v15;
    float v16;
    float v17;
    ulong v18;
    ulong v22;
    device uchar* v19;
    v5 = cm_threadgroup_position.x;
    v6 = cm_threads_per_threadgroup.x;
    v7 = v5 * v6;
    v8 = cm_thread_position.x;
    v9 = v7 + v8;
    v10 = int(v9) < int(arg3);
    if (!v10) {
        return;
    }
    v11 = ulong(v9);
    v20 = v11 * 4;
    v12 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg0) + v20);
    v13 = *reinterpret_cast<device cm_alias_float*>(v12);
    v14 = ulong(v9);
    v21 = v14 * 4;
    v15 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v21);
    v16 = *reinterpret_cast<device cm_alias_float*>(v15);
    v17 = v13 + v16;
    v18 = ulong(v9);
    v22 = v18 * 4;
    v19 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg2) + v22);
    *reinterpret_cast<device cm_alias_float*>(v19) = v17;
    return;
}

