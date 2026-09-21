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

kernel void _Z16arachnid_row_sumPKfPfiii(
    device uchar* arg0 [[buffer(0)]],
    device uchar* arg1 [[buffer(1)]],
    constant uint& arg2 [[buffer(2)]],
    constant uint& arg3 [[buffer(3)]],
    constant uint& arg4 [[buffer(4)]],
    uint3 cm_thread_position [[thread_position_in_threadgroup]],
    uint3 cm_threadgroup_position [[threadgroup_position_in_grid]]
) {
    threadgroup uchar cm_shared__ZZ16arachnid_row_sumPKfPfiiiE7partial[1024];
    float v9;
    uint v10;
    uint v21;
    uint v6;
    uint v7;
    bool v8;
    float v37;
    bool v11;
    uint v12;
    uint v13;
    ulong v14;
    ulong v38;
    device uchar* v15;
    float v16;
    float v17;
    uint v18;
    ulong v19;
    ulong v39;
    threadgroup uchar* v20;
    uint v40;
    bool v22;
    bool v23;
    uint v24;
    ulong v25;
    ulong v41;
    threadgroup uchar* v26;
    float v27;
    ulong v28;
    ulong v42;
    threadgroup uchar* v29;
    float v30;
    float v31;
    uint v32;
    bool v33;
    float v34;
    ulong v35;
    ulong v43;
    device uchar* v36;
    v6 = cm_threadgroup_position.x;
    v7 = cm_thread_position.x;
    v8 = int(v6) >= int(arg2);
    v37 = 0.0;
    if (v8) {
        return;
    }
    float const v9_next = v37;
    uint const v10_next = v7;
    v9 = v9_next;
    v10 = v10_next;
    while (true) {
        v11 = int(v10) < int(arg3);
        if (!v11) {
            break;
        }
        v12 = v6 * arg4;
        v13 = v12 + v10;
        v14 = ulong(v13);
        v38 = v14 * 4;
        v15 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg0) + v38);
        v16 = *reinterpret_cast<device cm_alias_float*>(v15);
        v17 = v9 + v16;
        v18 = v10 + 256;
        float const v9_next = v17;
        uint const v10_next = v18;
        v9 = v9_next;
        v10 = v10_next;
    }
    v19 = ulong(v7);
    v39 = v19 * 4;
    v20 = reinterpret_cast<threadgroup cm_alias_uchar*>(reinterpret_cast<threadgroup cm_alias_uchar*>(cm_shared__ZZ16arachnid_row_sumPKfPfiiiE7partial) + v39);
    *reinterpret_cast<threadgroup cm_alias_float*>(v20) = v9;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v40 = 128;
    uint const v21_next = v40;
    v21 = v21_next;
    while (true) {
        v22 = int(v21) > int(0);
        if (!v22) {
            break;
        }
        v23 = int(v7) < int(v21);
        if (v23) {
            v24 = v7 + v21;
            v25 = ulong(v24);
            v41 = v25 * 4;
            v26 = reinterpret_cast<threadgroup cm_alias_uchar*>(reinterpret_cast<threadgroup cm_alias_uchar*>(cm_shared__ZZ16arachnid_row_sumPKfPfiiiE7partial) + v41);
            v27 = *reinterpret_cast<threadgroup cm_alias_float*>(v26);
            v28 = ulong(v7);
            v42 = v28 * 4;
            v29 = reinterpret_cast<threadgroup cm_alias_uchar*>(reinterpret_cast<threadgroup cm_alias_uchar*>(cm_shared__ZZ16arachnid_row_sumPKfPfiiiE7partial) + v42);
            v30 = *reinterpret_cast<threadgroup cm_alias_float*>(v29);
            v31 = v30 + v27;
            *reinterpret_cast<threadgroup cm_alias_float*>(v29) = v31;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v32 = int(v21) / int(2);
        uint const v21_next = v32;
        v21 = v21_next;
    }
    v33 = v7 == 0;
    if (!v33) {
        return;
    }
    v34 = *reinterpret_cast<threadgroup cm_alias_float*>(cm_shared__ZZ16arachnid_row_sumPKfPfiiiE7partial);
    v35 = ulong(v6);
    v43 = v35 * 4;
    v36 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v43);
    *reinterpret_cast<device cm_alias_float*>(v36) = v34;
    return;
}

