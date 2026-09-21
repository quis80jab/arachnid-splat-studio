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

kernel void _Z18arachnid_deprojectPKfPfiiifffffff(
    device uchar* arg0 [[buffer(0)]],
    device uchar* arg1 [[buffer(1)]],
    constant uint& arg2 [[buffer(2)]],
    constant uint& arg3 [[buffer(3)]],
    constant uint& arg4 [[buffer(4)]],
    constant float& arg5 [[buffer(5)]],
    constant float& arg6 [[buffer(6)]],
    constant float& arg7 [[buffer(7)]],
    constant float& arg8 [[buffer(8)]],
    constant float& arg9 [[buffer(9)]],
    constant float& arg10 [[buffer(10)]],
    constant float& arg11 [[buffer(11)]],
    uint3 cm_thread_position [[thread_position_in_threadgroup]],
    uint3 cm_threadgroup_position [[threadgroup_position_in_grid]],
    uint3 cm_threads_per_threadgroup [[threads_per_threadgroup]]
) {
    float v42;
    float v52;
    uint v13;
    uint v14;
    uint v15;
    uint v16;
    uint v17;
    uint v18;
    bool v19;
    uint v20;
    uint v21;
    uint v22;
    uint v23;
    ulong v24;
    ulong v69;
    device uchar* v25;
    float v26;
    float v27;
    float v28;
    bool v29;
    bool v30;
    bool v31;
    bool v32;
    bool v33;
    bool v34;
    bool v35;
    uchar v36;
    bool v37;
    float v70;
    float v38;
    float v39;
    float v40;
    float v41;
    uint v43;
    uint v44;
    ulong v45;
    ulong v71;
    device uchar* v46;
    bool v47;
    float v72;
    float v48;
    float v49;
    float v50;
    float v51;
    uint v53;
    uint v54;
    ulong v55;
    ulong v73;
    device uchar* v56;
    bool v57;
    float v58;
    uint v59;
    uint v60;
    ulong v61;
    ulong v74;
    device uchar* v62;
    bool v63;
    float v64;
    uint v65;
    uint v66;
    ulong v67;
    ulong v75;
    device uchar* v68;
    v13 = cm_threadgroup_position.x;
    v14 = cm_threads_per_threadgroup.x;
    v15 = v13 * v14;
    v16 = cm_thread_position.x;
    v17 = v15 + v16;
    v18 = arg2 * arg3;
    v19 = int(v17) >= int(v18);
    if (v19) {
        return;
    }
    v20 = int(v17) % int(arg2);
    v21 = int(v17) / int(arg2);
    v22 = v21 * arg4;
    v23 = v22 + v20;
    v24 = ulong(v23);
    v69 = v24 * 4;
    v25 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg0) + v69);
    v26 = *reinterpret_cast<device cm_alias_float*>(v25);
    v27 = v26 * arg5;
    v28 = v27 + arg6;
    v29 = v26 > 0.0;
    v30 = v26 < 65535.0;
    v31 = v29 & v30;
    v32 = v28 > 0.0;
    v33 = v31 & v32;
    v34 = v28 < arg11;
    v35 = v33 ? v34 : false;
    v36 = uchar(v35);
    v37 = bool(v36);
    v70 = 0.0;
    if (v37) {
        v38 = float(int(v20));
        v39 = v38 - arg9;
        v40 = v39 * v28;
        v41 = v40 / arg7;
        float const v42_next = v41;
        v42 = v42_next;
    } else {
        float const v42_next = v70;
        v42 = v42_next;
    }
    v43 = 4 * v17;
    v44 = v43 + 0;
    v45 = ulong(v44);
    v71 = v45 * 4;
    v46 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v71);
    *reinterpret_cast<device cm_alias_float*>(v46) = v42;
    v47 = bool(v36);
    v72 = 0.0;
    if (v47) {
        v48 = float(int(v21));
        v49 = v48 - arg10;
        v50 = v49 * v28;
        v51 = v50 / arg8;
        float const v52_next = v51;
        v52 = v52_next;
    } else {
        float const v52_next = v72;
        v52 = v52_next;
    }
    v53 = 4 * v17;
    v54 = v53 + 1;
    v55 = ulong(v54);
    v73 = v55 * 4;
    v56 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v73);
    *reinterpret_cast<device cm_alias_float*>(v56) = v52;
    v57 = bool(v36);
    v58 = v57 ? v28 : 0.0;
    v59 = 4 * v17;
    v60 = v59 + 2;
    v61 = ulong(v60);
    v74 = v61 * 4;
    v62 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v74);
    *reinterpret_cast<device cm_alias_float*>(v62) = v58;
    v63 = bool(v36);
    v64 = v63 ? 1.0 : 0.0;
    v65 = 4 * v17;
    v66 = v65 + 3;
    v67 = ulong(v66);
    v75 = v67 * 4;
    v68 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v75);
    *reinterpret_cast<device cm_alias_float*>(v68) = v64;
    return;
}

