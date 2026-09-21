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

kernel void _ZN3lfs8training7pruning24compute_dead_mask_kernelEPKfS3_Phmf(
    device uchar* arg0 [[buffer(0)]],
    device uchar* arg1 [[buffer(1)]],
    device uchar* arg2 [[buffer(2)]],
    constant ulong& arg3 [[buffer(3)]],
    constant float& arg4 [[buffer(4)]],
    uint3 cm_thread_position [[thread_position_in_threadgroup]],
    uint3 cm_threadgroup_position [[threadgroup_position_in_grid]],
    uint3 cm_threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uchar v45;
    uint v6;
    uint v7;
    uint v8;
    uint v9;
    uint v10;
    ulong v11;
    bool v12;
    ulong v50;
    device uchar* v13;
    float v14;
    bool v15;
    uchar v16;
    bool v17;
    ulong v18;
    ulong v51;
    device uchar* v19;
    device uchar* v20;
    float v21;
    device uchar* v22;
    float v23;
    float v24;
    device uchar* v25;
    float v26;
    device uchar* v27;
    float v28;
    float v29;
    float v30;
    device uchar* v31;
    float v32;
    device uchar* v33;
    float v34;
    float v35;
    float v36;
    device uchar* v37;
    float v38;
    device uchar* v39;
    float v40;
    float v41;
    float v42;
    bool v43;
    uchar v44;
    bool v46;
    uint v47;
    uchar v48;
    ulong v52;
    device uchar* v49;
    v6 = cm_thread_position.x;
    v7 = cm_threadgroup_position.x;
    v8 = cm_threads_per_threadgroup.x;
    v9 = v7 * v8;
    v10 = v6 + v9;
    v11 = ulong(v10);
    v12 = v11 >= arg3;
    if (v12) {
        return;
    }
    v50 = v11 * 4;
    v13 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg0) + v50);
    v14 = *reinterpret_cast<device cm_alias_float*>(v13);
    v15 = v14 <= arg4;
    v16 = uchar(v15);
    v17 = bool(v16);
    if (v17) {
        uchar const v45_next = v16;
        v45 = v45_next;
    } else {
        v18 = v11 * 4;
        v51 = v18 * 4;
        v19 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v51);
        v20 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 0);
        v21 = *reinterpret_cast<device cm_alias_float*>(v20);
        v22 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 0);
        v23 = *reinterpret_cast<device cm_alias_float*>(v22);
        v24 = v21 * v23;
        v25 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 4);
        v26 = *reinterpret_cast<device cm_alias_float*>(v25);
        v27 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 4);
        v28 = *reinterpret_cast<device cm_alias_float*>(v27);
        v29 = v26 * v28;
        v30 = v24 + v29;
        v31 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 8);
        v32 = *reinterpret_cast<device cm_alias_float*>(v31);
        v33 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 8);
        v34 = *reinterpret_cast<device cm_alias_float*>(v33);
        v35 = v32 * v34;
        v36 = v30 + v35;
        v37 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 12);
        v38 = *reinterpret_cast<device cm_alias_float*>(v37);
        v39 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v19) + 12);
        v40 = *reinterpret_cast<device cm_alias_float*>(v39);
        v41 = v38 * v40;
        v42 = v36 + v41;
        v43 = v42 < 9.99999993E-9;
        v44 = uchar(v43);
        uchar const v45_next = v44;
        v45 = v45_next;
    }
    v46 = bool(v45);
    v47 = v46 ? 1 : 0;
    v48 = uchar(v47);
    v52 = v11 * 1;
    v49 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg2) + v52);
    *reinterpret_cast<device cm_alias_uchar*>(v49) = v48;
    return;
}

kernel void _ZN3lfs8training7pruning38compute_near_zero_rotation_mask_kernelEPKfPhm(
    device uchar* arg0 [[buffer(0)]],
    device uchar* arg1 [[buffer(1)]],
    constant ulong& arg2 [[buffer(2)]],
    uint3 cm_thread_position [[thread_position_in_threadgroup]],
    uint3 cm_threadgroup_position [[threadgroup_position_in_grid]],
    uint3 cm_threads_per_threadgroup [[threads_per_threadgroup]]
) {
    uint v56;
    uint v57;
    uint v58;
    uint v59;
    uint v60;
    ulong v61;
    bool v62;
    ulong v63;
    ulong v92;
    device uchar* v64;
    device uchar* v65;
    float v66;
    device uchar* v67;
    float v68;
    float v69;
    device uchar* v70;
    float v71;
    device uchar* v72;
    float v73;
    float v74;
    float v75;
    device uchar* v76;
    float v77;
    device uchar* v78;
    float v79;
    float v80;
    float v81;
    device uchar* v82;
    float v83;
    device uchar* v84;
    float v85;
    float v86;
    float v87;
    bool v88;
    uint v89;
    uchar v90;
    ulong v93;
    device uchar* v91;
    v56 = cm_thread_position.x;
    v57 = cm_threadgroup_position.x;
    v58 = cm_threads_per_threadgroup.x;
    v59 = v57 * v58;
    v60 = v56 + v59;
    v61 = ulong(v60);
    v62 = v61 >= arg2;
    if (v62) {
        return;
    }
    v63 = v61 * 4;
    v92 = v63 * 4;
    v64 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg0) + v92);
    v65 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 0);
    v66 = *reinterpret_cast<device cm_alias_float*>(v65);
    v67 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 0);
    v68 = *reinterpret_cast<device cm_alias_float*>(v67);
    v69 = v66 * v68;
    v70 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 4);
    v71 = *reinterpret_cast<device cm_alias_float*>(v70);
    v72 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 4);
    v73 = *reinterpret_cast<device cm_alias_float*>(v72);
    v74 = v71 * v73;
    v75 = v69 + v74;
    v76 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 8);
    v77 = *reinterpret_cast<device cm_alias_float*>(v76);
    v78 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 8);
    v79 = *reinterpret_cast<device cm_alias_float*>(v78);
    v80 = v77 * v79;
    v81 = v75 + v80;
    v82 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 12);
    v83 = *reinterpret_cast<device cm_alias_float*>(v82);
    v84 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(v64) + 12);
    v85 = *reinterpret_cast<device cm_alias_float*>(v84);
    v86 = v83 * v85;
    v87 = v81 + v86;
    v88 = v87 < 9.99999993E-9;
    v89 = v88 ? 1 : 0;
    v90 = uchar(v89);
    v93 = v61 * 1;
    v91 = reinterpret_cast<device cm_alias_uchar*>(reinterpret_cast<device cm_alias_uchar*>(arg1) + v93);
    *reinterpret_cast<device cm_alias_uchar*>(v91) = v90;
    return;
}

