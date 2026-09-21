/* SPDX-License-Identifier: GPL-3.0-or-later */
// Pin 02f40876803a2cfb78c9602be2dc05a4e433280f: forward preprocess normal,
// backward normal dR addition and RAW WXYZ Jacobian. No image compositing.
// REQUIRED: -emit-spirv-via-glsl -fp-mode precise; verifier audits NoContraction.
#ifndef PRIMITIVE_NORMAL_PASS
#error Define PRIMITIVE_NORMAL_PASS as 0 (forward) or 1 (backward).
#endif
struct Push { uint primitives; uint groups; uint mode; uint reserved; };
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint> scales;
[[vk::binding(1,0)]] StructuredBuffer<uint> rotations;
[[vk::binding(2,0)]] StructuredBuffer<uint> means;
[[vk::binding(3,0)]] StructuredBuffer<uint> touched;
[[vk::binding(4,0)]] StructuredBuffer<uint> w2c;
[[vk::binding(5,0)]] StructuredBuffer<uint> center;
#if PRIMITIVE_NORMAL_PASS == 0
[[vk::binding(6,0)]] StructuredBuffer<uint> seed;
[[vk::binding(7,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(8,0)]] RWStructuredBuffer<uint> status;
#elif PRIMITIVE_NORMAL_PASS == 1
[[vk::binding(6,0)]] StructuredBuffer<uint> gradNormal;
[[vk::binding(7,0)]] StructuredBuffer<uint> otherMatrix;
[[vk::binding(8,0)]] StructuredBuffer<uint> seed;
[[vk::binding(9,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(10,0)]] RWStructuredBuffer<uint> status;
#else
#error Unsupported PRIMITIVE_NORMAL_PASS.
#endif
void refuse(uint flag) { uint ignored; InterlockedOr(status[0], flag, ignored); }
bool finiteBits(uint b) { return (b & 0x7f800000u) != 0x7f800000u; }
bool subnormalBits(uint b) { return (b & 0x7f800000u) == 0 && (b & 0x007fffffu) != 0; }
bool range(float x) { uint b=asuint(x); return finiteBits(b) && !subnormalBits(b); }
float load(uint b, inout uint flags) {
    if (!finiteBits(b)) flags |= 1u;
    if (subnormalBits(b)) flags |= 2u;
    return asfloat(b);
}
// Bound arithmetic without silently sanitizing data or depending on GPU FTZ.
// Zero from multiplication/division/cancellation is accepted only when exact
// zero is possible from the validated normal/zero operands.
float plus(float a, float b, inout bool ok) {
    precise float v = a + b;
    bool valid=range(v) && (v != 0 || a == -b);
    if(!valid) refuse(4); // latch at the failing operation, independent of inout expression ordering
    ok = ok && valid; return v;
}
float minus(float a, float b, inout bool ok) { return plus(a, -b, ok); }
float times(float a, float b, inout bool ok) {
    precise float v = a * b;
    bool valid=range(v) && (v != 0 || a == 0 || b == 0);
    if(!valid) refuse(4);
    ok = ok && valid; return v;
}
float divide(float a, float b, inout bool ok) {
    precise float v = a / b;
    bool valid=b != 0 && range(v) && (v != 0 || a == 0);
    if(!valid) refuse(4);
    ok = ok && valid; return v;
}
float dot3(float3 a, float3 b, inout bool ok) {
    float x=times(a.x,b.x,ok), y=times(a.y,b.y,ok), z=times(a.z,b.z,ok);
    return plus(plus(x,y,ok),z,ok);
}
struct Geometry {
    float4 q;
    float3 view;
    float camera[12];
    float terms[9]; // xx yy zz xy xz yz rx ry rz, source normalization order
    float R[9];     // row-major, explicit scalar expressions (no matrix convention inference)
    float denominator;
    uint axis;
    float sign;
};
bool geometry(uint row, out Geometry g) {
    uint flags=0; bool ok=true;
    float3 raw;
    raw.x=load(scales[3*row],flags); raw.y=load(scales[3*row+1],flags); raw.z=load(scales[3*row+2],flags);
    g.q.x=load(rotations[4*row],flags); g.q.y=load(rotations[4*row+1],flags);
    g.q.z=load(rotations[4*row+2],flags); g.q.w=load(rotations[4*row+3],flags);
    float3 mean, cam;
    for(uint c=0;c<3;++c) { mean[c]=load(means[3*row+c],flags); cam[c]=load(center[c],flags); }
    for(uint c=0;c<12;++c) g.camera[c]=load(w2c[c],flags);
    if(flags != 0) { refuse(flags); return false; }
    float4 squares;
    for(uint c=0;c<4;++c) squares[c]=times(g.q[c],g.q[c],ok);
    float norm=plus(plus(plus(squares.x,squares.y,ok),squares.z,ok),squares.w,ok);
    if(!ok) { refuse(4); return false; }
    // A positive final touched-tile count is impossible below the forward gate.
    if(norm < 1e-8f) { refuse(8); return false; }
#if PRIMITIVE_NORMAL_PASS == 0
    g.denominator=max(norm,1e-8f);
#else
    g.denominator=max(norm,1e-7f); // source differs from forward; DO NOT unify floors
#endif
    float3 variance;
    for(uint c=0;c<3;++c) {
        float exponent=times(2.0f,min(raw[c],20.0f),ok);
        precise float v=exp(exponent);
        if(!range(v) || v <= 0) { refuse(4); ok=false; } // zero/subnormal activation ties unsupported, not guessed
        variance[c]=v;
        g.view[c]=minus(mean[c],cam[c],ok);
    }
    g.axis=(variance.x<=variance.y && variance.x<=variance.z)?0u:(variance.y<=variance.z?1u:2u);
    for(uint c=0;c<3;++c) g.terms[c]=divide(times(2.0f,squares[c+1],ok),g.denominator,ok);
    // Source is (2*q_a)*q_b / D, not 2*(q_a*q_b)/D.
    g.terms[3]=divide(times(times(2.0f,g.q.y,ok),g.q.z,ok),g.denominator,ok);
    g.terms[4]=divide(times(times(2.0f,g.q.y,ok),g.q.w,ok),g.denominator,ok);
    g.terms[5]=divide(times(times(2.0f,g.q.z,ok),g.q.w,ok),g.denominator,ok);
    g.terms[6]=divide(times(times(2.0f,g.q.x,ok),g.q.y,ok),g.denominator,ok);
    g.terms[7]=divide(times(times(2.0f,g.q.x,ok),g.q.z,ok),g.denominator,ok);
    g.terms[8]=divide(times(times(2.0f,g.q.x,ok),g.q.w,ok),g.denominator,ok);
    g.R[0]=minus(1.0f,plus(g.terms[1],g.terms[2],ok),ok);
    g.R[1]=minus(g.terms[3],g.terms[8],ok); g.R[2]=plus(g.terms[7],g.terms[4],ok);
    g.R[3]=plus(g.terms[8],g.terms[3],ok);
    g.R[4]=minus(1.0f,plus(g.terms[0],g.terms[2],ok),ok); g.R[5]=minus(g.terms[5],g.terms[6],ok);
    g.R[6]=minus(g.terms[4],g.terms[7],ok); g.R[7]=plus(g.terms[6],g.terms[5],ok);
    g.R[8]=minus(1.0f,plus(g.terms[0],g.terms[1],ok),ok);
    float3 axis=float3(g.R[g.axis],g.R[3+g.axis],g.R[6+g.axis]);
    float facing=dot3(axis,g.view,ok);
    g.sign=facing>0 ? -1.0f : 1.0f; // zero, including signed zero, does not flip
    if(!ok) { refuse(4); return false; }
    return true;
}

#if PRIMITIVE_NORMAL_PASS == 0
[shader("compute")][numthreads(256,1,1)]
void primitive_normal_forward_main(uint3 id:SV_DispatchThreadID) {
    for(uint row=id.x;row<pc.primitives;row+=pc.groups*256u) {
        for(uint c=0;c<3;++c) result[3*row+c]=seed[3*row+c];
        if((touched[2*row]|touched[2*row+1])==0) continue;
        Geometry g; if(!geometry(row,g)) continue;
        bool ok=true;
        float3 normal;
        for(uint c=0;c<3;++c) normal[c]=times(g.sign,g.R[3*c+g.axis],ok);
        float3 camera_normal;
        for(uint c=0;c<3;++c) camera_normal[c]=dot3(float3(g.camera[4*c],g.camera[4*c+1],g.camera[4*c+2]),normal,ok);
        if(!ok) { refuse(4); continue; }
        for(uint c=0;c<3;++c) result[3*row+c]=asuint(camera_normal[c]);
    }
}
#else
[shader("compute")][numthreads(256,1,1)]
void primitive_normal_backward_main(uint3 id:SV_DispatchThreadID) {
    for(uint row=id.x;row<pc.primitives;row+=pc.groups*256u) {
        for(uint c=0;c<4;++c) result[4*row+c]=seed[4*row+c];
        if((touched[2*row]|touched[2*row+1])==0) continue;
        Geometry g; if(!geometry(row,g)) continue;
        uint flags=0; bool ok=true;
        float3 grad;
        for(uint c=0;c<3;++c) grad[c]=load(gradNormal[3*row+c],flags);
        float4 old;
        for(uint c=0;c<4;++c) old[c]=load(seed[4*row+c],flags);
        float M[9];
        for(uint c=0;c<9;++c) M[c]=pc.mode==1u ? load(otherMatrix[9*row+c],flags) : 0.0f;
        if(flags!=0) { refuse(flags); continue; }
        for(uint c=0;c<3;++c) {
            float world=dot3(float3(g.camera[c],g.camera[4+c],g.camera[8+c]),grad,ok);
            M[3*c+g.axis]=plus(M[3*c+g.axis],times(g.sign,world,ok),ok);
        }
        float t[9];
        t[0]=minus(-M[4],M[8],ok); t[1]=minus(-M[0],M[8],ok); t[2]=minus(-M[0],M[4],ok);
        t[3]=plus(M[1],M[3],ok); t[4]=plus(M[2],M[6],ok); t[5]=plus(M[5],M[7],ok);
        t[6]=minus(M[7],M[5],ok); t[7]=minus(M[2],M[6],ok); t[8]=minus(M[3],M[1],ok);
        float helper=times(g.terms[0],t[0],ok);
        for(uint c=1;c<9;++c) helper=plus(helper,times(g.terms[c],t[c],ok),ok);
        float r=g.q.x,x=g.q.y,y=g.q.z,z=g.q.w;
        float4 dq;
        dq.x=minus(plus(plus(times(x,t[6],ok),times(y,t[7],ok),ok),times(z,t[8],ok),ok),times(r,helper,ok),ok);
        dq.y=minus(plus(plus(plus(times(times(2.0f,x,ok),t[0],ok),times(y,t[3],ok),ok),times(z,t[4],ok),ok),times(r,t[6],ok),ok),times(x,helper,ok),ok);
        dq.z=minus(plus(plus(plus(times(times(2.0f,y,ok),t[1],ok),times(x,t[3],ok),ok),times(z,t[5],ok),ok),times(r,t[7],ok),ok),times(y,helper,ok),ok);
        dq.w=minus(plus(plus(plus(times(times(2.0f,z,ok),t[2],ok),times(x,t[4],ok),ok),times(y,t[5],ok),ok),times(r,t[8],ok),ok),times(z,helper,ok),ok);
        float4 output;
        for(uint c=0;c<4;++c) {
            float value=divide(times(2.0f,dq[c],ok),g.denominator,ok);
            if(pc.mode==1u) value=min(max(value,-1e4f),1e4f); // ONLY after combined matrix/Jacobian
            output[c]=value==0 ? old[c] : plus(old[c],value,ok);
        }
        if(!ok) { refuse(4); continue; }
        for(uint c=0;c<4;++c) result[4*row+c]=asuint(output[c]);
    }
}
#endif
