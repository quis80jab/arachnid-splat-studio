/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef MASKED_IMAGE_BRIDGE_PASS
#error Define MASKED_IMAGE_BRIDGE_PASS 0 (compose), 1 (transpose), or 2 (adjoint).
#endif
struct Push {
    uint pixels,groups,dtype,source_layout;
    uint destination_layout,background_layout,has_alpha,reserved;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;
#if MASKED_IMAGE_BRIDGE_PASS == 0
[[vk::binding(0,0)]] StructuredBuffer<uint> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> background;
[[vk::binding(2,0)]] RWStructuredBuffer<float> prediction;
[[vk::binding(3,0)]] RWStructuredBuffer<float> alpha;
[[vk::binding(4,0)]] RWByteAddressBuffer invalid;
#elif MASKED_IMAGE_BRIDGE_PASS == 1
[[vk::binding(0,0)]] StructuredBuffer<uint> source;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> destination;
[[vk::binding(2,0)]] RWByteAddressBuffer invalid;
#elif MASKED_IMAGE_BRIDGE_PASS == 2
[[vk::binding(0,0)]] StructuredBuffer<uint> rgb_gradient;
[[vk::binding(1,0)]] StructuredBuffer<uint> background;
[[vk::binding(2,0)]] StructuredBuffer<uint> auxiliary_alpha;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> image_gradient;
[[vk::binding(4,0)]] RWByteAddressBuffer invalid;
#else
#error Unknown MASKED_IMAGE_BRIDGE_PASS.
#endif
void bad(){uint unused;invalid.InterlockedOr(0,1u,unused);}
float input_float(uint bits){if((bits&0x7f800000u)==0x7f800000u)bad();return asfloat(bits);}
float checked(float x){if(!isfinite(x))bad();return x;}
#if MASKED_IMAGE_BRIDGE_PASS == 0 || MASKED_IMAGE_BRIDGE_PASS == 2
float bg(uint c,uint p){return input_float(background[pc.background_layout==0?c:c*pc.pixels+p]);}
#endif
#if MASKED_IMAGE_BRIDGE_PASS == 0
[shader("compute")][numthreads(256,1,1)]
void masked_image_bridge_compose_main(uint3 id:SV_DispatchThreadID){
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        float t=input_float(state[4*p+3]);
        for(uint c=0;c<3;++c){
            // Materialize composition before masked loss: no target arithmetic
            // here, and no reassociation into its UInt8 residual FMA.
            precise float product=t*bg(c,p);checked(product);
            precise float color=input_float(state[4*p+c])+product;checked(color);
            prediction[c*pc.pixels+p]=color;
        }
        if(pc.has_alpha!=0){precise float a=1.0f-t;alpha[p]=checked(a);}
    }
}
#elif MASKED_IMAGE_BRIDGE_PASS == 1
uint input_index(uint out_index){
    uint c=pc.destination_layout==0?out_index/pc.pixels:out_index%3;
    uint p=pc.destination_layout==0?out_index%pc.pixels:out_index/3;
    return pc.source_layout==0?c*pc.pixels+p:3*p+c;
}
[shader("compute")][numthreads(256,1,1)]
void masked_image_bridge_transpose_main(uint3 id:SV_DispatchThreadID){
    uint count=3*pc.pixels,words=pc.dtype==0?count:(count+3)/4;
    for(uint w=id.x;w<words;w+=pc.groups*256){
        if(pc.dtype==0){
            uint bits=source[input_index(w)];input_float(bits);destination[w]=bits;
        }else{
            // Each invocation owns a whole packed destination word. Byte scatters
            // would race across channels, especially when P is not divisible by 4.
            uint packed=0;
            for(uint b=0;b<4;++b)if(4*w+b<count){
                uint i=input_index(4*w+b),v=(source[i/4]>>(8*(i%4)))&255u;
                packed|=v<<(8*b);
            }
            destination[w]=packed; // unused padding bytes are deterministically zero
        }
    }
}
#elif MASKED_IMAGE_BRIDGE_PASS == 2
[shader("compute")][numthreads(256,1,1)]
void masked_image_bridge_adjoint_main(uint3 id:SV_DispatchThreadID){
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        uint r=rgb_gradient[p],g=rgb_gradient[pc.pixels+p],b=rgb_gradient[2*pc.pixels+p];
        precise float x=input_float(r)*bg(0,p);checked(x);
        precise float y=input_float(g)*bg(1,p);checked(y);
        precise float z=input_float(b)*bg(2,p);checked(z);
        precise float xy=x+y;checked(xy);
        precise float dt=xy+z;checked(dt);
        if(pc.has_alpha!=0){dt=dt-input_float(auxiliary_alpha[p]);checked(dt);}
        image_gradient[4*p]=r;image_gradient[4*p+1]=g;image_gradient[4*p+2]=b;
        image_gradient[4*p+3]=asuint(dt);
    }
}
#endif
