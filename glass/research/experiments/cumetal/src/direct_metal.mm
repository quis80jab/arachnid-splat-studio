#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include "fixture.hpp"
int main(int argc,char** argv) { @autoreleasepool {
    if(argc!=2 && argc!=3) {std::fprintf(stderr,"usage: direct_metal kernel.metallib [depth-prefix]\n");return 2;}
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    if(!device) {std::fprintf(stderr,"FAIL: no Metal GPU\n");return 2;}
    std::printf("DEVICE backend=direct_metal name=\"%s\" registry_id=%llu\n",device.name.UTF8String,device.registryID); std::fflush(stdout);
    NSError* error=nil;
    id<MTLLibrary> library=[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
    if(!library) {std::fprintf(stderr,"FAIL: library %s\n",error.description.UTF8String);return 2;}
    id<MTLFunction> fn=[library newFunctionWithName:@"arachnid_deproject_direct"];
    id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:fn error:&error];
    if(!pipeline) {std::fprintf(stderr,"FAIL: pipeline %s\n",error.description.UTF8String);return 2;}
    id<MTLCommandQueue> queue=[device newCommandQueue]; size_t total_fail=0;
    for(int ci=argc==3?6:0;ci<(argc==3?7:6);++ci) { @autoreleasepool {
        Case c=cases[ci%6]; Params p=params(c); auto input=make_input(c);
        if(argc==3 && !load_real_fixture(argv[2],c,p,input)) {std::fprintf(stderr,"FAIL: real fixture load\n");return 2;}
        size_t n=size_t(c.width)*c.height;
        if(c.block>pipeline.maxTotalThreadsPerThreadgroup) return 2; std::vector<float> output(4*n+guard_count,guard),expected(output.size(),guard);
        std::vector<double> cpu_times;
        for(int r=0;r<7;++r) {auto t=std::chrono::steady_clock::now();scalar_oracle(input,expected,p);cpu_times.push_back(milliseconds(t,std::chrono::steady_clock::now()));}
        id<MTLBuffer> di=[device newBufferWithBytes:input.data() length:input.size()*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dout=[device newBufferWithBytes:output.data() length:output.size()*sizeof(float) options:MTLResourceStorageModeShared];
        if(!di||!dout||!queue) return 2;
        std::printf("CASE_BEGIN %d\n",ci);std::fflush(stdout);
        std::vector<double> warm,gpu_times; double transfer_ms=0;
        for(int r=0;r<10;++r) { @autoreleasepool {
            auto t=std::chrono::steady_clock::now();
            if(r==9) std::memcpy(di.contents,input.data(),input.size()*sizeof(float));
            id<MTLCommandBuffer> command=[queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:di offset:0 atIndex:0]; [encoder setBuffer:dout offset:0 atIndex:1];
            [encoder setBytes:&p length:sizeof(p) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake((n+c.block-1)/c.block,1,1) threadsPerThreadgroup:MTLSizeMake(c.block,1,1)];
            [encoder endEncoding];[command commit];[command waitUntilCompleted];
            bool success=command.status==MTLCommandBufferStatusCompleted && command.error==nil;
            double gpu_ms=(command.GPUEndTime-command.GPUStartTime)*1000;
            if(r==9) {std::memcpy(output.data(),dout.contents,output.size()*sizeof(float));transfer_ms=milliseconds(t,std::chrono::steady_clock::now());}
            if(r>=2 && r<9) {warm.push_back(milliseconds(t,std::chrono::steady_clock::now()));gpu_times.push_back(gpu_ms);}
            std::fprintf(stderr,"DIRECT_METAL_PROVENANCE case=%d iteration=%d kernel=arachnid_deproject_direct device=apple_gpu launch_success=%s gpu_duration_ns=%.0f\n",ci,r,success?"true":"false",gpu_ms*1e6);
            if(!success || !(gpu_ms>0)) {std::fprintf(stderr,"FAIL: Metal completion/timing %s\n",command.error.description.UTF8String);return 2;}
        }}
        Validation v=validate(output,expected,n);total_fail+=v.failures+v.guard_failures;
        report("direct_metal",ci,c,v,warm,cpu_times,transfer_ms,gpu_times);
    }}
    std::printf("%s: ARACHNID direct Metal deprojection all cases\n",total_fail?"FAIL":"PASS");return total_fail?1:0;
}}
