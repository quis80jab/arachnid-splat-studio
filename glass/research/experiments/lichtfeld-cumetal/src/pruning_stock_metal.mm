// Executes the metallib compiled from the COMPLETE UNCHANGED LF pruning TU.
// This is a direct Metal test harness, not the LichtFeld host runtime.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pruning_fixture.hpp"

static void require(bool condition,const char* why) {
    if(!condition){std::fprintf(stderr,"FAIL %s\n",why);std::exit(1);}
}
int main(int argc,char**argv) { @autoreleasepool {
    require(argc==2,"expected stock metallib path");
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();require(device!=nil,"no Metal device");
    std::printf("DEVICE %s\n",device.name.UTF8String);
    NSError* error=nil;
    id<MTLLibrary> library=[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
    if(!library)std::fprintf(stderr,"%s\n",error.description.UTF8String);
    require(library!=nil,"load stock library");
    NSArray<NSString*>* names=@[@"_ZN3lfs8training7pruning24compute_dead_mask_kernelEPKfS3_Phmf",
                               @"_ZN3lfs8training7pruning38compute_near_zero_rotation_mask_kernelEPKfPhm"];
    id<MTLComputePipelineState> pipelines[2];
    for(int k=0;k<2;++k) {
        id<MTLFunction> fn=[library newFunctionWithName:names[k]];require(fn!=nil,"kernel missing");
        pipelines[k]=[device newComputePipelineStateWithFunction:fn error:&error];
        require(pipelines[k]!=nil,"pipeline failed");require(pipelines[k].maxTotalThreadsPerThreadgroup>=256,"block too large");
    }
    id<MTLCommandQueue> queue=[device newCommandQueue];require(queue!=nil,"command queue");
    size_t total=0;
    for(size_t n:fixture::sizes) {
        fixture::Case c(n);
        const size_t ob=c.opacity.size()*4,rb=c.rotation.size()*4,mb=c.dead.size();
        id<MTLBuffer> op=[device newBufferWithBytes:c.opacity.data() length:ob options:MTLResourceStorageModeShared];
        id<MTLBuffer> rot=[device newBufferWithBytes:c.rotation.data() length:rb options:MTLResourceStorageModeShared];
        id<MTLBuffer> dead=[device newBufferWithLength:mb options:MTLResourceStorageModeShared];
        id<MTLBuffer> near=[device newBufferWithLength:mb options:MTLResourceStorageModeShared];
        require(op&&rot&&dead&&near,"buffer allocation");
        std::memset(dead.contents,fixture::poison,mb);std::memset(near.contents,fixture::poison,mb);
        for(int k=0;k<2;++k) {
            id<MTLCommandBuffer> cb=[queue commandBuffer];id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            require(cb&&enc,"command objects");[enc setComputePipelineState:pipelines[k]];
            if(k==0) {
                [enc setBuffer:op offset:0 atIndex:0];[enc setBuffer:rot offset:0 atIndex:1];
                [enc setBuffer:dead offset:fixture::guard atIndex:2];[enc setBytes:&n length:8 atIndex:3];
                [enc setBytes:&fixture::min_opacity length:4 atIndex:4];
            } else {
                [enc setBuffer:rot offset:0 atIndex:0];[enc setBuffer:near offset:fixture::guard atIndex:1];
                [enc setBytes:&n length:8 atIndex:2];
            }
            NSUInteger blocks=(n+255)/256+(n==0);
            [enc dispatchThreadgroups:MTLSizeMake(blocks,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.error)std::fprintf(stderr,"%s\n",cb.error.description.UTF8String);
            require(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"GPU completion failed");
            require(cb.GPUEndTime>cb.GPUStartTime&&cb.GPUStartTime>0,"invalid GPU timestamps");
            std::printf("METAL_GPU_PROVENANCE device=\"%s\" kernel=%s n=%zu completed=true duration_ns=%.0f\n",
                device.name.UTF8String,names[k].UTF8String,n,(cb.GPUEndTime-cb.GPUStartTime)*1e9);
        }
        require(!std::memcmp(op.contents,c.opacity.data(),ob)&&!std::memcmp(rot.contents,c.rotation.data(),rb),"input mutated");
        c.verify(static_cast<uint8_t*>(dead.contents),static_cast<uint8_t*>(near.contents));total+=n*2;
    }
    std::printf("PASS LICHTFELD_STOCK_METALLIB outputs=%zu cases=8 dispatches=16\n",total);
} }
