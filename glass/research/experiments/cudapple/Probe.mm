// Handwritten native Metal support harness. NO handwritten Metal shader.
// CPU oracle compiles the exact original .cu bodies with simulated CUDA indices.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdio>
#include <stdexcept>

struct Dim { unsigned x=0,y=0,z=0; };
static Dim blockIdx, blockDim, threadIdx;
#define __global__
#include "source/src/examples/vector_add.cu"
#include "kernels/depth_affine.cu"
#undef __global__

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, NSString* path, NSString* name) {
    NSError* error=nil;
    NSString* source=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
    require(source != nil, error ? error.localizedDescription.UTF8String : "missing shader");
    MTLCompileOptions* options=[MTLCompileOptions new];
    options.fastMathEnabled=NO;
    options.languageVersion=MTLLanguageVersion2_4;
    id<MTLLibrary> library=[device newLibraryWithSource:source options:options error:&error];
    require(library != nil, error ? error.localizedDescription.UTF8String : "compile failed");
    id<MTLFunction> fn=[library newFunctionWithName:name];
    require(fn != nil, "kernel function missing");
    id<MTLComputePipelineState> result=[device newComputePipelineStateWithFunction:fn error:&error];
    require(result != nil, error ? error.localizedDescription.UTF8String : "pipeline failed");
    return result;
}

int main(int argc, char** argv) { @autoreleasepool {
    try {
        require(argc==4,"usage: Probe VECTOR.metal DEPTH.metal OUTPUT.json");
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        require(device != nil,"no Metal GPU");
        require([device.name containsString:@"Apple"],"probe requires Apple GPU");
        id<MTLCommandQueue> queue=[device newCommandQueue];
        require(queue != nil,"command queue failed");
        auto vectorPipeline=pipeline(device,@(argv[1]),@"vectorAdd");
        auto depthPipeline=pipeline(device,@(argv[2]),@"depthAffine");
        NSMutableArray* cases=[NSMutableArray new];
        const int sizes[]={0,1,17,255,256,257,1003,4099,65539};
        const int groupSizes[]={32,64,256};
        const float coefficients[][2]={{1.25f,-0.25f},{-0.5f,2.0f},{1.003f,-0.017f}};
        const size_t guard=64;
        const float sentinel=123456.75f;
        uint64_t checked=0, guardsChecked=0, totalMismatches=0, exact=0;
        double maxError=0;
        for (int kind=0;kind<2;kind++) for (int n:sizes) for (int group:groupSizes)
        for (int config=0;config<(kind ? 3 : 1);config++) {
            @autoreleasepool {
                auto state=kind ? depthPipeline : vectorPipeline;
                require(group <= state.maxTotalThreadsPerThreadgroup,"group exceeds device capability");
                // Even n=0 dispatches one guarded group; padding checks detect writes.
                size_t groups=std::max(1,(n+group-1)/group), dispatched=groups*group;
                size_t count=guard+dispatched+guard;
                std::vector<float> a(count), b(count), reference(count,sentinel);
                for (size_t j=0;j<count;j++) {
                    int i=int(j)-int(guard);
                    a[j]=float(((i+101)*37)%2003-1001)/32.0f;
                    b[j]=float(((i+77)*61)%1009-504)/64.0f;
                    if (kind) {
                        a[j]=float(((i+101)*37)%4001+1)/113.0f;
                        if (i%7==0) a[j]=0.0f;
                        else if (i%11==0) a[j]=-0.125f*float(i%9+1);
                    }
                }
                float scale=coefficients[config][0], bias=coefficients[config][1];
                blockDim.x=group;
                for (size_t i=0;i<dispatched;i++) {
                    blockIdx.x=i/group; threadIdx.x=i%group;
                    if (kind) depthAffine(a.data()+guard,reference.data()+guard,n,scale,bias);
                    else vectorAdd(a.data()+guard,b.data()+guard,reference.data()+guard,n);
                }
                auto ab=[device newBufferWithBytes:a.data() length:count*sizeof(float) options:MTLResourceStorageModeShared];
                auto bb=[device newBufferWithBytes:b.data() length:count*sizeof(float) options:MTLResourceStorageModeShared];
                std::vector<float> initial(count,sentinel);
                auto out=[device newBufferWithBytes:initial.data() length:count*sizeof(float) options:MTLResourceStorageModeShared];
                require(ab && bb && out,"buffer allocation failed");
                auto command=[queue commandBuffer];
                auto encoder=[command computeCommandEncoder];
                require(command && encoder,"command creation failed");
                command.label=kind ? @"Original CUDA depthAffine translated by stock CUDApple" : @"Upstream CUDA vectorAdd translated by stock CUDApple";
                [encoder setComputePipelineState:state];
                [encoder setBuffer:ab offset:guard*sizeof(float) atIndex:0];
                uint32_t gpuN=n;
                if (kind) {
                    [encoder setBuffer:out offset:guard*sizeof(float) atIndex:1];
                    [encoder setBytes:&gpuN length:sizeof(gpuN) atIndex:2];
                    [encoder setBytes:&scale length:sizeof(scale) atIndex:3];
                    [encoder setBytes:&bias length:sizeof(bias) atIndex:4];
                } else {
                    [encoder setBuffer:bb offset:guard*sizeof(float) atIndex:1];
                    [encoder setBuffer:out offset:guard*sizeof(float) atIndex:2];
                    [encoder setBytes:&gpuN length:sizeof(gpuN) atIndex:3];
                }
                [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
                [encoder endEncoding];
                auto start=std::chrono::steady_clock::now();
                [command commit]; [command waitUntilCompleted];
                double wallMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                require(command.status==MTLCommandBufferStatusCompleted,"GPU command failed");
                require(command.error==nil,"GPU command reported an error");
                auto actual=static_cast<const float*>(out.contents);
                uint64_t mismatches=0, guardMismatches=0, zeroMismatches=0, zeros=0, negatives=0, bitExact=0;
                double caseMax=0;
                NSMutableArray* examples=[NSMutableArray new];
                for (size_t j=0;j<count;j++) {
                    bool active=j>=guard && j<guard+size_t(n);
                    if (!active) {
                        guardsChecked++;
                        if (actual[j]!=sentinel) guardMismatches++;
                        continue;
                    }
                    checked++;
                    if (memcmp(&actual[j],&reference[j],sizeof(float))==0) bitExact++;
                    double error=fabs(double(actual[j])-double(reference[j]));
                    caseMax=std::max(caseMax,error);
                    double tolerance=2e-6+2e-6*fabs(double(reference[j]));
                    if (!std::isfinite(actual[j]) || error>tolerance) {
                        mismatches++;
                        if (examples.count<8) [examples addObject:@{@"index":@(j-guard),@"gpu":@(actual[j]),@"cpu":@(reference[j])}];
                    }
                    if (kind && a[j]==0.0f) { zeros++; if(actual[j]!=0.0f) zeroMismatches++; }
                    if (kind && a[j]<0.0f) { negatives++; if(actual[j]!=0.0f) zeroMismatches++; }
                }
                bool inputsUnchanged=memcmp(ab.contents,a.data(),count*sizeof(float))==0 && memcmp(bb.contents,b.data(),count*sizeof(float))==0;
                bool pass=!mismatches && !guardMismatches && !zeroMismatches && inputsUnchanged;
                totalMismatches+=mismatches+guardMismatches+zeroMismatches+(inputsUnchanged?0:1);
                exact+=bitExact; maxError=std::max(maxError,caseMax);
                [cases addObject:@{@"kernel":kind?@"depthAffine":@"vectorAdd",@"n":@(n),@"threads_per_group":@(group),
                    @"dispatched_threads":@(dispatched),@"scale":@(scale),@"bias":@(bias),@"checked_active_elements":@(n),
                    @"checked_guard_elements":@(count-n),@"bit_exact_elements":@(bitExact),@"mismatches":@(mismatches),
                    @"guard_mismatches":@(guardMismatches),@"zero_invalid_count":@(zeros),@"negative_invalid_count":@(negatives),
                    @"invalid_output_mismatches":@(zeroMismatches),@"inputs_unchanged":@(inputsUnchanged),@"max_abs_error":@(caseMax),
                    @"command_status":@(command.status),@"gpu_ms":@((command.GPUEndTime-command.GPUStartTime)*1000.0),
                    @"submit_wait_ms":@(wallMs),@"pass":@(pass),@"mismatch_examples":examples}];
            }
        }
        NSDictionary* result=@{@"schema_version":@1,@"pass":@(totalMismatches==0),@"backend":@"native Apple Metal",
            @"device":@{@"name":device.name,@"registry_id":@(device.registryID),@"unified_memory":@(device.hasUnifiedMemory),
                @"low_power":@(device.lowPower),@"removable":@(device.removable),@"supports_apple7":@([device supportsFamily:MTLGPUFamilyApple7]),
                @"supports_metal3":@([device supportsFamily:MTLGPUFamilyMetal3]),@"max_buffer_length":@(device.maxBufferLength),
                @"recommended_max_working_set":@(device.recommendedMaxWorkingSetSize),@"thread_execution_width":@(vectorPipeline.threadExecutionWidth),
                @"max_threads_per_group":@(vectorPipeline.maxTotalThreadsPerThreadgroup)},
            @"os":NSProcessInfo.processInfo.operatingSystemVersionString,@"active_cpu_count":@(NSProcessInfo.processInfo.activeProcessorCount),
            @"shader_source":@"Unedited stock CUDApple-generated MSL; runtime compilation MSL 2.4, fastMathEnabled=false",
            @"cpu_oracle":@"Exact input CUDA bodies compiled as C++ with synthetic blockIdx/blockDim/threadIdx; -ffp-contract=off",
            @"tolerance":@"abs_error <= 2e-6 + 2e-6 * abs(cpu); guards and invalid outputs must equal exactly",
            @"case_count":@(cases.count),@"elements_compared":@(checked),@"guard_elements_compared":@(guardsChecked),
            @"bit_exact_elements":@(exact),@"total_mismatches":@(totalMismatches),@"max_abs_error":@(maxError),@"cases":cases};
        NSError* error=nil;
        NSData* json=[NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys error:&error];
        require(json != nil,"JSON serialization failed");
        require([json writeToFile:@(argv[3]) options:NSDataWritingAtomic error:&error],"JSON write failed");
        printf("device=%s cases=%lu elements=%llu guards=%llu mismatches=%llu max_abs_error=%.9g pass=%s\n",device.name.UTF8String,
            (unsigned long)cases.count,(unsigned long long)checked,(unsigned long long)guardsChecked,(unsigned long long)totalMismatches,maxError,
            totalMismatches==0?"true":"false");
        return totalMismatches==0 ? 0 : 1;
    } catch (const std::exception& e) { fprintf(stderr,"PROBE ERROR: %s\n",e.what()); return 2; }
}}
