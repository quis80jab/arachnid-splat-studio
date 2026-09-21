// Handwritten Objective-C++ execution/oracle harness. No CUDAM runtime claim.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <algorithm>

static void emit(NSDictionary* d) {
    NSData* data = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    puts([[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding].UTF8String);
}

int main(int argc, const char* argv[]) { @autoreleasepool {
    if (argc != 3) { fprintf(stderr, "usage: metal_probe shader.metal warp|vector\n"); return 2; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { emit(@{@"status":@"no_metal_device"}); return 3; }
    NSString* path = [NSString stringWithUTF8String:argv[1]];
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) { emit(@{@"status":@"source_read_failed", @"error":err.description}); return 4; }
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.fastMathEnabled = NO;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { emit(@{@"status":@"metal_compile_failed", @"device":dev.name, @"error":err.description}); return 5; }
    bool warp = strcmp(argv[2], "warp") == 0;
    id<MTLFunction> fn = [lib newFunctionWithName:warp ? @"probe" : @"vector_depth"];
    id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pipe) { emit(@{@"status":@"pipeline_failed", @"error":err.description}); return 6; }
    emit(@{@"status":@"metal_pipeline_created", @"device":dev.name,
           @"registry_id":@(dev.registryID), @"unified_memory":@(dev.hasUnifiedMemory),
           @"thread_execution_width":@(pipe.threadExecutionWidth),
           @"max_total_threads_per_threadgroup":@(pipe.maxTotalThreadsPerThreadgroup),
           @"source":path, @"host_harness":@"handwritten Objective-C++"});
    if (warp && pipe.threadExecutionWidth != 32) { emit(@{@"status":@"unsupported_simd_width"}); return 7; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    bool mismatch = false;
    if (warp) {
        const char* names[] = {"ballot", "all", "any", "shuffle", "shuffle_up", "shuffle_down", "shuffle_xor"};
        for (uint32_t count : {32u, 64u, 96u}) for (uint32_t mode = 0; mode < 3; ++mode) {
            size_t words = size_t(count) * 7;
            id<MTLBuffer> out = [dev newBufferWithLength:(words + 16) * 4 options:MTLResourceStorageModeShared];
            auto dst = (uint32_t*)out.contents;
            for (size_t i = 0; i < words + 16; ++i) dst[i] = 0xdeadbeef;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe]; [enc setBuffer:out offset:0 atIndex:0];
            [enc setBytes:&mode length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(count,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { emit(@{@"status":@"gpu_failed", @"error":cb.error.description ?: @"unknown"}); return 8; }
            NSMutableDictionary* fails = [NSMutableDictionary dictionary];
            NSMutableDictionary* first = [NSMutableDictionary dictionary];
            uint32_t total = 0;
            for (uint32_t j = 0; j < 7; ++j) {
                uint32_t bad = 0;
                for (uint32_t tid = 0; tid < count; ++tid) {
                    uint32_t lane = tid % 32;
                    uint32_t group = tid / 32;
                    uint32_t mask = 0; for (uint32_t i = 0; i < 32; ++i) if (mode == 1 || (mode == 2 && (i + group) % 3 == 0)) mask |= (1u << i);
                    // Boundary shuffle values are excluded: CUDA defines source
                    // out of range differently; this tests only valid source lanes.
                    if ((j == 4 && lane == 0) || (j == 5 && lane == 31)) continue;
                    uint32_t expect[] = {mask, uint32_t(mask == UINT32_MAX), uint32_t(mask != 0), 100 + (group * 32 + 7) * 3,
                                         100 + (tid - 1) * 3, 100 + (tid + 1) * 3, 100 + (group * 32 + (lane ^ 1)) * 3};
                    if (dst[tid * 7 + j] != expect[j]) {
                        if (bad == 0) first[@(names[j])] = @{@"tid":@(tid), @"actual":@(dst[tid*7+j]), @"expected":@(expect[j])};
                        ++bad;
                    }
                }
                fails[@(names[j])] = @(bad); total += bad;
            }
            bool guardOK = true; for (size_t i = words; i < words + 16; ++i) guardOK &= dst[i] == 0xdeadbeef;
            emit(@{@"status": total == 0 && guardOK ? @"numerical_pass" : @"numerical_fail", @"kind":@"warp", @"count":@(count),
                   @"predicate_mode":@(mode), @"mismatches":fails, @"first_mismatch":first, @"guard_ok":@(guardOK),
                   @"simd_groups_per_threadgroup":@(count/32), @"checked_outputs":@(count*7-count/16),
                   @"gpu_elapsed_seconds":@(cb.GPUEndTime - cb.GPUStartTime), @"command_buffer_completed":@YES});
            mismatch |= total != 0 || !guardOK;
        }
    } else {
        for (uint32_t count : {1u, 31u, 32u, 33u, 127u, 257u, 1025u}) {
            size_t bytes = (size_t(count) + 16) * 4;
            id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            auto pa = (float*)a.contents; auto pb = (float*)b.contents; auto pc = (float*)out.contents;
            for (uint32_t i = 0; i < count + 16; ++i) { pa[i] = (int(i % 37) - 18) * 0.125f; pb[i] = (int(i % 19) - 9) * 0.0625f; pc[i] = -9999; }
            id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe]; [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&count length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((count+63)/64,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { emit(@{@"status":@"gpu_failed", @"error":cb.error.description ?: @"unknown"}); return 9; }
            uint32_t bad = 0; float maxErr = 0;
            for (uint32_t i = 0; i < count; ++i) { float expected = pa[i] * 0.25f + pb[i]; float e = std::abs(pc[i] - expected); maxErr = std::max(maxErr,e); bad += !std::isfinite(pc[i]) || e != 0; }
            bool guardOK = true; for (uint32_t i = count; i < count + 16; ++i) guardOK &= pc[i] == -9999;
            emit(@{@"status":bad == 0 && guardOK ? @"numerical_pass" : @"numerical_fail", @"kind":@"handwritten_vector_control",
                   @"count":@(count), @"mismatches":@(bad), @"max_abs_error":@(maxErr), @"guard_ok":@(guardOK),
                   @"gpu_elapsed_seconds":@(cb.GPUEndTime - cb.GPUStartTime), @"command_buffer_completed":@YES});
            mismatch |= bad != 0 || !guardOK;
        }
    }
    return mismatch ? 10 : 0;
}}
