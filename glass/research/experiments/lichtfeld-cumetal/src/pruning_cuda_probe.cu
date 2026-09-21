// Harness around byte-for-byte extracted LichtFeld production kernel definitions.
// This does not link or replace lfs_core diagnostics or CUDA stream management.
#include "pruning_device_exact.cuh"
#include "pruning_fixture.hpp"

static void check(cudaError_t status,const char* expression) {
    if(status!=cudaSuccess) {
        std::fprintf(stderr,"FAIL %s: %s\n",expression,cudaGetErrorString(status));std::exit(1);
    }
}
#define CHECK(x) check((x),#x)

int main() {
    cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,0));
    std::printf("DEVICE %s\n",prop.name);
    size_t total=0;
    for(size_t n:fixture::sizes) {
        fixture::Case c(n);
        float *opacity=nullptr,*rotation=nullptr;
        uint8_t *dead=nullptr,*near_zero=nullptr;
        const size_t ob=c.opacity.size()*sizeof(float),rb=c.rotation.size()*sizeof(float),mb=c.dead.size();
        CHECK(cudaMalloc(&opacity,ob));CHECK(cudaMalloc(&rotation,rb));
        CHECK(cudaMalloc(&dead,mb));CHECK(cudaMalloc(&near_zero,mb));
        CHECK(cudaMemcpy(opacity,c.opacity.data(),ob,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(rotation,c.rotation.data(),rb,cudaMemcpyHostToDevice));
        CHECK(cudaMemset(dead,fixture::poison,mb));CHECK(cudaMemset(near_zero,fixture::poison,mb));
        // n=0 deliberately dispatches a padded block to exercise the kernel bounds guard.
        const unsigned blocks=static_cast<unsigned>((n+255)/256+(n==0));
        lfs::training::pruning::compute_dead_mask_kernel<<<blocks,256>>>(opacity,rotation,dead+fixture::guard,n,fixture::min_opacity);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        lfs::training::pruning::compute_near_zero_rotation_mask_kernel<<<blocks,256>>>(rotation,near_zero+fixture::guard,n);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> gd(mb),gn(mb);
        CHECK(cudaMemcpy(gd.data(),dead,mb,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(gn.data(),near_zero,mb,cudaMemcpyDeviceToHost));
        std::vector<float> read_op(c.opacity.size()),read_q(c.rotation.size());
        CHECK(cudaMemcpy(read_op.data(),opacity,ob,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(read_q.data(),rotation,rb,cudaMemcpyDeviceToHost));
        if(std::memcmp(read_op.data(),c.opacity.data(),ob)||std::memcmp(read_q.data(),c.rotation.data(),rb)) {
            std::fprintf(stderr,"FAIL input mutated\n");return 3;
        }
        c.verify(gd.data(),gn.data());total+=n*2;
        CHECK(cudaFree(opacity));CHECK(cudaFree(rotation));CHECK(cudaFree(dead));CHECK(cudaFree(near_zero));
    }
    std::printf("PASS LICHTFELD_EXACT_PRUNING outputs=%zu cases=8 dispatches=16\n",total);
}
