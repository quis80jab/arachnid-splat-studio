// Original ARACHNID kernel. Depth is float raw units; output is packed XYZ+valid.
// Invalid raw depth or transformed depth maps to exactly (0,0,0,0).
#include "fixture.hpp"
__global__ void arachnid_deproject(const float* depth,float* xyzv,int width,int height,int stride,float scale,float bias,float fx,float fy,float cx,float cy,float max_z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width*height) return;
    int x=i%width, y=i/width;
    float raw=depth[y*stride+x];
    float z=raw*scale+bias;
    bool valid=raw>0.0f && raw<65535.0f && z>0.0f && z<max_z;
    xyzv[4*i+0]=valid?(float(x)-cx)*z/fx:0.0f;
    xyzv[4*i+1]=valid?(float(y)-cy)*z/fy:0.0f;
    xyzv[4*i+2]=valid?z:0.0f;
    xyzv[4*i+3]=valid?1.0f:0.0f;
}
#define CHECK(expr) do { cudaError_t s=(expr); if(s!=cudaSuccess) {std::fprintf(stderr,"CUDA failure %s: %s\n",#expr,cudaGetErrorString(s));return 2;} } while(0)
int main(int argc,char** argv) {
    if(argc>2) return 2;
    cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop,0));
    std::printf("DEVICE backend=cumetal name=\"%s\"\n",prop.name); std::fflush(stdout);
    size_t total_fail=0;
    for(int ci=argc==2?6:0;ci<(argc==2?7:6);++ci) {
        Case c=cases[ci%6]; Params p=params(c); auto input=make_input(c);
        if(argc==2 && !load_real_fixture(argv[1],c,p,input)) {std::fprintf(stderr,"FAIL: real fixture load\n");return 2;}
        size_t n=size_t(c.width)*c.height; std::vector<float> output(4*n+guard_count,guard), expected(output.size(),guard);
        std::vector<double> cpu_times;
        for(int r=0;r<7;++r) {auto t=std::chrono::steady_clock::now(); scalar_oracle(input,expected,p);cpu_times.push_back(milliseconds(t,std::chrono::steady_clock::now()));}
        float *di=nullptr,*do_=nullptr; CHECK(cudaMalloc(&di,input.size()*sizeof(float))); CHECK(cudaMalloc(&do_,output.size()*sizeof(float)));
        CHECK(cudaMemcpy(di,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(do_,output.data(),output.size()*sizeof(float),cudaMemcpyHostToDevice));
        std::printf("CASE_BEGIN %d\n",ci); std::fflush(stdout);
        std::vector<double> warm;
        for(int r=0;r<9;++r) {
            auto t=std::chrono::steady_clock::now();
            arachnid_deproject<<<(n+c.block-1)/c.block,c.block>>>(di,do_,p.width,p.height,p.stride,p.scale,p.bias,p.fx,p.fy,p.cx,p.cy,p.max_z);
            CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
            if(r>=2) warm.push_back(milliseconds(t,std::chrono::steady_clock::now()));
        }
        auto t=std::chrono::steady_clock::now();
        CHECK(cudaMemcpy(di,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        arachnid_deproject<<<(n+c.block-1)/c.block,c.block>>>(di,do_,p.width,p.height,p.stride,p.scale,p.bias,p.fx,p.fy,p.cx,p.cy,p.max_z);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(output.data(),do_,output.size()*sizeof(float),cudaMemcpyDeviceToHost));
        double transfer_ms=milliseconds(t,std::chrono::steady_clock::now());
        Validation v=validate(output,expected,n); total_fail+=v.failures+v.guard_failures;
        report("cumetal",ci,c,v,warm,cpu_times,transfer_ms);
        CHECK(cudaFree(di)); CHECK(cudaFree(do_));
    }
    std::printf("%s: ARACHNID deprojection all cases\n",total_fail?"FAIL":"PASS");
    return total_fail?1:0;
}
