// Original bounded NN-adjacent row-sum primitive; no model or trainer claim.
#include <cstdio>
#include <vector>
#include <cmath>
__global__ void arachnid_row_sum(const float* input,float* output,int rows,int cols,int stride) {
    int row=blockIdx.x, tid=threadIdx.x;
    if(row>=rows)return;
    __shared__ float partial[256];
    float value=0.0f;
    for(int j=tid;j<cols;j+=256)value+=input[row*stride+j];
    partial[tid]=value;__syncthreads();
    for(int step=128;step>0;step/=2) {
        if(tid<step)partial[tid]+=partial[tid+step];
        __syncthreads();
    }
    if(tid==0)output[row]=partial[0];
}
#define CHECK(expr) do {cudaError_t s=(expr);if(s!=cudaSuccess){std::fprintf(stderr,"FAIL: %s %s\n",#expr,cudaGetErrorString(s));return 2;}}while(0)
int main() {
    const int shapes[][2]={{17,0},{19,37},{131,257},{65,1031},{1025,769}};
    int failures=0;
    for(int ci=0;ci<5;++ci) {
        int rows=shapes[ci][0],cols=shapes[ci][1],stride=cols+13;
        std::vector<float> input(rows*stride,-9876.0f),expected(rows,0.0f),out(rows+32,-12345.0f);
        for(int r=0;r<rows;++r) {double sum=0;
            for(int j=0;j<cols;++j) {float x=float(((r*131+j*17)%71)-35)/32.0f;input[r*stride+j]=x;sum+=double(x);}
            expected[r]=float(sum);
        }
        float *di=nullptr,*dout=nullptr;CHECK(cudaMalloc(&di,input.size()*sizeof(float)));CHECK(cudaMalloc(&dout,out.size()*sizeof(float)));
        CHECK(cudaMemcpy(di,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dout,out.data(),out.size()*sizeof(float),cudaMemcpyHostToDevice));
        arachnid_row_sum<<<rows+3,256>>>(di,dout,rows,cols,stride);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out.data(),dout,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
        int fail=0;for(int i=0;i<rows;++i)if(!std::isfinite(out[i])||out[i]!=expected[i]){if(fail<4)std::fprintf(stderr,"MISMATCH row %d actual %g expected %g\n",i,out[i],expected[i]);++fail;}
        for(size_t i=rows;i<out.size();++i)if(out[i]!=-12345.0f)++fail;
        failures+=fail;std::printf("REDUCTION_RESULT {\"case\":%d,\"rows\":%d,\"cols\":%d,\"stride\":%d,\"failures\":%d,\"comparison\":\"exact dyadic sums\",\"shared_bytes\":1024,\"threads\":256}\n",ci,rows,cols,stride,fail);std::fflush(stdout);
        CHECK(cudaFree(di));CHECK(cudaFree(dout));
    }
    std::printf("%s: bounded row-sum shared-memory reduction\n",failures?"FAIL":"PASS");return failures?1:0;
}
