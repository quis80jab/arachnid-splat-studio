// Original ARACHNID bounded RGB-D deprojection qualification fixture.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>
struct Case { int width, height, stride, block; float scale; };
static const Case cases[] = {
    {1,1,4,32,1.0f/1024.0f}, {37,1,48,96,1.0f/1024.0f},
    {1031,1,1044,160,1.0f/1024.0f}, {640,480,653,256,0.001f},
    {641,479,654,192,1.0f/1024.0f}, {1920,1080,1933,256,0.001f}
};
struct Params { int width,height,stride; float scale,bias,fx,fy,cx,cy,max_z; };
static Params params(const Case& c) { return {c.width,c.height,c.stride,c.scale,-0.125f,525.0f,523.5f,(c.width-1)*0.5f,(c.height-1)*0.5f,8.0f}; }
static constexpr float guard = -12345.0f;
static constexpr size_t guard_count = 128;
static std::vector<float> make_input(const Case& c) {
    std::vector<float> d(size_t(c.stride)*c.height, -999.0f);
    for(int y=0;y<c.height;++y) for(int x=0;x<c.width;++x) {
        int i=y*c.width+x; float v=float(256+(i*37)%7500);
        switch(i%29) {
            case 0:v=0;break; case 1:v=-1;break;
            case 2:v=std::numeric_limits<float>::quiet_NaN();break;
            case 3:v=std::numeric_limits<float>::infinity();break;
            case 4:v=-std::numeric_limits<float>::infinity();break;
            case 5:v=65535;break; case 6:v=10000;break;
            case 7:v=16;break; case 8:v=128;break;
            case 9:v=8320;break;
        }
        d[size_t(y)*c.stride+x]=v;
    }
    return d;
}
// Separate host implementation, with vectorization and contraction disabled.
// Double precision camera arithmetic rounded to float is the scalar CPU oracle.
__attribute__((noinline)) static void scalar_oracle(const std::vector<float>& d, std::vector<float>& out, const Params& p) {
#pragma clang loop vectorize(disable) interleave(disable)
    for(int i=0;i<p.width*p.height;++i) {
        int x=i%p.width, y=i/p.width;
        double raw=d[size_t(y)*p.stride+x];
        double z=raw*double(p.scale)+double(p.bias);
        bool valid=std::isfinite(raw) && raw>0 && raw<65535 && z>0 && z<double(p.max_z);
        out[4*i+0]=valid?float((double(x)-p.cx)*z/double(p.fx)):0.0f;
        out[4*i+1]=valid?float((double(y)-p.cy)*z/double(p.fy)):0.0f;
        out[4*i+2]=valid?float(z):0.0f;
        out[4*i+3]=valid?1.0f:0.0f;
    }
}
struct Validation { size_t checked=0, invalid=0, failures=0, guard_failures=0; double max_abs=0; };
static Validation validate(const std::vector<float>& actual,const std::vector<float>& expected,size_t n) {
    Validation v; v.checked=4*n;
    for(size_t i=0;i<n;++i) {
        if(expected[4*i+3]==0) ++v.invalid;
        for(size_t k=0;k<4;++k) {
            size_t a=4*i+k; double err=std::abs(double(actual[a])-double(expected[a]));
            if(std::isfinite(err)) v.max_abs=std::max(v.max_abs,err);
            bool ok=std::isfinite(actual[a]) && ((k==3 || expected[4*i+3]==0)? actual[a]==expected[a] : err<=2e-5+2e-6*std::abs(double(expected[a])));
            if(!ok) { if(v.failures<5) std::fprintf(stderr,"MISMATCH pixel=%zu channel=%zu actual=%.9g expected=%.9g\n",i,k,actual[a],expected[a]); ++v.failures; }
        }
    }
    for(size_t a=4*n;a<actual.size();++a) if(actual[a]!=guard) ++v.guard_failures;
    return v;
}
static double milliseconds(std::chrono::steady_clock::time_point a,std::chrono::steady_clock::time_point b) { return std::chrono::duration<double,std::milli>(b-a).count(); }
static double median(std::vector<double> x) { std::sort(x.begin(),x.end()); return x[x.size()/2]; }
static void report(const char* backend,int index,const Case& c,const Validation& v,const std::vector<double>& warm_ms,const std::vector<double>& cpu_ms,double transfer_ms,const std::vector<double>& gpu_ms={}) {
    std::printf("RESULT {\"backend\":\"%s\",\"case\":%d,\"width\":%d,\"height\":%d,\"stride\":%d,\"block\":%d,\"elements\":%d,\"checked_float_components\":%zu,\"invalid_pixels\":%zu,\"failures\":%zu,\"guard_failures\":%zu,\"max_abs_error\":%.9g,\"warm_dispatch_sync_median_ms\":%.9g,\"cpu_scalar_median_ms\":%.9g,\"copy_roundtrip_with_launch_ms\":%.9g,\"warm_samples\":%zu,\"gpu_median_ms\":%.9g}\n",backend,index,c.width,c.height,c.stride,c.block,c.width*c.height,v.checked,v.invalid,v.failures,v.guard_failures,v.max_abs,median(warm_ms),median(cpu_ms),transfer_ms,warm_ms.size(),gpu_ms.empty()?-1:median(gpu_ms));
    std::fflush(stdout);
}

static bool load_real_fixture(const char* prefix,Case& c,Params& p,std::vector<float>& input) {
    std::string base(prefix); FILE* f=std::fopen((base+".params").c_str(),"rb");
    if(!f) return false;
    bool ok=std::fread(&p,1,sizeof(p),f)==sizeof(p) && std::fgetc(f)==EOF; std::fclose(f);
    if(!ok || p.width<1 || p.height<1 || p.stride<p.width || size_t(p.stride)*p.height>8*1024*1024 || !(p.fx>0) || !(p.fy>0))return false;
    c={p.width,p.height,p.stride,160,p.scale};input.resize(size_t(p.stride)*p.height);
    f=std::fopen((base+".f32").c_str(),"rb");if(!f)return false;
    ok=std::fread(input.data(),sizeof(float),input.size(),f)==input.size() && std::fgetc(f)==EOF;std::fclose(f);return ok;
}
