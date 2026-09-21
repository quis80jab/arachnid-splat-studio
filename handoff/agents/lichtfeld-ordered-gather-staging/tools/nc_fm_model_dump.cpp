// CPU model of the sm_75 --use_fast_math lowering of consistency_stats/grad kernels
// (worker diagnostic, not part of the repo). Reads the frozen CUDA fixtures + the
// measured tables + an Apple comparison report, then classifies every differing word.
// Build: clang++ -std=c++23 -O1 -ffp-contract=off -I<repo>/tests -I/opt/homebrew/include nc_fm_model.cpp
#include "mac_normal_consistency_cuda_fixture.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>
namespace cf=mac_normal_consistency_cuda_fixture;
using json=nlohmann::json;
static std::vector<uint32_t> RCP,SQE,SQO,RSE,RSO;
static int MODE_RSQ_NR=0,MODE_RSQ_ND=0,MODE_RSQ_SCALE=0;static int S_T=0,S_X=0,S_D=0,S_G=0,S_GX=0,S_GY=0;static bool FIT=false,FAST=false;static std::string DUMP_CASE;static long DUMP_PIXEL=-1;static std::string DUMP_ALL;
static int MODE_SQRT=0;   // 0 table, 1 ieee sqrtf, 2 x*rsqrt-free ... (diagnostic switches)
static int MODE_DIV=0;    // 0 table rcp, 1 ieee division
static int MODE_DOT=0;    // 0 PTX fma pattern, 1 plain mul/add
static int MODE_GN=0;     // 0 fma(nr_scale,diff,seed), 1 add(seed, mul)
static int MODE_LOSS=0;   // 0 fma64, 1 mul+add
static uint32_t bits(float f){return std::bit_cast<uint32_t>(f);} static float val(uint32_t b){return std::bit_cast<float>(b);}
static float ftz(float x){uint32_t b=bits(x);return (b&0x7f800000u)==0?val(b&0x80000000u):x;}
static float rcp_sm75(float b){uint32_t ub=bits(b),sign=ub&0x80000000u,e=(ub>>23)&255u,m=ub&0x7fffffu;
    if(e==0u)return val(sign|0x7f800000u);if(e==255u)return m==0u?val(sign):b;
    uint32_t r=RCP[m];int re=int((r>>23)&255u)-(int(e)-127);if(re<=0)return val(sign);if(re>=255)return val(sign|0x7f800000u);
    return val(sign|(uint32_t(re)<<23)|(r&0x7fffffu));}
static float sqrt_sm75(float x){uint32_t ux=bits(x),sign=ux&0x80000000u,e=(ux>>23)&255u,m=ux&0x7fffffu;
    if(e==0u)return val(sign);if(e==255u||sign)return sign?val(0x7fffffffu):x;
    int k=int(e)-127,parity=k&1,half=(k-parity)/2;uint32_t r=parity?SQO[m]:SQE[m];
    return val((uint32_t(int((r>>23)&255u)+half)<<23)|(r&0x7fffffu));}
static float rsqrt_sm75(float x){uint32_t ux=bits(x),e=(ux>>23)&255u,m=ux&0x7fffffu;if(e==0u)return val(0x7f800000u);if(e==255u)return 0.f;
    int k=int(e)-127,parity=k&1,half=(k-parity)/2;uint32_t r=parity?RSO[m]:RSE[m];return val((uint32_t(int((r>>23)&255u)-half)<<23)|(r&0x7fffffu));}
static float mul(float a,float b){return ftz(ftz(a)*ftz(b));}
static float add(float a,float b){return ftz(ftz(a)+ftz(b));}
static float divv(float a,float b){return MODE_DIV?ftz(ftz(a)/ftz(b)):mul(a,rcp_sm75(ftz(b)));}
static float rcp1(float b){return MODE_DIV?ftz(1.f/ftz(b)):rcp_sm75(ftz(b));}
static float root(float x){return MODE_SQRT?ftz(std::sqrt(ftz(x))):ftz(sqrt_sm75(ftz(x)));}
static float fmac(float a,float b,float c){return ftz(std::fma(ftz(a),ftz(b),ftz(c)));}
struct V3{float x,y,z;};
static float dot3(V3 a,V3 b){return MODE_DOT?add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z)):fmac(a.z,b.z,fmac(a.x,b.x,mul(a.y,b.y)));}
static V3 scaled(V3 a,float s){return {mul(a.x,s),mul(a.y,s),mul(a.z,s)};}
static V3 difference(V3 a,V3 b){return {add(a.x,-b.x),add(a.y,-b.y),add(a.z,-b.z)};}
// a*b - c*d per ptxas contraction hypothesis: 0 none, 1 fuse a*b (c*d rounded), 2 fuse c*d (a*b rounded)
static float msub(float a,float b,float c,float d,int site){return site==1?fmac(a,b,-mul(c,d)):site==2?fmac(-c,d,mul(a,b)):add(mul(a,b),-mul(c,d));}
static V3 cross3s(V3 a,V3 b,int site){return {msub(a.y,b.z,a.z,b.y,site),msub(a.z,b.x,a.x,b.z,site),msub(a.x,b.y,a.y,b.x,site)};}
static V3 cross3(V3 a,V3 b){return cross3s(a,b,0);}
// n - cos*m per hypothesis: 0 sub(n, mul), 1 fma(-cos, m, n)
static V3 nmc(V3 n,float c,V3 m,int site){auto f=[&](float nn,float mm){return site?fmac(-c,mm,nn):add(nn,-mul(c,mm));};return {f(n.x,m.x),f(n.y,m.y),f(n.z,m.z)};}
static V3 tangent(float ep,V3 rp,float em,V3 rm,int site){return {msub(ep,rp.x,em,rm.x,site),msub(ep,rp.y,em,rm.y,site),add(mul(ep,rp.z),-mul(em,rm.z))};}
struct Sample{bool active=false;float aw=0,cosine=0,nr_norm=0,nraw_norm=0,sign=0,normsq=0,nr_normsq=0;V3 nr{},nd{},tx{},ty{};float e[4]{},a[4]{};};
struct Case{const cf::Case* c;int w,h;size_t n;float fx,fy,cx,cy,weight;std::vector<float> normal,depth,alpha,roi;};
static V3 ray(const Case& k,int x,int y){return {divv(add(add(float(x),.5f),-k.cx),k.fx),divv(add(add(float(y),.5f),-k.cy),k.fy),1};}
static bool expected_depth(const Case& k,size_t i,float& e,float& a){a=ftz(k.alpha[i]);float d=ftz(k.depth[i]);e=0;
    if(!std::isfinite(a)||!std::isfinite(d)||a<.5f)return false;e=divv(std::max(d,0.f),a);return e>=1e-6f;}
static Sample sample(const Case& k,size_t p){Sample s;int x=int(p%k.w),y=int(p/k.w);
    if(x<=0||y<=0||x>=k.w-1||y>=k.h-1)return s;float ec,ac;if(!expected_depth(k,p,ec,ac))return s;
    size_t nb[4]={p+1,p-1,p+size_t(k.w),p-size_t(k.w)};float jump=mul(.05f,ec);
    for(int j=0;j<4;++j){if(!expected_depth(k,nb[j],s.e[j],s.a[j]))return s;if(std::fabs(add(s.e[j],-ec))>jump)return s;}
    s.tx=tangent(s.e[0],ray(k,x+1,y),s.e[1],ray(k,x-1,y),S_T);s.ty=tangent(s.e[2],ray(k,x,y+1),s.e[3],ray(k,x,y-1),S_T);
    V3 raw=cross3s(s.tx,s.ty,S_X);float normsq=dot3(raw,raw);if(normsq<1e-24f)return s;
    s.sign=dot3(raw,ray(k,x,y))>0?-1.f:1.f;s.nraw_norm=root(normsq);s.normsq=normsq;s.nd=scaled(raw,MODE_RSQ_ND?mul(s.sign,rsqrt_sm75(ftz(normsq))):divv(s.sign,s.nraw_norm));
    V3 nn{ftz(k.normal[p]),ftz(k.normal[k.n+p]),ftz(k.normal[2*k.n+p])};if(!std::isfinite(nn.x)||!std::isfinite(nn.y)||!std::isfinite(nn.z))return s;
    s.nr_normsq=dot3(nn,nn);s.nr_norm=root(s.nr_normsq);if(s.nr_norm<.1f)return s;s.nr=scaled(nn,MODE_RSQ_NR?rsqrt_sm75(ftz(s.nr_normsq)):rcp1(s.nr_norm));s.cosine=dot3(s.nd,s.nr);
    s.aw=ac;if(k.c->weighted){float w=ftz(k.roi[p]);s.aw=std::isfinite(w)&&w>0?mul(ac,w):0;}if(s.aw==0)return s;s.active=true;return s;}
// Pinned reductions on IEEE double (sd_* is bit-exact IEEE binary64).
static double warp_reduce(std::array<double,32>& v){for(int off=16;off>0;off/=2){auto o=v;for(int l=0;l<32;++l)v[l]=o[l]+o[l^off];}return v[0];}
static double block_reduce(const std::array<double,256>& vals){std::array<double,8> ws{};for(int w=0;w<8;++w){std::array<double,32> v;for(int l=0;l<32;++l)v[l]=vals[w*32+l];ws[w]=warp_reduce(v);}
    std::array<double,32> v{};for(int l=0;l<32;++l)v[l]=l<8?ws[l]:0.0;return warp_reduce(v);}
struct Model{std::vector<uint32_t> gn,gd,ga;uint32_t loss;std::array<uint32_t,5> finals;std::vector<Sample> samples;std::vector<std::array<std::array<float,2>,4>> contrib;std::vector<int> contributors;std::vector<double> perthread_loss;};
static Model run(const Case& k,const std::vector<uint32_t>& seed_n,const std::vector<uint32_t>& seed_d,const std::vector<uint32_t>& seed_a){
    Model m;size_t n=k.n;uint32_t groups=uint32_t(std::min((n+255)/256,size_t(1024)));m.samples.resize(n);for(size_t p=0;p<n;++p)m.samples[p]=sample(k,p);
    // stats: per-thread sequential sums, then block reduce per group
    std::vector<double> pa(groups),pc(groups),pcos(groups);
    for(uint32_t g=0;g<groups;++g){std::array<double,256> ta{},tc{},tcos{};for(uint32_t t=0;t<256;++t){for(size_t p=g*256+t;p<n;p+=size_t(groups)*256){const auto& s=m.samples[p];if(!s.active)continue;
        ta[t]+=double(s.aw);tc[t]+=1.0;tcos[t]=std::fma(double(s.aw),double(s.cosine),tcos[t]);}}pa[g]=block_reduce(ta);pc[g]=block_reduce(tc);pcos[g]=block_reduce(tcos);}
    auto finalize=[&](const std::vector<double>& part){std::array<double,256> t{};for(uint32_t i=0;i<groups;++i)t[i%256]+=part[i];return block_reduce(t);};
    double sa=finalize(pa),cnt=finalize(pc),sc=finalize(pcos);bool valid=cnt>=64.0&&sa>=16.0;
    float inv=valid?float(double(ftz(k.weight))/std::fmax(sa,1.0)):0.f;
    m.finals={valid?bits(1.f):0u,bits(ftz(float(sa))),bits(ftz(float(cnt))),bits(sa>0?ftz(float(sc/sa)):0.f),bits(ftz(inv))};
    inv=ftz(inv);
    m.gn=seed_n;m.gd=seed_d;m.ga=seed_a;m.contrib.assign(n,{});m.contributors.assign(n,0);
    std::vector<double> ploss(groups);m.perthread_loss.assign(size_t(groups)*256,0.0);
    for(uint32_t g=0;g<groups;++g){std::array<double,256> tl{};for(uint32_t t=0;t<256;++t)for(size_t p=g*256+t;p<n;p+=size_t(groups)*256){const auto& s=m.samples[p];if(!s.active||inv==0)continue;
        tl[t]=MODE_LOSS?tl[t]+(1.0-double(s.cosine))*double(s.aw):std::fma(1.0-double(s.cosine),double(s.aw),tl[t]);
        float gw=mul(inv,s.aw);float nr_scale=MODE_RSQ_SCALE?mul(-gw,rsqrt_sm75(ftz(s.nr_normsq))):divv(-gw,s.nr_norm);V3 gdv=nmc(s.nd,s.cosine,s.nr,S_D);
        for(int c=0;c<3;++c){size_t at=c*n+p;float sd=val(seed_n[at]);float comp=c==0?gdv.x:c==1?gdv.y:gdv.z;m.gn[at]=bits(MODE_GN?add(sd,mul(comp,nr_scale)):fmac(nr_scale,comp,sd));}
        V3 gr=scaled(nmc(s.nr,s.cosine,s.nd,S_G),MODE_RSQ_SCALE?mul(mul(-gw,s.sign),rsqrt_sm75(ftz(s.normsq))):divv(mul(-gw,s.sign),s.nraw_norm));V3 gx=cross3s(s.ty,gr,S_GX),gy=cross3s(gr,s.tx,S_GY);int x=int(p%k.w),y=int(p/k.w);
        float ge[4]={dot3(gx,ray(k,x+1,y)),-dot3(gx,ray(k,x-1,y)),dot3(gy,ray(k,x,y+1)),-dot3(gy,ray(k,x,y-1))};
        for(int j=0;j<4;++j){float ia=rcp1(s.a[j]);m.contrib[p][j]={mul(ge[j],ia),mul(mul(-ge[j],s.e[j]),ia)};}}
        for(uint32_t t=0;t<256;++t)m.perthread_loss[g*256+t]=tl[t];ploss[g]=block_reduce(tl);}
    double ls=finalize(ploss);m.loss=bits(mul(inv,ftz(float(ls))));
    // gather in Apple order: centers left,right,above,below
    for(size_t p=0;p<n;++p){size_t x=p%k.w,y=p/k.w;size_t centers[4]={x>0?p-1:p,x+1<size_t(k.w)?p+1:p,y>0?p-size_t(k.w):p,y+1<size_t(k.h)?p+size_t(k.w):p};bool ex[4]={x>0,x+1<size_t(k.w),y>0,y+1<size_t(k.h)};
        float db=val(seed_d[p]),ab=val(seed_a[p]);for(int j=0;j<4;++j)if(ex[j]&&m.samples[centers[j]].active&&inv!=0){++m.contributors[p];db=add(db,m.contrib[centers[j]][j][0]);ab=add(ab,m.contrib[centers[j]][j][1]);}
        m.gd[p]=bits(db);m.ga[p]=bits(ab);}
    return m;}
// Can some summation order of the contributions onto the seed reproduce the CUDA word?
static bool order_explains(float seed,std::vector<float> terms,uint32_t want){std::sort(terms.begin(),terms.end(),[](float a,float b){return bits(a)<bits(b);});
    do{float s=seed;for(float t:terms)s=add(s,t);if(bits(s)==want)return true;}while(std::next_permutation(terms.begin(),terms.end(),[](float a,float b){return bits(a)<bits(b);}));return false;}
static std::vector<uint32_t> load_table(const char* path){std::ifstream f(path,std::ios::binary);std::vector<uint32_t> v(1u<<23);f.read(reinterpret_cast<char*>(v.data()),v.size()*4);if(!f)throw std::runtime_error(path);return v;}
int main(int argc,char** argv){
    const char* dir="/Users/ben/work/lichtfeld-local-build/training-evidence/sm75-fast-math/";
    RCP=load_table((std::string(dir)+"rcp_table_sm75.f32").c_str());RSE=load_table((std::string(dir)+"rsqrt_even_sm75.f32").c_str());RSO=load_table((std::string(dir)+"rsqrt_odd_sm75.f32").c_str());SQE=load_table((std::string(dir)+"sqrt_even_sm75.f32").c_str());SQO=load_table((std::string(dir)+"sqrt_odd_sm75.f32").c_str());
    std::string report;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--ieee-sqrt")MODE_SQRT=1;else if(a=="--ieee-div")MODE_DIV=1;else if(a=="--plain-dot")MODE_DOT=1;else if(a=="--plain-gn")MODE_GN=1;else if(a=="--plain-loss")MODE_LOSS=1;else if(a.rfind("--sites=",0)==0){std::string v=a.substr(8);S_T=v[0]-48;S_X=v[1]-48;S_D=v[2]-48;S_G=v[3]-48;S_GX=v[4]-48;S_GY=v[5]-48;}else if(a=="--fit")FIT=true;else if(a=="--fast")FAST=true;else if(a=="--rsq-nr")MODE_RSQ_NR=1;else if(a=="--rsq-nd")MODE_RSQ_ND=1;else if(a=="--rsq-scale")MODE_RSQ_SCALE=1;else if(a=="--dump"&&i+2<argc){DUMP_CASE=argv[++i];DUMP_PIXEL=std::atol(argv[++i]);}else if(a=="--dump-all"&&i+1<argc){DUMP_ALL=argv[++i];}else report=a;}
    auto cases=cf::load("/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z/fixtures-run-1.bin",17612836410702631837ull);
    auto cases2=cf::load("/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z/fixtures-run-2.bin",6568609268283255781ull);json dump_all=json::array();
    json rep;if(!report.empty())rep=json::parse(std::ifstream(report));std::map<std::string,json> repcase;if(!report.empty())for(auto& c:rep["cases"])repcase[c["name"]]=c;
    struct Tally{size_t n_local=0,n_apple_mismatch=0,d_single=0,d_multi_order=0,d_multi_unexplained=0,a_single=0,a_multi_order=0,a_multi_unexplained=0,loss=0,diag=0,d_total=0,a_total=0;};
    auto evaluate=[&](bool print){
    Tally total;size_t model_vs_apple_mismatch=0,model_vs_apple_words=0;
    if(print)std::printf("%-36s %8s %8s | %6s %6s %6s | %6s %6s %6s | %4s %4s\n","case","fm-vs-apple","normal","d1","dOrd","dUnex","a1","aOrd","aUnex","loss","diag");
    for(const auto& c:cases){size_t n=size_t(c.height)*c.width;if(n==0||c.dtype!=0||c.route!=0)continue;
        Case k{&c,int(c.width),int(c.height),n,val(c.fx_bits),val(c.fy_bits),val(c.cx_bits),val(c.cy_bits),val(c.weight_bits)};
        if(!std::isfinite(k.weight)||k.weight<0||!std::isfinite(k.fx)||!std::isfinite(k.fy)||!std::isfinite(k.cx)||!std::isfinite(k.cy)||k.fx<=0||k.fy<=0)continue;
        for(auto b:c.normal_bits)k.normal.push_back(val(b));for(auto b:c.depth_bits)k.depth.push_back(val(b));for(auto b:c.alpha_bits)k.alpha.push_back(val(b));for(auto b:c.roi_bits)k.roi.push_back(val(b));
        if(c.name=="finite_huge_depth"||c.name=="finite_huge_normal")continue;
        // Apple words = CUDA repeat-1 words overlaid with the report's appleBits (repeat 1, application 1)
        std::vector<uint32_t> ap_n=c.first_grad_normal_bits,ap_d=c.first_grad_depth_bits,ap_a=c.first_grad_alpha_bits;uint32_t ap_loss=c.loss_bits[0];std::array<uint32_t,5> ap_f{};for(int i=0;i<5;++i)ap_f[i]=c.finals_bits[i];
        if(repcase.count(c.name))for(auto& x:repcase[c.name]["differences"]){if(x["repeat"]!=1||x["application"]!=1)continue;std::string f=x["field"];size_t i=x["index"];uint32_t ab=x["appleBits"];
            if(f=="normal")ap_n[i]=ab;else if(f=="depth")ap_d[i]=ab;else if(f=="alpha")ap_a[i]=ab;else if(f=="loss")ap_loss=ab;else if(f=="diagnostic")ap_f[i]=ab;}
        Model m=run(k,c.seed_normal_bits,c.seed_depth_bits,c.seed_alpha_bits);
        if(!DUMP_ALL.empty()){const cf::Case* c2=nullptr;for(const auto& x:cases2)if(x.name==c.name)c2=&x;if(!c2)throw std::runtime_error("run-2 case missing");
            json jc;jc["name"]=c.name;jc["width"]=k.w;jc["height"]=k.h;jc["applications"]=c.applications;jc["weighted"]=bool(c.weighted);
            jc["seed_depth_bits"]=c.seed_depth_bits;jc["seed_alpha_bits"]=c.seed_alpha_bits;jc["inv_bits"]=m.finals[4];
            jc["cuda1_first_depth"]=c.first_grad_depth_bits;jc["cuda1_first_alpha"]=c.first_grad_alpha_bits;jc["cuda2_first_depth"]=c2->first_grad_depth_bits;jc["cuda2_first_alpha"]=c2->first_grad_alpha_bits;
            jc["cuda1_final_depth"]=c.grad_depth_bits;jc["cuda1_final_alpha"]=c.grad_alpha_bits;jc["cuda2_final_depth"]=c2->grad_depth_bits;jc["cuda2_final_alpha"]=c2->grad_alpha_bits;
            jc["model_depth"]=m.gd;jc["model_alpha"]=m.ga;
            std::vector<int> act(n);std::vector<std::vector<uint32_t>> cb(n,std::vector<uint32_t>(8,0));float inv=val(m.finals[4]);
            for(size_t p=0;p<n;++p){act[p]=(m.samples[p].active&&inv!=0)?1:0;for(int j=0;j<4;++j){cb[p][2*j]=bits(m.contrib[p][j][0]);cb[p][2*j+1]=bits(m.contrib[p][j][1]);}}
            jc["active"]=act;jc["contrib_bits"]=cb;dump_all.push_back(jc);}
        if(c.name==DUMP_CASE&&DUMP_PIXEL>=0){size_t p=size_t(DUMP_PIXEL);const auto& s=m.samples[p];float inv=val(m.finals[4]);float gw=mul(inv,s.aw);float nr_scale=divv(-gw,s.nr_norm);V3 gdv=nmc(s.nd,s.cosine,s.nr,S_D);
            std::printf("DUMP %s pixel %zu active=%d aw=%08x cos=%08x nr_norm=%08x nr_normsq=%08x nraw_norm=%08x normsq=%08x sign=%g inv=%08x gw=%08x nr_scale=%08x\n  nd=%08x %08x %08x nr=%08x %08x %08x diff=%08x %08x %08x\n",c.name.c_str(),p,s.active,bits(s.aw),bits(s.cosine),bits(s.nr_norm),bits(s.nr_normsq),bits(s.nraw_norm),bits(s.normsq),s.sign,bits(inv),bits(gw),bits(nr_scale),bits(s.nd.x),bits(s.nd.y),bits(s.nd.z),bits(s.nr.x),bits(s.nr.y),bits(s.nr.z),bits(gdv.x),bits(gdv.y),bits(gdv.z));
            for(int ch=0;ch<3;++ch){size_t at=ch*n+p;std::printf("  gn[%d] seed=%08x model=%08x cuda=%08x apple=%08x  rcp(sqrt)=%08x rsq=%08x\n",ch,c.seed_normal_bits[at],m.gn[at],c.first_grad_normal_bits[at],ap_n[at],bits(rcp1(s.nr_norm)),bits(rsqrt_sm75(s.nr_normsq)));}}
        Tally t;size_t mism=0,words=0;
        for(size_t i=0;i<3*n;++i){++words;if(m.gn[i]!=ap_n[i])++mism;if(m.gn[i]!=c.first_grad_normal_bits[i])++t.n_local;}
        for(size_t i=0;i<n;++i){++words;if(m.gd[i]!=ap_d[i])++mism;++words;if(m.ga[i]!=ap_a[i])++mism;}
        ++words;if(m.loss!=ap_loss)++mism;for(int i=0;i<5;++i){++words;if(m.finals[i]!=ap_f[i])++mism;}
        if(m.loss!=c.loss_bits[0])++t.loss;for(int i=0;i<5;++i)if(m.finals[i]!=c.finals_bits[i])++t.diag;
        for(size_t p=0;p<n;++p){size_t x=p%k.w,y=p/k.w;size_t centers[4]={x>0?p-1:p,x+1<size_t(k.w)?p+1:p,y>0?p-size_t(k.w):p,y+1<size_t(k.h)?p+size_t(k.w):p};bool ex[4]={x>0,x+1<size_t(k.w),y>0,y+1<size_t(k.h)};
            std::vector<float> td,ta;for(int j=0;j<4;++j)if(ex[j]&&m.samples[centers[j]].active&&m.contributors[p]>0){td.push_back(m.contrib[centers[j]][j][0]);ta.push_back(m.contrib[centers[j]][j][1]);}
            if(m.gd[p]!=c.first_grad_depth_bits[p]){++t.d_total;if(td.size()<=1)++t.d_single;else if(!FAST&&order_explains(val(c.seed_depth_bits[p]),td,c.first_grad_depth_bits[p]))++t.d_multi_order;else ++t.d_multi_unexplained;}
            if(m.ga[p]!=c.first_grad_alpha_bits[p]){++t.a_total;if(ta.size()<=1)++t.a_single;else if(!FAST&&order_explains(val(c.seed_alpha_bits[p]),ta,c.first_grad_alpha_bits[p]))++t.a_multi_order;else ++t.a_multi_unexplained;}}
        model_vs_apple_mismatch+=mism;model_vs_apple_words+=words;
        total.n_local+=t.n_local;total.d_single+=t.d_single;total.d_multi_order+=t.d_multi_order;total.d_multi_unexplained+=t.d_multi_unexplained;total.a_single+=t.a_single;total.a_multi_order+=t.a_multi_order;total.a_multi_unexplained+=t.a_multi_unexplained;total.loss+=t.loss;total.diag+=t.diag;
        if(print&&(mism||t.n_local||t.d_total||t.a_total||t.loss||t.diag))
            std::printf("%-36s %5zu/%-6zu %8zu | %6zu %6zu %6zu | %6zu %6zu %6zu | %4zu %4zu\n",c.name.c_str(),mism,words,t.n_local,t.d_single,t.d_multi_order,t.d_multi_unexplained,t.a_single,t.a_multi_order,t.a_multi_unexplained,t.loss,t.diag);
    }
    if(print)std::printf("TOTAL model-vs-apple mismatching words %zu/%zu; model-vs-CUDA: normal %zu | depth single %zu order %zu unexplained %zu | alpha single %zu order %zu unexplained %zu | loss %zu diag %zu\n",
        model_vs_apple_mismatch,model_vs_apple_words,total.n_local,total.d_single,total.d_multi_order,total.d_multi_unexplained,total.a_single,total.a_multi_order,total.a_multi_unexplained,total.loss,total.diag);
    return total;};
    if(!FIT){evaluate(true);if(!DUMP_ALL.empty()){std::ofstream f(DUMP_ALL);f<<dump_all.dump()<<"\n";std::printf("dumped %zu cases to %s\n",dump_all.size(),DUMP_ALL.c_str());}return 0;}
    FAST=true;
    for(int t=0;t<3;++t)for(int x=0;x<3;++x)for(int d=0;d<2;++d)for(int g=0;g<2;++g)for(int gx=0;gx<3;++gx)for(int gy=0;gy<3;++gy){S_T=t;S_X=x;S_D=d;S_G=g;S_GX=gx;S_GY=gy;Tally r=evaluate(false);
        std::printf("sites T%d X%d D%d G%d GX%d GY%d : normal %zu depth1 %zu alpha1 %zu loss %zu diag %zu  score %zu\n",t,x,d,g,gx,gy,r.n_local,r.d_single,r.a_single,r.loss,r.diag,r.n_local+r.d_single+r.a_single+r.loss+r.diag);}
    return 0;
}
