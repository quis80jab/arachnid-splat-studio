#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace fixture {
constexpr size_t guard = 64;
constexpr uint8_t poison = 0xa5;
constexpr float min_opacity = 0.05f;
const size_t sizes[] = {0, 1, 37, 255, 256, 257, 1031, 65537};

struct Case {
    size_t n;
    std::vector<float> opacity, rotation;
    std::vector<uint8_t> dead, near_zero;
    explicit Case(size_t count): n(count), opacity(count+16, 17.0f), rotation(count*4+16, 19.0f),
        dead(count+2*guard,poison), near_zero(count+2*guard,poison) {
        const float nan=std::numeric_limits<float>::quiet_NaN();
        const float inf=std::numeric_limits<float>::infinity();
        for (size_t i=0;i<n;++i) {
            float* q=rotation.data()+i*4;
            q[0]=1.0f;q[1]=q[2]=q[3]=0.0f;opacity[i]=0.5f;
            switch (i%20) {
                case 0: opacity[i]=0.0f;break;
                case 1: opacity[i]=min_opacity;break;
                case 2: opacity[i]=std::nextafter(min_opacity,0.0f);break;
                case 3: opacity[i]=std::nextafter(min_opacity,1.0f);break;
                case 4: q[0]=0.0f;break;
                case 5: q[0]=std::nextafter(1e-4f,0.0f);break;
                case 6: q[0]=std::nextafter(1e-4f,1.0f);break;
                case 7: q[0]=q[1]=0x1p-14f;break;
                case 8: q[0]=q[1]=q[2]=0x1p-14f;break;
                case 9: opacity[i]=nan;break;
                case 10: q[0]=nan;break;
                case 11: opacity[i]=nan;q[0]=0.0f;break;
                case 12: opacity[i]=-inf;break;
                case 13: opacity[i]=inf;break;
                case 14: q[0]=inf;break;
                case 15: q[0]=-0.0f;break;
                case 16: q[0]=-1e-5f;break;
                case 17: q[0]=0.125f;q[1]=-0.5f;q[2]=0.75f;q[3]=-0.25f;break;
                case 18: opacity[i]=-1.0f;q[0]=nan;break;
                case 19: q[0]=-1e-4f;break;
            }
            // Independent scalar reference, explicitly rounded float operations.
            // Do not call or transcribe the device kernel as a CPU implementation.
            float magnitude=0.0f;
            for (int j=0;j<4;++j) {
                volatile float squared=q[j]*q[j];
                volatile float next=magnitude+squared;
                magnitude=next;
            }
            near_zero[guard+i]=std::isless(magnitude,1e-8f)?1:0;
            dead[guard+i]=(std::islessequal(opacity[i],min_opacity)||near_zero[guard+i])?1:0;
        }
    }
    void verify(const uint8_t* got_dead,const uint8_t* got_near) const {
        for(size_t i=0;i<dead.size();++i) {
            if(got_dead[i]!=dead[i]||got_near[i]!=near_zero[i]) {
                std::fprintf(stderr,"FAIL n=%zu offset=%zu dead=%u expected=%u near=%u expected=%u\n",
                    n,i,got_dead[i],dead[i],got_near[i],near_zero[i]);std::exit(2);
            }
        }
        std::printf("CASE_PASS n=%zu outputs=%zu guard_bytes=%zu\n",n,n*2,guard*4);
    }
};
}
