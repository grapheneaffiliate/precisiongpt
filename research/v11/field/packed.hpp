#pragma once
#include "patterns.hpp"
#include "../levels/levelkern.hpp"

namespace masked {
template<int B>
inline void tile(const uint8_t*w,const levelq::Q8*x,float*dst,int blocks,int m,float bias) {
    __m256 y[B];for(int i=0;i<B;i++)y[i]=_mm256_setzero_ps();
    for(int g=0;g<blocks;g++){
        const uint8_t* p=w+g*18;
        const auto a=unpack(p);
        const auto u=_mm256_abs_epi8(a);
        const float s=scale(p[0]);
        for(int i=0;i<B;i++){
            y[i]=levelq::accum(y[i],a,u,s,x[i*blocks+g]);
        }
    }
    for(int i=0;i<B;i++)dst[size_t(i)*m]=levelq::total(y[i])+bias;
}
inline void row(const uint8_t*w,const levelq::Q8*x,int n,int m,int k,float bias,float*dst){
    const int blocks=k/32;
    int i=0;
    for(;i+8<=n;i+=8)masked::tile<8>(w,x+i*blocks,dst+size_t(i)*m,blocks,m,bias);
    for(;i<n;i++)masked::tile<1>(w,x+i*blocks,dst+size_t(i)*m,blocks,m,bias);
}
}

