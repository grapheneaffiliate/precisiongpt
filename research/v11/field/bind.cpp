#include "packed.hpp"
#include <omp.h>
extern "C" int mask_dot(int n,int m,int k,int threads,const uint8_t*w,const float*x,float*y) {
    if(n<1||m<1||k<32||k%32||threads<1)return 1;
    auto codes=levelq::activate(x,n,k);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<m;i++)masked::row(w+size_t(i)*(k/32)*18,codes.data(),n,m,k,0.f,y+i);
    return 0;
}
extern "C" int mask_decode(int groups,const uint8_t*w,float*y){
    if(groups<1)return 1;
    for(int i=0;i<groups;i++){
        const uint8_t* b=w+size_t(i)*18;
        auto a=masked::unpack(b);
        alignas(32) int8_t r[32];
        _mm256_store_si256((__m256i*)r,a);
        float s=masked::scale(*b);
        for(int j=0;j<32;j++) {
            if(masked::level(b,j)!=r[j])return 2;
            y[i*32+j]=s*r[j];
        }
    }
    return 0;
}
