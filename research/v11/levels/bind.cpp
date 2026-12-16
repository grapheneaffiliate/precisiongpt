#include "levelkern.hpp"
#include <omp.h>
extern "C" int dotpair(int n,int m,int k,int t,const uint8_t*w,const float*x,float*y){
    if(n<1||m<1||k<64||k%64||t<1)return 1;
    auto codes=levelq::activate(x,n,k);
    #pragma omp parallel for schedule(static) num_threads(t)
    for(int i=0;i<m;i++){
        levelq::row(w+size_t(i)*(k/32)*18,codes.data(),n,m,k,0.f,y+i);
    }
    return 0;
}
extern "C" int checkpair(int m,int k,const uint8_t*w){
    return levelq::valid(w,size_t(m)*k/32*18)?1:0;
}
extern "C" int unpackpair(int m,int k,const uint8_t*w,float*y){
    if(k<64||k%64)return 1;
    for(size_t j=0;j<size_t(m)*k/64;j++){
        auto pair=levelq::read(w+36*j);
        alignas(32) int8_t arr[64];
        _mm256_store_si256((__m256i*)arr,pair.q0);
        _mm256_store_si256((__m256i*)(arr+32),pair.q1);
        for(int i=0;i<64;i++)y[64*j+i]=arr[i]*(i<32?pair.s0:pair.s1);
    }
    return 0;
}

