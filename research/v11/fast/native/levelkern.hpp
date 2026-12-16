#pragma once
// 64 weights in 36 bytes. Two ordinary finite scale fields identify Q4_0.
// In 3/5 mode the nonfinite-pattern field tags the 3-bit group. It is an
// integer escape word and is never evaluated as a float. AVX2 + FMA + F16C.
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <ggml.h>
#include <ggml-cpu.h>
namespace levelq {
inline uint16_t bits16(const void*p){uint16_t v;std::memcpy(&v,p,2);return v;}
inline bool escape(uint16_t x){return (x&0x7c00u)==0x7c00u;}
inline uint16_t scale3(uint16_t tag,uint16_t mate){
    return uint16_t((tag&0x8000u)|((tag&0x03ffu)<<5)|((mate&3u)<<3));
}
inline uint16_t both(uint16_t tag){
    return uint16_t((tag&0x8000u)|((tag&0x03ffu)<<5));
}
inline uint16_t single(uint16_t tag,uint16_t mate){
    return uint16_t((tag&0x8000u)|((tag&31u)<<10)|((mate&31u)<<5));
}
inline __m256i levels(__m256i indices){
    const __m128i code=_mm_setr_epi8(-87,-66,-51,-39,-29,-20,-12,-4,4,12,20,29,39,51,66,87);
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(code),indices);
}
inline bool valid(const uint8_t*w,size_t length){
    if(length%36u)return false;
    for(size_t j=0;j<length;j+=36){
        auto a=bits16(w+j),b=bits16(w+j+18);
        if(escape(a)&&escape(b)){
            if(escape(both(a))||escape(both(b)))return false;
        }else if(escape(a)){
            if(escape(scale3(a,b))&&escape(single(a,b)))return false;
        }else if(escape(b)){
            if(escape(scale3(b,a))&&escape(single(b,a)))return false;
        }
    }
    return true;
}
struct Pair {__m256i q0,q1;float s0,s1;};
inline __m256i unpack16(const uint8_t*w){
    auto n=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
    auto a=_mm256_set_m128i(_mm_srli_epi16(n,4),n);
    return _mm256_and_si256(a,_mm256_set1_epi8(15));
}
inline Pair read(const uint8_t*w) {
    auto s0=bits16(w),s1=bits16(w+18);
    auto u=unpack16(w+2),v=unpack16(w+20);
    if(!escape(s0)&&!escape(s1)){
        auto shift=_mm256_set1_epi8(8);
        return {_mm256_sub_epi8(u,shift),_mm256_sub_epi8(v,shift),_cvtsh_ss(s0),_cvtsh_ss(s1)};
    }
    if(escape(s0)&&escape(s1))
        return {levels(u),levels(v),_cvtsh_ss(both(s0)),_cvtsh_ss(both(s1))};
    bool flip=escape(s1);
    auto a=flip?v:u,b=flip?u:v;
    uint16_t marker=flip?s1:s0,other=flip?s0:s1;
    if(escape(scale3(marker,other))){
        auto qb=levels(a),qa=_mm256_sub_epi8(b,_mm256_set1_epi8(8));
        auto db=_cvtsh_ss(single(marker,other)),da=_cvtsh_ss(uint16_t(other&0xffe0u));
        return flip?Pair{qa,qb,da,db}:Pair{qb,qa,db,da};
    }
    auto q3=_mm256_sub_epi8(_mm256_and_si256(a,_mm256_set1_epi8(7)),_mm256_set1_epi8(4));
    auto top=_mm256_slli_epi16(_mm256_and_si256(a,_mm256_set1_epi8(8)),1);
    auto q5=_mm256_sub_epi8(_mm256_or_si256(b,top),_mm256_set1_epi8(16));
    uint16_t tag=flip?s1:s0,mate=flip?s0:s1;
    float d3=_cvtsh_ss(scale3(tag,mate)),d5=_cvtsh_ss(uint16_t(mate&0xfffcu));
    return flip?Pair{q5,q3,d5,d3}:Pair{q3,q5,d3,d5};
}
struct Q8 {float d;int8_t q[32];};
inline std::vector<Q8> activate(const float*x,int count,int k){
    const auto* tr=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const int nb=k/32;
    std::vector<Q8> y(size_t(count)*nb);
    std::vector<uint8_t> temp(size_t(nb)*34);
    for(int t=0;t<count;t++){
        tr->from_float(x+size_t(t)*k,temp.data(),k);
        for(int j=0;j<nb;j++){
            auto& a=y[size_t(t)*nb+j];
            a.d=_cvtsh_ss(bits16(temp.data()+34*j));
            std::memcpy(a.q,temp.data()+34*j+2,32);
        }
    }
    return y;
}
inline float total(__m256 v){
    auto s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));return _mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)));
}
inline __m256 accum(__m256 acc,__m256i q,__m256i qabs,float scale,const Q8& y){
    // The linked symmetric Q8_0 encoder clamps to [-127,127].
    auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.q));
    auto u=_mm256_sign_epi8(v,q);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    auto h=_mm256_dpbusd_epi32(_mm256_setzero_si256(),qabs,u);
#else
    auto h=_mm256_madd_epi16(_mm256_maddubs_epi16(qabs,u),_mm256_set1_epi16(1));
#endif
    return _mm256_fmadd_ps(_mm256_set1_ps(scale*y.d),_mm256_cvtepi32_ps(h),acc);
}
template<int B> inline void tile(const uint8_t*w,const Q8* x,float*dst,int blocks,int m,float bias){
    __m256 y[B];for(int i=0;i<B;i++)y[i]=_mm256_setzero_ps();
    for(int g=0;g<blocks;g+=2){
        const auto a=read(w+g*18);
        auto u=_mm256_abs_epi8(a.q0),v=_mm256_abs_epi8(a.q1);
        for(int i=0;i<B;i++){
            const Q8* z=x+i*blocks+g;
            y[i]=accum(accum(y[i],a.q0,u,a.s0,*z),a.q1,v,a.s1,z[1]);
        }
    }
    for(int i=0;i<B;i++)dst[size_t(i)*m]=total(y[i])+bias;
}
inline void row(const uint8_t* w,const Q8* x,int n,int m,int k,float bias,float* out){
    const int blocks=k/32;
    int j=0;
    for(;j+8<=n;j+=8)tile<8>(w,x+size_t(j)*blocks,out+size_t(j)*m,blocks,m,bias);
    if(j+4<=n){tile<4>(w,x+size_t(j)*blocks,out+size_t(j)*m,blocks,m,bias);j+=4;}
    for(;j<n;j++)tile<1>(w,x+size_t(j)*blocks,out+size_t(j)*m,blocks,m,bias);
}
}

