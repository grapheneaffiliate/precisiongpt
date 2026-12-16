#pragma once
#include <cstdint>
#include <immintrin.h>

// A group is 18 bytes. A positive scale in a restricted binary16 grid,
// one mask byte, and 32 four-bit integers. Bits 0..4 choose a Walsh
// row, bit 5 negates it, bits 6..7 select a quadratic form over GF(4).
// These tables depend only on this formula and contain no learned data.
namespace masked {
inline constexpr int product(int a,int b) {
    const int u=a&1,v=a>>1,w=b&1,z=b>>1;
    return (u*w ^ v*z) | ((u*z ^ v*w ^ v*z)<<1); // x^2+x+1
}
inline constexpr int parity(int i){
    i^=i>>4; i^=i>>2; return (i^(i>>1))&1;
}
inline constexpr int sign(int mask,int i){
    return 1 - 2*(parity((mask&31)&i) ^ ((mask>>5)&1) ^
                   parity((mask>>6)&product(i&3,(i>>2)&3)));
}
struct Offsets {
    alignas(64) int8_t offset[256][32];
    constexpr Offsets():offset{}{
        for(int c=0;c<256;c++)for(int j=0;j<32;j++)
            offset[c][j]=int8_t(-30+sign(c,j));
    }
};
inline constexpr Offsets offsets={};
inline float scale(unsigned index){
    return _cvtsh_ss(static_cast<uint16_t>(index<<6));
}
inline int code(const uint8_t*w,int i) {
    return (w[2+(i&15)]>>(i<16 ? 0:4))&15;
}
inline int level(const uint8_t*w,int i){
    return 4*code(w,i)+offsets.offset[w[1]][i];
}
inline void unroll(const uint8_t*w,float*dst){
    const float s=scale(w[0]);
    for(int i=0;i<32;i++)dst[i]=s*level(w,i);
}
inline __m256i unpack(const uint8_t*w) {
    const __m128i x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+2));
    const __m256i q=_mm256_set_m128i(_mm_srli_epi16(x,4),x);
    const __m256i v=_mm256_and_si256(_mm256_slli_epi16(q,2),_mm256_set1_epi8(60));
    const __m256i off=_mm256_load_si256(reinterpret_cast<const __m256i*>(offsets.offset[w[1]]));
    return _mm256_add_epi8(v,off);
}
}

