#pragma once
#include "levelkern.hpp"
namespace rowheader {
inline uint16_t get(const uint8_t* p,int j){
    return levelq::bits16(p+(j/2)*144+(j%2)*2);
}
// Called only on width >= 768. Restore the 6 original half fields in place.
// Return false on invalid exponent displacements.
inline bool restore(uint8_t* row){
    uint32_t low=get(row,0)>>15;
    int n=1;
    uint16_t words[6];
    // At one point 41 valid bits can be in flight. Use uint64_t throughout.
    uint64_t bits=low;
    int done=0;
    for(int j=1;j<6;j++){
        bits|=uint64_t(get(row,j))<<n;n+=16;
        if(n<27)continue;
        auto a=uint16_t(bits&0x3fff);
        int exp=int(a>>10)+int((bits>>24)&7)-3;
        if(exp<0||exp>=31)return false;
        words[done++]=a;words[done++]=uint16_t(((bits>>14)&1023)|(exp<<10));
        bits>>=27;n-=27;
    }
    if(done!=6||n!=0)return false;
    for(int j=0;j<6;j++)std::memcpy(row+(j/2)*144+(j%2)*2,&words[j],2);
    return true;
}
}
