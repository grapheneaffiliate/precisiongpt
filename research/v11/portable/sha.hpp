#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <sstream>
#include <iomanip>
// One-shot SHA-256 for local artifacts and token vectors. See prepare.py for constants.
#include "constants.hpp"
inline std::string sha256(const void* bytes, size_t n){
    uint32_t state[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto rot=[](uint32_t x,int r){return (x>>r)|(x<<(32-r));};
    auto data=static_cast<const uint8_t*>(bytes);
    const uint64_t len=uint64_t(n)*8;
    for(size_t off=0,limit=((n+72)/64)*64;off<limit;off+=64){
        uint8_t block[64]={};
        if(off<n)std::memcpy(block,data+off,n-off<64?n-off:64);
        if(off<=n&&n<off+64)block[n-off]=0x80;
        if(off+64==limit)for(int i=0;i<8;i++)block[63-i]=uint8_t(len>>(8*i));
        uint32_t w[64];
        for(int i=0;i<16;i++){
            const auto* b=block+4*i;
            w[i]=(uint32_t(b[0])<<24)|(uint32_t(b[1])<<16)|(uint32_t(b[2])<<8)|b[3];
        }
        for(int i=16;i<64;i++){
            uint32_t x=w[i-15],y=w[i-2];
            w[i]=w[i-16]+(rot(x,7)^rot(x,18)^(x>>3))+w[i-7]+(rot(y,17)^rot(y,19)^(y>>10));
        }
        auto [a,b,c,d,e,f,g,h]=state;
        for(int i=0;i<64;i++){
            uint32_t t=h+(rot(e,6)^rot(e,11)^rot(e,25))+((e&f)^((~e)&g))+round_const[i]+w[i];
            uint32_t u=(rot(a,2)^rot(a,13)^rot(a,22))+((a&b)^(a&c)^(b&c));
            h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
        }
        state[0]+=a;state[1]+=b;state[2]+=c;state[3]+=d;
        state[4]+=e;state[5]+=f;state[6]+=g;state[7]+=h;
    }
    std::ostringstream s;s<<std::hex<<std::setfill('0');
    for(auto x:state)s<<std::setw(8)<<x;
    return s.str();
}
