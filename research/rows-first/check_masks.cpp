#include "patterns.hpp"
#include <cstdio>
int main(){
  for(int m=0; m<256; m++){
    for(int i=0;i<32;i++)std::putchar(masked::sign(m,i)==1?'0':'1');
    std::putchar('\n');
  }
}
