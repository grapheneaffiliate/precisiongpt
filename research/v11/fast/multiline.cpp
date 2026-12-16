// Exercise the shipped tokenizer on exact prompt bytes, including newlines.
// Read a byte count followed by a newline, then the specified number of bytes.
#include <iostream>
#include <string>
#include "native/bpe.hpp"
int main(int argc,char**argv) {
    if(argc!=2) return 2;
    precision::BPE bpe(argv[1]);
    int count;
    while(std::cin>>count) {
        if(count<1 || count>1000000 || std::cin.get()!='\n') return 3;
        std::string s(count,'\0');
        if(!std::cin.read(s.data(),count)) return 4;
        for(int id:bpe.encode(s))std::cout<<id<<' ';
        std::cout<<'\n';
    }
    return std::cin.eof()?0:5;
}
