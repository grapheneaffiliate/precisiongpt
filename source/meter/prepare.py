"""Allow the unmodified native loader to accept streams for the paired tool.
Only the path-based input constructor changes. Model inference is identical.
"""
from pathlib import Path
import sys,hashlib
src,dest=map(Path,sys.argv[1:])
t=(src/'runtime.hpp').read_text()
old='''    explicit Model(const std::filesystem::path& path,int threads):team(threads){
        ggml_cpu_init();
        std::ifstream f(path,std::ios::binary);
        need(bool(f),"Could not open model "+path.u8string());'''
new='''    explicit Model(std::istream& f,int threads):team(threads){
        ggml_cpu_init();'''
assert t.count(old)==1
(dest/'input.hpp').write_text(t.replace(old,new))
# Floor of the cube root of p shifted left by 96 bits. Use the low 32 bits.
primes=[]
for i in range(2,312):
    if all(i%p for p in primes):primes.append(i)
assert len(primes)==64
def word(p):
    a,b=0,1<<40
    while b-a>1:
        m=(a+b)//2
        if m**3<=p<<96:a=m
        else:b=m
    return '0x%08x'%(a%2**32)
(dest/'constants.hpp').write_text('static const uint32_t round_const[64]={'+','.join(map(word,primes))+'};\n')
print('Runtime header',hashlib.sha256(t.encode()).hexdigest())
