"""Exhaustive proof of an obstruction for four quadratic Walsh bases in 5 bits.
All calculations are exact. Run with Python and NumPy.
"""
from pathlib import Path
import numpy as np, itertools as it,json

def value(coeff,x,n):
    return sum(((x>>a)&(x>>b)&(coeff>>i))&1
               for i,(a,b)in enumerate(it.combinations(range(n),2)))&1

def flat(coeff):
    v=[1-2*value(coeff,x,4) for x in range(16)]
    walsh=[sum(v[x]*(-1)**((x&a).bit_count())for x in range(16))for a in range(16)]
    return all(abs(t)==4 for t in walsh)

def restrict(coeff,cols):
    # Ignore constant and linear terms. Polarize q at each pair of basis columns.
    return sum((value(coeff,a^b,5)^value(coeff,a,5)^value(coeff,b,5))<<i
               for i,(a,b)in enumerate(it.combinations(cols,2)))

def plane(normal):
    # H is the kernel of the nonzero normal. Use its lowest set bit as pivot.
    pivot=normal&(-normal)
    return [x^(pivot if x&normal else 0) for x in [1,2,4,8,16]if x!=pivot]

def main():
    assert __debug__
    bent=[flat(c)for c in range(64)]
    assert sum(bent)==28
    allowed=np.array([sum(int(bent[a^b] and bent[b])<<b for b in range(64))
                       for a in range(64)],dtype=np.uint64)
    base=[]
    for t in range(1,32):
        cols=plane(t)
        assert len(cols)==4 and not any((k&t).bit_count()%2 for k in cols)
        assert len({int(np.bitwise_xor.reduce([0]+list(p)))for i in range(5)
                    for p in it.combinations(cols,i)})==16
        z=np.zeros(1024,dtype=np.uint8)
        for i in range(10):
            a=restrict(1<<i,cols)
            z[np.arange(1024)&(1<<i)>0]^=a
        base.append(allowed[z])
    # Remove one of four given forms by multiplication. A common change of
    # variables makes the next polar form 0, x0*x1 or x0*x1+x2*x3.
    # Coefficient bits for those terms in lexicographic order are 0 and 7.
    assert list(it.combinations(range(5),2))[7]==(2,3)
    summary={}
    for rank,c in [(0,0),(2,1),(4,129)]:
        covered=np.zeros((1024,1024),dtype=bool)
        for a in base:
            covered|=((a[c]&a[:,None])&a[None,:])!=0
        assert covered.all(),np.argwhere(~covered)[:3]
        summary[rank]=int(covered.sum())
    print(json.dumps(dict(bent=sum(bent),hyperplanes=len(base),verified=summary),indent=2))
if __name__=='__main__':main()
