"""Certificate for the sharp worst-case weighted approximation by the 256 masks.
The --build flag uses SciPy only to propose witnesses. Default is integer replay.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, math
root=Path(__file__).resolve().parent

def mul(x,y):
    z=(x*(y&1))^((x*2)*(y>>1))
    return z^7 if z>=4 else z

def word(c,j):
    return (((c&15)&j).bit_count()+(c>>4)+((c>>5)&mul(j&3,j>>2)).bit_count())%2

def mask(c):
    return sum(word(c,i)<<i for i in range(16))

bits=[mask(c)for c in range(128)]
A=[[1-2*((a>>i)&1)for i in range(16)]for a in bits]
full=(1<<16)-1

def actions():
    xy=[(j&3,j>>2)for j in range(16)]
    gen=[[(1^x)+4*y for x,y in xy],
         [y+4*x for x,y in xy],
         [mul(2,x)+4*y for x,y in xy],
         [(x^y)+4*y for x,y in xy],
         [mul(x,x)+4*mul(y,y) for x,y in xy]]
    for perm in gen:
        assert sorted(perm)==list(range(16))
        assert {permute(perm,b)for b in bits}==set(bits)
    return gen

def permute(perm,S):return sum(1<<h for j,h in enumerate(perm)if S>>j&1)

def classes():
    assert len(set(bits))==128 and all((x^y)in bits for x in bits for y in bits)
    gens=actions()
    rep={}
    for S in range(full+1):
        if S in rep:continue
        todo=[S];rep[S]=S
        while todo:
            T=todo.pop()
            for p in gens:
                U=permute(p,T)
                if U not in rep:rep[U]=S;todo.append(U)
    assert len(rep)==65536
    return rep

def cases(S):
    sub=sorted({a&S for a in bits})
    done=set()
    z=S
    while True:
        if z not in done:
            done.update(z^a for a in sub)
            yield z
        if not z:break
        z=(z-1)&S
    assert len(done)==2**S.bit_count()

def digits(S,z):
    return [0 if not (S>>i)&1 else 1-2*((z>>i)&1) for i in range(16)]

def propose(v):
    import numpy as np
    from scipy.optimize import linprog
    r=linprog(-np.array(v,dtype=float),A_ub=A,b_ub=np.ones(128),bounds=(None,None),method='highs')
    assert r.success
    y=[F(-float(x)).limit_denominator(100000)for x in r.ineqlin.marginals]
    x=[F(float(t)).limit_denominator(100000) for t in r.x]
    d=math.lcm(*(q.denominator for q in x+y))
    return [d,[int(q*d) for q in x],[[i,int(q*d)]for i,q in enumerate(y)if q]]

def check(v,w):
    d,x,coeff=w
    assert type(d)==int and d>0 and len(x)==16 and all(type(z)==int for z in x)
    assert all(type(a)==int and 0<=a<128 and type(h)==int and h>0 for a,h in coeff)
    assert all(sum(a*b for a,b in zip(u,x))<=d for u in A)
    assert all(sum(h*A[a][j]for a,h in coeff)==d*v[j] for j in range(16))
    value=sum(h for a,h in coeff)
    assert sum(a*b for a,b in zip(v,x))==value
    return F(value,d)

def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    opt=ap.parse_args()
    file=root/'cover.json'
    rows=[]if opt.build else json.loads(file.read_text())['proofs']
    # A direct extremizer with all 32 entries nonzero.
    example=[1-2*((((x>>4)&x)^((x>>2)&(x>>3)))&1)for x in range(32)]
    rows32=[a+[t*w for w in a]for a in A for t in (-1,1)]
    assert max(sum(v*w for v,w in zip(example,a)) for a in rows32)==8
    rep=classes();score={};fit={};j=0
    for S in sorted(set(rep.values())):
        score[S]=F(-1)
        for z in cases(S):
            v=digits(S,z)
            if opt.build:rows.append(propose(v))
            value=check(v,rows[j])
            if score[S]<value:score[S]=value;fit[S]=j
            j+=1
        print(f'{S:04x}',S.bit_count(),score[S],j,flush=True)
    assert j==len(rows)
    maximum,T=max((score[S]+score[rep[full^S]],S)for S in score)
    assert maximum==4
    U=rep[full^T]
    total=dict(classes=len(score),cases=j,maximum=str(maximum),fraction=str(1/maximum),
               endpoints=[T,U],proof_ids=[fit[T],fit[U]])
    archive=dict(summary=total,proofs=rows)
    if opt.build:file.write_text(json.dumps(archive,separators=(',',':'))+'\n')
    else:assert json.loads(file.read_text())==archive
    print(total)
if __name__=='__main__':main()
