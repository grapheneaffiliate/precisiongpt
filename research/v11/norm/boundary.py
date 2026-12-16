"""Construct a deliberate counterexample to input-independent superiority.
This is a synthetic stress case, outside the two frozen panels.
"""
from statistics import NormalDist
from fractions import Fraction as F
from pathlib import Path
import json,math
import numpy as np
from cli import encode,decode,draw
from audit import log12,LN2,S

def loglower(x):
    a,b=x.numerator,x.denominator
    e=a.bit_length()-b.bit_length()
    if e>=0:b<<=e
    else:a<<=-e
    if a<b:a<<=1;e-=1
    return log12(a,b)[0]+e*LN2[int(e<0)]

def normalized(v):
    z=[F(float(x)) for x in v]
    total=sum(z)
    return [x/total for x in z]

def rational(packet):
    if packet[:4]==b'PGR2':return normalized(decode(packet))
    labels,mass,levels,codes=draw.read(packet)
    row=[None]*len(labels)
    for i,a in enumerate(normalized(mass)):
        v=[levels[i][k] for k in codes[i]]
        tot=sum(v)
        for j,x in zip(np.flatnonzero(labels==i),v):row[j]=a*F(x,tot)
    assert sum(row)==1
    return row

def example():
    # This source surfaced in a packaging smoke test. Several cut grids
    # were tried after observing it. One feasible table suffices.
    seed=41771
    x=np.random.default_rng(seed).normal(size=4309)
    p=np.exp(x)/np.exp(x).sum()
    xp=normalized(p)
    cuts=[NormalDist(.8,1.5).inv_cdf(i/256)for i in range(1,256)]
    k=np.searchsorted(cuts,x)
    vals=[F(0)]*256
    cnt=[0]*256
    for a,b in zip(k,xp):vals[a]+=b;cnt[a]+=1
    alt=[vals[i]/cnt[i]for i in k]
    assert len(set(alt))<=256 and sum(alt)==1
    def kl(q):
        approx=np.array([float(a)for a in q])
        return float(p@(np.log(p)-np.log(approx)))
    out=dict(seed=seed,n=4309,levels=len(set(alt)),free_table=kl(alt))
    for name in ('closest','unbiased'):
        packet=encode(p,name,67)
        q=rational(packet)
        gap=sum(a*loglower(b/c)for a,b,c in zip(xp,alt,q))
        assert gap>0
        out[name]=dict(kl=kl(q),gap_lower_units96=math.floor(gap),gap_lower=float(math.floor(gap)/S))
    return out

if __name__=='__main__':
    result=example();print(result)
    root=Path(__file__).resolve().parent/'data'
    root.mkdir(exist_ok=True)
    (root/'counterexample.json').write_text(json.dumps(result,indent=2)+'\n')

