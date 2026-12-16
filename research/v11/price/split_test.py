"""A four-child failure of submodularity at strictly positive smooth widths.

The inequalities used to prove the sign are all on integers and fractions.
Natural log widths are used. Their common conversion to bits preserves the sign.
Standard library only, Python 3.10+.
"""
from fractions import Fraction as F
from itertools import product
from math import prod,log2
from pathlib import Path
import json

Q=2**84
TARGET=F(3,2)
def groups(mask,delta):
    out=[]
    for free,sign in zip(mask,[1,-1],strict=True):
        s=(1+sign*delta)/2
        t=(1-sign*delta)/4
        out.extend([(1,s,0),(1,0,t)] if free else [(2,s,t)])
    return out

def locate(group,l):
    # x=exp(width)-1, lambda=l/Q, D=s/x+t/x^2.
    # k*x^3=lambda*(1+x)*(s*x+2t). The ratio x^3/((1+x)(s*x+2t))
    # is increasing. With x=m/Q, the denominators Q^3 cancel.
    k,s,t=group
    a=s.numerator*t.denominator
    b=t.numerator*s.denominator
    w=k*s.denominator*t.denominator
    def sign(m):
        return w*m**3-l*(Q+m)*(a*m+2*b*Q)
    lo,hi=0,Q
    while sign(hi)<0:hi*=2
    while hi-lo>1:
        mid=(lo+hi)//2
        if sign(mid)<0:lo=mid
        else:hi=mid
    assert lo>0 and sign(lo)<0<=sign(hi)
    return F(lo,Q),F(hi,Q)

def bounds(mask,delta):
    gs=groups(mask,delta)
    def stats(l,side):
        x=[locate(g,l)[side]for g in gs]
        d=sum(s/y+t/y**2 for (k,s,t),y in zip(gs,x,strict=True))
        p=prod((1+y)**g[0] for g,y in zip(gs,x,strict=True))
        return d,p
    # D strictly decreases and the product strictly increases in lambda.
    lo,hi=Q//4,4*Q
    while hi-lo>1:
        mid=(lo+hi)//2
        if stats(mid,1)[0]>TARGET:lo=mid
        else:hi=mid
    while stats(hi,0)[0]>=TARGET:hi+=1
    dl,pl=stats(lo,1)
    dh,ph=stats(hi,0)
    assert dl>TARGET>dh and lo<hi
    return stats(lo,0)[1],stats(hi,1)[1]

def interval(a,b,digits=17):
    scale=10**digits
    def dec(n):return str(n//scale)+'.'+str(n%scale).zfill(digits)
    return [dec(int(a*scale)),dec(-((-b*scale)//1))]
def example(delta):
    b={str(i)+str(j):bounds((i,j),delta)for i,j in product([0,1],repeat=2)}
    u,v,w,z=[b[k]for k in ('01','10','00','11')]
    lo=u[0]*v[0]/(w[1]*z[1])
    hi=u[1]*v[1]/(w[0]*z[0])
    assert 1<lo<=hi
    # For r>=1, (r-1)/r <= log r <= r-1. These two estimates
    # suffice to check the small-imbalance coefficient without floating point.
    if delta==F(1,100000):
        assert abs((1-1/lo)/delta**2-F(8,465))<F(1,10**8)
        assert abs((hi-1)/delta**2-F(8,465))<F(1,10**8)
    return dict(delta=str(delta),product_bounds={k:interval(*v)for k,v in b.items()},
                ratio_bounds=interval(lo,hi),approx_interaction_bits=log2(float(lo)),
                nat_coefficient_bounds=interval((1-1/lo)/delta**2,(hi-1)/delta**2))
def check():
    out=[example(F(1,k)) for k in (4,100,100000)]
    assert F(out[0]['ratio_bounds'][0])>1
    return out
if __name__=='__main__':
    out=check()
    Path(__file__).with_name('split_test.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out[0],indent=2))

