"""Exact inverse comparison for binary64 source and reconstruction.

Only Python integers are used after reading the source and the proposed tree.
Natural logs carry a uniform outward guard. No trust is placed in the search.
"""
from functools import lru_cache
from pathlib import Path
import json,hashlib,math,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
PROOFS=ROOT.parent/'norm'/'data'
SHIFT=88
SCALE=1<<SHIFT
GRID=14
SIZE=1<<GRID
GUARD=512

def require(b,message='invalid certificate'):
    if not b:raise ValueError(message)

@lru_cache(None)
def node(j):
    """Lower log of j/SIZE with error below two units at scale 2^88."""
    require(SIZE<=j<=2*SIZE)
    # Fixed point at 2^96. Odd powers remain below exact values by <2
    # units by induction since t<=1/3 and the squared ratio loses <1.
    x=j-SIZE;y=j+SIZE
    c=(x*x<<96)//(y*y);power=(x<<96)//y
    val=0
    for k in range(1,66,2):
        val+=(power<<1)//k
        power=power*c>>96
    # 33 terms lose <165 units, the tail <1, discarding eight bits
    # gives an error <1+166/256 units.
    return val>>8

LN2=node(2*SIZE)
def lower_log(a,b=1):
    """Return log(a/b)*2^88 rounded down with error <GUARD, 1<=a/b<2^201."""
    e=(a//b).bit_length()-1
    if not 0<=e<=200 or b<=0:raise ValueError('logarithm outside supported range')
    u=a<<GRID
    base=b<<e
    j=u//base
    v=j*base
    z=((u-v)<<SHIFT)//(u+v)
    c=z*z>>SHIFT
    cubic=z*c>>SHIFT
    return e*LN2+node(j)+2*(z+cubic//3+(cubic*c>>SHIFT)//5)

def exact(x):
    pairs=[float(v).as_integer_ratio() for v in x]
    d=max(y for a,y in pairs)
    w=[a*(d//y)for a,y in pairs]
    require(min(w)>0 and sum(w).bit_length()<=201,'unsupported source scale')
    return w

def target(w,q):
    """Bounds for sum w_i log(W q_i / sum q), matching the unnormalized rewards."""
    W=sum(w);Q=sum(q)
    logs={v:lower_log(v) for v in set(q)}
    est=W*(lower_log(W)-lower_log(Q))+sum(x*logs[y] for x,y in zip(w,q))
    return est-W*GUARD,est+2*W*GUARD

def check(p,q,lengths,price,brute=False):
    """Proof of the smallest number of palette values matching forward loss.

    p and q are positive binary64 sequences in increasing source order.
    lengths[j-1] proposes the last run size for endpoint j for all j.
    price is any nonnegative integer in units of 1/(SCALE*sum(w)).
    """
    w=exact(p);y=exact(q);n=len(w)
    require(len(y)==n==len(lengths) and price>=0 and type(price)is int)
    require(all(a<=b for a,b in zip(w,w[1:])))
    goal_lo,goal_hi=target(w,y)
    W=sum(w);pool=[0]
    for x in w:pool.append(pool[-1]+x)
    ncheck=0;uncertain=0;largest=0
    # Potential at every vertex from this tree. P[0]=0.
    pot=[0];pred=[0]
    for j,r in enumerate(lengths,1):
        i=j-int(r)
        require(0<=i<j)
        s=pool[j]-pool[i]
        pot.append(pot[i]+s*lower_log(s,j-i)-price)
        pred.append(i)
    count=0;j=n
    while j:
        j=pred[j];count+=1
    # Exact Monge maxima lie within each interval of eligible row indices.
    # When intervals of logarithms overlap, keep every possible maximizer.
    def visit(l,r,a,b):
        nonlocal ncheck,uncertain,largest
        if r<l:return
        j=(l+r)//2
        if brute:a=0;b=n
        stop=min(j,b+1)
        require(a<stop)
        ncheck+=stop-a
        best=None;upper=None;candidates=[]
        sj=pool[j]
        for i in range(a,stop):
            s=sj-pool[i]
            value=pot[i]+s*lower_log(s,j-i)
            cap=value+GUARD*s
            if best is None or value>best:best=value
            if upper is None or cap>upper:upper=cap
            if cap>=best:candidates.append((i,cap))
        # Inflate the fee for all runs by a common upper residual.
        largest=max(largest,upper-pot[j]-price)
        first=next(i for i,x in candidates if x>=best)
        last=candidates[-1][0]
        require(first<=last)
        uncertain+=int(first!=last)
        visit(l,j-1,a,last)
        visit(j+1,r,first,b)
    visit(1,n,0,n-1)
    delta_yes=pot[-1]+count*price-goal_hi
    # Uniform reconstruction gives an exact feasible one-run table even
    # when separately rounded logarithms cannot certify equality.
    if count==1 and all(z==y[0] for z in y):delta_yes=0
    delta_no=goal_lo-pot[-1]-(count-1)*(price+largest)
    proven=delta_yes>=0 and (count==1 or delta_no>0)
    return dict(k=count,proven=proven,yes=delta_yes,no=delta_no,
                den=W*SCALE,residual=largest,ambiguous=uncertain,probes=ncheck)

def read_source(panel,j):
    import csv
    folder=PROOFS/panel
    f=folder/('proof-%03d.npz'%j)
    with (folder/'metrics.csv').open(newline='')as fp:r=list(csv.DictReader(fp))[j]
    require(int(r['index'])==j and hashlib.sha256(f.read_bytes()).hexdigest()==r['proof_sha256'])
    with np.load(f,allow_pickle=False)as z:
        p=z['source'][::-1].copy();q=z['decoded'][::-1].copy()
    require(p.ndim==q.ndim==1 and p.dtype==q.dtype==np.float64)
    require(len(p)==len(q)==int(r['n']))
    return p,q,r

def verify(panel,j):
    p,q,r=read_source(panel,j)
    path=DATA/panel/('%03d.npz'%j)
    with np.load(path,allow_pickle=False)as a:
        require(a['sha256'].item()==r['proof_sha256'])
        result=check(p,q,a['sizes'].tolist(),int(a['fee'].item()))
    require(result['proven'],'unverified threshold')
    return result

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel',choices=['gpt2','qwen3','all'],default='all')
    ap.add_argument('--index',type=int,default=None)
    ap.add_argument('--all',action='store_true')
    args=ap.parse_args()
    for model,n in [('gpt2',64),('qwen3',32)]:
        if args.panel not in (model,'all'):continue
        indices=range(n)if args.all else [0 if args.index is None else args.index]
        for j in indices:
            require(0<=j<n)
            answer=verify(model,j)
            print(model,j,answer['k'],'levels required',answer['probes'],'checked',flush=True)
if __name__=='__main__':main()
