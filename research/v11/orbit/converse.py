"""A finite information lower bound for uniform relabelings of a source.

The proof depends on the input multiset and distortion of one actual PGR4
record. It covers other code families with a common decoder and a message
budget. This is not a lower bound for one known labeling.
"""
import math,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from rootgrid import read,GRID

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'inverse'))
from verify import exact,require,SCALE,GUARD,lower_log,LN2

# Rational numbers and fixed point. All certificate acceptance tests below
# use integers. No system log or exp enters a decision.
ALPHA_NUM=15
ALPHA_DEN=32
BINS=1024
STRIDE=BINS//16
RADIUS=7*16
MESH=4096
K_SCALE=1<<27
V_SCALE=1<<28
T_SCALE=1<<40
MULT=K_SCALE*V_SCALE//T_SCALE
LIMIT=T_SCALE-(T_SCALE//256)-1
BOUND=1<<35
CHUNK=2048

def kl_numerator(w,packet):
    """Bracket exact KL times sum(w)*SCALE, under the rational decoder."""
    lab,groups,pad=read(packet)
    require(len(lab)==len(w))
    weights=[[]for _ in groups]
    for i,x in zip(lab,w):weights[i].append(x)
    W=sum(w)
    mass=exact([item[0]for item in groups])
    M=sum(mass)
    total=W*(lower_log(M)-lower_log(W))
    for wg,m,(raw,a,k,idx) in zip(weights,mass,groups):
        an,ad=a.as_integer_ratio()
        c=GRID[k]
        z=[(an*(c-1)+(ad-an)*int(i))**2 for i in idx]if c>1 else [1]*len(idx)
        require(len(z)==len(wg) and min(z)>0)
        b=sum(z)
        total+=sum(wg)*(lower_log(b)-lower_log(m))
        lookup={v:lower_log(v)for v in set(z)}
        total+=sum(x*(lower_log(x)-lookup[v])for x,v in zip(wg,z))
    return max(0,total-3*W*GUARD),total+3*W*GUARD,pad

def prepare(p,packet):
    w=exact(p)
    n=len(w);W=sum(w)
    require(2048<=n<=2**20)
    lo,hi,pad=kl_numerator(w,packet)
    require(hi>0)
    # k=floor(BINS*sqrt(lambda*p_i)), lambda=n*(15/32)/D_upper.
    a=SCALE*n*ALPHA_NUM*BINS**2
    b=hi*ALPHA_DEN
    locations=[math.isqrt((a*x)//b)for x in w]
    require(max(locations)<=BOUND,'Source outside supported grid range')
    bins,cnt=np.unique(np.asarray(locations,np.int64),return_counts=True)
    return bins,cnt,dict(n=n,bytes=len(packet),pad=pad,kl_floor=lo,kl_ceiling=hi,den=W*SCALE)

@lru_cache(1)
def lookup():
    # For z=1/MESH, exp(-z)<=1-z+z*z/2. Repeated multiplication with
    # upward rounding supplies an upper bound at each node through 49.
    t=1<<80
    y=t-t//MESH+t//(2*MESH*MESH)
    z=t
    result=[]
    dig=t//K_SCALE
    for _ in range(49*MESH+1):
        result.append((z+dig-1)//dig)
        z=(z*y+t-1)//t
    require(result[0]==K_SCALE and min(result)>0)
    out=np.array(result,np.int64)
    out.flags.writeable=False
    return out

def map_grid(bins):
    """Delete uncovered target nodes. Never identify two covered nodes."""
    origin=bins//STRIDE
    compressed=np.cumsum(np.minimum(2*RADIUS+1,np.diff(origin,prepend=origin[0])))+RADIUS
    span=np.arange(-RADIUS,RADIUS+1,dtype=np.int64)
    return origin,compressed,span,int(compressed[-1])+RADIUS+1

def blocks(bins,grid):
    """Generate upper bounds for the kernel on target nodes k/16, k>=1.
    Each returned matrix entry is in [0,2^27]. Its column index is local
    to the corresponding row and is translated to a global grid index.
    """
    origin,compressed,span,_=grid
    lut=lookup()
    require(BINS*BINS==256*MESH and int(bins.min())>=0 and int(bins.max())<=BOUND)
    for i in range(0,len(bins),CHUNK):
        seg=slice(i,i+CHUNK)
        a=bins[seg,None]
        y=(origin[seg,None]+span)*STRIDE
        valid=y>0
        y=np.maximum(y,1)
        width=np.maximum(0,np.maximum(a-y,y-a-1))
        sq=width*width
        # Lower-bound MESH*lambda*d(p_i,q) with the rational envelope.
        # sq<=7168^2. The largest numerator is <5.20 * 10^18.
        den=a+2*y
        xx=(sq>>8)+(((sq&255)*den+3*a*sq)//(den<<8))
        require(int(xx.min())>=0)
        matrix=lut[np.minimum(len(lut)-1,xx)]
        matrix[~valid]=0
        yield seg,compressed[seg,None]+span,matrix

def constraint(bins,units):
    """Exact upper bound on the largest tested grid-node sum, in T_SCALE."""
    require(units.dtype==np.int64 and units.shape==bins.shape and 0<units.min() and units.max()<=V_SCALE)
    grid=map_grid(bins)
    acc=np.zeros(grid[-1],np.int64)
    for s,idx,mat in blocks(bins,grid):
        # Each target node counts at most one value per nonempty bin.
        # At most 2^20 summands of size <=2^40. No overflow.
        values=(mat*units[s,None]+MULT-1)//MULT
        np.add.at(acc,idx.ravel(),values.ravel())
    return int(acc.max())

@lru_cache(32)
def lfactorial(n):
    return sum(lower_log(i)for i in range(1,n+1))

def price_bound(counts,units):
    """Lower-bound I(permutation ; reconstruction) in nats, times SCALE."""
    n=sum(map(int,counts))
    info=lfactorial(n)-n*ALPHA_NUM*SCALE//ALPHA_DEN
    for count,tick in zip(counts,units):
        c=int(count);t=int(tick)
        den=c*V_SCALE
        require(0<t<den)
        logv=lower_log(t)-lower_log(den)-GUARD
        # logv is negative. Python integer division rounds down.
        info+=c*(SCALE+(den*logv)//(den-t))
    return info

def certify(prepared,units):
    bins,cnt,r=prepared
    require(len(bins)==len(cnt)==len(units) and len(bins)>0)
    maximum=constraint(bins,units)
    require(maximum<=LIMIT,'The proposed weights fail the uniform kernel condition')
    n=r['n']
    info=max(0,price_bound(cnt,units))
    # Lower bounds for bits and bits per entry using an upper bound on log 2.
    return dict(**r,bins=len(bins),node_max40=maximum,rate88=info,
        bits_floor=info//(LN2+GUARD),rate_floor8=info*10**8//((LN2+GUARD)*n))

def verify(p,packet,proposal):
    return certify(prepare(p,packet),np.asarray(proposal,np.int64))
