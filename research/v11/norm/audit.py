"""Check the complete palette lower bound by a second method.

The C++ routine supplies only *proposed* potentials and log nodes. Python verifies
the upper chords, convexity, and all longest-path inequalities using integer
arithmetic. It also recomputes the direct cross-entropy comparison without using
the entropy term or the C++ transfer code. No numerical tolerance controls a win.
"""
import argparse,ctypes as ct,csv,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from normalized import library

W=1<<56
N=1<<15
L=1<<48
S=1<<96
PHI=N*L
ROOT=Path(__file__).resolve().parent

def require(condition,msg='Certificate condition failed'):
    if not condition:raise AssertionError(msg)

def log12(a,b):
    """Bracket S*log(a/b) for a rational between one and two.
    Use fixed-point recurrences and integer floors. The positive tail starting
    at exponent 67 is below one unit, since 2*S/(67*3^67)*(9/8)<1.
    """
    require(0<b<=a<=2*b)
    x=a-b;y=a+b
    z=(x*S)//y
    # Evaluate a separate downward recurrence at scale S. With c=(x/y)^2,
    # c<=1/9, the square floor loses <1 unit, so a power error at most
    # two units propagates to 2/9 + 1/3 + 1 < 2 units. Each summand loses
    # at most five units after doubling and division. 33*5 + 1 < 168.
    c=(x*x*S)//(y*y)
    out=0
    for i in range(1,66,2):
        out+=2*z//i
        z=z*c//S
    return out,out+168
LN2=log12(2,1)
def lower_log_float(v):
    a,b=v.as_integer_ratio()
    e=a.bit_length()-b.bit_length()
    if e<0:a<<=-e
    else:b<<=e
    lower=log12(a,b)[0]+e*LN2[0 if e>=0 else 1]
    return lower

@lru_cache(None)
def geometry():
    """Validate the piecewise affine certificate geometry on a base octave."""
    proposed=library().cache_log_lower
    c=proposed(0,2)+16
    require(c*(S//L)>=LN2[1])
    nodes=[0]+[proposed(0,j)+16-15*proposed(0,2) for j in range(N+1,2*N)]+[c]
    for j,z in enumerate(nodes[1:],start=N+1):
        require(z*(S//L)>=log12(j,N)[1],'A node falls below the true logarithm')
    edges=[(nodes[i+1]*(N+i+1)-nodes[i]*(N+i)) for i in range(N)]
    require(all(v<u for v,u in zip(edges,edges[1:]))and edges[-1]<=edges[0]+c,
            'Convexity or octave join failed')
    return tuple(v*N for v in edges),tuple((N+i)*(nodes[i]-d)for i,d in enumerate(edges)),c*N

def tentative(weights,price):
    op=library().cache_potential
    op.argtypes=[ct.c_int,ct.c_void_p,ct.c_int64,ct.c_void_p];op.restype=ct.c_int
    array=np.array(weights,np.int64)
    buf=np.empty((len(array)+1,2),np.uint64)
    require(op(len(array),array.ctypes.data,price,buf.ctypes.data)==0)
    v=[int(a)+(int(b)<<64)for a,b in buf]
    return [x if x<1<<127 else x-(1<<128)for x in v]

def dual(weights,price,potentials,brute=False):
    """Check all i<j. Anti-Monge column maxima are nondecreasing in j."""
    a,b,log2=geometry()
    n=len(weights);p=potentials
    require(p[0]==0 and len(p)==n+1 and price>=0)
    s=[0]
    for w in weights:s.append(s[-1]+int(w))
    require(min(weights)>=1 and s[-1]==W and all(x<=y for x,y in zip(weights,weights[1:])))
    fee=price*PHI
    def visit(lo,hi,start,stop):
        if lo>hi:return 0
        j=(lo+hi)//2
        large=None;idx=None
        left=start if not brute else 0
        right=min(stop+1,j) if not brute else j
        for i in range(left,right):
            mass=s[j]-s[i]
            count=j-i
            e=(mass//count).bit_length()-1
            base=count<<e
            k=(mass*N)//base-N
            value=p[i]+mass*(a[k]+e*log2)+base*b[k]
            if large is None or large<=value:large=value;idx=i
        require(idx is not None and p[j]+fee>=large,'Infeasible potential at '+str(j))
        return (right-left)+visit(lo,j-1,start,idx)+visit(j+1,hi,idx,stop)
    return visit(1,n,0,n-1)

def check(source,decoded,k,price,brute=False,mutate=False):
    """Compute a signed lower bound on best-palette KL minus candidate KL."""
    src=list(map(float,source));q=list(map(float,decoded));n=len(src)
    require(n==len(q)and 0<n<=1<<20 and min(src)>=0 and max(src)<=1 and 0<min(q)<=max(q)<=1)
    w0=[int(x*W)for x in src]
    w=[max(z,1)for z in w0];w[src.index(max(src))]+=W-sum(w)
    err=n+sum(abs(x-y)for x,y in zip(w,w0))
    require(err<W//2 and min(w)>0)
    u=sorted(w)
    p=tentative(u,price)
    if mutate:p[-1]-=1
    probes=dual(u,price,p,brute)
    # Compare cross-entropies. The common source entropy cancels.
    total=sum(int(x*S)+1 for x in q)
    vals={v:lower_log_float(v) for v in set(q)}
    cost=(p[-1]+k*price*PHI)*(S//PHI)
    lower=56*LN2[0]*W-cost+sum(v*vals[x]for v,x in zip(w,q))-(total-S)*W
    # TV from normalized source to w/W is at most err/W. For every
    # partition the entropy of the group-averaging projection changes by
    # at most TV*log(e*n/TV) <= 55*err/W. The other term is linear.
    lower-=err*(55*S-min(vals.values()))
    return dict(probes=probes,margin48=lower*L//(W*S))

def audit(scope='all',every=False):
    totals={}
    for label in ['gpt2','qwen3']:
        if scope not in ('all',label):continue
        entries=[]
        folder=ROOT/'data'/label
        with (folder/'metrics.csv').open(newline='')as f:rows=list(csv.DictReader(f))
        if not every:rows=rows[:1]
        for r in rows:
            m=int(r['index'])
            with np.load(folder/('proof-%03d.npz'%m),allow_pickle=False)as z:
                p=z['source'];q=z['decoded']
            result=check(p,q,256,int(r['k256_price56']))
            require(result['margin48']>=int(r['k256_lower48'])-int(r['k256_upper48']),
                    'Independent lower bound did not cover the reported margin')
            entries.append(result)
            if len(entries)%8==0:print(label,len(entries),'checked',flush=True)
        totals[label]=entries
    print('Verified',sum(map(len,totals.values())),'contexts',flush=True)
    return totals
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--panel',choices=['gpt2','qwen3','all'],default='all')
    a.add_argument('--all',action='store_true',help='check every context, otherwise the first of each panel')
    a.add_argument('--output',type=Path)
    arg=a.parse_args()
    values=audit(arg.panel,arg.all)
    if arg.output:
        with arg.output.open('x')as f:json.dump(values,f,indent=2);f.write('\n')

