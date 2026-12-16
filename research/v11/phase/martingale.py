"""One-byte full-distribution packets with exact mean preservation.

The specified decoder is rational. decode() returns a convenient binary64
view. categorical() samples the rational probabilities with exact integer
tests under the usual independent fair-bit model. No floating-point
transcendental is part of that decoder.

PGR3 shares a rank layout and radix code with PGR2. It changes the meaning
of its second per-group double to a ratio. Never feed one to the other.
"""
import sys,math,random,bisect
from pathlib import Path
from fractions import Fraction as F
from dataclasses import dataclass
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'norm'))
import radix
from rank import H,GROUP,layout,require
from audit import log12,LN2,S
Q=1<<256

def ceildiv(x,y):return -(-x//y)
def dyadic(y):
    r=[float(x).as_integer_ratio()for x in y]
    d=max(q for n,q in r)
    return [n*(d//q)for n,q in r],d

def choose(w,rng):
    """Choose according to positive integer weights."""
    b=rng.randrange(sum(w))
    for i,v in enumerate(w):
        if b<v:return i
        b-=v
    raise ArithmeticError('Invalid weights')

def threshold(numer,denom,bounds,rng):
    """x = numer/denom lies in boxes [low, high] with integer endpoints.
    Return the upper flags for a sum-biased shared threshold. All comparisons
    use integers. An endpoint tie has probability zero.
    """
    pick=choose(numer,rng)
    x=numer[pick];l,h=bounds[pick]
    require(0<l<=h and l*denom<=x<=h*denom)
    if l==h:
        lo,width,z=0,1,1
    else:
        u=x-l*denom
        z=(h-l)*denom
        if rng.randrange((h-l)*x)<u*h:
            lo,width=0,u
        else:lo,width=u,z-u
    require(width>0)
    bits=64
    r=rng.getrandbits(bits)
    flags=[]
    for v,(l,h)in zip(numer,bounds):
        a=v-l*denom;b=(h-l)*denom
        require(0<l<=h and 0<=a<=b)
        if b==0:
            flags.append(False);continue
        while True:
            lhs=(a*z)<<bits
            rhs=((lo<<bits)+width*r)*b
            if lhs<=rhs:
                flags.append(False);break
            if lhs>=rhs+width*b:
                flags.append(True);break
            # Refine only the unresolved uniform location. This terminates
            # almost surely. Earlier choices remain valid by interval inclusion.
            r=(r<<64)+rng.getrandbits(64);bits+=64
    return flags

def mass_boxes(group):
    total=sum(group)
    intervals=[]
    for g in group:
        target=F(g,total)
        a=float(target)
        b=math.nextafter(a,0.)if a>target else math.nextafter(a,math.inf)if a<target else a
        intervals.append((min(a,b),max(a,b)))
    require(min(l for l,h in intervals)>=sys.float_info.min,'Subnormal group')
    return intervals

def group_draw(weights,rng):
    box=mass_boxes(weights)
    both,d=dyadic([x for pair in box for x in pair])
    indices=threshold([w*d for w in weights],sum(weights),list(zip(both[::2],both[1::2])),rng)
    return [pair[j]for pair,j in zip(box,indices)]

def upper_log(x,y):
    """Ceiling bracket for ln(x/y) in 2^-96 units, for integers x>=y>0."""
    require(x>=y>0)
    if x==y:return 0
    e=x.bit_length()-y.bit_length()
    if x<y<<e:e-=1
    return e*LN2[1]+log12(x,y<<e)[1]

def ladder(c,rho):
    require(2<=c<=65536 and 0<rho<=1)
    u,v=float(rho).as_integer_ratio()
    h=v.bit_length()-1
    z=[Q]
    for _ in range(c-1):z.append((u*z[-1])>>h)
    require(z[-1]>0,'Ladder underflow')
    return z

def build_ladder(x,c):
    peak=max(x);low=min(x)
    if peak==low:return 1.,[Q]*c
    width=upper_log(peak,low)
    rho=math.nextafter(math.exp(-(width/S)/(c-1)),0.)
    for _ in range(8):
        z=ladder(c,rho)
        if z[-1]*peak<=Q*low:
            require(z[-1]>=1<<90 and rho<1)
            return rho,z
        rho=math.nextafter(rho,0.)
    raise ArithmeticError('Grid failed to bracket source')

def span(z):
    a,b=1,1
    for u,v in zip(z,z[1:]):
        if u*b>v*a:a,b=u,v
    return upper_log(a,b)

@dataclass
class Group:
    mass:int
    rho:float
    xs:list
    ladder:list
    codes:list
    bounds:list
    def draw(self,rng):
        flags=threshold([Q*y for y in self.xs],max(self.xs),self.bounds,rng)
        return np.array([k-int(b)for k,b in zip(self.codes,flags)],np.int64)

def build_group(xs,c):
    rho,z=build_ladder(xs,c)
    # First index with weight no greater than the target x_i*Q/peak.
    peak=max(xs)
    rev=[-v*peak for v in z]
    base=[bisect.bisect_left(rev,-Q*x)for x in xs]
    bounds=[(z[k],z[max(0,k-1)])for k in base]
    return Group(sum(xs),rho,xs,z,base,bounds)

def policy(p):
    p=np.asarray(p,dtype=np.float64)
    require(p.ndim==1 and np.isfinite(p).all() and p.min()>0 and
            abs(math.fsum(p)-1)<1e-9 and np.log(p.max())-np.log(p.min())<=100)
    sizes,paths,m,budget=layout(len(p))
    order=np.argsort(-p,kind='stable')
    labels=np.empty(len(p),np.uint8)
    start=0
    price=np.zeros((len(sizes),radix.K))
    price[:,0]=1e4
    denom=np.square(np.array(radix.ALPH[1:],float)-1.)
    for i,s in enumerate(sizes):
        idx=np.sort(order[start:start+s]);start+=s
        labels[idx]=i
        y=p[idx]
        mass=math.fsum(y)
        a=y/mass
        width=math.log1p((y.max()-y.min())/y.min())
        sensitivity=mass*max(0.,1.-math.fsum(a*a*a))*width**2/24.
        price[i,1:]=sensitivity/denom
    value,indices,pad=radix.select(sizes,price,budget)
    require(min(indices)>=1 and value<1.e3,'No positive-rate schedule')
    return labels,indices,pad

def header(record,ratios,version):
    raw=bytearray(record)
    raw[:4]=b'PGR3'if version==3 else b'PGR2'
    raw[8]=version
    for i,ratio in enumerate(ratios):
        offset=H.size+i*GROUP.size
        m,_,k=GROUP.unpack_from(raw,offset)
        GROUP.pack_into(raw,offset,m,ratio,k)
    return bytes(raw)

@dataclass
class Fixed:
    labels:np.ndarray
    indices:list
    groups:list
    pad:int
    def draw(self,rng=None):
        rng=random.SystemRandom()if rng is None else rng
        masses=group_draw([g.mass for g in self.groups],rng)
        codes=[g.draw(rng)for g in self.groups]
        v=radix.stream(self.labels,masses,[0.]*len(masses),self.indices,codes)
        return header(v,[g.rho for g in self.groups],3)
    def bound(self):
        """Rational upper bound for every possible output, in nats.
        Forward and reverse are both covered. Include the mass projection.
        """
        total=sum(g.mass for g in self.groups)
        s=sum(g.mass*span(g.ladder)**2 for g in self.groups)
        base=F(s,8*S*S*total)
        return F(1,1<<100)+base*(1+F(1,1<<50))

def prepare(p):
    labels,idx,pad=policy(p)
    y,den=dyadic(p)
    groups=[[]for _ in idx]
    for j,v in zip(labels,y):groups[j].append(v)
    return Fixed(labels,idx,[build_group(xs,radix.ALPH[k])for xs,k in zip(groups,idx)],pad)

def encode(p,rng=None):return prepare(p).draw(rng)

def read(record):
    require(len(record)>=H.size)
    magic,n,version,g,pad,b=H.unpack_from(record)
    require((magic,version,pad)==(b'PGR3',3,0)and len(record)==n+H.size)
    sizes,_,_,_=layout(n)
    require(g==len(sizes))
    r=[GROUP.unpack_from(record,H.size+i*GROUP.size)[1]for i in range(g)]
    v=header(record,[0.]*g,2)
    labels,mass,_,idx,codes=radix.read(v)
    require(min(idx)>0)
    levels=[ladder(radix.ALPH[k],a)for k,a in zip(idx,r)]
    return labels,mass,levels,codes

def decode(record):
    """Binary64 approximation for inspection and training. Exact sampling below."""
    labels,mass,levels,codes=read(record)
    q=np.empty(len(labels))
    for j,(m,v,k)in enumerate(zip(mass,levels,codes)):
        ints=[v[h]for h in k]
        q[labels==j]=np.array(ints,float)*(m/float(sum(ints)))
    require(np.all(q>0))
    return q/math.fsum(mass)

def categorical(record,rng=None):
    """Sample the exact normalized probabilities with integer comparisons."""
    rng=random.SystemRandom()if rng is None else rng
    labels,mass,levels,codes=read(record)
    group=choose(dyadic(mass)[0],rng)
    w=[levels[group][i]for i in codes[group]]
    return int(np.flatnonzero(labels==group)[choose(w,rng)])

