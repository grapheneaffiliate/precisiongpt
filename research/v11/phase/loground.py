"""Rounding on normalized exponential grids with one common phase.

For step d and real offsets a (log weights), a code k decodes to
softmax(a - d*k).  For a=None the reference is flat and k starts at zero.
The implementation uses binary64. Proofs and all exactness claims use reals.
Only NumPy is needed. Interprets input probabilities as positive and normalizes
by their sum. This library is separate from the frozen prediction-cache test.
"""
from dataclasses import dataclass
import math
import numpy as np

def require(x, message='Invalid grid or source'):
    if not x:raise ValueError(message)

def source(p,d):
    p=np.asarray(p,float)
    require(p.ndim==1 and p.size and np.isfinite(p).all() and p.min()>0 and
            1e-8<=d<=80 and abs(math.fsum(p)-1)<1e-8)
    return p/math.fsum(p)

def phi(x):
    """Log mgf of a uniform deviate on [-1/2,1/2]."""
    x=np.asarray(x,float)
    t=x*x
    z=np.where(x>0,x,1.)
    return np.where(x<.05,t*(1/24+t*(-1/2880+t*(1/181440-t/9676800))),
                    np.log(np.sinh(z/2)/(z/2)))

def tilt(x):
    """x*phi'(x)-phi(x), the KL of the exponentially tilted uniform law."""
    x=np.asarray(x,float)
    t=x*x
    z=np.where(x>0,x,1.)
    return np.where(x<.05,t*(1/24+t*(-3/2880+t*(5/181440-7*t/9676800))),
                    .5*z/np.tanh(.5*z)-1-phi(z))

def radius(p,d):
    """Sharp worst forward loss over all offsets, with or without mean preservation."""
    p=source(p,d)
    return float(phi(d)-p@phi(d*p))

def reverse_radius(p,d):
    """Sharp worst minimum expected reverse KL with E[Q]=p.
    Returns the value and a witnessing vector of normalized log jump sizes.
    The root finder targets small distributions. No solve is needed for sampling.
    """
    p=source(p,d)
    if len(p)==1:return 0.,p.copy()
    pl=np.log(p)
    def inner(c):
        # log p_i - log r_i - 2 Phi(d*r_i) = log c. Use log r_i as unknown.
        lo=pl-2*phi(d)-1.
        hi=np.zeros_like(p)
        for _ in range(58):
            v=(hi+lo)/2
            left=pl-v-2*phi(d*np.exp(v))>=c
            lo=np.where(left,v,lo)
            hi=np.where(left,hi,v)
        return np.exp((lo+hi)/2)
    left=-2*float(phi(d));right=0.
    for _ in range(56):
        mid=(left+right)/2
        r=inner(mid)
        if math.fsum(r)>1:left=mid
        else:right=mid
    r=inner((left+right)/2)
    r=r/math.fsum(r)
    # For small d, D(p||r) suffers cancellation if evaluated as a log ratio.
    t=(r-p)/p
    loss=float(tilt(d)-p@(tilt(d*r)+(t-np.log1p(t))))
    return loss,r

def witness(p,d,r=None):
    """Log offsets that attain the forward radius (default) or reverse bound (r)."""
    p=source(p,d)
    if r is None:r=p.copy()
    r=source(r,d)
    require(r.size==p.size)
    mid=np.log(p/r)-phi(d*r)
    # Event i precedes i+1 by gap[i]. Clock time increases with the phase.
    gap=(r+np.roll(r,-1))/2+(np.roll(mid,-1)-mid)/d
    require(gap.min()>0 and abs(math.fsum(gap)-1)<1e-8,'Overlapping phase intervals')
    event=np.cumsum(np.r_[0.,gap[:-1]])
    return np.log(p)+d*np.mod(-event,1.)

def grid(p,d,a=None):
    p=source(p,d)
    if a is None:
        # Keep a flat grid relative to the largest source atom.
        raw=np.log1p((p.max()-p)/p)/d
    else:
        a=np.asarray(a,float)
        require(a.shape==p.shape and np.isfinite(a).all())
        raw=(a-np.log(p))/d
        raw-=raw.min()
    require(np.isfinite(raw).all() and raw.max()<2.**48,'Step too small for this range')
    k=np.floor(raw).astype(np.int64)
    return p,k,raw-k

def decode(k,d,a=None):
    k=np.asarray(k)
    require(k.ndim==1 and k.size and k.dtype.kind in 'iu' and 1e-8<=d<=80)
    if a is None:a=np.zeros(k.size)
    a=np.asarray(a,float)
    require(a.shape==k.shape and np.isfinite(a).all())
    z=a-d*k
    v=np.exp(z-z.max())
    require(v.min()>0,'Grid underflows binary64')
    return v/math.fsum(v)

def sample(p,d,rng,a=None):
    """One draw, unbiased after normalization. One categorical and one uniform.
    O(n) time. Use a NumPy Generator for rng. The reference must be shared.
    """
    p,k,u=grid(p,d,a)
    i=rng.choice(len(p),p=p)
    theta=(math.log1p(rng.random()*math.expm1(d))/d-u[i])%1.
    if theta==1.:theta=0.
    return k+(theta>=1.-u)

@dataclass
class Plan:
    start:np.ndarray
    order:np.ndarray
    counts:np.ndarray
    weights:np.ndarray
    forward:np.ndarray
    reverse:np.ndarray
    def code(self,j):
        k=self.start.copy()
        k[self.order[:self.counts[j]]]+=1
        return k
    def best(self):
        return self.code(int(self.forward.argmin()))
    def sample(self,rng):
        return self.code(rng.choice(self.counts.size,p=self.weights))

def plan(p,d,a=None):
    """Enumerate distinct phase intervals and their losses in O(n log n).
    Computes weights for the mean-preserving law. No n-by-n table.
    """
    p,k,f=grid(p,d,a)
    j=np.argsort(-f,kind='stable')
    x=f[j]
    p=p[j]
    r=d*x
    pe=p*np.exp(r)
    def before(z):
        return np.r_[0.,np.cumsum(z)]
    def after(z):
        return np.r_[np.cumsum(z[::-1])[::-1],0.]
    # A common phase has crossed the first i atoms. Changed ones lose d.
    norm=after(pe)+math.exp(-d)*before(pe)
    mean=after(p*r)+before(p*(r-d))
    tilted=after(pe*r)+math.exp(-d)*before(pe*(r-d))
    edges=np.r_[0.,1.-x,1.]
    counts=np.flatnonzero(np.diff(edges)>0)
    width=np.diff(edges)[counts]
    z=np.log(norm[counts])
    weights=np.exp(z+d*edges[counts])*np.expm1(d*width)/math.expm1(d)
    require(abs(math.fsum(weights)-1)<2e-8)
    weights/=math.fsum(weights)
    return Plan(k,j,counts,weights,z-mean[counts],tilted[counts]/norm[counts]-z)

