"""A wrapped exponential channel and its constrained Sibson information.

All values in nats. The formulas cover finite positive orders, including
Shannon's order one by continuity. Use moderate parameters in binary64.
The finite transition matrix and the capacity formula are independent paths.
"""
from loground import np,math,phi,tilt,require,source

def band(x,alpha):
    """Renyi divergence from uniform of the exponential density."""
    require(alpha>0 and np.isfinite(alpha))
    x=np.asarray(x,float)
    if alpha==1:return tilt(x)
    require(abs(alpha-1)>1e-7,'Use alpha=1 for the Shannon limit')
    return (phi(alpha*x)-alpha*phi(x))/(alpha-1)

def capacity(n,d,alpha=1.):
    require(int(n)==n and n>0 and 0<d<=80)
    return float(band(d,alpha)-band(d/n,alpha))

def transition(gaps,d):
    """Rows are conditional laws of the output interval, columns are intervals.
    The location within an interval is conditionally independent of the input.
    """
    require(0<d<=300)
    gaps=source(gaps,1.)
    t=np.r_[0.,np.cumsum(gaps[:-1])]
    s=t[None,:]-t[:,None]
    s=np.where(s<0,s+1,s)
    w=np.exp(d*s)*np.expm1(d*gaps)[None,:]/np.expm1(d)
    require(np.max(abs(w.sum(1)-1))<1e-9)
    return w

def information(p,w,alpha=1.):
    """Direct definition on a finite positive channel."""
    require(alpha>0 and w.min()>0 and p.min()>=0 and abs(p.sum()-1)<1e-9)
    if alpha==1:
        return float(((p[:,None]*w)*(np.log(w)-np.log(p@w))).sum())
    z=np.logaddexp.reduce(np.log(p[:,None])+alpha*np.log(w),axis=0)/alpha
    return float(np.logaddexp.reduce(z)*alpha/(alpha-1))

def best_prior(gaps,d,alpha=1.):
    """Exact maximizer in real arithmetic, for fixed input locations."""
    ell=source(gaps,d)
    t=d*ell
    g=ell*np.exp(-band(t,alpha))
    a=g/math.fsum(g)
    first=a/np.expm1(alpha*t)
    last=a/(-np.expm1(-alpha*t))
    p=np.roll(last,1)-first
    require(p.min()>0 and abs(math.fsum(p)-1)<1e-8,'Ill-conditioned phase geometry')
    return float(band(d,alpha)+np.log(math.fsum(g))),p/math.fsum(p)

def best_gaps(p,d,alpha=1.):
    """Maximize Sibson information at fixed p over positions on the circle.
    Returns value, interval widths in the given cyclic order and log jumps.
    Scalar bisection is for reference and testing. Orders very close to
    zero or one require higher precision. This is not part of sampling.
    """
    p=source(p,d)
    require(0<alpha and alpha*d<=250 and alpha<=64)
    if len(p)==1:return 0.,p.copy(),p.copy()
    pl=np.log(p)
    def extra(x):
        return (alpha+1)*phi(alpha*x)-alpha*phi(abs(alpha-1)*x)
    # log r_i + extra(d*r_i) = log p_i + c
    bound=(alpha+1)*phi(alpha*d)+alpha*phi(abs(alpha-1)*d)
    def roots(c):
        lo=np.full_like(p,math.log(p.min())-2*bound-2.)
        hi=np.zeros_like(p)
        for _ in range(56):
            mid=(lo+hi)/2
            sel=mid+extra(d*np.exp(mid))<pl+c
            lo=np.where(sel,mid,lo)
            hi=np.where(sel,hi,mid)
        return np.exp((lo+hi)/2)
    lo=-bound;hi=bound
    for _ in range(54):
        c=(hi+lo)/2
        if math.fsum(roots(c))<1:lo=c
        else:hi=c
    r=roots((lo+hi)/2)
    r/=math.fsum(r)
    h=alpha*d
    z=np.log(p/r)-phi(h*r)
    gaps=(r+np.roll(r,-1))/2+(np.roll(z,-1)-z)/h
    require(gaps.min()>0 and abs(math.fsum(gaps)-1)<1e-8)
    if alpha==1:
        val=tilt(d)-p@(np.log(p/r)+tilt(d*r))
    else:
        g=r*np.exp(-band(d*r,alpha))
        a=1/alpha
        val=band(d,alpha)+np.logaddexp.reduce(a*pl+(1-a)*np.log(g))/(1-a)
    return float(val),gaps,r

