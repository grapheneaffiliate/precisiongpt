"""Mixed exponents, an exact KL gap identity, and a globally contracting solver.

Every loss is s[i]/(2**b[i]-1)**gamma[i], s, p, gamma > 0, b > 0.
The mathematical bounds are in real arithmetic. These NumPy diagnostics
use doubles and are NOT outward-rounded certificates.
"""
import json,math
from pathlib import Path
import numpy as np
LN2=math.log(2.)

def normal(x):
    return x-np.logaddexp.reduce(x)
def inputs(p,s,gamma,B):
    p,s,gamma=(np.asarray(z,dtype=float) for z in [p,s,gamma])
    if (not math.isfinite(B) or not B>0 or p.ndim!=1 or p.shape!=s.shape
            or p.shape!=gamma.shape or p.size==0
            or any(np.any(a<=0) or not np.all(np.isfinite(a)) for a in (p,s,gamma))):
        raise ValueError("positive finite vectors and positive reference width required")
    lp=normal(np.log(p))
    lt=B*LN2+np.log(-np.expm1(-B*LN2))
    lq=normal(np.log(s)-gamma*lt)
    return lp,lq,gamma,lt

def link(lr,lq,g,lt):
    z=lt+(lq-lr)/g
    return -np.logaddexp(0.,-z),-np.logaddexp(0.,z)
def binary(a,b,c,d):
    return np.exp(a)*(a-c)+np.exp(b)*(b-d)

def gap(lp,lq,g,lt,lr,lu,lv):
    """lu=log trial u, lv=log(1-u), lr=log trial r. Returns bit quantities."""
    k,kbar=-np.logaddexp(0.,-lt),-np.logaddexp(0.,lt)
    logh=lp+lu-np.log(g)
    h=np.exp(np.logaddexp.reduce(logh))
    lpi=normal(logh)
    lz,lzb=link(lr,lq,g,lt)
    p,pi=np.exp(lp),np.exp(lpi)
    dual=(p@binary(lu,lv,k,kbar)+h*(pi@(lpi-lq)))/LN2
    gain=(p@(lzb-kbar))/LN2
    residual=(p@binary(lu,lv,lz,lzb)+h*(pi@(lpi-lr)))/LN2
    return gain,dual,residual

def allocate(p,s,gamma,B,atol=1e-13,max_steps=10000,width_atol=1e-10):
    """Solve the implied budget D(B). Returns log shares for extreme dynamic range."""
    lp,lq,g,lt=inputs(p,s,gamma,B)
    lr=normal(lp-np.log(g))
    # For r_i<=1, 0 <= -d ln(u_i)/d ln(r_i) <= v.
    v=np.max(np.exp(-np.logaddexp(0.,lt+lq/g))/g)
    alpha=1/(1+v)
    for it in range(max_steps):
        lu,lv=link(lr,lq,g,lt)
        logmass=lp+lu-np.log(g)
        lpi=normal(logmass)
        osc=np.ptp(lpi-lr)
        h=np.exp(np.logaddexp.reduce(logmass))
        err=h*osc**2/(8*LN2)
        wb=osc/(g.min()*LN2)
        if err<=atol and wb<=width_atol:
            gain,dual,_=gap(lp,lq,g,lt,lr,lu,lv)
            return dict(bits=-lv/LN2,log_shares=lr,gain=gain,dual=dual,
                        iterations=it,gap_bound=err,width_bound=wb,contraction=v/(1+v))
        lr=normal((1-alpha)*lr+alpha*lpi)
    raise ArithmeticError('iteration limit reached')

def test(n=2500):
    rng=np.random.default_rng(671177)
    worst=0.;max_bit_err=0.;max_gain_err=0.;max_iter=0;min_gap=1.
    max_excess=0.
    for _ in range(n):
        k=int(rng.integers(2,20))
        B=float(rng.uniform(.075,12))
        g=rng.uniform(.35,4,k)
        s=np.exp(rng.uniform(-4,4,k))
        # Manufacture a known KKT solution r*, then solve WITHOUT that r*.
        _,lq,g,lt=inputs(s,s,g,B)
        lr=normal(rng.uniform(-7,7,k))
        lu,lv=link(lr,lq,g,lt)
        lp=normal(np.log(g)+lr-lu)
        p=np.exp(lp)
        opt=B+p@lv/LN2
        t=normal(rng.uniform(-9,9,k))
        tr=rng.uniform(-7,7,k)
        ga,du,res=gap(lp,lq,g,lt,t,-np.logaddexp(0.,-tr),-np.logaddexp(0.,tr))
        worst=max(worst,abs((du-ga)-res))
        min_gap=min(min_gap,du-opt,opt-ga)
        fit=allocate(p,s,g,B,1e-24)
        max_iter=max(max_iter,fit['iterations'])
        max_bit_err=max(max_bit_err,np.max(abs(fit['bits']+lv/LN2)))
        max_gain_err=max(max_gain_err,abs(opt-fit['gain']))
        # Pointwise check of contraction and of the a posteriori bound.
        tu,tv=link(t,lq,g,lt)
        lpi=normal(lp+tu-np.log(g))
        h=np.sum(np.exp(lp+tu)/g)
        rho=fit['contraction']
        updated=normal(rho*t+(1-rho)*lpi)
        max_excess=max(max_excess,np.max(abs(fit['bits']+lv/LN2))-fit['width_bound'],np.ptp(updated-lr)-rho*np.ptp(t-lr),
                       opt-gap(lp,lq,g,lt,t,tu,tv)[0]-h*np.ptp(lpi-t)**2/(8*LN2))
    assert max(worst,max_gain_err,max_excess,-min_gap)<2e-11 and max_bit_err<1e-9
    curve={B:float(allocate([1,1],[2,1],[1,2],B,1e-22)['gain'])for B in (.5,1,2,96,192)}
    assert curve[.5]>0 and abs(curve[1])<1e-12 and curve[2]>0
    slope=(curve[192]-curve[96])/96
    assert abs(slope-.25)<1e-12
    return dict(examples=n,seed=671177,max_gap_identity_error=float(worst),
                max_gain_error=float(max_gain_err),max_width_error=float(max_bit_err),
                max_excess=float(max_excess),max_iterations=int(max_iter),
                nonmonotone=curve,high_rate_slope=slope)
if __name__=='__main__':
    data=test()
    print(data)
    Path(__file__).with_name('identity.json').write_text(json.dumps(data,indent=2)+'\n')

