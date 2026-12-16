"""Sharp span bounds and an interruptible Chernoff-head solver.

Use full-support log probabilities (nats). At every bracket the returned
mixture obeys E_w log(b/a)=0 in exact arithmetic. The bounds are real-valued
theorems. The NumPy code is a double-precision implementation, without interval
rounding. Shared masked entries can be removed before using these routines.
"""
import numpy as np
import json
from pathlib import Path
from geometry import lsm,h,kl,tilted

def normalize(v):
    """Retain the small negative log probability of a dominant outcome."""
    x=v-v.max(-1,keepdims=True)
    z=np.exp(x)
    np.put_along_axis(z,np.argmax(x,axis=-1,keepdims=True),0.,axis=-1)
    return x-np.log1p(z.sum(-1,keepdims=True))

def logcosh(x):
    z=np.abs(np.asarray(x,dtype=float))
    return np.where(z<1.,np.log1p(2*np.sinh(np.minimum(z,1.)/2)**2),
                    z+np.log1p(np.exp(-2*z))-np.log(2.))

def specht(H):
    H=np.asarray(H,dtype=float)
    q=np.maximum(H,.001)
    u=q/(-np.expm1(-q))-1.
    k=np.minimum(H,.001)**2
    return np.where(H<.001,k*(1/8-k/576),u-np.log1p(u))

def span_bound(W,delta=1.,*,uniform=False):
    """Range W of the log ratio, tilt interval of width delta. Nats."""
    W,delta=np.asarray(W,dtype=float),np.asarray(delta,dtype=float)
    if not (np.isfinite(W)&(W>=0)&(delta>=0)&(delta<=1)).all():
        raise ValueError('The span must be finite and nonnegative, width in [0,1]')
    return specht(h(W*delta/2) if uniform else logcosh(W*delta/4))

def _point(a,r,t):
    g=lsm(a+t*r)
    return (float(t),g,float(np.exp(g)@r))

def bracket_choice(L,U):
    """L,U are triples (tilt, log-probabilities, expected log ratio)."""
    if L[2]==0:return L[1]
    if U[2]==0:return U[1]
    if not L[2]<0<U[2]:raise ValueError('Root outside bracket')
    return lsm(np.logaddexp(L[1]+np.log(U[2]),U[1]+np.log(-L[2])))

def steps(a,b,limit=50):
    """Generate (bisections, log w, analytic cap, local cap, feasibility error).
    The local cap uses either endpoint KL. It requires no further root search.
    Both caps use real-arithmetic formulas, without numerical error bars.
    """
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)==0 or not np.isfinite([a,b]).all():
        raise ValueError('Need two matching finite log vectors')
    a,b=normalize(a),normalize(b)
    r=b-a;W=float(np.ptp(r))
    L,U=_point(a,r,0.),_point(a,r,1.)
    if W==0:
        yield 0,a,0.,0.,0.
        return
    if L[2]>0 or U[2]<0:
        raise ArithmeticError('Endpoint means have uncertain signs. Increase precision.')
    for i in range(limit+1):
        v=bracket_choice(L,U)
        gap=float(span_bound(W,U[0]-L[0]))
        local=max(0.,float(min(kl(v,L[1]),kl(v,U[1]))))
        yield i,v,gap,local,float(abs(np.exp(v)@r))
        if L[2]==0 or U[2]==0 or i==limit:return
        mid=.5*(L[0]+U[0])
        if mid in (L[0],U[0]):return
        M=_point(a,r,mid)
        if M[2]<0:L=M
        else:U=M

def solve(a,b,tol=1.e-5,limit=50):
    """Return log w, bisections and cap in nats. Resolve very small gaps separately."""
    if not np.isfinite(tol) or tol<1e-12:raise ValueError('Numerical tolerance too small')
    for i,v,gap,local,residual in steps(a,b,limit):
        if residual>1e-10:raise ArithmeticError('Feasibility lost')
        if min(gap,local)<=tol:return v,i,min(gap,local)
    raise ArithmeticError('No acceptable certificate within the iteration allowance')

def witness(W,d,uniform):
    """Bound attained by a centered bracket, without a dyadic path restriction."""
    R=W/2
    H=float(h(W*d/2) if uniform else logcosh(W*d/4))
    p=(H/(-np.expm1(-H))-1)/H
    r=np.array([-R,0.,R])
    target=np.log([p/2,1-p,p/2])
    q=target-np.array([H,0,H])
    a,b=lsm(q-r/2),lsm(q+r/2)
    if uniform:
        v=lsm(a+.5*r+h(d*r))
    else:
        v=bracket_choice(_point(a,r,(1-d)/2),_point(a,r,(1+d)/2))
    assert np.max(np.abs(v-target))<1.e-11
    actual=kl(v,tilted(a,b))
    cap=span_bound(W,d,uniform=uniform)
    assert abs(actual-cap)<1.e-11
    return [W,d,bool(uniform),float(actual),float(cap)]

def verify():
    rng=np.random.default_rng(31622)
    counts=dict(span_pairs=0,mixtures=0,bracket_steps=0,stopped=0)
    for size in (2,3,7,32,100):
        for scale in (.001,.05,.2,1.,4.,10.,25.):
            a=normalize(rng.standard_normal((128,size))*scale)
            b=normalize(rng.standard_normal((128,size))*scale)
            r=b-a;W=np.ptp(r,axis=-1)
            root=tilted(a,b)
            ell=lsm((a+b)/2+h(r))
            actual=kl(ell,root);cap=span_bound(W,uniform=True)
            assert np.all((actual<=cap+1.e-11)&(cap<=W**4/73728+1.e-11))
            counts['span_pairs']+=len(a)
            # Combine two arbitrary three-point mixtures on opposite sides of the root.
            # Recenter into an interior interval around the Chernoff point.
            lo,hi=np.zeros(len(a)),np.ones(len(a))
            for _ in range(51):
                t=(lo+hi)/2
                take=((np.exp(lsm(a+t[:,None]*r))*r).sum(-1)>0)
                lo,hi=np.where(take,lo,t),np.where(take,t,hi)
            d=.95*np.minimum(t,1-t)
            l,u=t-d,t+d
            loc1=rng.uniform(size=(len(a),3))
            loc2=rng.uniform(size=(len(a),3))
            logweights=lsm(rng.normal(size=(len(a),2,3)))
            def group(nodes,weights):
                z=lsm(a[:,None,:]+nodes[:,:,None]*r[:,None,:])
                return lsm(np.logaddexp.reduce(z+weights[:,:,None],axis=1))
            left=group(t[:,None]-d[:,None]*loc1,logweights[:,0,:])
            right=group(t[:,None]+d[:,None]*loc2,logweights[:,1,:])
            m1=(np.exp(left)*r).sum(-1)
            m2=(np.exp(right)*r).sum(-1)
            good=(m1<0)&(m2>0)
            assert good.all(),(size,scale,t[~good][:3],m1[~good][:3],m2[~good][:3],W[~good][:3])
            v=lsm(np.logaddexp(left+np.log(m2)[:,None],right+np.log(-m1)[:,None]))
            assert np.max(np.abs((np.exp(v)*r).sum(-1)))<1e-10
            cap=span_bound(W,u-l)
            assert np.all(kl(v,root)<=cap+1e-11)
            assert np.all(cap<=(W*(u-l))**4/8192+1.e-11)
            counts['mixtures']+=len(a)
            for j in range(12):
                for i,v,env,cap,res in steps(a[j],b[j],12):
                    assert res<1e-10 and kl(v,root[j])<=min(env,cap)+1e-11
                    counts['bracket_steps']+=1
                for tol in (1.e-5,1.e-7):
                    v,i,cap=solve(a[j],b[j],tol)
                    assert cap<=tol and kl(v,root[j])<=cap+1e-11
                    counts['stopped']+=1
    rows=[witness(W,d,u) for W in (.1,.2,.5,1.,2.,4.,8.,16.,32.,64.)
            for d in (.125,.25,.5,.75,1.) for u in (False,True)]
    assert solve(a[0],a[0])[1:]==(0,0.)
    assert abs(float(span_bound(.001)/.001**4)-1/8192)<1e-10
    assert abs(float(span_bound(.001,uniform=True)/.001**4)-1/73728)<1e-10
    return dict(**counts,columns=['W','delta','uniform','attained','cap'],witnesses=rows)

if __name__=='__main__':
    info=verify()
    out=Path(__file__).parent/'data';out.mkdir(exist_ok=True)
    (out/'anytime.json').write_text(json.dumps(info,indent=2)+'\n')
    print({k:v for k,v in info.items() if isinstance(v,int)},len(info['witnesses']),'witnesses')

