"""Independent checks for the sharp log-mean gap and single-node uncertainty.

Only NumPy is required. All divergences are in nats. Use finite log probabilities
of full-support distributions. The functions also accept batches along axis 0.
"""
from pathlib import Path
import json, numpy as np

def lsm(x):
    u=x-x.max(-1,keepdims=True)
    return u-np.log(np.exp(u).sum(-1,keepdims=True))

def h(d):
    """log(sinh(d/2)/(d/2)), with its continuous extension at zero."""
    d=np.abs(np.asarray(d,dtype=float))
    y=np.maximum(d,1.e-2)
    z=np.minimum(d,1.e-2)**2
    return np.where(d<1.e-2,z*(1/24+z*(-1/2880+z/181440)),y*.5+np.log(-np.expm1(-y)/y))

def bound(R):
    """Best upper bound depending only on the largest absolute log ratio."""
    H=h(R)
    v=np.maximum(1.e-3,H)
    u=v/(-np.expm1(-v))-1
    return np.where(H<1.e-3,(H**2)*(1/8-H**2/576),u-np.log1p(u))

def tilted(a,b,num=60):
    r=b-a
    lo=np.zeros_like(r[...,:1]);hi=lo+1
    for _ in range(num):
        mid=.5*(lo+hi)
        g=lsm(a+mid*r)
        up=(np.exp(g)*r).sum(-1,keepdims=True)>0
        hi=np.where(up,mid,hi)
        lo=np.where(up,lo,mid)
    return lsm(a+.5*(lo+hi)*r)

def kl(a,b):
    return (np.exp(a)*(a-b)).sum(-1)

def assess(a,b):
    r=b-a
    R=np.abs(r).max(-1)
    L=lsm((a+b)*.5+h(r))
    T=tilted(a,b)
    C=kl(T,a)
    loss=kl(L,T)
    eq=lambda y:float(np.abs(y).max())
    assert eq(kl(L,a)-kl(L,b))<1e-10 and eq(kl(T,a)-kl(T,b))<1e-10
    assert eq(kl(L,a)-C-loss)<1e-10
    assert np.all(loss<bound(R)+1.e-11) and np.all(bound(R)<=R**4/4608+1.e-11)
    return R,C,loss,L,T

def witness(R):
    # Start at the normalized geometric midpoint. Choose mass so that
    # the outer two atoms have combined log-mean probability p.
    H=float(h(R));c=H/(-np.expm1(-H))
    p=(c-1)/H
    v=np.log([p/2,1.-p,p/2])-np.array([H,0,H])
    r=np.array([-R,0,R])
    a=lsm(v-r/2);b=lsm(v+r/2)
    _,_,loss,_,_=assess(a,b)
    assert abs(float(loss-bound(R)))<1.e-11
    return [R,float(loss),float(bound(R)),float(R**4/4608)]

def geometry():
    rng=np.random.default_rng(8900)
    n=0;cases=[]
    for size in (2,3,4,8,32,100):
        for scale in (.01,.1,.5,1,3,7,20):
            a=lsm(rng.normal(size=(128,size))*scale)
            b=lsm(rng.normal(size=(128,size))*scale)
            R,C,loss,L,T=assess(a,b)
            if size==2:assert np.max(loss)<1.e-12
            c=lsm(rng.normal(size=(128,size)))
            p=lsm(rng.normal(size=(128,size)))
            for y in L,T:
                gap=((np.exp(y)-np.exp(p))*(c-a)).sum(-1)-(kl(p,c)-kl(p,a))
                assert np.max(np.abs(gap-(kl(y,a)-kl(y,c))))<1.e-10
            n+=len(a)
    for R in (.025,.125,.25,.5,1.,2.,4.,8.,16.,32.):cases.append(witness(R))
    return dict(pairs=n,columns=['R','attained','bound','quartic'],extremizers=cases)

def radius():
    rng=np.random.default_rng(188)
    # Five n-by-n blocks in a fully connected causal graph.
    n=4
    count=0
    for trial in range(1024):
        J=rng.normal(size=(n*5,n*5))*.14
        for i in range(5): J[i*n:(i+1)*n,i*n:]=0
        I=np.eye(5*n)
        s=rng.normal(size=5*n)
        r=rng.normal(size=5*n)
        r[:-n]=0
        if trial%4==0:s[:2*n]=0
        # Include single masks and signed mask comparisons.
        m=rng.integers(-int(trial%2),2,size=5*n)
        if trial%5==0:m[:]=1
        dh=np.linalg.solve(I-J,s)
        v=np.linalg.solve(I-J,m*s)
        g=np.linalg.solve((I-J).T,r)
        k=n*int(rng.integers(1,5));rows=slice(k,k+n)
        d=dh[:k];u=v[:k].copy()
        if d@d>0:u-=d*((d@u)/(d@d))
        rho=float(rng.uniform(0,3))
        factor=np.linalg.norm(g[rows])*np.linalg.norm(u)
        for sign in (-1,1):
            D=np.zeros_like(J)
            if factor>1.e-11:D[rows,:k]=np.outer(g[rows],u)*(sign*rho/factor)
            assert np.linalg.norm(D@dh)<1.e-9 and np.linalg.norm(D)<=rho+1.e-11
            result=r@np.linalg.solve(I-J-D,m*s)-r@v
            assert abs(result-sign*rho*factor)<1.e-9
        count+=1
    return count

if __name__=='__main__':
    out=geometry()
    out['graphs']=radius()
    (Path(__file__).parent/'data').mkdir(exist_ok=True)
    (Path(__file__).parent/'data/geometry.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['pairs'],'distributions,',out['graphs'],'graphs,',len(out['extremizers']),'exact extremizer constructions')

