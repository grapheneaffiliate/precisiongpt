"""Independent small-instance checks for the grid and the two exact radii.

Offline. NumPy only. The reverse test constructs a dual affine minorant
through the sampled states by a linear solve, then checks every point
on several larger grids. Tolerances concern numerical tests only.
"""
from pathlib import Path
from functools import lru_cache
from itertools import product
import math,json
import numpy as np
import loground as R

def kl(p,q):
    return (p*(np.log(p)-np.log(q))).sum(-1)

def actual(p,d,a,plan):
    q=np.array([R.decode(plan.code(i),d,a)for i in range(len(plan.weights))])
    assert abs(math.fsum(plan.weights)-1)<1e-11
    assert np.max(abs(plan.weights@q-p))<3e-12
    assert np.max(abs(kl(p,q)-plan.forward))<1e-11
    assert np.max(abs(kl(q,p)-plan.reverse))<1e-11
    return q

def identities(p,d,a):
    plan=R.plan(p,d,a)
    q=actual(p,d,a,plan)
    upper=R.radius(p,d)
    assert plan.weights@plan.forward<=upper+3e-12
    assert upper<=R.phi(d)-R.phi(d/len(p))+1e-12
    assert upper<=d*d/24*(1-p@(p*p))+2e-12
    # Independent, direct construction of every jump. Separate ties
    # in a fixed order. The total integral telescopes across a tied jump.
    f=R.grid(p,d,a)[-1]
    j=np.argsort(-f,kind='stable')
    x=f[j]
    v=p[j]
    def primitive(y):return .5*y*y-y*np.log(y)
    h=0.;back=0.;r=[]
    for i,prob in enumerate(v):
        phase=1.-x[i]+x-(np.arange(len(x))<=i)
        after=d/math.expm1(d)*(v@np.exp(d*phase))
        before=after+d*prob
        h+=(primitive(before)-primitive(after))/d
        back+=(before*np.log(before)-after*np.log(after)-d*prob)/d
        r.append(math.log1p(d*prob/after)/d)
    assert abs(math.fsum(r)-1)<3e-11 and min(r)>0
    assert abs(plan.weights@plan.forward+h-R.phi(d))<5e-10
    assert abs(plan.weights@plan.reverse+back-R.tilt(d))<5e-10
    v2=v@((np.log(v)-np.log(r))+R.tilt(d*np.array(r)))
    assert abs(v2-back)<5e-10
    return q

@lru_cache(None)
def cube(n,side):
    k=np.array(list(product(range(side),repeat=n)))
    return k[k.min(1)==0]

def local(p,q,d):
    j=np.argsort(q/p)
    return np.min(np.cumsum(q[j])-np.expm1(d*np.cumsum(p[j]))/math.expm1(d))

def small(p,d,a):
    plan=R.plan(p,d,a)
    v=actual(p,d,a,plan)
    assert len(v)==len(p)
    b=np.linalg.solve(v,kl(v,p))
    assert abs(b@p-plan.weights@plan.reverse)<1.e-11
    # Test optimality against all codewords up to this range, including
    # integer changes in more than one coordinate. d is moderate in this test.
    grid=cube(len(p),6)
    u=np.exp(a-grid*d)
    q=u/u.sum(1,keepdims=True)
    assert (kl(q,p)-q@b).min()>-1.e-10
    assert abs(kl(p,q).min()-min(plan.forward))<1.e-10
    # Characterize optimal points by likelihood-ratio prefixes.
    pord=np.argsort(q/p,axis=1)
    y=np.take_along_axis(q,pord,axis=1)
    z=np.cumsum(y,axis=1)-np.expm1(d*np.cumsum(p[pord],axis=1))/math.expm1(d)
    cond=np.all(z>=-5e-12,axis=1)
    optimum=kl(p,q)<=min(plan.forward)+5e-12
    assert np.array_equal(optimum,cond)
    return len(grid)

def tests():
    if not __debug__:raise RuntimeError('Enable assertions')
    rng=np.random.default_rng(17006)
    out=dict(grid_instances=0,grid_points=0,identities=0,forward_witness=0,
             reverse_witness=0,degenerate=0,finite_grids=0)
    for n in range(2,7):
        for _ in range(40):
            d=rng.uniform(.11,3.25)
            p=rng.dirichlet(np.full(n,1.8))
            a=np.log(p)+d*rng.uniform(.01,.99,size=n)
            out['grid_points']+=small(p,d,a)
            out['grid_instances']+=1
    for i in range(1000):
        n=int(rng.integers(2,31))
        p=rng.dirichlet(np.full(n,.8))
        d=float(rng.uniform(.1,9.))
        a=rng.normal(size=n)
        identities(p,d,a)
        out['identities']+=1
        vf=R.radius(p,d)
        a=R.witness(p,d)
        m=R.plan(p,d,a)
        actual(p,d,a,m)
        assert abs(m.forward-vf).max()<5e-11
        out['forward_witness']+=1
        if i<32:
            vr,r=R.reverse_radius(p,d)
            b=R.witness(p,d,r)
            l=R.plan(p,d,b)
            actual(p,d,b,l)
            assert abs(l.weights@l.reverse-vr)<1.e-10
            assert m.weights@m.reverse<=vr+1e-10
            assert R.tilt(d)+1e-11>=vr>=-1e-11 and vr<=-p@np.log(p)+1e-10
            for _ in range(10):
                z=R.plan(p,d,rng.normal(size=n))
                assert z.weights@z.reverse<=vr+1e-10
            out['reverse_witness']+=1
        levels=int(rng.integers(2,512))
        step=np.nextafter((np.log1p((p.max()-p)/p).max())/(levels-1),np.inf)
        finite=R.plan(p,step)
        for k in [R.sample(p,step,rng),finite.best(),finite.sample(rng)]:
            assert k.min()>=0 and k.max()<levels
        out['finite_grids']+=1
    for d in (.25,1.,4.,8.):
        for n in (1,2,8,57,100):
            p=np.full(n,1./n)
            identities(p,d,None)
            assert np.array_equal(R.plan(p,d).best(),np.zeros(n))
            p=np.arange(1.,n+1);p/=p.sum()
            identities(p,d,np.log(p)+np.linspace(.25,.25,n))
            out['degenerate']+=2
    return out
if __name__=='__main__':
    raw=tests()
    print(raw)
    target=Path(__file__).resolve().parent/'data'
    target.mkdir(exist_ok=True)
    (target/'checks.json').write_text(json.dumps(raw,indent=2)+'\n')

