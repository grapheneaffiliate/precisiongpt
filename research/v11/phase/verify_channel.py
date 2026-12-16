"""Numerical tests independent of the analytic proofs. NumPy only."""
from pathlib import Path
import itertools,json
from channel import *
from loground import radius,witness,plan,reverse_radius

def direct(p,gaps,d,s):
    """Independent quadrature of continuous Sibson information, away from jumps."""
    u,v=np.polynomial.legendre.leggauss(18)
    t=np.r_[0.,np.cumsum(gaps[:-1])]
    z=(t+gaps*(1+u[:,None])/2).ravel()
    ww=(gaps*v[:,None]/2).ravel()
    density=d*np.exp(d*np.remainder(z[None,:]-t[:,None],1))/math.expm1(d)
    assert abs(density@ww-1).max()<1e-11
    if s==1:
        return float(p@(density*np.log(density/(p@density)))@ww)
    inside=(p@(density**s))**(1/s)
    return float(s/(s-1)*math.log(inside@ww))

def exact_check():
    if not __debug__:raise RuntimeError('Enable assertions')
    rng=np.random.default_rng(76491)
    trials=dict(prior=0,geometry=0,full=0,quadrature=0,perturbations=0,
                integer_compositions=0,capacity_derivatives=0,orders=[.07,.25,.5,.9,1.,1.25,2.,4.,11.])
    for s in trials['orders']:
        for case in range(36):
            m=int(rng.integers(2,14))
            l=rng.dirichlet(np.full(m,2.))
            d=float(rng.uniform(.15,8.))
            p=rng.dirichlet(np.full(m,2.))
            w=transition(l,d)
            ref=information(p,w,s)
            assert abs(ref-direct(p,l,d,s))<1.e-10
            trials['quadrature']+=1
            Z,r=best_prior(l,d,s)
            assert abs(Z-information(r,w,s))<1.e-10 and ref<=Z+1.e-10
            gauge=capacity(m,d,s)
            uni=np.full(m,1/m)
            assert abs(gauge-information(uni,transition(uni,d),s))<1.e-10
            assert gauge>=Z-1e-10 and gauge<=np.log(m)+1e-10
            trials['prior']+=1
            trials['full']+=1
            # Directly compare the channel gap in reverse to Renyi divergence
            # of the unnormalized powers' interval masses.
            h=transition(l,s*d)
            v=p@h
            a=r@h
            if s==1:difference=v@np.log(v/a)
            else:difference=np.log(np.sum(a*(v/a)**(1/s)))/(1/s-1)
            assert abs(Z-ref-difference)<1.e-10
            for i in range(12):
                u=rng.dirichlet(np.full(m,2.))
                assert information(u,w,s)<=Z+1.e-10
                trials['perturbations']+=1
            if case>=6:continue
            G,e,b=best_gaps(p,d,s)
            assert abs(G-information(p,transition(e,d),s))<1e-10
            assert G>=ref-1e-10 and G<=gauge+1.e-10
            if s==1:
                rev,rstar=reverse_radius(p,d)
                assert abs(G-rev)<1.e-10 and abs(b-rstar).max()<1.e-10
            # Perturb every coordinate, holding the sum fixed.
            for i in range(1,m):
                u=np.zeros(m)
                u[i]=min(e[0],e[i])*1.e-4
                u[0]=-u[i]
                for eps in [1.,-1.]:
                    assert information(p,transition(e+eps*u,d),s)<=G+1.e-10
            for j in range(24):
                x=rng.dirichlet(np.full(m,1.))
                assert information(p,transition(x,d),s)<=G+1.e-10
                trials['perturbations']+=1
            trials['geometry']+=1
        p=np.array([.09,.41,.5])
        G,e,_=best_gaps(p,2.1,s)
        for x,y in itertools.combinations(range(1,85),2):
            l=np.array([x,y-x,85-y])/85
            assert information(p,transition(l,2.1),s)<=G+1.e-11
            trials['integer_compositions']+=1
    for i in range(80):
        n=int(rng.integers(2,25))
        p=rng.dirichlet(np.full(n,1.6))
        d=float(rng.uniform(.1,4.))
        # Low-order slope from a finite matrix output law at the
        # equal-loss offsets. Richardson extrapolation on the order.
        a=witness(p,d)
        r=plan(p,d,a)
        v=np.array([np.exp(a-d*r.code(i))for i in range(len(r.weights))])
        q=v/v.sum(1,keepdims=True)
        w=q.T*r.weights[None,:]/p[:,None]
        assert np.max(np.abs(w.sum(1)-1))<2e-12
        t=.0002
        s1=information(p,w,t)/t
        s2=information(p,w,t/2)/(t/2)
        assert abs(2*s2-s1-radius(p,d))<4e-8
        trials['capacity_derivatives']+=1
    return trials

if __name__=='__main__':
    result=exact_check()
    print(result)
    root=Path(__file__).resolve().parent/'data'
    root.mkdir(exist_ok=True)
    (root/'channel.json').write_text(json.dumps(result,indent=2)+'\n')

