"""Numerical checks of commuting rigidity, sign fields and normalization.
This is a test program. The dimensional statements are proved in the paper.
"""
from decimal import Decimal as D, localcontext
from pathlib import Path
from itertools import combinations,product
import numpy as np
import json
def scalar(h,forward=False):
    """Solve either monotone equation by bisection and return the KL in nats."""
    with localcontext()as ctx:
        ctx.prec=76
        h=D(h);s=(2*h).exp()
        u=((s-1)/(s+1))**2
        low,high=D(0),D(1)
        for i in range(206):
            m=(low+high)/2
            x=m*u
            a=((1+x)/(1-x)).ln()/2/x
            if forward:
                left=(1-x*x)*a
                right=(1-u)*(1+u*m*m)/(1-u*m*m)
                up=left>right
            else:
                left=a
                right=(1-u*m*m)/((1-u)*(1+u*m*m))
                up=left<right
            if up:low=m
            else:high=m
        m=(low+high)/2
        r=m*(1-u)/(1-u*m*m)
        p,q=(1+m)/2,(1+r)/2
        if not forward:p,q=q,p
        kl=p*(p/q).ln()+(1-p)*((1-p)/(1-q)).ln()
        assert kl>0 and abs(left-right)<D('1e-47')
        if h<D('1e-5')and not forward:
            assert abs((m*m-D('.5'))/h**2-1/D(6))<D('1e-8')
            assert abs((kl/h**4-D('.125'))/h**2+1/D(12))<D('1e-8')
        return dict(h=float(h),m=float(m),kl=float(kl))

def binary_kl(p,q):
    return p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))
def KL(p,q):
    return (p*np.log(p/q)).sum(axis=-1)
def vertex_signs():
    s=np.array(list(product((-1.,1.),repeat=3)))
    b=np.array([1.,0,0,0])
    X=np.vstack((np.ones(len(s)),s.T))
    laws=[]
    for n in range(1,5):
        for ii in combinations(range(len(s)),n):
            x=X[:,ii];p,res,rank,_=np.linalg.lstsq(x,b,rcond=None)
            if rank==n and p.min()>1.e-10 and np.linalg.norm(x@p-b)<1.e-10:
                a=np.zeros(len(s));a[list(ii)]=p;laws.append(a)
    assert len(laws)==6
    return s,np.stack(laws)
def check_discrete(rng):
    s,z=vertex_signs()
    assert np.allclose(z@s,0)
    count=0
    for h in (.01,.3,1.,3.):
        limits=[scalar(str(h),f) for f in (True,False)]
        t=np.tanh(h);u=t*t
        for i in range(40):
            p=rng.uniform(.03,1,size=3);p/=p.sum()
            m0=s@p
            q=p*(1+t*s)/(1+t*m0[:,None])
            pairs=(q+q[::-1])/2
            avg=z@q
            weights=z*(1-t*m0)
            assert (weights>=0).all()and np.allclose(weights.sum(1),1)
            assert np.allclose(avg,weights@pairs,atol=2e-14,rtol=0)
            # Nontrivial subsets. The empty subset would add zero.
            m=np.abs(m0[1:-1])
            r=m*(1-u)/(1-u*m*m)
            a,b=(1+m)/2,(1+r)/2
            for f,lim in enumerate(limits):
                point=lim['m']
                ub=np.sort(m)
                ix=np.searchsorted(ub,point)
                nearby=ub[max(ix-1,0):ix+1]
                y=nearby*(1-u)/(1-u*nearby**2)
                col=((1+nearby)/2,(1+y)/2)
                if f==0:
                    v=KL(p,avg);d=binary_kl(a,b);near=binary_kl(*col)
                else:
                    v=KL(avg,p);d=binary_kl(b,a);near=binary_kl(*col[::-1])
                assert abs(v.max()-d.max())<3e-12 and abs(d.max()-near.max())<3e-12
                assert d.max()<=lim['kl']+3e-12
                count+=1
    return count

def normalization(rng):
    count=0
    for n in (2,4,7,12):
        for _ in range(24):
            p=rng.uniform(.1,1,n);p/=p.sum()
            root=np.sqrt(p)
            h=rng.normal(size=(5,n,n))+1j*rng.normal(size=(5,n,n))
            h=h+h.conj().transpose(0,2,1)
            u=rng.uniform(.1,1,5);u/=u.sum()
            h-=np.tensordot(u,h,axes=1)
            h*=.96/np.max(np.abs(np.linalg.eigvalsh(h)))
            X=h*root[:,None]*root[None,:];A=np.diag(p)
            t=np.trace(X,axis1=1,axis2=2).real
            lhs=(A+X)/(1+t[:,None,None]);rhs=(A-X)/(1-t[:,None,None])
            assert np.allclose(lhs,(1-t[:,None,None])*(lhs+rhs)/2+X,rtol=0,atol=1.e-14)
            assert np.allclose(np.tensordot(u,lhs,axes=1),
                               np.tensordot(u*(1-t),(lhs+rhs)/2,axes=1),atol=1.e-14,rtol=0)
            count+=1
    return count
def rigidity(rng):
    count=0
    # Distinct and slightly perturbed sign profiles, including near-optimizers.
    for n in (2,4,12,21):
        for k in range(90):
            z=rng.uniform(.01,1,n);z/=z.sum()
            p=z.copy()
            y=rng.uniform(-1,1,size=(6,n));y-=y.mean(0)
            y/=np.abs(y).max()
            if k%3:
                e=rng.uniform(0,.0002)
                p[0]=(1+2**(-.5))/2
                p[1:]=z[1:]*((1-p[0])/z[1:].sum())
                v=np.r_[1.,-np.ones(n-1)]
                y=(1-e)*np.array([v,-v]*3)+e*y
            a0=y@p
            a=abs(a0);m=a.mean()
            v=(y*y)@p-a*a
            U=((y-a0[:,None])**2-v[:,None])/2
            N=np.sum((U-U.mean(0))**2*p,axis=1).mean()
            d=1-(y*y)@p
            diff=(y[:,:,None]-y[:,None,:])**2
            chi=(p[None,:,None]*p[None,None,:]*diff*(4-diff)).sum((1,2))/8
            assert (chi>=d*v/2-1.e-13).all()
            f=np.dot(U.mean(0)**2,p)/2
            assert abs(.25-2*f-N-((v-.5)**2+chi).mean())<1.e-13
            if abs(.5-m*m)<=.001:
                delta=N+d.mean()+a.var()
                assert .5*m*m*(1-m*m)-f>=delta/400-1.e-13
                count+=1
    return count

def main():
    rng=np.random.default_rng(815023)
    values=['1e-7','1e-4','.01','.05','.1','.25','.5','1','2','4','8']
    out=dict(binary_reverse=[scalar(x)for x in values],binary_forward=[scalar(x,True)for x in values],
        discrete_kl_checks=check_discrete(rng),complex_normalizations=normalization(rng),local_loss_checks=rigidity(rng))
    p=Path(__file__).resolve().parent/'data';p.mkdir(exist_ok=True)
    (p/'matrix_sign.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['discrete_kl_checks'],out['complex_normalizations'],out['local_loss_checks'])
if __name__=='__main__':main()
