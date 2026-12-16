"""NumPy checks of the matrix supplement, using natural logarithms throughout.

These are independent sanity checks of the formulas. The uniform upper bound
is proved in the paper. This script uses small full-rank complex matrices only.
"""
from pathlib import Path
import json
import numpy as np

def tr(a):return float(a.trace().real)
def norm(a):return float(np.max(np.abs(np.linalg.eigvalsh(a))))
def spectral(a,f):
    p,u=np.linalg.eigh(a)
    return (u*f(p))@u.T.conj()
def log(a):return spectral(a,np.log)
def exp(a):return spectral(a,np.exp)
def KL(a,b):return tr(a@(log(a)-log(b)))
def tilt(r,x):
    n=exp(log(r)+x)
    return n/tr(n)
def Q(r,x,y):
    p,u=np.linalg.eigh(r)
    x=u.T.conj()@x@u;y=u.T.conj()@y@u
    z=np.log(p);d=z[:,None]-z
    l=np.divide(p[:,None]-p,d,out=np.broadcast_to(p,d.shape).copy(),where=np.abs(d)>1e-12)
    return float(np.real((l*x*y.conj()).sum()))
def V(r,x,y):return Q(r,x,y)-tr(r@x)*tr(r@y)
def filter_gap(r,x,A):
    p,u=np.linalg.eigh(r)
    f=np.log(p);d=np.abs(f[:,None]-f)
    v=u.T.conj()@x@u
    K=A/np.maximum(d,A)*v
    g=np.maximum(d/A,1.)
    weighted=float((p[:,None]*np.abs(v)**2*(g-1)/g**2).sum())
    return u@K@u.T.conj(),weighted

def harmonic():
    # Use the Cauchy angle to check the harmonic integral. For checking the
    # truncated part, integrate separately to avoid a cutoff discontinuity.
    x,w=np.polynomial.legendre.leggauss(400)
    def H(R,z):
        return np.exp(np.logaddexp(0.,z)-np.logaddexp(0.,z+R))
    def integral(R,left,right):
        m,d=(left+right)/2,(right-left)/2
        return float((d/np.pi)*np.dot(w,H(R,np.pi*np.tan(m+d*x))))
    n=0;worst=0.
    for A in [1.,2.,3.,8.,16.,32.,100.,500.,2000.]:
        a=np.arctan(A/np.pi)
        tail=integral(0.,a,np.pi/2)+float(np.dot(w,np.exp(-np.pi*np.tan(a+(.5*x+.5)*(np.pi/2-a))))*(np.pi/2-a)/(2*np.pi))
        for u in [0.,.01,.1,.25,.7,1.,1.1,1.5,1.9,2.,2.1,2.5,3.,5.,12.]:
            r=A*u
            b=np.exp(-r)
            logmean=-np.expm1(-r)/r if r else 1.
            if r<40:
                direct=integral(r,-np.pi/2,np.pi/2)
                worst=max(worst,abs(logmean-direct))
                assert abs(logmean-direct)<2e-7
            # Split the inner integral at its transition.
            pts=[-a]+[np.arctan((z-r)/np.pi)for z in [-40.,-8.,0.,8.,40.] if abs(z-r)<A]+[a]
            J=sum(integral(r,left,right)for left,right in zip(pts,pts[1:]))+(1+b)*tail
            f=1/max(u,1.)
            profile=f*(1-f)
            assert profile<=.25
            estimate=((1-2*f)*logmean+f*f*J)/(1+b)
            assert estimate>=-5e-9 and estimate<=profile/A+15/A**2+1e-9,(A,u,J,estimate,logmean)
            n+=1
    return n,worst

def check():
    rng=np.random.default_rng(24712)
    n=0
    for dim in [2,3,5,9,16]:
        def draw():
            x=rng.normal(size=(dim,dim))+1j*rng.normal(size=(dim,dim))
            y=x+x.conj().T
            return y/norm(y)
        for scale in [.45,1.,3.,7.]:
            for h in [.001,.01,.05,.25]:
                for iteration in range(4):
                    r=exp(draw()*scale);r/=tr(r)
                    A=[1.,2.,3.,6.][iteration]
                    x,y=draw(),draw()
                    states=[x,y,-(x+y)*.5]
                    assert norm(.25*x+.25*y+.5*states[2])<1e-10
                    probs=[.25,.25,.5]
                    models=[tilt(r,h*z)for z in states]
                    w=sum(v*p for v,p in zip(models,probs))
                    delta=float(np.linalg.svd(w-r,compute_uv=False).sum())
                    second=sum(p*norm(z)**2 for p,z in zip(probs,states))
                    third=sum(p*norm(z)**3 for p,z in zip(probs,states))
                    assert delta<=3*h*h*second+1e-10
                    D=KL(w,r)
                    exact=sum(p*(KL(v,r)-KL(v,w))for p,v in zip(probs,models))
                    assert abs(exact-D)<1e-10
                    dual=cost=upper=0.
                    for p,z,v in zip(probs,states,models):
                        k,m=filter_gap(r,z,A)
                        assert norm(k)<=2*norm(z)+1e-10
                        dual+=p*(KL(v,r)-h*tr(v@k)+np.log(tr(exp(log(w)+h*k))))
                        cost+=p*(V(r,z,z)-2*V(r,z,k)+V(w,k,k))
                        upper+=p*(2*m/A+30*tr(r@z@z)/A**2)
                    assert D<=dual+1e-9 and dual<=h*h*cost/2+18*h**3*third+1e-9
                    assert cost<=upper+(6*A*(1+np.exp(A))+16)*delta*second+1e-9
                    # A two-endpoint admissible head. Check the root and the
                    # one-sided excess with the log-Euclidean convention.
                    a,b=models[:2];g=log(a);d=log(b)-g
                    s,t=0.,1.
                    for i in range(48):
                        m=(s+t)/2;mid=exp(g+m*d)
                        if tr(mid@d)>0:t=m
                        else:s=m
                    root=mid/tr(mid)
                    l,u=tr(a@d),tr(b@d)
                    v=(u*a-l*b)/(u-l)
                    assert abs(tr(v@d))<1e-10 and abs(tr(root@d))<1e-10
                    assert abs(KL(v,a)+np.log(tr(mid))-KL(v,root))<2.e-9
                    n+=1
    k,error=harmonic()
    return dict(complex_mixtures=n,brackets=n,harmonic_checks=k,quadrature_error_below_2e_7=bool(error<2e-7))
if __name__=='__main__':
    out=check()
    d=Path(__file__).parent/'data';d.mkdir(exist_ok=True)
    (d/'matrix_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)

