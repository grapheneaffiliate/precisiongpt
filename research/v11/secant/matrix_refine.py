"""Checks of the correction to the unrestricted matrix result.

The proof controls the limit uniformly. The finite-dimensional and decimal
checks here do not certify a numerical bound on the asymptotic remainder.
The earlier two-level calculation used k=2L. This file uses the new root.
"""
from decimal import Decimal as D, localcontext
from pathlib import Path
import math, json
import numpy as np
from matrix_limit import ln1minus
from matrix_check import tr, norm, spectral

def witness(L,uniform=False):
    """Compute the larger root and evaluate the explicit witness in nats."""
    with localcontext() as c:
        c.prec=84
        c.Emin,c.Emax=-9999999,9999999
        h=(-L).exp()
        v=h/(D(3).sqrt() if uniform else D(1))
        S=-v.ln()
        A=2*S+2*(4*S).ln()
        for _ in range(9):
            A-=(A-2*S-2*(2*A).ln())/(1-2/A)
        lam=(-A).exp()
        assert A>2 and abs(2*A*lam.sqrt()/v-1)<D('1e-70')
        q=lam**2/(1+lam**2)
        def minority(y):
            y2=(h*y)**2
            r=(A*A+y2).sqrt()
            e=y2/(r+A)
            term=(-2*r).exp()
            weight=e.exp()*(1+term)/(1+lam**2)
            p=y2/(2*r*(r+A))+A/r*term/(1+term)
            return p,weight
        if uniform:
            num=den=D(0)
            # Simpson from zero to one by symmetry.
            n=128
            for i in range(n+1):
                p,z=minority(D(i)/n)
                coeff=z*(1 if i in (0,n) else 4 if i%2 else 2)
                num+=p*coeff;den+=coeff
            p=num/den
        else:p=minority(1)[0]
        kl=p*(p/q).ln()+(1-p)*(ln1minus(p)-ln1minus(q))
        ev=lam*(A-1)
        scale=L/(h*h)
        assert kl>0
        assert abs(kl/ev-1)<D('1e-10') or L<16
        return dict(L=float(L),A=float(A),scaled_pair=float(kl*scale),
                    scaled_envelope=float(ev*scale),relative_difference=float(abs(kl/ev-1)),
                    leading=float(D(1)/(24 if uniform else 8)))

def positive(a):return np.maximum(0,np.linalg.eigvalsh(a)).sum()
def entropy(a,b):
    v=np.linalg.eigvalsh(a)
    return np.sum(v*np.log(v))-tr(a@np.diag(np.log(b)))+np.sum(b)-tr(a)

def integrate(a,b,quadrature):
    """Test Frenkel's two integrals, split at generalized eigenvalues."""
    s,t=quadrature
    ans=0.
    for j,(x,y) in enumerate(((a,b),(b,a))):
        v=spectral(y,lambda p:1/np.sqrt(p))
        knots=np.unique([1.,*np.linalg.eigvalsh(v@x@v).clip(min=1)])
        for l,r in zip(knots[:-1],knots[1:]):
            u=(l+r)/2+s*(r-l)/2
            diff=x[None,:,:]-u[:,None,None]*y[None,:,:]
            area=np.maximum(0,np.linalg.eigvalsh(diff)).sum(axis=1)
            ans+=np.dot(t,area/(u**(j+1)))*(r-l)/2
    return ans

def field(rng,n):
    x=rng.standard_normal((n,n))+1j*rng.standard_normal((n,n))
    h=x+x.T.conj()
    return h/norm(h)
def gx(x):
    g=np.zeros_like(x)
    nz=x>1.e-7
    g[nz]=(1+1/x[nz])*np.log1p(x[nz])-1
    t=x[~nz];g[~nz]=t*(.5-t/6+t*t/12)
    return g

def trials():
    rng=np.random.default_rng(78125)
    quad=np.polynomial.legendre.leggauss(96)
    pos=tangent=0
    for n in (2,3,5,9):
        for i in range(60):
            b=rng.uniform(.3,1.,size=n)
            b/=b.sum()
            v=field(rng,n)
            a=spectral(v,np.exp)
            a*=rng.uniform(.5,1.7)/tr(a)
            actual=entropy(a,b)
            diff=integrate(a,np.diag(b),quad)
            assert abs(actual-diff)<3e-8,(actual,diff)
            pos+=1
            # Include arbitrary complex insertions as well as filtered ones.
            for filtered in (False,True):
                A=rng.uniform(2.2,8.)
                p=np.exp(-rng.uniform(0,2.2*A,size=n));p/=p.sum()
                u=np.log(p[None,:]/p[:,None])
                lam=math.exp(-A)
                if filtered:
                    phi=np.zeros_like(u); mask=(u>A/2)
                    phi[mask]=2*A*np.clip(6*u[mask]/A-3,0,1)*(-np.expm1(-u[mask]/2))/u[mask]
                    C=phi*v
                else:
                    C=(v+1j*field(rng,n))*rng.uniform(.1,1.4)
                V=C*np.sqrt(p)
                H=V.T.conj()@V
                M=max(1,norm(C.T.conj()@C))
                X=lam*V@V.T.conj()
                left=entropy(np.diag(p)+X,p)/lam
                d,R=np.linalg.eigh(H)
                basis=np.abs(V@R)**2
                upper=np.sum(basis*gx(lam*d.clip(min=0)[None,:]/p[:,None]))
                assert -2.e-10<=left<=upper+2.e-10,(left,upper)
                z=H-np.diag(p)
                m=(p[None,:]-p[:,None])
                T=np.divide(u,m,out=np.zeros_like(u),where=(m!=0))
                np.fill_diagonal(T,1/p)
                K=np.sum(abs(z)**2*T)
                x=lam*p[None,:]/p[:,None]
                J=np.sum(abs(V)**2*np.log1p(x)/x)
                lin=np.sum(abs(V)**2*(1+gx(x)))-1
                final=lin+K+np.sqrt(M*K*J)
                assert upper<=final+1.e-10,(upper,final)
                # Check the common logarithmic derivative identity.
                assert abs(tr(H@(T*z))-tr(z)-K)<1e-10
                tangent+=1
    return {'positive_part_integrals':pos,'trace_and_tangent_bounds':tangent}

def scalar():
    n=0
    for A in (128,256,512,1024,10_000,100_000):
        r=A*np.unique(np.r_[np.linspace(-1,5,6001),[.5,2/3,1.5,2],np.logspace(0,8,129)])
        phi=np.zeros_like(r)
        j=r>A/2
        phi[j]=2*A*np.clip(6*r[j]/A-3,0,1)*(-np.expm1(-r[j]/2))/r[j]
        v=r-A
        H=np.ones_like(v)
        a=v>-40
        H[a]=(1+np.exp(-v[a]))*np.logaddexp(0,v[a])
        delta=(phi-1)**2+(r<=1.5*A)
        assert np.all(phi**2*H<=A*(1-delta/200)+2e-12*A)
        n+=r.size
    return n

def main():
    L=[D(i) for i in (2,3,4,6,8,10,16,32,64,100,1000,10_000,100_000)]
    report=dict(endpoint=[witness(x) for x in L],integral=[witness(x,True) for x in L],
                scalar_checks=scalar(),**trials())
    dest=Path(__file__).resolve().parent/'data'
    dest.mkdir(exist_ok=True)
    (dest/'matrix_refine.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['positive_part_integrals'],report['trace_and_tangent_bounds'],report['scalar_checks'])
    for x in report['endpoint'][:6]:print(x)
if __name__=='__main__':main()
