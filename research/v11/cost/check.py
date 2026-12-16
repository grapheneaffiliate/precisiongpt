"""Deterministic independent controls for note 08. No model or corpus required."""
from bounds import F, bounds, root3
from pathlib import Path
from itertools import permutations
import math, json, random
import numpy as np


def exact_checks(out):
    """Exact rational stress including both sides of every integer transition."""
    rng=random.Random(194117)
    e=sum(F(1,math.factorial(i)) for i in range(12))
    upper=e+F(2,math.factorial(12))
    assert F(8,3)<e<upper<F(11,4)
    def exp_bounds(t):
        z=sum(t**j/math.factorial(j) for j in range(18))
        return z,z+2*t**18/math.factorial(18)
    assert exp_bounds(F(69,100))[1] < 2 < exp_bounds(F(7,10))[0]
    assert exp_bounds(F(9,5))[0]>6 and 8*upper*F(9,5)<F(7,2)**3
    assert F(3,4)*(F(1,18)-F(2,100))>F(100,16**3)
    assert F(9,10)*(1+2/(e**9-1))+F(1,100)<1
    assert 41*9*10**3<e**(4*9**2)
    assert 16 < e**(4*19)
    assert F(8,9)*9-F(1,3)-2-F(7,10)>F(9,2)
    assert 5*F(7,10)*(15+1) < 100
    assert F(17,16)**3 < 2
    assert (100*32768) >= 144**3
    out['exact_cases']=0
    out['saturated_cases']=0
    for q in range(15,90):
        for n in [2**q,2**q+1,2**(q+1)-1, rng.randrange(2**q,2**(q+1))]:
            for j in (9,10,97,n//4,n//4+1,n//8, 1+int(root3(100*n))//16):
                for step in (0,F(1,10**12),-F(1,10**12)):
                    D=min(F(1,100),F(n)/(16*j+step)**3)
                    r=bounds(n,D)
                    k=root3(n/D)
                    assert k**3<=n/D<(k+1)**3
                    m=r['large_entries']
                    assert m<=n//4 and (16*m)**3<=n/D
                    assert not ((m+1)<=n//4 and (16*m+16)**3<=n/D)
                    assert F(r['worst_gap_lower_nats'])>=F(m,2)
                    assert F(r['worst_gap_upper_nats'])<=n
                    assert F(r['worst_gap_upper_nats'])<=12*min(n,k)
                    assert n<=32*m or n/D<=(32*m)**3
                    out['exact_cases']+=1
                    out['saturated_cases']+=int(m==n//4)


def d(x,y):
    return x*(np.log(x)-np.log(y))-x+y


def smoothing(out):
    """Check the kernel domination in log space at high dynamic range."""
    # Analytically integrate the half-Gaussian minorant, independently
    # evaluate the inequality at the integrand level on a product grid.
    g=np.array([.0,.000002,.07,.125,.5,1.,2.,3.,23.5,290.])
    a=np.array([.01,.15,.23,.9,1.,2.,6.,37.5,127.,501.,700.])
    u,s,w=np.meshgrid(a,a,g,indexing='ij')
    t=u+w
    left=2*d(u*u,t*t)+(2/3)*(t-s)**2
    right=d(u*u,s*s)+6*w*w
    assert np.max(left-right)<1.e-8
    assert abs(math.sqrt((2/3)/math.pi)*math.sqrt(math.pi/6)/2-1/6)<1e-14
    out['smoothing_points']=int(left.size)
    v=np.exp(-np.geomspace(1.e-9,700.,1024))
    h=-v*np.log(v)/(1-v)
    assert (h>=0).all()and(h<=1+1.e-14).all()
    r=np.array([.00002,.12,.3,.5,.9,.99,1.,2.])
    assert (h[:,None]<=r+v[:,None]*np.maximum(-np.log(r),0)+1.e-14).all()
    out['tangent_points']=len(v)*len(r)


def witnesses(out):
    """Build the extremal family explicitly. No enumeration of codewords."""
    count=0
    for n in (32768,32769,50257,151936,3000001):
        for D in (1.e-2,1.e-4,1./n,20/n**2,1/n**2,.001/n**2):
            b=bounds(n,F(str(D)));m=b['large_entries'];s=n-m
            theta=(s//2)/s
            mu=1+theta
            cost=(1-theta)*d(1,mu)+theta*d(2,mu)
            assert cost>=1/18
            price=s*cost/D
            # Sum all but the largest squared tail location symbolically.
            t=m-1
            used=16*m*m*t+24*m*t*(t+1)+6*t*(t+1)*(2*t+1)
            top=math.sqrt(price-s*mu-used)
            assert top>=10*m
            assert abs((s*mu+used+top*top)/price-1)<1.e-14
            assert abs((s*cost/price)/D-1)<1.e-14
            direct=n*math.log(n)-s*math.log(s) - (math.lgamma(n+1)-math.lgamma(s+1))
            lower=direct+m*math.log(.9)+s*math.log1p(-1/n)-math.log(2)
            assert lower>float(F(b['worst_gap_lower_nats'])) and lower>m/2
            z=np.geomspace(.01,3.5,200)
            body=(1-theta)*np.exp(d(1,mu)-d(1,z))+theta*np.exp(d(2,mu)-d(2,z))
            assert max(body)<=1+1.e-11
            count+=1
    out['explicit_witnesses']=count


def clocks(out):
    """Exact expectations of the rank bound for positive finite channels."""
    rng=np.random.default_rng(361907)
    total=0
    for m in range(2,10):
        for n in range(2,14):
            y=rng.lognormal(0,1.8,(n,m));y/=y.sum(axis=1,keepdims=True)
            mu=y.mean(axis=0)
            # Given winner i, the probability j is ranked earlier equals
            # a/(1+a), a=max(0,mu[j]*P(i|x)/mu[i]-P(j|x)).
            a=np.maximum((y/mu)[:,:,None]*mu-y[:,None,:],0)
            k=1+(a/(1+a)).sum(axis=2)
            assert (k<=1+y/mu+1.e-12).all()
            info=(y*np.log(y/mu)).sum()/n
            assert (np.log(k)*y).sum()/n<=info+math.log(2)+1.e-12
            total+=m*n
    out['clock_outcomes']=total


def finite_orbits(out):
    # For an arbitrary finite product channel, normalize the outputs.
    # Compare information and distortion before and after using a list
    # without replacement. Check the factorial formula by full sums.
    rng=np.random.default_rng(194169)
    cases=0;terms=0
    for n in range(2,8):
        assign=np.array(list(permutations(range(n))))
        alphabet=np.array(np.unravel_index(np.arange(2**n),[2]*n)).T
        for run in range(4):
            x=rng.random(n)
            if run==0:x.fill(1.)
            if run==1:x[:n//2]=x[0]
            x=x/x.sum()
            c=rng.uniform(.0001,.9999,n)
            channel=np.stack([c,1-c],axis=1)
            w=channel.mean(axis=0);y=(x@channel)/(n*w)
            q=y[alphabet];q/=q.sum(axis=1,keepdims=True)
            icost=(channel*np.log(channel/w)).sum()
            dcost=(channel*d(x[:,None],y)).sum()
            f=np.ones((len(assign),len(alphabet)))
            for j in range(n):
                f*=channel[assign[:,j,None],alphabet[None,:,j]]
            assert np.max(np.abs(f.sum(axis=1)-1))<1.e-11
            itot=(f*np.log(f/f.mean(axis=0))).sum()/len(f)
            loss=(x*np.log(x)).sum()-x[assign]@np.log(q).T
            ld=(loss*f).sum()/len(f)
            assert itot<=icost+5.e-12 and ld<=dcost+5.e-12
            # Cap a scalar dual witness by using the nearest source
            # location in the square-root coordinate.
            beta=23*n
            t=np.sqrt(beta*x)
            sm=np.exp(-(t[:,None]-t)**2/4)
            v=.999/sm.sum(axis=1).max()
            A=math.lgamma(n+1)+n*(1+math.log(v)/(1-v))
            assert itot+beta*ld>=A-1.e-10
            assert np.max(np.exp(-beta*loss).mean(axis=0))<=math.exp(-A)+1.e-9
            cases+=1;terms+=int(f.size)
    out['orbits']=cases;out['joint_terms']=terms


def main():
    assert __debug__
    out={}
    for check in [exact_checks,smoothing,witnesses,clocks,finite_orbits]:
        check(out)
    path=Path(__file__).resolve().parent/'checks.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
