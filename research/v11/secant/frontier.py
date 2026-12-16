"""Sharp excess in nats for the normalized logarithmic mean.

For two positive categorical distributions a,b with
max_i |log(b_i/a_i)| <= R and Chernoff information <= B,
envelope(R,B) is the least upper bound (dimension >=3) on
KL(ell||a) - C(a,b), ell = normalized logarithmic mean.
The formula never needs an exponential of B. Input can be a scalar
or NumPy array. The independent verification below uses double precision.
"""
import numpy as np
from pathlib import Path
import json
from geometry import h,lsm,assess,bound

def constants(R):
    R=np.asarray(R,dtype=float)
    if not (np.isfinite(R)&(R>=0)).all():
        raise ValueError('Need a nonnegative finite log-ratio bound')
    H=h(R)
    x=R/2
    u=np.maximum(x,.01)
    z=np.minimum(x,.01)**2
    A=np.where(x<.01,z*(1/3-z*(1/45-z*2/945)),u/np.tanh(u)-1.)
    V=-np.expm1(-H)
    # H - (1-exp(-H)) divided by H^2. Series through order four near zero.
    k=np.minimum(H,.01)
    t=np.maximum(H,.01)
    d=np.where(H<.01,.5-k*(1/6-k*(1/24-k*(1/120-k/720))),(1+np.expm1(-t)/t)/t)
    return H,A,V,d

def parameters(R,B):
    H,A,V,d=constants(R)
    B=np.asarray(B,dtype=float)
    if not (B>=0).all():raise ValueError('The Chernoff budget must be nonnegative')
    ratio=np.divide(H,V,out=np.ones_like(H),where=V>0)
    pstar=ratio*d
    den=A*np.exp(-B)+V
    pcap=np.divide(-np.expm1(-B),den,out=np.zeros_like(den),where=den>0)
    return np.minimum(pstar,pcap),H,A,V,d

def envelope(R,B=np.inf):
    """A sharp upper envelope. Convert any bit-valued inputs to nats first."""
    p,H,A,V,d=parameters(R,B)
    # p H+log(1-p V) = p(H-V) - [(p V)^2/2 + (p V)^3/3+...].
    y=p*V
    z=np.minimum(y,.002)
    tail=z*z*(.5+z*(1/3+z*(.25+z*(.2+z/6))))
    return np.where(y<.002,((p*d)*H)*H-tail,p*H+np.log1p(-y))

def extreme(R,B=np.inf):
    """Three points reaching the envelope. Output is in log coordinates."""
    p,H,A,V,d=parameters(R,B)
    if np.ndim(p)or R<=0 or B<=0:raise ValueError('Use strictly positive scalars')
    logg=np.log([p/2,1.-p,p/2])-np.array([H,0,H])
    r=np.array([-R,0,R])
    return lsm(logg-r/2),lsm(logg+r/2)

def verify():
    rng=np.random.default_rng(3852)
    count=0
    for k in (2,3,4,10,100):
        for scale in (.0001,.01,.5,1.,2.,4.,10.,20.):
            a=lsm(rng.standard_normal((128,k))*scale)
            b=lsm(rng.standard_normal((128,k))*scale)
            R,C,actual,lg,t=assess(a,b)
            assert np.min(C)>-1.e-11
            upper=envelope(R,np.maximum(C,0))
            assert np.min(upper)>=0 and np.all(actual<=upper+1e-11)
            assert np.all(upper<=envelope(R)+1.e-11)
            assert np.all(np.abs(envelope(R)-bound(R))<1.e-10)
            count+=len(a)
    rows=[]
    for R in (0.025,.1,.25,.5,1.,2.,4.,8.,16.,32.,64.):
        for cap in (1.e-6,1.e-4,.001,.01,.1,1.,10.,100.):
            a,b=extreme(R,cap)
            dim,C,loss,_,_=assess(a,b)
            upper=envelope(R,cap)
            assert abs(dim-R)<1e-11 and C<=cap+1.e-11 and abs(upper-loss)<1.e-11
            rows.append([R,cap,float(C),float(loss),float(upper)])
    assert envelope(0)==0 and envelope(20,0)==0
    assert abs(float(envelope(.0001)/.0001**4)-1/4608)<1.e-12
    assert np.all(np.diff(envelope(20,np.linspace(0,10,1001)))>=-1e-12)
    return dict(random_pairs=count,
                columns=['R','budget','attained_C','attained_excess','sharp_bound'],witnesses=rows)
if __name__=='__main__':
    info=verify()
    out=Path(__file__).parent/'data';out.mkdir(exist_ok=True)
    (out/'frontier.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info['random_pairs'],'pairs,',len(info['witnesses']),'constrained extremizers.')

