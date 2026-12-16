"""Two-dimensional lower bounds for the matrix supplement.

No external packages. Output is in nats. Values at very small field strengths
are stored in log or normalized coordinates. The proof uses an asymptotic
argument. The integral in this check uses two Simpson grids, not interval bounds.
"""
from decimal import Decimal as D, localcontext
from pathlib import Path
import json

def ln1minus(y):
    # Avoid subtracting a minority mass from one when y is extremely small.
    if y>D('1e-5'):return (1-y).ln()
    return -sum((y**i)/i for i in range(1,14))

def two_level(L,n=128):
    """Strength h=exp(-L), background k=2L, uniform integral by symmetry on [0,1]."""
    assert n>=2 and n%2==0
    with localcontext()as ctx:
        ctx.prec=65
        k=2*L;h=(-L).exp();q=1/((2*k).exp()+1)
        def point(y):
            sq=(h*y)**2
            r=(k*k+sq).sqrt()
            extra=sq/(k+r)
            minority=extra/(2*r)+(k/r)/((2*r).exp()+1)
            scale=extra.exp()*(1+(-2*r).exp())/(1+(-2*k).exp())
            return minority,scale
        def evaluate(p):
            return p*(p.ln()-q.ln())+(1-p)*(ln1minus(p)-ln1minus(q))
        numerator=denominator=D(0)
        for i in range(n+1):
            p,z=point(D(i)/n)
            v=z*(1 if i in (0,n) else 4 if i%2 else 2)
            numerator+=p*v;denominator+=v
        a,b=evaluate(point(D(1))[0]),evaluate(numerator/denominator)
        return {'L':float(L),'pair_times_L_over_h2':float(a*L/h**2),
                'uniform_times_L_over_h2':float(b*L/h**2),
                'ln_pair':float(a.ln()),'ln_uniform':float(b.ln())}

def commute():
    with localcontext()as ctx:
        ctx.prec=80
        p=(1+1/D(2).sqrt())/2
        test={}
        for h in map(D,['0.1','0.01','1e-3','1e-5','1e-10','1e-14']):
            q=sum(1/(1+(1-p)/p*(2*c*h).exp())for c in (-1,1))/2
            kl=q*(q/p).ln()+(1-q)*((1-q)/(1-p)).ln()
            test[str(h)]=float(kl/h**4)
        assert abs(test['1E-14']-.125)<1.e-14
        return test

def run():
    cases=[]
    for L in [D(10).ln()*i for i in (1,2,4,8,16)]+list(map(D,(64,100,200,1000,10000,100000))):
        ref=two_level(L,256);quick=two_level(L,128)
        assert abs(ref['uniform_times_L_over_h2']-quick['uniform_times_L_over_h2'])<1e-12
        # Each example violates the corresponding classical quartic bound.
        assert ref['ln_pair']>float(-4*L-D(32).ln())
        assert ref['ln_uniform']>float(-4*L-D(288).ln())
        cases.append(ref)
    for k,target in [('pair_times_L_over_h2',1/8),('uniform_times_L_over_h2',1/24)]:
        seq=[v[k]for v in cases]
        assert all(a<b for a,b in zip(seq,seq[1:]))
        assert .999*target<seq[-1]<target
    return dict(field='h=exp(-L)',commuting_D_over_h4=commute(),target_pair=1/8,target_uniform=1/24,rows=cases)
if __name__=='__main__':
    out=run()
    d=Path(__file__).resolve().parent/'data';d.mkdir(exist_ok=True)
    (d/'matrix_limit.json').write_text(json.dumps(out,indent=2)+'\n')
    for v in out['rows']:print('  '.join('%0.10g'%x for x in v.values()))

