"""Independent brute force over unequal costs, tied optima and hard byte caps."""
import random, json, copy, sys
from pathlib import Path
from itertools import product
from price import Instance, solve, check, lower, factor
from fractions import Fraction
root=Path(__file__).resolve().parent


def trial(rng,k):
    n=rng.randint(1,6)
    m=[rng.randint(1,4) for _ in range(n)]
    scale=1<<rng.choice([0,0,0,7,38])
    C=[[rng.randint(-10,20)*scale for j in range(t)]for t in m]
    B=[[rng.randint(0,9)for j in range(t)]for t in m]
    if k%6==0:B=[[0]*m[i]for i in range(n)]
    if k%11==0:C=[[0]*m[i]for i in range(n)]
    H={}
    for i in range(n):
        for j in range(i):
            if rng.random()<.45:continue
            g,h=rng.choice([(i,j),(j,i)])
            H[g,h]=[[rng.randint(-12,10)*scale for _ in range(m[h])]for _ in range(m[g])]
    cap=rng.randint(sum(map(min,B)),sum(map(max,B)))
    inst=dict(budget=cap+9,fixed=9,groups=[dict(name=str(i),options=[
        dict(name=str(a),bytes=B[i][a],cost=C[i][a])for a in range(m[i])])for i in range(n)],
        edges=[dict(left=str(g),right=str(h),cost=e)for(g,h),e in H.items()])
    truth=min(sum(c[a]for c,a in zip(C,x))+sum(e[x[g]][x[h]]for(g,h),e in H.items())
        for x in product(*map(range,m))if sum(b[a]for b,a in zip(B,x))<=cap)
    P=Instance(inst);cert=solve(P)
    assert truth==cert['cost']and check(P,json.loads(json.dumps(cert)))
    dom=P.original
    r=tuple(rng.choice(d)for d in dom) # This reference may itself be infeasible.
    v,q,_=P.terms(dom,r)
    L=factor(v,q,k%3)
    price=[rng.randint(-7,6)for _ in v]
    p=Fraction(rng.randint(0,20),rng.randint(1,10))
    a=lower(P,dom,r,L,price,p,False);b=lower(P,dom,r,L,price,p,True)
    assert a<=b<=2*truth
    return cert,inst,int(b>a)


def main(count):
    rng=random.Random(378175)
    stats={};tight=0;high=0;saved=False
    for i in range(count):
        cert,doc,n=trial(rng,i)
        for k,v in cert['counts'].items():stats[k]=stats.get(k,0)+v
        tight+=n;high=max(high,cert['assignments'])
        if cert['counts']['nonzero_y'] and cert['counts']['nonzero_byte_price'] and not saved:
            (root/'example.json').write_text(json.dumps(doc,indent=2)+'\n')
            (root/'example-proof.json').write_text(json.dumps(cert,indent=2)+'\n')
            saved=True
    P=Instance(json.loads((root/'example.json').read_text()))
    base=json.loads((root/'example-proof.json').read_text())
    failures=0
    def bad(c):
        nonlocal failures
        try:check(P,c)
        except (ValueError,TypeError,KeyError):failures+=1;return
        raise AssertionError('Corrupted proof passed')
    for k in ['cost','bytes','problem']:
        c=copy.deepcopy(base);c[k]='damaged';bad(c)
    c=copy.deepcopy(base);node=c['proof']
    while node['type']=='split':
        node=next(x for x in node['children']if x['type']in ('bound','split'))
    node['lambda_pair']=[-1,1];bad(c)
    summary=dict(cases=count,seed=378175,totals=stats,largest_product=high,
                 arbitrary_price_lattice_improvements=tight,corruptions_rejected=failures)
    (root/'tested.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':main(int(sys.argv[1])if len(sys.argv)>1 else 1500)

