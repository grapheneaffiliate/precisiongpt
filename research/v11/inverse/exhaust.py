"""Small instances with exact product comparisons and no logs in the truth test."""
from verify import check,exact,require,lower_log,GUARD,SCALE,DATA
from fractions import Fraction as F
from decimal import Decimal,localcontext
import numpy as np
import math,random,json

def rewards(w):
    # The exponentiated reward of a partition for positive integer weights.
    n=len(w)
    opt=[None]*(n+1)
    for mask in range(1<<(n-1)):
        v=F(1);start=0
        for j in range(1,n+1):
            if j==n or mask>>(j-1)&1:
                total=sum(w[start:j])
                v*=F(total,j-start)**total
                start=j
        m=mask.bit_count()+1
        if opt[m]is None or v>opt[m]:opt[m]=v
    for k in range(2,n):
        require(opt[k]**2>=opt[k-1]*opt[k+1])
    return opt[1:]

def exact_count(w,y):
    W=sum(w);Q=sum(y)
    objective=F(W,Q)**W*math.prod(int(v)**int(x)for v,x in zip(y,w))
    opt=rewards(w)
    return next(k for k,v in enumerate(opt,1) if v>=objective),opt

def trial(w,y):
    k,opt=exact_count(w,y)
    n=len(w)
    # Pick a supporting fee and recover active prefixes exactly by products.
    match=F(sum(w),sum(y))**sum(w)*math.prod(int(v)**int(x)for v,x in zip(y,w))
    if k==1:
        mult=opt[1]/opt[0]+1
    elif k==n:
        mult=(opt[-1]/match+opt[-1]/opt[-2])/2
    else:
        mult=(opt[k-1]/opt[k-2]+max(opt[k]/opt[k-1],opt[k-1]/match))/2
    dp=[F(1)];run_sizes=[]
    for j in range(1,n+1):
        z=max((dp[i]*F(sum(w[i:j]),j-i)**sum(w[i:j])/mult,i)for i in range(j))
        dp.append(z[0]);run_sizes.append(j-z[1])
    # A binary64 fee is sufficient on these small examples.
    price=round(math.log(float(mult))*SCALE)
    r=check(w,y,run_sizes,price)
    verify=check(w,y,run_sizes,price,brute=True)
    for entry in ('k','proven','yes','no','den','residual'):
        require(r[entry]==verify[entry])
    if r['proven']:require(k==r['k'])
    # A deliberately wrong feasible table must never prove a different threshold.
    sizes=[1]*n if k!=n else list(range(1,n+1))
    require(not check(w,y,sizes,price)['proven'])
    if not r['proven'] and len(set(w))==len(w):
        print('miss',w,y,k,match==opt[k-1],r['yes'],r['no'],flush=True)
    return r['proven']

def main():
    logs=0;gen=random.Random(2279)
    with localcontext()as ctx:
        ctx.prec=72
        for d in (1,5,2**70+1):
            for i in range(201):
                for u in (0,1,(1<<14)-1,gen.randrange(1<<14)):
                    a=(((1<<14)+u)*d)<<i
                    b=d<<14
                    for extra in (0,b-1):
                        val=a+extra
                        # Include the base node and values just inside each bin.
                        if val>=b<<201:continue
                        ref=(Decimal(val)/Decimal(b)).ln()*SCALE
                        guess=lower_log(val,b)
                        require(guess<=ref<=guess+GUARD)
                        logs+=1
    ok=0;total=0;partitions=0
    counts={}
    for n in range(2,11):
        for _ in range(80):
            w=sorted(gen.sample(range(2,34),n))
            y=[max(1,x+gen.choice([-2,-1,0,1,2])*gen.choice([1,2,3,5]))for x in w]
            if all(x*y[0]==w[0]*a for a,x in zip(y,w)):y[-1]+=1
            k,_=exact_count(w,y)
            counts[k]=counts.get(k,0)+1
            total+=1;ok+=int(trial(w,y))
            partitions+=1<<(n-1)
    require(ok==total)
    tied=0
    for _ in range(100):
        n=10
        w=sorted(gen.choices(range(1,10),k=n))
        y=[max(1,x+gen.choice([-1,1]))for x in w]
        k,r=exact_count(w,y)
        # With ties, the decision can be inconclusive, never an incorrect proof.
        trial(w,y);tied+=1
        partitions+=1<<(n-1)
    record=dict(logs=logs,exact=total,verified=ok,tied=tied,
                partitions=partitions,thresholds={str(k):counts[k]for k in sorted(counts)})
    DATA.mkdir(exist_ok=True)
    (DATA/'checks.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)
if __name__=='__main__':main()
