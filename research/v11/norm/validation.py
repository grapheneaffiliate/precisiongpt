"""Numerical and exhaustive checks, including separate uncompressed optimizers.
Run bash build.sh before starting. These inputs are simulated.
"""
from decimal import Decimal as D,localcontext
from itertools import product,combinations
from pathlib import Path
import random,json,math
import numpy as np
import normalized as nd,rank,palette,audit
from normalized import check

def log_test():
    f=nd.library().cache_log_lower
    rng=random.Random(8643)
    n=0
    with localcontext()as ctx:
        ctx.prec=68
        for e in range(1,128):
            for x in [1<<(e-1),(1<<e)-1]+[rng.randrange(1<<(e-1),1<<e)for _ in range(18)]:
                y=f(x>>64,x&((1<<64)-1))
                value=D(x).ln()*nd.LOGUNIT
                check(y<=value<=y+16,'log interval')
                n+=1
    return n

def exhaustive(rng):
    candidates=instances=0
    for n in (3,4,5,6):
        for i in range(12):
            # Small, positive integer reproduction alphabets. Enumerate every vector.
            a=np.sort(rng.integers(1<<32,1<<40,size=2))
            b=np.sort(rng.integers(1<<33,1<<40,size=2))
            w=np.sort(rng.multinomial(nd.MASS-n,rng.dirichlet([.7]*n))+1)
            for mode in range(3):
                k=0 if mode==0 else n//2
                codes,info=nd.core(w,a,b,k,mode,exp=34)
                groups=combinations(range(n),k) if mode==2 else [tuple(range(n-k,n))]
                best=math.inf
                for high in groups:
                    raw=np.array(list(product(*(b if j in high else a for j in range(n)))),np.float64)
                    v=np.log(raw.sum(1))-np.log(raw)@(w/nd.MASS)
                    best=min(best,float(v.min()));candidates+=len(v)
                mask=(codes&nd.HIGH)>0
                c=(codes&(nd.HIGH-1))
                chosen=np.where(mask,b[c],a[c])
                actual=math.log(int(chosen.sum()))-np.log(chosen)@(w/nd.MASS)
                check(mask.sum()==k and info['lower48']/nd.LOGUNIT<=best+5.e-14<=actual+9.e-14,
                      'exhaustive optimality bracket')
                check(actual<=info['upper48']/nd.LOGUNIT+5.e-14 and info['gap']<6e-11,'upper bound')
                instances+=1
    return instances,candidates

def phase(rng):
    ntrials=0
    for n in (2,3,4,5):
        for b in (1,2):
            indices=np.array(list(product(range(1<<b),repeat=n)))
            for j in range(32):
                p=rng.dirichlet(np.full(n,.4))
                if j%8==0:p[:]=1/n
                d,h,c=rank.band(p,b,True)
                q=np.exp(-indices*h);q/=q.sum(1,keepdims=True)
                v=((np.log(p)-np.log(q))@p).min()
                a=np.exp(-c*h);a/=a.sum()
                check(abs(v-d)<3e-13 and abs(nd.loss(p,a)-d)<3e-13,'phase minimum')
                ntrials+=1
    return ntrials

def dynamic(rng):
    ntrials=0
    # Independent dense DP over every bit total. Small and large tables.
    for n in [2048,2179,5637,8313,32768,50257,151936]:
        sizes,_,_,avail=rank.layout(n)
        for trial in range(2 if n<10000 else 1):
            cost=rng.uniform(0,1,size=(len(sizes),17)).tolist()
            if trial:cost=[[v*(.25**j)for j,v in enumerate(t)]for t in cost]
            v,bits,pad=rank.budget(sizes,cost,avail)
            dense=np.full(avail+1,np.inf);dense[0]=0
            for row,k in zip(cost,sizes):
                next_=np.full_like(dense,np.inf)
                for b,c in enumerate(row):
                    shift=b*k
                    if shift<=avail:np.minimum(next_[shift:],dense[:avail+1-shift]+c,out=next_[shift:])
                dense=next_
            check(abs(dense[-8:].min()-v)<1e-12 and abs(dense[avail-pad]-v)<1e-12,'dense budget DP')
            ntrials+=1
    return ntrials

def oracle_test(rng):
    count=0
    for n in [3,4,6,10,14,24,50,120]:
        for i in range(10):
            k=min(n,1+i%9)
            p=rng.dirichlet(np.full(n,.7))
            if i==0:p[:]=1/n
            p=p/p.sum()
            w=np.sort(palette.target(p)[1])
            record=palette.oracle(w,k,16,slow=True)
            hypothesis=audit.tentative(w,record['price56'])
            audit.dual(w,record['price56'],hypothesis,True)
            audit.dual(w,record['price56'],hypothesis,False)
            try:
                audit.dual(w,record['price56'],hypothesis[:-1]+[hypothesis[-1]-1])
            except AssertionError:pass
            else:raise AssertionError('Modified proof accepted')
            # Exact K segments by a separate (floating point) O(K n^2) recurrence.
            x=w/palette.UNIT
            c=np.r_[0.,x.cumsum()]
            f=np.full(n+1,np.inf);f[0]=0
            for r in range(k):
                h=np.full_like(f,np.inf)
                for j in range(r+1,n+1):
                    total=c[j]-c[r:j]
                    h[j]=np.min(f[r:j]-total*np.log(total/np.arange(j-r,0,-1)))
                f=h
            opt=f[-1]+np.log(x)@x
            lower=record['raw_lower48']/nd.LOGUNIT
            check(lower<=opt+1.e-13,'palette lower bound')
            if record['blocks']==k:check(opt-lower<2.e-9,'palette tightness')
            count+=1
    for n in [129,257,513,1024,2048]:
        x=rng.uniform(0,1,n);x/=x.sum()
        a,w=palette.target(x)
        for k in [7,55,256]:
            z=palette.oracle(w,k,4,slow=True)
            po=audit.tentative(sorted(w),z['price56'])
            audit.dual(sorted(w),z['price56'],po)
            count+=1
    return count

def packet_tests(rng):
    count=0
    for n in (2048,2367,4096,8191,50257):
        p=np.exp(rng.normal(size=n)*2.4);p/=p.sum()
        for rule in (False,True):
            raw,meta=rank.encode(p,rule);decoded=rank.decode(raw)
            check(len(raw)==n+16 and abs(nd.loss(p,decoded)-meta['nats_before_mass_rounding'])<3e-13)
            for corrupt in [raw[:-1],b'p'+raw[1:],raw+b'0']:
                try:rank.decode(corrupt)
                except ValueError:pass
                else:raise AssertionError('corrupt packet')
            count+=1
        for name in nd.TABLES:
            raw,info=nd.encode(p,name,exp=21)
            check(len(raw)==n+16 and info['tolerance_met'])
            v=nd.unpack(raw)
            ce=-np.log(v)@(nd.masses(p)/nd.MASS)
            check(info['lower48']/nd.LOGUNIT-1e-12<=ce<=info['upper48']/nd.LOGUNIT+1.e-12,'cross entropy')
            try:nd.unpack(raw+b'1')
            except ValueError:pass
            else:raise AssertionError('extra byte')
            count+=1
    return count
def run():
    rng=np.random.default_rng(814469)
    out={}
    for func in (log_test,exhaustive,phase,dynamic,oracle_test,packet_tests):
        v=func() if func==log_test else func(rng)
        print(func.__name__,v,flush=True)
        out[func.__name__]=v
    root=Path(__file__).resolve().parent/'data';root.mkdir(exist_ok=True)
    (root/'tests.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()

