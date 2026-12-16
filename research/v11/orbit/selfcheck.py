"""Small checks for the entropy bound, grid arithmetic and prefix decoder."""
from pathlib import Path
import json,random,math,itertools
from decimal import Decimal as Dec,localcontext
import numpy as np
import rootgrid as codec
from converse import (GRID,STRIDE,BINS,BOUND,RADIUS,K_SCALE,T_SCALE,V_SCALE,SCALE,
    map_grid,blocks,constraint,lookup,prepare,certify,exact)
from experiment import permute
from verify import require

def main():
    assert __debug__
    seed=511906
    rng=np.random.default_rng(seed)
    gen=random.Random(seed)
    checks={k:0 for k in ['matrices','permutations','nodes','products','maxima','price_terms','lengths','packets','bad_packets']}
    for n in range(1,8):
        permutations=np.array(list(itertools.permutations(range(n))))
        for j in range(64):
            w=rng.lognormal(size=(n,n),sigma=.3+j/12)
            w/=w.sum(axis=1,keepdims=True)
            w*=.99999
            perm=np.prod(w[np.arange(n),permutations],axis=1).sum()
            v=w.max(0)
            cap=np.sum(-1-v*np.log(v)/(1-v))
            assert math.log(perm)<cap+1e-12
            checks['matrices']+=1
            checks['permutations']+=len(permutations)
    with localcontext()as ctx:
        ctx.prec=78
        for a in [0,1,5,10,15,63,64,911,2**20,2**28,BOUND]+[gen.randrange(BOUND)for _ in range(41)]:
            bins=np.array([a],np.int64)
            grid=map_grid(bins)
            for s,c,mat in blocks(bins,grid):
                steps=[0,1,RADIUS-4,RADIUS-1,RADIUS,RADIUS+1,RADIUS+2,2*RADIUS]+[gen.randrange(2*RADIUS+1)for _ in range(20)]
                for k in steps:
                    t=(a//STRIDE+k-RADIUS)
                    if t<=0:continue
                    y=Dec(t*STRIDE)/BINS
                    for v in (0,1,gen.random()):
                        x=(a+Dec(v))/BINS
                        u=x*x;w=y*y
                        cost=(u*(u/w).ln()-u+w)if u else w
                        assert Dec(int(mat[0,k]))/K_SCALE>=(-cost).exp()
                        checks['nodes']+=1
        for j in range(160):
            count=gen.randrange(2,70)
            a=np.array(sorted(gen.sample(range(300000),count)),np.int64)
            m=np.array([gen.randrange(1,V_SCALE+1)for _ in range(count)],np.int64)
            probe=constraint(a,m)
            g=map_grid(a)
            naive={}
            for seg,co,z in blocks(a,g):
                for bin_nr,row,weight in zip(a[seg],z,m[seg]):
                    for k,ker in enumerate(row):
                        t=int(bin_nr)//STRIDE+k-RADIUS
                        v=int(weight)*int(ker)*T_SCALE
                        den=V_SCALE*K_SCALE
                        naive[t]=naive.get(t,0)+(v+den-1)//den
                        checks['products']+=1
            assert probe==max(naive.values())
            checks['maxima']+=1
        for t in range(96):
            c=gen.randint(1,200_000)
            u=gen.randint(1,V_SCALE-1)
            from converse import price_bound
            x=Dec(u)/(c*V_SCALE)
            known=Dec(1)+x.ln()/(1-x)
            # Isolate the exact contribution without a factorial approximation.
            from verify import lower_log,GUARD
            e=lower_log(u)-lower_log(c*V_SCALE)-GUARD
            got=Dec(SCALE+e*(c*V_SCALE)//(c*V_SCALE-u))/SCALE
            assert 0<=known-got<Dec('1e-14')
            checks['price_terms']+=1
        for m in (2,11,32,197,509):
            for c in GRID:
                assert codec.length(m,c)==(c**m-1).bit_length()
                checks['lengths']+=1
        for n,z in ((2048,0.),(2147,.005),(4389,1.),(3033,5.),(2781,8.),(5047,10.)):
            x=np.clip(rng.normal(size=n)*z,-42,42)
            p=np.exp(x);p/=p.sum()
            b=codec.encode(p);q=codec.decode(b)
            assert len(b)==n+16 and q.min()>0 and abs(math.fsum(q)-1)<1e-12
            perm=rng.permutation(n);b2=permute(b,perm)
            assert np.array_equal(q[perm],codec.decode(b2))
            assert permute(b2,np.argsort(perm))==b
            if z>0:
                from converse import kl_numerator
                w=exact(p);lo,hi,pad=kl_numerator(w,b)
                lab,seq,pad2=codec.read(b)
                denom=Dec(sum(w))
                s=sum(Dec(v[0])for v in seq)
                exactkl=Dec(0)
                for i,(mass,amin,c,idx) in enumerate(seq):
                    a=Dec(amin);C=GRID[c]
                    weights=[(a+(1-a)*int(k)/(C-1))**2 if C>1 else Dec(1) for k in idx]
                    t=sum(weights)
                    for j,g in zip(np.flatnonzero(lab==i),weights):
                        h=Dec(w[j])/denom
                        exactkl+=h*(h*s*t/(Dec(mass)*g)).ln()
                assert lo<=exactkl*denom*SCALE<=hi
            checks['packets']+=1
            for invalid in [b[:-1],b+b'\0',b'X'+b[1:]]:
                try:codec.read(invalid)
                except (ValueError,OverflowError):checks['bad_packets']+=1
                else:raise AssertionError('invalid packet')
    folder=Path(__file__).resolve().parent/'data';folder.mkdir(exist_ok=True)
    (folder/'tests.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)
if __name__=='__main__':main()
