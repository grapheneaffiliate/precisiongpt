"""Independent checks of the radix format and normalized log-grid choices."""
import itertools,json,math
from pathlib import Path
import numpy as np
import normalized as nd,radix as A,rank as R

def test():
    rng=np.random.default_rng(714010)
    base=grid=dp=packets=0
    for c in A.ALPH:
        for n in (1,2,3,5,32,53,157):
            v=rng.integers(0,c,size=n)
            bits=A.digits(v,c)
            m=int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
            direct=sum(int(x)*c**i for i,x in enumerate(v))
            assert m==direct and len(bits)==(c**n-1).bit_length()
            assert np.array_equal(v,A.undigits(bits,n,c))
            base+=1
    for n in (2,3,4,5):
        for c in (2,3,4,5,7):
            ix=np.array(list(itertools.product(range(c),repeat=n)))
            for r in range(11):
                p=rng.dirichlet(np.full(n,.8))
                if r==0:p.fill(1/n)
                if r==1:p[-1]=p[0];p/=p.sum()
                d,step,v=R.band(p,0,True,c)
                scores=np.exp(-ix*step)
                scores/=scores.sum(1,keepdims=True)
                brute=((np.log(p)-np.log(scores))@p).min()
                assert abs(d-brute)<3e-13
                grid+=1
    for n in [2048,2067,2304,4157,8192]:
        p=rng.dirichlet(np.full(n,.7))
        d=A.prepare(p,True)
        inv=rng.permutation(n)
        scores={}
        for rule in ['measured','cubic','powers','nearest']:
            blob,meta=A.pack(d,rule)
            assert len(blob)==n+16
            q=A.decode(blob)
            shuffled=A.permute(blob,inv)
            assert np.array_equal(q[inv],A.decode(shuffled))
            assert A.permute(shuffled,np.argsort(inv))==blob
            for corrupt in [blob[:-1],blob+b'0',b'X'+blob[1:]]:
                try:A.decode(corrupt)
                except ValueError:pass
                else:raise AssertionError('Corrupted header or length')
            loss=nd.loss(p,q)
            scores[rule]=loss
            if rule!='cubic':assert abs(meta['objective']-loss)<1.e-12
            if rule!='powers':
                slow,stats=A.pack(d,rule,prune=False)
                assert abs(stats['objective']-meta['objective'])<=1.e-12
                dp+=1
            packets+=1
        assert scores['measured']<=min(scores.values())+1.e-12
    # Compare integer-cost DP with exhaustive schedules on small alphabets.
    for i in range(10):
        dims=[4,9,6,13,2]
        costs=rng.uniform(0,1,size=(len(dims),A.K))
        rates=np.array([[A.size(m,z)for z in A.ALPH]for m in dims])
        keep=[sorted(rng.choice(A.K,5,replace=False))for _ in dims]
        possible=[(sum(row[j]for j,row in zip(ks,costs)),sum(row[j]for j,row in zip(ks,rates)))
                  for ks in itertools.product(*keep)]
        target=int(rng.choice([y for x,y in possible]))
        ans=A.exact_dp(costs,rates,target,keep)
        assert abs(ans[0]-min(x for x,y in possible if 0<=target-y<8))<1.e-12
        dp+=1
    return dict(radix_cases=base,exhaustive_log_grids=grid,dp_comparisons=dp,packets=packets)
if __name__=='__main__':
    v=test();p=Path(__file__).resolve().parent/'data';p.mkdir(exist_ok=True)
    (p/'radix_tests.json').write_text(json.dumps(v,indent=2)+'\n')
    print(v)

