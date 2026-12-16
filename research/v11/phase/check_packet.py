"""Exact small-box identities and deterministic wire-format checks."""
from fractions import Fraction as F
import json,math,random
import numpy as np
import martingale as m
import envelope as e

def exact_example(pairs,nums,d):
    # Enumerate the threshold atoms as rational numbers. Weight the upper
    # distribution by the realized sum. Then compare the normalized mean.
    cut=[F(v-d*l,d*(h-l))if l<h else F(1)for (l,h),v in zip(pairs,nums)]
    t=sorted(set([F(0),F(1),*cut]))
    mass=[F(0)]*len(nums)
    remain=F(1)
    for a,b in zip(t,t[1:]):
        subset=[h if u>a else l for u,(l,h)in zip(cut,pairs)]
        pr=(b-a)*sum(subset)*d/sum(nums)
        for i,x in enumerate(subset):mass[i]+=pr*F(x,sum(subset))
        remain-=pr
    assert remain==0 and mass==[F(x,sum(nums))for x in nums]
    return len(t)-1

def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    rng=random.Random(8450)
    count=0
    for i in range(1600):
        n=rng.randint(1,18)
        d=rng.randint(1,10**6)
        boxes=[];nums=[]
        for j in range(n):
            l=rng.randint(1,10**9)
            h=l+rng.randint(0,10**8)if j%7 else l
            boxes.append((l,h))
            nums.append(rng.randint(l*d,h*d))
        count+=exact_example(boxes,nums,d)
        flags=m.threshold(nums,d,boxes,rng)
        upper=[F(v-d*l,d*(h-l))for (l,h),v,b in zip(boxes,nums,flags)if b and l<h]
        lower=[F(v-d*l,d*(h-l))for (l,h),v,b in zip(boxes,nums,flags)if not b and l<h]
        assert max([0,*lower])<min([1,*upper])
    class Refine:
        def __init__(self):self.used=0
        def randrange(self,n):return 0
        def getrandbits(self,k):
            self.used+=1
            assert k==64 and self.used<=2
            return (1<<63)if self.used==1 else (1<<63)
    exact=Refine()
    flags=m.threshold([1<<70,(3<<69)+1],1<<70,[(1,1),(1,2)],exact)
    assert exact.used==2 and not any(flags)
    rng2=np.random.default_rng(20058)
    tested=0
    for i in range(240):
        n=rng.randint(2,22)
        xx=[rng.randint(1,10**9)for j in range(n)]
        g=m.build_group(xx,rng.randint(2,1024))
        bound,_=e.per_group(xx,g.ladder)
        for _ in range(8):
            k=g.draw(rng)
            v=[g.ladder[j]for j in k]
            p=np.array(xx,float)/sum(xx)
            q=np.array(v,float)/float(sum(v))
            assert max(p@np.log(p/q),q@np.log(q/p))<=float(bound)+1e-12
            tested+=1
    records=0
    for i in range(5):
        n=[2048,3001,8000,8192,12347][i]
        p=np.exp(rng2.uniform(-i*1.4,0,size=n))
        p/=math.fsum(p)
        packet=m.prepare(p)
        for _ in range(4):
            raw=packet.draw(rng)
            assert len(raw)==n+16
            q=m.decode(raw)
            assert np.all(q>0)and abs(math.fsum(q)-1)<1e-14
            assert max(p@np.log(p/q),q@np.log(q/p))<=float(packet.bound())+1e-12
            assert 0<=m.categorical(raw,rng)<n
            for altered in (raw[:-1],b'PGR2'+raw[4:],raw+b'\0'):
                try:m.read(altered)
                except ValueError:pass
                else:raise AssertionError('Failed to reject a damaged packet')
            records+=1
    print('Full rational expectations, threshold checks and packets passed')
    return dict(boxes=1600,atoms=count,variance_draws=tested,packets=records,
                invalid=3*records,refinements=1)

if __name__=='__main__':
    r=main()
    target=m.HERE/'data';target.mkdir(exist_ok=True)
    (target/'packets.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)

