"""Small independent tests for note 07. No frozen model scores needed."""
from itertools import permutations
from pathlib import Path
import json, math
import numpy as np
import rootgrid as codec
from converse import kl_numerator,exact


def lse(x, axis=None):
    m=x.max(axis=axis,keepdims=True)
    y=m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))
    return y.squeeze(axis)


def small(rng, result):
    # Two code lengths have Kraft sum one. Each message has two
    # decoder reconstructions, selected independently of the source.
    lengths=np.array([1,3,3,3,3])*math.log(2.)
    cases=0;counts=0;posterior=0
    for n in range(2,8):
        perm=np.array(list(permutations(range(n))))
        N=len(perm)
        for _ in range(14):
            p=rng.random(n)**2;p/=p.sum()
            if _==0:p.fill(1/n)
            if _==1:p[:2]=p[:2].mean()
            prices=(.7,7.,70.,700.)
            lam=prices[_%4]*n
            z=np.sqrt(lam*p)
            # For arbitrary positive target t, choose its nearest z_i.
            # Then |t-z_j|>=|z_i-z_j|/2, giving a valid continuum cap.
            v=(1-1e-6)/np.exp(-.25*(z[:,None]-z)**2).sum(axis=1).max()
            A=math.lgamma(n+1)+n*(1+math.log(v)/(1-v))
            masks=rng.integers(0,N,size=10)
            q=p[perm[masks]].copy()
            q[3:]+=rng.uniform(.001,.3,(7,n));q/=q.sum(axis=1,keepdims=True)
            x=p[perm]
            loss=(p*np.log(p)).sum()-x@np.log(q).T
            # Direct partition sum and log-domain entropy identity.
            raw=-lam*loss
            norm=lse(raw,0)
            assert np.max(norm-math.log(N)+A)<1.e-7
            post=np.exp(raw-norm)
            expected=(post*(raw-norm+math.log(N)+lam*loss)).sum(axis=0)
            assert np.max(np.abs(expected-(math.log(N)-norm)))<1.e-7
            posterior+=10
            # An arbitrary randomized encoder. It does not know which
            # of the two reconstructions each decoder will draw.
            loss=loss.reshape(N,5,2)
            dec=np.array([.23,.77])
            risk=loss@dec
            raw=-.67*(lam*risk+lengths)
            enc=np.exp(raw-lse(raw,1)[:,None])
            prob=enc[:,:,None]*dec[None,None,:]
            assert np.max(abs(prob.sum(axis=(1,2))-1))<1e-9
            cost=lam*loss+lengths[None,:,None]
            logprob=np.full(prob.shape,-np.inf)
            np.log(prob,out=logprob,where=prob>0)
            assert lse(logprob+A-cost)-math.log(N)<1.e-7
            assert (cost*prob).sum()/N>=A-1.e-7
            # Every threshold, not just a single chosen tail probability.
            ids=np.argsort(cost.ravel())
            cdf=np.cumsum(prob.ravel()[ids])/N
            assert np.max(cdf*np.exp(A-cost.ravel()[ids]))<1+1e-7
            # Nonuniform support conditional on a hint, including zeros.
            nu=rng.lognormal(size=N)
            nu[rng.random(N)<.3]=0;nu[0]+=1;nu/=nu.sum()
            ix=np.flatnonzero(nu)
            correction=np.log(nu[ix]*N)
            left=lse(np.log(nu[ix])[:,None,None]+logprob[ix]+A-cost[ix]-correction[:,None,None])
            assert left<1.e-7
            # Compose two independent permutations. For every fixed input
            # the expected pair of scalar costs is constant after a shuffle.
            total=np.stack([(risk*enc).sum(1),enc@lengths],1)
            codes=np.arange(n,dtype=np.int64)
            radix=n**codes
            key=(perm@radix).argsort()
            pos=(perm@radix)[key]
            for idx in (0,N//3,N-1):
                mapping=key[np.searchsorted(pos,perm[idx][perm]@radix)]
                assert np.array_equal(np.sort(mapping),np.arange(N))
                assert np.max(abs(total[mapping].mean(axis=0)-total.mean(axis=0)))<1e-11
            counts+=cost.size;cases+=1
    result.update(prefix_cases=cases, length_loss_outcomes=int(counts),posteriors=posterior)


def sharp(result):
    # Distinct positive masses, zero-error event. The exact fraction of
    # permutations hit by a 2^m-word codebook is 2^m/n!.
    count=0
    for n in range(2,9):
        p=np.arange(1,n+1,dtype=np.float64);p/=p.sum()
        z=np.sqrt(p)
        for price in (1e3,1e4,1e5,1e7):
            v=(1-1.e-8)/np.exp(-price*.25*(z[:,None]-z)**2).sum(axis=1).max()
            diff=-n*(1+math.log(v)/(1-v))
            assert diff>=0
            if price==1e7:assert diff<1.e-5
            for length in range(math.factorial(n).bit_length()):
                prob=2**length/math.factorial(n)
                assert prob<=math.exp(diff)*prob
                count+=1
    result['zero_error_limits']=count


def packets(rng,result):
    count=0
    for n in (2048,4099,7029):
        for model in (0,1,2,3):
            z=rng.normal(0,.35+model,size=n)
            if model==0:z.fill(0)
            if model==1:z=np.round(z,1)
            if model==2:z[:n//5]=.5
            p=np.exp(z);p/=math.fsum(p)
            base=codec.encode(p)
            original=kl_numerator(exact(p),base)
            for _ in range(3):
                a=p[rng.permutation(n)]
                b=codec.encode(a)
                assert len(b)==len(base)
                assert original==kl_numerator(exact(a),b)
                count+=1
    result['packet_relabelings']=count


def main():
    assert __debug__
    rng=np.random.default_rng(156183)
    result={}
    small(rng,result)
    sharp(result)
    packets(rng,result)
    out=Path(__file__).resolve().parent/'data'/'amplify.json'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()

