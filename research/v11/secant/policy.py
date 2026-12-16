"""Budgeted switching for two equal-byte encodings.

scores[g][i] is the signed mean cost of B minus A for one row.
The cap counts matrices that use two encodings. Standard errors are
uncertainty radii, not a joint confidence statement. NumPy only.
"""
import numpy as np

def choose(scores,unc,anchor,beta,cap):
    if type(cap)!=int or not 0<=cap<=len(scores)or not beta>=0 or not np.isfinite(beta):
        raise ValueError('Nonnegative finite radius and valid cap required')
    if set(scores)!=set(unc) or set(unc)!=set(anchor):raise ValueError('Inconsistent projection names')
    full={};shared={};values={};tilted={}
    for key in scores:
        a,b,r=[np.asarray(v[key],dtype=np.float64) for v in (scores,unc,anchor)]
        if not (len(a)>0 and a.ndim==1 and a.shape==b.shape==r.shape and np.isfinite(a).all()
                and np.isfinite(b).all()and (b>=0).all() and np.isin(r,[0,1]).all()):
            raise ValueError('Invalid row')
        c=a+beta*b*(1-2*r)
        if not np.isfinite(c).all():raise ValueError('Unrepresentable cost')
        tilted[key]=c
        neg=float(-c[c<0].sum());pos=float(c[c>0].sum())
        # min(pos,neg) avoids cancellation when all coefficients have the same sign.
        values[key]=min(neg,pos)
        full[key]=c<0
        shared[key]=np.full(len(c),neg>pos,dtype=bool)
    order=sorted((k for k in values if values[k]>0),key=lambda k:(-values[k],k))
    split=order[:cap]
    best={k:full[k]if k in split else shared[k] for k in scores}
    loss=sum(float(tilted[k]@(best[k].astype(float)-np.asarray(anchor[k],dtype=float)))for k in best)
    summary=dict(mixed=split,relative_box_cost=loss,
                 B_count=sum(int(m.sum())for m in best.values()),
                 changed_from_anchor=sum(int((m!=anchor[k]).sum()) for k,m in best.items()),
                 gain_vs_tied=sum(values[k]for k in split),
                 omitted_savings=sum(values[k]for k in order[cap:]))
    return best,summary

def test(n=1200):
    from itertools import product
    rng=np.random.default_rng(7312)
    count=0
    for j in range(n):
        sizes=[int(x)for x in rng.integers(1,5,size=int(rng.integers(1,5)))]
        while sum(sizes)>11:sizes[sizes.index(max(sizes))]-=1
        sizes=[k for k in sizes if k>0]
        scores={i:rng.integers(-6,7,size=v)for i,v in enumerate(sizes)}
        unc={i:rng.integers(0,5,size=v)for i,v in enumerate(sizes)}
        anchor={i:rng.integers(0,2,size=v)for i,v in enumerate(sizes)}
        beta=float(rng.integers(0,6)/2)
        cap=int(rng.integers(0,len(sizes)+1))
        chosen,report=choose(scores,unc,anchor,beta,cap)
        z=np.array(list(product([0,1],repeat=sum(sizes))),dtype=int)
        start=0;used=np.zeros(len(z),int);cost=np.zeros(len(z))
        for i,width in enumerate(sizes):
            arr=z[:,start:start+width]
            used+=np.ptp(arr,axis=1)>0
            d=arr-anchor[i]
            cost+=d@scores[i]+beta*(np.abs(d)@unc[i])
            start+=width
        assert report['relative_box_cost']==cost[used<=cap].min()
        r=np.concatenate(list(chosen.values()))
        ix=np.flatnonzero((r[None,:]==z).all(1)).item()
        assert used[ix]<=cap and cost[ix]==report['relative_box_cost']
        count+=len(z)
    return dict(problems=n,maps=count)
if __name__=='__main__':print(test())

