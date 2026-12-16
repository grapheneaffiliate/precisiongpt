"""Choose one candidate per output group using only calibration moments.

A[m,t,g] is sum_i p_ti exp(logit_delta_mti) within group g.
B[m,t,g] is sum_i p_ti logit_delta_mti within group g.
Candidates must have the same byte cost within each group, and selecting
one group must leave other groups' logits unchanged.
"""
import numpy as np

def choose(A,B,*,start=None,max_steps=50,tol=1e-12):
    A=np.asarray(A,dtype=np.float64)
    B=np.asarray(B,dtype=np.float64)
    if A.shape!=B.shape or A.ndim!=3 or not all(A.shape):
        raise ValueError("Expected matching nonempty arrays [candidate,context,group]")
    if not np.isfinite(A).all() or not np.isfinite(B).all() or A.min()<0:
        raise ValueError("Use finite moments with nonnegative exponential masses")
    if not isinstance(max_steps,int) or max_steps<0 or not np.isfinite(tol) or tol<0:
        raise ValueError("Use a nonnegative iteration count and tolerance")
    m,n,g=A.shape
    low=A.min(0).sum(1)
    high=A.max(0).sum(1)
    if low.min()<=0 or not np.isfinite(high).all():
        raise ValueError("Every possible context normalizer must be positive and finite")
    meanB=B.mean(1)
    def costs(weight):
        return np.einsum("mtg,t->mg",A,weight,optimize=False)/n-meanB
    def get(y):
        ix=np.arange(g)
        a=A[y,:,ix].sum(0)
        return a,float(np.log(a).mean()-meanB[y,ix].sum())
    single=np.log(A.sum(2)).mean(1)-meanB.sum(1)
    best=int(single.argmin())
    if start is None:start=best
    if not isinstance(start,(int,np.integer)) or start<0 or start>=m:raise ValueError("Invalid start")
    y=np.full(g,start,dtype=np.int64)
    denom,val=get(y)
    if not np.isclose(val,single[start],atol=1e-10,rtol=0):raise ArithmeticError("Inconsistent single-head reduction")
    # A chord under log gives a global lower bound for this finite menu.
    width=high-low
    slope=np.divide(np.log1p(width/low),width,out=1/low,where=width!=0)
    chord=float((np.log(low)-slope*low).mean()+costs(slope).min(0).sum())
    history=[]
    for _ in range(max_steps):
        c=costs(1/denom)
        z=c.argmin(0)
        if np.array_equal(y,z):break
        new_d,new_v=get(z)
        predicted=float((c[z,np.arange(g)]-c[y,np.arange(g)]).sum())
        r=new_d/denom
        gap=float(np.mean(r-1-np.log(r)))
        if abs(new_v-val-predicted+gap)>1e-10 or predicted>1e-10 or gap< -1e-12:
            raise ArithmeticError("Log-partition identity check failed")
        if new_v>=val-tol:break
        history.append(dict(kl=new_v,linear_change=predicted,correction=gap,
                            switches=int(np.count_nonzero(z!=y))))
        denom,val,y=new_d,new_v,z
    if val<chord-1e-10:raise ArithmeticError("Chord lower bound exceeded a feasible value")
    return y,dict(best=best,single=single.tolist(),start=int(start),kl=val,
                  chord_lower_bound=chord,steps=history)



if __name__=="__main__":
    import argparse,json
    parser=argparse.ArgumentParser(description="Choose one fixed-size candidate per output group.")
    parser.add_argument("moments",help="Local .npz containing A and B arrays, [candidate,context,group]")
    parser.add_argument("--start",type=int,help="zero-based reference candidate, defaults to best single fit")
    parser.add_argument("--max-steps",type=int,default=50)
    args=parser.parse_args()
    with np.load(args.moments,allow_pickle=False) as f:
        y,stats=choose(f["A"],f["B"],start=args.start,max_steps=args.max_steps)
    print(json.dumps(dict(candidate_per_group=y.tolist(),diagnostics=stats),indent=2,allow_nan=False))
