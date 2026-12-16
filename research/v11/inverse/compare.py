"""How many distinct probabilities does one table need to match a reconstruction?

Input files contain positive, normalized one-dimensional binary64 arrays.
Use --write to keep the proof, --proof to check it again without a compiler.
Use --table for a binary64 illustration of the matching table.
"""
from pathlib import Path
import argparse,hashlib,math,json
import numpy as np
from verify import check,exact,require,SCALE,ROOT

def vector(name):
    v=np.load(name,allow_pickle=False)
    require(isinstance(v,np.ndarray) and v.ndim==1 and v.dtype==np.float64,
            'Use a one-dimensional binary64 .npy file')
    require(2<=v.size<=2**20 and np.isfinite(v).all() and v.min()>0 and v.max()<=1
            and abs(math.fsum(v)-1)<1.e-9,'Use a positive probability vector')
    return v

def estimate(p,q):
    r=p.astype(np.longdouble);r/=r.sum()
    z=q.astype(np.longdouble);z/=z.sum()
    return float(np.sum(r*(np.log(r)-np.log(z))))

def run(opts):
    u=vector(opts.source);v=vector(opts.reconstruction)
    require(v.shape==u.shape,'Input sizes differ')
    order=np.argsort(u,kind='stable')
    p=u[order];q=v[order]
    a=exact(p);b=exact(q)
    digest=hashlib.sha256(u.astype('<f8').tobytes()+v.astype('<f8').tobytes()).hexdigest()
    equal=all(t*b[0]==z*a[0]for t,z in zip(a,b))
    loss=estimate(p,q)
    summary=dict(input_sha256=digest,n=len(p),estimated_forward_kl_nats=loss)
    if opts.proof:
        with np.load(opts.proof,allow_pickle=False)as archive:
            require(archive['input_sha256'].item()==digest,'Input digest mismatch')
            sizes=archive['sizes'];fee=int(archive['fee'].item())
            require(sizes.ndim==1 and sizes.dtype.kind in 'iu' and sizes.shape==p.shape and fee>=0)
    elif equal:
        sizes=np.ones(len(p),np.int32);fee=0
    elif np.all(q==q[0]) or np.all(p==p[0]) or loss>=math.log(len(p))+math.fsum(p*np.log(p)):
        sizes=np.arange(1,len(p)+1,dtype=np.int32);fee=sum(a)*SCALE*200
    else:
        require((ROOT/'proposal.so').is_file(),'First build the proposer with bash inverse/build.sh')
        from solve import propose
        require(math.isfinite(loss)and loss>0,'Insufficient accuracy for a price guess')
        guess=min(len(p),max(2.,1/(loss**.4)))
        _,fee,sizes,_=propose(p,loss,2.5*loss/guess)
    if equal:
        table=u.copy()
        summary.update(proven=True,minimum_levels=int(np.unique(u).size),case='exact match')
    else:
        proof=check(p,q,sizes.tolist(),fee)
        if not proof['proven']:
            return dict(**summary,proven=False,reason='One or both strict comparisons lacked a certificate')
        k=proof['k']
        summary.update(proven=True,minimum_levels=k,
             feasible_margin_nats_lower=proof['yes']/proof['den'],
             fewer_margin_nats_lower=proof['no']/proof['den'] if k>1 else None)
        # The exact witness uses rational means. Return a rounded illustration only.
        table=np.empty_like(p)
        W=sum(a);j=len(p)
        while j:
            i=j-int(sizes[j-1])
            table[order[i:j]]=sum(a[i:j])/(W*(j-i))
            j=i
    summary['estimated_witness_kl_nats']=estimate(u,table)
    if opts.write:
        with opts.write.open('xb')as fp:
            np.savez_compressed(fp,input_sha256=digest,sizes=sizes,fee=str(fee))
    if opts.table:
        with opts.table.open('xb')as fp:np.save(fp,table,allow_pickle=False)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('reconstruction',type=Path)
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--write',type=Path)
    modes.add_argument('--proof',type=Path)
    ap.add_argument('--table',type=Path)
    try:
        print(json.dumps(run(ap.parse_args()),allow_nan=False,indent=2))
    except (OSError,ValueError,KeyError,ArithmeticError)as e:raise SystemExit(str(e))
