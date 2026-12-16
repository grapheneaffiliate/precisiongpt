"""Secondary comparison. Find the least shared palette for the rational PGR4 loss.

This is a follow-up outside the precommitted 64-source decision. The search
uses floating point but acceptance uses integer log enclosures. --build
requires bash inverse/build.sh. Default replay needs NumPy alone.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from converse import exact, kl_numerator, require
from verify import check,SCALE

DATA=Path(__file__).resolve().parent/'data'


def digest(path):
    with path.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()


def one(folder, record, build):
    j=int(record['index'])
    archive=folder/('proof-%03d.npz'%j)
    require(record['proof_sha256']==digest(archive))
    with np.load(archive,allow_pickle=False)as f:
        p=f['source']
        packet=f['pgr4'].tobytes()
    require(len(p)==int(record['n'])and len(packet)==len(p)+16 and (p[1:]<=p[:-1]).all())
    w=exact(p)
    lo,hi,_=kl_numerator(w,packet)
    den=sum(w)*SCALE
    require(lo==int(record['kl_floor']) and hi==int(record['kl_ceiling']) and den==int(record['den']))
    a=p[::-1].copy()
    path=folder/('palette-%03d.npz'%j)
    if build and not path.exists():
        from solve import propose
        loss=(hi+lo)/(2*den)
        k,fee,sizes,_=propose(a,loss,2.5*loss/(5*math.sqrt(len(p))))
    else:
        with np.load(path,allow_pickle=False)as f:
            sizes=f['sizes'];fee=int(f['price'].item())
            require(f['source'].item()==record['proof_sha256'])
        require(sizes.dtype.kind in 'iu' and sizes.shape==p.shape)
    # Self-comparison brackets H=sum(w_i*log w_i). The actual target
    # is H minus total weight times rational packet KL. This shifts the
    # feasible margin by +lo and the exclusion margin by -hi.
    r=check(a,a,sizes.tolist(),fee)
    require(r['den']==den and r['k']>1)
    yes=r['yes']+lo;no=r['no']-hi
    ok=yes>=0 and no>0
    if ok and build and not path.exists():
        with path.open('xb')as f:
            np.savez_compressed(f,sizes=sizes.astype('<i4'),price=str(fee),source=record['proof_sha256'])
    return dict(index=j,proven=ok,k=r['k'],yes=yes,no=no,den=den,edges=r['probes'],
                proof=digest(path)if ok else None)


def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    report={}
    for model in ('gpt2','qwen3'):
        folder=DATA/model
        with (folder/'observations.csv').open(newline='')as f:rows=list(csv.DictReader(f))
        assert [int(r['index'])for r in rows]==list(range(32))
        out=[]
        for record in rows:
            row=one(folder,record,args.build)
            out.append(row)
            print(model,row['index'],row['k'],row['proven'],flush=True)
        k=[r['k']for r in out if r['proven']]
        report[model]=dict(certified=len(k),minimum=min(k)if k else None,
                    maximum=max(k)if k else None,median=float(np.median(k))if k else None,
                    edges=sum(r['edges']for r in out),records=out)
    path=DATA/'tables.json'
    if args.build:path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    else:require(json.loads(path.read_text())==report,'Archive differs')
    for key,row in report.items():print(key,{k:v for k,v in row.items()if k!='records'})


if __name__=='__main__':main()

