"""Summarize the interval comparison separately on each frozen panel."""
from pathlib import Path
import numpy as np
import hashlib,json,math,csv
from martingale import radix,decode,require
from registry import NAMES,sha,data,SETTINGS
root=Path(__file__).resolve().parent
L=1<<48

def one(name):
    folder=root/'data'/name
    ref=data/name
    with (folder/'intervals.csv').open(newline='')as fp:rows=list(csv.DictReader(fp))
    require(len(rows)==SETTINGS[name][0])
    for i,r in enumerate(rows):
        z=ref/('proof-%03d.npz'%i)
        b=(folder/('sample-%03d.pgr'%i)).read_bytes()
        require(int(r['index'])==i and sha(z)==r['source_sha256']and sha(b)==r['packet_sha256'])
        require(len(b)==SETTINGS[name][3]+16==int(r['bytes'])and int(r['padding'])in range(8))
        require(int(r['seed'])==190105+1000*NAMES.index(name)+i)
        a=[int(x)for x in r['alphabets'].split()]
        sizes,_,_,available=radix.layout(len(b)-16)
        require(len(a)==len(sizes)and min(a)>1)
        require(sum(radix.size(m,c)for m,c in zip(sizes,a))+int(r['padding'])==available)
        q=decode(b)
        require(np.min(q)>0 and abs(math.fsum(q)-1)<2.e-14)
        with np.load(z,allow_pickle=False)as f:p=f['source']
        for key,loss in [('tested_forward',p@(np.log(p)-np.log(q))),
                         ('tested_reverse',q@(np.log(q)-np.log(p)))]:
            require(abs(float(r[key])-loss)<3.e-13 and loss<int(r['bound48'])/L+3.e-13)
        require(int(r['proof'])==int(int(r['bound48'])<int(r['lower48'])))
        require(0<=int(r['bound48'])<=int(r['range48']))
    y=lambda key:np.array([float(r[key])for r in rows])
    lo=y('lower48')/L
    hi=y('bound48')/L
    basic=y('range48')/L
    n=len(rows)
    seed=73199+NAMES.index(name)
    ix=np.random.default_rng(seed).integers(0,n,(50000,n))
    valid=np.all(lo>0)
    ci=np.quantile(hi[ix].sum(1)/lo[ix].sum(1),[.025,.975]).tolist()if valid else None
    return dict(n=n,bytes=SETTINGS[name][-1]+16,seed=seed,
            mean_forward=float(y('tested_forward').mean()),mean_reverse=float(y('tested_reverse').mean()),
            palette_floor=float(lo.mean()),every_draw_ceiling=float(hi.mean()),simple_ceiling=float(basic.mean()),
            worst_ratio=float((hi/lo).max())if valid else None,
            min_margin=float((lo-hi).min()),ratio=float(hi.sum()/lo.sum())if valid else None,
            interval=ci,aggregate_pass=bool(valid and ci[1]<.5 and hi.sum()<.5*lo.sum()),
            certified=int((hi<lo).sum()),strict=bool((hi<lo).all()),range_only=int((basic<lo).sum()),
            misses=np.flatnonzero(hi>=lo).tolist(),probes=int(y('probes').sum()),
            thresholds=int(y('thresholds').sum()))

if __name__=='__main__':
    result={name:one(name)for name in NAMES}
    result['pass']=all(result[name]['strict']and result[name]['aggregate_pass']for name in NAMES)
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    (root/'data'/'report.json').write_text(raw)
    print(raw)

