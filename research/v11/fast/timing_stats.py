"""Recompute all latency statistics from the timing CSV and the design."""
from pathlib import Path
import numpy as np
import json,csv,hashlib,sys
h=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def interval(y,sim):
    lo,hi=np.quantile(sim,[.025,.975])
    return dict(point=float(y),lower95=float(lo),upper95=float(hi))
def summarize(kind):
    root=h/'timings'/kind
    f=root/'design.json';sha=digest(f)
    s=json.loads(f.read_text())
    assert digest(h/'design.txt')==s['protocol']
    with (root/'requests.csv').open(newline='')as stream:rows=list(csv.DictReader(stream))
    keys=list(s['arms']);m=len(keys)
    assert len(rows)==m*24
    for j in range(24):
        sub=rows[j*m:(j+1)*m]
        assert [a['arm']for a in sub]==s['order'][j]
        assert [int(a['order'])for a in sub]==list(range(m))
        assert all(a['design_sha256']==sha and int(a['window_id'])==s['ids'][j]and int(a['request'])==j for a in sub)
    assert all(not a['prefill_uj']and not a['decode_uj']for a in rows)
    for slot in range(m):
        for k in keys:assert sum(r['arm']==k and int(r['order'])==slot for r in rows)==24//m
    ns=np.array([[(int(r['prefill_ns']),int(r['decode_ns']))for r in rows if r['arm']==k]for k in keys])
    assert ns.shape==(m,24,2)and (ns>0).all()
    val=ns.astype('float64')/1.e9
    rng=np.random.default_rng(s['resampling_seed'])
    idx=rng.integers(24,size=(50000,24))
    def metrics(x):
        p=x[...,0];d=x[...,1];z=p+d
        return dict(mean_prefill_ms=1000*p.mean(-1),mean_cached_ms=1000*d.mean(-1),mean_total_ms=1000*z.mean(-1),
                    p95_ms=1000*np.quantile(z,.95,axis=-1),cached_tokens_s=31/d.mean(-1),
                    prefill_input_tokens_s=64/p.mean(-1),output_tokens_s=32/z.mean(-1))
    raw={k:(metrics(val[i]),metrics(val[i][idx]))for i,k in enumerate(keys)}
    data={};pairs={}
    for a,(v,sims)in raw.items():
        data[a]={k:interval(x,sims[k])for k,x in v.items()}
        for b,(base,sample)in raw.items():
            if a==b:continue
            pairs[a+'_vs_'+b]={k:interval(x/base[k],sims[k]/sample[k])for k,x in v.items()}
        print(kind,a,'prefill %.2f'%v['mean_prefill_ms'],'cached %.3f'%v['cached_tokens_s'],
              'output %.3f'%v['output_tokens_s'],'p95 %.2f'%v['p95_ms'])
    ref='stock'if kind=='full'else 'projected'
    checks={k:pairs[k+'_vs_'+ref]['p95_ms']['point']<=1.05 for k in keys if k!=ref}
    out=dict(design_sha256=sha,reference=ref,arms=data,ratios=pairs,p95_screen=checks)
    (root/'report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Screen',checks)
if __name__=='__main__':
    for s in sys.argv[1:]or['compact','full']:summarize(s)

