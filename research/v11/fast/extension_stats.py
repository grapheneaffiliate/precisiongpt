"""Paired replay of the 48-request timing study. Run with NumPy."""
from pathlib import Path
import numpy as np
import json,csv
from timing_stats import digest,interval
h=Path(__file__).resolve().parent
def summary():
    folder=h/'timings/extension'
    f=folder/'design.json'
    stamp=digest(f)
    data=json.loads(f.read_text());labels=list(data['arms'])
    assert len(labels)==8 and len(data['ids'])==len(set(data['ids']))==48
    assert all(digest(h/k)==v for k,v in data['code'].items())
    assert digest(h/'runtime_extension.txt')==data['protocol']
    locks=[h.parent/p/'freeze.json'for p in ('equaltotal/data','levels/data','calibrated/results','secant/data/followup')]
    assert data['locks']==[digest(x) for x in locks]
    for j in ('full','compact'):
        older=json.loads((h/'timings'/j/'design.json').read_text())
        assert not set(older['ids'])&set(data['ids'])
        assert data['parity'][j]['passed']==24
        if j=='full':assert older['exe']==data['exe']
    with (folder/'requests.csv').open(newline='')as f:rows=list(csv.DictReader(f))
    assert len(rows)==384
    v={k:[]for k in labels}
    for i,order in enumerate(data['order']):
        assert sorted(order)==sorted(labels)
        for j,k in enumerate(order):
            line=rows[i*8+j]
            assert line['design_sha256']==stamp and line['arm']==k and int(line['request'])==i
            assert int(line['order'])==j and int(line['window_id'])==data['ids'][i]
            assert not line['prefill_uj']and not line['decode_uj']
            v[k].append([int(line[z+'_ns'])for z in ('prefill','decode')])
    for slot in range(8):
        for k in labels:assert sum(p[slot]==k for p in data['order'])==6
    draw=np.random.default_rng(data['resampling_seed']).integers(48,size=(50000,48))
    def metrics(y):
        a,b=y[...,0],y[...,1]
        return dict(prefill_ms=1000*a.mean(-1),cached_tokens_s=31/b.mean(-1),output_tokens_s=32/(a+b).mean(-1),
                    p95_ms=np.quantile((a+b)*1000,.95,axis=-1))
    estimates={}
    for k,x in v.items():
        y=np.array(x,dtype=float)*1.e-9
        assert y.shape==(48,2)and np.all(y>0)
        estimates[k]=(metrics(y),metrics(y[draw]))
    ref={key:'projected'if key in ('projected','runtime_codes')else'stock'for key in labels}
    arms={};ratio={};screen={}
    for k,(v,s)in estimates.items():
        arms[k]={t:interval(z,s[t])for t,z in v.items()}
        if k==ref[k]:continue
        base,sims=estimates[ref[k]]
        ratio[k]={t:interval(z/base[t],s[t]/sims[t])for t,z in v.items()}
        screen[k]=ratio[k]['p95_ms']['point']<=1.05
        print(k,ratio[k]['p95_ms'],flush=True)
    out=dict(design=stamp,reference=ref,arms=arms,ratios=ratio,p95_screen=screen)
    (folder/'report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':summary()
