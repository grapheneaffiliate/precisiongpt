"""Paired bootstrap for a complete optional meter.py run. No simulated input."""
import json,csv,sys
from pathlib import Path
import numpy as np
def score(root):
    d=json.loads((root/'design.json').read_text())
    with (root/'meter.csv').open(newline='')as f:obs=list(csv.DictReader(f))
    n=len(d['order']);labels=d['labels']
    assert (n,len(labels),len(obs),d['inputs'],d['outputs'],d['cached'])==(24,2,48,64,32,31)
    assert len(set(d['window_ids']))==n
    assert d['order'].count(labels)==n//2 and d['order'].count(labels[::-1])==n//2
    rows={k:[]for k in labels}
    for j,record in enumerate(obs):
        i=j//2;k=record['model'];cap=d['max_energy_range_uj']
        assert int(record['request'])==i and k==d['order'][i][j%2] and int(record['window'])==d['window_ids'][i]
        t=[int(record[z+str(b)+'_ns'])for b in range(3)for z in ('start','end')]
        e=[int(record['e'+str(b)+'_uj'])for b in range(3)]
        assert all(0<=v<=cap for v in e) and all(a<b for a,b in zip(t,t[1:]))
        pe=(e[1]-e[0])%cap;ce=(e[2]-e[1])%cap
        assert pe==int(record['prefill_uj'])and ce==int(record['cached_uj'])
        assert 0<pe<=d['max_package_watts']*(t[3]-t[0])/1000<cap/2
        assert 0<ce<=d['max_package_watts']*(t[5]-t[2])/1000<cap/2
        rows[k].append([pe*1e-6,ce*1e-6,(pe+ce)*1e-6/32,ce*1e-6/31,(t[4]-t[1])*1e-6])
    a,b=[np.array(rows[k])for k in labels]
    draw=np.random.default_rng(75520).integers(0,n,size=(50000,n))
    k=['prefill_J_per_request','cached_J_per_request','total_J_per_generated','cached_J_per_cached','p95_ms']
    def agg(x):
        v=x.mean(axis=-2)
        v[...,4]=np.quantile(x[...,4],.95,axis=-1)
        return v
    assert (a>0).all()and(b>0).all()
    sim=agg(b[draw])/agg(a[draw])
    numbers={label:dict(zip(k,agg(values).tolist()))for label,values in zip(labels,[a,b])}
    ratios={key:dict(point=float(y),interval=np.quantile(sim[:,i],[.025,.975]).tolist())for i,(key,y)in enumerate(zip(k,agg(b)/agg(a)))}
    return dict(per_model=numbers,ratios=ratios,boundary=d['boundary'],note='Recheck quality on the measured system separately.',
                energy_screen=ratios[k[2]]['interval'][1]<.95,latency_screen=ratios[k[4]]['point']<=1.05)
if __name__=='__main__':print(json.dumps(score(Path(sys.argv[1])),indent=2))

