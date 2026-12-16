"""Recalculate historical scale error, new paired holding-out and confidence intervals."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
root=Path(__file__).resolve().parent
def historical():
    vals=(np.loadtxt(root/'data/traces.csv',skiprows=1,delimiter=',')[:,2:]).mean(0)
    raw=vals.sum()/7077888/(2**4-1)**2
    scores=list(csv.DictReader((root/'data/pairs.csv').open()))
    x={};rows=[]
    for group in ['fit','fresh']:
        items=[r for r in scores if r['split']==group]
        assert len(items)==384
        val=np.mean([float(r['D4'])for r in items])
        x[group]=dict(kl=float(val),ratio_to_raw=float(val/raw))
        rawC={r['config']:sum(v/7077888/(2**int(b)-1)**2 for v,b in zip(vals,r['config'],strict=True))for r in items}
        if group=='fit':fit=val/raw
        def mae(a):return np.mean([abs(rawC[name]*a-np.mean([float(r['actual'])for r in items if r['config']==name]))for name in rawC])
        x[group].update(abs_mae_fit4=float(mae(fit)),anchor_error=float(fit*raw/val-1))
    x['raw']=float(raw)
    x['fit_scale']=float(fit)
    w={}
    for k in ('law','grid','int4'):
        z=np.loadtxt(root/('data/'+k+'_wiki.csv'),skiprows=1,delimiter=',')
        w[k]=z[:,1]
        if k=='law':ids=z[:,0]
        else:assert np.array_equal(ids,z[:,0])
    x['historical_held_out']={k:float(t.mean()) for k,t in w.items()}
    x['historical_held_out']['ratio']=w['law'].mean()/w['grid'].mean()
    x['historical_held_out']['n']=len(ids)
    return x
def score():
    z=root/'holdout.csv';names=z.open().readline().strip().split(',')[1:]
    a=np.loadtxt(z,skiprows=1,delimiter=',');ids=a[:,0];w=a[:,1:]
    assert len(set(ids))==len(ids)==256 and np.isfinite(w).all() and w.min()>0
    assert set(ids).isdisjoint(np.loadtxt(root/'data/law_wiki.csv',skiprows=1,delimiter=',')[:,0])
    sim=np.random.default_rng(728911);estimates=[]
    for _ in range(100):
        x=sim.integers(0,len(w),(500,len(w)))
        estimates.append(w[x,:].mean(axis=1))
    reps=np.concatenate(estimates,axis=0);ref=names.index('grid')
    ratio=reps/reps[:,[ref]];means=w.mean(0)
    out=dict(old=historical(),windows=len(w),predictions=int(len(w)*64),sha256=hashlib.sha256(z.read_bytes()).hexdigest())
    out['rows']={}
    for i,name in enumerate(names):
        beta=.05/6 if name.startswith('support')else .025
        low,high=np.quantile(ratio[:,i],[beta,1-beta])
        out['rows'][name]=dict(kl=float(means[i]),ratio_to_table=means[i]/means[ref],CI=[low,high],
                bonferroni=name.startswith('support'),mean_excess=means[i]-means[ref],wins=int((w[:,i]<w[:,ref]).sum()))
    out['min_lower_bound']=min(row['CI'][0]for name,row in out['rows'].items()if row['bonferroni'])
    print(json.dumps(out,indent=2))
    (root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':score()

