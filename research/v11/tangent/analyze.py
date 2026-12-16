"""Check and summarize the directional Fisher diagnostics without inference."""
from pathlib import Path
import numpy as np
import csv,json,hashlib
h=Path(__file__).resolve().parent
root=h.parent
out=h/'data'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    info=json.loads((out/'results.json').read_text())
    d=info['design']
    assert d['program']==sha(h/'probe.py')and d['plan']==sha(h/'plan.txt')
    assert d['count']==len(set(d['ids']))==24
    rng=np.random.default_rng(630516)
    resample=rng.integers(0,24,size=(50000,24))
    results={}
    for arm,x in info['measurements'].items():
        f=root/('levels'if arm=='rows'else'equaltotal')/'data/wiki'/(arm+'.csv')
        assert d['sources'][arm]==sha(f)
        with f.open(newline='')as stream:prior=list(csv.DictReader(stream))[:24]
        assert d['ids']==[int(r['window_id'])for r in prior] and len(x)==24
        for prev,y in zip(prior,x):
            for k in ['isolated','weight','operator']:
                z=y[k+'_terms']
                assert len(z)==12 and min(z)>=0 and abs(sum(z)-y[k if k=='isolated'else k+'_add'])<1e-12
            assert abs(float(prev['KL_nats'])-y['kl'])<1e-11
            assert abs(float(prev['logit_half_variance'])-y['endpoint'])<1e-9
        residuals={k:v for k,v in x[0].items()if k.endswith('_residual')}
        assert len(residuals)==3 and max(residuals.values())<2e-5
        a=np.array([i['kl']for i in x])
        result=dict(first_prompt_checks=residuals,measured=float(a.mean()))
        for k in ('weight_add','weight_joint','operator_add','operator_joint','endpoint','isolated'):
            z=np.array([i[k]for i in x])
            delta=z-a
            sim=z[resample].mean(-1)/a[resample].mean(-1)
            result[k]=dict(mean=float(z.mean()),difference=float(delta.mean()),
                         mae=float(np.abs(delta).mean()),ratio=float(z.mean()/a.mean()),
                         interval95=np.quantile(sim,[.025,.975]).tolist(),
                         above=int((delta>0).sum()))
        results[arm]=result
        print(arm,result['measured'],{k:round(v['ratio'],4)for k,v in result.items()if type(v)is dict and 'ratio'in v})
    (out/'report.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':run()

