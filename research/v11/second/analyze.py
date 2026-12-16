"""Independent Qwen3 paired estimates from the frozen CSV files."""
from pathlib import Path
import numpy as np
import sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'equaltotal'))
import statistics_paired as p
p.out=here/'data'
def summarize():
    f=p.out/'freeze.json'
    s=json.loads(f.read_text());h=p.sha(f)
    assert p.sha(here/'plan.txt')==s['source']['second/plan.txt'] and p.sha(here/'analyze.py')==s['source']['second/analyze.py']
    assert len(s['summary'])==196 and len(set(v['total_bytes']for v in s['arms'].values()))==1
    keys=['teacher',*s['arms']]
    r=p.read('',keys,128,['KL_nats','NLL_nats','top1_count','agreement_count'],h)
    assert all((x>=0).all()and(x[:,2:]<=64).all()for x in r.values())
    mu=p.draws(r,912032)
    controls=['affine','six','matrix']
    scores={k:dict(kl=float(z[0]),nll=float(z[1]),ppl=float(np.exp(z[1])),top1=int(r[k][:,2].sum()),agreement=int(r[k][:,3].sum()))for k,(z,a)in mu.items()}
    tests={}
    for x in keys:
        for y in keys:
            if 'teacher'in (x,y)or x==y:continue
            val=p.compare(mu[x],mu[y],len(controls)if x=='rows'and y in controls else None)
            val['wins']=int(np.sum(r[x][:,0]<r[y][:,0]));tests[x+'_vs_'+y]=val
    pass_transfer=all(tests['rows_vs_'+k]['kl_ratio']['family_upper']<1 for k in controls)
    summary=dict(sha256=h,arms=scores,comparisons=tests,n=128,tokens=8192,simultaneous_pass=pass_transfer,
        perplexity_warning=any(tests['rows_vs_'+k]['ppl_ratio']['upper95']>1.01 for k in ['affine','six']))
    (p.out/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('KL',[(k,v['kl'])for k,v in scores.items()])
    print('Simultaneous pass',pass_transfer,'PPL warning',summary['perplexity_warning'])
if __name__=='__main__':summarize()

