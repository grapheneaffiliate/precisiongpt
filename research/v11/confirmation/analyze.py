"""Family-level analysis of the prospectively specified C4 comparison."""
from registry import *
import numpy as np
sys.path.insert(0,str(lab/'equaltotal'))
import statistics_paired as p

def analyze():
    m=verify();code=sha(lock);samples=table()
    assert m['draws']==50000 and m['bootstrap']==[914004,914005]
    key='equaltotal/statistics_paired.py'
    assert sha(lab/key)==m['stats_code']
    report=dict(lock=code,contrasts=6,samples={},joint_KL_pass=True,ppl_warning=False)
    for name,seed in zip(counts,m['bootstrap']):
        n=counts[name]
        p.out=root/'data'/name
        windows=[int(v['record'])for v in samples[:n]]
        for k in arms[name]:
            with (p.out/(k+'.csv')).open(newline='')as f:table_k=list(csv.DictReader(f))
            assert [int(r['window_id'])for r in table_k]==windows
        raw=p.read('',arms[name],n,['KL_nats','NLL_nats','top1_count','agreement_count'],code)
        assert all((t>=0).all()and(t[:,2:]<=64).all()for t in raw.values())
        assert (raw['teacher'][:,0]==0.).all()and(raw['teacher'][:,3]==64.).all()
        mu=p.draws(raw,seed)
        summary={k:dict(kl=float(v[0]),ppl=float(np.exp(v[1])),correct=int(raw[k][:,2].sum()),
                  agreement=int(raw[k][:,3].sum()))for k,(v,_)in mu.items()}
        tests={}
        for k in ['rows']+(['signed']if name=='gpt2'else[]):
            for j in [*primary,'stock']+(['rows']if k=='signed'else[]):
                main=k=='rows' and j in primary
                t=p.compare(mu[k],mu[j],6 if main else None)
                t.update(kl_wins=int((raw[k][:,0]<raw[j][:,0]).sum()),primary=main)
                tests[k+'_vs_'+j]=t
                if main:
                    report['joint_KL_pass']&=t['kl_ratio']['family_upper']<1.
                    report['ppl_warning']|=t['ppl_ratio']['upper95']>1.01
        report['samples'][name]=dict(n=n,predictions=64*n,arms=summary,tests=tests)
    assert sum(t['primary']for v in report['samples'].values()for t in v['tests'].values())==6
    return report
if __name__=='__main__':
    r=analyze()
    (root/'data/report.json').write_text(json.dumps(r,indent=2)+'\n')
    for model,x in r['samples'].items():
        print(model,{k:round(t['kl'],8)for k,t in x['arms'].items()})
        for name,t in x['tests'].items():
            if t['primary']:print(name,t['kl_ratio'])
    print('Six comparisons pass',r['joint_KL_pass'],'PPL warning',r['ppl_warning'])

