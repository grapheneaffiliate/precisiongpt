"""Paired document-level reanalysis using NumPy. No model access."""
from registry import *
import numpy as np
sys.path.insert(0,str(lab/'equaltotal'))
import statistics_paired as p
def analyze():
    d=check();code=sha(lock)
    p.out=root/'data'
    ids=[v['record']for v in d['records']]
    for k in arms:
        with (p.out/(k+'.csv')).open(newline='')as f:
            assert [int(v['window_id'])for v in csv.DictReader(f)]==ids
    raw=p.read('',arms,n,['KL_nats','NLL_nats','top1_count','agreement_count'],code)
    assert all((v>=0).all()and(v[:,2:]<=64).all()and np.equal(v[:,2:],np.floor(v[:,2:])).all() for v in raw.values())
    assert (raw['teacher'][:,0]==0.).all()and (raw['teacher'][:,3]==64.).all()
    assert all((raw[k][:,0]>0.).all()for k in arms if k!='teacher')
    mu=p.draws(raw,939702)
    measured={k:dict(kl=float(v[0]),ppl=float(np.exp(v[1])),correct=int(raw[k][:,2].sum()),
                  agreement=int(raw[k][:,3].sum()))for k,(v,_)in mu.items()}
    tests={}
    for k,limit in limits.items():
        result=p.compare(mu['field'],mu[k],len(limits))
        result.update(wins=int((raw['field'][:,0]<raw[k][:,0]).sum()),limit=limit,
                      passed=result['kl_ratio']['family_upper']<limit,
                      ppl_warning=result['ppl_ratio']['upper95']>1.01)
        tests[k]=result
    return dict(lock=code,documents=n,predictions=n*64,summary=measured,tests=tests,
                passed=all(v['passed']for v in tests.values()),
                ppl_warning=any(v['ppl_warning']for v in tests.values()))
if __name__=='__main__':
    r=analyze()
    path=root/'data'/'report.json'
    if path.exists():assert r==read(path)
    else:path.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for k,v in r['tests'].items():print(k,v['kl_ratio'])
    print('Five controls',r['passed'],'PPL warning',r['ppl_warning'])
