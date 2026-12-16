"""Recompute the Qwen3 matched quality estimates without inference dependencies."""
from summarize import *
def score():
    q=results/'qwen'
    p=q/'qwen_freeze.json'
    obj=json.loads(p.read_text())
    assert obj['protocol']==sha(folder/'qwen_plan.txt') and len(set(obj['hashes'].values()))==4
    assert len(obj['tensors'])==196
    assert sum(r['bytes']for r in obj['tensors'])==obj['packed_bytes_per_body']
    names=['teacher',*obj['hashes']]
    with (q/'qwen_windows.csv').open()as fp:r=list(csv.DictReader(fp))
    assert len(r)==128*len(names)and all(row['freeze_sha256']==sha(p)for row in r)
    ids=[[row['id']for row in r if row['model']==k]for k in names]
    assert all(x==ids[0]and len(set(x))==len(x)==128 for x in ids)
    values={k:np.array([[float(row[f])for f in ['kl','nll','top','agreement']]for row in r if row['model']==k])for k in names}
    assert (values['teacher'][:,0]==0).all()and (values['teacher'][:,3]==64).all()
    mu=means(values,names,847107)
    summary={k:dict(kl=float(m[0]),ppl=float(np.exp(m[1])),top1=int(values[k][:,2].sum()),agree=int(values[k][:,3].sum()))for k,(m,a)in mu.items()}
    tests={}
    for k in ['initial','float','chol']:
        m,a=mu['operand'];n,b=mu[k]
        ratio=np.quantile(a[:,0]/b[:,0],[.05/6,1-.05/6])
        tests[k]=dict(ratio=float(m[0]/n[0]),simultaneous_ci=ratio.tolist(),
            wins=int((values['operand'][:,0]<values[k][:,0]).sum()),
            ppl_ratio=ci(np.exp(m[1]-n[1]),np.exp(a[:,1]-b[:,1])))
    report=dict(sha256=sha(p),n_windows=128,positions=8192,summary=summary,contrasts=tests,
        simultaneous_pass=all(y['simultaneous_ci'][1]<1 for y in tests.values()),packed_body_bytes=obj['packed_bytes_per_body'])
    (q/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':score()

