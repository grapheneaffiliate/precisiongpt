"""Read every C4 document once, then resample paired rows."""
from pathlib import Path
import numpy as np
import json,csv,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'equaltotal'))
import statistics_paired as p
p.out=here/'data'
def summarize():
    f=p.out/'freeze.json';h=p.sha(f)
    s=json.loads(f.read_text())
    assert all(p.sha(here/k)==v for k,v in s['sources'].items())
    keys=list(s['weights'])
    assert all(v['bytes']==205805888 for k,v in s['weights'].items()if k!='teacher')
    cols=['KL_nats','NLL_nats','top1_count','agreement_count']
    rows=p.read('',keys,512,cols,h)
    with (p.out/'teacher.csv').open(newline='')as fp:
        assert [int(v['window_id'])for v in csv.DictReader(fp)]==[r['record']for r in s['records']]
    assert len({x['sha256']for x in s['records']})==512
    assert all((r>=0).all()and(r[:,2:]<=64).all()for r in rows.values())
    estimates=p.draws(rows,951203)
    controls=['affine','matrix','six']
    summary={k:dict(kl=float(a[0]),nll=float(a[1]),ppl=float(np.exp(a[1])),
        top1=int(rows[k][:,2].sum()),agreement=int(rows[k][:,3].sum()))for k,(a,z)in estimates.items()}
    tests={}
    for k in keys:
        if k in ('teacher','rows'):continue
        t=p.compare(estimates['rows'],estimates[k],3 if k in controls else None)
        t['wins']=int((rows['rows'][:,0]<rows[k][:,0]).sum())
        tests['rows_vs_'+k]=t
    passed=all(tests['rows_vs_'+k]['kl_ratio']['family_upper']<1 for k in controls)
    warning=any(tests['rows_vs_'+k]['ppl_ratio']['upper95']>1.01 for k in ('affine','six'))
    result=dict(sha256=h,summary=summary,comparisons=tests,simultaneous_pass=passed,perplexity_warning=warning,
        documents=512,tokens=32768)
    (p.out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('KL',[(k,v['kl'])for k,v in summary.items()])
    for k in controls:print('rows vs',k,tests['rows_vs_'+k]['kl_ratio'])
    print('Pass',passed,'perplexity warning',warning)
if __name__=='__main__':summarize()

