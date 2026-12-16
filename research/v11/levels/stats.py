"""Check both manifests and calculate paired extension intervals from the raw rows."""
from pathlib import Path
import sys,json,csv,math
import numpy as np
here=Path(__file__).resolve().parent
base=here.parent/'equaltotal'
sys.path.insert(0,str(base))
import statistics_paired as P
out=here/'data'
def joined(s,original,kind,cols):
    tag='task'if kind=='tasks'else 'wiki'
    n=545 if kind=='tasks'else 256
    index=[];d={}
    for folder,rec in [(base,original),(here,s)]:
        P.out=folder/'data'
        keys=rec[tag]
        digest=P.sha(P.out/'freeze.json')
        q=P.read(kind,keys,n,cols,digest)
        assert not (set(q)&set(d))
        d.update(q)
        with (P.out/kind/(keys[0]+'.csv')).open()as f:
            index.append([int(row['id' if kind=='tasks' else 'window_id']) for row in csv.DictReader(f)])
    P.out=base/'data'
    assert index[0]==index[1]
    return d
def report(partial=False):
    p=out/'freeze.json';old=base/'data/freeze.json'
    s=json.loads(p.read_text());oo=json.loads(old.read_text())
    assert P.sha(old)==s['original']and s['tests']==oo['tests']
    assert P.sha(out/'dev.json')==s['dev']
    assert all(P.sha(here/f)==z for f,z in s['protocol'].items())
    assert all(P.sha(base/f)==z for f,z in oo['protocol'].items())
    allmodels={**oo['arms'],**s['arms']}
    key=s['primary_extension'];family=s['controls']
    w=joined(s,oo,'wiki',['KL_nats','NLL_nats','top1_count','agreement_count','logit_half_variance','over_count'])
    assert len(set(allmodels[k]['bytes']for k in w if k!='teacher'))==1
    assert all(np.isfinite(x).all()and(x>=0).all()and (x[:,[2,3,5]]<=64).all()for x in w.values())
    z=P.draws(w,920051)
    summ={k:dict(bytes=allmodels[k]['bytes'],kl=float(v[0]),nll=float(v[1]),ppl=math.exp(v[1]),
                   top1=int(w[k][:,2].sum()),agreement=int(w[k][:,3].sum()),
                   logit_half_variance=float(v[4]),over_count=int(w[k][:,5].sum()))for k,(v,d)in z.items()}
    for k,v in summ.items():print(k,'%.9f'%v['kl'],'PPL %.4f'%v['ppl'])
    tests={}
    for i in z:
        for j in z:
            if i==j or 'teacher'in(i,j):continue
            adj=len(family)if i==key and j in family else None
            test=P.compare(z[i],z[j],adj)
            test['wins']=int(np.count_nonzero(w[i][:,0]<w[j][:,0]))
            tests[i+'_vs_'+j]=test
            if i==key and j in family:
                r=test['kl_ratio']
                print(i,j,'%.6f [%.6f,%.6f]'%(r['point'],r['family_lower'],r['family_upper']))
    if partial:return
    t=joined(s,oo,'tasks',['exact','word_tokens'])
    assert all(np.isin(x[:,0],[0,1]).all()and np.array_equal(x[:,1],t['teacher'][:,1])for x in t.values())
    u=P.draws({k:r[:,:1]for k,r in t.items()},920052)
    hits={k:dict(correct=int(t[k][:,0].sum()),accuracy=float(v[0]))for k,(v,x)in u.items()}
    tasktests={}
    for i,(v,a)in u.items():
        for j,(q,b)in u.items():
            if i==j:continue
            d=t[i][:,0]-t[j][:,0]
            tasktests[i+'_vs_'+j]=dict(gap_pp=P.ci(100*(v[0]-q[0]),100*(a[:,0]-b[:,0])),
                                         gain=int((d>0).sum()),loss=int((d<0).sum()))
    doc=dict(freeze_sha256=P.sha(p),original_sha256=P.sha(old),extension=key,adjusted_controls=family,
             wiki=dict(n=256,tokens=16384,summary=summ,comparisons=tests),
             tasks=dict(n=545,summary=hits,comparisons=tasktests),
             passes={k:tests[key+'_vs_'+k]['kl_ratio']['family_upper']<1 for k in family})
    (out/'scores.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Extension',key,'passes',doc['passes'])
    print('Hits',[(k,v['correct'])for k,v in hits.items()])
if __name__=='__main__':report('--partial'in sys.argv)

