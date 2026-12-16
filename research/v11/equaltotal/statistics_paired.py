"""Recompute the locked paired statistics. Only Python and NumPy are needed."""
import numpy as np
from pathlib import Path
import sys,json,math,hashlib,csv
home=Path(__file__).resolve().parent
out=home/'data'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name,keys,n,cols,digest):
    ids=None
    values={}
    for key in keys:
        f=out/name/(key+'.csv')
        with f.open(newline='')as stream:rows=list(csv.DictReader(stream))
        ix=[int(r['id'if name=='tasks'else 'window_id'])for r in rows]
        assert len(ix)==len(set(ix))==n and (ids is None or ids==ix)
        assert all(r['freeze_sha256']==digest for r in rows)
        ids=ix;values[key]=np.array([[float(r[c])for c in cols]for r in rows])
        assert np.isfinite(values[key]).all()
    return values
def draws(rows,seed):
    x=np.stack(list(rows.values()),axis=1)
    n=len(x);rng=np.random.default_rng(seed);raw=[]
    for i in range(100):
        sample=rng.integers(n,size=(500,n))
        count=np.zeros((500,n),dtype=np.int64)
        np.add.at(count,(np.arange(500)[:,None],sample),1)
        raw.append((count@x.reshape(n,-1)).reshape(500,*x.shape[1:])/n)
    sim=np.concatenate(raw)
    return {key:(x[:,i].mean(axis=0),sim[:,i])for i,key in enumerate(rows)}
def ci(v,s,adj=None):
    lo,lower,hi=np.quantile(s,[.025,.05,.975])
    r=dict(point=float(v),lower95=float(lo),upper95=float(hi),lower_one_sided95=float(lower))
    if adj:
        a=.025/adj
        l,h=np.quantile(s,[a,1-a])
        r.update(family_lower=float(l),family_upper=float(h),adjustment=adj)
    return r
def compare(A,B,adj=None):
    (m,a),(n,b)=A,B
    return dict(kl_ratio=ci(m[0]/n[0],a[:,0]/b[:,0],adj),kl_delta=ci(m[0]-n[0],a[:,0]-b[:,0],adj),
                ppl_ratio=ci(np.exp(m[1]-n[1]),np.exp(a[:,1]-b[:,1])),
                top1_pp=ci((m[2]-n[2])*100/64,(a[:,2]-b[:,2])*100/64))
def wiki(s,h):
    keys=s['wiki']
    r=read('wiki',keys,256,['KL_nats','NLL_nats','top1_count','agreement_count','logit_half_variance','over_count'],h)
    for key,a in r.items():
        assert (a>=0).all()and (a[:,[2,3,5]]<=64).all()
        if key=='teacher':assert (a[:,0]==0).all()and(a[:,3]==64).all()
        else:assert (a[:,0]>0).all()and s['arms'][key]['bytes']==205805888
    m=draws(r,920051);g={}
    for k,(v,sim)in m.items():
        g[k]=dict(bytes=s['arms'][k]['bytes'],kl=float(v[0]),nll=float(v[1]),ppl=float(math.exp(v[1])),
                  top1=int(r[k][:,2].sum()),agree=int(r[k][:,3].sum()),logit_half_variance=float(v[4]),
                  over_count=int(r[k][:,5].sum()))
    tests={};family=s['strong_controls']
    assert s['primary']==['mixed','stock']
    for i in keys:
        for j in keys:
            if i==j or 'teacher'in (i,j):continue
            adj=len(family)if i=='mixed'and j in family else None
            row=compare(m[i],m[j],adj)
            row['wins']=int(np.count_nonzero(r[i][:,0]<r[j][:,0]))
            tests[i+'_vs_'+j]=row
    return dict(n=256,tokens=16384,summary=g,comparisons=tests)
def tasks(s,h):
    keys=s['task'];r=read('tasks',keys,545,['exact','word_tokens'],h)
    assert all(np.isin(a[:,0],[0,1]).all()and(a[:,1]==r['teacher'][:,1]).all()and(a[:,1]>0).all()for a in r.values())
    raw={k:a[:,:1]for k,a in r.items()}
    m=draws(raw,920052)
    summ={k:dict(correct=int(raw[k].sum()),accuracy=float(v[0]))for k,(v,sim)in m.items()}
    tests={}
    for i in keys:
        for j in keys:
            if i==j:continue
            (v,a),(w,b)=m[i],m[j]
            d=raw[i]-raw[j]
            tests[i+'_vs_'+j]=dict(gap_pp=ci(100*(v[0]-w[0]),100*(a[:,0]-b[:,0])),
                           gain=int((d>0).sum()),loss=int((d<0).sum()))
    return dict(n=545,summary=summ,comparisons=tests)
def report(partial=False):
    f=out/'freeze.json';h=sha(f);s=json.load(f.open())
    assert s['development']==sha(out/'development.json')
    assert all(sha(home/k)==v for k,v in s['protocol'].items())
    w=wiki(s,h)
    for k,v in w['summary'].items():
        print(k,'KL %.9f'%v['kl'],'PPL %.4f'%v['ppl'],'top1',v['top1'])
    for key,r in w['comparisons'].items():
        if key.startswith('mixed_vs_'):
            z=r['kl_ratio'];print(key,'%.6f [%.6f, %.6f]'%(z['point'],z['lower95'],z['upper95']),'adjusted upper',z.get('family_upper'))
    if partial:return
    t=tasks(s,h)
    for k in s['task']:print('Hits',k,t['summary'][k]['correct'])
    main='mixed_vs_stock';primary=w['comparisons'][main]
    gates=dict(primary_KL=primary['kl_ratio']['upper95']<1,perplexity=primary['ppl_ratio']['upper95']<=1.01,
               last_word=t['comparisons'][main]['gap_pp']['lower_one_sided95']>=-2,
               strength={k:w['comparisons']['mixed_vs_'+k]['kl_ratio']['family_upper']<1 for k in s['strong_controls']})
    doc=dict(freeze_sha256=h,wiki=w,tasks=t,quality_gates=gates)
    (out/'challenge.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Gates',gates)
if __name__=='__main__':report('--partial'in sys.argv)

