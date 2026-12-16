"""Recreate the locked statistics from raw CSV rows. Only NumPy + Python needed."""
from pathlib import Path
import sys,hashlib,csv,json,math
import numpy as np
folder=Path(__file__).resolve().parent
results=folder/'results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read():
    h=sha(results/'freeze.json');state=json.loads((results/'freeze.json').read_text())
    assert state['protocol']==sha(folder/'eval_plan.txt')
    return state,h
def parse(family,keys,columns,n,digest):
    gold=None;series={}
    for key in keys:
        p=results/family/(key+'.csv')
        with p.open(newline='')as f:rows=list(csv.DictReader(f))
        ids=[int(r['id'if family=='tasks'else 'window_id'])for r in rows]
        assert len(ids)==len(set(ids))==n and (gold is None or ids==gold)
        assert all(r['freeze_sha256']==digest for r in rows)
        gold=ids
        series[key]=np.array([[float(r[c])for c in columns]for r in rows],dtype=np.float64)
        assert np.isfinite(series[key]).all()
    return series,gold
def means(data,keys,seed):
    a=np.stack([data[k]for k in keys],axis=1)
    n=len(a);rng=np.random.default_rng(seed)
    draws=[]
    for i in range(100):
        # Keeping the same sample indices across all arms is essential.
        ids=rng.integers(0,n,(500,n))
        counts=np.zeros((500,n),dtype=np.int64)
        np.add.at(counts,(np.arange(500)[:,None],ids),1)
        draws.append((counts@a.reshape(n,-1)).reshape(500,*a.shape[1:])/n)
    sim=np.concatenate(draws);mu=a.mean(axis=0)
    return {key:(mu[i],sim[:,i])for i,key in enumerate(keys)}
def ci(value,samples):
    lo,one,hi=np.quantile(samples,[.025,.05,.975])
    return dict(point=float(value),lower95=float(lo),upper95=float(hi),lower_one_sided95=float(one))
def compare(A,B):
    (m,a),(n,b)=A,B
    return dict(kl_ratio=ci(m[0]/n[0],a[:,0]/b[:,0]),kl_difference=ci(m[0]-n[0],a[:,0]-b[:,0]),
        ppl_ratio=ci(np.exp(m[1]-n[1]),np.exp(a[:,1]-b[:,1])),top1_pp=ci(100*(m[2]-n[2])/64,100*(a[:,2]-b[:,2])/64))
def wiki_report(state,digest,keys):
    data,idx=parse('wiki',keys,['KL_nats','NLL_nats','top1_count','agreement_count'],256,digest)
    assert np.all(data['teacher'][:,0]==0) and np.all(data['teacher'][:,3]==64)
    for a in data.values():assert np.all(a[:,0]>=0)and np.all((a[:,2:]>=0)&(a[:,2:]<=64))
    mu=means(data,keys,847101)
    summary={key:dict(bytes=state['arms'][key]['bytes'],kl=float(m[0]),nll=float(m[1]),
        ppl=float(np.exp(m[1])),top1=int(data[key][:,2].sum()),agree=int(data[key][:,3].sum()))for key,(m,z)in mu.items()}
    tests={}
    for a in ('runtime_codes',state['small']):
        if a not in keys:continue
        for b in keys:
            if b=='teacher' or b==a:continue
            tests[a+'_vs_'+b]=compare(mu[a],mu[b])
            tests[a+'_vs_'+b]['kl_wins']=int(np.count_nonzero(data[a][:,0]<data[b][:,0]))
    return dict(n_windows=256,n_predictions=256*64,summary=summary,comparisons=tests)
def tasks_report(state,digest):
    keys=state['task']
    data,indices=parse('tasks',keys,['exact','word_tokens'],1024,digest)
    for k,a in data.items():
        assert np.isin(a[:,0],[0,1]).all()and (a[:,1]>0).all()and (a[:,1]==data['teacher'][:,1]).all()
    data={k:y[:,:1]for k,y in data.items()}
    mu=means(data,keys,847102)
    summary={k:dict(correct=int(data[k].sum()),accuracy=float(mu[k][0][0]))for k in keys}
    tests={}
    for a in ('runtime_codes',state['small']):
        for b in keys:
            if b==a:continue
            delta=data[a]-data[b]
            tests[a+'_vs_'+b]=dict(gap_pp=ci(100*(mu[a][0][0]-mu[b][0][0]),100*(mu[a][1][:,0]-mu[b][1][:,0])),
                gain=int((delta>0).sum()),loss=int((delta<0).sum()))
    return dict(n_tasks=1024,summary=summary,comparisons=tests)
def report(partial=False):
    state,digest=read()
    keys=state['wiki']if not partial else [k for k in state['wiki']if (results/'wiki'/(k+'.csv')).exists()]
    w=wiki_report(state,digest,keys)
    for k,y in w['summary'].items():print(k,'%.9f'%y['kl'],'%.4f'%y['ppl'])
    for a,y in w['comparisons'].items():
        if 'runtime_codes_vs' in a or 'vs_projected'in a:
            z=y['kl_ratio'];g=y['ppl_ratio']
            print(a,'KL','%.5f [%.5f,%.5f]'%(z['point'],z['lower95'],z['upper95']),'ppl upper %.6f'%g['upper95'])
    if partial:return
    t=tasks_report(state,digest)
    print('Last word',[(k,r['correct'])for k,r in t['summary'].items()])
    gates={}
    for name,th in [('runtime_codes',.8),(state['small'],1)]:
        k=name+'_vs_projected';test=w['comparisons'][k];gap=t['comparisons'][k]['gap_pp']
        g=dict(KL=test['kl_ratio']['upper95']<th if th<1 else test['kl_ratio']['upper95']<=th,
            perplexity=test['ppl_ratio']['upper95']<=1.01,last_word=gap['lower_one_sided95']>=-2)
        if name=='runtime_codes':
            for c in ['centered_codes','centered_joint']:
                g['vs_'+c]=w['comparisons'][name+'_vs_'+c]['kl_ratio']['upper95']<1
        g['all_quality']=all(g.values())
        print(k,g,'one-sided gap lower',gap['lower_one_sided95'])
        gates[name]=g
    doc=dict(freeze_sha256=digest,wiki=w,tasks=t,quality_gates=gates)
    (results/'report.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':report('--partial'in sys.argv)

