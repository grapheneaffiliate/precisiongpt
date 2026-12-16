"""Reconstruct the endpoint test and the external decisions without torch."""
from pathlib import Path
import numpy as np
import sys,json,csv,math,hashlib,gzip
from policy import choose
h=Path(__file__).resolve().parent
path=h/'data'
sys.path.insert(0,str(h.parent/'equaltotal'))
import statistics_paired as p
def j(file):return json.loads(file.read_text())
def align(obs,pred):
    def ranks(x):
        assert len(np.unique(x))==len(x)
        return np.argsort(np.argsort(x))
    a=np.asarray(obs)
    y=np.asarray(pred)
    i=int(y.argmin())
    return dict(signs=int((np.sign(a)==np.sign(y)).sum()),
                rho=float(np.corrcoef(ranks(a),ranks(y))[0,1]),choice=i,
                choice_rank=int(1+ranks(a)[i]),actual_effect=float(a[i]),
                best_block=int(a.argmin()),regret=float(a[i]-a.min()),values=list(map(float,y)))
def logic():
    f=path/'accounting.json'
    a=j(f);r=j(path/'interventions.json')
    assert p.sha(f)==r['accounting'] and p.sha(path/'scores.csv.gz')==a['scores']
    assert all(p.sha(h/k)==v for k,v in a['sources'].items())
    A=np.array([y['before']for y in a['details']])
    B=np.array([y['after']for y in a['details']])
    assert len(A)==64 and len(r['blocks'])==12
    true=[float(np.mean(r['blocks'][str(k)]-A))for k in range(12)]
    def block(d):return [math.fsum(float(np.mean(v))for s,v in d.items()if int(s.split('.')[1])==k)for k in range(12)]
    scores=block(a['empirical'])
    assert abs(sum(scores)-np.mean(B-A))<1e-10
    out=dict(affine=float(A.mean()),six=float(B.mean()),actual=true,
             signed=align(true,scores),original=align(true,block(a['original_ridge'])),
             local=align(true,block(a['same_window_mse'])),
             max_error=max(y['error']for y in a['details']),
             head_max_error=max(y['head_error']for y in a['details']),
             swap=a['details'][0]['endpoint_reversal_max'])
    d=j(path/'dev.json')
    assert d['settings']['basis']==p.sha(f)and d['settings']['file']==p.sha(h/'selection.py')
    rows={}
    with gzip.open(path/'scores.csv.gz','rt')as stream:
        for v in csv.DictReader(stream):
            key=v['projection']
            records=rows.setdefault(key,[])
            assert len(records)==int(v['row'])
            records.append([float(v['six_minus_affine']),float(v['se']),int(v['anchor_B'])])
    means,errors,anchor=({k:np.array(v)[:,col]for k,v in rows.items()}for col in range(3))
    assert sum(len(v)for v in means.values())==82944
    for k,x in means.items():assert abs(x.sum()-np.mean(a['empirical'][k]))<1e-11
    for name,meta in d['models'].items():
        if 'beta'not in meta:continue
        mask,plan=choose(means,errors,anchor,meta['beta'],meta['cap'])
        digest=hashlib.sha256(b''.join(np.packbits(mask[k]).tobytes()for k in rows)).hexdigest()
        assert meta['hash']==digest and plan['mixed']==meta['mixed']
    out['dev']={k:float(np.mean(arr))for k,arr in d['kl'].items()}
    out['winner']=min(d['models'],key=lambda k:out['dev'][k])
    assert out['winner']==d['winner']and len(d['models'])==18
    (path/'calibration_report.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in ('signed','original','local'):
        print(k,{s:v for s,v in out[k].items()if s!='values'})
    print('Selection',out['winner'],out['dev'][out['winner']])
def external():
    p.out=path/'followup'
    f=p.out/'freeze.json'
    s=j(f)
    assert s['development']==p.sha(path/'dev.json')
    assert all(p.sha(h/k)==v for k,v in s['program'].items())
    keys=list(s['weights'])
    assert all(v['bytes']==205805888 for k,v in s['weights'].items()if k!='teacher')
    old=h.parent/'replication/data/freeze.json';assert p.sha(old)==s['previous']
    records=s['records'];assert len({a['sha256']for a in records+j(old)['records']})==1024
    with (p.out/'teacher.csv').open(newline='')as stream:
        assert [int(v['window_id'])for v in csv.DictReader(stream)]==[z['record']for z in records]
    data=p.read('',keys,512,['KL_nats','NLL_nats','top1_count','agreement_count'],p.sha(f))
    estimates=p.draws(data,s['seed'])
    summary={k:dict(kl=float(a[0]),ppl=float(np.exp(a[1])),top1=int(data[k][:,2].sum()),agreement=int(data[k][:,3].sum()))for k,(a,b)in estimates.items()}
    tests={}
    for k in keys:
        if k in ('teacher','new'):continue
        z=p.compare(estimates['new'],estimates[k],4 if k in s['controls']else None)
        z['wins']=int((data['new'][:,0]<data[k][:,0]).sum())
        tests[k]=z
        print('New vs',k,z['kl_ratio'])
    out=dict(freeze=p.sha(f),winner=s['winner'],summary=summary,tests=tests,
             passes=all(tests[k]['kl_ratio']['family_upper']<1 for k in s['controls']))
    (p.out/'report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Passed',out['passes'])
if __name__=='__main__':
    logic()
    if '--dev-only'not in sys.argv:external()

