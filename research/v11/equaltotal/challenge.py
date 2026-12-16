"""Prospective GPT-2 challenge. Invoke in the root of the original research directory."""
import argparse,time,json,csv,gc,math
from paircodec import *
from train import data,cache,sha,load,new_path,SIZE,baseline
from evaluate import ready,output

lock=data/'freeze.json'
mixed_names=['mixed','local']
def model_path(key):
    if key=='teacher':return baseline.parent/'teacher.bin'
    return new_path(key)
def digest(key):
    p=model_path(key)
    assert key=='teacher' or p.stat().st_size==SIZE
    return dict(bytes=p.stat().st_size,sha256=sha(p))
def verified(key,obs):
    p=model_path(key)
    assert digest(key)==obs[key]
    return (loadpairs if key in mixed_names else load)(p)
def mean(file,col):
    with file.open()as f:return float(np.mean([float(row[col])for row in csv.DictReader(f)]))
def protocol():
    return {f:sha(here/f)for f in ['plan.txt','challenge.py','statistics_paired.py','pairkern.hpp','paircodec.py','pair_bind.cpp']}
def freeze():
    if lock.exists():raise FileExistsError(lock)
    g=json.load(open(data/'development.json'))
    keys=g['arms']
    assert {'teacher','stock','Kinitial','Koperand','two','local','mixed','feedback_bias'}<=set(keys)
    assert g['protocol']==protocol()
    uniform=[k for k in keys if k not in ['teacher']+mixed_names]
    winner=min(uniform,key=lambda k:keys[k]['kl'])
    kelvin=min(['Kinitial','Koperand'],key=lambda k:keys[k]['kl'])
    base=['stock','two',winner,kelvin,'feedback_bias','local']
    unique=lambda keys:list(dict.fromkeys(keys))
    final=unique(['teacher','mixed']+base)
    task=unique(['teacher','mixed','stock',winner,'two','local'])
    family=unique(['two',winner,kelvin,'feedback_bias','local'])
    models={k:digest(k)for k in final}
    for k in keys:
        assert digest(k)['sha256']==keys[k]['sha256']
    files=['inputs/test.parquet','inputs/validation.parquet','inputs/tokenizer.json','inputs/lambada_test.jsonl','model.py','artifact.py']
    info=dict(primary=['mixed','stock'],strong_controls=family,adjustment='Two-sided percentile, Bonferroni family 0.05 across all strong controls for KL',
        winner=winner,wiki=final,task=task,arms=models,seed=72,threads=4,development=sha(data/'development.json'),protocol=protocol(),
        files={k:sha(k)for k in files},tests=dict(windows=[4000,4256],last_word=[4608,5153],timing=[4260,4284]))
    lock.write_text(json.dumps(info,indent=2)+'\n')
    print('Frozen',sha(lock),'uniform winner',winner,'wiki',final,'task',task,flush=True)
def state():
    s=json.load(open(lock))
    assert s['protocol']==protocol()and s['threads']==M.THREADS
    assert s['development']==sha(data/'development.json')
    for f,z in s['files'].items():assert sha(f)==z
    return s
def wiki(dev=False):
    start=time.monotonic()
    folder=data/('validation' if dev else 'wiki')
    folder.mkdir(exist_ok=True)
    if dev:
        assert not lock.exists() and M.THREADS==4
        listed=json.load(open(data/'train.json'))['arms'].copy()
        listed.update(json.load(open(data/'allocation.json'))['arms'])
        keys=['teacher']+list(listed)
        obs={k:digest(k)for k in keys}
        assert all(obs[k]['sha256']==z['sha256']for k,z in listed.items())
        plan=protocol()
        hash0=__import__('hashlib').sha256(json.dumps([plan,obs]).encode()).hexdigest()
        x,y,ids=M.panels('validation',32,2000)
    else:
        s=state();keys=s['wiki'];obs=s['arms'];hash0=sha(lock)
        x,y,ids=M.panels('test',256,4000)
    if not dev and all(ready(folder/(key+'.csv'),ids,hash0)for key in keys):return
    assert len(set(ids))==len(ids)and x.shape==(len(ids),64)
    w=verified('teacher',obs)
    refs=[M.run(q[None],w)[0].contiguous()for q in x]
    del w
    print('References ready',len(refs),round(time.monotonic()-start),flush=True)
    scores={}
    for key in keys:
        file=folder/(key+'.csv')
        if not ready(file,ids,hash0):
            w=verified(key,obs);rows=[]
            for j,(idx,ref)in enumerate(zip(ids,refs)):
                z=ref if key=='teacher' else M.run(x[j:j+1],w)[0]
                p=ref.double().log_softmax(-1)
                q=p if key=='teacher'else z.double().log_softmax(-1)
                diff=q-p
                prob=p.exp()
                kl=-(prob*diff).sum(-1)
                fisher=(prob*diff.square()).sum(-1)-kl.square()
                v=kl.mean().item()
                nll=-q.gather(1,y[j,:,None]).mean().item()
                assert math.isfinite(v)and math.isfinite(nll)and float(kl.min())>=-1e-11
                pred=z.argmax(-1)
                rows.append([idx,v,nll,int((pred==y[j]).sum()),int((pred==ref.argmax(-1)).sum()),
                             .5*fisher.mean().item(),int((.5*fisher>kl).sum()),hash0])
            output(file,['window_id','KL_nats','NLL_nats','top1_count','agreement_count','logit_half_variance','over_count','freeze_sha256'],rows)
            del w
        scores[key]=dict(**obs[key],kl=mean(file,'KL_nats'),ppl=math.exp(mean(file,'NLL_nats')),rows_sha256=sha(file))
        print('wiki',key,'KL %.9f'%scores[key]['kl'],'ppl %.4f'%scores[key]['ppl'],'elapsed',round(time.monotonic()-start),flush=True)
    if dev:
        doc=dict(arms=scores,protocol=plan,threads=M.THREADS)
        (data/'development.json').write_text(json.dumps(doc,indent=2)+'\n')
def tasks():
    s=state();start=time.monotonic();folder=data/'tasks';folder.mkdir(exist_ok=True);h=sha(lock)
    cases=list(M.tasks(545,offset=4608))
    ids=[v[0]for v in cases];assert len(set(ids))==545
    for key in s['task']:
        file=folder/(key+'.csv')
        if ready(file,ids,h):continue
        w=verified(key,s['arms']);rows=[]
        for j,(index,x,target) in enumerate(cases):
            z=M.run(x,w,slice(-len(target),None))[0]
            assert t.isfinite(z).all()
            rows.append((index,int(t.equal(z.argmax(-1),target)),len(target),h))
        output(file,['id','exact','word_tokens','freeze_sha256'],rows)
        print('last word',key,sum(r[1]for r in rows),round(time.monotonic()-start),flush=True)
        del w
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('dev','freeze','wiki','tasks'):p.add_argument('--'+n,action='store_true')
    a=p.parse_args()
    if a.dev:wiki(True)
    if a.freeze:freeze()
    if a.wiki:wiki()
    gc.collect()
    if a.tasks:tasks()

