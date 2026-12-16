"""Paired expansion experiment. Shares untouched test IDs with the adjacent-pair study."""
from rowcodec import *
from optimize import root,models,names
import challenge as original
from evaluate import ready,output
import math,csv,json,time,gc,argparse,hashlib
lock=root/'freeze.json'
def path(key):return original.model_path(key)if key=='teacher'else models/(key+'.bin')
def summary(key):
    p=path(key);size=p.stat().st_size
    assert key=='teacher'or size==SIZE
    return dict(sha256=sha(p),bytes=size)
def load_arm(key,items):
    assert summary(key)==items[key]
    return load(path(key))if key=='teacher'else load_extension(path(key))
def plan():
    return {k:sha(folder/k)for k in ['evaluate_levels.py','plan.txt','row_plan.txt','rowcodec.py','model36.py','levelkern.hpp','bind.cpp']}
def dev_keys():
    return names+['affine','rows','matrix']
def prep(stage):
    assert not lock.exists()and M.THREADS==4
    listed=json.load(open(root/'trained.json'))['arms']
    if not stage:
        listed['affine']={k:v for k,v in json.load(open(root/'affine.json')).items()if k in ['sha256','bytes']}
        listed.update(json.load(open(root/'selection.json'))['arms'])
        assert set(listed)==set(dev_keys())
    keys=list(listed)
    obs={k:summary(k)for k in ['teacher',*keys]}
    assert all(obs[k]==v for k,v in listed.items())
    return obs,keys
def freeze():
    assert not lock.exists()
    obs,keys=prep(False)
    dev=json.loads((root/'dev.json').read_text())
    assert dev['protocol']==plan()and dev['arms']==obs
    key=min(keys,key=lambda k:dev['scores'][k]['kl'])
    old=original.state()
    controls=list(dict.fromkeys(['two','Koperand','mixed','affine','shape','six','isolated','rows','matrix']))
    family=[k for k in controls if k!=key]
    task=list(dict.fromkeys([key,'affine','six','shape','rows','matrix']))
    s=dict(primary_extension=key,controls=family,additional=['stock'],wiki=keys,task=task,arms=obs,protocol=plan(),
           adjustment='Bonferroni two-sided paired bootstrap over KL ratios to controls. Stock comparison descriptive.',
           dev=sha(root/'dev.json'),original=sha(original.lock),seed=72,tests=old['tests'],threads=4)
    lock.write_text(json.dumps(s,indent=2)+'\n')
    print('Extended freeze',sha(lock),key,'controls',family,flush=True)
def state():
    s=json.loads(lock.read_text());a=original.state()
    assert s['dev']==sha(root/'dev.json')and s['protocol']==plan()and s['original']==sha(original.lock)
    assert s['tests']==a['tests']and s['threads']==M.THREADS
    return s
def panels(development,stage=False):
    st=time.monotonic()
    dest=root/('validation'if development else 'wiki');dest.mkdir(exist_ok=True)
    if development:
        obs,keys=prep(stage)
        x,y,ids=M.panels('validation',32,2000)
        hashes={k:hashlib.sha256(json.dumps([plan(),k,obs[k],obs['teacher']]).encode()).hexdigest()for k in keys}
    else:
        s=state();obs=s['arms'];keys=s['wiki']
        x,y,ids=M.panels('test',256,4000)
        hashes={k:sha(lock)for k in keys}
    if not development and all(ready(dest/(k+'.csv'),ids,hashes[k])for k in keys):return
    teacher=load_arm('teacher',obs)
    refs=[M.run(z[None],teacher)[0].contiguous()for z in x]
    del teacher
    print('References',len(refs),'elapsed',round(time.monotonic()-st),flush=True)
    scores={}
    for key in keys:
        p=dest/(key+'.csv')
        if not ready(p,ids,hashes[key]):
            w=load_arm(key,obs);rows=[]
            for j,(idx,ref)in enumerate(zip(ids,refs)):
                z=M.run(x[j:j+1],w)[0]
                p0=ref.double().log_softmax(-1)
                q=z.double().log_softmax(-1)
                diff=q-p0;prob=p0.exp()
                kl=-(prob*diff).sum(-1)
                fisher=(prob*diff.square()).sum(-1)-kl.square()
                nll=-q.gather(1,y[j,:,None]).mean().item()
                assert math.isfinite(float(kl.mean()))and math.isfinite(nll)and float(kl.min())>=-1e-11
                pred=z.argmax(-1)
                rows.append([idx,float(kl.mean()),nll,int((pred==y[j]).sum()),int((pred==ref.argmax(-1)).sum()),
                             .5*fisher.mean().item(),int((.5*fisher>kl).sum()),hashes[key]])
            output(p,['window_id','KL_nats','NLL_nats','top1_count','agreement_count','logit_half_variance','over_count','freeze_sha256'],rows)
            del w
        scores[key]=dict(kl=original.mean(p,'KL_nats'),ppl=math.exp(original.mean(p,'NLL_nats')),rows_sha256=sha(p))
        print(key,'KL %.9f'%scores[key]['kl'],'PPL %.5f'%scores[key]['ppl'],'elapsed',round(time.monotonic()-st),flush=True)
    if development and not stage:
        (root/'dev.json').write_text(json.dumps(dict(scores=scores,arms=obs,protocol=plan()),indent=2)+'\n')
def last_word():
    s=state();st=time.monotonic();dest=root/'tasks';dest.mkdir(exist_ok=True);h=sha(lock)
    cases=list(M.tasks(545,offset=4608))
    ids=[v[0]for v in cases];assert len(set(ids))==545
    for key in s['task']:
        p=dest/(key+'.csv')
        if ready(p,ids,h):continue
        w=load_arm(key,s['arms']);rows=[]
        for idx,x,target in cases:
            z=M.run(x,w,slice(-len(target),None))[0]
            assert t.isfinite(z).all()
            rows.append([idx,int(t.equal(z.argmax(-1),target)),len(target),h])
        output(p,['id','exact','word_tokens','freeze_sha256'],rows)
        print('Last word',key,sum(y[1]for y in rows),round(time.monotonic()-st),flush=True)
        del w
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('stage','dev','freeze','wiki','tasks'):p.add_argument('--'+n,action='store_true')
    a=p.parse_args()
    if a.dev or a.stage:panels(True,a.stage)
    if a.freeze:freeze()
    if a.wiki:panels(False)
    gc.collect()
    if a.tasks:last_word()

