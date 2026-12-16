"""Freeze model choices, then evaluate. Run from the research/ directory."""
from tune import *
from evaluate import output,ready
import math,gc
D=out/'results'
lock=D/'freeze.json'
def data_path(name):
    stem=src if name in ['projected','teacher','matched','coord','compact','historical'] else out
    return stem/(name+'.bin')
def freeze():
    D.mkdir(exist_ok=True)
    if lock.exists():raise FileExistsError('Archive the current results first')
    tag=json.loads((out/'sweep.json').read_text())['winner']
    values=json.loads((out/'tuning.json').read_text())['scores']
    v=[key for key in ('runtime_codes','runtime_joint','translated')]
    same=['centered_codes','centered_joint','cd_codes','cd_joint','centered','cd']
    assert min(v,key=lambda k:values[k]['mean'])=='runtime_codes'
    assert min(same,key=lambda k:values[k]['mean'])=='centered_joint'
    assert values[tag]['mean']<=.95*values['projected']['mean']
    tags=['teacher','projected','runtime_codes','centered_codes','centered_joint',tag,'cd_codes','coord','matched']
    tasks=tags[:6]+['coord','matched']
    obs={}
    for key in tags:
        f=data_path(key);size=f.stat().st_size;digest=sha(f)
        if key in values:assert digest==values[key]['sha256']
        else:assert digest==json.load(open('results/frozen.json'))['arms'][key]['sha256']
        obs[key]=dict(sha256=digest,bytes=size)
    assert len(set(obs[k]['bytes'] for k in tags[1:5]))==1 and obs[tag]['bytes']<obs['projected']['bytes']
    inputs=['inputs/test.parquet','inputs/validation.parquet','inputs/lambada_test.jsonl','inputs/tokenizer.json','results/ledger.csv','results/frozen.json','model.py','artifact.py','heads.py']
    state=dict(protocol=sha(out/'eval_plan.txt'),frozen_inputs={s:sha(s)for s in inputs},arms=obs,wiki=tags,task=tasks,small=tag,
               test_offsets={'WikiText-2':[3000,3256],'LAMBADA':[2560,3584],'timing':[3350,3374]},seed=72,threads=4)
    lock.write_text(json.dumps(state,indent=2)+'\n')
    print('Lock',sha(lock),'smaller',tag,'arms',list(obs),flush=True)
def read():
    state=json.load(open(lock))
    assert state['protocol']==sha(out/'eval_plan.txt')
    assert all(sha(s)==a for s,a in state['frozen_inputs'].items())
    assert M.THREADS==state['threads']
    return state
def verified(key,state):
    p=data_path(key)
    assert sha(p)==state['arms'][key]['sha256']and p.stat().st_size==state['arms'][key]['bytes']
    return load(p)
def wiki(state):
    start=time.monotonic();f=D/'wiki';f.mkdir(exist_ok=True);digest=sha(lock)
    x,y,ids=M.panels('test',256,3000);assert len(set(ids))==256
    if all(ready(f/(key+'.csv'),ids,digest)for key in state['wiki']):return
    w=verified('teacher',state)
    refs=[M.run(q[None],w)[0].contiguous()for q in x]
    del w
    print('References ready',round(time.monotonic()-start),flush=True)
    for key in state['wiki']:
        file=f/(key+'.csv')
        if ready(file,ids,digest):continue
        w=verified(key,state);rows=[]
        for j,(idx,ref) in enumerate(zip(ids,refs)):
            z=ref if key=='teacher' else M.run(x[j:j+1],w)[0]
            p=ref.double().log_softmax(-1);q=p if key=='teacher' else z.double().log_softmax(-1)
            kl=(p.exp()*(p-q)).sum(-1).mean().item()
            nll=-q.gather(1,y[j,:,None]).mean().item()
            assert math.isfinite(kl)and math.isfinite(nll)and kl>=-1e-11
            pred=z.argmax(-1)
            rows.append((idx,kl,nll,int((pred==y[j]).sum()),int((pred==ref.argmax(-1)).sum()),digest))
        output(file,['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256'],rows)
        print('wiki',key,'KL %.9f'%np.mean([r[1]for r in rows]),'ppl %.4f'%np.exp(np.mean([r[2]for r in rows])),'elapsed',round(time.monotonic()-start),flush=True)
        del w
def tasks(state):
    start=time.monotonic();f=D/'tasks';f.mkdir(exist_ok=True);digest=sha(lock)
    cases=list(M.tasks(1024,offset=2560));ids=[row[0]for row in cases];assert len(set(ids))==1024
    for key in state['task']:
        file=f/(key+'.csv')
        if ready(file,ids,digest):continue
        w=verified(key,state);rows=[]
        for j,(index,x,target) in enumerate(cases):
            z=M.run(x,w,slice(-len(target),None))[0]
            assert t.isfinite(z).all()
            hit=int(t.equal(z.argmax(-1),target))
            rows.append((index,hit,len(target),digest))
            if (j+1)%256==0:print('task',key,j+1,'elapsed',round(time.monotonic()-start),flush=True)
        output(file,['id','exact','word_tokens','freeze_sha256'],rows)
        print(key,'hits',sum(r[1]for r in rows),flush=True)
        del w
if __name__=='__main__':
    if '--freeze'in sys.argv:freeze()
    if '--wiki'in sys.argv:wiki(read())
    gc.collect()
    if '--tasks'in sys.argv:tasks(read())

