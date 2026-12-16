"""Score the previously frozen C4 manifest. Run from the engine directory."""
import sys,math,time,importlib.util
from registry import *
sys.path[:0]=[str(lab/'secant'),str(lab/'levels'),str(lab/'equaltotal'),str(lab/'calibrated'),str(Path.cwd())]
from transport import M,restore,load_extension,t
from evaluate import ready,output
fields=['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256']
def main(name):
    m=verify();code=sha(lock)
    assert source()==m['engine'] and M.THREADS==4 and t.get_num_threads()==4
    assert m['tokenizers']=={k:sha(v)for k,v in names.items()}
    rows,panels=records()
    assert table()==rows
    a=t.tensor(panels[name],dtype=t.int64)
    ix=[int(v['record'])for v in rows[:len(a)]]
    x,y=a[:,:64],a[:,1:]
    assert len(ix)==len(a)==counts[name]
    dest=root/'data'/name;dest.mkdir(exist_ok=True,parents=True)
    stage=root/'temporary'/name;stage.mkdir(exist_ok=True,parents=True)
    timer=time.monotonic()
    def metric(v,z,j):
        q=v if z is None else z.double().log_softmax(-1)
        kl=float((v.exp()*(v-q)).sum(-1).mean())
        nll=float(-q.gather(1,y[j,:,None]).mean())
        pred=q.argmax(-1)
        assert math.isfinite(kl+nll) and kl>=0 and nll>=0 and len(pred)==64
        return [ix[j],kl,nll,int((pred==y[j]).sum()),int((pred==v.argmax(-1)).sum()),code]
    def file(k,u):return stage/(k+'-%04d.csv'%u)
    def blocks():return range(0,len(ix),32)
    def skip(k,u):return ready(file(k,u),ix[u:u+32],code)
    def progress(k,u):
        if (u+32)%128==0:print(name,k,u+32,round(time.monotonic()-timer),flush=True)
    if name=='gpt2':
        models={}
        for k in arms[name]:
            assert sha(gpath(k))==m[name][k]['sha256'] and gpath(k).stat().st_size==m[name][k]['bytes']
            models[k]=restore(k)if k!='signed'else load_extension(gpath(k))
        for u in blocks():
            if all(skip(k,u)for k in models):continue
            tmp={k:[]for k in models}
            for j in range(u,u+32):
                p=M.run(x[j:j+1],models['teacher'])[0].double().log_softmax(-1)
                for k,v in models.items():
                    z=None if k=='teacher'else M.run(x[j:j+1],v)[0]
                    tmp[k].append(metric(p,z,j))
            for k in models:output(file(k,u),fields,tmp[k])
            progress('all',u)
    elif name=='qwen3':
        spec=importlib.util.spec_from_file_location('new_qwen4',lab/'second/transfer.py')
        q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
        s=read(q.lock)
        assert s['source']==q.source_hash()and s['inputs']==q.scientific_inputs()
        assert s['common']==m['common'] and s['inputs']['qwen/model.safetensors']==m['qwen3_teacher']
        net=q.net();q.verify_common(net,s)
        def hidden(j):return net.model(input_ids=x[j:j+1],use_cache=False).last_hidden_state[0]
        teacher=t.stack([hidden(j)for j in range(len(ix))])
        assert t.isfinite(teacher).all()
        print(name,'teacher ready',round(time.monotonic()-timer),flush=True)
        for k in arms[name]:
            if all(skip(k,u)for u in blocks()):continue
            if k!='teacher':
                assert s['arms'][k]==m[name][k]
                q.install(net,k,s)
            for u in blocks():
                if skip(k,u):continue
                part=[]
                for j in range(u,u+32):
                    p=net.lm_head(teacher[j]).double().log_softmax(-1)
                    z=None if k=='teacher'else net.lm_head(hidden(j))
                    part.append(metric(p,z,j))
                output(file(k,u),fields,part)
                progress(k,u)
    for k in arms[name]:
        merged=[]
        for u in blocks():
            assert skip(k,u)
            with file(k,u).open(newline='')as f:merged.extend(list(csv.reader(f))[1:])
        output(dest/(k+'.csv'),fields,merged)
        assert ready(dest/(k+'.csv'),ix,code)
    print(name,'finished',round(time.monotonic()-timer),flush=True)
if __name__=='__main__':
    assert sys.argv[1]in counts
    with t.inference_mode():main(sys.argv[1])

