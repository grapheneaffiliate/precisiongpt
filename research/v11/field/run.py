"""Collect a complete, digest-bound panel. Run from engine/."""
from registry import *
import math,time
import quant
from quant import M,t,load,load_extension
from evaluate import ready,output
fields=['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256']
def main():
    d=check();code=sha(lock);timer=time.monotonic()
    assert d['engine']==upstream() and d['tokenizer']==sha(tokenizer)
    assert M.THREADS==4 and t.get_num_threads()==4
    cases,ids=records()
    assert cases==d['records']
    ts=t.tensor(ids,dtype=t.int64)
    ix=[r['record']for r in cases]
    x,y=ts[:,:64],ts[:,1:]
    dest=root/'data';dest.mkdir(exist_ok=True)
    stage=root/'temporary';stage.mkdir(exist_ok=True)
    net={}
    for k in arms:
        f=model(k)
        assert sha(f)==d['models'][k]['sha256']and f.stat().st_size==d['models'][k]['bytes']
        reader=quant.read if k in ('walsh','field')else load if k in ('teacher','stock')else load_extension
        net[k]=reader(f)
    def file(k,u):return stage/(k+'-%04d.csv'%u)
    def done(k,u):return ready(file(k,u),ix[u:u+32],code)
    assert n%32==0 and len(ix)==n
    for u in range(0,n,32):
        if all(done(k,u)for k in arms):continue
        temp={k:[]for k in arms}
        for j in range(u,u+32):
            v=M.run(x[j:j+1],net['teacher'])[0].double().log_softmax(-1)
            p=v.exp();a=v.argmax(-1)
            for k in arms:
                q=v if k=='teacher'else M.run(x[j:j+1],net[k])[0].double().log_softmax(-1)
                loss=float((p*(v-q)).sum(-1).mean())
                nll=float(-q.gather(1,y[j,:,None]).mean())
                guess=q.argmax(-1)
                assert math.isfinite(loss+nll)and loss>=0 and nll>=0 and len(guess)==64
                temp[k].append([ix[j],loss,nll,int((guess==y[j]).sum()),int((guess==a).sum()),code])
        for k in arms:output(file(k,u),fields,temp[k])
        print('documents',u+32,'elapsed',round(time.monotonic()-timer),flush=True)
    for k in arms:
        merged=[]
        for u in range(0,n,32):
            assert done(k,u)
            with file(k,u).open(newline='')as f:merged.extend(list(csv.reader(f))[1:])
        output(dest/(k+'.csv'),fields,merged)
        assert ready(dest/(k+'.csv'),ix,code)
if __name__=='__main__':
    with t.inference_mode():main()
