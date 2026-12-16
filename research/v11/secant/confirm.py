"""New documents from a disjoint continuation of the published C4 sample."""
from transport import *
import gzip
from calibration import write
sys.path.insert(0,str(w/'replication'))
import documents as old
from evaluate import ready,output
store=path/'followup';freeze=store/'freeze.json'
def windows():
    old.get()
    tok=old.tokenizers.Tokenizer.from_file('inputs/tokenizer.json')
    with gzip.open(old.corpus,'rb')as f:docs=f.readlines()
    order=np.random.default_rng(21752).permutation(len(docs))
    rng=np.random.default_rng(21753)
    seen=set();records=[];ids=[]
    for i in order:
        text=json.loads(docs[i])['text']
        key=hashlib.sha256(text.encode('utf-8')).hexdigest()
        if key in seen:continue
        raw=tok.encode(text,add_special_tokens=False).ids
        if len(raw)<65:continue
        start=int(rng.integers(0,len(raw)-64))
        v=raw[start:start+65]
        ids.append(v);seen.add(key)
        records.append(dict(record=int(i),start=start,sha256=key,ids_sha256=hashlib.sha256(np.array(v,dtype='<i4').tobytes()).hexdigest()))
        if len(ids)==1024:break
    assert len(records)==len(seen)==1024 and records[:512]==json.loads(old.lock.read_text())['records']
    return records[512:],t.tensor(ids[512:])
def arm(k):return h/'new.bin'if k=='new'else old.path(k)
def build():
    assert M.THREADS==4 and not freeze.exists()
    store.mkdir(exist_ok=True)
    dev=json.loads((path/'dev.json').read_text())
    assert dev['winner']==min(dev['models'],key=lambda k:np.mean(dev['kl'][k]))
    assert sha(arm('new'))==dev['weight_hash']
    import artifact_check
    info=artifact_check.audit({'new':arm('new')})
    write(path/'byte_check.json',info)
    original=json.loads(old.lock.read_text())
    contrasts=['rows','affine','matrix','six']
    keys=['teacher','new',*contrasts,'stock']
    dig={k:dict(bytes=arm(k).stat().st_size,sha256=sha(arm(k)))for k in keys}
    assert all(dig[k]==original['weights'][k]for k in keys if k!='new')
    records,_=windows()
    assert sha('inputs/tokenizer.json')==original['tokenizer']
    settings=dict(previous=sha(old.lock),development=sha(path/'dev.json'),winner=dev['winner'],
                  tokenizer=original['tokenizer'],weights=dig,controls=contrasts,records=records,
                  program={k:sha(h/k)for k in ('protocol.txt','design.txt','confirm.txt','confirm.py','analyze.py')},
                  seed=951204)
    write(freeze,settings)
    print('Locked',sha(freeze),dev['winner'],flush=True)
def run():
    f=json.loads(freeze.read_text());digest=sha(freeze)
    assert M.THREADS==4 and all(sha(h/k)==v for k,v in f['program'].items())
    assert sha('inputs/tokenizer.json')==f['tokenizer']and sha(old.lock)==f['previous']
    records,v=windows();assert records==f['records']
    ids=[r['record']for r in records]
    fields=['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256']
    models={}
    for k,a in f['weights'].items():
        assert sha(arm(k))==a['sha256']
        models[k]=load_extension(arm(k))if k=='new'else restore(k)
    started=time.monotonic()
    scratch=h/'cache';scratch.mkdir(exist_ok=True)
    for j in range(0,len(ids),32):
        chunk=ids[j:j+32]
        target={k:scratch/(k+'-'+str(j)+'.csv')for k in models}
        if all(ready(x,chunk,digest)for x in target.values()):continue
        batch={k:[]for k in models}
        for i,ix in enumerate(chunk):
            x=v[i+j:i+j+1,:64];y=v[i+j,1:]
            ref=M.run(x,models['teacher'])[0]
            p=ref.double().log_softmax(-1);a=p.exp();top=ref.argmax(-1)
            for k,weights in models.items():
                z=M.run(x,weights)[0]if k!='teacher'else ref
                q=z.double().log_softmax(-1)
                kl=float((a*(p-q)).sum(-1).mean())
                nll=float(-q.gather(1,y[:,None]).mean())
                assert kl>=0 and math.isfinite(kl+nll)
                pred=z.argmax(-1)
                batch[k].append([ix,kl,nll,int((pred==y).sum()),int((pred==top).sum()),digest])
        for k,rows in batch.items():output(target[k],fields,rows)
        print('Confirmation',j+32,'elapsed',round(time.monotonic()-started,1),flush=True)
    for k in models:
        rows=[]
        for j in range(0,len(ids),32):
            name=scratch/(k+'-'+str(j)+'.csv')
            assert ready(name,ids[j:j+32],digest)
            with name.open(newline='')as f0:rows.extend(list(csv.reader(f0))[1:])
        output(store/(k+'.csv'),fields,rows)
if __name__=='__main__':
    if '--lock'in sys.argv:build()
    if '--run'in sys.argv:run()

