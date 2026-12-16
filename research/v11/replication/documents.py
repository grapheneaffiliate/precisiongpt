"""One prediction window per unseen C4 record. No corpus text in public output."""
from pathlib import Path
import hashlib,sys,json,gzip,urllib.request,time,csv,gc
import numpy as np
import tokenizers
root=Path(__file__).resolve().parent
out=root/'data';out.mkdir(exist_ok=True);lock=out/'freeze.json'
lab=root.parent;eq=lab/'equaltotal';ext=lab/'levels'
corpus=root/'c4.gz'
url='https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00000-of-00008.json.gz'
pinned='1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f'
armnames=['teacher','rows','affine','matrix','six','stock','two','mixed','Koperand']
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def path(k):
    if k in ('stock','teacher'):return Path('runtime/models')/('historical.bin'if k=='stock'else 'teacher.bin')
    return (ext if k in ('affine','matrix','rows','six')else eq)/'models'/(k+'.bin')
def get():
    if not corpus.is_file():
        with urllib.request.urlopen(url,timeout=120)as f:b=f.read()
        assert len(b)==40471190 and hashlib.sha256(b).hexdigest()==pinned
        corpus.write_bytes(b)
    assert sha(corpus)==pinned
def windows():
    get();tok=tokenizers.Tokenizer.from_file('inputs/tokenizer.json')
    with gzip.open(corpus,'rb')as f:docs=f.readlines()
    idx=np.random.default_rng(21752).permutation(len(docs))
    rng=np.random.default_rng(21753)
    records=[];used=set();values=[]
    for i in idx:
        x=json.loads(docs[i])['text']
        digest=hashlib.sha256(x.encode('utf-8')).hexdigest()
        if digest in used:continue
        raw=tok.encode(x,add_special_tokens=False).ids
        if len(raw)<65:continue
        start=int(rng.integers(0,len(raw)-64))
        v=raw[start:start+65]
        values.append(v);used.add(digest)
        records.append(dict(record=int(i),start=start,sha256=digest,ids_sha256=hashlib.sha256(np.array(v,dtype='<i4').tobytes()).hexdigest()))
        if len(records)==512:break
    assert len(records)==len(used)==512
    return records,np.array(values,dtype=np.int64)
def source():
    return {k:sha(root/k)for k in ['protocol.txt','documents.py','analyze.py']}
def prepare():
    assert not lock.exists()
    records,values=windows()
    parents=[p/'data/freeze.json'for p in [eq,ext]]
    arms={}
    for p in parents:arms.update(json.loads(p.read_text())['arms'])
    for key in armnames:
        assert sha(path(key))==arms[key]['sha256']and path(key).stat().st_size==arms[key]['bytes']
    doc=dict(url=url,shard_sha256=pinned,tokenizer=sha('inputs/tokenizer.json'),sources=source(),
        weights={k:arms[k]for k in armnames},parents=[sha(p)for p in parents],threads=4,records=records)
    lock.write_text(json.dumps(doc,indent=2)+'\n')
    print('C4 frozen',sha(lock),len(records),flush=True)
def measure():
    import_state=json.loads(lock.read_text());h=sha(lock)
    assert import_state['sources']==source()and sha('inputs/tokenizer.json')==import_state['tokenizer']
    records,v=windows();assert records==import_state['records']
    ids=[a['record']for a in records]
    sys.path[:0]=[str(ext),str(eq),str(Path.cwd())]
    from rowcodec import t,M,load_extension,load
    from paircodec import loadpairs
    from evaluate import ready,output
    assert M.THREADS==4
    def restore(k):
        p=path(k);assert sha(p)==import_state['weights'][k]['sha256']
        return (load_extension if k in ('rows','affine','matrix','six')else loadpairs if k=='mixed'else load)(p)
    x=t.tensor(v[:,:64]);y=t.tensor(v[:,1:])
    # Retain only 64 windows of reference logits at once. Checkpoint by document batch.
    batches=root/'batches';batches.mkdir(exist_ok=True)
    fields=['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256']
    start=time.monotonic()
    for j in range(0,len(x),64):
        chunk=ids[j:j+64]
        if all(ready(batches/(k+'-'+str(j)+'.csv'),chunk,h)for k in armnames):continue
        teacher=restore('teacher')
        refs=[M.run(u[None],teacher)[0].contiguous()for u in x[j:j+64]]
        del teacher
        for k in armnames:
            fname=batches/(k+'-'+str(j)+'.csv')
            if ready(fname,chunk,h):continue
            w=restore(k)if k!='teacher'else None;rows=[]
            for i,(idx,ref)in enumerate(zip(chunk,refs)):
                z=M.run(x[j+i:j+i+1],w)[0]if w is not None else ref
                p=ref.double().log_softmax(-1)
                q=z.double().log_softmax(-1)if w is not None else p
                kl=float((p.exp()*(p-q)).sum(-1).mean());nll=float(-q.gather(1,y[j+i,:,None]).mean())
                assert kl>=0 and np.isfinite(kl+nll)
                pred=z.argmax(-1)
                rows.append((idx,kl,nll,int((pred==y[j+i]).sum()),int((pred==ref.argmax(-1)).sum()),h))
            output(fname,fields,rows)
            del w
        del refs;gc.collect()
        print('C4 documents',j+len(chunk),'elapsed',round(time.monotonic()-start),flush=True)
    for k in armnames:
        rows=[]
        for j in range(0,len(x),64):
            fname=batches/(k+'-'+str(j)+'.csv')
            assert ready(fname,ids[j:j+64],h)
            with fname.open(newline='')as f:rows.extend(list(csv.reader(f))[1:])
        output(out/(k+'.csv'),fields,rows)
        assert ready(out/(k+'.csv'),ids,h)
if __name__=='__main__':
    if '--freeze'in sys.argv:prepare()
    if '--score'in sys.argv:measure()

