"""Prospective lock for one fixed-size GPT-2 test. No model execution."""
from pathlib import Path
import csv,json,sys,hashlib,urllib.request,gzip
root=Path(__file__).resolve().parent
lab=root.parent
corpus=root/'holdout.gz'
url='https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00003-of-00008.json.gz'
digest='082b72c1ec600502df2e4403df6884390c85627ffdf37a5b700397c9a1ac6b8e'
n=256
limits=dict(stock=.95,affine=.95,rows=.95,signed=.95,walsh=1.)
arms=['teacher',*limits,'field']
lock=root/'frozen.json'
tokenizer=Path('inputs/tokenizer.json')
meta=['replication/data/freeze.json','secant/data/followup/freeze.json','confirmation/documents.csv',
      'orbit/frozen.json','confirmation/frozen.json','equaltotal/statistics_paired.py']
own='protocol.txt patterns.hpp bind.cpp encode.cpp packed.hpp build.sh quant.py fit_model.py fit.json registry.py run.py analyze.py checks.py'.split()
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def known():
    old=read(lab/meta[0])['records']+read(lab/meta[1])['records']
    used={x['sha256']for x in old}
    seen={x['ids_sha256']for x in old}
    with (lab/meta[2]).open(newline='')as f:
        for x in csv.DictReader(f):
            used.add(x['text_sha256'])
            seen.add(x['g_ids_sha256'])
    for x in read(lab/meta[3])['documents']:
        used.add(x['sha256'])
        seen.add(x['windows'][0])
    assert len(used)==4128
    return used,seen
def records():
    import numpy as np
    from tokenizers import Tokenizer
    if not corpus.is_file():
        with urllib.request.urlopen(url,timeout=160)as f:b=f.read()
        assert blob(b)==digest
        corpus.write_bytes(b)
    assert sha(corpus)==digest
    with gzip.open(corpus,'rb')as f:docs=f.readlines()
    used,seen=known()
    tok=Tokenizer.from_file(str(tokenizer))
    starts=np.random.default_rng(939701)
    rows=[];ids=[]
    for j in np.random.default_rng(939700).permutation(len(docs)):
        x=json.loads(docs[int(j)])['text']
        key=blob(x.encode())
        if key in used:continue
        ts=tok.encode(x,add_special_tokens=False).ids
        if len(ts)<65:continue
        start=int(starts.integers(0,len(ts)-64))
        window=ts[start:start+65]
        h=blob(np.asarray(window,dtype='<i4').tobytes())
        if h in seen:continue
        used.add(key);seen.add(h);ids.append(window)
        rows.append(dict(record=int(j),text_sha256=key,start=start,ids_sha256=h))
        if len(rows)==n:break
    assert len(rows)==len(ids)==n
    return rows,ids
def model(k):
    if k in ('field','walsh'):return root/'models'/(k+'.bin')
    if k in ('teacher','stock'):return Path('runtime/models')/('teacher.bin'if k=='teacher'else'historical.bin')
    if k=='signed':return lab/'secant/new.bin'
    return lab/'levels/models'/(k+'.bin')
def upstream():
    return {k:sha(k)for k in ('model.py','packed.cpp','evaluate.py','mechanism.py','artifact.py')}
def provenance():
    return {f:sha(lab/f)for f in meta}|{'field/'+k:sha(root/k)for k in own}
def check():
    d=read(lock)
    assert d['source']==provenance()and d['thresholds']==limits and d['arms']==arms
    assert d['url']==url and d['sha256']==digest and d['bootstrap']==[939702,50000]
    assert d['tokenizer']==read(lab/meta[4])['tokenizers']['gpt2']
    rows=d['records']
    used,seen=known()
    assert all(len({r[k]for r in rows})==n==len(rows)for k in ['record','text_sha256','ids_sha256'])
    assert all(r['text_sha256']not in used and r['ids_sha256']not in seen for r in rows)
    for k in arms:
        origin=read(root/'fit.json')['arms'][k]if k in ('field','walsh')else read(lab/meta[4])['gpt2'][k]
        v=d['models'][k]
        assert all(v[t]==origin[t]for t in ('sha256','bytes'))
        if k!='teacher':assert v['bytes']==205805888
    return d
def build():
    assert not lock.exists()
    rows,_=records()
    prior=read(lab/meta[4])
    assert upstream()==prior['engine'] and sha(tokenizer)==prior['tokenizers']['gpt2']
    weights={k:dict(sha256=sha(model(k)),bytes=model(k).stat().st_size)for k in arms}
    d=dict(arms=arms,thresholds=limits,url=url,sha256=digest,source=provenance(),
           engine=upstream(),tokenizer=sha(tokenizer),models=weights,records=rows,bootstrap=[939702,50000])
    lock.write_text(json.dumps(d,indent=2)+'\n')
    print('Locked',sha(lock))
if __name__=='__main__':
    if sys.argv[1:]!=['--check']:build()
    check()
