"""Freeze a new C4 panel before evaluating a teacher or an encoder."""
from pathlib import Path
import sys,gzip,csv,hashlib,urllib.request,json
import numpy as np

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent
DATA=ROOT/'data'
LOCK=ROOT/'frozen.json'
CORPUS=ROOT/'fresh.gz'
URL='https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00002-of-00008.json.gz'
HASH='4bf6b248b0f910dcde2cdf2118d6369d8208c8f9515ec29ab73e531f380b18e2'
NAMES=['gpt2','qwen3']
SIZES={'gpt2':50257,'qwen3':151936}
COUNT=32
OWN='protocol.txt manifest.py rootgrid.py converse.py weights.py experiment.py results.py selfcheck.py'.split()
OTHER=['norm/'+p for p in ['registry.py','run.py','rank.py','radix.py','normalized.py','palette.py']]+['inverse/verify.py']
PREV=['replication/data/freeze.json','secant/data/followup/freeze.json','confirmation/documents.csv','norm/frozen.json']
sys.path.insert(0,str(LAB/'norm'))
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_text())
def source():
    return {**{'orbit/'+p:sha(ROOT/p)for p in OWN},**{p:sha(LAB/p)for p in OTHER}}
def recorded():
    book=load(LOCK)
    if book['source']!=source():raise ValueError('Source snapshot differs')
    return book
def identity(a):
    return blob(np.asarray(a,dtype='<i4').tobytes())
def windows():
    from tokenizers import Tokenizer
    from registry import panels
    if not CORPUS.exists():
        with urllib.request.urlopen(URL,timeout=145)as res:raw=res.read()
        if blob(raw)!=HASH:raise ValueError('C4 digest')
        CORPUS.write_bytes(raw)
    assert sha(CORPUS)==HASH
    with gzip.open(CORPUS,'rb')as f:docs=f.readlines()
    old=[q for p in PREV[:2]for q in load(LAB/p)['records']]
    used={v['sha256']for v in old}
    seen=[{v['ids_sha256']for v in old},set()]
    with (LAB/PREV[2]).open(newline='')as f:
        for r in csv.DictReader(f):
            used.add(r['text_sha256'])
            for j,k in enumerate(['g','q']):seen[j].add(r[k+'_ids_sha256'])
    assert len(used)==4096
    for j,model in enumerate(NAMES):
        earlier,_=panels(model)
        seen[j].update(identity(row)for row in earlier)
    tok=[Tokenizer.from_file(folder+'/tokenizer.json')for folder in ('inputs','qwen')]
    result=[];sample={k:[]for k in NAMES}
    generators=[np.random.default_rng(410052+j)for j in range(2)]
    for i in np.random.default_rng(410051).permutation(len(docs)):
        doc=json.loads(docs[int(i)])['text']
        key=blob(doc.encode())
        if key in used:continue
        tokens=[t.encode(doc,add_special_tokens=False).ids for t in tok]
        if min(map(len,tokens))<65:continue
        starts=[int(z.integers(0,len(x)-64))for z,x in zip(generators,tokens)]
        ids=[v[j:j+65]for v,j in zip(tokens,starts)]
        digests=list(map(identity,ids))
        if any(v in s for v,s in zip(digests,seen)):continue
        result.append(dict(record=int(i),sha256=key,starts=starts,windows=digests))
        used.add(key)
        for j,k in enumerate(NAMES):
            sample[k].append(ids[j]);seen[j].add(digests[j])
        if len(result)==COUNT:break
    assert len(result)==COUNT
    return result,{k:np.array(x,np.int64)for k,x in sample.items()}

def snapshot():
    from registry import registry
    n=registry()
    assert n==load(LAB/PREV[-1])
    rec,ids=windows()
    book=dict(documents=rec,source=source(),inputs=n['files'],panel=COUNT,seed=410051,
              models=NAMES,corpus=URL,corpus_sha256=HASH,bootstrap=[410061,410062],
              histories={p:sha(LAB/p)for p in PREV})
    return book,ids
if __name__=='__main__':
    assert __debug__ and not LOCK.exists()
    meta,_=snapshot()
    with LOCK.open('x')as f:json.dump(meta,f,allow_nan=False,indent=2);f.write('\n')
    print(sha(LOCK))
