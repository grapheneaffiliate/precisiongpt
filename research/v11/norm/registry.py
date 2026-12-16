"""Freeze the new estimation panels before computing test probabilities."""
from pathlib import Path
import hashlib,sys,json
root=Path(__file__).resolve().parent
base=root.parent
data=root/'data'
NAMES=('gpt2','qwen3')
SETTINGS={'gpt2':(64,3650,72,50257),'qwen3':(32,2600,7204,151936)}
sources='protocol.txt registry.py run.py stats.py rank.py radix.py optimizer.cpp normalized.py palette.cpp palette.py audit.py check_rank.py validation.py build.sh'.split()
def sha(f):
    if isinstance(f,bytes):return hashlib.sha256(f).hexdigest()
    with Path(f).open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def sha_code():return {s:sha(root/s)for s in sources}
def write(p,record):
    body=json.dumps(record,indent=2,allow_nan=False)+'\n'
    if not p.exists():
        with p.open('x')as f:f.write(body)
    elif p.read_text()!=body:raise ValueError('Different snapshot at '+p.name)
def panels(name):
    import numpy as np
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    count,offset,seed,v=SETTINGS[name]
    path='inputs'if name=='gpt2'else'qwen'
    tok=Tokenizer.from_file(path+'/tokenizer.json')
    text=pq.read_table('inputs/test.parquet')['text'].to_pylist()
    a=tok.encode('\n'.join(text),add_special_tokens=False).ids
    t=np.array(a[:len(a)//65*65],np.int64).reshape(-1,65)
    idx=np.random.default_rng(seed).permutation(len(t))[offset:offset+count]
    assert len(idx)==count and len(set(idx))==count
    picked=t[idx]
    assert picked.min()>=0 and picked.max()<v and np.unique(picked[:,:64],axis=0).shape[0]==count
    return picked,idx
def registry():
    from qwen_fetch import main as get
    get()
    files=['inputs/test.parquet','inputs/model.safetensors','inputs/tokenizer.json',
           'qwen/model.safetensors','qwen/tokenizer.json','qwen/config.json','model.py','qwen_fetch.py']
    samples={}
    for name in NAMES:
        t,idx=panels(name)
        samples[name]=dict(ids=idx.tolist(),tokens=sha(t.astype('<i8').tobytes()),
                           shape=list(t.shape),vocabulary=SETTINGS[name][-1])
    return dict(program=sha_code(),samples=samples,files={s:sha(s)for s in files})
if __name__=='__main__':
    assert __debug__
    f=root/'frozen.json'
    write(f,registry())
    print('Probabilities not computed. Snapshot',sha(f))

