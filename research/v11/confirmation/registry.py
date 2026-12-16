"""Commitment to a prospective two-architecture comparison. No model predictions here."""
from pathlib import Path
import csv,gzip,hashlib,json,urllib.request,sys
root=Path(__file__).resolve().parent
lab=root.parent
lock=root/'frozen.json'
corpus=root/'holdout.gz'
url='https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00001-of-00008.json.gz'
digest='db4c23d7a336032de37dfe2f3ed39653c8afd94004d4e8d9c73c03222299292c'
counts={'gpt2':3072,'qwen3':1024}
primary=['affine','six','matrix']
shared=['teacher','stock',*primary,'rows']
arms={'gpt2':shared+['signed'],'qwen3':shared}
names={'gpt2':'inputs/tokenizer.json','qwen3':'qwen/tokenizer.json'}
files={'wiki4':'second/data/freeze.json','first':'replication/data/freeze.json','follow':'secant/data/followup/freeze.json'}
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def designs():return {k:sha(root/k)for k in ['protocol.txt','registry.py','run.py','analyze.py']}
def table():
    with (root/'documents.csv').open(newline='')as f:return list(csv.DictReader(f))
def records():
    import numpy as np
    from tokenizers import Tokenizer
    if not corpus.is_file():
        with urllib.request.urlopen(url,timeout=160) as f:b=f.read()
        assert hashlib.sha256(b).hexdigest()==digest
        corpus.write_bytes(b)
    assert sha(corpus)==digest
    with gzip.open(corpus,'rb')as f:docs=f.readlines()
    prior=read(lab/files['first'])['records']+read(lab/files['follow'])['records']
    used={k['sha256']for k in prior};assert len(used)==1024
    previous=[{k['ids_sha256']for k in prior},set()]
    tok=[Tokenizer.from_file(names[k])for k in counts]
    rng=[np.random.default_rng(i) for i in [914002,914003]]
    rows=[];panels={k:[]for k in counts}
    for i in np.random.default_rng(914001).permutation(len(docs)):
        text=json.loads(docs[i])['text']
        d=hashlib.sha256(text.encode()).hexdigest()
        if d in used:continue
        ids=[v.encode(text,add_special_tokens=False).ids for v in tok]
        if min(map(len,ids))<65:continue
        starts=[int(g.integers(0,len(v)-64))for g,v in zip(rng,ids)]
        win=[v[s:s+65] for s,v in zip(starts,ids)]
        dig=[hashlib.sha256(np.array(v,dtype='<i4').tobytes()).hexdigest()for v in win]
        if any(b in e for b,e in zip(dig,previous)):continue
        used.add(d)
        for j,k in enumerate(counts):
            previous[j].add(dig[j])
            if len(panels[k])<counts[k]:panels[k].append(win[j])
        rows.append(dict(record=str(i),text_sha256=d,g_start=str(starts[0]),g_ids_sha256=dig[0],
                        q_start=str(starts[1]),q_ids_sha256=dig[1]))
        if len(rows)==max(counts.values()):break
    assert len(rows)==max(counts.values()) and all(len(panels[k])==counts[k]for k in counts)
    return rows,panels
def gpath(k):
    if k=='signed':return lab/'secant/new.bin'
    if k in ('teacher','stock'):return Path('runtime/models')/('teacher.bin'if k=='teacher'else'historical.bin')
    return lab/'levels/models'/(k+'.bin')
def source():
    return {k:sha(k)for k in ['model.py','packed.cpp','evaluate.py','mechanism.py','artifact.py']}
def build():
    assert not lock.exists()
    study={k:read(lab/v)for k,v in files.items()}
    a=study['follow']['weights'];q=study['wiki4']
    g={k:a['new'if k=='signed'else k]for k in arms['gpt2']}
    for k,f in g.items():
        assert f['sha256']==sha(gpath(k))and f['bytes']==gpath(k).stat().st_size
        if k!='teacher':assert f['bytes']==205805888
    assert sha(names['gpt2'])==study['follow']['tokenizer']
    assert sha(names['qwen3'])==q['inputs'][names['qwen3']]
    qt={k:q['arms'][k]for k in shared[1:]}
    prefix=lab/'second/payloads'
    for k,m in qt.items():
        h=hashlib.sha256()
        for i in range(28):h.update((prefix/('%02d-%s.bin'%(i,k))).read_bytes())
        assert h.hexdigest()==m['sha256'] and m['total_bytes']==870357760
    assert sha(prefix/'common.f32')==q['common']['sha256']
    samples,_=records()
    f=root/'documents.csv'
    with f.open('w',newline='')as out:
        w=csv.DictWriter(out,fieldnames=list(samples[0]),lineterminator='\n')
        w.writeheader();w.writerows(samples)
    assert table()==samples
    meta=dict(stats_code=sha(lab/'equaltotal/statistics_paired.py'),corpus_url=url,corpus_sha256=digest,tokenizers={k:sha(v)for k,v in names.items()},
              documents=sha(f),counts=counts,models=arms,primary=primary,source=designs(),engine=source(),
              parents={k:sha(lab/v)for k,v in files.items()},gpt2=g,qwen3=qt,common=q['common'],
              qwen3_teacher=q['inputs']['qwen/model.safetensors'],bootstrap=[914004,914005],draws=50000)
    lock.write_text(json.dumps(meta,indent=2)+'\n')
    print('Locked',sha(lock),flush=True)
def verify():
    m=read(lock)
    assert m['models']==arms and m['counts']==counts and m['primary']==primary
    assert m['source']==designs()and sha(root/'documents.csv')==m['documents']
    assert m['parents']=={k:sha(lab/v)for k,v in files.items()}
    assert m['corpus_sha256']==digest
    rows=table()
    for k in ['record','text_sha256','g_ids_sha256','q_ids_sha256']:
        assert len(set(r[k]for r in rows))==len(rows)==max(counts.values())
    old=read(lab/files['first'])['records']+read(lab/files['follow'])['records']
    assert not {v['text_sha256']for v in rows}.intersection(v['sha256']for v in old)
    assert not {v['g_ids_sha256']for v in rows}.intersection(v['ids_sha256']for v in old)
    return m
if __name__=='__main__':
    if sys.argv[1:]!=['--check']:build()
    verify()

