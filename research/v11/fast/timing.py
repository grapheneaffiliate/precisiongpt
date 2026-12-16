"""Native timings. Run only with the VM otherwise idle. Uses no power estimates."""
from pathlib import Path
import sys,csv,json,time,random,subprocess,hashlib,itertools,os
import numpy as np
h=Path(__file__).resolve().parent
base=h.parent/'equaltotal';levels=h.parent/'levels';small=h.parent/'calibrated'
sys.path.insert(0,str(Path.cwd()))
from measure_native import convert,invoke
from measure import host
from artifact import sha
import model as M
suite=['stock','two','mixed','Koperand','affine','six','matrix','rows']
compact=['projected','runtime_codes','slim87']
def schedule(keys):
    rng=random.Random(142524)
    m=len(keys)
    if m==3:
        orders=list(itertools.permutations(keys))
        plan=[]
        for k in range(4):rng.shuffle(orders);plan+=list(orders)
    else:
        assert m==8
        plan=[]
        for i in range(3):
            orig=keys.copy();rng.shuffle(orig)
            shifts=list(range(m));rng.shuffle(shifts)
            plan+=[orig[p:]+orig[:p]for p in shifts]
    assert len(plan)==24
    for j in range(m):
        for k in keys:assert sum(z[j]==k for z in plan)==24//m
    return plan
def model(k):
    if k in ['stock','teacher','projected']:
        return Path('runtime/models')/(('historical'if k=='stock'else k)+'.bin')
    return ((base/'models')if k in ('two','mixed','Koperand','local')else small if k in compact else levels/'models')/(k+'.bin')
def bench(kind):
    assert kind in ('compact','full')and M.THREADS==4
    meta=kind=='compact'
    labels=compact if meta else suite
    scopes=[small/'results']if meta else [base/'data',levels/'data']
    locks=[x/'freeze.json'for x in scopes];arms={}
    for p in locks:arms.update(json.loads(p.read_text())['arms'])
    exe=Path('runtime/bin/PrecisionGPT')if meta else h/'build-linux/PrecisionGPT'
    tok=Path('runtime/tokens.bin')
    for k in labels:
        p=model(k)
        assert sha(p)==arms[k]['sha256']and p.stat().st_size==arms[k]['bytes']
    order=schedule(labels);tokenizer=M.tok()
    start=3350 if meta else 4260
    x,_,ids=M.panels('test',24,start)
    warm,_,warmids=M.panels('validation',3,1560)
    texts=[convert(exe,tok,tokenizer,r)for r in x]
    warmup=[convert(exe,tok,tokenizer,r)for r in warm]
    # Check native BPE on each exact UTF-8 string. The ID-only input is
    # never substituted for the user's normal text interface.
    for row,expected in zip(texts+warmup,list(x)+list(warm)):
        if '\n'in row or '\r'in row:continue
        b=subprocess.run([str(exe),'--tokens',str(tok),'--encode'],input=(row+'\n').encode(),capture_output=True,check=True)
        assert [int(a)for a in b.stdout.split()]==expected.tolist()
    dest=h/'timings'/kind
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'requests.csv').exists():raise FileExistsError('Choose a clean timing directory')
    info=dict(protocol=sha(h/'design.txt'),locks=[sha(f)for f in locks],inputs=sha('inputs/test.parquet'),
        exe=sha(exe),tokens=sha(tok),arms={name:arms[name]for name in labels},order=order,offset=start,
        ids=ids,warmups=warmids,environment=host(),resampling_seed=947702 if meta else 947703,
        scope='AVX2 native CLI. Timer excludes initialization and tokenization. Prefill ends with selection of the first token. Then 31 cached tokens. Times reconstructed at displayed precision.')
    design=dest/'design.json';design.write_text(json.dumps(info,indent=2)+'\n')
    digest=sha(design)
    for i,text in enumerate(warmup):
        for k in labels:invoke(exe,tok,model(k),text)
        print('Warm-up',kind,i+1,flush=True)
    with (dest/'requests.csv').open('x',newline='')as f:
        writer=None
        for j,(idx,text,seq)in enumerate(zip(ids,texts,order,strict=True)):
            for place,k in enumerate(seq):
                v=invoke(exe,tok,model(k),text)
                item=dict(request=j,window_id=idx,order=place,arm=k,**v,design_sha256=digest)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(item));writer.writeheader()
                writer.writerow(item);f.flush()
            print('Timed',kind,j+1,flush=True)
if __name__=='__main__':bench(sys.argv[1])

