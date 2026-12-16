"""Use the bundled CLI for the separate follow-up timing study."""
from timing import h,base,small,levels,model,convert,invoke,M,sha,host
from pathlib import Path
import csv,hashlib,json,random,subprocess,sys,tempfile
root=h/'timings/extension'
tok=Path('runtime/tokens.bin')
exe=h/'build-linux/PrecisionGPT'
sec=h.parent/'secant'
def file(k):return sec/'new.bin' if k=='signed'else model(k)
def encode(path,texts):
    raw=[t.encode('utf8')for t in texts]
    inp=b''.join(str(len(s)).encode()+b'\n'+s for s in raw)
    rows=subprocess.check_output([str(path),str(tok)],input=inp).decode().splitlines()
    assert len(rows)==len(raw)
    return [[int(v)for v in row.split()]for row in rows]
def check():
    tokenizer=M.tok()
    with tempfile.TemporaryDirectory()as temp:
        program=Path(temp)/'check'
        subprocess.run(['g++','-O2','-std=c++17',str(h/'multiline.cpp'),'-o',str(program)],check=True)
        parity={}
        for label,split,count,start in [('compact','test',24,3350),('full','test',24,4260),
                                        ('warm','validation',3,1560),('fresh','test',96,4290)]:
            x,_,ids=M.panels(split,count,start)
            texts=[tokenizer.decode(row.tolist())for row in x]
            actual=encode(program,texts)
            good=[i for i,s in enumerate(texts)if s and '\0'not in s and
                  actual[i]==x[i].tolist()==tokenizer.encode(s,add_special_tokens=False).ids]
            parity[label]=dict(total=count,passed=len(good),excluded=[ids[i]for i in range(count)if i not in good])
            if label!='fresh':assert len(good)==count
            if label=='warm':warm=texts;warmids=ids
        assert len(good)>=48
        chosen=good[:48]
        return [texts[j]for j in chosen],[ids[j]for j in chosen],warm,warmids,parity
def run():
    labels=['stock','affine','six','matrix','rows','signed','projected','runtime_codes']
    root.mkdir(exist_ok=True,parents=True)
    assert M.THREADS==4 and not (root/'requests.csv').exists()
    locks=[folder/'freeze.json'for folder in [base/'data',levels/'data',small/'results',sec/'data/followup']]
    obs={}
    for lock in locks[:-1]:obs.update(json.loads(lock.read_text())['arms'])
    obs['signed']=json.loads(locks[-1].read_text())['weights']['new']
    for k in labels:assert obs[k]['sha256']==sha(file(k))and obs[k]['bytes']==file(k).stat().st_size
    texts,ids,warm,warmids,parity=check()
    order=[];rng=random.Random(53602)
    for j in range(6):
        perm=labels.copy();rng.shuffle(perm)
        shifts=list(range(8));rng.shuffle(shifts)
        order.extend([perm[a:]+perm[:a]for a in shifts])
    v=dict(locks=[sha(p)for p in locks],protocol=sha(h/'runtime_extension.txt'),
           code={k:sha(h/k)for k in ('native/bpe.hpp','multiline.cpp','runtime_extension.py','extension_stats.py')},
           exe=sha(exe),tokens=sha(tok),inputs=sha('inputs/test.parquet'),arms={k:obs[k]for k in labels},
           order=order,ids=ids,warmups=warmids,parity=parity,resampling_seed=53603,environment=host())
    design=root/'design.json';design.write_text(json.dumps(v,indent=2)+'\n')
    digest=sha(design)
    print('Design',digest,parity,flush=True)
    for text in warm:
        for k in labels:invoke(exe,tok,file(k),text)
    with (root/'requests.csv').open('x',newline='')as stream:
        writer=None
        for j,(idx,text,seq)in enumerate(zip(ids,texts,order,strict=True)):
            for place,k in enumerate(seq):
                res=invoke(exe,tok,file(k),text)
                row=dict(request=j,window_id=idx,order=place,arm=k,**res,design_sha256=digest)
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n');writer.writeheader()
                writer.writerow(row);stream.flush()
            print('Timing extension',j+1,flush=True)
if __name__=='__main__':
    if '--check'in sys.argv:print(check()[-1])
    else:run()
