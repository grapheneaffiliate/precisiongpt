"""Run from the original mixed-precision replication directory after its build.
This program does not use model-free scores to estimate a new outcome."""
from pathlib import Path
import csv,sys,json,time,hashlib,os,tempfile,platform
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
import model as m
def digest(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    assert __debug__ and m.THREADS==4
    for line in (base/'frozen.sha256').read_text().splitlines():
        h,name=line.split('  ')
        assert h==digest(base/name),name
    files={'inputs/model.safetensors':'248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
           'inputs/tokenizer.json':'8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
           'inputs/test.parquet':'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'}
    assert all(digest(k)==v for k,v in files.items())
    return files
def main():
    files=check()
    e=json.loads((base/'envelope.json').read_text())
    historical=json.loads((base/'data/old_quality.json').read_text())
    names=dict(zip(['support_high','support_mid','support_low'],[r['config']for r in e['global_support']],strict=True))
    names.update(grid=e['table']['winning_map'],law=e['table']['pick_map'],within=e['fixed']['pick_map'],int4='4'*48)
    assert len(names)==len(set(names.values()))==7 and names['support_mid']==e['fixed']['winning_map']
    x,targets,ids=m.panels('test',256,2500)
    assert x.shape==(256,64) and len(set(ids))==256
    seen=set(int(r['window'])for r in csv.DictReader((base/'data/law_wiki.csv').open()))
    assert len(seen)==128 and not set(ids)&seen
    w=m.reference();ps=m.bank(w);start=time.perf_counter()
    def use(s):
        assert len(s)==48 and set(s)<=set('345')
        return {**w,**{n:ps[int(q)][n]for q,n in zip(s,m.PROJ,strict=True)}}
    info={};models={}
    with tempfile.TemporaryDirectory(dir=base)as tmp:
        file=Path(tmp)/'model.bin'
        for name,v in [('reference',w)]+[(a,use(s))for a,s in names.items()]:
            size=m.serialize(v,file)
            assert size==file.stat().st_size
            sha=digest(file)
            if name in historical:
                print(name,size,'same artifact:',sha==historical[name]['sha256'],flush=True)
                assert size==historical[name]['bytes'] and sha==historical[name]['sha256']
            if name not in ('reference','int4'):
                assert size==205663040
                c=names[name]
                hist=[sum(n for digit,n in zip(c,[3,1,4,4]*12)if digit==b)for b in '345']
                assert hist==[15,115,14] and sum(len(set(c[i:i+4]))>1 for i in range(0,48,4))==3
            info[name]=dict(config=names.get(name,'0'*48),bytes=size,sha256=sha)
            if name!='reference':
                fresh=m.deserialize(file)
                assert m.t.equal(m.run(x[:1],v),m.run(x[:1],fresh))
                models[name]=fresh
    details=dict(artifacts=info,data=files,threads=m.THREADS,python=sys.version.split()[0],torch=m.t.__version__,numpy=np.__version__,system=platform.system(),arch=platform.machine(),n=256,length=64,offset=2500,seed=72)
    (base/'artifacts.json').write_text(json.dumps(details,indent=2)+'\n')
    print('Frozen artifacts verified. Starting forward evaluation.',flush=True)
    with (base/'holdout.csv').open('w',newline='')as out:
        wr=csv.writer(out);wr.writerow(['window',*names])
        for j,xrow in enumerate(x):
            r=xrow[None]
            z=m.run(r,w)
            assert z.shape==(1,64,50257)
            lp=z.double().log_softmax(-1);teacher=lp.exp()
            scores=[]
            for name,v in models.items():
                lq=m.run(r,v).double().log_softmax(-1)
                scores.append(float((teacher*(lp-lq)).sum(-1).mean()))
            assert min(scores)>0 and np.isfinite(scores).all()
            wr.writerow([ids[j],*scores]);out.flush()
            if j==0 or j%16==15:print('Windows complete',j+1,'elapsed seconds',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':main()

