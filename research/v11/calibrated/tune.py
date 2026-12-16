"""Hold the original 48 body format choices fixed. Score only validation windows for development."""
from phase1 import *
def model(name):
    if name in ('projected','compact','teacher','coord','matched'):return original(name)
    else:return load(out/(name+'.bin'))
def val(targets,n=24,off=1300,full=True,outname='tuning'):
    st=time.monotonic()
    x,truth,ix=M.panels('validation',n,off)
    assert len(set(ix))==n
    picked=slice(None)if full else slice(7,None,8)
    teacher=original('teacher')
    z=[M.run(row[None],teacher,picked).double().log_softmax(-1) for row in x]
    p=[e.exp()for e in z]
    records={};label=f'{outname}.json'
    f=out/label
    if f.exists():
        doc=json.loads(f.read_text())
        assert doc['windows']==ix and doc['full']==full
        records=doc['scores']
    for name in targets:
        file=src/(name+'.bin')if name in ('projected','teacher','coord','matched','compact')else out/(name+'.bin')
        v=model(name)
        sha256=sha(file)
        if name in records and records[name]['sha256']==sha256:continue
        vals=[];nll=[]
        for i,row in enumerate(x):
            new=M.run(row[None],v,picked).double().log_softmax(-1)
            vals.append(float((p[i]*(z[i]-new)).sum(-1).mean()))
            nll.append(float(-new[0].gather(1,truth[i,picked,None]).mean()))
        obj=dict(mean=float(np.mean(vals)),kl=vals,nll=nll,ppl=float(np.exp(np.mean(nll))),size=size_of(v),sha256=sha256)
        records[name]=obj
        print(name,'val KL %.7f'%obj['mean'],'ppl %.3f'%obj['ppl'],'bytes',obj['size'],'elapsed s',round(time.monotonic()-st),flush=True)
        f.write_text(json.dumps(dict(windows=ix,full=full,scores=records),indent=2)+'\n')
        del v
    return records
if __name__=='__main__':val(sys.argv[1:] or ['projected','bias','cd','centered','runtime'])

