"""Compare the shipped CLI, the previous build and the CPU calibration path.

From engine/ in a fresh run. For Windows on Linux, pass 'windows' after
setting WINELOADER to wine64 and arranging a disposable Wine environment.
The previous build is optional and only used for a second numerical check.
"""
from pathlib import Path
import hashlib,json,sys,os,gc
from timing import model,h
sys.path.insert(0,str(h.parent/'levels'))
from native_panel import infer
from rowcodec import load_extension,M,t,sha,load
from paircodec import loadpairs

def test(os_name,keys):
    assert os_name in ('linux','windows')and M.THREADS==4
    wine=os_name=='windows'
    fname='PrecisionGPT.exe'if wine else 'PrecisionGPT'
    cli=h/('build-'+os_name)/fname
    prior=Path('runtime/bin')/fname
    x,y,ids=M.panels('validation',8,1900)
    outdir=h/'checks'
    outdir.mkdir(exist_ok=True)
    out=dict(kernel=sha(cli),tokens=sha('runtime/tokens.bin'),platform=('Wine / Linux'if wine else 'Linux x86-64'),
             windows=ids,labels='last logit vector after 63 prefill IDs and one cached ID',comparison={})
    digests={}
    for f in ['equaltotal/data','levels/data','calibrated/results']:
        p=h.parent/f/'freeze.json'
        if p.exists():digests.update(json.loads(p.read_text())['arms'])
    for name in keys:
        path=model(name)
        wsha=sha(path)
        assert wsha==digests[name]['sha256']
        if name=='mixed':w=loadpairs(path)
        elif name in ('rows','six','matrix'):w=load_extension(path)
        else:w=load(path)
        want=[]
        for row in x:
            cache=[None]*12
            M.run(row[None,:-1],w,slice(-1,None),cache)
            want.append(M.run(row[None,-1:],w,slice(-1,None),cache).flatten())
        del w
        z=t.stack(want)
        observed=infer(cli,wine,path,x)
        assert observed.shape==z.shape==(len(x),50257)
        one=dict(weights=wsha,max_abs_logit_error=float((observed-z).abs().max()),
                 mean_kl=float(M.kl(z,observed).mean()),
                 top1_matches=int((observed.argmax(-1)==z.argmax(-1)).sum()),
                 observed_digest=hashlib.sha256(observed.numpy().tobytes()).hexdigest())
        if prior.exists()and name in ('stock','runtime_codes','slim87'):
            old=infer(prior,wine,path,x)
            one.update(previous=sha(prior),same_as_previous=t.equal(old,observed),
                       max_abs_logit_previous=float((old-observed).abs().max()),
                       top1_matches_previous=int((old.argmax(-1)==observed.argmax(-1)).sum()),
                       mean_kl_previous=float(M.kl(old,observed).mean()))
        out['comparison'][name]=one
        print(os_name,name,one,flush=True)
        gc.collect()
    (outdir/(os_name+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    assert all(v['top1_matches']==len(x)and v['mean_kl']<1e-4 for v in out['comparison'].values())
if __name__=='__main__':
    test(sys.argv[1],sys.argv[2:]or ['stock','runtime_codes','slim87','mixed','six','affine','matrix','rows'])

