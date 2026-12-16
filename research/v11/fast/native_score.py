"""Run each distributed binary against its own full-precision teacher."""
from pathlib import Path
import json,sys,csv,time,os
from timing import model,h,M,sha
from native_panel import infer
from evaluate import output,ready
import torch as t
import hashlib
def test(platform,scope):
    assert platform in ['linux','wine']and scope in ['full','compact']
    q=scope=='compact'
    wine=platform=='wine'
    cli=h/('build-windows/PrecisionGPT.exe'if wine else 'build-linux/PrecisionGPT')
    dest=h/'checks'
    dest.mkdir(exist_ok=True)
    label=platform+'-'+scope
    controls=['projected','runtime_codes','slim87']if q else ['stock','mixed','affine','six','matrix','rows']
    sources=['calibrated/results']if q else ['equaltotal/data','levels/data']
    dig={}
    for sub in sources:
        dig.update(json.loads((h.parent/sub/'freeze.json').read_text())['arms'])
    x,y,ids=M.panels('test',256,3000 if q else 4000)
    assert t.get_num_threads()==4
    ts=t.as_tensor(x,dtype=t.int32)
    doc=dict(platform=platform,scope=scope,exe=sha(cli),tokenizer=sha('runtime/tokens.bin'),
             parquet=sha('inputs/test.parquet'),windows=ids,protocol=sha(h/'validation.txt'),program=sha(Path(__file__)),
             id_digest=hashlib.sha256(ts.numpy().tobytes()).hexdigest(),models={})
    for key in ['teacher']+controls:
        assert sha(model(key))==dig[key]['sha256']
        doc['models'][key]=dig[key]['sha256']
    f=dest/(label+'.json'); encoded=json.dumps(doc,indent=2)+'\n'
    if f.exists():assert f.read_text()==encoded
    else:f.write_text(encoded)
    lock=sha(f)
    z=None
    tic=time.monotonic()
    for key in controls:
        destfile=dest/(label+'-'+key+'.csv')
        if ready(destfile,ids,lock):continue
        if z is None:z=infer(cli,wine,model('teacher'),x)
        w=infer(cli,wine,model(key),x)
        metric=M.kl(z,w)
        assert w.shape==z.shape==(256,50257)and bool(t.isfinite(metric).all())
        data=[]
        for j,i in enumerate(ids):
            digest=lambda obs:hashlib.sha256(obs[j].numpy().tobytes()).hexdigest()
            data.append([i,float(metric[j]),int(w[j].argmax()==z[j].argmax()),int(w[j].argmax()==y[j,-1]),
                         digest(z),digest(w),lock])
        output(destfile,['window_id','KL_nats','agree','correct','teacher_sha256','logits_sha256','freeze_sha256'],data)
        print(platform,scope,key,float(metric.mean()),round(time.monotonic()-tic),flush=True)
if __name__=='__main__':
    for arm in sys.argv[2:]or ['full','compact']:test(sys.argv[1],arm)

