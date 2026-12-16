"""Freeze the preselected four-basis mask codec and the one-basis ablation."""
from quant import *
import time,json

def main():
    assert M.THREADS==1
    target=root/'models';target.mkdir(exist_ok=True)
    report=root/'fit.json'
    source=['patterns.hpp','encode.cpp','bind.cpp','packed.hpp','quant.py','fit_model.py','build.sh']
    arms=dict(field=4,walsh=1)
    w,stock=setup();out={k:stock.copy()for k in arms}
    info=dict(source={v:sha(root/v)for v in source},arms={},fit={})
    started=time.monotonic()
    for i,X in blocks(w):
        for name,x in X.items():
            bias=name[:-6]+'bias'
            info['fit'][name]={}
            for k,roots in arms.items():
                model=out[k];q,b,val=sweep(w[name],x,roots=roots)
                model[name]=q;model[bias]=w[bias]+b
                z=q.buf.view(-1,18)
                assert (z[:,1].int()<(roots*64)).all()
                info['fit'][name][k]=dict(objectives=val,scale=[int(z[:,0].min()),int(z[:,0].max())],
                    choices=t.bincount(z[:,1].long()//64,minlength=4).tolist())
        print('block',i,'seconds',round(time.monotonic()-started,1),flush=True)
    for k,w0 in out.items():
        f=target/(k+'.bin')
        assert size_of(w0)==M.serialize(w0,f)==SIZE
        fresh=read(f)
        assert all(t.equal(w0[n].buf,fresh[n].buf)if n in M.PROJ else t.equal(w0[n],fresh[n])for n in w0)
        v=dict(roots=arms[k],sha256=sha(f),bytes=f.stat().st_size)
        if report.is_file():assert json.loads(report.read_text())['arms'][k]==v
        info['arms'][k]=v
        print(k,v,flush=True)
    if report.exists():assert json.loads(report.read_text())==info
    else:report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
