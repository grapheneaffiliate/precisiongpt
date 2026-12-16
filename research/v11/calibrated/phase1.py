"""Paired calibration of existing packed GPT-2 rows. Fixed file format, no new inference operators.
Run from the matching PrecisionGPT research source after its original artifact build.
"""
from pathlib import Path
import sys,os,time,json,hashlib
sys.path.insert(0,str(Path.cwd()))
from grids import Grid
import model as M,torch as t,numpy as np,torch.nn.functional as F
from artifact import load,save,sha,size_of
from heads import TiedTable
from mechanism import rounded
out=Path(__file__).resolve().parent
src=Path('runtime/models')
def original(k='projected'):
    path=src/(k+'.bin')
    assert sha(path)==json.load(open('results/frozen.json'))['arms'][k]['sha256']
    return load(path)
def column_stats(W,base,x,ridge=.12,passes=4):
    # x = teacher feature matrix, u = the real Q8_K operand used by both kernel formats.
    x=x.flatten(0,-2).contiguous()
    u=rounded(x)
    xbar=x.double().mean(0);ubar=u.double().mean(0)
    X=x-xbar.float();U=u-ubar.float()
    grid=Grid(base);z=grid.z
    # Mean errors are held in the original FP32 bias. Refitting it is free.
    def offset(Q):return (W.double()@xbar-Q.double()@ubar).float()
    bu=offset(z)
    n=len(x)
    H=(X.T@X)/n
    diag=H.diag().clone()
    H.diagonal().add_(diag*ridge)
    # Control: uncentered full-input block quantization with same steps and passes.
    raw=H+t.outer(xbar.float(),xbar.float())
    qc,info=grid.solve(raw,(z-W)@raw,passes)
    # Control: eliminate the bias, using original x and float activation proxy.
    q,finfo=grid.solve(H,(z-W)@H,passes)
    # Correct: H and the gradient both use the actual packed activation operand.
    H=(U.T@U)/n
    H.diagonal().add_(diag*ridge)
    G=(z-W)@H+W@(((U-X).T@U)/n)
    qr,rinfo=grid.solve(H,G,passes)
    return dict(bias=(base,bu),cd=(qc,None),centered=(q,offset(q.dequant())),runtime=(qr,offset(qr.dequant()))),dict(cd=info,centered=finfo,runtime=rinfo)
def build(target='projected',n=128,offset=512):
    st=time.monotonic();w=original('teacher');m=original(target)
    ids,_,ix=M.panels('validation',n,offset)
    print('Fit',n,'validation windows',offset,flush=True)
    h=M.start(ids,w)
    models={s:m.copy()for s in ['bias','cd','centered','runtime']}
    report={}
    for i in range(12):
        log={}
        def capture(k,v):log[k]=v
        h=M.block(h,w,i,observer=capture)
        assert len(log)==4
        for name,feature in log.items():
            changed,r=column_stats(w[name],m[name],feature)
            bias=name[:-6]+'bias'
            report[name]=r
            for key,(q,update) in changed.items():
                models[key][name]=q
                if update is not None:models[key][bias]=m[bias]+update
        print('finished block',i,'seconds',round(time.monotonic()-st,1),flush=True)
    hidden=F.layer_norm(h,(768,),w['ln_f.weight'],w['ln_f.bias'],1e-5).reshape(-1,768)
    np.save(out/'head_features.npy',hidden.numpy())
    desc=dict(calibration_ids=ix,offset=offset,main=target,ridge=.12,steps=4,models={},training=report)
    for k,weights in models.items():
        path=out/(k+'.bin');b=save(weights,path);assert b==size_of(m)
        assert t.equal(M.run(ids[:1],weights),M.run(ids[:1],load(path)))
        desc['models'][k]=dict(bytes=b,sha256=sha(path))
    (out/'fit_log.json').write_text(json.dumps(desc,indent=2)+'\n')
    print('Body checks passed',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':build()

