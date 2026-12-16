"""Route each output channel to one of two already fitted codecs.
Training uses only the teacher's validation features. No labels at inference.
"""
from rowcodec import *
from optimize import root,models
import json,time
def cost(z,W,x,offset):
    X=x.reshape(-1,x.shape[-1]).contiguous()
    U=W@X.T
    # Stream the student packed dot instead of dequantizing its activation.
    dev=z(X)+offset[None]-U.T
    mse=dev.square().double().mean(0)
    variance=X.var(0,correction=0)
    ridge=.12*((z.dequant()-W).double().square()@variance.double())
    return mse+ridge,mse
def main():
    w,stock=setup()
    U=load36(models/'six.bin');V=load(models/'affine.bin')
    assert sha(models/'six.bin')==json.load(open(root/'trained.json'))['arms']['six']['sha256']
    assert sha(models/'affine.bin')==json.load(open(root/'affine.json'))['sha256']
    arms={'rows':U.copy(),'matrix':U.copy()}
    summary={};start=time.monotonic()
    for i,X in blocks(w):
        for k,x in X.items():
            f=k[:-6]+'bias'
            W=w[k];a=U[k];b=V[k]
            cost_a,ma=cost(a,W,x,U[f]-w[f])
            cost_b,mb=cost(b,W,x,V[f]-w[f])
            ok=t.from_numpy(applicable(b.buf.numpy().reshape(b.m,-1)))
            mask=(cost_b<cost_a)&ok
            unit=combine(a,b,mask)
            small=x[:1].contiguous()
            assert t.equal(unit(small),t.where(mask,b(small),a(small)))
            arms['rows'][k]=unit
            arms['rows'][f]=t.where(mask,V[f],U[f])
            better=bool(cost_b.sum()<cost_a.sum())
            if better:
                arms['matrix'][k]=V[k];arms['matrix'][f]=V[f]
            cm=t.where(mask,cost_b,cost_a)
            assert t.equal(cm,t.where(ok,t.minimum(cost_a,cost_b),cost_a))
            summary[k]=dict(k_rows=int(mask.sum()),level_rows=int((~mask).sum()),
                unencodable=int((~ok).sum()),blocked=int((~ok&(cost_b<cost_a)).sum()),
                matrix_codec='K' if better else 'six',
                total=dict(six=float(cost_a.sum()),affine=float(cost_b.sum()),rows=float(cm.sum()),
                           matrix=float(min(cost_a.sum(),cost_b.sum()))),
                residual=dict(six=float(ma.sum()),affine=float(mb.sum()),rows=float(t.where(mask,mb,ma).sum())),
                parent_bytes_equal=a.buf.numel()==b.buf.numel())
        print('Row assignment',i,'elapsed',round(time.monotonic()-start,2),flush=True)
    files={}
    for key,w0 in arms.items():
        p=models/(key+'.bin')
        assert size_of(w0)==M.serialize(w0,p)==SIZE
        z=load_extension(p)
        assert all(t.equal(w0[k].buf,z[k].buf)if k in M.PROJ else t.equal(w0[k],z[k])for k in z)
        files[key]=dict(sha256=sha(p),bytes=p.stat().st_size)
    doc=dict(projection=summary,arms=files,threads=M.THREADS,source={k:sha(folder/k)for k in ['choose_rows.py','rowcodec.py','row_plan.txt']})
    (root/'selection.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Saved',files,flush=True)
if __name__=='__main__':main()

