"""Fixed-grid, GPTQ-style error feedback. Uses Cholesky of the inverse
damped second moment. No code from a third-party GPTQ software package.
"""
import torch as t
from grids import Grid
def sequential(W,grid,H,block=128,damp=.01,descending=True,debug=False):
    # W entries may be negative and so may the scale vector (e.g. Q6_K).
    n,k=W.shape
    assert not t.is_grad_enabled()
    assert H.shape==(k,k)and W.shape==grid.z.shape
    H=H.double().clone()
    diag=H.diagonal()
    assert float(diag.mean())>0
    perm=diag.argsort(descending=True)if descending else t.arange(k)
    diag.add_(damp*diag.mean())
    hp=H[perm][:,perm].contiguous()
    inv=t.cholesky_inverse(t.linalg.cholesky(hp))
    U=t.linalg.cholesky(inv,upper=True)
    d=t.float64 if debug else t.float32
    U=U.to(d)
    Z=W[:,perm].to(d).contiguous()
    org=grid.z[:,perm].to(d)
    codes=grid.q[:,perm].to(d)
    step=grid.step[:,perm].to(d)
    z0=org-step*codes
    nonzero=step.ne(0.)
    safe=t.where(nonzero,step,t.ones_like(step))
    chosen=t.empty_like(codes)
    sumsq=0.
    for i in range(0,k,block):
        stop=min(i+block,k)
        tile=Z[:,i:stop].contiguous()
        errors=t.empty_like(tile)
        for j in range(i,stop):
            jj=j-i
            v=tile[:,jj]
            q=((v-z0[:,j])/safe[:,j]).round().clamp_(0.,grid.levels)
            q=t.where(nonzero[:,j],q,codes[:,j])
            target=z0[:,j]+q*step[:,j]
            err=(v-target)/U[j,j]
            tile[:,jj:].addr_(err,U[j,j:stop],alpha=-1.)
            chosen[:,j]=q
            errors[:,jj]=err
        if debug:sumsq+=float(errors.square().sum())
        if stop<k:Z[:,stop:].addmm_(errors,U[i:stop,stop:],alpha=-1.)
    if debug:
        delta=z0+step*chosen-W[:,perm]
        exact=float((delta*(delta@hp)).sum())
        assert abs(sumsq-exact)<1.e-8*max(1.,exact)
    assert t.isfinite(chosen).all()
    return grid.pack(chosen[:,perm.argsort()].to(t.uint8).contiguous())
def test():
    import model as M
    gen=t.Generator().manual_seed(8202)
    for typ in [14,15,6]:
        x=t.randn(512,256,generator=gen)
        W=t.randn(33,256,generator=gen)
        H=x.T@x/512
        grid=Grid(M.Packed.make(typ,W))
        q=sequential(W,grid,H,block=32,debug=True)
        r=sequential(W,grid,H,block=256,debug=True)
        assert t.equal(q.buf,r.buf)
        print(typ,'exact telescoping test and blocking checks passed')
if __name__=='__main__':test()

