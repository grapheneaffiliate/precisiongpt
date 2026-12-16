"""Fold a translation into a preceding LayerNorm or the value bias.
The translation changes rounded operands. The optimal constant cancels the mean residual.
"""
from tune import *
def find_origin(x):
    # Compare the true centered activation errors, separately on each 256-column group.
    # The held-out quality evaluation does not use this data.
    means=x.double().mean(0).float()
    alternatives=[t.zeros_like(means),means,means*.5]
    losses=[]
    for c in alternatives:
        err=rounded(x-c)-x
        var=err.var(dim=0,unbiased=False)
        losses.append(var.reshape(-1,256).sum(1))
    ix=t.stack(losses).argmin(0).repeat_interleave(256)
    c=t.stack(alternatives).gather(0,ix[None]).flatten()
    return c,ix[::256].tolist()
def adjust(W,base,x,c,ridge=.12,passes=4):
    u=rounded(x-c)
    xbar=x.double().mean(0);ubar=u.double().mean(0)
    X=x-xbar.float();U=u-ubar.float()
    grid=Grid(base);n=len(x)
    diag=X.square().mean(0)
    H=(U.T@U)/n
    H.diagonal().add_(diag*ridge)
    G=(grid.z-W)@H+W@(((U-X).T@U)/n)
    z,r=grid.solve(H,G,passes)
    offset=(W.double()@xbar-z.dequant().double()@ubar).float()
    r['scale_change']=float(u.abs().view(n,-1,256).amax(-1).square().mean()/x.abs().view(n,-1,256).amax(-1).square().mean())
    return z,offset,r
def fold(w,k,i,c):
    if k.endswith('c_attn.weight'):key=f'h.{i}.ln_1.bias'
    elif k.endswith('c_fc.weight'):key=f'h.{i}.ln_2.bias'
    elif k.endswith('attn.c_proj.weight'):
        key=f'h.{i}.attn.c_attn.bias'
        c=t.cat([t.zeros_like(c),t.zeros_like(c),c])
    else:raise KeyError(k)
    w[key]=w[key]-c
def main():
    s=time.monotonic()
    w=original('teacher')
    b=original('projected')
    v=model('runtime_codes')
    x,_,ix=M.panels('validation',128,512)
    assert ix==json.load(open(out/'fit_log.json'))['calibration_ids']
    h=M.start(x,w)
    report={};check=0.
    for i in range(12):
        features={}
        def collect(k,x):features[k]=x
        hidden=M.block(h,w,i,observer=collect)
        exact=w.copy()
        for name,xt in features.items():
            if name.endswith('mlp.c_proj.weight'):continue
            X=xt.flatten(0,-2).contiguous()
            c,selections=find_origin(X)
            if not any(selections):continue
            bias=name[:-6]+'bias'
            W=w[name]
            q,db,record=adjust(W,b[name],X,c)
            record['origin']=selections;report[name]=record
            v[name]=q;v[bias]=w[bias]+db
            fold(v,name,i,c)
            exact[bias]=w[bias]+W@c
            fold(exact,name,i,c)
        # FP32 sanity check. The unquantized operation should be unchanged up to floating arithmetic.
        err=M.block(h[:1],exact,i)-M.block(h[:1],w,i)
        check=max(check,float(err.norm()/hidden[:1].norm()))
        h=hidden
        print(i,'changed',len(report),'err',check,'elapsed',round(time.monotonic()-s,2),flush=True)
    assert check<3e-5
    path=out/'translated.bin';n=save(v,path)
    assert n==size_of(b)
    (out/'translated.json').write_text(json.dumps(dict(model=sha(path),projection=report,check=check),indent=2)+'\n')
    val(['translated'])
if __name__=='__main__':main()

