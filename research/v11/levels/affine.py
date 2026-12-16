"""Retune the control's Q4_K scales, minima and codes with actual Q8_K operands."""
from model36 import *
from projective import moments
from grids import Grid
from optimize import root,models
import json,time
step=ct.CDLL(str(folder/'meta.so')).metadata
step.argtypes=[I,I,P,P];step.restype=I
def parse(v):
    m,k=v.m,v.k
    b=v.buf.numpy().reshape(-1,144)
    head=t.from_numpy(b[:,:4].copy().view('<f2').astype('float32').reshape(m,k//256,2))
    x=b[:,4:16]
    a,b,c=x[:,:4],x[:,4:8],x[:,8:]
    u=np.hstack((a&63,(c&15)|((a>>6)<<4)))
    v=np.hstack((b&63,(c>>4)|((b>>6)<<4)))
    fields=t.from_numpy(np.stack((u,v),2).reshape(m,k//32,2)).float()
    return head,fields
def repack(v,head,fields):
    assert (fields>=0).all()and (fields<=63).all()and t.equal(fields,fields.round())
    assert t.equal(head,head.half().float())and t.isfinite(head).all()
    s,t0=fields.byte().numpy().reshape(-1,8,2).transpose(2,0,1)
    z=v.buf.numpy().copy().reshape(-1,144)
    z[:,:4]=head.half().numpy().reshape(-1,2).view(np.uint8)
    z[:,4:8]=s[:,:4]|((s[:,4:]>>4)<<6)
    z[:,8:12]=t0[:,:4]|((t0[:,4:]>>4)<<6)
    z[:,12:16]=(s[:,4:]&15)|((t0[:,4:]&15)<<4)
    return M.Packed(14,v.m,v.k,t.from_numpy(z.ravel()))
def update(p,q,x,H,g,domain):
    # Change = (xp-p0) p + (xq-q0) q. Condition on all other coordinates.
    h=H.double();p=p.double();q=q.double();g=g.double()
    u=p@h;v=q@h
    a=(p*u).sum(1);b=(p*v).sum(1);c=(q*v).sum(1)
    l=a*x[:,0]+b*x[:,1]-(p*g).sum(1)
    r=b*x[:,0]+c*x[:,1]-(q*g).sum(1)
    terms=t.stack([a,b,c,l,r,x[:,0],x[:,1]],1).contiguous()
    y=t.empty(len(x),2,dtype=t.float64)
    assert step(len(x),domain,terms.data_ptr(),y.data_ptr())==0
    d=(p*(y[:,:1]-x[:,:1])+q*(y[:,1:]-x[:,1:])).float()
    x.copy_(y.float())
    return d
def refine(base,H,G):
    grid=Grid(base);q=grid.q.float()
    head,fields=parse(base)
    assert t.equal(repack(base,head,fields).buf,base.buf)
    m,k=q.shape
    grad=G.clone()
    for n in [32,256]:
        for i in range(0,k,n):
            r=slice(i,i+n)
            if n==32:
                p=q[:,r]*head[:,i//256,:1]
                b=-head[:,i//256,1:].expand(-1,n)
                x=fields[:,i//n]
            else:
                j=i//32
                p=q[:,r]*fields[:,j:j+8,0].repeat_interleave(32,1)
                b=-fields[:,j:j+8,1].repeat_interleave(32,1)
                x=head[:,i//n]
            d=update(p,b,x,H[r,r],grad[:,r],int(n==256))
            grad.addmm_(d,H[r])
    v=repack(base,head,fields)
    dz=v.dequant()-grid.z
    change=(dz*(2*G+dz@H)).sum(1,dtype=t.float64)
    fail=change>0
    if fail.any():v.buf.view(m,-1)[fail]=base.buf.view(m,-1)[fail]
    return v,dict(drop=float((-change).clamp_min(0.).sum()),rejected=int(fail.sum()))
def main():
    w,stock=setup()
    anchor=load(new_path('Koperand'))
    assert sha(new_path('Koperand'))==json.load(open(data/'train.json'))['arms']['Koperand']['sha256']
    model=anchor.copy();stats={};start=time.monotonic()
    for i,features in blocks(w):
        for name,x in features.items():
            H,grad,bias=moments(w[name],x,kind='k');H=((H+H.T)*.5).contiguous()
            logs=[];v=anchor[name]
            for r in range(2):
                v,info=refine(v,H,grad(v.dequant()))
                z=Grid(v)
                v,f=z.solve(H,grad(z.z),2)
                logs.append(dict(metadata=info,codes=f))
            dz=v.dequant()-anchor[name].dequant()
            check=(dz.double()*(2*grad(anchor[name].dequant()).double()+dz.double()@H.double())).sum(1)
            failed=check>0
            if failed.any():
                v.buf.view(v.m,-1)[failed]=anchor[name].buf.view(v.m,-1)[failed]
            model[name]=v;key=name[:-6]+'bias'
            model[key]=w[key]+bias(v)
            stats[name]=dict(passes=logs,drop=float((-check).clamp_min(0.).sum()),rejected=int(failed.sum()))
        print('Refit',i,'elapsed',round(time.monotonic()-start,2),flush=True)
    p=models/'affine.bin'
    assert M.serialize(model,p)==SIZE and size_of(load(p))==SIZE
    doc=dict(sha256=sha(p),bytes=p.stat().st_size,projection=stats,threads=M.THREADS,source={k:sha(folder/k)for k in ['affine.py','meta.cpp']})
    (root/'affine.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Refit saved',sha(p))
if __name__=='__main__':main()

