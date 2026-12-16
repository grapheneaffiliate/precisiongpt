"""Calculate a finite-menu optimum for the rounded full quadratic, with interactions.
Includes no nats-per-token prediction. The output is evaluated by the real forward path later.
"""
from paircodec import *
from train import cache,data,setup,blocks,sha,SIZE,new_path,load

import hashlib,json,time,math,os
sources=['propose.cpp','solve_pairs.cpp','factor.inc','pairkern.hpp','paircodec.py','allocate.py','projective.py']
def codebook():
    return {k:sha(here/k)for k in sources}
def robust_solve(A,B,delta,key):
    opt,solo,logs,vals=run_solver(A,B,delta)
    for limit in [2_000_000,10_000_000]:
        ix=logs[:,5].nonzero().flatten().tolist()
        if not ix:break
        print('Retrying',key,'rows',ix,'limit',limit,flush=True)
        np.savez(here/'retry.npz',A=A.numpy(),B=B[ix].numpy(),delta=delta[:,ix].numpy(),ix=ix)
        o,g,r,c=run_solver(A,B[ix].contiguous(),delta[:,ix].contiguous(),limit=limit)
        opt[ix]=o;solo[ix]=g;logs[ix]=r
        for j,h in enumerate(ix):vals[h]=c[j]
    if logs[:,5].any():raise RuntimeError('Unresolved rows in '+key)
    return opt,solo,logs,vals
proposals=ct.CDLL(str(here/'propose.so'))
proposal=proposals.propose
proposal.argtypes=[I]*3+[P]*7;proposal.restype=I
compute=ct.CDLL(str(here/'solve_pairs.so')).solve_exact
compute.argtypes=[I]*3+[ct.c_int64]+[P]*7;compute.restype=I
def bank(H,G,Z):
    m,k=Z.shape
    # Conditional optimum of the 32-dimensional block in the absence of integer restrictions.
    HH=H.reshape(k//32,32,k//32,32).diagonal(dim1=0,dim2=2).permute(2,0,1).double().contiguous()
    grad=G.reshape(m,k//32,32).permute(1,2,0).double().contiguous()
    diff=t.linalg.solve(HH,grad)
    target=Z-diff.permute(2,0,1).reshape(m,k).float()
    sc=t.empty((2,m,k//32));q=t.empty((2,m,k),dtype=t.int8);qs=t.empty((2,m,k//64),dtype=t.int32)
    v=[H,G,Z,target, q,sc,qs]
    assert all(x.is_contiguous()for x in v)
    ret=proposal(m,k,M.THREADS,*(x.data_ptr()for x in v))
    assert not ret and (qs>0).all(),ret
    delta=((q.double()*sc.double().repeat_interleave(32,-1))-Z.double()[None])*2**24
    assert float(delta.abs().max())<=2**29 and t.equal(delta.round(),delta)
    return q,sc,delta.to(t.int32).contiguous(),dict(calls=qs.numel(),visits=int(qs.long().sum()),most=int(qs.max()))
def discretize(H,G,delta):
    # H*=round(H * 2^r), g*=round(G * 2^(r+24)).
    # The actual error change associated with the integer surrogate divides by 2^(r+48).
    assert t.equal(H,H.T)and float(H.abs().max())>0
    e=26-math.ceil(math.log2(float(H.abs().max())))
    Hs=H.double()*2.**e
    gs=G.double()*2.**(e+24)
    assert float(Hs.abs().max())<=2**26 and float(gs.abs().max())<=2**61
    return Hs.round().int().contiguous(),gs.round().long().contiguous(),e
def unpair(x):
    a,b=map(int,x)
    return a+(b-(1<<64) if b>>63 else b)*(1<<64)
def run_solver(A,B,delta,limit=200000):
    m,k=B.shape
    assert A.shape==(k,k) and delta.shape==(2,m,k)
    assert A.dtype==t.int32 and delta.dtype==t.int32 and B.dtype==t.int64
    opt=t.empty((m,k//64),dtype=t.uint8);greedy=t.empty_like(opt)
    logs=t.empty((m,8),dtype=t.int64)
    costs=t.empty((m,6),dtype=t.int64)
    args=[A,B,delta,opt,greedy,logs,costs]
    assert all(v.is_contiguous()for v in args)
    fail=compute(m,k,M.THREADS,limit,*(v.data_ptr()for v in args))
    assert fail>=0,fail
    vals=[[unpair(z) for z in row]for row in costs.numpy().view(np.uint64).reshape(m,3,2)]
    assert ((opt<=2)&(greedy<=2)).all()
    assert all(a<=min(b,0) and c<=0 for a,b,c in vals)
    if fail:
        print('unresolved',fail,'maximum nodes',int(logs[:,0].max()),'max unfixed',int(logs[:,3].max()),flush=True)
    return opt,greedy,logs,vals
def choose(grid,q,sc,opt):
    m,k=grid.q.shape
    cq=(grid.q.to(t.int8)-8).view(m,k//64,2,32).clone()
    cs=grid.scales.view(m,k//64,2).clone()
    for j in range(2):
        idx=(opt==j+1)
        cq[idx]=q[j].view(m,k//64,2,32)[idx]
        cs[idx]=sc[j].view(m,k//64,2)[idx]
    packed=PairWeight(m,k,t.from_numpy(encode(cq.numpy(),cs.numpy(),opt.numpy())))
    assert t.equal(packed.dequant(),(cq.float()*cs[:,:,:,None]).reshape(m,k))
    return packed
def direct(H,G,d):
    d=d.double()
    return ((d@H.double()+2*G.double())*d).sum(dim=1)
def integer_rows(A,B,delta,opt):
    # A separate calculation via factored quadratic. Each 64-term integer dot is exact.
    k=A.shape[0];v=np.zeros_like(B.numpy())
    for i in range(2):
        v+=(delta[i]*(opt==i+1).int().repeat_interleave(64,dim=1)).numpy()
    Q=A.numpy().astype(np.int64)
    totals=[]
    for r,x in enumerate(v):
        dot=np.einsum('ijl,jl->ij',Q.reshape(k,-1,64),x.reshape(-1,64),optimize=False)
        x2=dot.reshape(k,-1)
        totals.append(sum(int(x[j])*(sum(map(int,x2[j]))+2*int(B[r,j]))for j in range(k)if x[j]))
    return totals
def build_part(W,ref,x,key):
    grid=SmallGrid(ref);Z=grid.z;m,k=Z.shape
    H,grad,db=moments(W,x)
    # Make the symmetric input to the discrete model explicit.
    H=((H+H.T)*.5).contiguous()
    G=grad(Z).contiguous()
    q,sc,delta,detail=bank(H,G,Z)
    A,B,p=discretize(H,G,delta)
    start=time.monotonic()
    # Optional restart file. Key includes the actual coefficients and all source hashes.
    path=None
    state=hashlib.sha256(json.dumps(codebook(),sort_keys=True).encode())
    for z in [A,B,delta]:state.update(memoryview(z.numpy()))
    if os.getenv('ALLOC_CACHE'):
        path=Path(os.environ['ALLOC_CACHE'])/(key+'-'+state.hexdigest()+'.npz')
        path.parent.mkdir(exist_ok=True,parents=True)
    if path and path.exists():
        with np.load(path,allow_pickle=False)as ar:
            exact,solo,logs=map(lambda n:t.from_numpy(ar[n]),['exact','solo','logs'])
            vals=json.loads(str(ar['vals']))
    else:
        exact,solo,logs,vals=robust_solve(A,B,delta,key)
        if path:
            temp=path.with_suffix('.tmp.npz')
            np.savez(temp,exact=exact.numpy(),solo=solo.numpy(),logs=logs.numpy(),vals=json.dumps(vals))
            temp.replace(path)
    assert not logs[:,5].any(),key
    solve_seconds=time.monotonic()-start
    digest=hashlib.sha256()
    for u in [A,B,delta]:digest.update(memoryview(u.numpy()))
    item=dict(shape=[m,k],scale_exponent=p,number_of_pairs=m*k//64,integer_sha256=digest.hexdigest(),
             multiplier_scan=detail,search_nodes=int(logs[:,0].sum()),largest_search=int(logs[:,0].max()),
             root_solved=int((logs[:,3]==0).sum()),root_free=int(logs[:,3].sum()),maximum_free=int(logs[:,3].max()),
             factor_tries=int(logs[:,6].sum()),factor_passes=int(logs[:,7].sum()),unresolved=int(logs[:,5].sum()),changes_vs_local=int((exact!=solo).sum()),changes_to_row=int((exact!=solo).any(dim=1).sum()),
             strict_wins=sum(int(a<b)for a,b,c in vals),naive_worse_than_anchor=sum(int(b>0)for a,b,c in vals))
    ans={}
    for j,(label,picks)in enumerate([('mixed',exact),('local',solo)]):
        packed=choose(grid,q,sc,picks)
        change=packed.dequant().double()-Z
        raw=direct(H,G,change)
        integer=[v[j]for v in vals]
        predicted=t.tensor([float(z)/2**(p+48)for z in integer],dtype=t.float64)
        l1=change.abs().sum(dim=1)
        # Include numerical roundoff in the diagnostic only. The discrete solver is integer.
        lim=.5*2.**(-p)*l1.square()+l1*2.**(-p-24)
        assert ((predicted-raw).abs()<=lim+1e-9*(1+raw.abs())).all()
        idx=sorted(set([0,m//2,m-1,int(l1.argmax())]))
        verify=integer_rows(A,B[idx].contiguous(),delta[:,idx].contiguous(),picks[idx].contiguous())
        assert verify==[integer[h]for h in idx]
        if label=='mixed':assert float(predicted.max())<=0
        item[label]=dict(total_integer=str(sum(integer)),quadratic=float(predicted.sum()),sum_before_rounding=float(raw.sum()),
            sum_rounding_bound=float(lim.sum()),modes=t.bincount(picks.long().flatten(),minlength=3).tolist(),
            payload_digest=hashlib.sha256(memoryview(packed.buf.numpy())).hexdigest())
        ans[label]=(packed,db(packed))
    return ans,item,solve_seconds
def main():
    w,stock=setup();summary={}
    ref=load(new_path('two'))
    assert sha(new_path('two'))==json.load(open(data/'train.json'))['arms']['two']['sha256']
    arms={'mixed':ref.copy(),'local':ref.copy()}
    st=time.monotonic()
    for i,features in blocks(w):
        for key,x in features.items():
            results,info,seconds=build_part(w[key],ref[key],x,key)
            for tag,(z,b)in results.items():
                arms[tag][key]=z
                param=key[:-6]+'bias'
                arms[tag][param]=w[param]+b
            summary[key]=info
            print(key,'rows',info['shape'][0],'max nodes',info['largest_search'],'mixed',sum(info['mixed']['modes'][1:]),'differ',info['changes_vs_local'],'time',round(seconds,2),round(time.monotonic()-st,1),flush=True)
        (data/'interim.json').write_text(json.dumps(summary,indent=2)+'\n')
    files={}
    for tag,v in arms.items():
        p=new_path(tag)
        assert M.serialize(v,p)==SIZE and size_of(v)==SIZE
        fresh=loadpairs(p)
        for name,val in v.items():
            assert t.equal(val.buf,fresh[name].buf)if name in M.PROJ else t.equal(val,fresh[name])
        files[tag]=dict(sha256=sha(p),bytes=p.stat().st_size)
    doc=dict(arms=files,projections=summary,threads=M.THREADS,source=codebook())
    (data/'allocation.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Saved both maps',files,flush=True)
if __name__=='__main__':main()

