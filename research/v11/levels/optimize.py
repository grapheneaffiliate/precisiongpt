"""Optimize six categorical options per 64-weight unit under the integer surrogate."""
from model36 import *
import allocate as A
import hashlib,time,json
root=folder/'data';root.mkdir(exist_ok=True)
models=folder/'models';models.mkdir(exist_ok=True)
names=['shape','six','isolated','onlyB']
fit=ct.CDLL(str(folder/'fit.so')).extra
fit.argtypes=[I]*3+[P]*8;fit.restype=I
solve=ct.CDLL(str(folder/'search.so')).scan6
solve.argtypes=[I]*3+[P]*7;solve.restype=I
def proposals(H,G,grid):
    z=grid.z;m,k=z.shape
    q0,s0,d0,_=A.bank(H,G,z)
    h=H.reshape(k//32,32,k//32,32).diagonal(dim1=0,dim2=2).permute(2,0,1).double().contiguous()
    u=G.reshape(m,k//32,32).permute(1,2,0).double().contiguous()
    target=z-t.linalg.solve(h,u).permute(2,0,1).reshape(m,k).float()
    codes=grid.q.to(t.int8)-8
    q=t.empty((3,m,k),dtype=t.int8)
    s=t.empty((3,m,k//32))
    visits=t.empty((3,m,k//64),dtype=t.int32)
    v=[H,G,z,target,codes,q,s,visits]
    assert all(i.is_contiguous()for i in v)
    ret=fit(m,k,M.THREADS,*(i.data_ptr()for i in v))
    assert ret==0 and (visits>0).all(),ret
    d=((q.double()*s.double().repeat_interleave(32,-1))-z.double()[None])*2**24
    assert float(d.abs().max())<=2**29 and t.equal(d.round(),d)
    return t.cat([q0,q]),t.cat([s0,s]),t.cat([d0,d.int()]),int(visits.long().sum())
def search(h,b,d,old):
    m,k=b.shape
    assert h.dtype==d.dtype==t.int32 and b.dtype==t.int64 and old.dtype==t.uint8
    assert h.shape==(k,k)and d.shape==(5,m,k)and old.shape==(m,k//64)
    out=t.empty((m,4,k//64),dtype=t.uint8)
    costs=t.empty((m,4,2),dtype=t.int64)
    stats=t.empty((m,5),dtype=t.int64)
    args=[h,b,d,old,out,costs,stats]
    assert all(z.is_contiguous()for z in args)
    rc=solve(m,k,M.THREADS,*(z.data_ptr()for z in args))
    assert not rc and (out<=5).all(),rc
    vals=[[A.unpair(a)for a in row]for row in costs.numpy().view(np.uint64)]
    assert all(v<=min(s,l,0)for s,v,l,b in vals)
    return out,vals,stats
def realize(grid,q,s,choice):
    m,k=grid.z.shape
    indices=choice.view(-1).long()
    widths=k//64
    ids=t.arange(m*widths)
    z=t.cat([(grid.q.to(t.int8)-8)[None],q]).view(6,-1,2,32)[indices,ids]
    a=t.cat([grid.scales[None],s]).view(6,-1,2)[indices,ids]
    raw=pack(z.numpy(),a.numpy(),choice.numpy())
    b=LevelWeight(m,k,t.from_numpy(raw))
    q2,s2,m2=unpack(raw)
    assert t.equal(z,t.from_numpy(q2))and t.equal(a,t.from_numpy(s2))and t.equal(indices,t.from_numpy(m2).long())
    assert t.equal((z.float()*a[:,:,None]).view(m,k),b.dequant())
    return b
def compute(W,ref,mixed,x,key):
    m,k=W.shape
    grid=A.SmallGrid(ref)
    H,gradient,db=A.moments(W,x)
    H=((H+H.T)*.5).contiguous();G=gradient(grid.z).contiguous()
    q,s,d,visits=proposals(H,G,grid)
    a,b,p=A.discretize(H,G,d)
    _,_,mm=unpack(mixed.buf.numpy())
    old=t.from_numpy(mm).view(m,k//64)
    assert t.equal(realize(grid,q,s,old).buf,mixed.buf)
    prev=json.load(open(data/'allocation.json'))['projections'][key]
    digest=hashlib.sha256()
    for z in [a,b,d[:2]]:digest.update(memoryview(z.numpy()))
    assert digest.hexdigest()==prev['integer_sha256']
    digest.update(memoryview(d[2:].numpy()))
    output,costs,logs=search(a,b,d,old)
    ans={};report=dict(shape=[m,k],integer_sha256=digest.hexdigest(),grid_visits=visits,
        scale_exponent=p,totals=logs.sum(0).tolist(),choices={})
    for j,key in enumerate(names):
        pick=output[:,j].contiguous()
        packed=realize(grid,q,s,pick)
        diff=packed.dequant().double()-grid.z
        raw=A.direct(H,G,diff)
        values=[v[j]for v in costs]
        expected=t.tensor([float(z)/2**(p+48)for z in values],dtype=t.float64)
        l1=diff.abs().sum(dim=1)
        limit=.5*2.**(-p)*l1.square()+l1*2.**(-p-24)
        assert ((expected-raw).abs()<=limit+1e-9*(1+raw.abs())).all()
        ids=sorted(set([0,m//2,m-1,int(l1.argmax())]))
        # Cross-check complete integer quadratic independent of the pair expansion.
        v=diff[ids]*2**24;assert t.equal(v,v.round())
        chk=A.integer_rows(a,b[ids].contiguous(),t.stack([v.int(),v.int()]),t.ones_like(pick[ids]))
        assert chk==[values[i]for i in ids]
        report['choices'][key]=dict(objective=float(expected.sum()),unrounded=float(raw.sum()),bound=float(limit.sum()),
            total_integer=str(sum(values)),modes=t.bincount(pick.long().reshape(-1),minlength=6).tolist())
        ans[key]=packed,db(packed)
    assert int(report['choices']['six']['total_integer'])<=int(prev['mixed']['total_integer'])
    return ans,report

def run():
    assert M.THREADS==1
    w,_=setup();ref=load(new_path('two'));mixed=A.loadpairs(new_path('mixed'))
    first=json.load(open(data/'allocation.json'))['arms']['mixed']['sha256']
    assert sha(new_path('mixed'))==first
    arms={k:ref.copy()for k in names}
    report={};start=time.monotonic()
    for i,features in blocks(w):
        for key,x in features.items():
            ans,info=compute(w[key],ref[key],mixed[key],x,key)
            for tag,(z,b)in ans.items():
                arms[tag][key]=z
                param=key[:-6]+'bias'
                arms[tag][param]=w[param]+b
            report[key]=info
            print(key,'modes',info['choices']['six']['modes'],'elapsed',round(time.monotonic()-start,2),flush=True)
        (root/'interim.json').write_text(json.dumps(report,indent=2)+'\n')
    artifacts={}
    for tag,v in arms.items():
        p=models/(tag+'.bin')
        assert M.serialize(v,p)==SIZE and size_of(v)==SIZE
        fresh=load36(p)
        assert set(fresh)==set(v)
        for name,val in v.items():
            assert t.equal(val.buf,fresh[name].buf)if name in M.PROJ else t.equal(val,fresh[name])
        artifacts[tag]=dict(sha256=sha(p),bytes=p.stat().st_size)
    doc=dict(arms=artifacts,projections=report,threads=M.THREADS,plan=sha(folder/'plan.txt'),original_certified=first,
        source={k:sha(folder/k)for k in ['fit.cpp','search.cpp','levelkern.hpp','model36.py','optimize.py','bind.cpp']})
    (root/'trained.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Saved',artifacts,flush=True)
if __name__=='__main__':run()

