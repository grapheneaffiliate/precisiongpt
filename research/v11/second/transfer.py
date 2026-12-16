"""Predeclared Qwen3-0.6B replication. Training and evaluation are separate processes."""
from pathlib import Path
import sys, json, csv, time, gc, struct, os, hashlib, contextlib
home=Path(__file__).resolve().parent;lab=home.parent
sys.path[:0]=[str(lab/'levels'),str(lab/'equaltotal'),str(lab/'calibrated'),str(Path.cwd())]
from rowcodec import M,t,np,LevelWeight,RowWeight,combine,applicable,sha
from qwen_transfer import samples,net,names,source,module,retrieve,collect,Live,rev
from chol import sequential
from projective import operand,SmallGrid,rays
from grids import Grid
from mechanism import rounded
from optimize import proposals,search,realize,A
from affine import refine
from evaluate import ready,output

keys=['stock','chol','two','affine','six','matrix','rows']
result=home/'data';storage=home/'payloads'
lock=result/'freeze.json'
hdr=struct.Struct('<104sIIIIQ')
def source_hash():
    files=['second/plan.txt','second/transfer.py','second/analyze.py','calibrated/qwen_transfer.py','calibrated/chol.py',
           'calibrated/grids.py','calibrated/rounding.cpp','equaltotal/projective.py','equaltotal/rays.cpp','equaltotal/paircodec.py',
           'equaltotal/pairkern.hpp','equaltotal/propose.cpp','equaltotal/solve_pairs.cpp','equaltotal/allocate.py',
           'levels/rowcodec.py','levels/model36.py','levels/optimize.py','levels/affine.py','levels/search.cpp',
           'levels/levelkern.hpp','levels/meta.cpp','levels/fit.cpp','levels/bind.cpp']
    return {p:sha(lab/p)for p in files}
def scientific_inputs():
    return {p:sha(p)for p in ['qwen/model.safetensors','qwen/config.json','qwen/tokenizer.json','inputs/test.parquet','inputs/validation.parquet','model.py','mechanism.py']}
def inputs(x):
    X=x.contiguous()
    raw=(X.T@X)/len(X)
    diag=X.var(0,correction=0).clamp_min(1.e-16)
    imp=X.double().square().mean(0);imp=(imp/imp.mean()).clamp_min(1.e-8).float()
    def terms(u):
        H=(u.T@u)/len(X)
        H=((H+H.T)*.5).contiguous()
        H.diagonal().add_(.12*diag)
        corr=((u-X).T@u)/len(X)
        return H,corr
    return dict(X=X,raw=raw,diag=diag,imp=imp,ordinary=terms(operand(X)),kg=terms(rounded(X)))
def select_initial(W,grid,c,H,corr):
    k=grid.base
    z0=grid.z;z1=c.dequant()
    d=z1-z0;g=(z0-W)@H+corr
    take=(d*(d@H+2*g)).sum(1,dtype=t.float64)<0
    buf=t.where(take[:,None],c.buf.view(k.m,-1),k.buf.view(k.m,-1)).reshape(-1)
    return M.Packed(k.b,k.m,k.k,buf)
def fit(W,f):
    m,k=W.shape
    # Standard K-family baseline and a strong sequential control.
    initial=M.Packed.make(14,W,f['imp'])
    grid=Grid(initial)
    chol=sequential(W,grid,f['raw'])
    H,C=f['kg'];corr=W@C
    kg=Grid(select_initial(W,grid,chol,H,corr))
    def gradient(z):return (z-W)@H+corr
    v,_=kg.solve(H,gradient(kg.z),4)
    for j in range(2):
        v,_=refine(v,H,gradient(v.dequant()))
        grid=Grid(v)
        v,_=grid.solve(H,gradient(grid.z),2)
    # Ordinary four-bit and the six-option menu share their optimized anchor.
    stock=M.Packed.make(4,W)
    H,C=f['ordinary'];corr=W@C
    grid=SmallGrid(stock)
    fb=sequential(W,grid,f['raw'])
    grid=SmallGrid(select_initial(W,grid,fb,H,corr))
    z,_=grid.solve(H,gradient(grid.z),4)
    for use_pairs in [0,1]:
        z,_=rays(SmallGrid(z),H,gradient(z.dequant()),2,10,use_pairs)
    grid=SmallGrid(z);G=gradient(grid.z).contiguous()
    q,s,d,_=proposals(H,G,grid)
    a,b,p=A.discretize(H,G,d)
    labels,values,logs=search(a,b,d,t.zeros((m,k//64),dtype=t.uint8))
    pick=labels[:,1].contiguous()
    u=realize(grid,q,s,pick)
    x=f['X']
    expected=x@W.T
    def row_cost(z):
        a=(z(x)-expected).square().double().mean(0)
        return a+.12*((z.dequant()-W).double().square()@f['diag'].double())
    cost_u=row_cost(u);cost_v=row_cost(v)
    assert t.isfinite(cost_u+cost_v).all()
    ok=t.from_numpy(applicable(v.buf.numpy().reshape(m,-1)))
    choose=ok&(cost_v<cost_u)
    rows=combine(u,v,choose)
    matrix=v if cost_v.sum()<cost_u.sum()else u
    cut=x[:64].contiguous()
    assert t.equal(rows(cut),t.where(choose,v(cut),u(cut)))
    counts=t.bincount(pick.long().flatten(),minlength=6).tolist()
    stats=dict(shape=[m,k],modes=counts,k_rows=int(choose.sum()),unencodable=int((~ok).sum()),
            blocked=int((~ok&(cost_v<cost_u)).sum()),matrix=matrix.b,objective=dict(
                six=float(cost_u.sum()),affine=float(cost_v.sum()),rows=float(t.where(choose,cost_v,cost_u).sum()),
                matrix=float(min(cost_v.sum(),cost_u.sum()))))
    return dict(stock=stock,chol=chol,two=z,affine=v,six=u,matrix=matrix,rows=rows),stats
def encode_name(name):
    v=name.encode();assert len(v)<104
    return v
def write_payload(f,key,z):
    n=z.buf.numel()
    assert z.b in [4,14,36,37]and n==z.m*z.k*18//32
    f.write(hdr.pack(encode_name(key),z.b,z.m,z.k,0,n))
    z.buf.numpy().tofile(f)
    return hdr.size+n
def store_common(m):
    path=storage/'common.f32'
    skip={'model.layers.%d.%s.weight'%(i,k)for i in range(28)for k in names}
    params=dict(m.named_parameters())
    assert skip<=set(params)and 'lm_head.weight'not in params
    assert m.lm_head.weight.data_ptr()==m.model.embed_tokens.weight.data_ptr()
    body={k:v for k,v in params.items()if k not in skip}
    with path.open('wb')as f:
        for name,v in body.items():
            assert v.ndim in [1,2]and v.dtype==t.float32
            width=v.shape[1]if v.ndim==2 else 0
            f.write(hdr.pack(encode_name(name),0,len(v),width,0,v.numel()*4))
            v.contiguous().numpy().tofile(f)
    # Only weights are counted. Shared embedding is stored once.
    return dict(bytes=path.stat().st_size,sha256=sha(path),parameters=sum(v.numel()for v in body.values()),count=len(body))
def verify_common(m,state):
    p=storage/'common.f32'
    assert sha(p)==state['common']['sha256']
    observed=set()
    allowed=dict(m.named_parameters())
    with p.open('rb')as f:
        for _ in range(state['common']['count']):
            raw,b,a,k,r,size=hdr.unpack(f.read(hdr.size))
            name=raw.rstrip(b'\0').decode()
            assert name in allowed and name not in observed and b==0 and not r
            w=allowed[name];assert w.numel()*4==size and len(w)==a and k==(0 if w.ndim==1 else w.shape[1])
            assert t.equal(w,t.from_numpy(np.fromfile(f,dtype='<f4',count=size//4)).view_as(w))
            observed.add(name)
        assert not f.read(1)
    known={'model.layers.%d.%s.weight'%(i,k)for i in range(28)for k in names}
    assert observed==set(allowed)-known

def train(m):
    assert M.THREADS==1 and not lock.exists()
    storage.mkdir(exist_ok=True);result.mkdir(exist_ok=True)
    x,_,ids=samples('validation',64,640)
    body=m.model
    common=store_common(m)
    inputs0=scientific_inputs();sources=source_hash()
    stamp=hashlib.sha256(json.dumps([sources,inputs0,ids,common,keys],sort_keys=True).encode()).hexdigest()
    begin=time.monotonic()
    h=body.embed_tokens(x)
    reference=body(input_ids=x[:4],use_cache=False).last_hidden_state
    summary=[]
    for layer,L in enumerate(body.layers):
        h,features=collect(body,L,h)
        done=storage/('L%02d.json'%layer)
        if done.exists():
            saved=json.loads(done.read_text())
            assert saved['stamp']==stamp
            assert all(sha(storage/k)==v for k,v in saved['hashes'].items())
            summary+=saved['stats'];continue
        paths={k:storage/('%02d-%s.bin'%(layer,k))for k in keys}
        records=[]
        with contextlib.ExitStack()as stack:
            files={k:stack.enter_context(p.open('wb'))for k,p in paths.items()}
            for j,key in enumerate(names):
                if source[j]==j:f=inputs(features[j])
                W=retrieve(L,key).weight.contiguous()
                z,log=fit(W,f)
                name='model.layers.%d.%s.weight'%(layer,key)
                lengths={k:write_payload(files[k],name,z[k])for k in keys}
                assert len(set(lengths.values()))==1
                records.append(dict(layer=layer,key=key,name=name,record_bytes=lengths['stock'],**log))
                del z
                print('Q4 transfer',layer,key,round(time.monotonic()-begin),flush=True)
            del f
        summary+=records
        done.write_text(json.dumps(dict(stamp=stamp,stats=records,hashes={p.name:sha(p)for p in paths.values()}),indent=2)+'\n')
    assert len(summary)==196
    diag=float((body.norm(h[:4])-reference).abs().max())
    assert diag<1.e-4,diag
    files={};weights=sum(s['shape'][0]*s['shape'][1]for s in summary)
    assert weights==440401920
    for key in keys:
        size=0;digest=hashlib.sha256()
        for i in range(28):
            p=storage/('%02d-%s.bin'%(i,key))
            size+=p.stat().st_size
            digest.update(p.read_bytes())
        assert size==sum(v['record_bytes']for v in summary)==weights*18//32+196*hdr.size
        files[key]=dict(sha256=digest.hexdigest(),bytes=size,total_bytes=size+common['bytes'])
    manifest=dict(inputs=inputs0,source=sources,revision=rev,common=common,arms=files,projection_weights=weights,
          calibration=ids,summary=summary,reference_max_error=diag,training_threads=M.THREADS,eval_threads=4,
          torch=t.__version__,seed=7204,test=[2200,2328])
    lock.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Frozen',sha(lock),files,flush=True)
def install(m,key,s):
    digest=hashlib.sha256()
    for i,L in enumerate(m.model.layers):
        p=storage/('%02d-%s.bin'%(i,key));digest.update(p.read_bytes())
        with p.open('rb')as f:
            for j,k in enumerate(names):
                info=s['summary'][7*i+j]
                raw,b,a,n,r,size=hdr.unpack(f.read(hdr.size))
                assert raw.rstrip(b'\0').decode()==info['name']and[a,n]==info['shape']and r==0 and b in [4,14,36,37]
                assert size==info['record_bytes']-hdr.size==a*n*18//32
                buf=t.from_numpy(np.fromfile(f,dtype=np.uint8,count=size))
                if b==37:q=RowWeight(a,n,buf)
                elif b==36:q=LevelWeight(a,n,buf)
                else:q=M.Packed(b,a,n,buf)
                obj,field=module(L,k)
                setattr(obj,field,Live(q))
            assert not f.read(1)
    assert digest.hexdigest()==s['arms'][key]['sha256']
def evaluate(m):
    s=json.loads(lock.read_text());digest=sha(lock)
    assert s['source']==source_hash()and s['inputs']==scientific_inputs()and s['eval_threads']==M.THREADS
    verify_common(m,s)
    x,y,ids=samples('test',128,2200)
    st=time.monotonic()
    def hidden():
        z=t.cat([m.model(input_ids=v[None],use_cache=False).last_hidden_state for v in x])
        assert t.isfinite(z).all()
        return z
    ref=hidden()
    print('Teacher ready',round(time.monotonic()-st),flush=True)
    for key in ['teacher',*keys]:
        path=result/(key+'.csv')
        if ready(path,ids,digest):continue
        if key!='teacher':install(m,key,s)
        z=ref if key=='teacher'else hidden()
        rows=[]
        for j,i in enumerate(ids):
            p=m.lm_head(ref[j]).double().log_softmax(-1)
            q=p if key=='teacher'else m.lm_head(z[j]).double().log_softmax(-1)
            kl=float((p.exp()*(p-q)).sum(-1).mean())
            nll=float(-q.gather(1,y[j,:,None]).mean())
            pred=q.argmax(-1)
            assert np.isfinite(kl+nll)and kl>=0.
            rows.append([i,kl,nll,int((pred==y[j]).sum()),int((pred==p.argmax(-1)).sum()),digest])
        output(path,['window_id','KL_nats','NLL_nats','top1_count','agreement_count','freeze_sha256'],rows)
        print(key,'KL',np.mean([v[1]for v in rows]),'time',round(time.monotonic()-st),flush=True)
if __name__=='__main__':
    with t.inference_mode():
        if sys.argv[1]=='train':train(net())
        elif sys.argv[1]=='evaluate':evaluate(net())
        else:raise ValueError('Use train or evaluate')

