"""A finite-difference test using the original frozen encodings. See protocol.txt."""
from transport import *
from policy import choose
import gc,gzip
def describe():
    return {f:sha(h/f)for f in ('protocol.txt','design.txt','transport.py','calibration.py','policy.py')}
def write(out,data):
    file=out.with_suffix('.partial')
    file.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    file.replace(out)
def scalar(a):return float(a.double().mean())
def train():
    path.mkdir(exist_ok=True);plans=describe();started=time.monotonic()
    W=restore('teacher')
    A=restore('affine');B=restore('six')
    anchor=restore('rows')
    prior={k:(~anchor[k].select).numpy().copy()for k in M.PROJ}
    del anchor
    x,_,ids=M.panels('validation',64,768)
    tr=Transport(A,B)
    diagnostics=[];direct=[];mse_cost=[]
    scratch=h/'cache';scratch.mkdir(exist_ok=True)
    for i,idx in enumerate(ids):
        X=x[i:i+1]
        f=scratch/('c-%d.npz'%i)
        if not f.exists():
            # Same-input local MSE on teacher features. No ridge in this comparison.
            start=M.start(X,W)
            mse={}
            def observe(k,feat):
                r=F.linear(feat,W[k],W[k[:-6]+'bias'])
                mse[k]=((diff(r,projection(B,k,feat))).square()-(diff(r,projection(A,k,feat))).square()).mean((0,1)).numpy()
            for j in range(12):start=M.block(start,W,j,observer=observe)
            ref=M.finish(start,W,slice(None))
            d,score=tr.attribute(X,ref,check=i==0)
            if i==0:
                rev,other=tr.attribute(X,ref,reverse=True)
                e=max(float((score[k]+other[k]).abs().max())for k in M.PROJ)
                assert e<1.e-10
                d.update(endpoint_reversal_max=e)
            data=dict(protocol=plans,observation=d,window_id=idx,threads=M.THREADS)
            with f.with_suffix('.partial').open('wb')as stream:
                np.savez(stream,record=json.dumps(data),
                         score=np.concatenate([score[k].numpy()for k in M.PROJ]),
                         local=np.concatenate([mse[k]for k in M.PROJ]))
            f.with_suffix('.partial').replace(f)
        with np.load(f,allow_pickle=False)as item:
            v=json.loads(str(item['record']))
            assert v['window_id']==idx and v['protocol']==plans and v['threads']==M.THREADS
            diagnostics.append(v['observation']);direct.append(item['score']);mse_cost.append(item['local'])
        print('Two endpoints',i+1,'elapsed',round(time.monotonic()-started,1),flush=True)
    del tr
    gc.collect()
    mat=np.asarray(direct);cost=np.asarray(mse_cost)
    assert mat.shape==cost.shape==(64,82944)
    assert np.max(np.abs(mat.sum(1)-np.array([v['delta']for v in diagnostics])))<1.e-10
    # The tabular archive has no text, features, logits or weight codes.
    center=mat.mean(0);sigma=mat.std(0,ddof=1)/np.sqrt(len(mat))
    meta=json.loads((w/'levels/data/selection.json').read_text())['projection']
    output=path/'scores.csv.gz'
    with gzip.GzipFile(filename=str(output),mode='wb',mtime=0,compresslevel=6)as file:
        file.write(b'projection,row,six_minus_affine,se,anchor_B\n')
        j=0
        for k in M.PROJ:
            for i,v in enumerate(prior[k]):
                file.write(f'{k},{i},{center[j]:.17g},{sigma[j]:.17g},{int(v)}\n'.encode())
                j+=1
    assert j==82944
    Y,L=by_matrix(mat,A),by_matrix(cost,A)
    refMSE={k:meta[k]['total']['six']-meta[k]['total']['affine']for k in M.PROJ}
    stats=dict(input_ids=ids,threads=M.THREADS,sources=plans,scores=sha(output),
               original_ridge=refMSE,details=diagnostics,empirical=Y,same_window_mse=L)
    write(path/'accounting.json',stats)
    print('Accounting',len(x),max(v['error']for v in diagnostics),float(mat.sum(1).mean()))
def by_matrix(table,W):
    values={};j=0
    for k in M.PROJ:
        n=W[k].m
        values[k]=table[:,j:j+n].sum(1).tolist()
        j+=n
    return values
def rate(X,allref,weights):
    kl=[]
    for i,ref in enumerate(allref):
        y=M.run(X[i:i+1],weights)[0]
        kl.append(float(M.kl(ref,y).mean()))
    return kl
def observed():
    stats=json.loads((path/'accounting.json').read_text());assert describe()==stats['sources']
    W=restore('teacher');A=restore('affine');B=restore('six')
    x,_,ids=M.panels('validation',64,768)
    assert ids==stats['input_ids']and M.THREADS==stats['threads']
    refs=[M.run(row[None],W)[0].clone()for row in x]
    del W
    f=path/'interventions.json'
    out=dict(accounting=sha(path/'accounting.json'),blocks={})
    if f.exists():
        prev=json.loads(f.read_text())
        assert prev['accounting']==out['accounting']
        out=prev
    st=time.monotonic()
    for i in range(12):
        if str(i)in out['blocks']:continue
        Z=A.copy()
        for k in M.PROJ:
            if M.PROJ[k]!=i:continue
            Z[k]=B[k];bias=k[:-6]+'bias';Z[bias]=B[bias]
        kl=rate(x,refs,Z)
        out['blocks'][str(i)]=kl
        write(f,out)
        print('Calibration intervention',i,'KL',np.mean(kl),'elapsed',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='swaps':observed()
    else:raise ValueError('Use train or swaps')

