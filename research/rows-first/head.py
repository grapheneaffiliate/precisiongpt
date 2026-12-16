"""Full vocabulary output-only test. From the v1.1.0 engine, run
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 ../../rows-first/head.py
The frozen input embedding is retained. This is not a smaller tied model.
"""
import ctypes as ct,sys,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from check import supports,words
sys.path.insert(0,str(Path.cwd()))
import model as M
import torch as t
from torch.nn import functional as F
from fetch import files,verify
here=Path(__file__).resolve().parent
def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def logsumexp(x):
    m=x.max(axis=-1,keepdims=True)
    return m[:,0]+np.log(np.exp(x-m).sum(1))
def features(w,split,num,offset=0):
    x,y,ids=M.panels(split,num,offset=offset,seed=812)
    out=[]
    for i in range(0,num,16):
        h=M.start(x[i:i+16],w)
        for j in range(12):h=M.block(h,w,j)
        last=F.layer_norm(h[:,-1,:],(768,),w["ln_f.weight"],w["ln_f.bias"],1.e-5)
        out.append(last.double().numpy())
    return np.concatenate(out),y[:,-1].numpy(),ids
V=50257
G=(V+31)//32
K=768
alpha=6/32
C=np.array(1-2*np.array(words,dtype='i1'),dtype='i1')
S=np.array(supports)
incidence=np.zeros((len(S),32))
incidence[np.arange(len(S))[:,None],S]=1
assert np.all(incidence.mean(0)==alpha)
scales=(np.arange(256,dtype=np.uint16)*64).view(np.float16).astype('d')
def grouped(a):
    # [tokens or hidden, vocab] -> [group,tokens or hidden,32]
    assert a.shape[1]==G*32
    return np.ascontiguousarray(a.reshape(len(a),G,32).transpose(1,0,2))
def flat(b):
    return b.transpose(0,2,1).reshape(G*32,-1)
def setup(w):
    full=np.zeros((G*32,K))
    full[:V]=w
    a=grouped(full.T)
    scale_id=np.maximum(1,np.searchsorted(scales,np.max(np.abs(a),2)/31))
    assert scale_id.max()<256
    step=scales[scale_id]
    z=a/step[:,:,None]
    plus=np.clip(np.rint((z+29)/4),0,15).astype("i1")
    minus=np.clip(np.rint((z+31)/4),0,15).astype("i1")
    d=(2*(plus-minus)+1).astype("i1")
    assert np.all(np.abs(d)==1)
    bias=step[:,:,None]*(2*(plus+minus)-30)-a
    return scale_id.astype("u1"),step,plus,d,bias,full
def softmax(x):
    return np.exp(x-logsumexp(x)[:,None])
def tilt(B,step,X):
    l=np.empty((len(X),G))
    for g in range(0,G,32):
        sl=slice(g,g+32)
        a=step[None,sl,:]*X[:,None,:]
        l[:,sl]=np.log(np.cosh(a)).sum(2)
    return np.exp(X@flat(B).T+l.repeat(32,axis=1))
def choices(idx,F):
    # The four valid extensions for each protected six-bit target.
    binary=1<<np.arange(6)
    tab=np.empty((len(S),64,4),dtype="u1")
    for j,s in enumerate(S):
        v=(C[:,s]<0)@binary
        tab[j]=np.argsort(v,kind='stable').reshape(64,4)
        assert np.array_equal(v[tab[j]],np.arange(64)[:,None]+np.zeros((1,4),int))
    z=np.take_along_axis(F,S[idx][:,None,:],axis=2)
    return np.ascontiguousarray(tab[idx[:,None],(z<0)@binary])
def choose(X,step,D,first,weights,mask=None,valid=None):
    fourth=mask is None
    if fourth:mask=np.zeros((G,K),dtype='u1')
    else:mask=mask.copy()
    if valid is None:
        assert not fourth
        valid=np.zeros(1,dtype='u1')
    a=[X,step,D,first,weights,C,valid,mask]
    assert [v.dtype for v in a]==[np.dtype(i) for i in ['d','d','i1','d','d','i1','u1','u1']]
    assert all(v.flags.c_contiguous for v in a)
    assert X.shape[1]==K and step.shape==mask.shape==(G,K) and weights.shape==(G,len(X),32)
    assert first.shape==D.shape==(G,K,32) and C.shape==(256,32)
    assert not fourth or valid.shape==(G,K,4)
    lib=ct.CDLL(str(here/'head_fit.so'))
    lib.choose_masks.argtypes=[ct.c_int]*4+[ct.c_void_p]*8
    lib.choose_masks.restype=ct.c_int
    assert lib.choose_masks(G,K,len(X),int(fourth),*(v.ctypes.data for v in a))==0
    return mask
def delta(B,step,D,s):
    return flat(B+step[:,:,None]*(D*s))
def encode(scale_id,plus,D,mask,full,expected):
    s=C[mask]
    q=plus+((D<0)&(s<0))
    assert q.min()>=0 and q.max()<=15
    b=np.empty((G,K,18),dtype="u1")
    b[:,:,0]=scale_id
    b[:,:,1]=mask
    b[:,:,2:]=q[:,:,:16]|(q[:,:,16:]<<4)
    read=np.concatenate((b[:,:,2:]&15,b[:,:,2:]>>4),axis=2).astype("i1")
    packed=flat(scales[b[:,:,0],None]*(4*read-30+C[b[:,:,1]]))
    assert np.array_equal(packed-full,expected)
    return sha(b),b.nbytes
def main(callback=None):
    assert __debug__ and G==1571
    for key in ['model.safetensors','tokenizer.json','validation.parquet','test.parquet']:
        verify(Path("inputs")/key,files[key][1])
    w=M.reference()
    X,yt,train_ids=features(w,"validation",128)
    assert X.shape==(128,K)
    X=np.ascontiguousarray(X)
    W=w["wte.weight"].numpy().astype("d")
    scale_id,step,plus,D,B,full=setup(W)
    largest=np.max(np.abs(X).max(0)*step.max(0))
    print('peak, step, paired argument',np.abs(X).max(),step.max(),largest,file=sys.stderr,flush=True)
    assert largest<16
    P=np.zeros((len(X),32*G))
    P[:,:V]=softmax(X@W.T)
    assert np.allclose(P.sum(1),1)
    ref=np.where(B*D>0,-1,1).astype('i1')
    Zfree=X@delta(B,step,D,ref).T
    Efree=np.exp(Zfree)
    Zmean=X@flat(B).T
    Erand=tilt(B,step,X)
    A=(P*Erand).sum(1)
    Af=(P*Efree).sum(1)
    M0=(P*Zmean).sum(1)
    Mf=(P*Zfree).sum(1)
    mix=(1-alpha)*A+alpha*Af
    bound=(np.log(mix)-(1-alpha)*M0-alpha*Mf).mean()
    beta=1/mix
    tangent=lambda z:float((np.log(mix)-1+(P*(np.exp(z)*beta[:,None]-z)).sum(1)).mean())
    gains=(P*((Erand-Efree)*beta[:,None]+Zfree-Zmean)).mean(0).reshape(G,32)
    winner=(gains@incidence.T).argmax(1)
    fixed=incidence[winner].astype(bool)
    selected_bound=bound-(np.sum(gains*fixed)-alpha*gains.sum())
    assert selected_bound<=bound+1e-12
    print('fitting 1571 groups with',int(np.sum(fixed)),'fixed output slots',file=sys.stderr,flush=True)
    valid=choices(winner,ref)
    first=grouped(X.T@P)
    init=P*Erand*beta[:,None]
    init[:,fixed.ravel()]=0
    mask=choose(X,step,D,first*(~fixed[:,None,:]),grouped(init),valid=valid)
    assert np.all((C[mask]==ref)|(~fixed[:,None,:]))
    protected=X@delta(B,step,D,C[mask]).T
    protected_tan=tangent(protected)
    assert protected_tan<=selected_bound+1e-10
    def refine(mask,z):
        return choose(X,step,D,first,grouped(P*np.exp(z)*beta[:,None]),mask=mask)
    a=refine(mask,protected)
    final_tan=tangent(X@delta(B,step,D,C[a]).T)
    assert final_tan<=protected_tan+1e-10
    # For the diagonal objective the constant part and common scale
    # cancel independently within each 32-vector.
    coef=grouped((X*X).T@P)*B*D
    diag=np.empty((G,K),dtype='u1')
    code=C.astype('d').T.copy()
    for j in range(0,G,16):
        sl=slice(j,j+16)
        diag[sl]=(coef[sl].reshape(-1,32)@code).argmin(1).reshape(-1,K)
    del coef,init,valid
    diagonal=X@delta(B,step,D,C[diag]).T
    ad=refine(diag,diagonal)
    ad_tan=tangent(X@delta(B,step,D,C[ad]).T)
    assert ad_tan<=tangent(diagonal)+1e-10
    assert np.isfinite(bound) and np.all(A>0) and np.all(Af>0)
    def u(x):return float(x)
    results=dict(protocol_sha256=sha(np.fromfile(here/'head_plan.md',dtype='u1')),
                 dimensions=[V,K],padded_slots=32*G-V,contexts=[128,512],
                 bound=dict(log_mean_partition_baseline=u((np.log(A)-M0).mean()),
                 free_kl=u((np.log(Af)-Mf).mean()),mixture_upper=u(bound),
                 normalization_gap=u((np.log(mix)-(1-alpha)*np.log(A)-alpha*np.log(Af)).mean()),
                 selected_upper=u(selected_bound),protected_tangent=protected_tan,
                 refined_tangent=final_tan,diagonal_tangent=tangent(diagonal),refined_diagonal_tangent=ad_tan),
                 runs={})
    del P,protected,diagonal,Zfree,Efree,Erand,Zmean
    print('fit and both control passes finished',file=sys.stderr,flush=True)
    models={'free':None,'diagonal':diag,'protected':mask,'refined_protected':a,'refined_diagonal':ad}
    for key,m in models.items():
        entry=results['runs'][key]={}
        if m is not None:
            e=delta(B,step,D,C[m])
            entry['sha256'],entry['bytes']=encode(scale_id,plus,D,m,full,e)
    if callback is not None:
        return callback(w,X,W,full,scale_id,step,plus,D,B,first,beta,diag,ad,a,train_ids)
    # The two packed fits and the controls are fixed before loading test features.
    Y,yh,test_ids=features(w,'test',512)
    results['context_ids_sha256']=[sha(np.asarray(q,dtype='<i8'))for q in (train_ids,test_ids)]
    for arm,H,y in [('fit',X,yt),('test',Y,yh)]:
        baseline=H@W.T
        prob=softmax(baseline)
        y0=np.argmax(baseline,1)
        results[arm+'_teacher_hits']=int((y0==y).sum())
        for key,m in models.items():
            diff=H@delta(B,step,D,ref if m is None else C[m])[:V].T
            val=baseline+diff
            kl=logsumexp(val)-logsumexp(baseline)-(prob*diff).sum(1)
            check=np.log((prob*np.exp(diff)).sum(1))-(prob*diff).sum(1)
            assert np.allclose(kl,check,rtol=1.e-10,atol=1.e-12) and kl.min()>=-1e-10
            y1=np.argmax(val,1)
            results['runs'][key][arm]=dict(kl=u(kl.mean()),correct=int((y1==y).sum()),teacher_matches=int((y1==y0).sum()),kl_values=kl.tolist())
        if arm=='fit':
            for key in ('protected','refined_protected'):
                assert results['runs'][key]['fit']['kl']<=bound+1e-10
            assert abs(results['runs']['free']['fit']['kl']-results['bound']['free_kl'])<1e-10
    print(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':main()
