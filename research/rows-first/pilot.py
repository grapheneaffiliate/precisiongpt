"""Offline check using GPT-2 small's first Q, K and V projections.
Pass the inputs directory from the PrecisionGPT v1.1.0 engine.
All objectives are squared layer errors. No logits or energy here.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from safetensors import safe_open
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from check import words,supports
C=1.-2*np.array(words,dtype=np.float64)
S=np.array(supports)
def data(path):
    hashes={
    'model.safetensors':'248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
    'tokenizer.json':'8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
    'validation.parquet':'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
    'test.parquet':'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'}
    for f,h in hashes.items():
        with (path/f).open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    with safe_open(str(path/'model.safetensors'),framework='np') as model:
        def m(name):return model.get_tensor(name)
        def x(split):
            text='\n'.join(pq.read_table(path/(split+'.parquet'),columns=['text']).column(0).to_pylist())
            ids=np.array(tok.encode(text[:50000],add_special_tokens=False).ids[:2048]).reshape(32,64)
            a=m('wte.weight')[ids].astype('d')+m('wpe.weight')[:64].astype('d')
            a-=a.mean(-1,keepdims=True)
            a/=np.sqrt((a*a).mean(-1,keepdims=True)+1.e-5)
            a=a*m('h.0.ln_1.weight')+m('h.0.ln_1.bias')
            return a.reshape(-1,768)
        return x('validation'),x('test'),m('h.0.attn.c_attn.weight').T.astype('d')
def grid(W):
    # Nearest nibble on each of the two level grids per weight.
    positive=(np.arange(1,256,dtype=np.uint16)*64).view(np.float16).astype('d')
    target=np.abs(W).max(axis=0)/31
    scale=positive[np.minimum(np.searchsorted(positive,target),len(positive)-1)]
    assert np.all(np.isfinite(scale)) and np.all(scale>=target)
    def level(sign):
        q=np.clip(np.rint((W/scale+30-sign)/4),0,15)
        return scale*(4*q-30+sign)-W
    a,b=level(1),level(-1)
    return (a+b)/2,(a-b)/2
def evaluate(W,X,Z):
    B,D=grid(W)
    H=(X.T@X)/len(X)
    diag=np.diag(H)
    def loss(R,Y):
        return np.mean((R@Y.T)**2,axis=1)
    def baseline(Y):
        return loss(B,Y)+(D*D)@np.mean(Y*Y,axis=0)
    rand=baseline(X)
    # Initial free signs choose nearest levels. Coordinate descent yields a
    # feasible witness. This is not claimed to solve the free optimum.
    F=np.where(B*D>0,-1.,1.)
    residual=B+D*F
    proj=residual@H
    order=np.argsort(-diag,kind='stable')
    for _ in range(3):
        for j in order:
            d=D[:,j]
            best=np.where((proj[:,j]-d*F[:,j]*diag[j])*d>0,-1.,1.)
            proj+=np.outer(d*(best-F[:,j]),H[j])
            F[:,j]=best
    free=B+D*F
    ref=loss(free,X);g=rand-ref
    # Each support has 64 possible target signs. Only four mask bytes
    # respect a chosen target, and they balance all off-set positions.
    T=S[g[S].sum(1).argmax()]
    projected=C[:,T]
    key=np.array([1<<i for i in range(6)])
    groups=((projected<0).astype(int)@key)
    cells=np.stack([np.flatnonzero(groups==v) for v in range(64)])
    assert cells.shape==(64,4)
    masks=cells[((F[T,:].T<0).astype(int)@key)]
    U=np.zeros_like(F);U[T]=F[T]
    assert np.array_equal(C[masks].mean(1).T,U)
    # Exact conditional expectation of squared error drops by selecting
    # the smallest linear term. Conditional sign squares stay one.
    grad=(B+D*U)@H
    def update(j,options):
        d=D[:,j]
        costs=(grad[:,j]-d*U[:,j]*diag[j])*d
        chosen=C[options[np.argmin(C[options]@costs)]]
        grad[:]+=np.outer(d*(chosen-U[:,j]),H[j])
        U[:,j]=chosen
    for j in order:update(j,masks[j])
    assert np.array_equal(U[T],F[T])
    packed=B+D*U
    got=loss(packed,X)
    assert np.allclose(got[T],ref[T],rtol=1.e-11,atol=1.e-13)
    assert (rand-got).sum()>=g[T].sum()-1.e-10
    assert g[T].sum()>=g.sum()*6/32-1.e-10
    assert g.sum()>0
    # Optional refinement keeps the same byte constraint, relaxes the
    # exact target requirement and retains only non-increasing moves.
    allm=np.arange(256)
    for j in order[::-1]:update(j,allm)
    refined=B+D*U
    assert loss(refined,X).sum()<=got.sum()+1.e-10
    ans={'selected_rows':T.tolist(),'certified_floor_vs_witness':float(g[T].sum()/g.sum())}
    for label,Y in [('fit',X),('heldout',Z)]:
        avg=baseline(Y).sum();v=loss(free,Y).sum()
        r=loss(packed,Y).sum();b=loss(refined,Y).sum()
        ans[label]=dict(uniform_baseline=float(avg),free_witness=float(v),protected=float(r),
                        refined=float(b),fraction_vs_witness=float((avg-r)/(avg-v)),
                        refined_fraction_vs_witness=float((avg-b)/(avg-v)))
    return ans
if __name__=='__main__':
    X,Z,W=data(Path(sys.argv[1]))
    result={name:evaluate(W[j:j+32],X,Z) for j,name in zip([0,768,1536],['Q','K','V'])}
    print(json.dumps(result,indent=2,allow_nan=False))
