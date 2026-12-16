"""Follow-up using independent selection data and a new test panel.
Build head_fit.so before running. See pool_plan.md. No model files are saved.
"""
from head import *
def comparisons(x,y):
    r=np.random.default_rng(19491)
    draws=[]
    for j in range(100):
        ids=r.integers(len(x),size=(200,len(x)))
        draws.extend(x[ids].sum(1)/y[ids].sum(1))
    return dict(ratio=float(x.sum()/y.sum()),interval=np.quantile(draws,[.025,.975]).tolist(),
                wins=int((x<y).sum()),losses=int((x>y).sum()))
def run(w,X,W,full,scale_id,step,plus,D,B,first,beta,diag,ad,a,train_ids):
    plan=sha(np.fromfile(here/'pool_plan.md',dtype='u1'))
    assert plan=='ebd7a9acd412b9e2c36c7749e25fbdf4b79a8c46631f5acbf544831c204a2525'
    old=json.loads((here/'head.json').read_text())
    assert old['context_ids_sha256'][0]==sha(np.asarray(train_ids,dtype='<i8'))
    def meta(m):
        h,n=encode(scale_id,plus,D,m,full,delta(B,step,D,C[m]))
        return dict(sha256=h,bytes=int(n))
    assert meta(ad)['sha256']==old['runs']['refined_diagonal']['sha256']
    assert meta(a)['sha256']==old['runs']['refined_protected']['sha256']
    P=np.zeros((len(X),32*G))
    P[:,:V]=softmax(X@W.T)
    tilted=grouped(P*np.exp(X@delta(B,step,D,C[diag]).T)*beta[:,None])
    def reordered(order):
        # The native refinement sweeps from the last to the first column.
        rev=order[::-1]
        m=choose(np.ascontiguousarray(X[:,rev]),np.ascontiguousarray(step[:,rev]),
                 np.ascontiguousarray(D[:,rev]),np.ascontiguousarray(first[:,rev]),
                 tilted,mask=diag[:,rev])
        return np.ascontiguousarray(m[:,np.argsort(rev)])
    candidates={'reverse':ad,'forward':reordered(np.arange(K)),
                'protected':a,'shuffled':reordered(np.random.default_rng(60217).permutation(K))}
    pools={'with_protected':['reverse','forward','protected'],
           'all_diagonal':['reverse','forward','shuffled'],'union':list(candidates)}
    print('Frozen candidates match the original fits. Selection begins.',file=sys.stderr,flush=True)
    H,_,ids=features(w,'validation',512,128)
    assert not set(ids)&set(train_ids)
    eval_ids=M.panels('test',512,seed=812)[2]
    assert sha(np.asarray(eval_ids,dtype='<i8'))==old['context_ids_sha256'][1]
    # Selection loss is the exact tangent upper bound at the reverse head.
    p0=softmax(H@W.T)
    def logerr(m):return H@delta(B,step,D,C[m])[:V].T
    z0=logerr(ad)
    Z0=(p0*np.exp(z0)).sum(axis=1)
    q0=p0*np.exp(z0)/Z0[:,None]
    baseline=np.log(Z0)-(p0*z0).sum(1)
    assert np.allclose(q0.sum(1),1.)
    def losses(z):
        ratio=(p0*np.exp(z)).sum(1)/Z0
        direct=np.log(Z0*ratio)-(p0*z).sum(1)
        diff=(q0*np.expm1(z-z0)-p0*(z-z0)).mean(0)
        group=np.pad(diff,(0,G*32-V)).reshape(G,32).sum(1)
        gap=ratio-1-np.log(ratio)
        assert gap.min()>=-1e-12
        assert abs(direct.mean()-baseline.mean()-group.sum()+gap.mean())<1.e-10
        return group,dict(kl=float(direct.mean()),linear_change=float(group.sum()),correction=float(gap.mean()))
    scores={};profiles={}
    for name,m in candidates.items():
        scores[name],values=losses(logerr(m))
        profiles[name]=dict(meta(m),selection=values)
    frozen=dict(candidates)
    for name,opts in pools.items():
        s=np.stack([scores[k] for k in opts])
        pick=s.argmin(0)
        m=np.stack([candidates[k] for k in opts])[pick,np.arange(G)]
        used=dict(zip(opts,np.bincount(pick,minlength=len(opts)).tolist()))
        g,summary=losses(logerr(m))
        assert abs(g.sum()-s.min(0).sum())<1.e-10 and g.max()<1e-12
        assert summary['kl']<=baseline.mean()+1.e-10
        frozen[name]=m
        profiles[name]=dict(meta(m),selection=summary,groups=used)
    print('Frozen group choices. New test panel begins.',file=sys.stderr,flush=True)
    del p0,z0,q0,tilted
    Y,labels,tid=features(w,'test',1024,512)
    assert not set(tid)&set(eval_ids)
    result=dict(plan_sha256=plan,selection_ids_sha256=sha(np.asarray(ids,dtype='<i8')),
                test_ids_sha256=sha(np.asarray(tid,dtype='<i8')),results=profiles)
    teacher=Y@W.T
    top=teacher.argmax(1)
    result['teacher_correct']=int((top==labels).sum())
    test={}
    for name,m in frozen.items():
        e=delta(B,step,D,C[m])[:V]
        kl=[];hit=0;agree=0
        for j in range(0,len(Y),128):
            sl=slice(j,j+128)
            d=Y[sl]@e.T
            p=softmax(teacher[sl])
            b=teacher[sl]+d
            v=logsumexp(b)-logsumexp(teacher[sl])-(p*d).sum(1)
            other=np.log((p*np.exp(d)).sum(1))-(p*d).sum(1)
            assert np.max(np.abs(v-other))<1.e-10 and v.min()>=-1e-10
            kl.extend(v.tolist())
            y=b.argmax(1);hit+=int((y==labels[sl]).sum());agree+=int((y==top[sl]).sum())
        test[name]=np.array(kl)
        profiles[name]['test']=dict(kl=float(np.mean(kl)),correct=hit,teacher_matches=agree,kl_values=kl)
    result['primary']=comparisons(test['with_protected'],test['all_diagonal'])
    result['descriptive']={k+' / '+v:comparisons(test[k],test[v]) for k,v in [
                ('union','all_diagonal'),('with_protected','reverse'),('all_diagonal','reverse'),('union','reverse')]}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main(run)
