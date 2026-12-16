"""Equal-budget follow-up. Rebuilds and verifies the previous four candidates."""
from head import *
from selector import choose as select_groups

def compare(x,y):
    rng=np.random.default_rng(19492)
    vals=[]
    for j in range(100):
        idx=rng.integers(len(x),size=(200,len(x)))
        vals.extend(x[idx].sum(1)/y[idx].sum(1))
    return dict(ratio=float(x.mean()/y.mean()),interval=np.quantile(vals,[.0125,.9875]).tolist(),
                wins=int((x<y).sum()),losses=int((x>y).sum()))

def run(w,X,W,full,scale_id,step,plus,D,B,first,beta,diag,ad,a,train_ids):
    plan=sha(np.fromfile(here/'four_plan.md',dtype='u1'))
    assert plan=='1002b0571ec2e076321d299dc584fa837f48092206ec27c02d0d60c5bc2fe701'
    old=json.loads((here/'pool.json').read_text())
    report={'plan_sha256':plan,'results':{},'diagnostics':{}}
    def meta(m):
        h,n=encode(scale_id,plus,D,m,full,delta(B,step,D,C[m]))
        return dict(sha256=h,bytes=int(n))
    P=np.zeros((len(X),32*G))
    P[:,:V]=softmax(X@W.T)
    tilted=grouped(P*np.exp(X@delta(B,step,D,C[diag]).T)*beta[:,None])
    def reordered(order):
        rev=order[::-1]
        m=choose(np.ascontiguousarray(X[:,rev]),np.ascontiguousarray(step[:,rev]),
                 np.ascontiguousarray(D[:,rev]),np.ascontiguousarray(first[:,rev]),
                 tilted,mask=diag[:,rev])
        return np.ascontiguousarray(m[:,np.argsort(rev)])
    pool={'reverse':ad,'forward':reordered(np.arange(K)),
          'shuffled':reordered(np.random.default_rng(60217).permutation(K)),
          'protected':a,'extra':reordered(np.random.default_rng(60218).permutation(K))}
    for tag,m in pool.items():
        rec=meta(m)
        if tag!='extra':assert rec['sha256']==old['results'][tag]['sha256']
        report['results'][tag]=rec
    print('Four candidate hashes match. Fifth fit frozen.',file=sys.stderr,flush=True)
    H,_,ids=features(w,'validation',512,128)
    assert sha(np.asarray(ids,dtype='<i8'))==old['selection_ids_sha256']
    px=softmax(H@W.T)
    def groups(u):
        return np.pad(u,((0,0),(0,32*G-V))).reshape(len(H),G,32).sum(-1)
    expo={};linear={}
    for name,m in pool.items():
        d=H@delta(B,step,D,C[m])[:V].T
        expo[name]=groups(px*np.exp(d));linear[name]=groups(px*d)
        value=float((np.log(expo[name].sum(1))-linear[name].sum(1)).mean())
        report['results'][name]['selection_kl']=value
        if name!='extra':assert abs(value-old['results'][name]['selection']['kl'])<1.e-9
    final=dict(pool)
    for label,last in [('protected_menu','protected'),('ordinary_menu','extra')]:
        opts=['reverse','forward','shuffled',last]
        A=np.stack([expo[tag] for tag in opts])
        L=np.stack([linear[tag] for tag in opts])
        for mode in ['one','iterated']:
            y,trace=select_groups(A,L,**(dict(start=0,max_steps=1) if mode=='one' else {}))
            key=label+'_'+mode
            trace['order']=opts
            trace['single_best']=opts[trace['best']]
            report['diagnostics'][key]=trace
            m=np.stack([pool[tag] for tag in opts])[y,np.arange(G)]
            rec=meta(m)
            if key=='protected_menu_one':
                assert rec['sha256']==old['results']['union']['sha256']
            direct=H@delta(B,step,D,C[m])[:V].T
            err=float(np.mean(np.log((px*np.exp(direct)).sum(1))-(px*direct).sum(1)))
            assert abs(err-trace['kl'])<1e-10
            rec.update(groups=dict(zip(opts,np.bincount(y,minlength=4).tolist())),selection_kl=err)
            report['results'][key]=rec
            final[key]=m
    print('All heads frozen. Scoring new test contexts.',file=sys.stderr,flush=True)
    del px,direct,expo,linear,tilted
    Y,labels,tid=features(w,'test',1024,1536)
    earlier=M.panels('test',1536,seed=812)[2]
    assert sha(np.asarray(earlier[512:],dtype='<i8'))==old['test_ids_sha256']
    assert not set(tid)&set(earlier)
    report['test_ids_sha256']=sha(np.asarray(tid,dtype='<i8'))
    teacher=Y@W.T
    top=teacher.argmax(1)
    report['teacher_correct']=int((top==labels).sum())
    scores={}
    for name,m in final.items():
        e=delta(B,step,D,C[m])[:V]
        kl=[];hits=0;agree=0
        for j in range(0,len(Y),128):
            sl=slice(j,j+128);p=softmax(teacher[sl])
            d=Y[sl]@e.T;logits=teacher[sl]+d
            v=logsumexp(logits)-logsumexp(teacher[sl])-(p*d).sum(1)
            check=np.log((p*np.exp(d)).sum(1))-(p*d).sum(1)
            assert np.max(np.abs(check-v))<1.e-10 and v.min()>=-1.e-10
            kl.extend(v.tolist())
            pred=logits.argmax(1)
            hits+=int((pred==labels[sl]).sum());agree+=int((pred==top[sl]).sum())
        scores[name]=np.array(kl)
        report['results'][name]['test']=dict(kl=float(np.mean(kl)),correct=hits,teacher_matches=agree,kl_values=kl)
    base=report['diagnostics']['ordinary_menu_iterated']['single_best']
    report['protection_contrast']=compare(scores['protected_menu_one'],scores['ordinary_menu_one'])
    report['selection_contrast']=compare(scores['ordinary_menu_iterated'],scores[base])
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main(run)
