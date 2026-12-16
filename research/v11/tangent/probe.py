"""Directional Fisher at true teacher inputs vs actual end-to-end KL."""
from pathlib import Path
import sys,csv,json,math,time
h=Path(__file__).resolve().parent
root=h.parent
sys.path.insert(0,str(root/'secant'))
from transport import M,t,np,F,sha,restore,projection,diff,dbl
from torch.func import jvp,vmap
out=h/'data'
arms=['stock','mixed','rows']
def baseline(k):
    return root/('levels'if k=='rows'else'equaltotal')/'data/wiki'/(k+'.csv')
def read(k):
    with baseline(k).open(newline='')as f:return list(csv.DictReader(f))[:24]
class Perturb(M.Packed):
    """Affine teacher layer with an additive, constant source direction."""
    def __init__(self,weight,bias,delta):
        self.weight=weight;self.bias=bias;self.delta=delta
    def __call__(self,x):return F.linear(x,self.weight,self.bias)+self.delta
def meanKL(logp,p,z):return float((p*(logp-dbl(z).log_softmax(-1))).sum(-1).mean())
def quad(p,v):
    # shape (...,length,vocab); one mean quadratic per leading batch.
    y=dbl(v)
    centered=y-(p*y).sum(-1,keepdims=True)
    return .5*(p*centered.square()).sum(-1).mean(-1)
def per_prompt(W,B,error,x,check):
    u=M.start(x,W)
    states=[u];effects={}
    def collect(key,y):
        label=key[:-6]+'bias'
        ref=F.linear(y,W[key],W[label])
        residual=projection(B,key,y)-ref
        weight=F.linear(y,error[key],B[label]-W[label])
        effects[key]=t.stack([weight,residual],0)
    for i in range(12):states.append(M.block(states[-1],W,i,observer=collect))
    assert len(effects)==48
    def finish(y):return F.layer_norm(y,(768,),W['ln_f.weight'],W['ln_f.bias'],1e-5)
    z0=M.finish(states[-1],W,slice(None))[0]
    head=W['wte.weight']
    logp=dbl(z0).log_softmax(-1);p=logp.exp()
    full=M.run(x,B)[0]
    record=dict(kl=meanKL(logp,p,full),endpoint=float(quad(p,diff(z0,full))))
    isolated=[]
    for i in range(12):
        v=M.block(states[i],B,i)
        for j in range(i+1,12):v=M.block(v,W,j)
        z=M.finish(v,W,slice(None))[0]
        isolated.append(meanKL(logp,p,z))
    record.update(isolated=sum(isolated),isolated_terms=isolated)
    def path(coeff):
        C=W.copy()
        for k,idx in M.PROJ.items():
            label=k[:-6]+'bias'
            v=effects[k]
            C[k]=Perturb(W[k],W[label],v[0]*coeff[0,idx]+v[1]*coeff[1,idx])
            C[label]=t.zeros_like(W[label])
        start=u
        for j in range(12):start=M.block(start,C,j)
        return finish(start)[0]
    zero=t.zeros(2,12)
    assert t.equal(path(zero),finish(states[-1])[0])
    def push(d):return jvp(path,(zero,),(d,))[1]
    basis=t.eye(24).reshape(24,2,12)
    tangent=vmap(push,chunk_size=6)(basis)
    assert tangent.shape==(24,64,768)and t.isfinite(tangent).all()
    for j,k in enumerate(('weight','operator')):
        part=tangent[12*j:12*(j+1)]
        joint=part.sum(0)
        if check:
            full_dir=push(basis[12*j:12*(j+1)].sum(0))
            rel=float((full_dir-joint).norm()/full_dir.norm())
            assert rel<2e-5,rel
            record[k+'_joint_residual']=rel
            if not j:
                # A second, direct parameter-space derivative. No injected sources.
                def weight_path(scale):
                    z=u
                    C=W.copy()
                    for proj in M.PROJ:
                        bias=proj[:-6]+'bias'
                        C[proj]=W[proj]+scale*error[proj]
                        C[bias]=W[bias]+scale*(B[bias]-W[bias])
                    for n in range(12):z=M.block(z,C,n)
                    return finish(z)[0]
                exact=jvp(weight_path,(t.tensor(0.),),(t.tensor(1.),))[1]
                relative=float((exact-joint).norm()/exact.norm())
                assert relative<2.e-5,relative
                record['weight_direct_residual']=relative
        add=[]
        for start in range(0,12,3):add.extend(quad(p,part[start:start+3]@head.T).tolist())
        record[k+'_terms']=add
        record[k+'_add']=sum(add)
        record[k+'_joint']=float(quad(p,joint@head.T))
    return record
def main():
    assert M.THREADS==4
    W=restore('teacher')
    x,_,ids=M.panels('test',24,4000)
    m=dict(count=24,ids=ids,program=sha(h/'probe.py'),plan=sha(h/'plan.txt'),
           sources={k:sha(baseline(k))for k in arms})
    out.mkdir(exist_ok=True)
    save=out/'results.json';obs=dict(design=m,measurements={k:[]for k in arms})
    quick='--one'in sys.argv
    if save.exists()and not quick:
        obs=json.loads(save.read_text());assert obs['design']==m
    t0=time.monotonic()
    for k in arms:
        a=read(k)
        assert ids==[int(z['window_id'])for z in a]
        B=restore(k)
        error={key:B[key].dequant()-W[key]for key in M.PROJ}
        for j in range(len(obs['measurements'][k]),len(x)):
            r=per_prompt(W,B,error,x[j:j+1],j==0)
            assert abs(r['kl']-float(a[j]['KL_nats']))<1.e-11,(r['kl'],a[j])
            if quick:
                print({name:v for name,v in r.items()if not isinstance(v,list)});return
            obs['measurements'][k].append(r)
            temp=save.with_suffix('.partial')
            temp.write_text(json.dumps(obs,indent=2,allow_nan=False)+'\n');temp.replace(save)
            print(k,j+1,round(time.monotonic()-t0,2),flush=True)
        del B,error
if __name__=='__main__':main()

