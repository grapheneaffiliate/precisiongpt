"""Account for a finite KL difference in GPT-2 without fitting a Fisher scale.

One backward sweep, two teacher-independent packed trajectories (A, B), and
cross evaluation of each changed projection at both inputs. Local switching
and propagated input effects are symmetric. The accounting rule is not a
causal or ranking theorem. For the 48-projection fixed-auxiliary challenge.
"""
import math,sys,time,hashlib,json,csv
from pathlib import Path
h=Path(__file__).resolve().parent
w=h.parent
sys.path[:0]=[str(w/'levels'),str(w/'equaltotal'),str(Path.cwd())]
from rowcodec import M,t,np,load_extension,load,sha,combine,applicable
from paircodec import loadpairs
import torch.nn.functional as F
path=h/'data'
def restore(name):
    a=w/'equaltotal'
    b=w/'levels'
    known=name in ('affine','six','rows','matrix')
    lock=json.loads(((b if known else a)/'data/freeze.json').read_text())
    filename=Path('runtime/models')/('historical.bin'if name=='stock'else 'teacher.bin')if name in ('stock','teacher')else (b if known else a)/'models'/(name+'.bin')
    assert sha(filename)==lock['arms'][name]['sha256']
    return (load_extension if known else loadpairs if name in ('mixed','local')else load)(filename)
def dbl(a):return a if a.dtype==t.float64 else a.double()
def diff(a,b):return dbl(b)-dbl(a)
def mid(a,b):return (dbl(a)+dbl(b))*.5
def lmean(x,y):
    """The logarithmic mean of exp(x), exp(y), including the masked limit 0."""
    d=(y-x).abs()
    hi=t.maximum(x,y)
    left=d==0
    return t.where(t.isneginf(hi),0.,hi.exp()*t.where(left,1.,-t.expm1(-d)/d))
def secant_logits(a,b,ref):
    """Per-position cost difference and exact finite gradient w.r.t. logits."""
    x=dbl(a).log_softmax(-1)
    y=dbl(b).log_softmax(-1)
    z=dbl(ref).log_softmax(-1)
    r=z.exp()
    prior=(r*(z-x)).sum(-1)
    post=(r*(z-y)).sum(-1)
    L=lmean(x,y)
    price=L/L.sum(-1,keepdim=True)-r
    return prior,post,price
def center(x):return x-x.mean(-1,keepdim=True)
def renorm(u):
    return (u.square().mean(-1,keepdim=True)+1e-5).sqrt()
def layer_pull(g,a,b,scale):
    x=center(dbl(a));y=center(dbl(b))
    s=renorm(x);r=renorm(y)
    v=x+y;d=x.shape[-1]
    grad=g*dbl(scale)
    return center(.5*((1/s+1/r)*grad-v*((grad*v).sum(-1,keepdim=True)/(d*s*r*(s+r)))))
def gelu(x):
    return .5*x*(1+t.tanh(math.sqrt(2/math.pi)*(x+.044715*x.pow(3))))
def projection(wt,k,x):
    x=x.contiguous()
    return wt[k](x)+wt[k[:-6]+'bias']
def qkv(a):
    n,m,_=a.shape
    return [v.reshape(n,m,12,64).transpose(1,2)for v in a.chunk(3,dim=-1)]
def attention(a):
    n,m,_=a.shape
    q,k,v=qkv(a)
    scores=q@k.transpose(-2,-1)/8.
    scores=scores.masked_fill(t.ones((m,m),dtype=t.bool).triu(1),float('-inf'))
    return (scores.softmax(-1)@v).transpose(1,2).contiguous().reshape(n,m,768)
def att_pull(g,a,b):
    # Multilinear midpoint identities and a logarithmic-mean softmax secant.
    n,m,_=a.shape
    q,k,v=qkv(dbl(a));u,j,z=qkv(dbl(b))
    mask=t.ones((m,m),dtype=t.bool).triu(1)
    def logs(x,y):return ((x@y.transpose(-1,-2))/8).masked_fill(mask,-t.inf).log_softmax(-1)
    s=logs(q,k);r=logs(u,j)
    T=g.reshape(n,m,12,64).transpose(1,2)
    gv=(s.exp()+r.exp()).transpose(-2,-1)@T*.5
    ga=T@mid(v,z).transpose(-2,-1)
    l=lmean(s,r)
    gs=l*(ga-(l*ga).sum(-1,keepdim=True)/l.sum(-1,keepdim=True))/8
    gq=gs@mid(k,j)
    gk=gs.transpose(-1,-2)@mid(q,u)
    return t.cat([part.transpose(1,2).contiguous().reshape(n,m,768)for part in (gq,gk,gv)],-1)
def forward(x,wt):
    h0=M.start(x,wt)
    memo=[]
    def ln(x,k):
        return F.layer_norm(x,(768,),wt[k+'.weight'],wt[k+'.bias'],1.e-5)
    for i in range(12):
        base=f'h.{i}.'
        key=[base+j+'.weight'for j in M.KEYS]
        n=ln(h0,base+'ln_1')
        q=projection(wt,key[0],n)
        a=attention(q)
        v=projection(wt,key[1],a)
        y=h0+v
        l=ln(y,base+'ln_2')
        f=projection(wt,key[2],l)
        z=gelu(f)
        r=projection(wt,key[3],z)
        w=y+r
        memo.append((h0,n,q,a,v,y,l,f,z,r,w))
        h0=w
    final=ln(h0,'ln_f')
    logits=F.linear(final,wt['wte.weight'])
    return memo,final,logits
class Transport:
    def __init__(self,A,B):
        self.A=A;self.B=B
        self.aux={k for k in A if k not in M.PROJ and k not in {j[:-6]+'bias'for j in M.PROJ}}
        assert len(self.aux)==52 and all(t.equal(A[k],B[k])for k in self.aux)
        self.W={k:mid(A[k].dequant(),B[k].dequant())for k in M.PROJ}
        self.head=dbl(A['wte.weight'])
    def attribute(self,x,ref,check=False,reverse=False):
        """g maps a token's output change back to changes in an input row.
        Rank-one secant updates act per token. For attention they act on the
        entire sequence. All calls include the rounded CPU forward result.
        """
        A,B=(self.B,self.A)if reverse else (self.A,self.B)
        a,h,za=forward(x,A)
        b,j,zb=forward(x,B)
        if check:
            assert t.equal(za,M.run(x,A)) and t.equal(zb,M.run(x,B))
        T=x.numel()
        kl_a,kl_b,g=secant_logits(za,zb,ref)
        change=float((kl_b-kl_a).mean())
        e=diff(za,zb)
        term=(g*e).sum(-1)
        top_error=float((term-(kl_b-kl_a)).abs().max())
        assert top_error<1.e-11
        records={};details={};cross={}
        def project(gx,dx,amount,key,all_tokens=False):
            # Given an initial transpose-action gx=J0^T g, the correction
            # for g^T(dy-J0 dx) is rank one. No global leftover is assigned.
            dims=(-2,-1)if all_tokens else (-1,)
            rem=amount-(gx*dx).sum(dims,keepdim=True)
            denom=dx.square().sum(dims,keepdim=True)
            nz=denom>0
            assert bool((nz|(rem.abs()<1e-16)).all())
            details[key]=float(rem.abs().sum()/T)
            return gx+dx*(rem/t.where(nz,denom,1.))
        def pull(g,gx,dx,dy,key,all_tokens=False):
            dims=(-2,-1)if all_tokens else (-1,)
            return project(gx,dx,(g*dy).sum(dims,keepdim=True),key,all_tokens)
        def linear(k,g,x0,y0,x1,y1):
            # Two actual cross calls. Average the new operator's effect at
            # each endpoint. Midpoint and Broyden apply only to input effects.
            y10=projection(B,k,x0)
            y01=projection(A,k,x1)
            own=(diff(y0,y10)+diff(y01,y1))*.5
            upstream=(diff(y0,y01)+diff(y10,y1))*.5
            assert t.equal(own+upstream,diff(y0,y1)) or float((own+upstream-diff(y0,y1)).abs().max())<1e-10
            records[k]=(g*own).sum((0,1))/T
            cross[k]=float((g*own).abs().sum()/T)
            dx=diff(x0,x1)
            return pull(g,g@self.W[k],dx,upstream,k)
        def add(g,da,db,dy,k):
            # J0=[I I]. Repair the floating-point add at each token.
            x=t.cat([da,db],-1)
            v=pull(g,t.cat([g,g],-1),x,dy,k)
            return v.chunk(2,-1)
        hidden=diff(a[-1][-1],b[-1][-1])
        current=project(g@self.head,diff(h,j),term[...,None],'head')
        g=pull(current,layer_pull(current,a[-1][-1],b[-1][-1],A['ln_f.weight']),hidden,diff(h,j),'ln_f')
        for i in reversed(range(12)):
            base=f'h.{i}.'
            ops=[base+k+'.weight' for k in M.KEYS]
            p,q=a[i],b[i]
            def d(s):return diff(p[s],q[s])
            def lin(m,k,up):return linear(ops[m],up,p[k],p[k+1],q[k],q[k+1])
            def ln(k,n,up):
                j=base+'ln_'+str(n)
                return pull(up,layer_pull(up,p[k],q[k],A[j+'.weight']),d(k),d(k+1),j)
            before,gi=add(g,d(5),d(9),d(10),base+'add2')
            gi=lin(3,8,gi)
            diff_in=d(7)
            sec=d(8)/t.where(diff_in==0,1.,diff_in)
            # At equal endpoints take the analytic GELU derivative. This
            # direction affects other attributions even at zero change.
            z=dbl(p[7]);v=t.tanh(math.sqrt(2/math.pi)*(z+.044715*z.pow(3)))
            derivative=.5*(1+v+z*(1-v*v)*math.sqrt(2/math.pi)*(1+.134145*z.square()))
            gi=gi*t.where(diff_in==0,derivative,sec)
            gi=lin(2,6,gi)
            gi=ln(5,2,gi)
            prev,gi=add(before+gi,d(0),d(4),d(5),base+'add1')
            gi=lin(1,3,gi)
            gi=pull(gi,att_pull(gi,p[2],q[2]),d(2),d(3),base+'attention',True)
            gi=lin(0,1,gi)
            g=prev+ln(0,1,gi)
        assert t.equal(a[0][0],b[0][0])
        total=math.fsum(float(v.sum())for v in records.values())
        if abs(change-total)>1e-10:raise ArithmeticError((change,total))
        return dict(before=float(kl_a.mean()),after=float(kl_b.mean()),delta=change,
                    summed=total,error=abs(change-total),head_error=top_error,
                    secant_abs_correction=details,local_abs_cost=cross),records

