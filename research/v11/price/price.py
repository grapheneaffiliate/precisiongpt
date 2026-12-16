"""Exact optimization of a small categorical pair-cost table with one byte cap.

Standard Python only. All costs, sizes and interaction entries are integers.
Use 'solve input.json certificate.json' then 'check input.json certificate.json'.
Exponential worst case. An interrupted or node-limited search returns no certificate.
"""
from __future__ import annotations
from fractions import Fraction
from math import isqrt, gcd, prod
from pathlib import Path
import argparse, hashlib, itertools, json, sys


def require(condition, what):
    if not condition:
        raise ValueError(what)


def integer(x):
    return type(x) is int


def dot(a, b):
    return sum(i*j for i,j in zip(a,b,strict=True))


class Instance:
    def __init__(self, doc):
        self.data = doc
        self.budget = doc['budget']
        self.fixed = doc.get('fixed',0)
        require(integer(self.budget) and integer(self.fixed) and 0<=self.fixed<=self.budget, 'invalid byte cap')
        groups = doc['groups']
        require(isinstance(groups,list) and len(groups)>0, 'need at least one group')
        self.names = [a['name'] for a in groups]
        require(all(isinstance(n,str) and n for n in self.names) and len(set(self.names))==len(groups), 'duplicate or empty name')
        self.n = len(groups)
        self.sizes, self.unary, self.options = [], [], []
        for g in groups:
            options=g['options']
            require(len(options)>0, 'empty domain')
            b = [t['bytes'] for t in options]
            c = [t['cost'] for t in options]
            titles = [t['name'] for t in options]
            require(all(integer(k) and k>=0 for k in b) and all(integer(k) for k in c), 'integer scores and nonnegative bytes required')
            require(all(isinstance(s,str) and s for s in titles) and len(set(titles))==len(titles), 'invalid option label')
            self.sizes.append(b);self.unary.append(c);self.options.append(titles)
        self.original = tuple(tuple(range(len(o))) for o in self.options)
        self.edges = {}
        for edge in doc.get('edges',[]):
            i,j = self.names.index(edge['left']),self.names.index(edge['right'])
            t = edge['cost']
            require(i!=j and (i,j) not in self.edges and (j,i) not in self.edges, 'duplicate or diagonal edge')
            require(len(t)==len(self.options[i])and all(len(a)==len(self.options[j]) and all(integer(v) for v in a) for a in t),'interaction shape')
            self.edges[i,j]=t
        require(self.min_bytes(self.original)<=self.budget,'infeasible budget')
        self.digest=hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def min_bytes(self,dom):
        return self.fixed+sum(min(self.sizes[g][a]for a in d)for g,d in enumerate(dom))

    def size(self,x):
        return self.fixed+sum(self.sizes[g][a]for g,a in enumerate(x))

    def cost(self,x):
        return sum(self.unary[g][a]for g,a in enumerate(x))+sum(e[x[g]][x[h]]for(g,h),e in self.edges.items())

    def labels(self,x):
        return {name:self.options[g][x[g]]for g,name in enumerate(self.names)}

    def terms(self,dom,r):
        # The coefficient of an isolated switch is twice the actual change.
        # The off-diagonal element is the two-switch interaction (counted twice).
        v=[(g,a)for g,d in enumerate(dom)for a in d if a!=r[g]]
        e0=self.cost(r)
        single=[]
        for g,a in v:
            s=list(r);s[g]=a;single.append(self.cost(s)-e0)
        q=[[0]*len(v) for _ in v]
        for i,(g,a) in enumerate(v):
            q[i][i]=2*single[i]
            for j in range(i):
                h,b=v[j]
                if h==g:continue
                if (g,h) in self.edges:
                    e=self.edges[g,h]
                    z=e[a][b]-e[r[g]][b]-e[a][r[h]]+e[r[g]][r[h]]
                elif (h,g) in self.edges:
                    e=self.edges[h,g]
                    z=e[b][a]-e[b][r[g]]-e[r[h]][a]+e[r[h]][r[g]]
                else:continue
                q[i][j]=q[j][i]=z
        db=[self.sizes[g][a]-self.sizes[g][r[g]]for g,a in v]
        return v,q,db


def factor(v,q,pad):
    """Round toward negative infinity off the diagonal, for an entrywise certificate."""
    n=len(v)
    L=[[0]*n for _ in v]
    order=sorted(range(n),key=lambda a:(-q[a][a],a))
    scale=max(1,isqrt(max((abs(w)for row in q for w in row),default=1)))
    for k,i in enumerate(order):
        residual=q[i][i]-dot(L[i][:k],L[i][:k])
        pivot=max(isqrt(max(0,residual)),pad*scale//4,1)
        z={}
        for j in order[k+1:]:
            if v[i][0]==v[j][0]:continue
            y=q[i][j]-dot(L[i][:k],L[j][:k])
            z[j]=min(0,y) if pad==2 else y
            # Restrict coefficient growth even for indefinite input.
            pivot=max(pivot,(abs(z[j])+2*scale-1)//(2*scale))
        L[i][k]=pivot
        for j,y in z.items():L[j][k]=y//pivot
    return L


def lower(inst,dom,r,L,y,lam,chord,validate=True):
    """Compute twice the lower bound with arbitrary-precision rational arithmetic."""
    v,q,db=inst.terms(dom,r)
    n=len(v)
    require(len(L)==n and len(y)==n and all(len(row)==n for row in L),'factor dimension')
    require(all(integer(a)for row in L for a in row)and all(integer(a)for a in y),'integer witness')
    require(lam>=0 and type(chord)is bool,'invalid price or lattice flag')
    if validate:
        for i in range(n):
            for j in range(i):
                if v[i][0]!=v[j][0]:
                    require(dot(L[i],L[j])<=q[i][j],'negative off-group residual')
    debit=[Fraction(0)]*inst.n
    for i,(g,_) in enumerate(v):
        u=q[i][i]-dot(L[i],L[i])+2*dot(L[i],y)+lam*db[i]
        debit[g]=min(debit[g],u)
    extra=0
    if chord:
        # Every attainable column sum is an integer multiple of the column gcd.
        # Also exploit the feasible interval induced by mutual exclusion.
        for j in range(n):
            mod=0
            span=[[0,0]for _ in dom]
            for i,(g,_)in enumerate(v):
                a=L[i][j];mod=gcd(mod,a)
                span[g][0]=min(span[g][0],a);span[g][1]=max(span[g][1],a)
            lo=sum(a for a,b in span);hi=sum(b for a,b in span)
            if not mod or y[j]<=lo or y[j]>=hi:
                d=min(abs(lo-y[j]),abs(hi-y[j]))
            else:
                d=min(y[j]%mod,(-y[j])%mod)
            extra+=d*d
    return 2*inst.cost(r)-dot(y,y)-lam*(inst.budget-inst.size(r))+sum(debit)+extra


def price_steps(inst,v,q,db,L,r):
    """Generate finite price candidates. The proof depends only on checked witnesses."""
    y=[0]*len(v)
    length=[dot(s,s)for s in L]
    base=[q[i][i]-a for i,a in enumerate(length)]
    for trial in range(4):
        lines=[[(0,0)]for _ in range(inst.n)]
        for i,(g,_)in enumerate(v):lines[g].append((base[i]+2*dot(y,L[i]),db[i]))
        # For fixed y the concave multiplier problem peaks at 0 or a line crossing.
        points={Fraction(0)}
        for group in lines:
            for (a,b),(c,d)in itertools.combinations(group,2):
                if b!=d and (c-a)*(b-d)>=0:points.add(Fraction(c-a,b-d))
        def val(p):
            return sum(min(a+b*p for a,b in line)for line in lines)-p*(inst.budget-inst.size(r))
        lam=max(sorted(points),key=val)
        yield y,lam
        if not v:return
        # Approximate a continuous price by simplex-constrained coordinate steps.
        # Rounding here cannot invalidate a bound. The checker recomputes the price.
        weights=[Fraction(0)]*len(v);mass=[Fraction(0)]*inst.n
        raw=[Fraction(0)]*len(v)
        for sweep in range(2+2*trial):
            for i,(g,a)in enumerate(v):
                if not length[i]:continue
                v0=base[i]+lam*db[i]+2*dot(L[i],raw)
                step=max(-weights[i],min(1-mass[g],-v0/(2*length[i])))
                if step:
                    # Keep the proposal arithmetic small on longer runs.
                    step=Fraction(round(step*65536),65536)
                    weights[i]+=step;mass[g]+=step
                    for j,c in enumerate(L[i]):raw[j]+=step*c
        yy=[round(z)for z in raw]
        if yy==y:return
        y=yy


def child(dom,g,a):
    return dom[:g]+((a,),)+dom[g+1:]


def legal(r,dom):
    return len(r)==len(dom)and all(integer(a)and a in opts for a,opts in zip(r,dom))


def local(inst,dom,start=None):
    if start is None or not legal(start,dom)or inst.size(start)>inst.budget:
        r=[min(d,key=lambda a:(inst.sizes[g][a],inst.unary[g][a],a)) for g,d in enumerate(dom)]
    else:r=list(start)
    best=inst.cost(r)
    for it in range(8):
        changed=False
        for g,d in enumerate(dom):
            pick=r[g]
            for a in d:
                r[g]=a
                if inst.size(r)>inst.budget:continue
                cost=inst.cost(r)
                if cost<best:
                    pick=a;best=cost;changed=True
            r[g]=pick
        if not changed:break
    return tuple(r)


def solve(I,limit=50000):
    best=local(I,I.original)
    opt=I.cost(best)
    counts={'nodes':0,'infeasible':0,'price':0,'leaf':0,'split':0,'nonzero_y':0,'nonzero_byte_price':0}
    def visit(dom):
        nonlocal best,opt
        counts['nodes']+=1
        if counts['nodes']>limit:raise RuntimeError('node limit reached before certification')
        if I.min_bytes(dom)>I.budget:
            counts['infeasible']+=1
            return {'type':'infeasible'}
        r=local(I,dom,best)
        if I.cost(r)<opt:opt=I.cost(r);best=r
        if all(len(d)==1 for d in dom):
            counts['leaf']+=1
            return {'type':'singleton'}
        v,q,db=I.terms(dom,r)
        for pad in [0,1,2]:
            L=factor(v,q,pad)
            for y,lam in price_steps(I,v,q,db,L,r):
                score=lower(I,dom,r,L,y,lam,True)
                # Every possible objective is an integer.
                if score>2*(opt-1):
                    counts['price']+=1
                    counts['nonzero_y']+=int(any(y));counts['nonzero_byte_price']+=int(lam!=0)
                    return dict(type='bound',ref=r,L=L,y=y,lambda_pair=[lam.numerator,lam.denominator],chord=True)
        # Deterministic fail-first branching. The domains partition all assignments.
        spans=[0]*I.n
        for j,(g,a)in enumerate(v):
            spans[g]=max(spans[g],sum(abs(t)for t in q[j]))
        g=max((j for j,d in enumerate(dom)if len(d)>1),key=lambda j:spans[j])
        counts['split']+=1
        branches=[visit(child(dom,g,a))for a in dom[g]]
        return dict(type='split',group=g,children=branches)
    tree=visit(I.original)
    cert=dict(version=1,problem=I.digest,winner=list(best),labels=I.labels(best),bytes=I.size(best),
              cost=opt,counts=counts,assignments=prod(map(len,I.original)),proof=tree)
    check(I,cert)
    return cert


def check(I,cert):
    require(cert.get('version')==1 and cert['problem']==I.digest,'problem fingerprint mismatch')
    winner=cert['winner']
    require(legal(winner,I.original),'invalid assignment')
    require(I.size(winner)==cert['bytes']<=I.budget,'wrong size')
    require(I.labels(winner)==cert['labels'],'wrong labels')
    target=I.cost(winner)
    require(integer(cert['cost'])and target==cert['cost'],'wrong cost')
    counts={'nodes':0,'infeasible':0,'price':0,'leaf':0,'split':0,'nonzero_y':0,'nonzero_byte_price':0}
    def validate(dom,node):
        counts['nodes']+=1
        kind=node['type']
        if kind=='infeasible':
            require(I.min_bytes(dom)>I.budget,'feasible branch')
            counts['infeasible']+=1
        elif kind=='singleton':
            require(all(len(d)==1 for d in dom),'missing choices')
            r=[d[0]for d in dom]
            require(I.cost(r)>=target or I.size(r)>I.budget,'cheaper assignment found')
            counts['leaf']+=1
        elif kind=='split':
            g=node['group'];subs=node['children']
            require(integer(g)and 0<=g<I.n and len(dom[g])>1,'invalid partition')
            require(len(subs)==len(dom[g]),'partition incomplete')
            counts['split']+=1
            for a,s in zip(dom[g],subs,strict=True):validate(child(dom,g,a),s)
        else:
            require(kind=='bound'and legal(node['ref'],dom),'unknown witness')
            num,den=node['lambda_pair']
            require(integer(num)and integer(den)and num>=0 and den>0,'byte price')
            score=lower(I,dom,node['ref'],node['L'],node['y'],Fraction(num,den),node['chord'])
            require(score>2*(target-1),'lower bound too small')
            counts['price']+=1
            counts['nonzero_y']+=int(any(node['y']));counts['nonzero_byte_price']+=int(num!=0)
    validate(I.original,cert['proof'])
    require(counts==cert['counts']and cert['assignments']==prod(map(len,I.original)),'incorrect counts')
    return True


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('action',choices=['solve','check'])
    a.add_argument('instance',type=Path)
    a.add_argument('certificate',type=Path)
    a.add_argument('--limit',type=int,default=50000)
    p=a.parse_args()
    inst=Instance(json.loads(p.instance.read_text()))
    if p.action=='solve':
        require(p.certificate.resolve()!=p.instance.resolve(),'output must differ from input')
        cert=solve(inst,p.limit)
        p.certificate.write_text(json.dumps(cert,indent=2)+'\n')
    else:
        cert=json.loads(p.certificate.read_text())
        check(inst,cert)
    print(json.dumps({k:v for k,v in cert.items()if k!='proof'},indent=2))
if __name__=='__main__':main()

