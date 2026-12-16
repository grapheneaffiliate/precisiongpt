"""Deterministic rank grouping and square-root probability grids.

The full record is 16+n bytes. This variant was developed after the PGR2
and PGR3 test panels. Its quality comparisons on them are exploratory.
"""
import numpy as np
import math,struct,sys
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'norm'))
from rank import labels_decode,labels_encode,require,H
sys.path.insert(0,str(ROOT.parent/"inverse"))
from verify import LN2,GUARD,lower_log
import radix

GROUP=struct.Struct('<ffB')
def choices():
    allc=set(range(1,97))
    for j in range(106,257):
        k=round(2**(j/16))
        require((2*k-1)**16<1<<(16+j)<(2*k+1)**16)
        allc.add(k)
    return tuple(sorted(allc))
GRID=choices()
MAXC=len(GRID)
assert MAXC<256 and GRID[-1]==65536
@lru_cache(MAXC)
def log2_bound(c):
    a=lower_log(c)
    return a,a+GUARD

def length(m,c):
    if c&(c-1)==0:return m*(c.bit_length()-1)
    lo,hi=log2_bound(c)
    # A non-dyadic integer power is never a power of two.
    a=m*lo//(LN2+GUARD)
    b=(m*hi)//LN2
    return a+1 if a==b else radix.size(m,c)

@lru_cache(10000)
def fees(m):return np.fromiter((length(m,c)for c in GRID),np.int64)

def frontier(v,rate,active,limit):
    # A feasible parent schedule and a lower price bound.
    lo=0.;hi=max(np.ptp(x)for x in v)
    if hi==0:return [0]*len(rate),limit
    best=np.inf;lower=-np.inf
    source=np.array([len(r)for r in rate]);ix=np.arange(len(rate))
    shape=(len(rate),max(source))
    w=np.full(shape,np.inf);r=np.zeros(shape,np.int64)
    for j,(a,b)in enumerate(zip(v,rate)):
        w[j,:len(a)]=a;r[j,:len(b)]=b
    for _ in range(90):
        fee=(lo+hi)*.5
        tab=w+r*fee
        sel=np.argmin(tab,1)
        m=tab[ix,sel]
        val=m.sum()-limit*fee
        if val>lower:lower=val;gap=tab-m[:,None]
        if int(r[ix,sel].sum())>limit:lo=fee
        else:
            hi=fee
            best=min(best,w[ix,sel].sum())
    require(math.isfinite(best))
    ok=[np.flatnonzero(g<=best-lower+1.e-14*max(1.e-18,abs(best),abs(lower)))for g in gap]
    base=sum(int(rate[i][entries].min())for i,entries in enumerate(ok))
    budget=limit-base
    require(budget>=0)
    arrays=[];prev=np.array([0.])
    for j,entry in enumerate(ok):
        shift=int(rate[j][entry].min())
        length=min(budget+1,len(prev)+int(rate[j][entry].max()-shift))
        now=np.full(length,np.inf)
        choices=np.full(length,255,np.uint8)
        for k in entry:
            offset=int(rate[j][k])-shift
            extent=min(len(prev),length-offset)
            if extent<=0:continue
            view=slice(offset,offset+extent)
            alt=prev[:extent]+v[j][k]
            take=alt<now[view]
            np.copyto(now[view],alt,where=take)
            np.copyto(choices[view],np.uint8(k),where=take)
        arrays.append((choices,shift))
        prev=now
    pos=int(np.argmin(prev));require(np.isfinite(prev[pos]))
    padding=budget-pos
    out=[]
    for j in range(len(arrays)-1,-1,-1):
        choice,m=arrays[j]
        h=int(choice[pos]);require(h<len(active[j]))
        out.append(int(active[j][h]))
        pos-=int(rate[j][h])-m
    require(pos==0)
    return out[::-1],padding

def point(x,c):
    if c==1:return 1.,np.zeros(len(x),np.int64),np.ones_like(x)
    u=float(x.min())
    d=(1.-u)/c*.5*max(0.,1.-c/len(x))
    peak=1.-d
    amin=max((u+d)/peak,0.3/(c-0.7))
    a=float(np.float32(amin))
    if a>=1:return 1.,np.zeros(len(x),np.int64),np.ones_like(x)
    index=np.floor(np.maximum(0.,(x/peak-a))*((c-1)/(1-a))+.5).astype(np.int64)
    np.minimum(index,c-1,out=index)
    v=(a+index*((1.-a)/(c-1)))**2
    return a,index,v


@dataclass
class Node:
    start:int
    end:int
    path:tuple
    mass:float
    span:float
    p:object
    left:int=0
    right:int=0
    @property
    def m(self):return self.end-self.start

def split(a,b,path,n):
    # Search a finite tree, deeper near the highest-probability symbols.
    m=b-a
    return m>2 and (len(path)<5 or a<3*m or (b==n and len(path)<7))

def hierarchy(y):
    nodes=[]
    def make(a,b,path):
        p=y[a:b]
        i=len(nodes)
        v=Node(a,b,path,math.fsum(p),math.sqrt(p[0])-math.sqrt(p[-1]),p)
        nodes.append(v)
        if split(a,b,path,len(y)):
            m=(a+b)//2
            v.left=make(a,m,path+(0,))
            v.right=make(m,b,path+(1,))
        return i
    make(0,len(y),())
    require(len(nodes)<=509)
    return nodes

def choose(nodes,costs,rates,n):
    # For a fixed fee, compare each unsplit leaf with its two best children.
    d=len(nodes);width=max(map(len,costs))
    values=np.full((d,width),np.inf);lengths=np.zeros((d,width),np.int64)
    for i,(f,v)in enumerate(zip(costs,rates)):
        values[i,:len(f)]=f
        lengths[i,:len(v)]=v+8*GROUP.size+1
    lo=0.;hi=max(1.,max(map(max,costs)))
    pos=np.arange(d);best=-np.inf
    feasible=None
    links=[(j,v.left,v.right,v.m+1)for j,v in reversed(list(enumerate(nodes)))if v.left]
    for _ in range(90):
        price=(lo+hi)*.5
        z=values+price*lengths
        opt=np.argmin(z,axis=1)
        rate=lengths[pos,opt];base=z[pos,opt]
        tree=[False]*d
        for j,a,b,extra in links:
            comb=base[a]+base[b]+price*extra
            if comb<base[j]:
                rate[j]=rate[a]+rate[b]+extra
                base[j]=comb
                tree[j]=True
        best=max(best,float(base[0]-8*n*price))
        if rate[0]<=8*n:
            hi=price;feasible=(opt,tree)
        else:lo=price
    require(feasible is not None)
    return feasible[0],feasible[1],best

def branches(nodes,flags):
    chosen=[];tree=[]
    def rec(i):
        tree.append(int(flags[i]))
        if flags[i]:
            rec(nodes[i].left);rec(nodes[i].right)
        else:chosen.append(i)
    rec(0)
    return chosen,np.array(tree,np.uint8)

def menus(nodes,n,width):
    pos=np.maximum(.5,np.asarray(GRID,np.float64))
    proxy=[v.m*v.span**2/(6*pos**2) for v in nodes]
    rates=[fees(v.m)for v in nodes]
    ix,_,_=choose(nodes,proxy,rates,n)
    active=[]
    for j,v in enumerate(nodes):
        i=int(ix[j])
        if v.span==0:a=np.array([0])
        else:
            a=np.unique([0,1,*range(max(i-width,0),min(i+width+1,MAXC))])
        active.append(a)
    return active

def prepare(p,width=10,with_info=False):
    n=len(p)
    order=np.argsort(-p,kind='stable')
    nodes=hierarchy(p[order])
    active=menus(nodes,n,width)
    rates=[];costs=[]
    for sub,indices in zip(nodes,active):
        x=np.sqrt(sub.p/sub.p[0])
        y=sub.p/sub.p[0]
        row=[]
        for k in indices:
            a,idx,v=point(x,GRID[k])
            err=v/y-1
            avg=sub.p@err/sub.mass
            val=sub.mass*math.log1p(avg)-sub.p@np.log1p(err)
            row.append(max(val,0.))
        costs.append(np.array(row))
        rates.append(fees(sub.m)[indices])
    _,flags,lower=choose(nodes,costs,rates,n)
    chosen,tree=branches(nodes,flags)
    paths=[nodes[j].path for j in chosen]
    labels=sum(nodes[j].m*len(nodes[j].path)for j in chosen)
    budget=8*(n-len(chosen)*GROUP.size)-labels-len(tree)
    choices,pad=frontier(*[[a[j]for j in chosen]for a in (costs,rates,active)],budget)
    out=[];res=np.empty_like(p)
    lab=np.empty(n,np.uint8)
    total=0.
    for j,(h,k)in enumerate(zip(chosen,choices)):
        sub=nodes[h]
        total+=costs[h][int(np.flatnonzero(active[h]==k)[0])]
        a,digits,val=point(np.sqrt(sub.p/sub.p[0]),GRID[k])
        mass=float(np.float32(max(sub.mass,2.**-126)))
        origin=order[sub.start:sub.end]
        lab[origin]=j
        res[origin]=val*(mass/math.fsum(val))
        out.append((mass,a,k,digits[np.argsort(origin)]))
    if with_info:return dict(groups=len(chosen),lower=lower,upper=total,bits=labels,pad=pad)
    return lab,out,pad,res/math.fsum(res),paths,tree

def stream(lab,groups,paths,tree):
    n=len(lab)
    labels=labels_encode(lab,paths)
    header=bytearray(H.pack(b'PGR4',n,4,len(groups),0,len(labels)))
    fields=[tree,labels]
    for lm,a,k,q in groups:
        header+=GROUP.pack(lm,a,k)
        fields.append(radix.digits(q,GRID[k]))
    raw=np.packbits(np.concatenate(fields),bitorder='little').tobytes()
    extra=H.size+n-len(header)-len(raw)
    require(extra>=0)
    return bytes(header)+raw+bytes(extra)

def read(b):
    require(len(b)>=H.size)
    magic,n,ver,g,res,l=H.unpack_from(b)
    require((magic,ver,res)==(b'PGR4',4,0)and len(b)==H.size+n and 2048<=n<=1<<20)
    require(1<=g<=255 and g*GROUP.size<n and l<=8*n)
    bits=np.unpackbits(np.frombuffer(b,np.uint8,offset=H.size+GROUP.size*g),bitorder='little')
    sizes=[];paths=[];pos=0
    def walk(start,stop,path):
        nonlocal pos
        require(pos<len(bits) and pos<2*g-1)
        pos+=1
        if bits[pos-1]:
            require(split(start,stop,path,n))
            m=(start+stop)//2
            walk(start,m,path+(0,));walk(m,stop,path+(1,))
        else:
            sizes.append(stop-start);paths.append(path)
    walk(0,n,())
    require(len(sizes)==g and pos==2*g-1 and sum(m*len(p)for m,p in zip(sizes,paths))==l)
    require(pos+l<=len(bits))
    lab=labels_decode(bits[pos:pos+l],paths,sizes)if g>1 else np.zeros(n,np.uint8)
    pos+=l;seq=[]
    for i,m in enumerate(sizes):
        mass,a,k=GROUP.unpack_from(b,H.size+GROUP.size*i)
        require(2.**-126<=mass<=1 and 2.**-18<=a<=1 and k<MAXC)
        c=GRID[k]
        end=pos+radix.size(m,c)
        require(end<=len(bits))
        z=radix.undigits(bits[pos:end],m,c)
        seq.append((mass,a,k,z))
        pos=end
    require(not bits[pos:].any())
    require(abs(math.fsum(m for m,a,k,z in seq)-1)<1.e-5)
    return lab,seq,len(bits)-pos

def decode(b):
    lab,seq,_=read(b)
    q=np.empty(len(lab),np.float64)
    for j,(lm,a,h,z)in enumerate(seq):
        c=GRID[h]
        v=(a+z*((1-a)/(c-1)))**2 if c>1 else np.ones(len(z),np.float64)
        q[lab==j]=v*(lm/math.fsum(v))
    s=math.fsum(q)
    require(abs(s-1)<1.e-5 and q.min()>0)
    return q/s

def encode(p):
    x=np.asarray(p,dtype=np.float64)
    require(x.ndim==1 and 2048<=x.size<=1<<20 and np.isfinite(x).all()and x.min()>0 and abs(math.fsum(x)-1)<1.e-10)
    require(math.log(x.max()/x.min())<=100)
    lab,groups,pad,expect,paths,tree=prepare(x)
    b=stream(lab,groups,paths,tree)
    require(np.array_equal(expect,decode(b)))
    return b
