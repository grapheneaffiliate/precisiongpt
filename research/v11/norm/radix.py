"""Full-support cache with arbitrary group alphabet sizes and exact storage lengths.

Each group of m integers in [0,C) uses exactly (C**m-1).bit_length() bits.
No side table is needed to identify the order of the original vocabulary.
"""
from functools import lru_cache
import math
import numpy as np
from rank import H,GROUP,band,layout,labels_encode,labels_decode,require,budget

def choices():
    out=set(range(1,65))
    for i in range(48,129):
        a=round(2**(i/8))
        require((2*a-1)**8<1<<(8+i)<(2*a+1)**8)
        out.add(a)
    return tuple(sorted(out))
ALPH=choices()
POW2=tuple(ALPH.index(1<<b)for b in range(17))
K=len(ALPH)
assert K<=256
@lru_cache(2048)
def size(n,c):
    if c&(c-1)==0:return n*(c.bit_length()-1)
    return (c**n-1).bit_length()

def digits(q,c):
    m=len(q)
    require(1<=c<=65536 and q.min()>=0 and q.max()<c)
    if c==1:return np.empty(0,np.uint8)
    if c&(c-1)==0:
        w=c.bit_length()-1
        return ((q[:,None]>>np.arange(w))&1).astype(np.uint8).ravel()
    length=size(m,c)
    # Little-endian digits within each group. Balanced conversion avoids
    # the quadratic multiply-add loop for long vocabularies.
    z=list(map(int,q));base=c
    while len(z)>1:
        if len(z)&1:z.append(0)
        z=[u+base*v for u,v in zip(z[::2],z[1::2])]
        if len(z)>1:base*=base
    data=z[0].to_bytes((length+7)//8,'little')
    return np.unpackbits(np.frombuffer(data,np.uint8),bitorder='little')[:length]

def undigits(bits,n,c):
    require(len(bits)==size(n,c))
    if c==1:return np.zeros(n,dtype=np.int64)
    if c&(c-1)==0:
        w=c.bit_length()-1
        return bits.reshape(n,w)@(1<<np.arange(w))
    u=int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    require(u<c**n,'Invalid base-C code')
    table=[c]
    while 1<<len(table)<n:table.append(table[-1]**2)
    a=[u]
    for base in reversed(table):
        b=[]
        for x in a:
            v,w=divmod(x,base);b.extend((w,v))
        a=b
    return np.fromiter(a[:n],np.int64,n)

def stream(labels,mass,steps,ks,values):
    n=len(labels);sizes,paths,count,free=layout(n)
    header=bytearray(H.pack(b'PGR2',n,2,len(sizes),0,count))
    parts=[labels_encode(labels,paths)]
    for i,s in enumerate(sizes):
        header+=GROUP.pack(mass[i],steps[i],ks[i])
        require(s==len(values[i]))
        parts.append(digits(values[i],ALPH[ks[i]]))
    used=np.concatenate(parts)
    require(len(parts[0])==count and 0<=free+count-len(used)<8)
    packet=bytes(header)+np.packbits(used,bitorder='little').tobytes()
    require(len(packet)==H.size+n)
    return packet

def read(record):
    require(len(record)>=H.size)
    magic,n,ver,g,res,nlab=H.unpack_from(record)
    require((magic,ver,res)==(b'PGR2',2,0)and len(record)==H.size+n)
    sizes,paths,count,free=layout(n)
    require(g==len(sizes)and count==nlab)
    bits=np.unpackbits(np.frombuffer(record,dtype=np.uint8,offset=H.size+GROUP.size*g),bitorder='little')
    labels=labels_decode(bits[:count],paths,sizes)
    pos=count;mass=[];steps=[];ks=[];values=[]
    for i,s in enumerate(sizes):
        m,d,k=GROUP.unpack_from(record,H.size+GROUP.size*i)
        require(0<m<=1+1e-10 and 0<=k<K and 0<=d<=101 and d*(ALPH[k]-1)<=101)
        if ALPH[k]==1:require(d==0)
        lim=pos+size(s,ALPH[k])
        require(lim<=len(bits))
        values.append(undigits(bits[pos:lim],s,ALPH[k]))
        pos=lim;mass.append(m);steps.append(d);ks.append(k)
    require(len(bits)-pos<8 and not bits[pos:].any()and abs(math.fsum(mass)-1)<1.e-10)
    return labels,mass,steps,ks,values

def decode(record):
    labels,mass,steps,ks,values=read(record)
    v=np.empty(len(labels),np.float64)
    for i,a in enumerate(values):
        w=np.exp(-steps[i]*a)
        v[labels==i]=mass[i]*(w/math.fsum(w))
    require(v.min()>0 and abs(math.fsum(v)-1)<1e-10)
    return v/math.fsum(v)

def permute(record,index):
    """Reindex the complete packet without the source scores or a new fit."""
    labels,mass,steps,ks,values=read(record)
    require(np.array_equal(np.sort(index),np.arange(labels.size)))
    z=np.empty(len(labels),np.int64)
    for i,a in enumerate(values):z[labels==i]=a
    y=z[index];lab=labels[index]
    return stream(lab,mass,steps,ks,[y[lab==i]for i in range(len(values))])

def exact_dp(costs,rates,limit,keep):
    # Dense budget values over the surviving per-group alphabets.
    active=np.zeros(1);base=0;history=[]
    for v,r,options in zip(costs,rates,keep):
        minimum=min(r[j]for j in options)
        base+=minimum
        n=min(limit-base+1,active.size+max(r[j]for j in options)-minimum)
        require(n>0)
        current=np.full(n,np.inf,dtype=np.float64)
        selection=np.full(n,255,np.uint8)
        for j in options:
            delay=int(r[j]-minimum);length=min(active.size,n-delay)
            if length<=0:continue
            sl=slice(delay,delay+length)
            t=active[:length]+v[j]
            replace=t<current[sl]
            np.copyto(current[sl],t,where=replace)
            np.copyto(selection[sl],np.uint8(j),where=replace)
        active=current;history.append((selection,minimum))
    start=max(0,limit-base-7)
    require(start<active.size)
    k=start+int(np.argmin(active[start:]))
    pad=limit-base-k
    require(np.isfinite(active[k]))
    val=float(active[k]);out=[]
    for i in reversed(range(len(history))):
        selection,minimum=history[i]
        j=int(selection[k]);require(j<K)
        out.append(j)
        k-=int(rates[i,j]-minimum)
    require(k==0 and pad in range(8))
    return val,out[::-1],int(pad)

def select(sizes,costs,limit,prune=True):
    rates=np.array([[size(int(n),c)for c in ALPH]for n in sizes],dtype=np.int64)
    v=np.array(costs,dtype=np.float64)
    require(v.shape==rates.shape and np.all(np.isfinite(v)))
    if not prune:return exact_dp(v,rates,limit,[list(range(K))for _ in sizes])
    # Any feasible integer-power schedule supplies an upper bound. A
    # Lagrange price is used only to eliminate options above this bound.
    base,b,_=budget(sizes,v[:,POW2],limit)
    best=-math.inf
    lo=0.;hi=max(1.,float(np.max(v)-np.min(v))+1)
    for _ in range(75):
        price=(lo+hi)*.5
        z=v+price*rates
        ids=z.argmin(1)
        loss=float(z.min(1).sum()-price*limit)
        if loss>best:
            best=loss;penalty=z-z.min(1)[:,None]
        if int(rates[np.arange(len(sizes)),ids].sum())<=limit:hi=price
        else:lo=price
    margin=1.e-12*max(1.,abs(base),abs(best))
    keep=[np.flatnonzero(row<=base-best+margin).tolist()for row in penalty]
    require(all(POW2[t]in row for t,row in zip(b,keep)))
    return exact_dp(v,rates,limit,keep)

def prepare(source,with_nearest=False):
    x=np.asarray(source,dtype=np.float64)
    require(x.ndim==1 and np.all(np.isfinite(x))and x.min()>0 and abs(math.fsum(x)-1)<1.e-10)
    require(float(np.log(x.max())-np.log(x.min()))<=100,'Log span exceeds the format')
    n=x.size;sizes,paths,labelcount,limit=layout(n)
    labels=np.empty(n,np.uint8)
    order=np.argsort(-x,kind='stable')
    parts=[];mass=[]
    modes=2 if with_nearest else 1
    costs=np.empty((modes,len(sizes),K))
    j=0
    for i,m in enumerate(sizes):
        idx=np.sort(order[j:j+m]);j+=m
        labels[idx]=i
        w=math.fsum(x[idx])
        p=x[idx]/w
        mass.append(w);parts.append(p)
        for k,c in enumerate(ALPH):
            costs[0,i,k]=w*band(p,0,True,c)[0]
            if with_nearest:costs[1,i,k]=w*band(p,0,False,c)[0]
    return sizes,labels,mass,parts,costs,limit,labelcount

def pack(prepared,rule='measured',prune=True):
    sizes,labels,mass,parts,costs,limit,labelcount=prepared
    require(rule in ('measured','cubic','nearest','powers'))
    near=rule=='nearest'
    v=costs[int(near)].copy()
    if rule=='cubic':
        # Fit exactly at the measured 16-level point. Zero bits uses
        # its own cost because the finite-rate formula diverges there.
        v[:,1:]=np.maximum(v[:,ALPH.index(16):ALPH.index(16)+1],0)*(15/(np.array(ALPH[1:])-1))**2
    if rule=='powers':
        val,b,pad=budget(sizes,v[:,POW2],limit)
        ks=[POW2[t]for t in b]
    else:
        val,ks,pad=select(sizes,v,limit,prune)
    steps=[];values=[]
    for p,k in zip(parts,ks):
        _,d,q=band(p,0,not near,ALPH[k])
        steps.append(d);values.append(q)
    data=stream(labels,mass,steps,ks,values)
    return data,dict(table_bytes=len(sizes)*GROUP.size,labels_bits=labelcount,payload_bits=limit-pad,
                     padding=pad,alphabets=[ALPH[j]for j in ks],objective=float(val))

def encode(source):
    return pack(prepare(source))

