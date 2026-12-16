"""Full-support distribution codec using rank groups and conditional normalization.

One packed record preserves vocabulary order. The decoder needs only NumPy and
this file. The encoder uses a common rounding phase per group and a discrete
bit budget. All tables, assignments and bit lengths count toward the budget.
"""
import heapq,math,struct
from functools import lru_cache
import numpy as np

H=struct.Struct('<4sIBBHI')
GROUP=struct.Struct('<ddB')
MAXBITS=16

def require(v,msg='Invalid ranked probability record'):
    if not v:raise ValueError(msg)

@lru_cache(None)
def layout(n):
    require(2048<=n<=1<<20,'Expected 2,048 to 1,048,576 outcomes')
    side=1<<((n//3).bit_length()-1)
    sizes=[2]+[1<<j for j in range(1,side.bit_length()-1)]
    assert sum(sizes)==side
    sizes=sizes+[n-2*side]+sizes[::-1]
    g=len(sizes)
    paths=[[]for _ in sizes]
    q=[(w,j,(j,)) for j,w in enumerate(sizes)]
    heapq.heapify(q);serial=g
    while len(q)>1:
        a,_,u=heapq.heappop(q);b,_,v=heapq.heappop(q)
        for i in u:paths[i].append(0)
        for i in v:paths[i].append(1)
        heapq.heappush(q,(a+b,serial,u+v));serial+=1
    paths=tuple(tuple(reversed(v)) for v in paths)
    labels=sum(len(a)*b for a,b in zip(paths,sizes))
    free=8*n-labels-8*g*GROUP.size
    require(free>0,'Insufficient budget for table and label stream')
    return tuple(sizes),paths,labels,free

def labels_encode(labels,paths):
    length=np.array([len(x)for x in paths])
    pad=np.zeros((len(paths),int(max(length))),dtype=np.uint8)
    for i,p in enumerate(paths):pad[i,:len(p)]=p
    return pad[labels][np.arange(pad.shape[1])[None,:]<length[labels,None]]

def labels_decode(bits,paths,sizes):
    # One trie for the deterministic Huffman table. Leaf i has index -i-1.
    nxt=[[0,0]]
    for k,p in enumerate(paths):
        at=0
        for j,b in enumerate(p):
            if j==len(p)-1:nxt[at][b]=-k-1
            else:
                if not nxt[at][b]:
                    nxt[at][b]=len(nxt);nxt.append([0,0])
                at=nxt[at][b]
    labels=[];at=0
    for bit in memoryview(bits):
        at=nxt[at][bit]
        if at<0:labels.append(-at-1);at=0
    require(at==0 and len(labels)==sum(sizes))
    labels=np.array(labels,dtype=np.uint8)
    require(np.array_equal(np.bincount(labels,minlength=len(sizes)),sizes))
    return labels

def decode(record):
    """Decode one record, including validation of all lengths and padding."""
    require(len(record)>=H.size)
    magic,n,version,g,res,labelcount=H.unpack_from(record)
    require((magic,version,res)==(b'PGR1',1,0)and len(record)==H.size+n)
    sizes,paths,l,_=layout(n)
    require(g==len(sizes)and l==labelcount)
    offset=H.size+GROUP.size*g
    bits=np.unpackbits(np.frombuffer(record,offset=offset,dtype=np.uint8),bitorder='little')
    labels=labels_decode(bits[:l],paths,sizes)
    pos=l;x=np.empty(n,dtype=np.float64)
    for i,m in enumerate(sizes):
        mass,step,b=GROUP.unpack_from(record,H.size+GROUP.size*i)
        require(0<mass<=1 and 0<=b<=MAXBITS and 0<=step<=101 and (not b or step*((1<<b)-1)<=101))
        require(pos+m*b<=len(bits))
        c=bits[pos:pos+m*b].reshape(m,b)@(1<<np.arange(b))
        pos+=m*b
        weights=np.exp(-step*c)
        x[labels==i]=mass*(weights/weights.sum())
    require(len(bits)-pos<8 and not np.any(bits[pos:]))
    require(abs(x.sum()-1)<1e-10 and x.min()>0)
    return x/x.sum()

def band(prob,b,optimize=True,alphabet=None):
    """Optimize shifts for a fixed log step. Returns KL, step and index vector."""
    n=prob.size
    delta=np.log1p((prob.max()-prob)/prob)
    width=float(delta.max())
    levels=(1<<b)-1 if alphabet is None else alphabet-1
    if not levels or width==0:
        return float(prob@np.log(prob*n)),0.,np.zeros(n,np.int64)
    step=np.nextafter(width/levels,np.inf)
    z=np.minimum(delta/step,levels)
    q=np.floor(z).astype(np.int64)
    f=z-q
    if optimize:
        j=np.argsort(-f,kind='stable')
        # With residual r=log(max p/p)-q*step, KL is log E exp(r)-E r.
        r=delta-step*q
        e=np.expm1(r)
        a=(prob*e).sum();d=(prob*r).sum()
        base=np.log1p(a)-d
        mass=np.cumsum(prob[j])
        move=np.cumsum((prob*(1+e))[j])*np.expm1(-step)
        # Iterating the phase across the unit interval raises tied entries together.
        with np.errstate(invalid='ignore',divide='ignore'):
            changed=np.log1p(a+move)-d+step*mass
        allowed=(f[j]>0)&np.r_[f[j][:-1]!=f[j][1:],True]
        changed[~allowed]=np.inf
        m=int(np.argmin(changed))
        if np.isfinite(changed[m])and changed[m]<base:q[j[:m+1]]+=1
    else:
        q+=(f>=.5).astype(np.int64)
    require(q.min()>=0 and q.max()<=levels)
    r=delta-step*q
    loss=float(np.log1p((prob*np.expm1(r)).sum())-(prob*r).sum())
    return loss,float(step),q

def budget(sizes,cost,available):
    """Exact integer costs in bits, floating KL values. Allow 0..7 final spare bits.

    Equal powers of two are grouped before carrying the budget to the next digit.
    Two groups of size two occur on each side. The middle group has arbitrary size.
    """
    mid=len(sizes)//2
    pairs=[]
    for e in range(1,max(sizes[:mid]).bit_length()):
        ids=[i for i,v in enumerate(sizes)if v==1<<e and i!=mid]
        require(len(ids)==(4 if e==1 else 2))
        values={0:(0.,())}
        for i in ids:
            cur={}
            for t,(val,prev) in values.items():
                for b,ch in enumerate(cost[i]):
                    x=(val+ch,prev+(b,))
                    if (t+b) not in cur or x<cur[t+b]:cur[t+b]=x
            values=cur
        pairs.append((ids,values))
    bad=(math.inf,())
    @lru_cache(None)
    def solve(i,r):
        if i==len(pairs):return (0.,())if r==0 else bad
        if r<0:return bad
        ans=bad
        for t,(x,v) in pairs[i][1].items():
            if t>r or (r-t)&1:continue
            y,j=solve(i+1,(r-t)//2)
            if x+y<ans[0]:ans=(x+y,(t,)+j)
        return ans
    best=(math.inf,)
    for b,c in enumerate(cost[mid]):
        for pad in range(8):
            rem=available-sizes[mid]*b-pad
            if rem<0 or rem&1:continue
            q,j=solve(0,rem//2)
            entry=(q+c,b,pad,j)
            if entry<best:best=entry
    require(math.isfinite(best[0]),'No allocation fits the packet')
    val,b,pad,j=best
    bits=[b]*len(sizes)
    for (group,values),t in zip(pairs,j):
        for i,v in zip(group,values[t][1]):bits[i]=v
    require(sum(m*a for m,a in zip(sizes,bits))+pad==available)
    return val,bits,pad

def encode(source,optimize=True):
    x=np.asarray(source,dtype=np.float64)
    require(x.ndim==1 and np.all(np.isfinite(x))and x.min()>0 and abs(x.sum()-1)<1e-10)
    require(float(np.log(x.max())-np.log(x.min()))<=100,'Log span exceeds this format')
    n=x.size;sizes,paths,labelcount,available=layout(n)
    order=np.argsort(-x,kind='stable')
    labels=np.empty(n,dtype=np.uint8)
    tab=[];cost=[];masses=[]
    start=0
    for i,m in enumerate(sizes):
        ids=np.sort(order[start:start+m]);start+=m
        labels[ids]=i
        mass=float(x[ids].sum())
        masses.append(mass)
        conditional=x[ids]/mass
        table=[band(conditional,b,optimize)for b in range(MAXBITS+1)]
        cost.append([mass*entry[0]for entry in table]);tab.append(table)
    value,bits,pad=budget(sizes,cost,available)
    header=bytearray(H.pack(b'PGR1',n,1,len(sizes),0,labelcount))
    parts=[labels_encode(labels,paths)]
    require(parts[0].size==labelcount)
    for i,b in enumerate(bits):
        _,step,c=tab[i][b]
        header+=GROUP.pack(masses[i],step,b)
        if b:parts.append(((c[:,None]>>np.arange(b))&1).astype(np.uint8).ravel())
    raw=np.concatenate(parts)
    require(raw.size+pad==n*8-GROUP.size*8*len(sizes))
    packet=bytes(header)+np.packbits(raw,bitorder='little').tobytes()
    require(len(packet)==n+H.size)
    return packet,dict(table_bytes=GROUP.size*len(sizes),labels_bits=labelcount,payload_bits=available-pad,
                       padding=pad,bits=bits,nats_before_mass_rounding=value)

