"""Offline, fixed-length probability cache. One byte per class plus 16 bytes.

A row consists of the little-endian header and one stream of N bytes. Neither
an extra scale nor a per-row dictionary is required. Decoding uses no C++
library. To encode, first run bash build.sh in this directory on x86-64 Linux.
"""
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import math,struct
import numpy as np

HERE=Path(__file__).resolve().parent
MAGIC=b'PGP1'
# magic, version, table, reserved, number of outcomes, fine count
HEADER=struct.Struct('<4sBBHII')
MASS=1<<52
LOGUNIT=1<<48
HIGH=1<<15
TABLES=('E4M4','E5M3','log8','log10','log12','log14','log16','log18','log20','log24',
        'mixed','top')
UNIFORM=TABLES[:-2]
def check(ok,msg='Invalid probability record'):
    if not ok:raise ValueError(msg)

@lru_cache(None)
def floats(e,b):
    # Ascending unnormalized integer weights, exactly proportional to
    # 2^(-exponent)*(1+significand/2^b).
    out=np.array([(2**b+m)<<(40-i-b)
                  for i in reversed(range(1<<e))for m in range(1<<b)],np.int64)
    out.flags.writeable=False
    return out

@lru_cache(None)
def log_grid(d):
    # The integer nearest to 2^(40-j/d). Determine the rounding with exact
    # integer powers. Decimal is used only to seed a candidate.
    out=[]
    with localcontext()as c:
        c.prec=50
        for j in reversed(range(256)):
            a=int((Decimal(2)**(40-Decimal(j)/d)).to_integral_value())
            target=1<<(41*d-j)
            check((2*a-1)**d<target<(2*a+1)**d,'Nonunique log grid rounding')
            out.append(a)
    tab=np.array(out,dtype=np.int64)
    tab.flags.writeable=False
    return tab

@lru_cache(None)
def tables(name):
    check(name in TABLES,'Unknown table')
    if name in ('mixed','top'):return floats(5,1),floats(5,5)
    if name.startswith('log'):a=log_grid(int(name[3:]))
    elif name=='E4M4':a=floats(4,4)
    elif name=='E5M3':a=floats(5,3)
    else:raise AssertionError
    return a,a

def payload(name,codes):
    """Codes use bit 15 for fine. The class order is never permuted on disk."""
    check(name in TABLES)
    c=np.asarray(codes)
    check(c.ndim==1 and np.issubdtype(c.dtype,np.integer))
    n=c.size
    check(512<=n<=1<<20 and c.min()>=0 and c.max()<65536)
    if name in UNIFORM:
        check(c.max()<256)
        raw=c.astype(np.uint8).tobytes();k=0
    else:
        fine=(c&HIGH)!=0
        k=int(fine.sum());check(k==n//4,'Wrong fine count')
        def bits(a,b):
            check(a.max()<1<<b)
            return ((a[:,None]>>np.arange(b))&1).astype(np.uint8).ravel()
        v=(c.astype(np.uint16)&(HIGH-1)).astype(np.int64)
        flat=np.concatenate((fine.astype(np.uint8),bits(v[~fine],6),bits(v[fine],10)))
        raw=np.packbits(flat,bitorder='little').tobytes()
    check(len(raw)==n)
    return HEADER.pack(MAGIC,1,TABLES.index(name),0,n,k)+raw

def unpack(blob,integers=False):
    """Decode bytes into positive FP64 probabilities or exact integer weights."""
    check(len(blob)>=16)
    magic,version,key,res,n,k=HEADER.unpack_from(blob)
    check((magic,version,res)==(MAGIC,1,0)and key<len(TABLES))
    check(512<=n<=1<<20 and len(blob)==n+16)
    name=TABLES[key];lo,hi=tables(name)
    data=np.frombuffer(blob,dtype=np.uint8,offset=16)
    if name in UNIFORM:
        check(k==0);v=lo[data]
    else:
        check(k==n//4)
        bits=np.unpackbits(data,bitorder='little')
        mask=bits[:n].astype(bool);check(mask.sum()==k)
        cut=n+(n-k)*6
        end=cut+k*10
        check(not bits[end:].any(),'Nonzero padding')
        low=bits[n:cut].reshape(-1,6)@(1<<np.arange(6))
        high=bits[cut:end].reshape(-1,10)@(1<<np.arange(10))
        v=np.empty(n,dtype=np.int64)
        v[~mask]=lo[low];v[mask]=hi[high]
    if integers:return v
    return v.astype(np.float64)/int(v.sum())

def masses(source):
    """Define the exact dyadic target. Correct the remaining units at its mode."""
    p=np.asarray(source,dtype=np.float64)
    check(p.ndim==1 and 512<=len(p)<=1<<20)
    check(np.all(np.isfinite(p))and p.min()>=0 and abs(math.fsum(p)-1)<1e-9,
          'Supply a normalized finite vector of nonnegative probabilities')
    w=np.maximum(1,np.floor(MASS*p).astype(np.int64))
    w[p.argmax()]+=MASS-int(w.sum())
    check(w.min()>0 and w.sum()==MASS,'Mass conversion')
    return w

@lru_cache(None)
def library():
    so=ct.CDLL(str(HERE/'optimizer.so'))
    I=ct.c_int;P=ct.c_void_p
    so.cache_optimize.argtypes=[I,I,I,P,P,I,P,I,I,I,P,P]
    so.cache_optimize.restype=I
    so.cache_log_lower.argtypes=[ct.c_uint64,ct.c_uint64]
    so.cache_log_lower.restype=ct.c_int64
    return so

def core(w,low,high,k,mode,exp=26,limit=16384):
    w=np.ascontiguousarray(w,dtype=np.int64)
    a,b=(np.ascontiguousarray(v,dtype=np.int64)for v in (low,high))
    check(all(v.ndim==1 for v in (w,a,b)))
    check(0<=k<=w.size<=1<<20 and 1<=a.size<=16384 and 1<=b.size<=16384)
    codes=np.empty(w.size,dtype=np.uint16);info=np.empty(6,dtype=np.int64)
    code=library().cache_optimize(len(w),k,mode,w.ctypes.data,a.ctypes.data,len(a),
                                 b.ctypes.data,len(b),exp,limit,codes.ctypes.data,info.ctypes.data)
    check(code==0,'Optimizer rejected input or overflow precondition')
    calls,S,lower,upper,hit,leaves=map(int,info)
    return codes,dict(endpoints=calls,leaves=leaves,chosen_S=S,lower48=lower,upper48=upper,
                      gap=(upper-lower)/LOGUNIT,tolerance_met=bool(hit))

def encode(p,name='mixed',exp=26,limit=16384):
    """Minimize forward KL for this code family. Returns (bytes, bounds).
    The bounds concern cross entropy at the dyadic target. Their difference
    also bounds optimization error in KL. Inspect gap if the node cap binds.
    """
    w=masses(p)
    idx=np.argsort(w,kind='stable')
    low,high=tables(name)
    k=w.size//4 if name not in UNIFORM else 0
    mode=2 if name=='mixed'else (1 if name=='top'else 0)
    sorted_codes,stats=core(w[idx],low,high,k,mode,exp,limit)
    codes=np.empty_like(sorted_codes);codes[idx]=sorted_codes
    raw=payload(name,codes)
    return raw,stats
def loss(p,q):
    p=np.asarray(p,dtype=np.float64)
    q=np.asarray(q,dtype=np.float64)
    check(p.shape==q.shape and np.all(q>0))
    v=p>0
    return float(np.sum(p[v]*(np.log(p[v])-np.log(q[v])),dtype=np.float64))

