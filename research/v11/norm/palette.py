"""Integral certificate against any shared palette of K distinct probabilities."""
import ctypes as ct
import numpy as np
import math
from normalized import library,check,LOGUNIT
from functools import lru_cache
UNIT=1<<56
@lru_cache(None)
def native():
    z=library()
    I=ct.c_int;P=ct.c_void_p
    z.cache_oracle.argtypes=[I,P,I,I,ct.c_int64,I,P]
    z.cache_oracle.restype=I
    z.cache_transfer.argtypes=[I,P,P,P,P]
    z.cache_transfer.restype=I
    return z
def target(source):
    a=np.ascontiguousarray(source,dtype=np.float64)
    check(a.ndim==1 and 1<=a.size<=1<<20 and np.isfinite(a).all() and a.min()>=0
          and a.max()<=1 and abs(math.fsum(a)-1)<1.e-9,'Normalize input first')
    w=np.maximum(1,np.floor(UNIT*a).astype(np.int64))
    w[a.argmax()]+=UNIT-int(w.sum())
    check(w.min()>0 and w.sum()==UNIT,'Positive weights required')
    return a,w

def oracle(weights,k=256,maxiter=16,price=-1,slow=False):
    w=np.sort(np.asarray(weights,dtype=np.int64))
    check(w.ndim==1 and 1<=len(w)<=1<<20 and 1<=k<=2048 and 1<=maxiter<=80)
    check(-1<=price<=min(UNIT//8,16*UNIT//k) and (not slow or len(w)<=4096))
    info=np.empty(4,dtype=np.int64)
    rc=native().cache_oracle(w.size,w.ctypes.data,k,maxiter,price,int(slow),info.ctypes.data)
    check(rc==0,'Palette bound rejected inputs or failed quadratic cross-check')
    return dict(zip(['price56','blocks','prices_tried','raw_lower48'],map(int,info)))

def transfer(source,weights,decoded):
    p=np.ascontiguousarray(source,dtype=np.float64)
    w=np.ascontiguousarray(weights,dtype=np.int64)
    q=np.ascontiguousarray(decoded,dtype=np.float64)
    check(p.ndim==1 and p.shape==w.shape==q.shape and abs(math.fsum(q)-1)<1.e-8)
    info=np.empty(4,dtype=np.int64)
    rc=native().cache_transfer(p.size,p.ctypes.data,w.ctypes.data,q.ctypes.data,info.ctypes.data)
    check(rc==0,'Certificate transfer failed')
    return dict(zip(['tv56','candidate48','candidate_adjust48','oracle_adjust48'],map(int,info)))

def certify(source,decoded,k=256,maxiter=16,price=-1,slow=False):
    """Prove a per-row gap against every vector with at most k entries of
    different values. Interpret the two binary64 vectors as normalized
    individually in exact real arithmetic. Ties and prices need no tolerance.
    """
    a,w=target(source)
    info=oracle(w,k,maxiter,price,slow)
    info.update(transfer(a,w,decoded))
    lower=max(0,info['raw_lower48']-info['oracle_adjust48'])
    upper=info['candidate48']+info['candidate_adjust48']
    info.update(k=int(k),lower48=lower,upper48=upper,proof=bool(upper<lower),
                margin=(lower-upper)/LOGUNIT)
    return info
