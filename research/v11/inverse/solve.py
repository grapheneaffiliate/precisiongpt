"""Generate inverse certificates from already scored deterministic records."""
import ctypes as ct
from functools import lru_cache
from verify import DATA,ROOT,SCALE,read_source,check,exact,require
import csv,json,time,sys,math
import numpy as np

@lru_cache(None)
def library():
    p=ct.CDLL(str(ROOT/'proposal.so')).inverse_path
    p.argtypes=[ct.c_int,ct.c_void_p,ct.c_double,ct.c_double,ct.c_void_p,ct.c_void_p]
    p.restype=ct.c_int
    return p

def propose(p,loss,price):
    a=np.ascontiguousarray(p,np.float64)
    require(a.ndim==1 and a.size>1)
    lengths=np.zeros(a.size,np.int32);meta=np.zeros(4,np.float64)
    k=library()(len(a),a.ctypes.data,float(loss),float(price),lengths.ctypes.data,meta.ctypes.data)
    require(1<=k<=len(a),'proposal failed')
    n,d=float(meta[0]).as_integer_ratio()
    fee=n*sum(exact(p))*SCALE//d
    return k,fee,lengths,meta

def one(model,j,save=True):
    p,q,r=read_source(model,j)
    loss=float(r['measured_kl'])
    # Heuristic warm start from the two nearby slopes. It affects runtime only.
    v=[max(1,int(r['k%d_raw_lower48'%k]))/2**48 for k in (512,1024)]
    slope=max(2.,min(4.,math.log2(v[0]/v[1])))
    guess=1024*(v[1]/loss)**(1/slope)
    price=slope*loss/guess
    k,fee,sizes,meta=propose(p,loss,price)
    result=check(p,q,sizes.tolist(),fee)
    require(result['k']==k)
    record=dict(model=model,index=j,source=r['proof_sha256'],**result)
    if save:
        folder=DATA/model;folder.mkdir(exist_ok=True,parents=True)
        path=folder/('%03d.npz'%j)
        if result['proven']:
            np.savez_compressed(path,sizes=sizes.astype('<i4'),fee=str(fee),sha256=r['proof_sha256'])
        else:
            print('No proof',model,j,'approximate residual',meta.tolist(),flush=True)
    return record

def main(name,start=0,end=None):
    count={'gpt2':64,'qwen3':32}[name]
    if end is None:end=count
    require(0<=start<end<=count)
    results=[]
    for j in range(start,end):
        tm=time.monotonic()
        z=one(name,j)
        results.append(z)
        print(name,j,round(time.monotonic()-tm,2),z['k'],z['proven'],
              'yes %.3g no %.3g'%(z['yes']/z['den'],z['no']/z['den']),z['ambiguous'],flush=True)
    with (DATA/name/('verified-%03d-%03d.csv'%(start,end))).open('w',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        wr.writeheader();wr.writerows(results)
if __name__=='__main__':main(sys.argv[1],*map(int,sys.argv[2:]))
