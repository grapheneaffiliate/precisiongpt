"""Additional pointwise KL comparisons for the published 64 saved packets.

These are post-protocol checks. Invert both binary64 decoders exactly
up to the shared integer logarithm guard. Also compare the exact rational
PGR4 law with the normalized binary64 PGR2 output.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,csv,json,hashlib
import numpy as np
import rootgrid,radix
from converse import exact,kl_numerator,GUARD,SCALE,require
from verify import target,lower_log

DATA=Path(__file__).resolve().parent/'data'


def limits(w,y,entropy):
    z=exact(y)
    a,b=target(w,z)
    return max(0,entropy-b),entropy+sum(w)*GUARD-a


def one(folder,index,row):
    f=folder/('proof-%03d.npz'%index)
    require(int(row['index'])==index and hashlib.sha256(f.read_bytes()).hexdigest()==row['proof_sha256'])
    with np.load(f,allow_pickle=False)as a:
        p=a['source'];old=a['pgr2'].tobytes();new=a['pgr4'].tobytes()
    w=exact(p);den=sum(w)*SCALE
    entropy=sum(x*lower_log(x) for x in w)
    lo2,hi2=limits(w,radix.decode(old),entropy)
    lo4,hi4=limits(w,rootgrid.decode(new),entropy)
    lo,hi,_=kl_numerator(w,new)
    require(0<lo2<=hi2 and 0<lo4<=hi4 and 0<lo<=hi)
    require((lo,hi,den)==tuple(int(row[k])for k in ('kl_floor','kl_ceiling','den')))
    return dict(index=index,den=den,pgr2=[lo2,hi2],pgr4_decoded=[lo4,hi4],pgr4_rational=[lo,hi])


def ceil12(x):return -int((-x*10**12)//1)
def summary(a):
    def comparisons(target):
        upper=[F(x[target][1],x['pgr2'][0]) for x in a]
        num=sum(F(x[target][1],x['den'])for x in a)
        den=sum(F(x['pgr2'][0],x['den'])for x in a)
        return dict(mean_ratio_ceiling_1e12=ceil12(num/den),max_ratio_ceiling_1e12=ceil12(max(upper)),
                    count_below_four_fifths=sum(x<F(4,5) for x in upper))
    return dict(binary64=comparisons('pgr4_decoded'),rational=comparisons('pgr4_rational'),
                rows=a)


def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    whole={}
    for model in ('gpt2','qwen3'):
        folder=DATA/model
        with (folder/'observations.csv').open(newline='')as stream:book=list(csv.DictReader(stream))
        require(len(book)==32)
        rows=[]
        for j,row in enumerate(book):
            rows.append(one(folder,j,row))
            if j%4==3:print(model,j+1,'enclosures',flush=True)
        part=summary(rows);whole[model]=part
        print(model,part['binary64'],part['rational'],flush=True)
    path=DATA/'enclosures.json'
    if args.build:path.write_text(json.dumps(whole,indent=2)+'\n')
    else:require(whole==json.loads(path.read_text()),'Enclosure mismatch')


if __name__=='__main__':main()
