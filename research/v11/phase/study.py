"""New all-outcomes experiment on the frozen cache records.

This follow-up reuses only the source distribution and the proposed price
from each PGR2 trial. Run this after the PGR2 experiment. No fitting.
"""
import csv,hashlib,json,random,math
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from martingale import (prepare,dyadic,read,decode,ladder,group_draw,
                          ceildiv,radix,require,mass_boxes)
import envelope,audit
from registry import NAMES,sha,root as raw,data as source,sha_code
root=Path(__file__).resolve().parent
dest=root/'data'
S=audit.S
W=audit.W
L=audit.L
B=1<<18

@lru_cache(None)
def support(j):
    return audit.log12(j,B)[0]

def lower(p,price,k=256):
    """Prove an independent lower bound in units of 2^-48, verifying
    all inequalities. Lower-bound x ln x by tangents at positive dyadics.
    The proposed C++ potentials are never trusted without verification.
    """
    f=[int(float(x)*W)for x in p]
    w=[max(1,v)for v in f];w[0]+=W-sum(w)
    err=len(w)+sum(abs(x-y)for x,y in zip(w,f))
    require(min(w)>0 and sum(w)==W and err<W//2)
    w.sort()
    pot=audit.tentative(w,price)
    count=audit.dual(w,price,pot)
    upper=(pot[-1]+k*price*audit.PHI)*(S//audit.PHI)
    ref=0
    for v in w:
        e=v.bit_length()-1
        j=(v*B)>>e
        ref+=v*(S+support(j)+e*audit.LN2[0])-((j*(S//B))<<e)
    return max(0,(ref-upper-110*err*S)*L//(W*S)),count

def check_draw(p,packet):
    lab,mass,levels,idx=read(packet)
    require(len(packet)==len(p)+16 and len(lab)==len(p))
    y,_=dyadic(p)
    group=[[]for _ in mass]
    for g,x in zip(lab,y):group[g].append(x)
    amounts=list(map(sum,group))
    brackets=mass_boxes(amounts)
    min_hi=F(1);max_lo=F(0)
    for a,m,(l,h)in zip(amounts,mass,brackets):
        require(m in (l,h))
        if l!=h:
            hprob=(F(a,sum(amounts))-F(l))/(F(h)-F(l))
            if m==h:min_hi=min(min_hi,hprob)
            else:max_lo=max(max_lo,hprob)
    require(max_lo<min_hi)
    # Check that one threshold could have generated each group's digits.
    for weights,z,codes in zip(group,levels,idx):
        peak=max(weights)
        left=(0,1);right=(1,1)
        for i,x in zip(codes,weights):
            a=envelope.Q*x
            i=int(i)
            if z[i]*peak==a:continue
            if z[i]*peak>a:
                require(i+1<len(z))
                lo=z[i+1];hi=z[i]
                cut=(a-lo*peak,(hi-lo)*peak)
                require(0<cut[0]<cut[1])
                if cut[0]*right[1]<cut[1]*right[0]:right=cut
            else:
                require(i>0)
                lo=z[i];hi=z[i-1]
                cut=(a-lo*peak,(hi-lo)*peak)
                require(0<cut[0]<cut[1])
                if cut[0]*left[1]>cut[1]*left[0]:left=cut
        require(left[0]*right[1]<left[1]*right[0])
    return envelope.for_all(group,levels)

def single(p,price,seed):
    b=prepare(p)
    packet=b.draw(random.Random(seed))
    require(b.bound()>0)
    cap,cuts=check_draw(p,packet)
    simple=b.bound()
    require(cap<=simple)
    q=decode(packet)
    f=float(p@(np.log(p)-np.log(q)))
    r=float(q@(np.log(q)-np.log(p)))
    require(max(f,r)<float(cap)+1e-12)
    lo,probes=lower(p,price)
    hi=ceildiv(cap.numerator*L,cap.denominator)
    rawhi=ceildiv(simple.numerator*L,simple.denominator)
    return dict(seed=seed,bytes=len(packet),bound48=hi,range48=rawhi,lower48=lo,proof=int(hi<lo),
                tested_forward=f,tested_reverse=r,thresholds=cuts,probes=probes,
                padding=b.pad,alphabets=' '.join(str(radix.ALPH[k])for k in b.indices),
                packet_sha256=sha(packet)),packet

def main(panel):
    require(__debug__ and panel in NAMES)
    snap=json.loads((raw/'frozen.json').read_text())
    require(snap['program']==sha_code())
    folder=source/panel
    with (folder/'metrics.csv').open(newline='')as fp:a=list(csv.DictReader(fp))
    require([int(r['window'])for r in a]==snap['samples'][panel]['ids'])
    out=dest/panel
    out.mkdir(exist_ok=True,parents=True)
    tmp=root/'scratch'/panel
    tmp.mkdir(exist_ok=True,parents=True)
    rows=[]
    for j,r in enumerate(a):
        table=tmp/('%03d.json'%j)
        z=folder/('proof-%03d.npz'%j)
        require(sha(z)==r['proof_sha256'] and int(r['index'])==j)
        file=out/('sample-%03d.pgr'%j)
        seed=190105+1000*NAMES.index(panel)+j
        if not table.exists():
            with np.load(z,allow_pickle=False)as u:p=u['source']
            require(np.all(p[1:]<=p[:-1]))
            row,packet=single(p,int(r['k256_price56']),seed)
            row=dict(index=j,source_sha256=sha(z),**row)
            file.write_bytes(packet)
            temp=table.with_suffix('.partial')
            temp.write_text(json.dumps(row,allow_nan=False))
            temp.replace(table)
        row=json.loads(table.read_text())
        require(row['seed']==seed and row['source_sha256']==sha(z)and sha(file)==row['packet_sha256'])
        rows.append(row)
        print(panel,len(rows),'completed',flush=True)
    target=out/'intervals.csv'
    import io
    buffer=io.StringIO(newline='')
    w=csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if target.exists():require(target.read_text()==buffer.getvalue())
    else:target.write_text(buffer.getvalue())

if __name__=='__main__':
    import sys
    for panel in sys.argv[1:]or NAMES:main(panel)

