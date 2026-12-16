"""Aggregate verified table limits. To check every inequality use verify.py --all."""
from verify import DATA,PROOFS,read_source,exact,SCALE,require
import statistics,json,csv,hashlib
import numpy as np

def summarize(panel,n):
    home=DATA/panel
    with (home/('verified-000-%03d.csv'%n)).open(newline='')as fp:rows=list(csv.DictReader(fp))
    require(len(rows)==n)
    levels=[];yes=[];no=[];probes=uncertain=0
    for j,a in enumerate(rows):
        require(a['proven']=='True' and a['model']==panel and int(a['index'])==j)
        source=home/('%03d.npz'%j)
        p,q,r=read_source(panel,j)
        with np.load(source,allow_pickle=False)as f:
            require(r['proof_sha256']==a['source']==f['sha256'].item())
            require(int(f['fee'].item())>0)
            size=f['sizes']
        require(size.shape==p.shape and np.all(size>=1) and np.all(size<=np.arange(1,len(p)+1)))
        i=len(p);k=0
        while i>0:
            i-=int(size[i-1]);k+=1
        require(i==0 and k==int(a['k']) and 1<=k<=int(r['distinct']))
        for m in (256,512,1024):
            if int(r['k%d_proof'%m]):require(k>m,'conflict with original test')
        yes.append(int(a['yes'])/int(a['den']))
        no.append(int(a['no'])/int(a['den']))
        require(yes[-1]>0 and no[-1]>0)
        levels.append(k)
        probes+=int(a['probes'])
        uncertain+=int(a['ambiguous'])
    return dict(minimum_levels=levels,smallest=min(levels),median=statistics.median(levels),largest=max(levels),
             closest_yes=min(yes),closest_no=min(no),probes=probes,ambiguous=uncertain,
             strictly_better={str(k):sum(t>k for t in levels)for k in [256,512,768,1024,1280,1536,2048]})

if __name__=='__main__':
    a={k:summarize(k,n)for k,n in [('gpt2',64),('qwen3',32)]}
    body=json.dumps(a,indent=2,allow_nan=False)+'\n'
    (DATA/'report.json').write_text(body)
    print(body)
