"""Compare whole, mixed and robust signed policies, before touching fresh text."""
from calibration import write,describe,rate
from transport import *
from policy import choose
import gzip,gc
def table():
    meta=json.loads((path/'accounting.json').read_text())
    assert meta['sources']==describe() and meta['scores']==sha(path/'scores.csv.gz')
    with gzip.open(path/'scores.csv.gz','rt')as f:data=list(csv.DictReader(f))
    scores={k:[]for k in M.PROJ}
    for r in data:
        key=r['projection']
        assert int(r['row'])==len(scores[key])
        scores[key].append((float(r['six_minus_affine']),float(r['se']),int(r['anchor_B'])))
    return tuple({k:np.asarray(v)[:,i].astype(bool if i==2 else np.float64) for k,v in scores.items()}for i in range(3))

def compose(A,B,r):
    C=A.copy()
    for k in M.PROJ:
        to_B=t.from_numpy(r[k])
        if to_B.all():C[k]=B[k]
        elif to_B.any():
            assert applicable(A[k].buf.numpy().reshape(A[k].m,-1)).all()
            C[k]=combine(B[k],A[k],~to_B)
        label=k[:-6]+'bias'
        C[label]=t.where(to_B,B[label],A[label])
    return C
def masks():
    a,u,r=table()
    order=list(a)
    plans={}
    for beta in (0.,.5,1.,2.,3.):
        for cap in (0,4,48):
            mask,v=choose(a,u,r,beta,cap)
            plans['beta%g_k%d'%(beta,cap)]=(mask,dict(beta=beta,cap=cap,**v))
    info=json.loads((w/'levels/data/selection.json').read_text())['projection']
    matrix={k:np.full(len(a[k]),v['matrix_codec']=='six',dtype=bool) for k,v in info.items()}
    score={k:(v['total']['matrix']-v['total']['rows']) for k,v in info.items()}
    top=sorted(a,key=lambda k:(-score[k],k))[:4]
    plans['local4']=({k:(r[k] if k in top else matrix[k]) for k in order},dict(mixed=top))
    # A single signed decision per transformer block, plus a four-matrix
    # refinement of the block-tied baseline by the largest signed gains.
    block=[math.fsum(float(a[k].sum())for k in order if M.PROJ[k]==i)<0 for i in range(12)]
    tied={k:np.full(len(a[k]),block[M.PROJ[k]],dtype=bool)for k in order}
    gains={k:float(a[k]@tied[k]-np.minimum(0,a[k]).sum())for k in order}
    top=sorted(a,key=lambda k:(-gains[k],k))[:4]
    plans['block']=(tied,dict(mixed=[]))
    plans['block4']=({k:(a[k]<0 if k in top else tied[k])for k in order},dict(mixed=top))
    return plans

def digest(mask):
    b=b''.join(np.packbits(mask[k]).tobytes()for k in M.PROJ)
    return hashlib.sha256(b).hexdigest()
def fit():
    started=time.monotonic()
    plans=masks()
    X,_,ids=M.panels('validation',64,2080)
    W=restore('teacher')
    refs=[M.run(x[None],W)[0].clone()for x in X]
    del W
    A=restore('affine');B=restore('six')
    p=path/'dev.json'
    settings=dict(file=sha(Path(__file__)),basis=sha(path/'accounting.json'),windows=ids,threads=M.THREADS)
    doc=dict(settings=settings,models={},kl={})
    if p.exists():
        doc=json.loads(p.read_text());assert doc['settings']==settings
    for k in ['affine','six','rows','matrix',*plans]:
        if k in doc['kl']:continue
        if k in plans:
            r,meta=plans[k]
            C=compose(A,B,r)
            doc['models'][k]=dict(meta,hash=digest(r),
                 B_rows=sum(int(x.sum())for x in r.values()),mixed_matrices=sum(int(x.any()and not x.all())for x in r.values()))
        else:
            C=restore(k)
        kl=rate(X,refs,C)
        doc['kl'][k]=kl
        del C
        gc.collect()
        write(p,doc)
        print(k,np.mean(kl),round(time.monotonic()-started,2),flush=True)
    winner=min(plans,key=lambda k:np.mean(doc['kl'][k]))
    r,meta=plans[winner]
    C=compose(A,B,r)
    file=h/'new.bin'
    assert M.serialize(C,file)==205805888
    Z=load_extension(file)
    for k in C:assert t.equal(C[k].buf,Z[k].buf)if k in M.PROJ else t.equal(C[k],Z[k])
    doc.update(winner=winner,weight_hash=sha(file),bytes=file.stat().st_size)
    write(p,doc)
    print('Selected',winner,np.mean(doc['kl'][winner]),sha(file))
if __name__=='__main__':fit()

