"""Extra diagnostic held out after exponent fitting. Run from the original GGML testbed."""
from holdout import *
def prepare():
    files=check()
    e=json.loads((base/'envelope.json').read_text())
    names={k:v['config']for k,v in json.loads((base/'fits.json').read_text()).items()}
    names.update(grid=e['table']['winning_map'],common=e['fixed']['winning_map'])
    assert len(set(names.values()))==len(names)==5
    hashes={k:digest(base/k) for k in ['fits_plan.txt','fits.json','radius.json','fit.py']}
    state=dict(config=names,hashes=hashes,files=files)
    return state
def assess():
    x=json.loads((base/'fit_freeze.json').read_text())
    assert x==prepare()
    names=x['config']
    ids,_,indices=m.panels('test',128,3800)
    assert len(set(indices))==128 and not set(indices)&{int(r['window'])for r in csv.DictReader((base/'holdout.csv').open())}
    w=m.reference();ps=m.bank(w)
    st=time.perf_counter();arms={};meta={}
    with tempfile.TemporaryDirectory(dir=base)as temp:
        for key,c in names.items():
            model={**w,**{n:ps[int(q)][n]for n,q in zip(m.PROJ,c,strict=True)}}
            path=Path(temp)/'model.bin'
            n=m.serialize(model,path)
            assert n==path.stat().st_size==205663040
            meta[key]=dict(size=n,sha256=digest(path))
            if key in ('common','grid'):
                original='grid'if key=='grid'else 'support_mid'
                assert digest(path)==json.loads((base/'artifacts.json').read_text())['artifacts'][original]['sha256']
            arms[key]=m.deserialize(path)
    (base/'fit_models.json').write_text(json.dumps(meta,indent=2)+'\n')
    with (base/'fits_holdout.csv').open('w',newline='')as f:
        wr=csv.writer(f);wr.writerow(['id',*names])
        for j,(q,ix)in enumerate(zip(ids,indices)):
            p=m.run(q[None],w).double().log_softmax(-1)
            def loss(k):return float((p.exp()*(p-m.run(q[None],arms[k]).double().log_softmax(-1))).sum(-1).mean())
            vals=[loss(k)for k in names]
            assert np.isfinite(vals).all()and min(vals)>0
            wr.writerow([ix,*vals]);f.flush()
            if (j+1)%16==0:print(j+1,'rows',int(time.perf_counter()-st),'seconds',flush=True)
if __name__=='__main__':
    if '--freeze' in sys.argv:
        print('Frozen before evaluation')
        (base/'fit_freeze.json').write_text(json.dumps(prepare(),indent=2)+'\n')
    else:assess()

