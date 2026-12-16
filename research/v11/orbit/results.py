"""Aggregate the predeclared tests or replay individual integer proofs."""
from manifest import ROOT,LAB,DATA,LOCK,COUNT,NAMES,SIZES,sha,recorded
from converse import verify,LIMIT,LN2,GUARD
import rootgrid as grid
import radix
import csv,json,sys,argparse
import numpy as np

def one(model,full=False,light=False):
    spec=recorded()
    i=NAMES.index(model)
    folder=DATA/model
    with (folder/'observations.csv').open(newline='')as f:rows=list(csv.DictReader(f))
    assert len(rows)==COUNT
    n=SIZES[model]
    for index,r in enumerate(rows):
        assert int(r['index'])==index and int(r['n'])==n and r['freeze_sha256']==sha(LOCK)
        num=lambda k:int(r[k])
        assert num('bytes')==16+n
        assert 2*num('groups')-1==num('tree_bits') and num('groups')*72==num('table_bits')
        assert sum(num(k)for k in ['table_bits','digit_bits','tree_bits','label_bits','pad'])==8*n
        assert 0<num('node_max40')<=LIMIT
        assert 0<num('rate88')*10**8//((LN2+GUARD)*n)==num('rate_floor8')
        assert 0<num('kl_floor')<=num('kl_ceiling')
        assert num('kl_floor')/num('den')-1.e-12<=float(r['new_kl'])<=num('kl_ceiling')/num('den')+1.e-12
        if full or light:
            source=folder/('proof-%03d.npz'%index)
            assert sha(source)==r['proof_sha256']
            with np.load(source,allow_pickle=False)as raw:
                p=raw['source'];old=raw['pgr2'].tobytes();new=raw['pgr4'].tobytes()
                units=raw['units']
            assert p.shape==(n,)and p.min()>0 and (p[1:]<=p[:-1]).all()
            assert len(old)==len(new)==n+16
            for k,q in [('old_kl',radix.decode(old)),('new_kl',grid.decode(new))]:
                assert abs(p@(np.log(p)-np.log(q))-float(r[k]))<2.e-13
            if full:
                bound=verify(p,new,units)
                for k,v in bound.items():assert int(r[k])==v
                print(model,index,'proof verified',flush=True)
    get=lambda k:np.array([float(r[k])for r in rows])
    rates=get('rate_floor8')/1e8
    lengths=get('bytes')*8/n
    gaps=lengths-rates
    assert min(gaps)>0
    a=get('new_kl');b=get('old_kl')
    seed=spec['bootstrap'][i]
    sample=np.random.default_rng(seed).integers(0,COUNT,(50000,COUNT))
    ratio=float(a.sum()/b.sum())
    ub_ratio=float(np.quantile(a[sample].sum(1)/b[sample].sum(1),.9875))
    ub_gap=float(np.quantile(gaps[sample].mean(1),.9875))
    return dict(count=COUNT,n=n,bytes=n+16,bits_per_entry=8*(n+16)/n,
                rate_min=float(rates.min()),rate_mean=float(rates.mean()),rate_max=float(rates.max()),
                gap_mean=float(gaps.mean()),gap_max=float(gaps.max()),gap_upper=ub_gap,
                measured_kl=float(a.mean()),comparison_kl=float(b.mean()),kl_ratio=ratio,ratio_upper=ub_ratio,
                wins=int((a<b).sum()),seed=seed,
                counts={k:int(get(k).sum())for k in ['new_agree','old_agree','new_correct','old_correct','teacher_correct']},
                mean_bits={k:float(get(k).mean())for k in ['table_bits','digit_bits','label_bits','tree_bits','pad']},
                group_range=[int(get('groups').min()),int(get('groups').max())],
                groups_mean=float(get('groups').mean()),verified_bins=int(get('bins').sum()),
                well_within_one=bool(np.all(gaps<1)),
                gap_target=bool(gaps.mean()<.65 and ub_gap<.65),
                ratio_target=bool(ratio<.8 and ub_ratio<.8))
def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true',help='Check all exact integer certificates')
    mode.add_argument('--files',action='store_true',help='Decode and hash all packets')
    args=ap.parse_args()
    result={k:one(k,args.verify,args.files)for k in NAMES}
    result['pass']=all(result[k][f]for k in NAMES for f in ('well_within_one','gap_target','ratio_target'))
    out=DATA/'report.json'
    a=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.verify or args.files:
        if out.exists():assert json.loads(a)==json.loads(out.read_text())
    else:out.write_text(a)
    print(a)
if __name__=='__main__':main()
