"""Small audit of stored numerical output. Requires NumPy, no checkpoint or GPU.
Does not rerun model fitting. Use the reproduction steps for independent inference.
"""
from pathlib import Path
import hashlib,json
import numpy as np
folder=Path(__file__).resolve().parent
def read(name):return json.loads((folder/(name+'.json')).read_text())
def near(a,b):assert np.allclose(a,b,rtol=1e-11,atol=1e-12),(a,b)
def digest(k):return hashlib.sha256((folder/k).read_bytes()).hexdigest()
def rel(x,y,seed=19491,tail=.025):
    rng=np.random.default_rng(seed);v=[]
    for i in range(50):
        ix=rng.integers(0,len(x),(400,len(x)))
        v.extend(np.mean(x[ix],axis=1)/np.mean(y[ix],axis=1))
    return float(np.mean(x)/np.mean(y)),np.quantile(v,[tail,1-tail])
def summarize(rows,n,split="test"):
    out={}
    for k,r in rows.items():
        q=r[split]
        v=np.asarray(q['kl_values'])
        assert v.shape==(n,) and np.isfinite(v).all() and min(v)>=-1e-10
        assert 0<=q['correct']<=n and 0<=q['teacher_matches']<=n
        near(q['kl'],v.mean())
        if k!='free':
            assert r['bytes']==18*768*((50257+31)//32)
            assert len(r['sha256'])==64
        if r.get('groups'):assert sum(r['groups'].values())==1571
        out[k]=v
    return out
def compare(report,x,y,seed=19491,tail=.025):
    val,ci=rel(x,y,seed,tail)
    near([val,*ci],[report['ratio'],*report['interval']])
    assert int((x<y).sum())==report['wins'] and int((x>y).sum())==report['losses']
    print('KL ratio %.7f, interval [%.7f, %.7f]'%(val,*ci))
def run():
    simple=read('pilot')
    for k,v in simple.items():
        assert len(set(v['selected_rows']))==6
        for part in ('fit','heldout'):
            s=v[part]
            a,b=s['uniform_baseline'],s['free_witness']
            assert 0<=b<a
            near(s['fraction_vs_witness'],(a-s['protected'])/(a-b))
            near(s['refined_fraction_vs_witness'],(a-s['refined'])/(a-b))
        assert v['fit']['fraction_vs_witness']+1.e-12>=v['certified_floor_vs_witness']>=3/16
    head=read('head');pool=read('pool');last=read('four')
    for tag,obj in [('head',head),('pool',pool),('four',last)]:
        assert digest(tag+'_plan.md')==obj.get('protocol_sha256',obj.get('plan_sha256'))
    fit=summarize(head['runs'],128,'fit')
    summarize(head['runs'],512)
    b=head['bound']
    near(b['mixture_upper'],13/16*b['log_mean_partition_baseline']+3/16*b['free_kl']+b['normalization_gap'])
    assert fit['protected'].mean()<=b['protected_tangent']<=b['selected_upper']<=b['mixture_upper']
    assert fit['refined_protected'].mean()<=b['refined_tangent']<=b['protected_tangent']
    p=summarize(pool['results'],1024);q=summarize(last['results'],1024)
    for k,r in pool['results'].items():
        s=r['selection']
        near(s['kl'],pool['results']['reverse']['selection']['kl']+s['linear_change']-s['correction'])
        if k in ('reverse','forward','shuffled','protected'):
            assert r['sha256']==last['results'][k]['sha256']
    assert head['runs']['refined_diagonal']['sha256']==pool['results']['reverse']['sha256']
    assert head['runs']['refined_protected']['sha256']==pool['results']['protected']['sha256']
    assert pool['results']['union']['sha256']==last['results']['protected_menu_one']['sha256']
    assert len({pool['test_ids_sha256'],last['test_ids_sha256']})==2
    for k,r in last['diagnostics'].items():
        old=r['single'][r['start']]
        for move in r['steps']:
            near(old+move['linear_change']-move['correction'],move['kl'])
            assert move['kl']<old and move['correction']>=-1e-12
            old=move['kl']
        near(old,r['kl']);near(old,last['results'][k]['selection_kl'])
        assert r['chord_lower_bound']<=old+1.e-10
    compare(pool['primary'],p['with_protected'],p['all_diagonal'])
    for k,r in pool['descriptive'].items():
        x,y=k.split(' / ');compare(r,p[x],p[y])
    base=last['diagnostics']['ordinary_menu_iterated']['single_best']
    compare(last['protection_contrast'],q['protected_menu_one'],q['ordinary_menu_one'],19492,.0125)
    compare(last['selection_contrast'],q['ordinary_menu_iterated'],q[base],19492,.0125)
    print('Stored array lengths, means, sizes, hashes, inequalities and bootstrap summaries agree.')
if __name__=='__main__':run()
