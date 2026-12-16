"""Offline aggregation. All index and record checks use the pre-score snapshot."""
from registry import root,sha,sha_code,SETTINGS,data,NAMES
import numpy as np
from pathlib import Path
import csv,json,math
import normalized as fixed
import radix

def mean_ratio(a,b,ix):
    numerator=a[ix].sum(1)
    denominator=b[ix].sum(1)
    if np.min(denominator)<=0 or b.sum()<=0:
        return dict(ratio=None,interval=None)
    return dict(ratio=float(a.sum()/b.sum()),
                interval=np.quantile(numerator/denominator,[.025,.975]).tolist())

def one(name,summary):
    m=SETTINGS[name];sample=summary['samples'][name]
    folder=data/name
    with (folder/'metrics.csv').open(newline='')as fp:rows=list(csv.DictReader(fp))
    assert len(rows)==len(sample['ids'])==m[0]
    assert [int(r['window'])for r in rows]==sample['ids']
    lock=sha(root/'frozen.json')
    distinct=[]
    for i,r in enumerate(rows):
        source=folder/('proof-%03d.npz'%i)
        assert int(r['index'])==i and int(r['n'])==m[-1] and r['lock']==lock
        assert int(r['bytes'])==m[-1]+16
        assert sha(source)==r['proof_sha256']
        with np.load(source,allow_pickle=False)as z:
            p=z['source'];q=z['decoded'];raw=z['record'].tobytes()
        assert sha(raw)==r['relabeled_sha256']and len(raw)==int(r['bytes'])
        assert np.allclose(radix.decode(raw),q,atol=0,rtol=3.e-13)
        assert int(r['distinct'])==np.unique(q).size
        distinct.append(int(r['distinct']))
        assert p.shape==q.shape==(m[-1],)and np.all(p[1:]<=p[:-1])and min(p.min(),q.min())>0
        assert abs(math.fsum(p)-1)<1e-12 and abs(math.fsum(q)-1)<1e-12
        assert abs(fixed.loss(p,q)-float(r['measured_kl']))<2.e-13
        assert int(r['padding'])in range(8)
        assert 8*(int(r['table_bytes'])+16)+int(r['labels_bits'])+int(r['payload_bits'])+int(r['padding'])==8*len(raw)
        assert min(float(r['measured_kl']),float(r['uniform_kl']))>0
        assert min(fixed.UNIFORM,key=lambda t:float(r[t+'_kl']))==r['uniform_table']
        assert float(r['uniform_kl'])==float(r[r['uniform_table']+'_kl'])
        for k in ('k256_','k512_','k1024_'):
            get=lambda t:int(r[k+t])
            assert get('upper48')==get('candidate48')+get('candidate_adjust48')
            assert get('lower48')==max(0,get('raw_lower48')-get('oracle_adjust48'))
            assert get('proof')==int(get('upper48')<get('lower48'))
            assert get('upper48')/fixed.LOGUNIT>=float(r['measured_kl'])-1.e-13
    number=lambda col:np.array([float(r[col])for r in rows])
    n=len(rows);seed=197014+NAMES.index(name)
    ix=np.random.default_rng(seed).integers(0,n,size=(50000,n))
    out=dict(records=n,classes=m[-1],bytes=m[-1]+16,ids=sample['ids'],
             seed=seed,teacher_correct=int(sum(number('teacher_correct'))),
             distinct_range=[min(distinct),max(distinct)],table_bytes=int(rows[0]['table_bytes']),
             label_bits=int(rows[0]['labels_bits']),padding_bits=sorted(set(map(int,number('padding')))))
    bounds={}
    for k in [256,512,1024]:
        lower=number('k%d_lower48'%k)/fixed.LOGUNIT
        upper=number('k%d_upper48'%k)/fixed.LOGUNIT
        bounds[str(k)]=dict(lower=float(lower.mean()),upper=float(upper.mean()),
                            certified=int((upper<lower).sum()),min_margin=float(np.min(lower-upper)),
                            exact_segment_count=int((number('k%d_blocks'%k)==k).sum()),
                            **mean_ratio(upper,lower,ix))
    out['bounds']=bounds
    primary=bounds['256']
    out['aggregate_pass']=bool(primary['interval']and primary['interval'][1]<.5 and primary['ratio']<.5)
    out['every_inequality']=bool(primary['certified']==n)
    arms={};contrasts={}
    for arm in ['measured','nearest','powers','cubic','uniform',*fixed.TABLES]:
        x=number(arm+'_kl')
        arms[arm]=dict(kl=float(x.mean()),agree=int(sum(number(arm+'_agree'))),correct=int(sum(number(arm+'_correct'))))
        if arm in fixed.TABLES:
            a=arms[arm]
            a.update(max_gap=float(np.max(number(arm+'_upper48')-number(arm+'_lower48'))/fixed.LOGUNIT),
                     unresolved=int(n-number(arm+'_tolerance_met').sum()),maximum_endpoints=int(number(arm+'_endpoints').max()))
        if arm!='measured':
            y=number('measured_kl')
            contrasts[arm]=dict(wins=int((y<x).sum()),**mean_ratio(y,x,ix))
    contrasts['mixed_vs_top']=dict(wins=int((number('mixed_kl')<number('top_kl')).sum()),
                                 **mean_ratio(number('mixed_kl'),number('top_kl'),ix))
    out['arms']=arms;out['comparisons']=contrasts
    out['uniform_selection']={a:sum(r['uniform_table']==a for r in rows)for a in fixed.UNIFORM}
    return out
if __name__=='__main__':
    snap=json.loads((root/'frozen.json').read_text())
    assert snap['program']==sha_code()
    report={name:one(name,snap)for name in NAMES}
    report['aggregate_pass']=all(report[s]['aggregate_pass']for s in NAMES)
    report['every_inequality']=all(report[s]['every_inequality']for s in NAMES)
    (data/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name in NAMES:print(name,report[name]['bounds']['256'],flush=True)
    print('Independent all-record audit is a separate command.')

