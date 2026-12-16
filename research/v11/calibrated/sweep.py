"""Choose a smaller deployment budget using only the fixed development panel."""
from shift import *
from calibrate import make_bank,stats,FORMATS
from optimizer import solve,read_ledger
BUDGETS=list(range(81,91))
def main():
    # Selection rule set before computing the new scores.
    goal=.95*json.loads((out/'tuning.json').read_text())['scores']['projected']['mean']
    print('Target KL',goal,'smallest eligible file',flush=True)
    g=read_ledger('results/ledger.csv','0.5')
    g={k:[x for x in r if x.name in ('Q5_K/oblique/8','Q4_K','Q5_K','Q6_K')]for k,r in g.items()}
    sets={f'slim{B}':solve(g,B*1000000,3640640,tail='wte.weight')[0] for B in BUDGETS}
    s=time.monotonic();w=original('teacher');orig=original('projected')
    base=model('runtime_codes')
    result={tag:base.copy() for tag in sets}
    st=stats(w)
    banks={fmt:make_bank(w,st,fmt)for fmt in ['Q4_K','Q5_K','Q6_K']}
    x,_,ix=M.panels('validation',128,512)
    assert ix==json.load(open(out/'fit_log.json'))['calibration_ids']
    h=M.start(x,w)
    rec={}
    for i in range(12):
        features={}
        def capture(k,x):features[k]=x
        h=M.block(h,w,i,observer=capture)
        for name,xt in features.items():
            assert t.equal(orig[name].buf,banks[{14:'Q4_K',15:'Q5_K',6:'Q6_K'}[orig[name].b]][name].buf)
            feats=xt.reshape(-1,xt.size(-1)).contiguous()
            options=sorted(set(sets[tag]['choices'][name] for tag in sets))
            for fmt in options:
                if orig[name].b==FORMATS[fmt]: continue
                z,db,rr=adjust(w[name],banks[fmt][name],feats,t.zeros_like(feats[0]))
                rec[name+'/'+fmt]=rr
                for tag,a in sets.items():
                    if fmt==a['choices'][name]:
                        key=name[:-6]+'bias'
                        result[tag][name]=z
                        result[tag][key]=w[key]+db
        print('processed',i,'elapsed',round(time.monotonic()-s,2),flush=True)
    for tag,a in sets.items():
        path=out/(tag+'.bin')
        n=save(result[tag],path)
        assert n==a['bytes'],(n,a['bytes'])
        a['sha256']=sha(path)
    del banks,result,base,orig,w,st,h
    scores=val(list(sets))
    ok=[tag for tag in sets if scores[tag]['mean']<=goal]
    if not ok:raise RuntimeError('No smaller model reached the development goal')
    winner=ok[0]
    info=dict(target=goal,winner=winner,all={tag:dict(choices=a['choices'],bytes=a['bytes'],sha256=a['sha256'])for tag,a in sets.items()},calibration=rec)
    (out/'sweep.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Selected',winner,scores[winner]['mean'],flush=True)
if __name__=='__main__':main()

