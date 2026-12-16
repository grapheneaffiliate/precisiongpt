"""Apply the bracket solver to the same descriptive calibration positions as headcheck.py.

This compares objective bounds in nats. Bisection counts are not wall time.
The previous 44-step solution is used only to audit the stopping decisions.
"""
import numpy as np,csv,json,hashlib
from pathlib import Path
from anytime import steps,span_bound
path=Path(__file__).resolve().parent/'data'
tolerances=(1.e-5,1.e-7)
cols=['window_id','position','W','ell_cap','tol','direct','halvings','span_only','analytic','local','abs_moment','obtained_KL']

def run():
    from transport import M,dbl,restore
    a,b=restore('affine'),restore('six')
    assert M.THREADS==4
    x,_,ids=M.panels('validation',8,768)
    ref=list(csv.DictReader((path/'head.csv').open()))
    out=[]
    for j in range(8):
        X=dbl(M.run(x[j:j+1],a)[0]).log_softmax(-1).numpy()
        Y=dbl(M.run(x[j:j+1],b)[0]).log_softmax(-1).numpy()
        for k,(s,t) in enumerate(zip(X,Y)):
            refrow=ref[64*j+k]
            assert int(refrow['window_id'])==ids[j] and int(refrow['position'])==k
            W=float(np.ptp(t-s))
            assert abs(np.max(np.abs(t-s))-float(refrow['max_abs_logratio']))<1e-8
            waiting=list(tolerances)
            for i,v,analytic,local,res in steps(s,t,30):
                while waiting and min(analytic,local)<=waiting[0]:
                    tol=waiting.pop(0)
                    depth=0
                    while span_bound(W,2.**(-depth))>tol:depth+=1
                    kl_a=float(np.exp(v)@(v-s))
                    direct=int(float(refrow['observed_upper'])<=tol)
                    out.append([ids[j],k,W,float(span_bound(W,uniform=True)),tol,direct,
                                i,depth,analytic,local,res,kl_a])
                if not waiting:break
            assert not waiting
        print('Span check',j+1,flush=True)
    with (path/'span.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(cols);w.writerows(out)
    analyze()

def analyze():
    rows=list(csv.DictReader((path/'span.csv').open()))
    ref=list(csv.DictReader((path/'head.csv').open()))
    assert len(ref)==512 and len(rows)==len(ref)*len(tolerances) and list(rows[0])==cols
    sha=lambda p:hashlib.sha256((path/p).read_bytes()).hexdigest()
    out=dict(positions=len(ref),table=sha('span.csv'),reference=sha('head.csv'),tests=[])
    def describe(v):return dict(mean=float(np.mean(v)),median=float(np.median(v)),maximum=float(np.max(v)))
    for i,tol in enumerate(tolerances):
        A=rows[i::len(tolerances)]
        for row,r in zip(A,ref):
            assert all(row[k]==r[k] for k in cols[:2]) and float(row['tol'])==tol
        val=lambda k:np.array([float(v[k]) for v in A])
        refval=lambda k:np.array([float(v[k]) for v in ref])
        W=val('W');cap=val('ell_cap');actual=val('obtained_KL')-refval('C')
        assert np.all((W>=refval('max_abs_logratio')-1e-10)&(W<=2*refval('max_abs_logratio')+1e-10))
        assert np.allclose(cap,span_bound(W,uniform=True),rtol=1e-10,atol=1e-12)
        assert np.all((cap>=refval('excess')-1e-10)&(cap<=refval('unconstrained')+1e-10))
        assert np.array_equal(refval('observed_upper')<=tol,val('direct'))
        d=val('halvings');D=val('span_only')
        assert np.all((0<=d)&(d<=D)&(D<=30)&(d==np.floor(d))&(D==np.floor(D)))
        assert np.all(span_bound(W,2.**-D)<=tol)
        assert np.all(span_bound(W,2.**-np.maximum(D-1,0))[D>0]>tol)
        assert np.allclose(val('analytic'),span_bound(W,2.**-d),rtol=1e-10,atol=1e-12)
        certified=np.minimum(val('analytic'),val('local'))
        assert np.max(val('abs_moment'))<=1e-10
        assert np.max(certified)<=tol and np.min(actual)>=-1e-10 and np.all(actual<=certified+1e-10)
        out['tests'].append(dict(tol=tol,logmean_midpoint_pass=int(val('direct').sum()),
            bisections=describe(d),span_only=describe(D),excess=describe(actual),
            max_abs_moment=float(val('abs_moment').max()),ratio_of_sums=float(actual.sum()/refval('C').sum())))
    out['span']=describe(W);out['ell_span_bound']=describe(cap)
    (path/'span_report.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    import sys
    if '--analyze' in sys.argv:analyze()
    else:run()

