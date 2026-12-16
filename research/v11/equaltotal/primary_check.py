"""Unrelated implementation of just the prespecified primary paired comparison."""
from pathlib import Path
import hashlib,csv,json,math
import numpy as np
here=Path(__file__).resolve().parent
data=here/'data'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    lock=data/'freeze.json';h=sha(lock)
    design=json.loads(lock.read_text())
    assert design['primary']==['mixed','stock'] and sha(here/'plan.txt')==design['protocol']['plan.txt']
    def read(k):
        model=design['arms'][k]
        assert model['bytes']==205805888
        with (data/'wiki'/(k+'.csv')).open(newline='')as f:
            records=list(csv.DictReader(f))
        assert len(records)==256 and all(r['freeze_sha256']==h for r in records)
        result={int(r['window_id']):float(r['KL_nats'])for r in records}
        assert len(result)==256 and min(result.values())>0
        return result
    x,y=map(read,design['primary'])
    assert list(x)==list(y)
    x=np.array(list(x.values()));y=np.array(list(y.values()))
    draw=np.random.default_rng(920051)
    sim=[]
    for k in range(50):
        i=draw.integers(0,len(x),(1000,len(x)))
        sim.extend((x[i].sum(1)/y[i].sum(1)).tolist())
    p=math.fsum(x)/math.fsum(y)
    lo,hi=np.quantile(sim,[.025,.975])
    # A simple robustness check. Show the extrema after deleting any one window.
    drop=(x.sum()-x)/(y.sum()-y)
    stats=dict(freeze=h,n=len(x),baseline=float(y.mean()),mixed=float(x.mean()),KL_ratio=p,
        ratio_interval=[float(lo),float(hi)],wins=int((x<y).sum()),ties=int((x==y).sum()),
        fraction_saved=1-p,saved_interval=[float(1-hi),float(1-lo)],
        drop_one_range=[float(drop.min()),float(drop.max())],passes=bool(hi<1))
    (data/'primary_check.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':main()

