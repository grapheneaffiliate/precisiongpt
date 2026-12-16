"""Check the recorded per-position Chernoff calculations. NumPy only."""
import numpy as np,json,csv,hashlib
from pathlib import Path
from frontier import envelope
root=Path(__file__).resolve().parent/'data'
def analyze():
    p=root/'head.csv';f=root/'accounting.json'
    with p.open(newline='')as stream:data=list(csv.DictReader(stream))
    assert len(data)==512
    ids=json.loads(f.read_text())['input_ids'][:8]
    assert [int(r['window_id'])for r in data]==[v for v in ids for i in range(64)]
    assert [int(r['position'])for r in data]==list(range(64))*8
    def values(key):return np.array([float(v[key])for v in data])
    cols=list(data[0])[2:]
    R,C,loss,b,u,q,local=[values(k)for k in cols]
    assert min(C)>0 and min(loss)>-1.e-11
    assert np.all(loss<=local+1e-11) and np.all(loss<=b+1e-11)and np.all(b<=u+1e-11)
    assert np.all(local<=u+1.e-11) and np.all(u<=q+1e-11)
    assert np.allclose(b,envelope(R,C),rtol=1.e-10,atol=1.e-12)
    assert np.allclose(u,envelope(R),rtol=1.e-10,atol=1.e-12)
    assert np.allclose(q,R**4/4608,rtol=1.e-10,atol=1.e-12)
    sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    def summary(v):return dict(mean=float(v.mean()),median=float(np.median(v)),maximum=float(v.max()))
    out=dict(table=sha(p),experiment=sha(f),tokens=len(data),
             measures={k:summary(values(k)) for k in cols},ratio_of_sums=float(loss.sum()/C.sum()),
             fraction=summary(loss/C))
    (root/'head_report.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['measures']['C'],out['measures']['excess'],out['ratio_of_sums'])
if __name__=='__main__':analyze()

