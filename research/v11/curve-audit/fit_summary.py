"""Compute paired results without a model or inference dependencies."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parent
def report():
    obj=json.loads((root/'fit_freeze.json').read_text())
    for path,h in obj['hashes'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
    keys=list(obj['config'])
    with (root/'fits_holdout.csv').open()as f:q=list(csv.DictReader(f))
    assert len(set(row['id']for row in q))==len(q)==128
    assert not {row['id']for row in q}&{row['window']for row in csv.DictReader((root/'holdout.csv').open())}
    data=np.array([[float(y[k])for k in keys]for y in q])
    assert data.shape==(128,5)and np.isfinite(data).all()and data.min()>0
    means=data.mean(axis=0)
    ref=keys.index('grid')
    rng=np.random.default_rng(123900)
    amps=np.concatenate([data[rng.integers(0,128,(500,128))].mean(axis=1)for _ in range(100)])
    ratios=amps/amps[:,[ref]]
    result={}
    for j,key in enumerate(keys):
        beta=.025 if key in ['grid','common']else .025/3
        result[key]={'kl':float(means[j]),'ratio':float(means[j]/means[ref]),
            'ci':np.quantile(ratios[:,j],[beta,1-beta]).tolist(),'adjusted':beta<.025}
    (root/'fit_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':report()

