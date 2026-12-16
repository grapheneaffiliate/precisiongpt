from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parent/'checks'
def run(platform,scope):
    name=platform+'-'+scope
    f=root/(name+'.json')
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    config=json.loads(f.read_text())
    assert config['protocol']==hashlib.sha256((root.parent/'validation.txt').read_bytes()).hexdigest()
    table={};q={};s=None
    for k in list(config['models'])[1:]:
        with (root/(name+'-'+k+'.csv')).open()as fp:
            a=list(csv.DictReader(fp))
        assert [int(x['window_id'])for x in a]==config['windows']
        assert len(a)==256 and all(v['freeze_sha256']==sha for v in a)
        teachers=[v['teacher_sha256']for v in a]
        if s is None:s=teachers
        else:assert teachers==s
        q[k]=np.array([float(v['KL_nats'])for v in a])
        assert np.isfinite(q[k]).all()and q[k].min()>=-1e-10
        table[k]=dict(kl=float(q[k].mean()),agree=sum(int(v['agree'])for v in a),correct=sum(int(v['correct'])for v in a))
    ratios={}
    a=np.random.default_rng(920051).integers(0,256,size=(50000,256))
    samples={k:v[a].sum(1)for k,v in q.items()}
    for k,v in q.items():
        if k not in ('mixed','rows','runtime_codes','slim87'):continue
        for j,w in q.items():
            if k==j:continue
            r=samples[k]/samples[j]
            ratios[k+'_vs_'+j]=dict(point=float(v.sum()/w.sum()),wins=int((v<w).sum()),
                                   interval=np.quantile(r,[.025,.975]).tolist())
    return dict(table=table,comparisons=ratios,manifest=sha)
if __name__=='__main__':
    result={k+'-'+q:run(k,q)for k in ('linux','wine')for q in ('full','compact')}
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,info in result.items():
        print(name, {k:round(v['kl'],7)for k,v in info['table'].items()})

