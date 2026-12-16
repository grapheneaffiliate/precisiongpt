"""Check the only apparent increase in the K-format validation ledger on new text."""
from pathlib import Path
import csv,json,time
import torch as t
import torch.nn.functional as F
import model as M
from calibrate import make_bank,stats
from artifact import sha
from mechanism import rounded
import numpy as np
here=Path(__file__).resolve().parent
folder=here/'results'
name='h.2.attn.c_attn.weight'
def kl(p,q):
    return (p.exp()*(p-q)).sum(-1).mean().item()
class OperandOnly(M.Packed):
    def __init__(self,W):self.W=W
    def __call__(self,h):
        u=rounded(h.flatten(0,-2).contiguous()).reshape(h.shape)
        return F.linear(u,self.W)
def run():
    assert M.THREADS==1
    print('plan',sha(here/'reversal_plan.txt'),flush=True)
    start=time.monotonic()
    x,_,indices=M.panels('test',128,3500); assert len(set(indices))==128
    teacher=M.reference()
    stats0=stats(teacher)
    W=teacher[name];only=OperandOnly(W)
    z=[make_bank(teacher,stats0,fmt)[name]for fmt in ['Q5_K','Q6_K']]
    decoded=[e.dequant()for e in z]
    assert all(t.equal(e,Z.dequant()) for e,Z in zip(decoded,z))
    rows=[]
    for j,row in enumerate(x):
        h=M.start(row[None],teacher)
        for i in range(2):h=M.block(h,teacher,i)
        def prob(weight):
            a=M.block(h,{**teacher,name:weight},2)
            for i in range(3,12):a=M.block(a,teacher,i)
            return M.finish(a,teacher,slice(None))[0].double().log_softmax(-1)
        p=prob(W);a=prob(only)
        anchor=kl(p,a)
        y=dict(window=indices[j],activation=anchor)
        for b,op,d in zip([5,6],z,decoded):
            v=prob(op)
            full=kl(p,v);extra=kl(a,v);cross=((a.exp()-p.exp())*(v-a)).sum(-1).mean().item()
            assert abs(full-(anchor+extra+cross))<1e-11
            y.update({f'full{b}':full,f'conditional{b}':extra,f'cross{b}':cross,f'weights_alone{b}':kl(p,prob(d))})
        rows.append(y)
        if (j+1)%16==0:print('rows',len(rows),'seconds',round(time.monotonic()-start),flush=True)
    with (folder/'reversal.csv').open('w')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def report():
    with (folder/'reversal.csv').open()as f:r=list(csv.DictReader(f))
    assert len(r)==128 and len({a['window']for a in r})==128
    values={k:np.array([float(x[k])for x in r]) for k in r[0] if k!='window'}
    for b in ['5','6']:
        assert np.max(np.abs(values['full'+b]-values['activation']-values['conditional'+b]-values['cross'+b]))<1e-11
    rng=np.random.default_rng(90746);ix=rng.integers(128,size=(50000,128))
    report=dict(plan_sha256=sha(here/'reversal_plan.txt'),matrix=name,windows=len(r),means={k:float(a.mean())for k,a in values.items()})
    for k in ['full','weights_alone','conditional','cross']:
        u,v=values[k+'5'],values[k+'6']
        if k=='cross':
            a=float((v-u).mean());samples=(v-u)[ix].mean(axis=1)
        else:
            a=float(v.mean()/u.mean());samples=v[ix].mean(axis=1)/u[ix].mean(axis=1)
        report[k+('_diff'if k=='cross'else '_ratio')]=[a,*np.quantile(samples,[.025,.975]).tolist()]
    print(report,flush=True)
    (folder/'reversal.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    import sys
    if '--summary-only'not in sys.argv: run()
    report()

