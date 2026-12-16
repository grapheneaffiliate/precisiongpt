"""Audit archived teacher KL and remeasure each actual packed weight grid.
Ordered tests use Q3_K to Q6_K. The extra Q4_0 is a different format at four bits.
"""
import csv,json
from pathlib import Path
import numpy as np
from calibrate import *
from artifact import sha
dest=Path(__file__).resolve().parent/'results'
def main():
    dest.mkdir(exist_ok=True)
    opts=['Q3_K','Q4_K','Q5_K','Q6_K','Q8_0','Q4_0']
    src=D/'ledger.csv'
    with src.open()as f:
        data=csv.reader(f);header=next(data)
        values={(k,a):np.array([float(x)for x in v]) for k,a,size,*v in data if k in M.PROJ and a in opts}
    assert len(values)==48*6 and len(header)==19
    weights=M.reference();st=stats(weights)
    rows=[];stats_by={};examples={}
    for option in opts:
        bank=make_bank(weights,st,option)
        for name,block in M.PROJ.items():
            delta=bank[name].dequant().double()-weights[name].double()
            w2=float(weights[name].double().square().sum())
            sq=delta.square().sum().item()
            info={'unit':name,'format':option,'bytes':bank[name].buf.numel(),'weight_sse':sq,'weight_mse':sq/delta.numel(),'relative_sse':sq/w2,'kl_mean':float(values[name,option].mean()),'kl_se':float(values[name,option].std(ddof=1)/4)}
            rows.append(info);stats_by[name,option]=info
            if name=='h.2.mlp.c_proj.weight':examples[option]=info
        del bank
    with (dest/'shapes.csv').open('w')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    checks={}
    for metric in ('weight_mse','kl_mean'):
        m=np.array([[stats_by[n,f][metric]for f in opts[:4]]for n in M.PROJ])
        bad=np.argwhere(m[:,1:]>m[:,:-1])
        checks[metric]=[dict(name=list(M.PROJ)[i],step=opts[j]+' to '+opts[j+1],ratio=float(m[i,j+1]/m[i,j]))for i,j in bad]
    doc={'ledger':sha(src),'calibration_ids':[int(x)for x in header[3:]],'examples':examples,'rises':checks}
    (dest/'shapes.json').write_text(json.dumps(doc,indent=2)+'\n')
    for k,v in examples.items():print(k,'MSE',v['weight_mse'],'SSE',v['weight_sse'],'KL',v['kl_mean'])
    print('rises',[(k,len(v))for k,v in checks.items()])
if __name__=='__main__':main()

