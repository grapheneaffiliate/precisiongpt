"""Only teacher calibration features. Summaries compare penalized linear errors."""
from quant import *
from choose_rows import cost
from rowcodec import RowWeight
import time,json

def main():
    start=time.monotonic()
    w,_=setup()
    old={a:load_extension(root.parent/'levels'/'models'/(a+'.bin')) for a in ('affine','rows')}
    data={}
    for i,X in blocks(w):
        if i not in (0,5,11):continue
        for name,x in X.items():
            ids=t.linspace(0,w[name].shape[0]-1,96).round().long()
            W=w[name][ids];v=w[name[:-6]+'bias'][ids]
            costs={}
            for label,school in old.items():
                q=school[name]
                buf=q.buf.view(q.m,-1)[ids].contiguous().flatten()
                sub=M.Packed(q.b,len(ids),q.k,buf)if label=='affine'else RowWeight(len(ids),q.k,buf)
                costs[label]=cost(sub,W,x,school[name[:-6]+'bias'][ids]-v)[0]
            summary={}
            for roots in (0,1,4):
                t0=time.monotonic()
                y,b,val=sweep(W,x,roots=roots)
                label='roots'+str(roots)
                costs[label]=cost(y,W,x,(v+b)-v)[0]
                summary[label]=dict(sec=time.monotonic()-t0,objective=val)
            z=costs['rows']
            s={k:round(float(e.sum()/z.sum()),4)for k,e in costs.items()}
            data[name]=dict(summary=summary,sums={k:float(e.sum())for k,e in costs.items()},
                            ratios=s,better=int((costs['roots4']<z).sum()))
            print(name,s,data[name]['better'],round(summary['roots4']['sec'],2),round(time.monotonic()-start,1),flush=True)
    (root/'pilot.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
