"""Matched Q4_0 training, with identical container metadata, scales and row lengths.
Float features and true kernel operands use equal calibration windows.
"""
from projective import *
from phase1 import original
from artifact import size_of,sha,save,load
from chol import sequential
from calibrate import make_bank,stats
import torch.nn.functional as F
import time,json,os
cache=here/'models';data=here/'data'
cache.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
SIZE=205805888
baseline=Path('runtime/models/historical.bin')
def new_path(name):
    if name=='stock':return baseline
    return cache/(name+'.bin')
def emit(name,weights):
    p=new_path(name)
    if name!='stock':
        assert size_of(weights)==SIZE
        n=save(weights,p)
    assert p.stat().st_size==SIZE
    fresh=load(p)
    assert size_of(fresh)==SIZE
    for k,v in weights.items():
        assert t.equal(fresh[k].buf,v.buf) if k in M.PROJ else t.equal(fresh[k],v)
    return dict(file=name,bytes=SIZE,sha256=sha(p))
def setup():
    w=original('teacher');stock=original('historical')
    assert sha(baseline)=='972872627db7e412bd4f258cd4ddfaee01ae4e144bdabc933853e5d0aa58c4f7'
    assert all(v.b==4 if k in M.PROJ else t.equal(v,w[k])for k,v in stock.items())
    return w,stock
def blocks(w):
    x,_,ix=M.panels('validation',128,512)
    h=M.start(x,w)
    for i in range(12):
        feats={}
        def record(k,v):feats[k]=v
        h=M.block(h,w,i,observer=record)
        yield i,feats
def main():
    st=time.monotonic()
    w,stock=setup()
    arms={k:stock.copy()for k in ['bias','feedback','feedback_bias','ideal','operand','axis','two','Kinitial','Koperand']}
    info=dict(plan=sha(here/'plan.txt'),threads=M.THREADS,training={},arms={'stock':emit('stock',stock)})
    K=make_bank(w,stats(w),'Q4_K')
    for i,X in blocks(w):
        for name,features in X.items():
            W=w[name];ref=stock[name]
            grid=SmallGrid(ref)
            x=features.reshape(-1,W.size(1)).contiguous()
            rep={}
            def record(tag,z,db=None):
                arms[tag][name]=z
                if db is not None:
                    key=name[:-6]+'bias'
                    arms[tag][key]=w[key]+db
            H,g,b=moments(W,x,use_actual=False)
            z,r=grid.solve(H,g(grid.z),4)
            record('ideal',z,b(z));rep['ideal']=r
            H,g,b=moments(W,x)
            record('bias',ref,b(ref))
            full=sequential(W,grid,x.T@x/len(x))
            record('feedback',full)
            record('feedback_bias',full,b(full))
            z,rep['operand']=grid.solve(H,g(grid.z),4)
            record('operand',z,b(z))
            # First sweep over scale plus one code at a time. Then permit paired unit changes.
            for tag,rounds,depth,pair in [('axis',2,10,0),('two',2,10,1)]:
                z,rep[tag]=rays(SmallGrid(z),H,g(z.dequant()),rounds,depth,pair)
                record(tag,z,b(z))
            record('Kinitial',K[name])
            kg=Grid(K[name]);H,g,b=moments(W,x,kind='k')
            k,rep['Koperand']=kg.solve(H,g(kg.z),4)
            record('Koperand',k,b(k))
            info['training'][name]=rep
        print('fit block',i,'elapsed',round(time.monotonic()-st,1),flush=True)
    for tag,weights in arms.items():
        info['arms'][tag]=emit(tag,weights)
        print('model',tag,info['arms'][tag]['sha256'][:12],flush=True)
    (data/'train.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()

