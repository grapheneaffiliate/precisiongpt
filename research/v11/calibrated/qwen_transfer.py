"""Second-architecture test on all 196 attention and MLP projection matrices.
Only the real GGML operator path is timed by inference (no timing claim from this file).
The tied vocabulary and all normalization parameters remain full precision.
"""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path.cwd()))
import torch as t
import model as M
import numpy as np,json,csv,hashlib,time,gc
from grids import Grid
from chol import sequential
from mechanism import rounded
from artifact import sha
from qwen_fetch import main as obtain,rev
here=Path(__file__).resolve().parent
folder=here/'results'/'qwen'
cache=here/'qwen_payload'
arms=('initial','float','operand','chol')
names=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
       'mlp.gate_proj','mlp.up_proj','mlp.down_proj')
source=[0,0,0,3,4,4,6]
def samples(split,n,offset):
    import pyarrow.parquet as pq
    import tokenizers
    text=pq.read_table('inputs/'+split+'.parquet')['text'].to_pylist()
    tok=tokenizers.Tokenizer.from_file('qwen/tokenizer.json')
    raw=tok.encode('\n\n'.join(text),add_special_tokens=False).ids
    a=np.asarray(raw[:len(raw)//65*65],dtype=np.int64).reshape(-1,65)
    ids=np.random.default_rng(7204).permutation(len(a))[offset:offset+n]
    assert len(set(ids))==n
    return t.tensor(a[ids,:64]),t.tensor(a[ids,1:]),ids.tolist()
def net():
    from transformers import Qwen3ForCausalLM
    obtain()
    m=Qwen3ForCausalLM.from_pretrained('qwen',local_files_only=True,torch_dtype=t.float32,attn_implementation='eager').eval()
    assert len(m.model.layers)==28 and m.lm_head.weight.data_ptr()==m.model.embed_tokens.weight.data_ptr()
    return m
def module(L,k):
    stem,field=k.split('.')
    return getattr(L,stem),field
def retrieve(L,k):
    obj,part=module(L,k)
    return getattr(obj,part)
def collect(body,L,h):
    # Capture four distinct input tensors. No later evaluation state enters here.
    hs={j:[]for j in sorted(set(source))}
    def hook(j):
        def before(mod,args):hs[j].append(args[0].detach().contiguous())
        return before
    hooks=[retrieve(L,names[j]).register_forward_pre_hook(hook(j))for j in hs]
    ys=[]
    try:
        pos=t.arange(h.shape[1])[None]
        mask=t.full((1,1,h.shape[1],h.shape[1]),t.finfo(h.dtype).min,dtype=h.dtype).triu(1)
        for b in h.split(4):
            ys.append(L(b,attention_mask=mask,position_ids=pos,position_embeddings=body.rotary_emb(b,pos),use_cache=False))
    finally:
        for k in hooks:k.remove()
    return t.cat(ys),{j:t.cat(y).flatten(0,1).contiguous()for j,y in hs.items()}
def terms(x):
    n=len(x);u=rounded(x)
    h=x.T@x/n;hh=u.T@u/n
    r=.12*x.var(dim=0,unbiased=False)
    g=(u-x).T@u/n
    raw=h.clone()
    h.diagonal().add_(r);hh.diagonal().add_(r)
    imp=x.double().square().mean(0);imp=(imp/imp.mean()).clamp_min(1e-8).float()
    return imp,h,hh,g,raw
def fit(W,c):
    imp,H,HQ,G,raw=c
    initial=M.Packed.make(15,W,imp)
    grid=Grid(initial)
    z=grid.z;d=z-W
    f,log0=grid.solve(H,d@H,4)
    u,log1=grid.solve(HQ,d@HQ+W@G,4)
    ch=sequential(W,grid,raw)
    return dict(initial=initial,float=f,operand=u,chol=ch),dict(float=log0,operand=log1)
def pack(m):
    started=time.monotonic()
    folder.mkdir(exist_ok=True,parents=True);cache.mkdir(exist_ok=True)
    body=m.model
    x,_,ids=samples('validation',64,640)
    h=body.embed_tokens(x)
    ref=body(input_ids=x[:4],use_cache=False).last_hidden_state
    stats=[]
    # Save the four payloads as flat concatenations. The manifest supplies offsets.
    import contextlib
    with contextlib.ExitStack()as stack:
        files={k:stack.enter_context((cache/(k+'.bin')).open('wb'))for k in arms}
        for index,L in enumerate(body.layers):
            h,xs=collect(body,L,h)
            for j,k in enumerate(names):
                if j==source[j]:c=terms(xs[j])
                mod=retrieve(L,k);assert mod.bias is None
                W=mod.weight.contiguous()
                packed,log=fit(W,c)
                nbytes=packed['initial'].buf.numel()
                assert nbytes==W.numel()//256*176
                for key in arms:
                    assert packed[key].buf.numel()==nbytes
                    files[key].write(memoryview(packed[key].buf.numpy()))
                stats.append(dict(layer=index,key=k,shape=list(W.shape),bytes=nbytes,fit=log))
                del packed,W
            del c,xs
            print('Qwen3 calibration',index+1,'elapsed',round(time.monotonic()-started),flush=True)
    check=float((body.norm(h[:4])-ref).double().norm()/ref.double().norm())
    assert check<2e-5,check
    size=sum(e['bytes']for e in stats)
    assert len(stats)==196 and all((cache/(k+'.bin')).stat().st_size==size for k in arms)
    freeze=dict(revision=rev,protocol=sha(here/'qwen_plan.txt'),packed_bytes_per_body=size,
             tensors=stats,feature_relative_difference=check,calibration_ids=ids,threads=M.THREADS,
             hashes={a:sha(cache/(a+'.bin'))for a in arms},torch=t.__version__,
             source={f:sha(f)for f in ['qwen/model.safetensors','qwen/tokenizer.json','inputs/test.parquet','inputs/validation.parquet']})
    (folder/'qwen_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print('Qwen model payloads frozen',size,flush=True)
class Live(t.nn.Module):
    def __init__(self,q):
        super().__init__();self.q=q
    def forward(self,x):return self.q(x)
def apply(m,key,state):
    p=cache/(key+'.bin')
    assert sha(p)==state['hashes'][key]
    with p.open('rb')as f:
        for info in state['tensors']:
            buf=np.fromfile(f,dtype=np.uint8,count=info['bytes'])
            pack=M.Packed(15,*info['shape'],t.from_numpy(buf))
            obj,field=module(m.model.layers[info['layer']],info['key'])
            setattr(obj,field,Live(pack))
        assert not f.read(1)
def evaluate(m):
    start=time.monotonic()
    p=folder/'qwen_freeze.json'
    obj=json.loads(p.read_text())
    assert obj['protocol']==sha(here/'qwen_plan.txt')and all(sha(k)==v for k,v in obj['source'].items())
    assert obj['threads']==M.THREADS
    x,y,ids=samples('test',128,1800)
    allnames=['teacher',*arms]
    h={}
    for k in allnames:
        if k!='teacher':apply(m,k,obj)
        h[k]=t.cat([m.model(input_ids=b,use_cache=False).last_hidden_state for b in x.split(4)])
        assert t.isfinite(h[k]).all()
        print('hidden',k,len(h[k]),'elapsed',round(time.monotonic()-start),flush=True)
    with (folder/'qwen_windows.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['id','model','kl','nll','top','agreement','freeze_sha256'])
        digest=sha(p)
        for i,idx in enumerate(ids):
            ref=m.lm_head(h['teacher'][i]).double().log_softmax(-1)
            prob=ref.exp();target=ref.argmax(-1)
            for k in allnames:
                c=ref if k=='teacher'else m.lm_head(h[k][i]).double().log_softmax(-1)
                kl=float((prob*(ref-c)).sum(-1).mean())
                nll=float(-c.gather(1,y[i,:,None]).mean())
                pred=c.argmax(-1)
                assert np.isfinite(kl+nll)and kl>=0.
                w.writerow([idx,k,kl,nll,int((pred==y[i]).sum()),int((pred==target).sum()),digest])
            if (i+1)%16==0:
                print('scores',i+1,'elapsed',round(time.monotonic()-start),flush=True)
                f.flush()
if __name__=='__main__':
    assert M.THREADS==4
    print('Qwen plan SHA-256',sha(here/'qwen_plan.txt'),flush=True)
    with t.inference_mode():
        m=net()
        if '--eval-only'not in sys.argv:pack(m)
        if '--pack-only'not in sys.argv:evaluate(m)

