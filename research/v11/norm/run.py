"""Run from the prepared engine with PYTHONPATH including that directory.
Build the auxiliary C++ solver first. Nothing in this file writes to the models.
"""
import sys,os,math,time,json,csv,io
from pathlib import Path
import numpy as np
from registry import root,sha,sha_code,SETTINGS,panels,data,NAMES,write
import normalized as fixed
import palette,radix

def ensure(name):
    assert __debug__ and name in NAMES
    snap=root/'frozen.json'
    book=json.loads(snap.read_text())
    assert book['program']==sha_code()
    for key,digest in book['files'].items():assert sha(key)==digest,key
    x,ids=panels(name);a=book['samples'][name]
    assert a['tokens']==sha(x.astype('<i8').tobytes())and ids.tolist()==a['ids']
    return x,ids,sha(snap)
def capture(name,x):
    import model as M
    import torch as t
    assert M.THREADS==t.get_num_threads()==4
    if name=='gpt2':teacher=M.reference()
    else:
        from transformers import Qwen3ForCausalLM
        teacher=Qwen3ForCausalLM.from_pretrained('qwen',local_files_only=True,
                           torch_dtype=t.float32,attn_implementation='eager').eval()
        assert len(teacher.model.layers)==28
        assert teacher.lm_head.weight.data_ptr()==teacher.model.embed_tokens.weight.data_ptr()
    with t.inference_mode():
        for a in x:
            ids=t.as_tensor(a[None,:64].copy(),dtype=t.long)
            if name=='gpt2':
                z=M.run(ids,teacher,slice(-1,None))[0,-1]
            else:
                s=teacher.model(input_ids=ids,use_cache=False).last_hidden_state[0,-1]
                z=teacher.lm_head(s)
            assert z.dtype==t.float32 and z.shape==(SETTINGS[name][3],)
            yield z.double().softmax(0).numpy().copy()

def paired(p,y,j,window,lock):
    assert np.isfinite(p).all()and p.min()>0 and abs(math.fsum(p)-1)<1e-12
    target=p.astype('<f8')
    r=dict(index=j,window=int(window),lock=lock,source_sha256=sha(target.tobytes()),
           n=p.size,bytes=p.size+16,teacher_correct=int(p.argmax()==y))
    def compare(name,packet,q):
        assert q.shape==p.shape and np.min(q)>0 and len(packet)==r['bytes']
        kl=fixed.loss(p,q)
        r.update({name+'_sha256':sha(packet),name+'_kl':kl,name+'_agree':int(q.argmax()==p.argmax()),
                  name+'_correct':int(q.argmax()==y)})
        return kl
    plan=radix.prepare(p,True)
    proof=None
    for arm in ('measured','nearest','powers','cubic'):
        packet,rec=radix.pack(plan,arm)
        q=radix.decode(packet)
        kl=compare(arm,packet,q)
        assert abs(math.fsum(q)-1)<1e-12 and 0<=rec['padding']<=7
        assert 8*(16+rec['table_bytes'])+rec['labels_bits']+rec['payload_bits']+rec['padding']==len(packet)*8
        if arm!='cubic':assert abs(kl-rec['objective'])<3e-12
        r[arm+'_schedule']=' '.join(map(str,rec['alphabets']))
        if arm=='measured':
            r.update({v:rec[v]for v in ['table_bytes','labels_bits','payload_bits','padding']})
            r['distinct']=np.unique(q).size
            order=np.argsort(-p,kind='stable')
            encoded=radix.permute(packet,order)
            assert np.array_equal(radix.decode(encoded),q[order])
            assert radix.permute(encoded,np.argsort(order))==packet
            r['relabeled_sha256']=sha(encoded)
            f=io.BytesIO()
            np.savez_compressed(f,source=target[order],decoded=q[order].astype('<f8'),
                                record=np.frombuffer(encoded,np.uint8))
            proof=f.getvalue()
            r['proof_sha256']=sha(proof)
            for k in (256,512,1024):
                fields=palette.certify(p,q,k)
                r.update({'k%d_'%k+v:int(z)for v,z in fields.items()if v not in ('margin','k')})
                assert fields['upper48']/fixed.LOGUNIT>=kl-1.e-13
    assert max(r['measured_kl']-r[v+'_kl']for v in ('nearest','powers','cubic'))<3e-12
    for name in fixed.TABLES:
        packet,rec=fixed.encode(p,name,exp=26,limit=16384)
        q=fixed.unpack(packet)
        compare(name,packet,q)
        ce=-np.sum((fixed.masses(p)/fixed.MASS)*np.log(q))
        assert rec['lower48']/fixed.LOGUNIT-1.e-12<=ce<=rec['upper48']/fixed.LOGUNIT+1.e-12
        for col in ('lower48','upper48','chosen_S','endpoints','tolerance_met'):
            r[name+'_'+col]=int(rec[col])
    best=min(fixed.UNIFORM,key=lambda v:r[v+'_kl'])
    r['uniform_table']=best
    for col in ['kl','sha256','agree','correct']:r['uniform_'+col]=r[best+'_'+col]
    return {k:(v.item()if isinstance(v,np.generic)else v)for k,v in r.items()},proof

def run(name):
    contexts,ids,lock=ensure(name)
    folder=data/name;folder.mkdir(exist_ok=True,parents=True)
    scratch=root/'scratch'/name;scratch.mkdir(exist_ok=True,parents=True)
    started=time.monotonic()
    need=[j for j in range(len(ids))if not (scratch/('%03d.json'%j)).exists()]
    def save(j,row,blob):
        path=folder/('proof-%03d.npz'%j)
        if path.exists():assert sha(path)==row['proof_sha256']
        else:
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(blob);tmp.replace(path)
        write(scratch/('%03d.json'%j),row)
    if need:
        for j,p in zip(need,capture(name,contexts[need]),strict=True):
            r,proof=paired(p,contexts[j,-1],j,ids[j],lock)
            save(j,r,proof)
            print(name,'records',j+1,'elapsed',round(time.monotonic()-started),flush=True)
    rows=[]
    for j,i in enumerate(ids):
        a=json.loads((scratch/('%03d.json'%j)).read_text())
        assert a['index']==j and a['window']==i and a['lock']==lock and a['proof_sha256']==sha(folder/('proof-%03d.npz'%j))
        if rows:assert a.keys()==rows[0].keys()
        rows.append(a)
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    f=folder/'metrics.csv'
    if f.exists():assert f.read_text()==buf.getvalue()
    else:
        with f.open('x',newline='')as fp:fp.write(buf.getvalue())
    print(name,'complete',len(rows),sha(f),flush=True)
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1]not in NAMES:raise SystemExit('python run.py gpt2|qwen3')
    run(sys.argv[1])
