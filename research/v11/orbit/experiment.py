"""Evaluate the two frozen encoders. Run from the prepared engine."""
from manifest import ROOT,LAB,LOCK,DATA,NAMES,SIZES,recorded,snapshot,sha,blob,COUNT
import io,json,csv,time,sys,numpy as np
import rootgrid as grid
from converse import prepare,certify
import weights
from run import capture
import radix

def permute(b,idx):
    lab,seq,pad=grid.read(b)
    n=len(lab)
    assert np.array_equal(np.sort(idx),np.arange(n))
    offset=grid.H.size+len(seq)*grid.GROUP.size
    flags=np.unpackbits(np.frombuffer(b,np.uint8,offset=offset),bitorder='little')[:2*len(seq)-1]
    cursor=0;paths=[]
    def walk(p):
        nonlocal cursor
        cursor+=1
        if flags[cursor-1]:
            walk(p+(0,));walk(p+(1,))
        else:paths.append(p)
    walk(())
    assert len(paths)==len(seq)and cursor==len(flags)
    lab2=lab[idx];whole=np.empty(n,np.int64)
    for j,item in enumerate(seq):whole[lab==j]=item[-1]
    order=whole[idx]
    seq2=[(m,a,k,order[lab2==j])for j,(m,a,k,z)in enumerate(seq)]
    return grid.stream(lab2,seq2,paths,flags)

def one(p,y,model,j):
    p=p.astype('<f8')
    assert p.shape==(SIZES[model],)and p.min()>0 and np.isfinite(p).all()
    n=len(p)
    old,_=radix.encode(p)
    fresh=grid.encode(p)
    q2=radix.decode(old)
    q4=grid.decode(fresh)
    assert len(old)==len(fresh)==n+16
    order=np.argsort(-p,kind='stable')
    sorted_p=p[order]
    aligned=permute(fresh,order)
    aligned_old=radix.permute(old,order)
    assert permute(aligned,np.argsort(order))==fresh
    assert radix.permute(aligned_old,np.argsort(order))==old
    assert np.array_equal(grid.decode(aligned),q4[order])
    assert np.array_equal(radix.decode(aligned_old),q2[order])
    bounds=prepare(sorted_p,aligned)
    proposal=weights.proposal(bounds)
    proof=certify(bounds,proposal)
    lab,seq,pad=grid.read(fresh)
    num=len(seq)
    tree=2*num-1
    labels=grid.H.unpack_from(fresh)[-1]
    tables=grid.GROUP.size*8*num
    digits=sum(radix.size(len(z),grid.GRID[k])for _,_,k,z in seq)
    assert tables+labels+digits+tree+pad==8*n
    out=dict(index=j,freeze_sha256=sha(LOCK),source_sha256=blob(p.tobytes()),
             old_sha256=blob(old),new_sha256=blob(fresh),groups=num,
             label_bits=labels,digit_bits=digits,table_bits=tables,tree_bits=tree,**proof)
    def measure(k,q):
        out[k+'_kl']=float(p@(np.log(p)-np.log(q)))
        out[k+'_agree']=int(np.argmax(p)==np.argmax(q))
        out[k+'_correct']=int(np.argmax(q)==y)
    out['teacher_correct']=int(np.argmax(p)==y)
    measure('old',q2);measure('new',q4)
    assert out['old_kl']>0 and out['new_kl']>0
    assert out['kl_floor']/out['den']-1.e-12<=out['new_kl']<=out['kl_ceiling']/out['den']+1.e-12
    buffer=io.BytesIO()
    np.savez_compressed(buffer,source=sorted_p,pgr2=np.frombuffer(aligned_old,np.uint8),
                       pgr4=np.frombuffer(aligned,np.uint8),units=proposal.astype('<u4'))
    data=buffer.getvalue()
    out['proof_sha256']=blob(data)
    return out,data

def main(model):
    assert __debug__ and model in NAMES
    snap=recorded()
    m,inputs=snapshot()
    assert m==snap
    a=inputs[model]
    evidence=DATA/model
    evidence.mkdir(exist_ok=True,parents=True)
    progress=ROOT/'scratch'/model
    progress.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    def mark(j):return progress/('%03d.json'%j)
    def archive(j):return evidence/('proof-%03d.npz'%j)
    remaining=[j for j in range(COUNT)if not mark(j).exists()]
    if remaining:
        for j,p in zip(remaining,capture(model,a[remaining])):
            row,b=one(p,a[j,-1],model,j)
            archive(j).write_bytes(b)
            tmp=mark(j).with_suffix('.partial')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(mark(j))
            print(model,j+1,'complete after',round(time.monotonic()-start,1),'s',flush=True)
    rows=[]
    for j in range(COUNT):
        row=json.loads(mark(j).read_text())
        assert row['index']==j and row['freeze_sha256']==sha(LOCK) and row['proof_sha256']==sha(archive(j))
        rows.append(row)
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    target=evidence/'observations.csv'
    if target.exists():assert target.read_text()==f.getvalue()
    else:
        with target.open('x',newline='')as fp:fp.write(f.getvalue())
    print('finished',model,sha(target))
if __name__=='__main__':main(sys.argv[1])
