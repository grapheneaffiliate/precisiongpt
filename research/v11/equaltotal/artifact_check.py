"""Read file boundaries and compare tensors independently. Requires no ML packages."""
from pathlib import Path
import hashlib,struct,json,sys
h=Path(__file__).resolve().parent
old=Path('runtime/models/historical.bin')
def read(p):
    d={};header=64;pad=0
    digest=hashlib.sha256()
    def pull(n):
        x=f.read(n)
        if len(x)!=n:raise EOFError(n)
        digest.update(x)
        return x
    with p.open('rb')as f:
        assert struct.unpack('<8sII48x',pull(64))==(b'GPT2CPU1',148,1)
        for i in range(148):
            k,b,m,n,r,size=struct.unpack('<40sIIIIQ',pull(64))
            header+=64
            k=k.rstrip(b'\0').decode()
            assert not r and k not in d and 0<size<200_000_000
            if b==0:assert size==m*max(1,n)*4
            else:assert b in [4,14,35,36,37]and m*n%64==0 and size==m*n//32*18
            d[k]=(b,m,n,size,hashlib.sha256(pull(size)).hexdigest())
            pad+=(-size)%64
            assert pull((-size)%64)==bytes((-size)%64)
        assert not f.read(1)and f.tell()==205805888
    return d,digest.hexdigest(),header,pad
def audit(paths):
    ref,base,hs,pad=read(old)
    assert base=='972872627db7e412bd4f258cd4ddfaee01ae4e144bdabc933853e5d0aa58c4f7'
    proj={k for k,r in ref.items()if r[0]==4};assert len(proj)==48
    biases={k[:-6]+'bias' for k in proj};assert len(biases)==48 and biases<=set(ref)
    fixed=set(ref)-proj-biases
    weights=sum(ref[k][1]*ref[k][2]for k in proj)
    values={k:sum(ref[z][3]for z in ids)for k,ids in [('projections',proj),('biases',biases),('immutable',fixed)]}
    assert sum(values.values())+hs+pad==205805888 and weights==84934656
    arms={}
    for k,path in paths.items():
        actual,digest,hdr,pa=read(path)
        assert set(actual)==set(ref)and(hdr,pa)==(hs,pad)
        assert all(actual[z][1:4]==ref[z][1:4]and actual[z][0]for z in proj)
        assert all(actual[z]==ref[z]for z in fixed)
        assert all(actual[z][:4]==ref[z][:4]for z in biases)
        arms[k]=dict(sha256=digest,changed_bias_tensors=sum(actual[z]!=ref[z]for z in biases),
                     types=sorted({actual[z][0]for z in proj}))
    return dict(model_bytes=205805888,**values,weights=weights,groups=weights//32,headers=hs,padding=pad,
                immutable_count=len(fixed),wte_bytes=ref['wte.weight'][3],arms=arms)
if __name__=='__main__':
    paths={'stock':old}
    for source in [h,h.parent/'levels']:
        lock=json.loads((source/'data/freeze.json').read_text())
        for k,v in lock['arms'].items():
            if k!='teacher'and k!='stock':paths[k]=source/'models'/(k+'.bin')
    info=audit(paths)
    for source in [h,h.parent/'levels']:
        lock=json.loads((source/'data/freeze.json').read_text())
        for k,v in lock['arms'].items():
            if k!='teacher':assert info['arms'][k]['sha256']==v['sha256']
    (h/'data/byte_audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print({k:v for k,v in info.items()if k!='arms'})

