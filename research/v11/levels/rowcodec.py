"""Lossless union of a six-mode row and a restricted GGML Q4_K row.
In this storage statement, 'lossless' refers only to the already quantized rows.
"""
from model36 import *
locations=np.array([0,1,72,73,144,145])
def fields(data):
    m=len(data)
    return data.reshape(m,-1).view('<u2')[:,locations].reshape(m,3,2)
def applicable(buf):
    f=fields(buf).astype(np.int32)
    a,b=f[:,:,0],f[:,:,1]
    diff=(b>>10)-(a>>10)
    return ((a<0x4000)&(b<0x7c00)&(diff>=-3)&(diff<=4)).all(1)
def tag_k(buf):
    if not len(buf):return buf
    assert buf.dtype==np.uint8 and buf.shape[1]>=432 and buf.shape[1]%144==0
    t=fields(buf).astype(np.uint64)
    a,b=t[:,:,0],t[:,:,1]
    assert applicable(buf).all()
    delta=(b>>10)+3-(a>>10)
    v=a|((b&1023)<<14)|(delta<<24)
    # 15 tag bits and 81 payload bits exactly fill the first six half fields.
    low=np.full(len(buf),32767,dtype=np.uint64)
    words=[]
    count=15
    for j in range(3):
        low|=v[:,j]<<count;count+=27
        while count>=16:
            words.append(low&65535);low>>=16;count-=16
    assert count==0 and not low.any() and len(words)==6
    ans=buf.copy()
    ans.view('<u2')[:,locations]=np.stack(words,1)
    return ans
def untag_k(buf):
    if not len(buf):return buf
    assert buf.dtype==np.uint8 and buf.shape[1]>=432 and buf.shape[1]%144==0
    vals=buf.view('<u2')[:,locations].astype(np.uint64)
    assert ((vals[:,0]&32767)==32767).all()
    z=vals[:,0]>>15;count=1
    terms=[]
    for j in range(1,6):
        z|=vals[:,j]<<count;count+=16
        if count>=27:
            a=z&0x3fff
            exp=(a>>10).astype('int32')+((z>>24)&7).astype('int32')-3
            assert (exp>=0).all() and (exp<31).all()
            b=((z>>14)&1023)|(exp.astype('uint64')<<10)
            terms.extend([a,b]);z>>=27;count-=27
    assert len(terms)==6 and count==0 and not z.any()
    ans=buf.copy()
    ans.view('<u2')[:,locations]=np.stack(terms,1)
    return ans
class RowWeight(M.Packed):
    def __init__(self,m,k,buf):
        assert k%256==0 and k>=768 and buf.numel()==m*(k//256)*144 and buf.dtype==t.uint8 and buf.is_contiguous()
        self.b=37;self.m=m;self.k=k;self.buf=buf
        raw=buf.numpy().reshape(m,-1)
        tag=(raw.view('<u2')[:,0]&32767)==32767
        self.select=t.from_numpy(tag);self.parts=[]
        if tag.any():
            x=untag_k(raw[tag])
            assert np.array_equal(tag_k(x),raw[tag])
            self.parts.append((self.select.nonzero().ravel(),M.Packed(14,int(tag.sum()),k,t.from_numpy(x.ravel()))))
        if (~tag).any():
            self.parts.append(((~self.select).nonzero().ravel(),LevelWeight(int((~tag).sum()),k,t.from_numpy(raw[~tag].ravel()))))
    def dequant(self):
        y=t.empty((self.m,self.k))
        for idx,p in self.parts:y[idx]=p.dequant()
        return y
    def __call__(self,x):
        y=t.empty((*x.shape[:-1],self.m),dtype=t.float32)
        for idx,p in self.parts:y.index_copy_(-1,idx,p(x))
        return y
def combine(u,v,select):
    assert u.b==36 and v.b==14 and u.m==v.m and u.k==v.k
    m,k=u.m,u.k
    data=u.buf.numpy().reshape(m,-1).copy()
    assert not ((data.view('<u2')[:,0]&32767)==32767).any()
    data[select.numpy()]=tag_k(v.buf.numpy().reshape(m,-1)[select.numpy()])
    q=RowWeight(m,k,t.from_numpy(data.ravel()))
    assert t.equal(q.select,select)
    assert t.equal(q.dequant(),t.where(select[:,None],v.dequant(),u.dequant()))
    return q
def load_extension(path):
    w={}
    with open(path,'rb')as f:
        magic,n,version=M.G.unpack(f.read(64))
        assert magic==b'GPT2CPU1' and n==148 and version==1
        for _ in range(148):
            raw,b,m,k,r,size=M.H.unpack(f.read(64))
            name=raw.rstrip(b'\0').decode('ascii')
            assert name not in w and S[name]==((m,k)if k else(m,))and r==0
            if name in M.PROJ:
                assert b in [14,36,37]and size==m*k//32*18
                buf=t.from_numpy(np.fromfile(f,dtype=np.uint8,count=size))
                if b==14:w[name]=M.Packed(14,m,k,buf)
                elif b==36:w[name]=LevelWeight(m,k,buf)
                else:w[name]=RowWeight(m,k,buf)
            else:
                assert b==0 and size==m*max(1,k)*4
                w[name]=t.from_numpy(np.fromfile(f,dtype='<f4',count=size//4)).view(*S[name])
            assert f.read((-size)%64)==bytes((-size)%64)
        assert f.tell()==size_of(w) and not f.read(1)
    return w

