"""ID 36 is a strict superset of PrecisionGPT ID 35 for width divisible by 64."""
from pathlib import Path
import sys,ctypes as ct
folder=Path(__file__).resolve().parent
base=folder.parent/'equaltotal'
sys.path[:0]=[str(base),str(Path.cwd())]
from paircodec import M,t,np,encode,S,size_of
from train import setup,blocks,data,new_path,load,sha,SIZE
table=np.array([-87,-66,-51,-39,-29,-20,-12,-4,4,12,20,29,39,51,66,87],dtype=np.int8)
P=ct.c_void_p;I=ct.c_int
dll=ct.CDLL(str(folder/'bind.so'))
for f,args in [(dll.dotpair,[I]*4+[P]*3),(dll.checkpair,[I,I,P]),(dll.unpackpair,[I,I,P,P])]:
    f.argtypes=args;f.restype=I
def pack(codes,scales,mode):
    # 0=A/A 1=3/5 2=5/3 3=B/A 4=A/B 5=B/B.
    # A is [-8,7]. B is the fixed nonuniform integer alphabet above.
    q=np.asarray(codes).reshape(-1,2,32)
    s=np.asarray(scales).reshape(-1,2)
    m=np.asarray(mode).reshape(-1)
    assert len(q)==len(s)==len(m)and q.dtype==np.int8
    assert np.isin(m,np.arange(6)).all()
    out=np.empty((len(m),2,18),np.uint8)
    old=m<3
    if old.any():out[old]=encode(q[old],s[old],m[old]).reshape(-1,2,18)
    extra=~old
    if extra.any():
        h=s[extra].astype('<f2')
        assert np.isfinite(h).all()and np.array_equal(h,s[extra])
        u=h.view('<u2')
        assert not (u&31).any()
        w=m[extra];z=q[extra];idx=z+8
        bits=np.empty_like(u)
        both=w==5
        bits[both]=(u[both]&0x8000)|0x7c00|((u[both]>>5)&1023)
        for i in [0,1]:
            j=1-i
            which=w==3+i
            a=u[which,i]
            bits[which,i]=(a&0x8000)|0x7fe0|((a>>10)&31)
            bits[which,j]=u[which,j]|((a>>5)&31)
            changed=which|both
            x=np.searchsorted(table,z[changed,i])
            assert (x<16).all()and np.array_equal(table[x],z[changed,i])
            idx[changed,i]=x
        assert idx.min()>=0 and idx.max()<16
        out[extra,:,:2]=bits.view('u1').reshape(-1,2,2)
        out[extra,:,2:]=idx[:,:,:16]|(idx[:,:,16:]<<4)
    return out.ravel()
def unpack(buf):
    # Independent reference, no floating evaluation of tag fields.
    raw=np.asarray(buf).reshape(-1,2,18)
    u=raw[:,:,:2].copy().view('<u2').reshape(-1,2)
    mark=(u&0x7c00)==0x7c00
    n=raw[:,:,2:]
    r=np.concatenate((n&15,n>>4),2)
    q=r.astype(np.int8)-8
    v=u.copy();m=np.zeros(len(u),np.uint8)
    both=mark.all(1)
    q[both]=table[r[both]]
    v[both]=(u[both]&0x8000)|((u[both]&1023)<<5)
    m[both]=5
    for i in [0,1]:
        j=1-i
        single=mark[:,i]&~mark[:,j]
        secondary=(u[:,i]&0x03e0)==0x03e0
        ab=single&secondary
        m[ab]=3+i
        q[ab,i]=table[r[ab,i]]
        v[ab,i]=(u[ab,i]&0x8000)|((u[ab,i]&31)<<10)|((u[ab,j]&31)<<5)
        v[ab,j]=u[ab,j]&0xffe0
        mix=single&~secondary
        m[mix]=1+i
        q[mix,i]=(r[mix,i]&7).astype(np.int8)-4
        q[mix,j]=(r[mix,j]|((r[mix,i]&8)<<1)).astype(np.int8)-16
        v[mix,i]=(u[mix,i]&0x8000)|((u[mix,i]&1023)<<5)|((u[mix,j]&3)<<3)
        v[mix,j]=u[mix,j]&0xfffc
    assert not ((v&0x7c00)==0x7c00).any()
    return q,v.view('<f2').astype('float32'),m

class LevelWeight(M.Packed):
    def __init__(self,m,k,buf):
        assert k%64==0 and buf.numel()==m*(k//32)*18 and buf.dtype==t.uint8
        assert buf.device.type=='cpu'and buf.is_contiguous()
        self.b=36;self.m=m;self.k=k;self.buf=buf
        if dll.checkpair(m,k,buf.data_ptr())!=1:raise ValueError('Invalid scale marker')
    def dequant(self):
        y=t.empty(self.m,self.k,dtype=t.float32)
        if dll.unpackpair(self.m,self.k,self.buf.data_ptr(),y.data_ptr()):raise ArithmeticError('dequant')
        return y
    def __call__(self,x):
        assert x.device.type=='cpu'and x.dtype==t.float32 and x.shape[-1]==self.k
        a=x.contiguous()
        y=t.empty((*x.shape[:-1],self.m),dtype=t.float32)
        if dll.dotpair(x.numel()//self.k,self.m,self.k,M.THREADS,self.buf.data_ptr(),a.data_ptr(),y.data_ptr()):raise ArithmeticError('dot')
        return y
def load36(path):
    with Path(path).open('rb')as f:
        assert M.G.unpack(f.read(64))==(b'GPT2CPU1',148,1)
        w={}
        for _ in range(148):
            raw,b,m,k,r,size=M.H.unpack(f.read(64))
            name=raw.rstrip(b'\0').decode('ascii')
            assert name not in w and S[name]==((m,k)if k else(m,))and r==0
            if name in M.PROJ:
                assert b==36 and size==m*k//32*18
                w[name]=LevelWeight(m,k,t.from_numpy(np.fromfile(f,dtype=np.uint8,count=size)))
            else:
                assert b==0 and size==m*max(1,k)*4
                w[name]=t.from_numpy(np.fromfile(f,dtype='<f4',count=size//4)).view(*S[name])
            assert f.read((-size)%64)==bytes((-size)%64)
        assert f.tell()==size_of(w) and not f.read(1)
    return w
