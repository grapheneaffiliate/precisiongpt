"""One 36-byte row segment. Never pass a tagged field to a floating-point decoder.
Format number 35 is specific to this research binary. Standard Q4_0 decoders
are incompatible. A segment with both scales finite is byte-exact GGML Q4_0.
"""
from projective import *
from artifact import S,size_of
P=ct.c_void_p;I=ct.c_int
dll=ct.CDLL(str(here/'pair_bind.so'))
for f,args in [(dll.dotpair,[I]*4+[P]*3),(dll.checkpair,[I,I,P]),(dll.unpackpair,[I,I,P,P])]:
    f.argtypes=args;f.restype=I
def encode(q,s,modes):
    # q is signed [m,k], s is [m,k/32], mode [m,k/64], 0=4/4, 1=3/5, 2=5/3.
    codes=np.asarray(q,dtype=np.int8).reshape(-1,2,32)
    scales=np.asarray(s,dtype='<f2').reshape(-1,2)
    assert np.isfinite(scales).all()and np.array_equal(scales.astype(np.float32),np.asarray(s).reshape(-1,2))
    packed=np.zeros((len(codes),2,18),dtype=np.uint8)
    flags=np.asarray(modes).flatten()
    if not (len(flags)==len(codes)and np.isin(flags,[0,1,2]).all()):raise ValueError('bad modes')
    raw=scales.view('<u2').copy()
    low=codes.astype(np.int16)+8
    for i in (0,1):
        j=1-i
        where=flags==i+1
        a=codes[where,i].astype(np.int16)+4
        b=codes[where,j].astype(np.int16)+16
        assert np.all((a>=0)&(a<8))and np.all((b>=0)&(b<32))
        # The spare bit in each 3-bit nibble is the high code bit for the 5-bit mate.
        low[where,i]=a|((b>>4)<<3);low[where,j]=b&15
        f3=raw[where,i];f5=raw[where,j]
        assert not np.any(f3&7)and not np.any(f5&3)
        raw[where,i]=(f3&0x8000)|0x7c00|((f3>>5)&0x3ff)
        raw[where,j]=f5|((f3>>3)&3)
    assert 0<=low.min()and low.max()<16
    packed[:,:,:2]=np.ascontiguousarray(raw).view(np.uint8).reshape(-1,2,2)
    packed[:,:,2:]=low[:,:,:16]|(low[:,:,16:]<<4)
    return packed.flatten()
class PairWeight(M.Packed):
    def __init__(self,m,k,buf):
        assert k%64==0 and buf.numel()==m*(k//32)*18 and buf.dtype==t.uint8
        assert buf.device.type=='cpu'and buf.is_contiguous()
        self.b=35;self.m=m;self.k=k;self.buf=buf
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
def loadpairs(path):
    with Path(path).open('rb')as f:
        assert M.G.unpack(f.read(64))==(b'GPT2CPU1',148,1)
        w={}
        for _ in range(148):
            raw,b,m,k,r,size=M.H.unpack(f.read(64))
            name=raw.rstrip(b'\0').decode('ascii')
            assert name not in w and S[name]==((m,k)if k else(m,))and r==0
            if name in M.PROJ:
                assert b==35 and size==m*k//32*18
                w[name]=PairWeight(m,k,t.from_numpy(np.fromfile(f,dtype=np.uint8,count=size)))
            else:
                assert b==0 and size==m*max(1,k)*4
                w[name]=t.from_numpy(np.fromfile(f,dtype='<f4',count=size//4)).view(*S[name])
            assert f.read((-size)%64)==bytes((-size)%64)
        assert f.tell()==size_of(w) and not f.read(1)
    return w
def validate():
    # All ordinary finite binary16 words and every reduced subnormal and exponent.
    raw=np.arange(65536,dtype='<u2')
    valid=raw[(raw&0x7c00)!=0x7c00]
    assert len(valid)==63488
    assert 2*(len(valid)//8)*(len(valid)//4)<=2**32-len(valid)**2<2*(len(valid)//4)**2
    # All the three-bit scale patterns combined with every possible two-bit spill.
    s3=valid[::8];s5=valid[::4]
    tag=(s3&0x8000)|0x7c00|((s3>>5)&0x03ff)
    assert np.array_equal(((s3>>3)&3)<<3|((tag&0x3ff)<<5)|(tag&0x8000),s3)
    assert all(np.array_equal((s5|i)&0xfffc,s5)for i in range(4))
    print('Scale cardinalities',len(valid),len(s3),len(s5))
    gen=np.random.default_rng(314159)
    for k in [64,768,3072]:
        m=67
        W=t.tensor(gen.normal(size=(m,k)),dtype=t.float32)
        plain=M.Packed.make(4,W);Q=SmallGrid(plain)
        zeros=np.zeros((m,k//64),dtype=np.int32)
        buf=encode((Q.q.to(t.int8)-8).numpy(),Q.scales.numpy(),zeros)
        p=PairWeight(m,k,t.from_numpy(buf))
        assert t.equal(p.buf,plain.buf)and t.equal(p.dequant(),plain.dequant())
        for n in [1,3,8,13,64]:
            x=t.tensor(gen.normal(size=(n,k)),dtype=t.float32)
            assert t.equal(plain(x),p(x))
        modes=gen.integers(0,3,size=zeros.shape)
        b=np.stack((np.where(modes==1,3,np.where(modes==2,5,4)),
                    np.where(modes==1,5,np.where(modes==2,3,4))),axis=-1).reshape(m,-1)
        scales=gen.normal(size=b.shape).astype('<f2').view('<u2')
        scales[b==3]&=0xfff8;scales[b==5]&=0xfffc
        s=scales.view('<f2').astype(np.float32)
        lim=2**(b.repeat(32,axis=-1)-1)
        a=gen.integers(-lim,lim)
        e=a*s.repeat(32,axis=-1)
        mixed=PairWeight(m,k,t.from_numpy(encode(a,s,modes)))
        assert np.array_equal(e,mixed.dequant().numpy())
        for n in [1,3,8,13,64]:
            x=t.tensor(gen.normal(size=(n,k)),dtype=t.float32)
            y=mixed(x)
            reference=operand(x).double()@t.from_numpy(e).double().T
            assert float((y-reference).norm()/reference.norm())<1.e-6
        print(k,'K, every uniform result bitwise equal, mixed units verified')
if __name__=='__main__':validate()

