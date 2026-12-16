"""An 18-byte block with a restricted scale and a masked half-step grid.

Run from engine/ after bash ../field/build.sh. Offline fitting uses teacher
features on the same calibration indices as the previous fixed-size runs.
"""
from pathlib import Path
import sys,ctypes as ct
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent/'levels'),str(root.parent/'equaltotal'),str(Path.cwd())]
from model36 import M,np,t,I,P,S,size_of
from train import setup,blocks,new_path,load,sha,SIZE
from projective import moments,operand
from rowcodec import load_extension

ops=ct.CDLL(str(root/'mask.so'))
fit=ct.CDLL(str(root/'encode.so'))
for fn,args in ((ops.mask_dot,[I]*4+[P]*3),(ops.mask_decode,[I]+[P]*2),
                (fit.mask_fit,[I]*7+[P]*4),(fit.mask_diag,[I]*2+[P]*5)):
    fn.argtypes=args;fn.restype=I

class Mask(M.Packed):
    def __init__(self,m,k,buf):
        assert m>0 and k>0 and k%32==0 and buf.numel()==m*(k//32)*18
        assert buf.dtype==t.uint8 and buf.is_contiguous() and buf.device.type=='cpu'
        assert buf.view(-1,18)[:,0].min().item()>0
        self.b=38;self.m=m;self.k=k;self.buf=buf.reshape(-1)
    def dequant(self):
        y=t.empty(self.m,self.k,dtype=t.float32)
        if ops.mask_decode(self.m*(self.k//32),self.buf.data_ptr(),y.data_ptr()):
            raise ArithmeticError('masked decode')
        return y
    def __call__(self,x):
        assert x.device.type=='cpu' and x.dtype==t.float32 and x.shape[-1]==self.k
        a=x.contiguous()
        y=t.empty((*x.shape[:-1],self.m),dtype=t.float32)
        if ops.mask_dot(x.numel()//self.k,self.m,self.k,M.THREADS,self.buf.data_ptr(),a.data_ptr(),y.data_ptr()):
            raise ArithmeticError('masked dot')
        return y

def read(path):
    assert Path(path).stat().st_size==SIZE
    with Path(path).open('rb')as f:
        assert M.G.unpack(f.read(64))==(b'GPT2CPU1',148,1)
        w={}
        for _ in range(148):
            raw,b,m,k,r,size=M.H.unpack(f.read(64))
            name=raw.rstrip(b'\0').decode('ascii')
            assert name not in w and S[name]==((m,k)if k else(m,))and r==0
            if name in M.PROJ:
                assert b==38 and size==m*k//32*18
                w[name]=Mask(m,k,t.from_numpy(np.fromfile(f,dtype=np.uint8,count=size)))
            else:
                assert b==0 and size==m*max(1,k)*4
                w[name]=t.from_numpy(np.fromfile(f,dtype='<f4',count=size//4)).view(*S[name])
            assert f.read((-size)%64)==bytes((-size)%64)
        assert f.tell()==size_of(w) and not f.read(1)
    return w

def sweep(W,x,roots=4,keep=4,steps=8,radius=10,rounds=3):
    assert 0<=roots<=4 and 1<=keep<=10 and steps>=0 and radius>=0 and rounds>=1
    m,k=W.shape
    assert k%32==0 and W.dtype==t.float32 and W.device.type=='cpu'
    H,grad,bias=moments(W,x)
    H=((H+H.T)*.5).contiguous()
    bands=list(range(0,k,32))
    col={}
    for j in bands:
        B=H[j:j+32,j:j+32].double().contiguous()
        L,info=t.linalg.cholesky_ex(B)
        assert not info.item()
        col[j]=(B,t.cholesky_inverse(L))
    z=W.contiguous().clone()
    store=t.zeros(k//32,m,18,dtype=t.uint8)
    out=t.empty(m,32,dtype=t.float32)
    correction=grad(W)
    val=[]
    for round_id in range(rounds):
        g=grad(z).contiguous()
        for j in bands:
            sl=slice(j,j+32)
            B,inv=col[j]
            target=(z[:,sl].double()-g[:,sl].double()@inv).contiguous()
            arr=(target,B,store[j//32],out)
            ret=fit.mask_fit(m,int(round_id==0),roots,keep,steps,radius,M.THREADS,*(v.data_ptr()for v in arr))
            if ret:raise ValueError('mask_fit failed',ret)
            g.addmm_(out-z[:,sl],H[sl])
            z[:,sl]=out
        delta=z-W
        value=float((delta*(delta@H+2*correction)).sum(dtype=t.float64))
        if val:assert value<=val[-1]+max(abs(val[-1]),.001)*1.e-5,(val,value)
        val.append(value)
        bands.reverse()
    w=Mask(m,k,store.transpose(0,1).contiguous())
    assert t.equal(w.dequant(),z)and t.isfinite(z).all()
    return w,bias(w),val
