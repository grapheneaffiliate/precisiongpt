"""Using all the bits of the actual GGML Q4_0 grid.
32 integers and one stored signed FP16 scale per group. No extra parameters in deployment.
"""
import sys,ctypes as ct
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(here.parent/'calibrated')]
from grids import Grid,M,t,np,get_lib
from mechanism import rounded
def operand(x):
    x=x.contiguous();y=t.empty_like(x)
    assert x.dtype==t.float32 and x.ndim==2 and x.size(1)%32==0 and x.device.type=='cpu'
    fn=ct.CDLL(str(Path(M.__file__).resolve().parent/'cpu/liboperand.so')).operand_q8_0
    fn.argtypes=2*[ct.c_int]+2*[ct.c_void_p];fn.restype=ct.c_int
    if not fn(*x.shape,x.data_ptr(),y.data_ptr()):raise ValueError('Rounding failed')
    return y
class SmallGrid(Grid):
    def __init__(self,b):
        assert b.b==4 and b.k%32==0
        self.base=b;self.b=4;self.levels=15
        self.buf=b.buf.numpy().reshape(-1,18)
        x=self.buf[:,2:]
        self.q=t.from_numpy(np.concatenate((x&15,x>>4),axis=1).reshape(b.m,b.k).copy())
        self.scales=t.from_numpy(self.buf[:,:2].copy().view('<f2').reshape(b.m,-1).astype('float32'))
        self.step=self.scales.repeat_interleave(32,dim=1).contiguous()
        self.z=b.dequant()
        assert t.equal(self.pack(self.q).buf,b.buf)
        assert t.equal((self.q.float()-8)*self.step,self.z)
    def pack(self,q,scales=None):
        assert q.shape==self.q.shape and q.dtype==t.uint8 and int(q.amax())<16
        y=self.buf.copy()
        c=q.contiguous().view(-1,32).numpy()
        y[:,2:]=c[:,:16] | (c[:,16:]<<4)
        if scales is not None:
            s=scales.contiguous().view(-1,1).numpy().astype('<f2')
            assert np.isfinite(s).all()and np.array_equal(s.reshape(-1),scales.numpy().reshape(-1))
            y[:,:2]=s.view(np.uint8)
        return M.Packed(4,self.base.m,self.base.k,t.from_numpy(y.ravel()))
def ray_fn():
    f=ct.CDLL(str(here/'rays.so')).ray
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*6;f.restype=ct.c_int
    return f
def rays(grid,H,G,rounds=2,depth=8,pairs=1):
    # Sweep the groups, updating the gradient by an exact block product
    # whenever a new group is accepted. The group optimizer handles one row
    # at a time. A final check on packed numbers protects against loss of precision.
    fn=ray_fn()
    z=grid.z.clone();s=grid.scales.clone();c=grid.q.to(t.int8)-8
    m,k=c.shape;g=G.contiguous().clone();H=H.contiguous()
    assert s.shape==(m,k//32)
    assert g.shape==z.shape==(m,k)and H.shape==(k,k)
    assert all(v.is_contiguous() and v.dtype==t.float32 for v in (z,g,s,H))
    assert c.is_contiguous() and t.allclose(H,H.T,rtol=2.e-5,atol=1e-6)
    stats=t.zeros(m,6,dtype=t.float64)
    summary=t.zeros(6,dtype=t.float64)
    groups=list(range(0,k,32))
    for _ in range(rounds):
        for j in groups:
            idx=slice(j,j+32)
            old=z[:,idx].clone()
            ptr=[v.data_ptr()for v in (H[j:,j:],g[:,j:],c[:,j:],s[:,j//32:],z[:,j:],stats)]
            ret=fn(m,k,depth,pairs,M.THREADS,*ptr)
            assert ret==0
            summary+=stats.sum(0)
            g.addmm_(z[:,idx]-old,H[idx])
        groups.reverse()
    new=grid.pack((c+8).to(t.uint8),s)
    assert t.equal(new.dequant(),z)
    dz=z-grid.z
    recheck=-(dz*(2*G+dz@H)).sum(dim=1,dtype=t.float64)
    assert t.isfinite(recheck).all()
    fail=recheck<0
    if fail.any():
        s[fail]=grid.scales[fail]
        c[fail]=grid.q[fail].to(t.int8)-8
        new=grid.pack((c+8).to(t.uint8),s)
    ok=float(recheck.clamp_min(0.).sum())
    assert abs(float(summary[0])-ok)<3.e-5*max(ok,.001)
    return new,dict(decrease=ok,code_changes=int((c+8!=grid.q).sum()),scale_changes=int((s!=grid.scales).sum()),
        reverted=int(fail.sum()),steps=int(summary[1]),axis_screens=int(summary[2]),
        half_evaluations=int(summary[3]),pair_changes=int(summary[4]),group_visits=int(summary[5]))
def moments(W,x,imp=.12,kind='q4',use_actual=True,center=True):
    x=x.reshape(-1,x.shape[-1]).contiguous()
    u=operand(x) if kind=='q4'else rounded(x)
    a=x.double().mean(0);b=u.double().mean(0)
    xx=x-a.float()
    diag=xx.square().mean(0)
    X=xx if center else x
    Z=u if use_actual else x
    U=Z-Z.mean(0) if center else Z
    H=(U.T@U)/len(x)
    H.diagonal().add_(diag*imp)
    corr=W@(((U-X).T@U)/len(x))if use_actual else t.zeros_like(W)
    def gradient(z):return (z-W)@H+corr
    def bias(q):return (W.double()@a-q.dequant().double()@b).float() if center else t.zeros(W.size(0))
    return H,gradient,bias

