"""Codec for fixed GGML Q4_K, Q5_K and Q6_K code grids and covariance-aware corrections."""
from pathlib import Path
import ctypes as ct, numpy as np,torch as t
import model as M
here=Path(__file__).resolve().parent
def get_lib():
    lib=ct.CDLL(str(here/'descent.so'))
    fn=lib.descent;fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*6;fn.restype=ct.c_longlong
    return fn
class Grid:
    def __init__(self,base):
        self.base=base;b=base.b;self.b=b
        assert b in (14,15,6)and base.k%256==0
        self.levels={14:15,15:31,6:63}[b]
        self.buf=buf=base.buf.numpy().reshape(-1,{14:144,15:176,6:210}[b])
        # The order of bit planes is fixed by ggml-common.h and ggml-quants.c.
        if b==6:
            x=buf[:,:128].reshape(-1,2,2,32);z=buf[:,128:192].reshape(-1,2,1,32)
            shift=np.array([0,2,4,6],dtype=np.uint8)[None,None,:,None]
            q=np.concatenate([x&15,x>>4],axis=2) | (((z>>shift)&3)<<4)
        else:
            x=buf[:,-128:].reshape(-1,4,1,32)
            q=np.concatenate([x&15,x>>4],axis=2)
            if b==15:
                z=buf[:,16:48].reshape(-1,1,1,32)
                shift=np.arange(8,dtype=np.uint8).reshape(1,4,2,1)
                q|=((z>>shift)&1)<<4
        self.q=t.from_numpy(q.reshape(base.m,base.k).copy())
        self.z=base.dequant()
        assert t.equal(self.pack(self.q).buf,base.buf)
        # Let the actual kernel decode one interval. Use a zero center to avoid
        # subtracting a large negative offset for the 6-bit symmetric grid.
        center=32 if b==6 else 0
        neutral=t.full_like(self.q,center)
        z0=self.pack(neutral).dequant()
        self.step=self.pack(neutral+1).dequant()-z0
        rem=(z0+self.step*(self.q.float()-center)-self.z).abs().max().item()
        assert rem<3e-6,rem
    def pack(self,q):
        assert q.shape==(self.base.m,self.base.k)and q.dtype==t.uint8
        assert int(q.amax())<=self.levels
        out=self.buf.copy()
        if self.b==6:
            c=q.numpy().reshape(-1,2,4,32)
            out[:,:128]=((c[:,:,:2,:]&15)|(c[:,:,2:,:]<<4)).reshape(-1,128)
            high=c>>4
            out[:,128:192]=(high[:,:,0]|(high[:,:,1]<<2)|(high[:,:,2]<<4)|(high[:,:,3]<<6)).reshape(-1,64)
        else:
            c=q.numpy().reshape(-1,4,2,32)
            out[:,-128:]=((c[:,:,0,:]&15)|(c[:,:,1,:]<<4)).reshape(-1,128)
            if self.b==15:
                high=c.reshape(-1,8,32)>>4
                out[:,16:48]=np.bitwise_or.reduce(high<<np.arange(8,dtype=np.uint8)[None,:,None],axis=1)
        return M.Packed(self.b,self.base.m,self.base.k,t.from_numpy(out.ravel()))
    def solve(self,H,G,passes=4,order='diag'):
        # H is k by k and G contains the row gradients divided by two at Z.
        n,k=self.base.m,self.base.k
        H=H.float().contiguous();G=G.float().contiguous()
        assert H.shape==(k,k)and G.shape==(n,k)
        assert t.isfinite(G).all()and t.isfinite(H).all()
        assert t.allclose(H,H.T,rtol=2e-5,atol=1e-5)
        steps=self.step.contiguous();q=self.q.clone();g=G.clone();decr=t.zeros(n,dtype=t.float64)
        idx=H.diagonal().argsort(descending=True).int() if order=='diag'else t.arange(k,dtype=t.int32)
        assert all(a.is_contiguous()for a in (H,steps,g,q,idx,decr))
        count=get_lib()(n,k,passes,self.levels,M.THREADS,*(a.data_ptr()for a in (H,steps,g,q,idx,decr)))
        packed=self.pack(q)
        delta=packed.dequant()-self.z
        direct=-(delta*(2*G+delta@H)).sum(dim=1,dtype=t.float64)
        # Recheck using the actual stored numbers. Roll back rows with no improvement.
        rejected=direct<0
        if bool(rejected.any()):
            q[rejected]=self.q[rejected];packed=self.pack(q)
        return packed,dict(flips=count,changed=int((self.q!=q).sum()),ratio=float((self.q!=q).float().mean()),rejected=int(rejected.sum()),pred=float(decr.sum()),delta=float(direct.clamp_min(0).sum()))

