"""Independent construction and dense brute force for the diagonal oracle."""
from quant import *
import json

def sign(key,col):
    # Carryless multiplication, reducing degree two by x^2=x+1.
    a,b=col%4,(col//4)%4
    z=(b*(a&1))^(2*b*(a>>1))
    if z&4:z^=7
    parity=((col&key).bit_count()+((key>>6)&z).bit_count()+(key>>5))%2
    return 1-2*parity

def main():
    rng=np.random.default_rng(191611)
    signs=np.array([[sign(m,j)for j in range(32)]for m in range(256)],dtype=np.int32)
    assert len(np.unique(signs,axis=0))==256
    from cover import A
    assert set(map(tuple,signs))=={tuple(a+[t*v for v in a])for a in A for t in (-1,1)}
    for h in range(4):
        s=signs[64*h:64*h+64]
        assert np.array_equal(s[:32],-s[32:])
        assert np.array_equal(s[:32]@s[:32].T,32*np.eye(32,dtype=int))
        for k in range(4):
            if h!=k:assert set(np.unique(s@signs[64*k:64*k+64].T))=={-8,0,8}
    grid=(np.arange(256,dtype='<u2')<<6).view('<f2').astype(np.float32)
    b=np.empty((255*256,18),dtype=np.uint8)
    b[:,0]=np.repeat(np.arange(1,256),256)
    b[:,1]=np.tile(np.arange(256),255)
    t0=np.arange(255*256,dtype='i4')[:,None]
    b[:,2:]=(t0+np.arange(16)[None,:]*17)%256
    q=np.concatenate((b[:,2:]&15,b[:,2:]>>4),axis=1)
    expected=grid[b[:,0],None]*(4*q.astype('i4')-30+signs[b[:,1]])
    v=Mask(len(b),32,t.from_numpy(b)).dequant().numpy()
    assert np.array_equal(expected,v)
    # All 256 mask choices, continuous scale magnitudes including subnormals.
    count=601
    indices=rng.integers(1,256,count,dtype=np.uint8)
    scale=grid[indices].astype('f8')[:,None]
    x=rng.normal(size=(count,32))*scale*15
    x[:3]=0;x[3:6]=scale[3:6]*30
    d=np.exp(rng.normal(size=x.shape))
    loss=np.empty(count,dtype='f8')
    mask=np.empty(count,dtype=np.uint8)
    def ref(offset):
        dirs=(np.arange(16)*4-30+offset)
        return (((x[:,:,None]-scale[:,:,None]*dirs)**2).min(-1)*d)
    a,b=ref(1),ref(-1)
    trial=((a+b).sum(1,keepdims=True)+(a-b)@signs.T)/2
    # Compare the attained error, even in case of a tie.
    for roots in (0,1,2,3,4):
        assert not fit.mask_diag(count,roots,*(y.ctypes.data for y in (x,d,indices,mask,loss)))
        ids=np.arange(64*roots)if roots else np.array([0,32])
        assert np.isin(mask,ids).all()
        best=trial[:,ids].min(1)
        actual=np.where(signs[mask]>0,a,b).sum(1)
        assert np.allclose(loss,best,rtol=1e-12,atol=0.)
        assert np.allclose(actual,best,rtol=1e-12,atol=0.)
        assert (best<=.5*((a+b).sum(1)-(np.linalg.norm(a-b,axis=1) if roots else 0))*(1+1e-12)).all()
    countdot=0;worst=0.
    for m,k in [(11,32),(33,256),(37,768),(137,3072)]:
        b=rng.integers(0,256,size=(m*(k//32),18),dtype='u1')
        b[:,0]=rng.integers(15,203,len(b),dtype='u1')
        model=Mask(m,k,t.from_numpy(b))
        w=model.dequant().double()
        for n in (1,7,8,9,16,33,64):
            a=t.from_numpy(rng.normal(size=(n,k)).astype('f'))
            z=model(a).double()
            u=operand(a).double()
            f=u@w.T;den=u.abs()@w.abs().T
            err=float(((f-z).abs()/den.clamp_min(1e-30)).max())
            assert err<2e-6,err
            worst=max(worst,err);countdot+=z.numel()
    result=dict(groups=255*256,nibbles=255*256*32,distinct=len(signs),
                choices=count*5,scalar_dots=countdot,max_normwise=worst)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
