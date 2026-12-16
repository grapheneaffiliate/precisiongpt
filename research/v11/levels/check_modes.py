"""Test code/scale recovery, both signed zeros, subnormals, limits and packed GEMM."""
from model36 import *
from projective import operand
import json
def exercise():
    rng=np.random.default_rng(1908)
    signed=np.arange(65536,dtype=np.uint16)
    signed=signed[(signed&0x7c00)!=0x7c00]
    total=0;counts=[]
    for mode in range(6):
        n=len(signed)
        # Cover every representable scale in either field including both zero signs.
        u=np.stack([signed,rng.permutation(signed)],1)
        shifts=[[0,0],[3,2],[2,3],[5,5],[5,5],[5,5]][mode]
        for i,z in enumerate(shifts):u[:,i]=(u[:,i]>>z)<<z
        s=u.view('<f2').astype('float32')
        c=rng.integers(-8,8,(n,2,32),dtype=np.int8)
        if mode==1 or mode==2:
            c[:,mode-1]//=2
            c[:,2-mode]=rng.integers(-16,16,(n,32),dtype=np.int8)
        if mode>=3:
            for i in [0,1]:
                if mode==i+3 or mode==5:c[:,i]=table[c[:,i]+8]
        flag=np.full(n,mode,dtype=np.uint8)
        raw=pack(c,s,flag)
        assert len(raw)==36*n
        cc,ss,mm=unpack(raw)
        assert np.array_equal(cc,c)and np.array_equal(ss.view('uint32'),s.view('uint32'))and np.array_equal(mm,flag)
        z=LevelWeight(n,64,t.from_numpy(raw))
        assert np.array_equal(z.dequant().numpy(),(cc*ss[:,:,None]).reshape(-1,64))
        if mode<3:assert np.array_equal(raw,encode(c,s,flag))
        total+=n
        counts.append([len(np.unique(u[:,i]))for i in range(2)])
    # Sharp counting bounds. All finite signed encodings retain the 5-bit exponent.
    count=lambda k:31*(1<<(k-5))
    occupied=count(16)**2+2*count(13)*count(14)
    assert occupied+3*count(11)**2<=1<<32
    assert occupied+4*count(11)**2>1<<32
    assert count(16)**2+2*count(14)**2>1<<32 and occupied+3*count(12)**2>1<<32
    print('Cover',total,'scale pairs',counts,'residual words',(1<<32)-occupied-3*count(11)**2,flush=True)
    ncases=0;err=0
    t.manual_seed(817451)
    for k in (64,768,3072):
        n=97
        flags=rng.integers(0,6,size=n*k//64)
        q=rng.integers(-8,8,(len(flags),2,32),dtype=np.int8)
        for i in [0,1]:
            q[flags==1+i,i]//=2
            b=(flags==2-i)
            q[b,i]=rng.integers(-16,16,(int(b.sum()),32),dtype=np.int8)
            b=(flags==3+i)|(flags==5)
            q[b,i]=table[q[b,i]+8]
        u=rng.uniform(-.01,.01,(len(flags),2)).astype('<f2').view('uint16')&0xffe0
        s=u.view('<f2').astype('float32')
        buf=pack(q,s,flags);z=LevelWeight(n,k,t.from_numpy(buf))
        for h in (1,3,4,5,8,11,12,15,64):
            x=t.randn((h,k));actual=z(x)
            expected=operand(x).double()@z.dequant().double().T
            e=float((actual-expected).abs().max())
            assert t.allclose(actual.double(),expected,atol=1e-5,rtol=1e-5),e
            err=max(e,err);ncases+=1
    print('Packed products',ncases,'max abs',err,flush=True)
    invalid=t.zeros(36,dtype=t.uint8);invalid[0:2]=255;invalid[18:20]=255
    try:LevelWeight(1,64,invalid)
    except ValueError:pass
    else:raise ValueError('Invalid escapes were accepted')
    return dict(scale_trials=total,covered_scales=counts,words_unused=(1<<32)-occupied-3*count(11)**2,
                products=ncases,max_abs=err,malformed_rejected=True)
if __name__=='__main__':
    result=exercise()
    (folder/'tests.json').write_text(json.dumps(result,indent=2)+'\n')

