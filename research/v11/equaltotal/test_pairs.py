"""Independent enumeration of small signed coupled objectives and the finite product grids."""
from allocate import *
from itertools import product
def test_scales():
    rng=np.random.default_rng(9302)
    p3=np.arange(0,0x7c00,8,dtype=np.uint16).view(np.float16).astype(np.float64)
    p5=np.arange(0,0x7c00,4,dtype=np.uint16).view(np.float16).astype(np.float64)
    p3=np.unique(np.r_[-p3,p3]);p5=np.unique(np.r_[-p5,p5])
    a=np.exp(rng.uniform(-5,5,256));c=np.exp(rng.uniform(-5,5,256))
    b=np.sqrt(a*c)*rng.uniform(-.999,.999,len(a))
    v,w=rng.normal(size=(2,len(a)))
    terms=np.stack([a,b,c,v,w],axis=1).copy()
    out=np.empty((len(a),3),np.float64)
    f=proposals.pairscales;f.argtypes=[I,P,P];f.restype=I
    assert f(len(a),terms.ctypes.data,out.ctypes.data)==0
    for (aa,bb,cc,u,h),(x,y,n)in zip(terms,out):
        yy=(h-bb*p3)/cc
        high=p5[np.minimum(len(p5)-1,np.searchsorted(p5,yy))]
        low=p5[np.maximum(0,np.searchsorted(p5,yy)-1)]
        def cost(a,b):return aa*a*a+cc*b*b+2*bb*a*b-2*(u*a+h*b)
        best=np.min(np.minimum(cost(p3,high),cost(p3,low)))
        assert abs(best-cost(x,y))<=1.e-10*max(1.,abs(best))
    print('Bivariate checks',len(a),'mean visits',out[:,2].mean(),'max',out[:,2].max())
def test_solver(samples=33):
    rng=np.random.default_rng(1238);nrows=0;maxvis=0
    for n in range(1,7):
        m=samples;k=n*64
        R=rng.integers(-7,8,(k,k),dtype=np.int32)
        A=t.from_numpy(R+R.T)
        B=t.from_numpy(rng.integers(-3000,3001,(m,k),dtype=np.int64))
        D=t.from_numpy(rng.integers(-43,44,(2,m,k),dtype=np.int32))
        B[0].zero_();D[:,0].zero_()
        if n==5:
            D*=2**19;A*=2**22;B*=2**41
        out,greedy,stats,values=run_solver(A,B,D)
        assert not stats[:,5].any()
        maxvis=max(maxvis,int(stats[:,0].max()))
        chk=integer_rows(A,B,D,out);chk2=integer_rows(A,B,D,greedy)
        AA=A.numpy().astype(np.int64)
        dp=list(product(range(3),repeat=n))
        for i in range(m):
            assert chk[i]==values[i][0]and chk2[i]==values[i][1]
            # Enumerate each small case. Use a sum of full-matrix products on
            # independently constructed vectors, factoring out a common power of two.
            raw=np.zeros((n*3,k),dtype=np.int64)
            for j in range(n):
                raw[j*3+1:j*3+3,j*64:j*64+64]=D[:,i,j*64:j*64+64].numpy().astype(np.int64)
            g=B[i].numpy()
            if n==5:
                raw=raw>>19;g=g>>41
            scales=1<<(60 if n==5 else 0)
            h=AA if n!=5 else AA>>22
            parts=raw@h@raw.T
            lin=raw@(2*g)
            best=min((sum(int(lin[u])for u in ids)+sum(int(parts[u,v])for u in ids for v in ids))*scales for ids in ([3*j+b for j,b in enumerate(q)]for q in dp))
            assert best==values[i][0],(i,n,best,values[i][0])
            nrows+=1
    print('Exact solver checks',nrows,'max nodes',maxvis)
def pilot():
    w,_=setup();z=load(new_path('two'))
    _,features=next(blocks(w))
    for key,x in features.items():
        if key not in ['h.0.attn.c_proj.weight','h.0.mlp.c_proj.weight']:continue
        a=z[key]
        m=48
        small=M.Packed(4,m,a.k,a.buf[:m*a.k//32*18].clone())
        ans,info,s=build_part(w[key][:m],small,x,key)
        print(key,'checks',info['shape'],'nodes',info['largest_search'],'root_free',info['maximum_free'],'solve seconds',round(s,2),info['mixed']['modes'])
if __name__=='__main__':
    test_scales();test_solver()
    if '--model'in sys.argv:pilot()

