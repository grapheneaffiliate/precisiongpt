"""Checks against explicit all-ray enumeration, actual packed dot products and half-rounding."""
from projective import *
def single(seed,pair):
    rng=np.random.default_rng(seed)
    m,k=3,32
    W=t.tensor(rng.normal(size=(m,k)).astype(np.float32))
    Q=SmallGrid(M.Packed.make(4,W))
    H0=t.tensor(rng.normal(size=(108,k)).astype(np.float32))
    H=H0.T@H0/108
    G=t.tensor(rng.normal(size=(m,k)).astype(np.float32)*.3)
    new,r=rays(Q,H,G,1,1,pair)
    Z=new.dequant().double().numpy()
    for i in range(m):
        q=Q.q.numpy()[i].astype(np.int32)-8
        w=Q.z[i].double().numpy()
        v=(H.double().numpy()@w)-G.double().numpy()[i]
        D=np.repeat(q[None,:],32*16,axis=0)
        D[np.arange(len(D)), np.repeat(np.arange(32),16)]=np.tile(np.arange(-8,8),32)
        if pair:
            ii,jj=np.triu_indices(k,k=1)
            P=np.repeat(q[None,:],len(ii)*4,axis=0)
            P[np.arange(len(P)),np.tile(ii,4)]+=np.repeat([-1,-1,1,1],len(ii))
            P[np.arange(len(P)),np.tile(jj,4)]+=np.repeat([-1,1,-1,1],len(ii))
            P=P[(P.min(1)>=-8)&(P.max(1)<=7)]
            D=np.concatenate((D,P))
        P=D.astype(np.float64)
        h=H.double().numpy()
        half=((P@v)/((P@h)*P).sum(1)).astype('float16').astype(np.float64)
        P*=half[:,None]
        def score(A):return 2*A@v-((A@h)*A).sum(1)
        assert abs(float(score(Z[i:i+1])[0])-score(P).max())<1.e-9
def joint():
    gen=t.Generator().manual_seed(78124)
    W=t.randn(256,768,generator=gen)*.082
    x=t.randn(2048,768,generator=gen)+.5
    base=M.Packed.make(4,W)
    Q=SmallGrid(base);U=operand(x)
    initial=base(x)
    err=float((initial-U@Q.z.T).norm()/initial.norm())
    assert err<2e-5,err
    H,g,offset=moments(W,x)
    q,r=rays(Q,H,g(Q.z),2,6,1)
    diag=(x-x.mean(0)).square().mean(0)
    def cost(z):return float(((z(x)+offset(z)-x@W.T)**2).sum()/len(x)+.12*((z.dequant()-W).square()*diag).sum())
    gain=cost(base)-cost(q)
    assert gain>0 and abs(gain/r['decrease']-1)<.0003
    print('dot error',err,'decrease',gain,r)
if __name__=='__main__':
    for seed in range(32):
        single(seed,0);single(seed,2)
    print('192 exhaustive single-group checks passed')
    joint()

