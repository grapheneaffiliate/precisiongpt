"""One code grid for token lookup and next-token logits. Both paths use the same free coefficients.
Eliminate the stored side matrix analytically. Optimize the resulting integer problem locally.
"""
from phase1 import *
def quantities(h,tab,penalty=1.0):
    A,B=tab.A.double(),tab.B.double();d,k=A.shape
    # Rows = examples. P acts on column states. Q is GGML's real rounded activation operand.
    p=t.eye(d,dtype=t.double)-A@B.T
    c=h@tab.B;un=h-c@tab.A.T
    quant=rounded(un)
    n=len(h);eta=penalty*float((un.double()**2).mean())
    X=t.cat([quant.double()/n**.5,eta**.5*p.T],dim=0)
    U=t.cat([h.double()@B/n**.5,eta**.5*B],dim=0)
    V=t.cat([h.double()@p.T/n**.5,eta**.5*p.T],dim=0)
    # D0 = YA. Objective for a free displacement R=D-D0 is
    # ||(Z-Y) X^T + Y(X-V)^T + R U^T||_F^2. Project out U in the sample dimension.
    XtU=X.T@U;WtU=(X-V).T@U
    inv=t.linalg.inv(U.T@U)
    XR=X-U@(inv@XtU.T)
    H=XR.T@XR
    GX=(X-V).T@XR
    assert t.linalg.norm(U.T@XR)<1e-8
    assert t.allclose(H,X.T@XR,atol=1e-7,rtol=1e-6)
    return dict(H=H,GX=GX,DZ=XtU@inv,DY=WtU@inv,X=X,V=V,U=U,eta=eta)
def side(y,tab,z,terms):
    d=(z-y)@terms['DZ'].float()+y@terms['DY'].float()
    return tab.D-d
def headfit(h,wtab,tab,penalty=1.,passes=4):
    q=quantities(h,tab,penalty)
    y=wtab-tab.mu;nd=tab.Z.m;grid=Grid(tab.Z);z=grid.z
    H=q['H'].float()
    G=(z-y)@H+y@q['GX'].float()
    Z,report=grid.solve(H,G,passes)
    res={}
    for typ,new,adjust in [('side',tab.Z,True),('codes',Z,False),('joint',Z,True)]:
        z=new.dequant()
        D=side(y,tab,z,q)if adjust else tab.D
        res[typ]=TiedTable(new,tab.A,tab.B,D,tab.mu)
    # Independent conditional least squares on an evenly-spaced subset.
    s=t.arange(0,nd,513)
    X,V,U=q['X'],q['V'],q['U']
    audit={}
    for method,table in [('original',tab),*res.items()]:
        Zs=table.Z.lookup(s).double();Y=y[s].double()
        E=(Zs-Y)@X.T+Y@(X-V).T
        R=(table.D[s]-tab.D[s]).double()
        target=t.linalg.lstsq(U,-E.T).solution.T
        loss=float(t.square(E+R@U.T).sum())
        best=float(t.square(E+target@U.T).sum())
        anti=float(t.square((R-target)@U.T).sum())
        assert abs(loss-best-anti)<1e-6*max(1.,loss)
        if method in ('side','joint'):
            assert abs(loss-best)<1e-6*max(1.,loss)
        audit[method]=[loss,best,anti]
    assert audit['joint'][0]<audit['original'][0] and audit['joint'][0]<=audit['codes'][0]+.0001
    return res,dict(optimizer=report,orthogonality=audit,eta=q['eta'],penalty=penalty)
def encode(f):
    w=original('teacher');m=original('projected')
    h=t.from_numpy(np.load(out/'head_features.npy',allow_pickle=False))
    st=time.monotonic();results,info=headfit(h,w['wte.weight'],m['wte.weight'],penalty=f)
    print('Head fit sec',time.monotonic()-st,info,flush=True)
    prefix='head'+str(f)+'_'
    for name,tab in results.items():
        path=out/(prefix+name+'.bin')
        size=save({**m,'wte.weight':tab},path)
        assert size==size_of(m)
        info[name]=dict(bytes=size,sha256=sha(path))
    (out/(prefix+'log.json')).write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':encode(float(sys.argv[1])if len(sys.argv)>1 else 1.)

