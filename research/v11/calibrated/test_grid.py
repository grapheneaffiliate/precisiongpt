from grids import *
from mechanism import rounded
import torch as t
def run():
    g=t.Generator().manual_seed(214)
    for b in (6,14,15):
        W=t.randn(45,768,generator=g)/22
        X=t.randn(256,768,generator=g)
        grid=Grid(M.Packed.make(b,W))
        A=rounded(X)
        Y=X@W.T
        Z=grid.z
        err=A@Z.T-Y
        H=A.T@A
        G=err.T@A
        new,rep=grid.solve(H,G)
        deq=new.dequant()
        oldcost=err.square().sum().item()
        actual=oldcost-(A@deq.T-Y).square().sum().item()
        test=t.norm(A@deq.T-new(X))/t.norm(new(X))
        assert abs(actual/rep['delta']-1)<.001 and actual>0
        assert test<2e-5
        print(b,rep,'gain',actual/oldcost,'dot difference',float(test))
if __name__=='__main__':run()

