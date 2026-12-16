"""Descriptive check on all tokens of the first eight calibration windows.

Use four threads from engine, after finite. The 512 tokens are correlated.
This measures a property of the two output distributions, not held-out quality.
"""
from transport import *
from frontier import envelope,h as log_sinhc
from geometry import lsm,kl,tilted
from calibration import write

def run():
    a=restore('affine');b=restore('six')
    assert M.THREADS==4
    x,_,ids=M.panels('validation',8,768)
    f=path/'accounting.json'
    acct=json.loads(f.read_text())
    assert acct['input_ids'][:8]==ids
    cols=['window_id','position','max_abs_logratio','C','excess','budget_bound','unconstrained','quartic','observed_upper']
    out=[]
    for j in range(8):
        aa=dbl(M.run(x[j:j+1],a)[0]).log_softmax(-1)
        bb=dbl(M.run(x[j:j+1],b)[0]).log_softmax(-1)
        L=lmean(aa,bb);L/=L.sum(-1,keepdims=True)
        aa=aa.numpy();bb=bb.numpy()
        for k in range(0,64,8):
            X=aa[k:k+8];Y=bb[k:k+8]
            R=np.max(np.abs(Y-X),-1)
            l=lsm(.5*(X+Y)+log_sinhc(Y-X))
            assert np.max(np.abs(np.exp(l)-L[k:k+8].numpy()))<1.e-12
            p=tilted(X,Y,44)
            C=kl(p,X);loss=kl(l,p)
            approx=kl(l,lsm((X+Y)*.5))
            assert np.max(np.abs(kl(l,X)-kl(l,Y)))<1.e-11
            assert np.max(np.abs(kl(p,X)-kl(p,Y)))<1.e-11
            assert np.max(np.abs(kl(l,X)-C-loss))<1.e-11
            for z in range(8):
                r=R[z]
                out.append([ids[j],k+z,*map(float,[r,C[z],loss[z],envelope(r,C[z]),envelope(r),r**4/4608,approx[z]])])
        print('Head check',j+1,flush=True)
    file=path/'head.csv'
    with file.open('w',newline='')as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(cols);writer.writerows(out)
    from headstats import analyze
    analyze()
if __name__=='__main__':run()

