"""Exact enumeration of row choices for a synthetic normalized classification example.
32 binary gates, 33 classes, 5 bit columns, 17 contexts. No GPT-2 data here.
"""
import numpy as np
from check import words,supports

def bernoulli(z):
    return 1/(1+np.exp(-z))
def paths(q):
    # Heap indices 0..31 are gates. 32..64 are leaves.
    mass=np.zeros((*q.shape[:-1],65))
    mass[...,0]=1.
    for i in range(32):
        mass[...,2*i+1]=mass[...,i]*(1-q[...,i])
        mass[...,2*i+2]=mass[...,i]*q[...,i]
    assert np.allclose(mass[...,32:].sum(-1),1.)
    return mass
def demo():
    rng=np.random.default_rng(6464)
    n,k=17,5
    logits=rng.normal(size=(n,32))
    h=rng.normal(size=(n,k))
    target=rng.normal(size=(32,k))
    # A correlated logit error uses all the bits of its own gate.
    bits=(np.arange(1<<k)[:,None]>>np.arange(k))&1
    shifts=np.einsum('tk,ik,ak->tia',h,.25*target,1-2*bits)
    shifts+=.22*rng.normal(size=(n,32,1))
    p=bernoulli(logits)
    masses=paths(p)
    q=bernoulli(logits[:,:,None]+shifts)
    p3=p[:,:,None]
    loss=(masses[:,:32,None]*(p3*np.log(p3/q)+(1-p3)*np.log((1-p3)/(1-q)))).mean(0)
    all_ids=np.arange(32)
    # Check leaf KL independently for every one of the 32 common codes.
    def direct(choice):
        student=paths(q[:,all_ids,choice])[:,32:]
        teacher=masses[:,32:]
        return float((teacher*np.log(teacher/student)).sum(-1).mean())
    for code in range(1<<k):
        assert abs(direct(np.full(32,code))-loss[:,code].sum())<1e-13
    base=loss.mean(1)
    oracle=loss.argmin(1)
    opt=loss.min(1)
    gains=base-opt
    S=np.array(supports)
    fixed=S[gains[S].sum(1).argmax()]
    C=np.asarray(words)
    choices=np.stack([np.flatnonzero((C[:,fixed]==bits[oracle[fixed],j]).all(1)) for j in range(k)])
    assert choices.shape==(k,4)
    # Enumerate the 4^5 complete conditional extensions on the selected support.
    tuples=(np.arange(4**k)[:,None]>>(2*np.arange(k)))&3
    patterns=choices[np.arange(k),tuples]
    chosen=C[patterns].transpose(0,2,1)@(1<<np.arange(k))
    assert (chosen[:,fixed]==oracle[fixed]).all()
    costs=loss[all_ids,chosen].sum(1)
    assert abs(costs.mean()-(base.sum()-gains[fixed].sum()))<1e-13
    assert all(abs(direct(y)-v)<1e-13 for y,v in zip(chosen,costs))
    actual=direct(chosen[costs.argmin()])
    assert abs(actual-costs.min())<1e-13
    assert actual<=base.sum()-3/16*gains.sum()+1e-13
    print("Synthetic 33-leaf calculation. Every KL is in nats per context.")
    print("Fair KL %.10f, unrestricted KL %.10f, protected feasible KL %.10f"%(base.sum(),opt.sum(),actual))
    print("All 1024 conditional extensions checked. Exact leaf and gate formulas agree to 1e-13.")
if __name__=='__main__':demo()
