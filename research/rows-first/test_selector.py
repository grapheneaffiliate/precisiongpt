"""Exhaustively compare objective bounds for 100 small positive menus.
These are synthetic numerical checks. No model or power data are generated.
"""
from itertools import product
import numpy as np
from selector import choose

def test():
    rng=np.random.default_rng(741)
    exact=0
    for trial in range(100):
        m=1+trial%4
        n=1+trial%7
        g=1+trial%5
        p=rng.dirichlet(np.ones(g),size=n)
        v=rng.normal(size=(m,n,g))
        A=p[None,:,:]*np.exp(v)
        B=p[None,:,:]*v
        def score(y):
            r=A[y,:,np.arange(g)].sum(0)
            return float(np.mean(np.log(r)-B[y,:,np.arange(g)].sum(0)))
        optimum=min(score(np.array(y)) for y in product(range(m),repeat=g))
        y,history=choose(A,B)
        z=score(y)
        assert history['chord_lower_bound']<=optimum+1.e-10
        assert optimum<=z+1.e-10 and z<=min(history['single'])+1.e-10
        assert abs(z-history['kl'])<1.e-10
        if z<=optimum+1.e-10:exact+=1
        assert abs(history['single'][history['start']]+sum(h['linear_change']-h['correction'] for h in history['steps'])-z)<1.e-10
        for k in range(m):
            y0,step=choose(A,B,start=k,max_steps=1)
            assert score(y0)<=step['single'][k]+1.e-10
    # Every suggested candidate is identical. Lower and upper endpoints coincide.
    u=np.full((3,4,5),.2)
    _,r=choose(u,np.zeros_like(u))
    assert not r['steps'] and abs(r['kl']-r['chord_lower_bound'])<1.e-12
    for a,b in [(u,u[1:]),(u*0,u),(-u,u),(u,u*np.nan)]:
        try:choose(a,b)
        except ValueError:continue
        raise AssertionError('Invalid inputs accepted')
    print('100 enumerated menus passed. Best-single start reached the global optimum on',exact,'of 100.')
    print('The iterative algorithm is not guaranteed to find the global optimum.')
if __name__=='__main__':test()
