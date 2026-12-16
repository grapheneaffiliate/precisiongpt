"""Untrusted numerical proposals for the uniform-permutation converse.

Input products are intentionally made with ordinary floats. No conclusion
follows from a proposal until converse.certify accepts it with integers.
"""
import numpy as np
from converse import (K_SCALE,V_SCALE,STRIDE,LIMIT,RADIUS,T_SCALE,
                     map_grid,blocks,require,price_bound)

def proposal(prepared,steps=16):
    import scipy.sparse as sp
    from scipy.ndimage import maximum_filter1d
    bins,cnt,r=prepared
    grid=map_grid(bins)
    origin,compressed,span,dim=grid
    m=len(span)
    # Use the same upward kernel at the fine grid of bins. The true
    # verifier neither uses SciPy nor needs to repeat the iterations.
    data=np.empty((len(bins),m),np.float64)
    col=np.empty(data.shape,np.int32)
    for seg,idx,mat in blocks(bins,grid):
        col[seg]=idx
        data[seg]=mat/K_SCALE
    K=sp.csr_matrix((data.ravel(),col.ravel(),np.arange(len(bins)+1,dtype=np.int32)*m),shape=(len(bins),dim))
    start=compressed+(bins%STRIDE>=STRIDE//2)+(origin==0)*(bins%STRIDE<STRIDE//2)
    freq=np.bincount(start,weights=cnt,minlength=dim)
    best=-np.inf;units=None
    require(steps>0)
    for j in range(steps):
        cost=K@freq
        require((cost>0).all())
        # A few reciprocal updates, followed by a derivative correction
        # for the entropy term induced by sampling without replacement.
        v=1/cost
        if j>=4:
            for _ in range(4):
                x=np.minimum(1-1.e-5,v)
                v=(1-x+x*np.log(x))/((1-x)**2*cost)
        z=K.T@(v*cnt)
        freq*=z
        if j in (0,3,7,15,steps-1):
            mx=maximum_filter1d(z,m,mode='constant')[compressed]
            a=np.minimum(1.,v*cnt/mx)
            ticks=np.floor(a*V_SCALE*(LIMIT/T_SCALE-2.**-16)).astype(np.int64)
            ticks=np.maximum(1,ticks)
            x=ticks.astype(np.float64)/V_SCALE/cnt
            value=np.sum(cnt*(1+np.log(x)/(1-x)))
            if value>best:best=value;units=ticks
    return units
