"""Independent finite enumeration of the radius-three property on arbitrary symmetric forms."""
from optimize import *
from itertools import product
def check():
    rng=np.random.default_rng(120415)
    trials=0;checks=0
    for n in range(1,6):
        m=32;k=n*64
        a=rng.integers(-5,6,(k,k),np.int32);a+=a.T.copy()
        b=rng.integers(-700,701,(m,k),np.int64)
        d=rng.integers(-10,11,(5,m,k),np.int32)
        d[:,0]=0
        old=rng.integers(0,3,(m,n),np.uint8)
        raw=[t.from_numpy(z)for z in [a,b,d,old]]
        scale=1
        if n==4:
            raw[0]=raw[0]*2**21;raw[1]=raw[1]*2**40;raw[2]=raw[2]*2**19
            scale=2**59
        picks,values,stats=search(*raw)
        menu=np.array(list(product(range(6),repeat=n)))
        idx=menu+np.arange(n)*6
        for h in range(m):
            v=np.zeros((n*6,k),np.int64)
            for i in range(n):v[6*i+1:6*i+6,i*64:i*64+64]=d[:,h,64*i:64*i+64]
            gram=v@a@v.T
            lin=2*(v@b[h])
            e=lin[idx].sum(1)+gram[idx[:,:,None],idx[:,None,:]].sum((1,2))
            for j,name in enumerate(names):
                x=picks[h,j].numpy()
                z=int(e[np.all(menu==x,axis=1)][0])
                assert z*scale==values[h][j]
                if j<2:
                    same=np.count_nonzero(menu!=x,1)<=3
                    if j==0:same&=(~np.isin(menu,[1,2])).all(1)
                    assert z==e[same].min()
                    checks+=int(same.sum())
                if j==2:
                    assert np.array_equal(x,(lin+np.diag(gram)).reshape(n,6).argmin(1))
            trials+=1
    print('Rows',trials,'radius checks',checks,flush=True)
    (folder/'search_tests.json').write_text(json.dumps(dict(rows=trials,edits=checks),indent=2)+'\n')
if __name__=='__main__':check()

