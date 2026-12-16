"""Independently pursue the same 82,944 optima with translated integer squares.

The second run explicitly checks every factor. The branch rule may differ.
Hashes bind all input coefficients, as well as the picked code and scale bytes.
"""
import allocate as A
from allocate import *
from test_pairs import test_solver
def dual():
    f=ct.CDLL(str(here/'dual.so')).solve_exact
    f.argtypes=A.compute.argtypes;f.restype=A.compute.restype
    A.compute=f
def check():
    w,_=setup();ref=load(new_path('two'))
    history=json.load(open(data/'allocation.json'))
    assert history['source']==A.codebook()
    assert M.THREADS==history['threads']
    details={};start=time.monotonic()
    def result(W,ref,x,key):
        grid=SmallGrid(ref);Z=grid.z;m,k=Z.shape
        H,grad,db=moments(W,x)
        H=((H+H.T)*.5).contiguous()
        G=grad(Z).contiguous()
        q,sc,delta,detail=bank(H,G,Z)
        a,b,p=discretize(H,G,delta)
        digest=hashlib.sha256()
        for u in [a,b,delta]:digest.update(memoryview(u.numpy()))
        rec=history['projections'][key]
        assert digest.hexdigest()==rec['integer_sha256']and p==rec['scale_exponent']
        exact,solo,logs,costs=robust_solve(a,b,delta,key)
        for j,(name,picks)in enumerate([('mixed',exact),('local',solo)]):
            assert sum(v[j]for v in costs)==int(rec[name]['total_integer'])
            z=choose(grid,q,sc,picks)
            assert hashlib.sha256(memoryview(z.buf.numpy())).hexdigest()==rec[name]['payload_digest']
        return dict(rows=m,old_nodes=rec['search_nodes'],new_nodes=int(logs[:,0].sum()),
            old_peak=rec['largest_search'],new_peak=int(logs[:,0].max()),prunes=int(logs[:,1].sum()),
            factors=int(logs[:,7].sum()),translations=int(logs[:,2].sum()),nonzero=int(logs[:,4].sum()),
            root_factors=int(((logs[:,0]==1)&(logs[:,7]==1)).sum()),hardest_row=int(logs[:,0].argmax()),
            peak_index=int(logs[266,0])if key=='h.1.mlp.c_proj.weight'else None)
    for i,features in blocks(w):
        for k,x in features.items():
            details[k]=result(w[k],ref[k],x,k)
        print('verified',i,'elapsed',round(time.monotonic()-start),'nodes',sum(v['new_nodes']for v in details.values()),flush=True)
    total={k:sum(v[k]for v in details.values())for k in ['rows','old_nodes','new_nodes','prunes','factors','translations','nonzero','root_factors']}
    assert len(details)==48 and total['rows']==82944
    doc=dict(previous=sha(data/'allocation.json'),threads=M.THREADS,source={f:sha(here/f) for f in ['audit_solver.py','dual.inc','dual_audit.inc','shift.inc','build.sh']},totals=total,per_projection=details)
    (data/'translated.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(total,flush=True)
if __name__=='__main__':
    dual()
    if '--check'in sys.argv:test_solver(185)
    if '--real'in sys.argv:check()

