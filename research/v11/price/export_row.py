"""Reproduce the integer objective of one real 768-column GPT-2 row."""
from pathlib import Path
import sys,json,hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'equaltotal'))
from allocate import setup,blocks,load,new_path,data,SmallGrid,moments,bank,discretize,run_solver,t,np,M
from price import Instance,solve,check

def export():
    assert M.THREADS==1
    key='h.1.attn.c_proj.weight'
    w,_=setup();ref=load(new_path('two'))
    grid=SmallGrid(ref[key]);Z=grid.z
    x=next(fs[key] for i,fs in blocks(w)if i==1)
    H,grad,db=moments(w[key],x)
    H=((H+H.T)*.5).contiguous()
    G=grad(Z).contiguous()
    q,sc,d,_=bank(H,G,Z)
    A,B,p=discretize(H,G,d)
    digest=hashlib.sha256()
    for u in [A,B,d]:digest.update(memoryview(u.numpy()))
    manifest=json.loads((data/'allocation.json').read_text())['projections'][key]
    assert digest.hexdigest()==manifest['integer_sha256']
    exact,solo,logs,values=run_solver(A,B,d)
    assert not logs[:,5].any()
    # Choose the row with greatest reduction in the modeled objective.
    # This is a demonstration of the arithmetic and has no sampling interpretation.
    index=max(range(len(values)),key=lambda j:values[j][1]-values[j][0])
    def label(i):return 'pair-%02d'%i
    n=A.size(0)//64
    modes=['4/4','3/5','5/3']
    groups=[];edges=[]
    a=A.numpy().astype(np.int64)
    b=B[index].numpy();v=d[:,index].numpy().astype(np.int64)
    def sl(i):return slice(i*64,(i+1)*64)
    def prod(i,u,j,z):
        if not u or not z:return 0
        k=a[sl(i),sl(j)]@v[z-1,sl(j)]
        return sum(int(x)*int(y)for x,y in zip(v[u-1,sl(i)],k))
    for i in range(n):
        choices=[dict(name=modes[0],bytes=36,cost=0)]
        for u in [1,2]:
            loss=prod(i,u,i,u)+2*sum(int(x)*int(y)for x,y in zip(v[u-1,sl(i)],b[sl(i)]))
            choices.append(dict(name=modes[u],bytes=36,cost=loss))
        groups.append(dict(name=label(i),options=choices))
        for j in range(i):
            edges.append(dict(left=label(i),right=label(j),cost=[[2*prod(i,u,j,z)for z in range(3)]for u in range(3)]))
    doc=dict(fixed=0,budget=n*36,groups=groups,edges=edges,
        provenance=dict(projection=key,zero_based_row=index,integer_sha256=digest.hexdigest(),
            objective_units='multiply by 2^(-%d)'%(p+48),choice='largest absolute modeled reduction from the isolated rule in this matrix',
            isolated=solo[index].tolist(),certified=exact[index].tolist()))
    inst=Instance(doc)
    assert inst.cost(exact[index].tolist())==values[index][0]
    assert inst.cost(solo[index].tolist())==values[index][1]
    out=root/'gpt2-row.json'
    out.write_text(json.dumps(doc,indent=2)+'\n')
    cert=solve(inst)
    assert check(inst,cert) and cert['cost']==values[index][0]
    (root/'gpt2-proof.json').write_text(json.dumps(cert,indent=2)+'\n')
    print(key,index,values[index],cert['counts'])
if __name__=='__main__':export()

