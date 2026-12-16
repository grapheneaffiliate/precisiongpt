from transport import *
if __name__=='__main__':
    tic=time.monotonic()
    W=restore('teacher')
    x,_,_=M.panels('validation',1,768)
    p=M.run(x,W)
    tr=Transport(restore('affine'),restore('six'))
    d,obs=tr.attribute(x,p,True)
    print({k:v for k,v in d.items()if type(v) is float})
    rev,opp=tr.attribute(x,p,True,True)
    e=max(float((obs[k]+opp[k]).abs().max()) for k in obs)
    assert e<1e-11
    print(e,'elapsed',time.monotonic()-tic)
