"""Calibrate heterogeneous exponents before deployment.
All optimizers certified with exact rational input, using outward intervals for square roots.
"""
from inverse import S,T,best,v,base,F,math,json,stats
def bracket(i,method):
    a,b,c=(z[i]for z in v)
    assert a>b>c>0
    if method=='low': z=a/b;return z,z
    if method=='high':z=b/c;return z,z
    if method=='center':
        # Fit both off-anchor log errors in least squares with the FP-background Q4 score fixed.
        # z=2**gamma=sqrt(D3/D5). Bound every root between adjacent rational numbers.
        r=a/c
        m=2**84;n=math.isqrt((r.numerator*m*m)//r.denominator)
        l,h=F(n,m),F(n+1,m)
        assert l*l<=r<h*h
        return l,h
    raise ValueError(method)
def score(config,method):
    vals=[(lo+hi)/2 for lo,hi in [bracket(i,method)for i in range(48)]]
    g=[math.log2(float(z))for z in vals]
    between=[]
    for i,z in enumerate(vals):
        d=S[i]
        assert z>1 and d>0
        between.append([d*z,d,d/z])
    predicted=sum(r[int(b)-3]for r,b in zip(between,config))
    actual=sum(v[int(b)-3][i]for i,b in enumerate(config))
    gap=actual-sum(v[int(b)-3][i]for i,b in enumerate(T))
    lohi=[bracket(i,method)for i in range(48)]
    # To certify this optimizer, separately favor the rival at every coordinate.
    costs=[]
    for i,t in enumerate(config):
        lo,hi=lohi[i]
        costs.append([S[i]*max(z**(4-int(t))-z**(4-int(c))for z in [lo,hi]) for c in '345'])
    assert best(costs)[0]==0
    # Rule out ties with a positive, tiny Hamming bonus for each alternative.
    unique=best([[s+F(int(c!=t),10**18)for c,s in zip('345',row)]for t,row in zip(config,costs)])[0]
    assert unique==0
    return dict(config=config,gamma_min=min(g),gamma_max=max(g),gamma_mean=sum(g)/48,
                gamma=g,at_table_optimum=config==T,calibrated_additive_gap=float(gap),
                table=float(actual),predicted=float(predicted))
def main():
    entries={}
    for method in ['low','high','center']:
        vals=[sum(bracket(i,method))/2 for i in range(48)]
        _,config=best([[-s*z,-s,-s/z]for s,z in zip(S,vals)])
        scores=score(config,method)
        entries[method]=scores
        print(method,config,scores['calibrated_additive_gap'])
    (base/'fits.json').write_text(json.dumps(entries,indent=2)+'\n')
if __name__=='__main__':main()

