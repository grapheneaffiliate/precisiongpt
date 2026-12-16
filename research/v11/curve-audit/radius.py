"""Exact bound on the exponent range needed for the per-format winner.
There are no numerical tolerances in the optimality or tie tests. The argument
uses one fixed competitor and one dynamic program over the ordered quadratic
field. All decimals in the archived score table are treated as exact inputs.
"""
from inverse import S,T,patterns,steps,stats,F,math,base,json
# Search produces these two short witnesses. The verification doesn't trust the search.
RIVAL='354344435555454344444444444444444444444444444444'
SIGNS='+-++--+-+-+-+-0-000+-0-+-+-+-+-+0000000000000000'
scale=4*math.lcm(*(s.denominator for s in S))
def row(i,x,sigma):
    # q times target minus competitor cost, multiplied by a common integer factor.
    # z_i = 4 q**sigma. Gamma = 2 + sigma*log2(q).
    coeff=[0,0,0]
    for sign,c in [(1,T[i]),(-1,x)]:
        e=4-int(c)
        a=scale*S[i]*F(4)**e
        assert a.denominator==1
        coeff[1+sigma*e]+=sign*int(a)
    return tuple(coeff)
def coeffs(tup):
    return tuple(map(sum,zip(*tup)))
def witness():
    # All T_i < C_i gains strictly increase in z, all T_i > C_i decrease.
    # An adversary can optimize each projection independently against this one rival.
    return coeffs([row(i,r,-1 if t<r else 1) for i,(t,r)in enumerate(zip(T,RIVAL))])
C,B,A=witness()
def P(q):return A*q*q+B*q+C
assert A<0 and P(F(1))>0 and P(F(4))<0
def root_sign(a,b):
    # Sign of a+b*q at the root in (1,4) of P(q). P is positive to its left
    # within that interval and negative to its right.
    if b==0:return (a>0)-(a<0)
    if b<0:return -root_sign(-a,-b)
    if -a<=b:return 1
    if -a>=4*b:return -1
    v=A*a*a-B*a*b+C*b*b
    return (v>0)-(v<0)
def reduce_poly(z):
    # Multiply by positive -A to retain integer coordinates and preserve order.
    c,b,a=z
    return -A*c+C*a,-A*b+B*a
def certify(endpoint=None):
    # DP states are histogram counts and number of nonuniform blocks used.
    assert len(SIGNS)==len(T)==len(RIVAL)==48
    assert all(t=='4' or (t=='3' and s=='-') or (t=='5' and s=='+') for t,s in zip(T,SIGNS))
    costs=[[row(j,c,{'-':-1,'+':1,'0':0}[sigma])for c in '345']for j,sigma in enumerate(SIGNS)]
    old={(0,0,0):((0,0),1,'','',1)}
    def compare(u,v):return root_sign(u[0]-v[0],u[1]-v[1])
    def append(dic,u,x,n,first,last,ways):
        if u not in dic:
            dic[u]=(x,n,first,last,ways)
        else:
            prev,m,left,right,count=dic[u]
            test=compare(x,prev)
            if test<0:dic[u]=(prev,m,left,right,count+ways)
            elif test>0:dic[u]=(x,n,first,last,count+ways)
            else:dic[u]=(x,n+m,min(first,left),max(last,right),count+ways)
    for j,layer in enumerate(steps):
        edges=[coeffs([costs[4*j+k][int(c)-3]for k,c in enumerate(s)])for s in patterns]
        if endpoint is None:val=[reduce_poly(e)for e in edges]
        else:
            p,d=endpoint.numerator,endpoint.denominator
            val=[(a*p*p+b*d*p+c*d*d,0) for c,b,a in edges]
        new={}
        for src,i,dst in layer:
            (x,y),n,first,last,ways=old[src];a,b=val[i]
            append(new,dst,(x+a,y+b),n,first+patterns[i],last+patterns[i],ways)
        old=new
    result={}
    for value in old.values():append(result,0,*value)
    (a,b),ties,left,right,count=result[0]
    assert count==1593900
    assert root_sign(a,b)==0,'A competitor is strictly better'
    return dict(feasible=count,minimizers=ties,first=left,last=right)
def main():
    stats(T);stats(RIVAL)
    assert T!=RIVAL
    for i,(t,r)in enumerate(zip(T,RIVAL)):
        if t!=r:assert SIGNS[i]==('-' if t<r else '+')
    a,b=F(1),F(4)
    for _ in range(64):
        m=(a+b)/2
        if P(m)>0:a=m
        else:b=m
    assert P(a)>0 and P(b)<0
    at=certify()
    above=certify(b)
    assert at['minimizers']==2 and {at['first'],at['last']}=={T,RIVAL}
    assert above['minimizers']==1 and above['first']==T
    g=math.gcd(A,B,C)
    record=dict(target=T,rival=RIVAL,signs=SIGNS,polynomial=[A//g,B//g,C//g],
        bracket=[str(a),str(b)],factor=float(b),radius=math.log2(float(b)),
        exact=at,upper=above)
    (base/'radius.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()

