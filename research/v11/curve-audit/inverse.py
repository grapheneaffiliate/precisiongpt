"""Inverse feasibility for variable exponents on the fixed GPT-2 menu.
All target-optimality decisions use exact integer or fraction arithmetic.
"""
from verify_envelope import F,base,v,sizes,stats,json,math,itertools
S=v[1]
T=json.loads((base/'envelope.json').read_text())['table']['winning_map']
def graph():
    # Independent block transitions. Eliminate any state that cannot finish.
    options=[]
    for a in itertools.product((3,4,5),repeat=4):
        options.append((sum(n for n,k in zip(sizes,a)if k==3),
        sum(n for n,k in zip(sizes,a)if k==5),int(len(set(a))>1),''.join(map(str,a))))
    reach={(0,0,0)};all_steps=[]
    for j in range(12):
        nextset=set();now=[]
        for src in sorted(reach):
            x,y,g=src
            for i,(l,r,u,w)in enumerate(options):
                if x+l>15 or y+r>14 or g+u>3:continue
                dst=(x+l,y+r,g+u);nextset.add(dst)
                now.append((src,i,dst))
        all_steps.append(now);reach=nextset
    active={(x,y,g) for x,y,g in reach if x==15 and y==14}
    for j in reversed(range(12)):
        st=[row for row in all_steps[j] if row[2]in active]
        all_steps[j]=st
        active=set(row[0]for row in st)
    return [a[-1]for a in options],all_steps
patterns,steps=graph()
def best(values):
    """Return maximum score and a witness. Edge scores have arbitrary rational signs."""
    scale=math.lcm(*(v.denominator for r in values for v in r))
    nums=[[int(s*scale) for s in r]for r in values]
    old={(0,0,0):(0,'')}
    for j,layer in enumerate(steps):
        costs=[sum(nums[4*j+k][int(c)-3] for k,c in enumerate(s)) for s in patterns]
        new={}
        for u,i,n in layer:
            val,word=old[u];val+=costs[i]
            if n not in new or val>new[n][0]:new[n]=(val,word+patterns[i])
        old=new
    mx,c=max(old.values())
    stats(c)
    return F(mx,scale),c
def gap(t,c,z):
    return z**(4-int(t))-z**(4-int(c))
def differences(q,target,mid=None):
    # For each rival, separately give the target the most favorable slope.
    lo,hi=F(4)/q,4*q
    return [[s*gap(t,c,(lo if t<c else hi) if t!='4'or mid is None else mid[j]) for c in '345']
        for j,(s,t)in enumerate(zip(S,target))]
def oracle(q,target,mid=None):
    z=differences(q,target,mid)
    return best(z)
def search(target,mid=None,n=25):
    a,b=F(1),F(4)
    val,m=oracle(a,target,mid)
    if not val:return a,a,m,m
    assert oracle(b,target,mid)[0]==0
    rival=m
    for _ in range(n):
        q=(a+b)/2
        y,C=oracle(q,target,mid)
        if y>0:
            rival=C;a=q
        else:b=q
    return a,b,rival,oracle(b,target,mid)[1]
def test():
    for mid in (None,[F(4)]*48):
        l,u,m,c=search(T,mid,22)
        print(round(float(l),9),round(float(u),9),math.log2(float(u)),m,c)
        print('differences',[(i,t,r) for i,(t,r)in enumerate(zip(T,m))if t!=r])
if __name__=='__main__': test()

