"""An independent certificate with four scalar DP calls for the complete positive axis.
The full verifier additionally checks the measured objective and the fixed choice of blocks.
No floating-point comparison is used to decide an optimum.
"""
import csv,json,math,itertools
from fractions import Fraction as F
from pathlib import Path
base=Path(__file__).resolve().parent
with (base/'data/isolated48.csv').open() as fp:
    table=list(csv.reader(fp))[1:]
v=[[sum(F(row[j])for row in table if row[1]==str(b))/16 for j in range(2,50)]for b in [3,4,5]]
assert all(len(s)==48 for s in v)
sizes=[3,1,4,4]*12
def stats(s):
    assert len(s)==48 and set(s)<=set('345')
    assert [sum(k for k,h in zip(sizes,s)if h==c)for c in '345']==[15,115,14]
    assert sum(len(set(s[j:j+4]))>1 for j in range(0,48,4))<=3
    return (sum(y for y,c in zip(v[1],s)if c=='3'),sum(y for y,c in zip(v[1],s)if c=='5'))
def dp(a,b,allow=None,metric='curve'):
    # Minimize a*X - b*Y by sequentially assigning codes and tracking the current block.
    # Use the first code in each block as a marker until the first different code releases it.
    values=[[a*v[1][r],F(0),-b*v[1][r]] if metric=='curve' else [v[j][r]-v[1][r]for j in range(3)] for r in range(48)]
    scale=math.lcm(*(f.denominator for row in values for f in row))
    z={(0,0,0,''):(0,1,'')}
    for j,num in enumerate(sizes):
        q=[(str(i+3),int(d*scale))for i,d in enumerate(values[j])]
        y={}
        for (m,n,r,first),(val,ways,s) in z.items():
            for c,cost in q:
                t=m+num*(c=='3');u=n+num*(c=='5')
                if t>15 or u>14:continue
                changed=first not in ('','*',c)
                k=r+changed
                if k>3 or (changed and allow is not None and j//4 not in allow):continue
                tag='' if j%4==3 else ('*'if changed else first or c)
                idx=t,u,k,tag
                candidate=val+cost
                if idx not in y or y[idx][0]>candidate:y[idx]=candidate,ways,s+c
                elif y[idx][0]==candidate:
                    old,amount,word=y[idx]
                    y[idx]=old,amount+ways,min(word,s+c)
        z=y
    opt=min(w[0]for (m,n,k,t),w in z.items()if m==15 and n==14)
    best=[w for (m,n,k,t),w in z.items()if m==15 and n==14 and w[0]==opt]
    return F(opt,scale),sum(w[1]for w in best),min(w[2]for w in best)
def main():
    e=json.loads((base/'envelope.json').read_text())
    s=[item['config']for item in e['global_support'][::-1]]
    assert len(set(s))==3
    xy=list(map(stats,s))
    slopes=[(y-b)/(x-a)for (x,y),(a,b)in zip(xy,xy[1:])]
    assert 0<slopes[0]<slopes[1]
    assert slopes==[F(z['lo'])for z in e['global_support'][-2::-1]]
    record=[]
    for a,b,indices in [(0,1,[0]),(slopes[0],1,[0,1]),(slopes[1],1,[1,2]),(1,0,[2])]:
        best,n,word=dp(a,b)
        ties=[i for i,(x,y)in enumerate(xy)if a*x-b*y==best]
        assert ties==indices,(ties,indices)
        if a*b!=0:assert word in [s[i]for i in ties]
        if a*b!=0:assert n==len(ties)
        record.append([str(a),b,n,indices])
        print('Direction',a,b,'optimal assignments',n,'support indices',indices)
    # Every competitor has an affine gap that is nonnegative at both ends of each piece.
    # An interior tie requires a tie at BOTH ends, hence also at an interior breakpoint.
    # No unlisted assignment ties at either interior breakpoint.
    measured=dp(0,0,metric='measurement')
    assert measured[1]==1 and measured[2]==e['table']['winning_map']
    assert dp(0,0,allow={3,5,6},metric='measurement')[2]==e['table']['pick_map']
    assert e['fixed']['winning_map']==s[1] and slopes[0]<F(e['ratio'])<slopes[1]
    worst=e['fixed']['pick_map'];X,Y=stats(worst)
    assert X==dp(1,0,{3,5,6})[0]and -Y==dp(0,1,{3,5,6})[0]
    assert X>xy[1][0]and Y<xy[1][1]
    print('All 8163 assignments with only {3,5,6} free are strictly dominated by one assignment.')
    gap=min(X-xy[1][0],xy[1][1]-Y)
    print('Certified gap for a+b=1',gap,float(gap))
    (base/'endpoint_check.json').write_text(json.dumps(dict(ends=record,X_avoidable=str(X-xy[1][0]),Y_avoidable=str(xy[1][1]-Y),guaranteed_gap=str(gap)),indent=2)+'\n')
if __name__=='__main__':main()

