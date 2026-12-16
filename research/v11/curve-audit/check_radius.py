"""Second verification by direct enumeration and rational interval bounds.
This file intentionally does not use the graph, polynomial code or comparisons of radius.py.
"""
import math, json, csv, itertools, hashlib
from fractions import Fraction as F
from pathlib import Path
import envelope
root=Path(__file__).resolve().parent
def main():
    data=json.loads((root/'radius.json').read_text())
    t=data['target'];r=data['rival']
    assert json.loads((root/'envelope.json').read_text())['table']['winning_map']==t
    X=[row for row in list(csv.reader((root/'data/isolated48.csv').open()))[1:]if row[1]=='4']
    assert len(X)==16
    s=[sum(F(z)for z in u)/16 for u in list(zip(*X))[2:]]
    sig=list(map({'+':1,'-':-1,'0':0}.get,data['signs']))
    assert len(sig)==len(s)==48
    a,b,c=data['polynomial']
    l,h=map(F,data['bracket'])
    assert 1<l<h<4 and h-l<F(1,10**18)
    def P(u):return a*u*u+b*u+c
    assert a<0 and P(1)>0 and P(l)>0 and P(h)<0 and P(4)<0
    def expterm(i,k,u):return s[i]*(F(4)*u**sig[i])**(4-int(k))
    def rivalvalue(q):
        # Separate minima against a fixed rival. Each individual gap is monotone or constant.
        return q*sum(s[i]*min(z**(4-int(T))-z**(4-int(R)) for z in [F(4)*q,F(4)/q]) for i,(T,R)in enumerate(zip(t,r)))
    prop=rivalvalue(F(1))/P(1)
    assert prop>0
    for k in map(F,[1,2,3,4,l,h]):
        g=k*sum(expterm(i,T,k)-expterm(i,R,k)for i,(T,R)in enumerate(zip(t,r)))
        assert g==rivalvalue(k)==P(k)*prop
    # A lower bound on each competitor's cost minus target, over the whole bracket.
    val=[]
    for k in '345':
        out=[]
        for i in range(48):
            if k==t[i]:out.append(F(0));continue
            out.append(min(expterm(i,k,z)for z in [l,h])-max(expterm(i,t[i],z)for z in [l,h]))
        val.append(out)
    scale=math.lcm(*(q.denominator for row in val for q in row))
    v=[[int(k*scale)for k in row]for row in val]
    # schedule_scores includes the measured-column differences relative to 4.
    shift=sum(v[1]);tpl,opt=envelope.solutions()
    total=0;hits=set();two=set();three=0;minother=None
    for group,rows in envelope.schedule_scores(v,itertools.combinations(range(12),3),tpl,opt):
        total+=len(rows)
        for x,y,adj,word in rows:
            score=adj+shift
            if word in (t,r):hits.add(word)
            else:
                assert score>0
                if minother is None or score<minother:minother=score
            # A map with exactly three split blocks has exactly one enumerating group.
            if all(word[4*i:4*i+4]not in ('3333','4444','5555') for i in group):three+=1
            else:two.add(word)
    assert all(len(envelope.groups_of(s))==2 for s in two)
    assert hits=={t,r} and total==220*8163 and three+len(two)==1593900
    record=dict(counted_with_repetitions=total,distinct_three=three,distinct_two=len(two),ties=sorted(hits),minimum_other_gap_lower_bound=float(F(minother,scale)),bracket_width=str(h-l))
    print(record)
    (root/'radius_check.json').write_text(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':main()

