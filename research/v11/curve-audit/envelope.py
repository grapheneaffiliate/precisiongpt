"""Exact constrained optimization using integer costs, from recorded decimal inputs.
Use python3 envelope.py. Takes seconds and needs only the Python standard library.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
from collections import Counter
import json,csv,hashlib,math,sys
base=Path(__file__).resolve().parent
archive=base/'data'
PICK=(3,5,6)
HIST=(15,14)
counts=(3,1,4,4)
def load():
    with (archive/'isolated48.csv').open() as f:
        reader=csv.reader(f)
        keys=next(reader)[2:]
        raw=list(reader)
    assert len(keys)==48 and len(raw)==48 and [int(r[1]) for r in raw]==[3,4,5]*16
    assert len(set(r[0] for r in raw))==16 and all(len(set(x[0] for x in raw[i:i+3]))==1 for i in range(0,48,3))
    rows=[[F(x) for x in r[2:]] for r in raw]
    scale=math.lcm(*(x.denominator for r in rows for x in r))
    v=[[sum(int(row[i]*scale) for row in rows[j::3]) for i in range(48)] for j in (0,1,2)]
    assert all(x>0 for x in v[1])
    return v,16*scale
def solutions():
    # The 12 variable positions lie in the 3 released blocks.
    # Any one tied block at 3 or 5 consumes 12 units. At most one per format can fit.
    # Store templates for variable blocks once, then fill up to two additional tied blocks.
    opt=[]
    for conf in product([3,4,5],repeat=4):
        x,y=(sum(n for b,n in zip(conf,counts)if b==f)for f in (3,5))
        opt.append((x,y,''.join(map(str,conf))))
    tpl={}
    for a,b,c in product(opt,repeat=3):
        x=15-a[0]-b[0]-c[0];y=14-a[1]-b[1]-c[1]
        if x in (0,12) and y in (0,12):
            tpl.setdefault((x,y),[]).append((a[2],b[2],c[2]))
    return tpl,opt
def schedule_scores(v,groups,tpl,opt):
    blocks=range(12)
    costs={}
    for g in blocks:
        for _,_,word in opt:
            X=sum(v[1][4*g+j] for j,b in enumerate(word) if b=='3')
            Y=sum(v[1][4*g+j] for j,b in enumerate(word) if b=='5')
            D=sum(v[int(b)-3][4*g+j]-v[1][4*g+j] for j,b in enumerate(word))
            costs[g,word]=X,Y,D
    for triple in groups:
        free=set(triple)
        tied=[i for i in blocks if i not in free]
        out=[]
        a,b,c=triple
        for (n,m),templates in tpl.items():
            for up,dn in product(tied if n else [-1],tied if m else [-1]):
                if up==dn and up!=-1:continue
                w=['4444']*12
                x=y=z=0
                if up!=-1:
                    w[up]='3333'
                    x,_,z=costs[up,'3333']
                if dn!=-1:
                    w[dn]='5555'
                    _,y,d=costs[dn,'5555'];z+=d
                for aa,bb,cc in templates:
                    w[a]=aa;w[b]=bb;w[c]=cc
                    xa,ya,da=costs[a,aa];xb,yb,db=costs[b,bb];xc,yc,dc=costs[c,cc]
                    out.append((x+xa+xb+xc,y+ya+yb+yc,z+da+db+dc,''.join(w)))
        assert len(out)==8163
        yield triple,out
def skyline(records):
    # Keep the Pareto frontier. Equal cost pairs must retain every tied map.
    result=[]
    last_y=-1;last_x=-1
    for row in sorted(records,key=lambda r:(r[0],-r[1])):
        x,y=row[:2]
        if y>last_y or (x==last_x and y==last_y):
            result.append(row);last_x,last_y=x,y
    return result
def envelope(records):
    by={}
    for x,y,d,s in skyline(records):by.setdefault((x,y),[]).append((d,s))
    h=[]
    for p in by:
        x,y=p
        while len(h)>=2:
            u,v=h[-2];a,b=h[-1]
            if (y-b)*(a-u)>(b-v)*(x-a):h.pop()
            else:break
        h.append(p)
    def slope(i,j):
        return F(h[j][1]-h[i][1],h[j][0]-h[i][0])
    return [(x,y,d,s,slope(i,i+1)if i+1<len(h)else F(0),slope(i-1,i)if i else None) for i,(x,y)in enumerate(h)for d,s in by[x,y]]
def key(g):return ''.join(map(str,g))if max(g)<10 else ','.join(map(str,g))
def groups_of(s):return tuple(g for g in range(12)if len(set(s[4*g:4*g+4]))>1)
def serial(r,scale):
    x,y,d,s,lo,hi=r
    return dict(config=s,released=groups_of(s),d3_load=x/scale,d5_load=y/scale,delta_table=d/scale,lo=str(lo),hi=str(hi)if hi is not None else 'infinity',range=[float(lo),float(hi)if hi is not None else None])
def compare(env,ref):
    # Determine relative rank of the fixed triple at EVERY positive cost ratio.
    # Within common pieces, a competitor can change order only at a line intersection.
    cuts={F(0)};breaks={F(0)}
    for h in env.values():
        for x,y,_,_,l,r in h:
            cuts.add(l);breaks.add(l)
            for a,b,_,_,u,v in ref:
                if x==a:continue
                z=F(y-b,x-a)
                if z>0 and z>=l and z>=u and (r is None or z<=r)and(v is None or z<=v):cuts.add(z)
    def val(h,z):
        return min(z.numerator*x-z.denominator*y for x,y,*_ in h)
    points=sorted(cuts)
    tests=points[1:]+[(a+b)/2 for a,b in zip(points,points[1:])]+[points[-1]+1]
    rec=[];always=set(env);above=set(env)
    for r in tests:
        d=val(ref,r);values={k:val(v,r)for k,v in env.items()}
        wins={k for k,v in values.items()if v<d}
        always&=wins
        above&={k for k,v in values.items()if v>d}
        rec.append((1+len(wins),sum(v==d for v in values.values()),r))
    return dict(low=min(row[0]for row in rec),high=max(row[0]for row in rec),strictly_better=len(always),strictly_worse=len(above),all_better=sorted(always),testpoints=len(tests),best_at=str(min(rec,key=lambda t:t[0])[2]))
def run():
    v,scale=load()
    lawratio=(F(225,49)-1)/(1-F(225,961))
    assert lawratio==F(10571,12825-10571)
    src={tuple(int(r[k])for k in ['g1','g2','g3']):r for r in csv.DictReader((archive/'ranks.csv').open())}
    fixed={};emp={};env={};sweep={};multi=Counter();allfront=set()
    for tri,rows in schedule_scores(v,combinations(range(12),3),*solutions()):
        fixed[tri]=min((lawratio.numerator*x-lawratio.denominator*y,s)for x,y,d,s in rows)
        emp[tri]=min((d,s)for x,y,d,s in rows)
        assert src[tri]['config']==emp[tri][1]
        assert abs(F(src[tri]['cost_delta'])-F(emp[tri][0],scale))<F(1,10**14)
        env[tri]=envelope(rows)
        allfront.update(r[:4]for r in env[tri])
        for x,y,d,s in rows:
            if tri==PICK:sweep[s]=[x,y,d]
        # A schedule split in k blocks belongs to C(12-k,3-k) allowed triples.
        for x,y,d,s in rows[:]:
            if tri==(0,1,2):multi[len(groups_of(s))]+=1
    def info(d):
        a=sorted(d,key=d.get);cost=d[PICK][0];i=a[0]
        return dict(pick_rank=1+sum(v[0]<cost for v in d.values()),ties=sum(v[0]==cost for v in d.values()),winner=i,winning_map=d[i][1],pick_map=d[PICK][1],calibrated_best_rank=1+sum(v[0]<d[(1,2,3)][0]for v in d.values()))
    total={n:count*220//math.comb(12-n,3-n) for n,count in multi.items()}
    globalenv=envelope(allfront)
    cmp=compare(env,env[PICK])
    print('exact quadratic',info(fixed),'table',info(emp),flush=True)
    print('number of maps',total,'envelope length',len(globalenv))
    for item in globalenv:print(serial(item,scale))
    print('Triple:',serial(env[PICK][0],scale),len(env[PICK]))
    print('all curves', {k:v for k,v in cmp.items()if k!='all_better'})
    print('meas. optimum', {k:v for k,v in compare(env,env[(1,2,3)]).items()if k!='all_better'})
    wins=sorted((d,g,s)for g,(d,s) in emp.items())
    cov=[]
    for X,Y,d,s,*_ in globalenv:
        dominated=sum(x>X and y<Y for x,y,k in sweep.values())
        cov.append((s,dominated))
        print(s,dominated,'dominated of',len(sweep),'X margin', (min(x for x,y,d in sweep.values())-X)/scale,'Y margin',(Y-max(y for x,y,d in sweep.values()))/scale)
    obj=dict(weights='isolated Q4_0 at full-precision background',ratio=str(lawratio),maps=total,fixed=info(fixed),table=info(emp),any_curve=cmp,best_tri_curve=compare(env,env[(1,2,3)]),global_support=[serial(r,scale)for r in globalenv],pick_support=[serial(r,scale)for r in env[PICK]],domination=cov)
    (base/'envelope.json').write_text(json.dumps(obj,indent=2)+'\n')
    with (base/'envelopes.csv').open('w',newline='')as f:
        wr=csv.writer(f);wr.writerow(['g1','g2','g3','config','X numerator','Y numerator','empirical_delta numerator','denominator','min_ratio','max_ratio'])
        for tri,rec in env.items():
            for X,Y,d,s,l,r in rec:wr.writerow([*tri,s,X,Y,d,scale,l,r if r is not None else 'infinity'])
    return obj
if __name__=='__main__':run()

