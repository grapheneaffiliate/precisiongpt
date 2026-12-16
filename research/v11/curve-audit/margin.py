"""Normalized minimax margin against an arbitrary monotone shared 3-format curve.
Primal: interpolation of the two support lines at a crossing. Dual: a mixture of two
of the 1,593,900 schedules. No held-out token or model evaluation is needed.
"""
from verify_envelope import F,base,json,stats
def regret(target,lines):
    x,y=stats(target)
    # t in [0,1] is the fraction of total span spent on 3 -> 4.
    # For reference with (X,Y), excess cost is t(x-X)+(1-t)(Y-y).
    points=[(x-a,b-y)for a,b in map(stats,lines)]
    weights={F(0),F(1)}
    for (a,b),(c,d)in zip(points,points[1:]):
        weights.add((d-b)/(a-b-c+d))
    def value(v,t):
        a,b=v;return t*a+(1-t)*b
    r,t=min((max(value(v,t)for v in points),t)for t in weights)
    active=[j for j,v in enumerate(points)if value(v,t)==r]
    i,j=active
    a,b=points[i];c,d=points[j]
    mix=(d-c)/(a-b-c+d)
    assert 0<=mix<=1 and 0<t<1
    assert mix*a+(1-mix)*c==r==mix*b+(1-mix)*d
    assert r>0
    return dict(t=str(t),margin=str(r),approx=float(r),mix=str(mix),mix_approx=float(mix),competitors=[lines[i],lines[j]])
def main():
    e=json.loads((base/'envelope.json').read_text())
    lines=[v['config']for v in e['global_support']]
    targets={'discrete_table_winner':e['table']['winning_map'],'released_356':e['fixed']['pick_map'],'original_356':e['table']['pick_map']}
    obj={k:regret(c,lines)for k,c in targets.items()}
    print([(k,v['approx'],v['mix_approx'])for k,v in obj.items()])
    (base/'margins.json').write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':main()

