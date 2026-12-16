"""Optional integer checks for the direct proof in geometry.md.

Bit j represents the point (j mod 4, floor(j/4)). This checker uses no
optimizer, no original certificates and no model or test data. Python 3.10+.
"""
from collections import Counter
from itertools import combinations

def times(a,b):
    product=(a if b&1 else 0)^(2*a if b&2 else 0)
    return product^7 if product&4 else product

def mask(t):
    return sum(1<<i for i in t)

def parity(n):
    return n.bit_count()%2

def check():
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    V=range(16)
    allpts=(1<<16)-1
    words={mask(i for i in V if parity(i&a)^parity(times(i%4,i//4)&b)^c)
           for a in V for b in range(4) for c in range(2)}
    six={r for r in words if r.bit_count()==6}
    assert Counter(r.bit_count() for r in words)=={0:1,6:48,8:30,10:48,16:1}
    # Check the coordinate identification with C_{16,7,1} in section 3.2
    # and Tables 1 and 2 of Harada and Suda, arXiv:1504.03502v3.
    extra=[mask(i-1 for i in row) for row in
           [(1,8,12,14,15,16),(1,4,5,7,9,10)]]
    perm=[0,1,4,5,6,7,2,3,9,8,13,12,15,14,11,10]
    assert sorted(perm)==list(V)
    assert all(perm[i^j]==perm[i]^perm[j] for i in V for j in V)
    affine={mask(i for i in V if parity(a&i)^b) for a in V for b in range(2)}
    published={x^e for x in affine for e in [0,*extra,extra[0]^extra[1]]}
    assert {mask(perm[i] for i in V if (x>>i)&1) for x in published}==words
    print('Exact coordinate equivalence with the Harada-Suda [16,7,6] code')
    # Every sign restriction on a six-set has exactly two extensions,
    # differing by the indicator of the complement.
    for r in six:
        counts=Counter(x&r for x in words)
        assert len(counts)==64 and set(counts.values())=={2}
        assert all((x^(allpts^r))in words for x in words)
    # The average over supports avoiding p covers every other point 2/5.
    for p in V:
        avoiding=[r for r in six if not (r>>p&1)]
        assert len(avoiding)==30
        assert all(sum(r>>j&1 for r in avoiding)==12 for j in V if j!=p)
    assert all(sum(r>>j&1 for r in six)==18 for j in V)
    # Count lines and arcs. Every noncollinear triple lies in a six-set.
    lines={mask(4*v+u for v in range(4) for u in range(4) if
                (v==b if a==4 else u==times(a,v)^b))
           for a in range(5) for b in range(4)}
    assert len(lines)==20
    noncollinear={mask(t) for t in combinations(V,3) if
                  all(mask(t)&r!=mask(t) for r in lines)}
    assert all(any(x&r==x for r in six) for x in noncollinear)
    arcs={mask(t) for t in combinations(V,4) if
          all((mask(t)&r).bit_count()<=2 for r in lines)}
    assert len(arcs)==840
    # Explicitly check the two-functionals construction for parallel rows.
    for pair in combinations(range(4),2):
        chosen=[]
        for b in (1,2,3):
            for mu in range(4):
                r=mask(i for i in V if parity(times(i%4,i//4)&b)^parity((i//4)&mu))
                assert r in six
                if (r>>4)&15==mask(pair):chosen.append(r)
        assert len(chosen)==2
        assert chosen[0]^chosen[1]==0xff00
        assert chosen[0]&chosen[1]==16*mask(pair)
    # Independently test every placement of a line or arc. For each such
    # four-set, some four six-sets cover every other point twice.
    for x in lines|arcs:
        A=[r for r in six if not x&r]
        assert any(all(sum(r>>j&1 for r in selection)==2 for j in V if not (x>>j&1))
                   for selection in combinations(A,4))
    # Mark every superset of a line or arc, with upward closure on bits.
    rich=lines|arcs
    for j in V:
        rich.update({s|(1<<j) for s in rich})
    exceptional=set(range(1<<16))-rich
    assert Counter(s.bit_count() for s in exceptional)=={0:1,1:16,2:120,3:560,4:960}
    for s in exceptional:
        assert any(s&t==s and t.bit_count()==4 for t in exceptional)
    assert all((allpts^s)in rich for s in exceptional)
    # Bounds in sixths of the normalized peak. All values are upper bounds.
    def upper(s):
        if s==0:return 0
        if (allpts^s)in rich:return 9 if s in exceptional else 12
        return 16 if s==allpts else 15
    assert max(upper(s)+upper(allpts^s) for s in range(1<<16))==24
    # The 32-sign equality case from the original proof.
    d=[1-2*((i>>4&i&1)^(i>>2&i>>3&1)) for i in range(32)]
    peak=max(sum((1-2*(r>>i&1))*(d[i]+t*d[16+i]) for i in V)
             for r in words for t in (-1,1))
    assert peak==8
    print('128 words, 48 six-sets, 20 lines, 840 arcs, 65,536 complementary choices')
    print('Upper cost factor 4. Equality witness peak 8, norm 32.')

if __name__=='__main__':
    check()

